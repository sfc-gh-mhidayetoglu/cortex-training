# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for the distillation teacher layouts (separate jobs, or sub-jobs of the student's job)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from dataclasses import field

import pytest
import torch
from recipes.distillation import runner

from tests.test_multi_teacher_distillation import _decode
from tests.test_multi_teacher_distillation import _MultiConfig
from tests.test_multi_teacher_distillation import _RoutingClient
from tests.test_multi_teacher_distillation import _row_domain
from tests.test_multi_teacher_distillation import _two_domain_task
from tests.test_on_policy_distillation import _Config
from tests.test_on_policy_distillation import _patch_runner
from tests.test_on_policy_distillation import _position
from tests.test_on_policy_distillation import _Task

STAGE = "@DB.SCHEMA.MODEL_IMPORT/teacher-b"


@dataclass
class _SameJobConfig(_MultiConfig):
    teacher_layout: str = "same_job"


@dataclass
class _SingleConfig(_Config):
    teacher_layout: str = "separate"


@dataclass
class _SubJobClient(_RoutingClient):
    """Enforces the server's routing rule: a job with several samplers needs ``sub_job_id``.

    Teacher scores are keyed by ``(job_id, sub_job_id)``; every generate is
    recorded with the sub-job it named.
    """

    samplers: dict = field(default_factory=dict)
    routed: list = field(default_factory=list)
    sub_job_values: dict = field(
        default_factory=lambda: {
            ("student-job", "student-job:sampling:1"): -1.0,
            ("student-job", "student-job:sampling:2"): -2.0,
            ("teacher-job-0", None): -1.0,
            ("teacher-job-1", None): -2.0,
        }
    )

    def create_job_from_body(self, body):
        subs = body["sub_job_configs"]
        if any(s["job_type"] == "training" for s in subs):
            job_id = "student-job"
            self.created.append(job_id)
        else:
            job_id = super().create_job_from_body(body)["job_id"]
        self.samplers[job_id] = sum(s["job_type"] == "sampling" for s in subs)
        return {"job_id": job_id}

    def generate(self, job_id, prompts, sampling_params, sub_job_id=None):
        count = self.samplers[job_id]
        if sub_job_id is None and count > 1:
            raise RuntimeError(
                f"job {job_id} has {count} sampling sub-jobs; name one with sub_job_id"
            )
        if sub_job_id is not None and sub_job_id not in {
            f"{job_id}:sampling:{i}" for i in range(count)
        }:
            raise RuntimeError(f"{sub_job_id} is not a sampling sub-job of {job_id}")
        self.routed.append((job_id, sub_job_id, dict(sampling_params), prompts))
        if sampling_params.get("prompt_logprobs") == 0:
            self.generated.append((job_id, prompts, sampling_params))
            value = self.sub_job_values[(job_id, sub_job_id)]
            results = [
                {
                    "prompt_logprobs": [None] + [_position(t, value) for t in p[1:]],
                    "token_ids": [0],
                }
                for p in prompts
            ]
            return self._request({"results": results})
        return super(_RoutingClient, self).generate(job_id, prompts, sampling_params)


def _sub(body, job_type, index=0):
    return [sub for sub in body["sub_job_configs"] if sub["job_type"] == job_type][
        index
    ]


def _sampler_file(tmp_path, name, model, hardware="H200", **extra):
    path = tmp_path / f"{name}.json"
    sub = {
        "job_type": "sampling",
        "model_name": model,
        "inference_config": {"max_seq_len": 24576, "n_gpus": 1},
    }
    path.write_text(
        json.dumps({"hardware": hardware, "sub_job_configs": [sub], **extra})
    )
    return path


def _three_teachers(tmp_path, hardware="H200", **extra):
    return [
        {"domain": "a", "gpus": 4, "max_seq_len": 32768},
        {"domain": "b", "external_stage_path": STAGE},
        {
            "domain": "c",
            "job_config": str(_sampler_file(tmp_path, "c", "org/T", hardware, **extra)),
        },
    ]


# --- the same-job body --------------------------------------------------------------


def test_same_job_body_holds_the_student_then_each_teacher_in_order(tmp_path):
    config = _SameJobConfig(teachers=_three_teachers(tmp_path))
    bodies = runner.job_bodies(config)

    submitted = runner.layout_bodies(config, bodies)

    assert list(submitted) == ["student", "judge"]
    student = submitted["student"]
    assert [s["job_type"] for s in student["sub_job_configs"]] == ["training"] + [
        "sampling"
    ] * 4
    s0, a, b, c = (_sub(student, "sampling", i) for i in range(4))
    assert s0 == _sub(bodies["student"], "sampling")
    assert _sub(student, "training") == _sub(bodies["student"], "training")
    assert (
        a["model_name"],
        a["inference_config"]["n_gpus"],
        a["inference_config"]["max_seq_len"],
    ) == (
        "Qwen/Qwen3.8-27B",
        4,
        32768,
    )
    assert a["inference_config"]["vllm_config"]["tensor_parallel_size"] == 4
    assert (b["inference_config"]["n_gpus"], b["inference_config"]["max_seq_len"]) == (
        2,
        20480,
    )
    assert b["source_checkpoint_info"] == {"external_stage_path": STAGE}
    assert (
        "source_checkpoint_info" not in a
        and "source_checkpoint_info" not in c
        and "source_checkpoint_info" not in s0
    )
    assert (c["model_name"], c["inference_config"]["max_seq_len"]) == ("org/T", 24576)
    assert runner.teacher_sub_job_indices(bodies) == {
        "teacher/a": 1,
        "teacher/b": 2,
        "teacher/c": 3,
    }
    assert student["hardware"] == bodies["student"]["hardware"]
    # The per-role bodies the checks use are not changed.
    assert len(bodies["student"]["sub_job_configs"]) == 2


def test_same_job_teachers_start_from_their_own_checkpoints():
    teachers = [
        {"domain": "a", "checkpoint_id": "cp_a", "source_job_id": "trainer-a"},
        {"domain": "b", "checkpoint_id": "cp_b", "source_job_id": "trainer-b"},
    ]
    config = _SameJobConfig(teachers=teachers)

    student = runner.layout_bodies(config, runner.job_bodies(config))["student"]

    s0, a, b = (_sub(student, "sampling", i) for i in range(3))
    assert "source_checkpoint_info" not in s0
    assert "source_checkpoint_info" not in _sub(student, "training")
    assert a["source_checkpoint_info"] == {"checkpoint_id": "cp_a", "source_job_id": "trainer-a"}
    assert b["source_checkpoint_info"] == {"checkpoint_id": "cp_b", "source_job_id": "trainer-b"}
    rows = runner.gpu_table({"student": student})
    assert [r["source"] for r in rows] == ["base", "base", "checkpoint cp_a", "checkpoint cp_b"]


def test_the_separate_layout_submits_the_bodies_unchanged():
    config = _MultiConfig()
    bodies = runner.job_bodies(config)

    assert runner.layout_bodies(config, bodies) is bodies


def test_a_teacher_on_other_hardware_is_rejected(tmp_path):
    config = _SameJobConfig(teachers=_three_teachers(tmp_path, hardware="B200"))

    with pytest.raises(
        ValueError,
        match="teacher/c job asks for B200 but the student's job runs on H200",
    ):
        runner.layout_bodies(config, runner.job_bodies(config))


def test_a_teacher_files_job_level_settings_are_reported_as_dropped(tmp_path, caplog):
    config = _SameJobConfig(
        teachers=_three_teachers(tmp_path, idle_timeout_seconds=600)
    )

    with caplog.at_level(logging.WARNING, logger=runner.logger.name):
        runner.layout_bodies(config, runner.job_bodies(config))

    assert "teacher/c job's ['idle_timeout_seconds'] are not carried" in caplog.text


def test_gpu_table_lists_every_sub_job():
    config = _SameJobConfig()
    rows = runner.gpu_table(runner.layout_bodies(config, runner.job_bodies(config)))

    assert [(r["job"], r["sub_job"], r["n_gpus"]) for r in rows] == [
        ("student", "training:0", 1),
        ("student", "sampling:0", 1),
        ("student", "sampling:1", 2),
        ("student", "sampling:2", 2),
        ("judge", "sampling:0", 2),
    ]
    assert sum(r["n_gpus"] for r in rows) == 8
    assert {r["hardware"] for r in rows} == {"H200"}


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (
            _SameJobConfig(
                teachers=[{"domain": "a", "job_id": "running"}, {"domain": "b"}]
            ),
            "a: job_id=running",
        ),
        (
            _SingleConfig(teacher_layout="same_job", teacher_job_id="running"),
            "teacher_job_id=running",
        ),
        (
            _SingleConfig(teacher_layout="same_job", teacher_tau=0.0, reward_coef=1.0),
            "needs a teacher",
        ),
        (_SameJobConfig(teacher_layout="colocated"), "teacher_layout must be one of"),
    ],
)
def test_incompatible_layout_settings_are_rejected(config, message):
    with pytest.raises(ValueError, match=message):
        runner.validate_config(config)


def test_weight_sync_never_targets_a_teacher_sub_job():
    from recipes.distillation.domains import TeacherRoute

    routes = [TeacherRoute("a", "job", 1, 100, sub_job_id="job:sampling:1")]
    assert runner.weight_sync_targets("job", routes) == ["job:sampling:0"]
    # A teacher in another job may use that job's sampling:0.
    assert runner.weight_sync_targets("job", [TeacherRoute("a", "other", 1, 100)]) == [
        "job:sampling:0"
    ]
    with pytest.raises(RuntimeError, match="include a teacher's sampling sub-job"):
        runner.weight_sync_targets(
            "job", [TeacherRoute("a", "job", 1, 100, sub_job_id="job:sampling:0")]
        )


def test_the_same_job_record_is_the_merged_job(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "CONFIGS_DIR", tmp_path)
    config = _SameJobConfig()
    submitted = runner.layout_bodies(config, runner.job_bodies(config))

    paths = runner.write_job_records(config, submitted)

    assert {p.name for p in paths} == {
        "qwen3.5-2b-standard-h200-full-student-with-teachers.json",
        "qwen3-30b-a3b-judge.json",
    }
    record = json.loads(
        (
            tmp_path / "qwen3.5-2b-standard-h200-full-student-with-teachers.json"
        ).read_text()
    )
    assert len(record["sub_job_configs"]) == 4


def test_the_same_job_record_is_named_after_the_student_files_model(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "CONFIGS_DIR", tmp_path / "configs")
    student = tmp_path / "student.json"
    student.write_text(
        json.dumps(
            {
                "hardware": "H200",
                "sub_job_configs": [
                    {"job_type": "training", "model_name": "org/Big-MoE", "training_config": {"n_gpus": 8}},
                    {"job_type": "sampling", "model_name": "org/Big-MoE", "inference_config": {"n_gpus": 1}},
                ],
            }
        )
    )
    config = _SameJobConfig(job_config=str(student))
    submitted = runner.layout_bodies(config, runner.job_bodies(config))

    paths = runner.write_job_records(config, submitted)

    assert "big-moe-standard-h200-full-student-with-teachers.json" in {p.name for p in paths}


def test_the_qwen3_6_35b_student_files_pass_the_student_checks():
    config = _SameJobConfig(
        job_config="multi_teacher/qwen3.6-35b-a3b-student.json",
        teachers="multi_teacher/teachers-qwen3.6-35b-a3b.json",
        teacher_max_seq_len=20480,
    )
    submitted = runner.layout_bodies(config, runner.job_bodies(config))

    training = _sub(submitted["student"], "training")["training_config"]
    assert runner.per_token_logprob_errors(training) == []
    assert runner.parallelism_errors(training) == []
    rows = runner.gpu_table(submitted)
    assert [(r["sub_job"], r["n_gpus"]) for r in rows if r["job"] == "student"] == [
        ("training:0", 8),
        ("sampling:0", 1),
        ("sampling:1", 1),
        ("sampling:2", 1),
        ("sampling:3", 1),
    ]
    assert {r["model"] for r in rows if r["job"] == "student"} == {"Qwen/Qwen3.6-35B-A3B"}


# --- end to end with a fake client ----------------------------------------------------


def test_same_job_run_routes_every_generate_to_its_sub_job(
    monkeypatch, tmp_path, caplog
):
    client = _SubJobClient()
    logged = _patch_runner(monkeypatch, client)

    with caplog.at_level(logging.INFO, logger=runner.logger.name):
        runner._train(_SameJobConfig(log_path=str(tmp_path)), _two_domain_task())

    # One job holds the student and both teachers; the judge is its own job.
    assert client.created == ["student-job", "judge-job"]
    assert sorted(client.cancelled) == ["judge-job", "student-job"]
    assert "GPUs by sub-job (2 jobs, 8 GPUs in all)" in caplog.text

    student_calls = [
        (sub, params, prompts)
        for job, sub, params, prompts in client.routed
        if job == "student-job"
    ]
    assert student_calls and all(sub is not None for sub, _, _ in student_calls)
    assert all(sub is None for job, sub, _, _ in client.routed if job == "judge-job")
    # Training rollouts (with logprobs) run on the student's sampler only.
    rollouts = {sub for sub, params, _ in student_calls if "logprobs" in params}
    assert rollouts == {"student-job:sampling:0"}
    # Each teacher sub-job scores only its own domain.
    scoring = {}
    for sub, params, prompts in student_calls:
        if params.get("prompt_logprobs") == 0:
            scoring.setdefault(sub, []).extend(_decode(p) for p in prompts)
    assert set(scoring) == {"student-job:sampling:1", "student-job:sampling:2"}
    assert all("a-q" in s and "b-q" not in s for s in scoring["student-job:sampling:1"])
    assert all("b-q" in s and "a-q" not in s for s in scoring["student-job:sampling:2"])
    # At step 0 each teacher plays its own domain's held-out questions on its sub-job.
    teacher_evals = {
        sub: [_decode(p) for p in prompts]
        for sub, params, prompts in student_calls
        if sub != "student-job:sampling:0" and "prompt_logprobs" not in params
    }
    assert all("a-q" in s for s in teacher_evals["student-job:sampling:1"])
    assert all("b-q" in s for s in teacher_evals["student-job:sampling:2"])

    # Weight sync updates the student's sampler and never a teacher.
    assert client.synced == [("student-job", ("student-job:sampling:0",), None)] * 2
    assert not {target for _, targets, _ in client.synced for target in targets} & set(
        scoring
    )

    for frame in client.frames:
        mask = frame["context"]["loss_mask"] > 0
        shifted = frame["context"]["teacher_log_probs_shifted"]
        assert torch.equal(shifted != 0, mask)
        for row, ids in enumerate(frame["kwargs"]["input_ids"]):
            expected = -1.0 if _row_domain(ids) == "a" else -2.0
            assert torch.all(shifted[row][mask[row]] == expected)
    trained = [m for _, m in logged if "train/a/kl/k1_per_token" in m]
    assert [m["train/a/kl/k1_per_token"] for m in trained] == pytest.approx([0.5, 0.5])
    assert [m["train/b/kl/k1_per_token"] for m in trained] == pytest.approx([1.5, 1.5])


def test_without_a_judge_the_first_teacher_sub_job_judges(monkeypatch, tmp_path):
    client = _SubJobClient()
    _patch_runner(monkeypatch, client)

    runner._train(
        _SameJobConfig(judge=None, log_path=str(tmp_path)), _two_domain_task()
    )

    assert client.created == ["student-job"]
    judged = {
        sub
        for _, sub, _, prompts in client.routed
        if any("JUDGE" in _decode(p) for p in prompts)
    }
    assert judged == {"student-job:sampling:1"}


def test_a_single_teacher_runs_in_the_students_job(monkeypatch, tmp_path):
    client = _SubJobClient(
        sub_job_values={("student-job", "student-job:sampling:1"): -1.0}
    )
    _patch_runner(monkeypatch, client)

    runner._train(
        _SingleConfig(teacher_layout="same_job", log_path=str(tmp_path)), _Task()
    )

    assert client.created == ["student-job", "judge-job"]
    scoring = {
        sub for _, sub, params, _ in client.routed if params.get("prompt_logprobs") == 0
    }
    assert scoring == {"student-job:sampling:1"}
    assert client.synced == [("student-job", ("student-job:sampling:0",), None)] * 2


def test_an_attached_student_job_keeps_the_same_routing(monkeypatch, tmp_path):
    client = _SubJobClient(
        samplers={"attached": 3},
        sub_job_values={
            ("attached", "attached:sampling:1"): -1.0,
            ("attached", "attached:sampling:2"): -2.0,
        },
    )
    _patch_runner(monkeypatch, client)

    runner._train(
        _SameJobConfig(job_id="attached", log_path=str(tmp_path)), _two_domain_task()
    )

    assert client.created == ["judge-job"] and client.cancelled == ["judge-job"]
    assert {sub for job, sub, _, _ in client.routed if job == "attached"} == {
        "attached:sampling:0",
        "attached:sampling:1",
        "attached:sampling:2",
    }


def test_a_same_job_layout_error_fails_before_any_job(monkeypatch, tmp_path):
    client = _SubJobClient()
    _patch_runner(monkeypatch, client)

    with pytest.raises(ValueError, match="asks for B200"):
        runner._train(
            _SameJobConfig(
                teachers=_three_teachers(tmp_path, hardware="B200")[2:],
                log_path=str(tmp_path),
            ),
            _two_domain_task(),
        )
    assert client.created == []


def test_the_separate_layout_never_names_a_sub_job(monkeypatch, tmp_path):
    client = _SubJobClient()
    _patch_runner(monkeypatch, client)

    runner._train(_MultiConfig(log_path=str(tmp_path)), _two_domain_task())

    assert client.created == [
        "student-job",
        "teacher-job-0",
        "teacher-job-1",
        "judge-job",
    ]
    assert {sub for _, sub, _, _ in client.routed} == {None}
    assert client.synced == [("student-job", ("student-job:sampling:0",), None)] * 2


def test_the_multi_teacher_entrypoint_defaults_to_the_same_job_layout(monkeypatch):
    pytest.importorskip("chz")
    from recipes.distillation.multi_teacher import train as entry

    # same_job is the default: one job holds the student and every teacher.
    config = entry.Config(config="unused")
    assert config.teacher_layout == "same_job"
    runner.validate_config(config)
    bodies = runner.job_bodies(config)
    submitted = runner.layout_bodies(config, bodies)
    assert list(submitted) == ["student", "judge"]
    assert [
        (s["job_type"], s["model_name"]) for s in submitted["student"]["sub_job_configs"]
    ] == [
        ("training", "Qwen/Qwen3.5-4B"),
        ("sampling", "Qwen/Qwen3.5-4B"),
        ("sampling", "Qwen/Qwen3.8-27B"),
        ("sampling", "Qwen/Qwen3.8-27B"),
    ]
    assert runner.teacher_sub_job_indices(bodies) == {"teacher/wiki-a": 1, "teacher/wiki-b": 2}
    rows = runner.gpu_table(submitted)
    assert [(r["job"], r["n_gpus"]) for r in rows] == [
        ("student", 1),
        ("student", 1),
        ("student", 2),
        ("student", 2),
        ("judge", 2),
    ]

    # separate stays available: one sampling-only job per teacher.
    config = entry.Config(config="unused", teacher_layout="separate")
    runner.validate_config(config)
    bodies = runner.job_bodies(config)
    assert runner.layout_bodies(config, bodies) is bodies
    assert list(bodies) == ["student", "teacher/wiki-a", "teacher/wiki-b", "judge"]
