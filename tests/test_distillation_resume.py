# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for periodic resumable checkpoints and resume in the distillation runner."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from dataclasses import field

import pytest
import torch
from recipes.distillation import checkpoints
from recipes.distillation import domains
from recipes.distillation import runner

from tests.test_multi_teacher_distillation import _MultiConfig
from tests.test_multi_teacher_distillation import _RoutingClient
from tests.test_multi_teacher_distillation import _two_domain_task
from tests.test_on_policy_distillation import _patch_runner
from tests.test_teacher_layouts import _SubJobClient


@dataclass
class _ResumeConfig(_MultiConfig):
    teacher_layout: str = "same_job"
    max_steps: int = 4
    eval_every: int = 0
    group_size: int = 1
    save_every: int = 2
    resume: object = None
    resume_source_job_id: str | None = None


def _sub(body, job_type, index=0):
    return [sub for sub in body["sub_job_configs"] if sub["job_type"] == job_type][index]


class _Checkpointing:
    """Saves with a fresh checkpoint id each time, loads, and records every operation in order."""

    def _record(self, *op):
        self.ops.append(op)

    def save(self, job_id, checkpoint_type=None):
        self.saves.append((job_id, checkpoint_type))
        checkpoint_id = f"cp_{job_id}-{len(self.saves)}"
        self._record("save", job_id, checkpoint_type, checkpoint_id)
        return self._request({"stage_path": f"s3://stage/checkpoints/{checkpoint_id}/global_step{len(self.saves)}/"})

    def load(self, job_id, checkpoint_id, source_job_id=None, target_sub_job_id=None):
        self.loads.append((job_id, checkpoint_id, source_job_id))
        self._record("load", job_id)
        return self._request({"status": "ok"})

    def weight_sync(self, job_id, **kwargs):
        self._record("sync", job_id)
        return super().weight_sync(job_id, **kwargs)

    def forward_backward(self, job_id, payload):
        self._record("forward_backward", job_id)
        return super().forward_backward(job_id, payload)


@dataclass
class _SameJobResumeClient(_Checkpointing, _SubJobClient):
    student_id: str = "student-job"
    bodies: list = field(default_factory=list)
    ops: list = field(default_factory=list)
    saves: list = field(default_factory=list)
    loads: list = field(default_factory=list)

    def __post_init__(self):
        for index, value in ((1, -1.0), (2, -2.0)):
            self.sub_job_values[(self.student_id, f"{self.student_id}:sampling:{index}")] = value

    def create_job_from_body(self, body):
        self.bodies.append(body)
        if any(s["job_type"] == "training" for s in body["sub_job_configs"]):
            self.created.append(self.student_id)
            self.samplers[self.student_id] = sum(s["job_type"] == "sampling" for s in body["sub_job_configs"])
            return {"job_id": self.student_id}
        return super().create_job_from_body(body)

    def generate(self, job_id, prompts, sampling_params, sub_job_id=None):
        self._record("generate", job_id)
        return super().generate(job_id, prompts, sampling_params, sub_job_id=sub_job_id)


@dataclass
class _SeparateResumeClient(_Checkpointing, _RoutingClient):
    student_id: str = "student-job"
    bodies: list = field(default_factory=list)
    ops: list = field(default_factory=list)
    saves: list = field(default_factory=list)
    loads: list = field(default_factory=list)

    def create_job_from_body(self, body):
        self.bodies.append(body)
        created = super().create_job_from_body(body)
        if created["job_id"] == "student-job" and self.student_id != "student-job":
            self.created[-1] = self.student_id
            return {"job_id": self.student_id}
        return created

    def generate(self, job_id, prompts, sampling_params):
        self._record("generate", job_id)
        return super().generate(job_id, prompts, sampling_params)


def _first_run(monkeypatch, tmp_path, **overrides):
    client = _SameJobResumeClient()
    logged = _patch_runner(monkeypatch, client)
    runner._train(_ResumeConfig(log_path=str(tmp_path), **overrides), _two_domain_task())
    return client, logged


def _trained_steps(logged):
    return [step for step, metrics in logged if "train/agent_tokens" in metrics]


# --- saving ---------------------------------------------------------------------------


def test_save_every_writes_a_resumable_checkpoint_and_a_record_every_n_steps(monkeypatch, tmp_path):
    client, logged = _first_run(monkeypatch, tmp_path, max_steps=5)

    # Steps 2 and 4 save resumable checkpoints; the run ends with the weights-only one.
    assert client.saves == [("student-job", "resumable")] * 2 + [("student-job", "weights-only")]
    state = json.loads((tmp_path / "run_state.json").read_text())
    assert [r["step"] for r in state["records"]] == [2, 4]
    assert [r["checkpoint_id"] for r in state["records"]] == ["cp_student-job-1", "cp_student-job-2"]
    assert {r["job_id"] for r in state["records"]} == {"student-job"}
    assert state["records"][0]["jobs"] == {"student": "student-job", "judge": "judge-job"}
    assert state["fingerprint"]["teachers"] == [
        {"role": "teacher/a", "model": "Qwen/Qwen3.8-27B", "source": None},
        {"role": "teacher/b", "model": "Qwen/Qwen3.8-27B", "source": None},
    ]
    # Each save follows the step's weight sync, and its time is logged with the step.
    kinds = [op[0] for op in client.ops]
    for i, kind in enumerate(kinds):
        if kind == "save" and client.ops[i][2] == "resumable":
            assert kinds[i - 1] == "sync"
    timed = [step for step, metrics in logged if "time/save" in metrics]
    assert timed == [1, 3]


def test_without_save_every_no_state_is_written(monkeypatch, tmp_path):
    client, _ = _first_run(monkeypatch, tmp_path, save_every=0)

    assert client.saves == [("student-job", "weights-only")]
    assert not (tmp_path / "run_state.json").exists()


def test_a_fresh_run_sets_an_earlier_state_aside(monkeypatch, tmp_path):
    _first_run(monkeypatch, tmp_path)
    earlier = (tmp_path / "run_state.json").read_text()

    _first_run(monkeypatch, tmp_path)

    set_aside = [p for p in tmp_path.glob("run_state.*.json")]
    assert len(set_aside) == 1 and set_aside[0].read_text() == earlier


def test_a_checkpoint_id_missing_from_the_save_result_comes_from_the_job_listing(monkeypatch, tmp_path):
    class _NoStagePath(_SameJobResumeClient):
        def save(self, job_id, checkpoint_type=None):
            self.saves.append((job_id, checkpoint_type))
            return self._request({"checkpoint_tag": "global_step2"})

        def list_checkpoints(self, job_id):
            return [
                {"checkpoint_id": "cp_old", "checkpoint_type": "resumable", "created_at": "2026-01-01T00:00:00"},
                {"checkpoint_id": "cp_new", "checkpoint_type": "resumable", "created_at": "2026-01-02T00:00:00"},
                {"checkpoint_id": "cp_w", "checkpoint_type": "weights-only", "created_at": "2026-01-03T00:00:00"},
            ]

    _patch_runner(monkeypatch, _NoStagePath())
    runner._train(_ResumeConfig(log_path=str(tmp_path), max_steps=2), _two_domain_task())

    state = json.loads((tmp_path / "run_state.json").read_text())
    assert [r["checkpoint_id"] for r in state["records"]] == ["cp_new"]


# --- the batcher's state --------------------------------------------------------------


def test_the_batcher_state_round_trips_through_json():
    pools = {"a": [("a", i) for i in range(7)], "b": [("b", i) for i in range(11)]}
    batcher = domains.DomainBatcher(pools, {"a": 1.0, "b": 2.0}, 6, random.Random(3))
    for _ in range(4):
        batcher.next()
    saved = json.loads(json.dumps(checkpoints.batcher_state(batcher, pools)))
    expected = [batcher.next() for _ in range(6)]

    restored = domains.DomainBatcher(pools, {"a": 1.0, "b": 2.0}, 6, random.Random(99))
    checkpoints.restore_batcher(restored, pools, saved)

    assert [restored.next() for _ in range(6)] == expected


def test_a_batcher_state_for_other_pools_is_rejected():
    pools = {"a": list(range(5)), "b": list(range(5))}
    batcher = domains.DomainBatcher(pools, {"a": 1.0, "b": 1.0}, 2, random.Random(0))
    saved = checkpoints.batcher_state(batcher, pools)

    with pytest.raises(checkpoints.ResumeError, match="does not cover its 6 training questions"):
        bigger = {"a": list(range(6)), "b": list(range(5))}
        checkpoints.restore_batcher(domains.DomainBatcher(bigger, {"a": 1.0, "b": 1.0}, 2, random.Random(0)), bigger, saved)
    with pytest.raises(checkpoints.ResumeError, match="domains"):
        other = {"a": list(range(5)), "c": list(range(5))}
        checkpoints.restore_batcher(domains.DomainBatcher(other, {"a": 1.0, "c": 1.0}, 2, random.Random(0)), other, saved)


@pytest.mark.parametrize(
    ("resume", "source", "expected"),
    [
        ("latest", None, ("cp_3", 4)),
        ("2", None, ("cp_2", 2)),
        (4, None, ("cp_3", 4)),
        ("cp_1", None, ("cp_1", 2)),
        ("latest", "job-1", ("cp_2", 2)),
    ],
)
def test_select_record_by_latest_step_or_id(resume, source, expected):
    records = [
        {"step": 2, "checkpoint_id": "cp_1", "job_id": "job-0"},
        {"step": 2, "checkpoint_id": "cp_2", "job_id": "job-1"},
        {"step": 4, "checkpoint_id": "cp_3", "job_id": "job-0"},
    ]

    record = checkpoints.select_record(records, checkpoints.parse_resume(resume), source)

    assert (record["checkpoint_id"], record["step"]) == expected


@pytest.mark.parametrize(
    ("resume", "source", "message"),
    [
        (6, None, r"no checkpoint record with step 6 \(have \['2'\]\)"),
        ("cp_x", None, "no checkpoint record with checkpoint_id 'cp_x'"),
        ("latest", "job-9", r"no checkpoint saved by job job-9 \(saved by \['job-0'\]\)"),
    ],
)
def test_select_record_reports_what_it_has(resume, source, message):
    records = [{"step": 2, "checkpoint_id": "cp_1", "job_id": "job-0"}]

    with pytest.raises(checkpoints.ResumeError, match=message):
        checkpoints.select_record(records, checkpoints.parse_resume(resume), source)


# --- resume into a new job ------------------------------------------------------------


def test_resume_into_a_new_job_continues_where_the_checkpoint_left_off(monkeypatch, tmp_path):
    first, first_logged = _first_run(monkeypatch, tmp_path)
    cp_step2 = json.loads((tmp_path / "run_state.json").read_text())["records"][0]["checkpoint_id"]

    client = _SameJobResumeClient(student_id="student-job-2")
    logged = _patch_runner(monkeypatch, client)
    runner._train(_ResumeConfig(log_path=str(tmp_path), resume="2"), _two_domain_task())

    # The new student job starts its training sub-job from the step-2 checkpoint of the first job,
    # and holds both teachers again, built from teachers=.
    body = client.bodies[0]
    assert _sub(body, "training")["source_checkpoint_info"] == {
        "checkpoint_id": cp_step2,
        "source_job_id": "student-job",
    }
    assert [s["model_name"] for s in body["sub_job_configs"][2:]] == ["Qwen/Qwen3.8-27B"] * 2
    assert all("source_checkpoint_info" not in s for s in body["sub_job_configs"][1:])
    assert client.loads == []
    # The sampler serves the restored policy before the first rollout.
    kinds = [op[0] for op in client.ops]
    assert kinds.index("sync") < kinds.index("generate")
    # Steps 2 and 3 run again, at the same learning rates and on the same questions.
    assert _trained_steps(logged) == [2, 3]
    assert client.learning_rates == first.learning_rates[2:]
    assert len(client.frames) == 2
    for resumed, original in zip(client.frames, first.frames[2:]):
        assert torch.equal(resumed["kwargs"]["input_ids"], original["kwargs"]["input_ids"])
    assert [m["progress/step"] for s, m in logged if "progress/step" in m] == [2, 3]
    assert first_logged and sorted(client.cancelled) == ["judge-job", "student-job-2"]
    # The record of step 4 is set aside, and the resumed run records its own step 4.
    state = json.loads((tmp_path / "run_state.json").read_text())
    assert [(r["step"], r["job_id"]) for r in state["records"]] == [(2, "student-job"), (4, "student-job-2")]
    assert [(r["step"], r["job_id"]) for r in state["superseded"]] == [(4, "student-job")]


def test_resume_latest_after_a_resume_picks_the_resumed_jobs_checkpoint(monkeypatch, tmp_path):
    constant = {"lr_schedule": "constant", "warmup_steps": 0}
    _first_run(monkeypatch, tmp_path, **constant)
    _patch_runner(monkeypatch, _SameJobResumeClient(student_id="student-job-2"))
    runner._train(_ResumeConfig(log_path=str(tmp_path), resume=2, **constant), _two_domain_task())

    client = _SameJobResumeClient(student_id="student-job-3")
    logged = _patch_runner(monkeypatch, client)
    runner._train(_ResumeConfig(log_path=str(tmp_path), resume="latest", max_steps=6, **constant), _two_domain_task())

    # The first job's step 4 was set aside by the first resume; the latest is the second job's step 4.
    assert _sub(client.bodies[0], "training")["source_checkpoint_info"] == {
        "checkpoint_id": "cp_student-job-2-1",
        "source_job_id": "student-job-2",
    }
    assert _trained_steps(logged) == [4, 5]
    state = json.loads((tmp_path / "run_state.json").read_text())
    assert [(r["step"], r["job_id"]) for r in state["records"]] == [
        (2, "student-job"),
        (4, "student-job-2"),
        (6, "student-job-3"),
    ]


def test_metrics_of_a_resumed_run_continue_at_the_right_step_with_evaluations(monkeypatch, tmp_path):
    _first_run(monkeypatch, tmp_path)

    client = _SameJobResumeClient(student_id="student-job-2")
    logged = _patch_runner(monkeypatch, client)
    runner._train(_ResumeConfig(log_path=str(tmp_path), resume=2, eval_every=3), _two_domain_task())

    evaluated = [step for step, metrics in logged if "test/correct" in metrics]
    # Step 3 is the next multiple of eval_every; the final evaluation is logged at max_steps.
    assert evaluated == [3, 4]
    assert not [m for _, m in logged if any(k.startswith("teacher/") and "/test/" in k for k in m)]


# --- resume into an attached job ------------------------------------------------------


def test_resume_into_the_running_student_job_loads_the_checkpoint(monkeypatch, tmp_path):
    first, _ = _first_run(monkeypatch, tmp_path)

    client = _SameJobResumeClient(samplers={"student-job": 3})
    logged = _patch_runner(monkeypatch, client)
    runner._train(_ResumeConfig(log_path=str(tmp_path), resume="cp_student-job-1", job_id="student-job"), _two_domain_task())

    assert client.created == ["judge-job"] and client.cancelled == ["judge-job"]
    # Its own checkpoint: no source job.
    assert client.loads == [("student-job", "cp_student-job-1", None)]
    kinds = [op[0] for op in client.ops]
    assert kinds[:2] == ["load", "sync"] and kinds.index("sync") < kinds.index("generate")
    assert _trained_steps(logged) == [2, 3]
    assert client.learning_rates == first.learning_rates[2:]


def test_an_attached_job_loads_a_checkpoint_from_the_job_that_saved_it(monkeypatch, tmp_path):
    _first_run(monkeypatch, tmp_path)

    client = _SameJobResumeClient(student_id="other-job", samplers={"other-job": 3})
    _patch_runner(monkeypatch, client)
    runner._train(_ResumeConfig(log_path=str(tmp_path), resume=2, job_id="other-job"), _two_domain_task())

    assert client.loads == [("other-job", "cp_student-job-1", "student-job")]
    assert client.steps == ["other-job"] * 2


# --- the separate layout --------------------------------------------------------------


def test_a_separate_layout_resume_reattaches_a_running_teacher_and_recreates_the_other(monkeypatch, tmp_path):
    client = _SeparateResumeClient()
    _patch_runner(monkeypatch, client)
    runner._train(_ResumeConfig(teacher_layout="separate", log_path=str(tmp_path)), _two_domain_task())
    assert client.created == ["student-job", "teacher-job-0", "teacher-job-1", "judge-job"]

    client = _SeparateResumeClient(
        student_id="student-job-2", teacher_values={"teacher-job-0": -1.0, "teacher-job-1": -2.0}
    )
    _patch_runner(monkeypatch, client)
    teachers = [{"domain": "a", "job_id": "teacher-job-0"}, {"domain": "b"}]
    runner._train(
        _ResumeConfig(teacher_layout="separate", teachers=teachers, log_path=str(tmp_path), resume=2),
        _two_domain_task(),
    )

    # The 'a' teacher is attached; the student and the 'b' teacher are new jobs.
    assert client.created == ["student-job-2", "teacher-job-0", "judge-job"]
    assert sorted(client.cancelled) == ["judge-job", "student-job-2", "teacher-job-0"]
    student = client.bodies[0]
    assert len(student["sub_job_configs"]) == 2
    assert _sub(student, "training")["source_checkpoint_info"]["source_job_id"] == "student-job"
    assert client.steps == ["student-job-2"] * 2


def test_a_resume_may_change_the_layout_into_a_new_job(monkeypatch, tmp_path):
    _first_run(monkeypatch, tmp_path)

    client = _SeparateResumeClient(student_id="student-job-2")
    _patch_runner(monkeypatch, client)
    runner._train(_ResumeConfig(teacher_layout="separate", log_path=str(tmp_path), resume=2), _two_domain_task())

    assert client.created == ["student-job-2", "teacher-job-0", "teacher-job-1", "judge-job"]
    assert client.steps == ["student-job-2"] * 2


# --- refused resumes ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"teachers": [{"domain": "a"}, {"domain": "b", "teacher": "Qwen/Qwen3.5-4B"}]}, r"teachers: saved"),
        (
            {"teachers": [{"domain": "a"}, {"domain": "b", "checkpoint_id": "cp_t", "source_job_id": "rl"}]},
            r"teachers: saved",
        ),
        ({"teachers": [{"domain": "b"}, {"domain": "a"}]}, r"teachers: saved"),
        ({"questions_per_step": 2}, r"data.questions_per_step: saved 4, now 2"),
        ({"seed": 1}, r"data.seed: saved 0, now 1"),
        ({"peak_lr": 3e-6}, r"schedule.peak_lr"),
        ({"max_steps": 6}, r"schedule.max_steps: saved 4, now 6"),
        ({"student": "Qwen/Qwen3.5-4B"}, r"student.model"),
    ],
)
def test_a_resume_with_other_teachers_or_settings_is_refused_before_any_job(monkeypatch, tmp_path, overrides, message):
    _first_run(monkeypatch, tmp_path)
    client = _SameJobResumeClient(student_id="student-job-2")
    _patch_runner(monkeypatch, client)

    with pytest.raises(checkpoints.ResumeError, match=message):
        runner._train(_ResumeConfig(log_path=str(tmp_path), resume=2, **overrides), _two_domain_task())
    assert client.created == []


def test_a_constant_schedule_can_be_extended(monkeypatch, tmp_path):
    _first_run(monkeypatch, tmp_path, lr_schedule="constant", warmup_steps=0)
    client = _SameJobResumeClient(student_id="student-job-2")
    logged = _patch_runner(monkeypatch, client)

    runner._train(
        _ResumeConfig(log_path=str(tmp_path), resume="latest", max_steps=6, lr_schedule="constant", warmup_steps=0),
        _two_domain_task(),
    )

    assert _trained_steps(logged) == [4, 5]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"resume": 4}, "the checkpoint of step 4 is at or past max_steps 4"),
        ({"resume": 3}, r"no checkpoint record with step 3 \(have \['2', '4'\]\)"),
        ({"resume": "latest", "resume_source_job_id": "someone-else"}, "no checkpoint saved by job someone-else"),
    ],
)
def test_an_unusable_resume_point_is_refused_before_any_job(monkeypatch, tmp_path, overrides, message):
    _first_run(monkeypatch, tmp_path)
    client = _SameJobResumeClient(student_id="student-job-2")
    _patch_runner(monkeypatch, client)

    with pytest.raises(checkpoints.ResumeError, match=message):
        runner._train(_ResumeConfig(log_path=str(tmp_path), **overrides), _two_domain_task())
    assert client.created == []


def test_a_resume_without_run_state_is_refused(monkeypatch, tmp_path):
    client = _SameJobResumeClient()
    _patch_runner(monkeypatch, client)

    with pytest.raises(checkpoints.ResumeError, match="no run state at .*run_state.json"):
        runner._train(_ResumeConfig(log_path=str(tmp_path), resume="latest"), _two_domain_task())
    assert client.created == []


def test_a_student_file_with_its_own_starting_checkpoint_cannot_resume_into_a_new_job(monkeypatch, tmp_path):
    _first_run(monkeypatch, tmp_path)
    body = runner.job_bodies(_ResumeConfig())["student"]
    _sub(body, "training")["source_checkpoint_info"] = {"checkpoint_id": "cp_sft", "source_job_id": "sft"}
    path = tmp_path / "student.json"
    path.write_text(json.dumps(body))
    _patch_runner(monkeypatch, _SameJobResumeClient(student_id="student-job-2"))

    with pytest.raises(ValueError, match="already sets source_checkpoint_info"):
        runner._train(_ResumeConfig(log_path=str(tmp_path), resume=2, job_config=str(path)), _two_domain_task())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"save_every": -1}, "save_every must be a non-negative integer"),
        ({"save_every": True}, "save_every must be a non-negative integer"),
        ({"resume": ""}, "got an empty string"),
        ({"resume": "0"}, "resume step must be at least 1"),
        ({"resume_source_job_id": "job"}, "set resume too"),
    ],
)
def test_validate_config_rejects_unusable_checkpoint_settings(overrides, message):
    with pytest.raises(ValueError, match=message):
        runner.validate_config(_ResumeConfig(**overrides))


def test_the_multi_teacher_entrypoint_exposes_checkpoints_and_resume():
    pytest.importorskip("chz")
    from recipes.distillation.multi_teacher import train as entry

    config = entry.Config(config="unused")
    assert (config.save_every, config.resume, config.resume_source_job_id) == (0, None, None)
    runner.validate_config(entry.Config(config="unused", save_every=10, resume="latest", resume_source_job_id="j"))
