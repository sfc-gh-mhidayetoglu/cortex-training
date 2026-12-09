# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for multi-teacher on-policy distillation (one teacher per task domain)."""

from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import dataclass
from dataclasses import field

import pytest
import torch
from recipes.distillation import domains
from recipes.distillation import episodes as episodes_mod
from recipes.distillation import runner
from recipes.distillation import teacher as teacher_mod
from recipes.distillation.tasks import wiki_search

from tests.test_on_policy_distillation import _Config
from tests.test_on_policy_distillation import _FakeClient
from tests.test_on_policy_distillation import _patch_runner
from tests.test_on_policy_distillation import _position
from tests.test_on_policy_distillation import _Problems
from tests.test_on_policy_distillation import _Task
from tests.test_on_policy_distillation import _Tokenizer
from tests.test_on_policy_distillation import _without_think_header_for_the_student

TEACHERS = [{"domain": "a"}, {"domain": "b"}]


@dataclass
class _MultiConfig(_Config):
    teachers: object = field(default_factory=lambda: list(TEACHERS))
    peak_lr: float | None = None
    questions_per_step: int = 4
    # The entrypoint defaults to same_job (see test_teacher_layouts.py); these tests
    # cover the routing with one job per teacher.
    teacher_layout: str = "separate"


class _DomainTask(_Task):
    """A toy task whose questions name their domain and whose tool answers name it too."""

    def __init__(self, tag: str, n: int = 6):
        self.tag = tag
        self.n = n
        self.name = f"toy-{tag}"

    def load(self, *, seed, n_eval):
        questions = [wiki_search.Question(i, f"{self.tag}-q{i}", "1") for i in range(self.n)]
        return _Problems(train=questions[n_eval:], eval=questions[:n_eval])

    def call_tool(self, name, arguments):
        return f"RESULT-{self.tag.upper()}"


def _two_domain_task(n_a: int = 6, n_b: int = 6) -> domains.MultiDomainTask:
    return domains.MultiDomainTask([("a", _DomainTask("a", n_a)), ("b", _DomainTask("b", n_b))])


@dataclass
class _RoutingClient(_FakeClient):
    """Gives each teacher job its own id and its own constant logprob, and records every request."""

    teacher_values: dict = field(default_factory=lambda: {"teacher-job-0": -1.0, "teacher-job-1": -2.0})
    learning_rates: list = field(default_factory=list)
    events: list = field(default_factory=list)
    _teachers: int = 0

    def create_job_from_body(self, body):
        model = body["sub_job_configs"][0]["model_name"]
        if len(body["sub_job_configs"]) == 2:
            job_id = "student-job"
        elif "Qwen3.8" in model:
            job_id = f"teacher-job-{self._teachers}"
            self._teachers += 1
        else:
            job_id = "judge-job"
        self.created.append(job_id)
        return {"job_id": job_id}

    def generate(self, job_id, prompts, sampling_params):
        self.events.append(("generate", job_id))
        if sampling_params.get("prompt_logprobs") == 0:
            self.generated.append((job_id, prompts, sampling_params))
            value = self.teacher_values[job_id]
            results = [
                {"prompt_logprobs": [None] + [_position(t, value) for t in p[1:]], "token_ids": [0]}
                for p in prompts
            ]
            return self._request({"results": results})
        return super().generate(job_id, prompts, sampling_params)

    def poll_request(self, job_id, request_id):
        self.events.append(("poll", job_id))
        return super().poll_request(job_id, request_id)

    def step(self, job_id, learning_rate=None):
        self.learning_rates.append(learning_rate)
        return super().step(job_id, learning_rate=learning_rate)


def _decode(ids) -> str:
    return _Tokenizer().decode([int(t) for t in ids])


def _scored(client) -> dict[str, list[str]]:
    """Decoded teacher-scoring sequences by the job that received them."""
    out: dict[str, list[str]] = {}
    for job, prompts, params in client.generated:
        if params.get("prompt_logprobs") == 0:
            out.setdefault(job, []).extend(_decode(p) for p in prompts)
    return out


# --- teacher specs ---------------------------------------------------------------


def test_teacher_specs_load_from_a_file_inline_json_and_a_list(tmp_path):
    path = tmp_path / "teachers.json"
    path.write_text(json.dumps({"_comment": "x", "teachers": [{"domain": "swe", "gpus": 4}, {"domain": "dbt"}]}))

    from_file = domains.load_teacher_specs(str(path))
    inline = domains.load_teacher_specs('[{"domain": "swe", "gpus": 4}, {"domain": "dbt"}]')
    from_list = domains.load_teacher_specs([{"domain": "swe", "gpus": 4}, domains.TeacherSpec("dbt")])
    relative = domains.load_teacher_specs("teachers.json", search_dirs=[tmp_path])

    assert from_file == inline == from_list == relative
    assert [(s.domain, s.gpus, s.role) for s in from_file] == [("swe", 4, "teacher/swe"), ("dbt", None, "teacher/dbt")]


@pytest.mark.parametrize(
    ("teachers", "message"),
    [
        ([], "at least one teacher"),
        ([{"domain": "a"}, {"domain": "a"}], "more than one teacher"),
        ([{"domain": "a/b"}], "must be letters"),
        ([{"domain": "test"}], "reserved"),
        ([{"domain": "a", "teacher": "org/T", "job_config": "t.json"}], "not both"),
        ([{"domain": "a", "external_stage_path": "DB.SCHEMA.STAGE/x"}], "starting with '@'"),
        (
            [{"domain": "a", "external_stage_path": "@DB.SCHEMA.STAGE/x", "checkpoint_id": "cp_1"}],
            "external_stage_path or checkpoint_id/source_job_id, not both",
        ),
        ([{"domain": "a", "source_job_id": "job-1"}], "set checkpoint_id too"),
        ([{"domain": "a", "checkpoint_id": ""}], "checkpoint_id must be a non-empty string"),
        ([{"domain": "a", "checkpoint_id": 7}], "checkpoint_id must be a non-empty string"),
        ([{"domain": "a", "gpus": 0}], "gpus must be a positive integer"),
        ([{"domain": "a", "weight": 1.0}, {"domain": "b"}], "every teacher or on none"),
        ([{"domain": "a", "weight": -1.0}], "finite positive"),
        ([{"domain": "a", "lr": 1.0}], "unknown keys"),
        ([{"teacher": "org/T"}], "needs a 'domain'"),
        ({"teachers": [{"domain": "a"}], "extra": 1}, "holds only"),
    ],
)
def test_teacher_specs_reject_unusable_entries(teachers, message):
    with pytest.raises(ValueError, match=message):
        domains.load_teacher_specs(json.dumps(teachers))


def test_a_missing_teachers_file_is_reported():
    with pytest.raises(FileNotFoundError, match="teachers file not found"):
        domains.load_teacher_specs("does-not-exist.json")


# --- tasks and batches -------------------------------------------------------------


def test_multi_domain_task_tags_problems_and_routes_per_problem_calls():
    task = _two_domain_task()
    problems = task.load(seed=0, n_eval=2)

    assert [p.domain for p in problems.train] == ["a"] * 4 + ["b"] * 4
    assert task.train_sizes == {"a": 4, "b": 4}
    b = problems.train[-1]
    assert task.user_message(b) == "b-q5"
    assert task.call_tool_for(b, "wiki_search_pages", {}) == "RESULT-B"
    assert task.judge_verdict_for(b, "yes") == 1.0
    assert "gold=1" in task.judge_prompt(b, "x")
    with pytest.raises(TypeError, match="call_tool_for"):
        task.call_tool("wiki_search_pages", {})
    with pytest.raises(ValueError, match="unique"):
        domains.MultiDomainTask([("a", _DomainTask("a")), ("a", _DomainTask("b"))])


def test_split_task_slices_are_disjoint_and_cover_the_base_task():
    base = _DomainTask("w", n=11)
    parts = [domains.SplitTask(base, i, 3) for i in range(3)]
    loaded = [part.load(seed=0, n_eval=2) for part in parts]

    train = [q.idx for problems in loaded for q in problems.train]
    evaluation = [q.idx for problems in loaded for q in problems.eval]
    assert sorted(train) == list(range(2, 11)) and len(set(train)) == len(train)
    assert sorted(evaluation) == [0, 1]
    with pytest.raises(ValueError, match="out of range"):
        domains.SplitTask(base, 3, 3)


@pytest.mark.parametrize(
    ("weights", "n", "expected"),
    [
        ({"a": 1.0, "b": 1.0}, 4, {"a": 2, "b": 2}),
        ({"a": 1.0, "b": 2.0}, 4, {"a": 1, "b": 3}),
        ({"swe": 1024.0, "dbt": 1661.0, "cowork": 500.0}, 512, {"swe": 165, "dbt": 267, "cowork": 80}),
        ({"a": 1.0, "b": 1.0, "c": 1.0}, 2, {"a": 1, "b": 1, "c": 0}),
    ],
)
def test_domain_quotas_split_each_step_in_proportion(weights, n, expected):
    quotas = domains.domain_quotas(weights, n)
    assert quotas == expected and sum(quotas.values()) == n


def test_one_domain_batcher_reproduces_the_single_task_loop():
    pool = list(range(10))
    batcher = domains.DomainBatcher({None: pool}, {None: 1.0}, 4, random.Random(7))

    rng = random.Random(7)
    legacy = list(pool)
    rng.shuffle(legacy)
    cursor = 0
    for _ in range(6):
        if cursor + 4 > len(legacy):
            rng.shuffle(legacy)
            cursor = 0
        assert batcher.next() == legacy[cursor : cursor + 4]
        cursor += 4


def test_multi_domain_batches_keep_each_domains_quota_and_interleave():
    pools = {"a": [("a", i) for i in range(5)], "b": [("b", i) for i in range(20)]}
    batcher = domains.DomainBatcher(pools, {"a": 1.0, "b": 3.0}, 8, random.Random(0))

    batches = [batcher.next() for _ in range(10)]

    assert all(sum(d == "a" for d, _ in batch) == 2 for batch in batches)
    assert any([d for d, _ in batch] != sorted(d for d, _ in batch) for batch in batches)
    with pytest.raises(ValueError, match="'a' has 5 training questions, fewer than its 6"):
        domains.DomainBatcher(pools, {"a": 3.0, "b": 1.0}, 8, random.Random(0))
    with pytest.raises(ValueError, match="'a' gets 0 of 8 questions per step"):
        domains.DomainBatcher(pools, {"a": 1.0, "b": 100.0}, 8, random.Random(0))


# --- scoring by domain ------------------------------------------------------------


def _episode(domain, prompt, turns, header=()):
    """An episode with the student's format and two teacher formats (k=1, k=2); ``header`` lengthens k=2's prompt."""
    ids = [list(prompt), list(prompt), list(header) + list(prompt)]
    spans = [[], [], []]
    for tokens in turns:
        for k in range(3):
            spans[k].append((len(ids[k]), len(tokens)))
            ids[k].extend(tokens)
            ids[k].extend([7, 7])
    episode = episodes_mod.Episode(problem=domain, ids=ids, spans=spans, domain=domain)
    episode.logprobs = [-0.5] * episode.agent_tokens
    return episode


def test_score_by_domain_sends_each_teacher_only_its_domain_and_restores_the_order():
    client = _RoutingClient()
    episodes = [
        _episode("b", [1, 2], [[20, 21]], header=[9]),
        _episode("a", [1], [[10], [11, 12]]),
        _episode("b", [3], [[22]], header=[9]),
        _episode("a", [4, 5, 6], [[13, 14, 15]]),
    ]
    routes = [
        domains.TeacherRoute("a", "teacher-job-0", k=1, window=100),
        domains.TeacherRoute("b", "teacher-job-1", k=2, window=100),
    ]

    scores = domains.score_by_domain(client, episodes, routes, max_prompts_per_request=1)

    sent = {job: [p for j, chunk, _ in client.generated if j == job for p in chunk] for job in client.teacher_values}
    # Each teacher saw exactly its own domain's episodes, in its own chat format, in batch order.
    assert sent["teacher-job-0"] == [[1, 10, 7, 7, 11, 12], [4, 5, 6, 13, 14, 15]]
    assert sent["teacher-job-1"] == [[9, 1, 2, 20, 21], [9, 3, 22]]
    # Every request went out before any was polled, so the teachers score at the same time.
    assert [kind for kind, _ in client.events] == ["generate"] * 4 + ["poll"] * 4
    assert scores == [[-2.0, -2.0], [-1.0] * 3, [-2.0], [-1.0] * 3]


def test_score_by_domain_skips_idle_teachers_and_rejects_unrouted_domains():
    client = _RoutingClient()
    routes = [
        domains.TeacherRoute("a", "teacher-job-0", k=1, window=100),
        domains.TeacherRoute("b", "teacher-job-1", k=2, window=100),
    ]

    domains.score_by_domain(client, [_episode("a", [1], [[10]])], routes)

    assert {job for job, _, _ in client.generated} == {"teacher-job-0"}
    with pytest.raises(ValueError, match="domain 'c', which no teacher scores"):
        domains.score_by_domain(client, [_episode("c", [1], [[10]])], routes)


def test_score_by_domain_checks_each_teachers_window():
    routes = [
        domains.TeacherRoute("a", "teacher-job-0", k=1, window=100),
        domains.TeacherRoute("b", "teacher-job-1", k=2, window=5),
    ]
    episodes = [_episode("a", [1, 2, 3], [[10, 11]]), _episode("b", [1, 2, 3], [[10, 11]], header=[9])]

    with pytest.raises(domains.TeacherWindowError, match="6 tokens does not fit the 'b' teacher's max_seq_len 5"):
        domains.score_by_domain(_RoutingClient(), episodes, routes)


def test_score_with_teachers_labels_errors_by_teacher():
    client = _RoutingClient(teacher_values={"t0": -1.0, "t1": 0.5})

    with pytest.raises(ValueError, match="teacher 'b' sequence 0"):
        teacher_mod.score_with_teachers(
            client, [("t0", [[1]], [[2]]), ("t1", [[1]], [[2]])], labels=["teacher 'a'", "teacher 'b'"]
        )


def test_domain_metrics_report_kl_and_clipping_per_domain():
    episodes = [_episode("a", [1], [[10, 11]]), _episode("b", [1], [[10]]), _episode("a", [1], [[12]])]
    student = [[-0.5, -0.5], [-0.5], [-0.5]]
    teacher = [[-1.0, -1.0], [-2.0], [-1.0]]

    metrics = domains.domain_metrics(episodes, student, teacher, clip=3.0, clip_negative=1.0)

    assert metrics["train/a/kl/k1_per_token"] == pytest.approx(0.5)
    assert metrics["train/b/kl/k1_per_token"] == pytest.approx(1.5)
    assert metrics["train/b/kl/k3_per_token"] == pytest.approx(teacher_mod.reverse_kl_estimates([[-0.5]], [[-2.0]])["kl/k3_per_token"])
    assert (metrics["teacher/a/clipped_fraction"], metrics["teacher/b/clipped_fraction"]) == (0.0, 1.0)
    assert (metrics["train/a/sequences"], metrics["train/a/agent_tokens"]) == (2.0, 3.0)
    # Episodes without a domain (the single-teacher run) add no per-domain metrics.
    assert domains.domain_metrics([_episode(None, [1], [[10]])], [[-0.5]], [[-1.0]], clip=3.0, clip_negative=1.0) == {}


# --- job bodies and config ---------------------------------------------------------


def _sub(body, job_type):
    return next(sub for sub in body["sub_job_configs"] if sub["job_type"] == job_type)


def _sampler_file(tmp_path, name, model, **extra):
    path = tmp_path / f"{name}.json"
    sub = {"job_type": "sampling", "model_name": model, "inference_config": {"max_seq_len": 999, "n_gpus": 1}, **extra}
    path.write_text(json.dumps({"hardware": "H200", "sub_job_configs": [sub]}))
    return path


def test_job_bodies_build_one_teacher_job_per_domain(tmp_path):
    teachers = [
        {"domain": "a", "gpus": 4, "max_seq_len": 32768},
        {"domain": "b", "job_config": str(_sampler_file(tmp_path, "b", "org/T"))},
        {"domain": "c", "external_stage_path": "@DB.SCHEMA.MODEL_IMPORT/teacher-c"},
    ]
    bodies = runner.job_bodies(_MultiConfig(teachers=teachers))

    assert list(bodies) == ["student", "teacher/a", "teacher/b", "teacher/c", "judge"]
    a, b, c = (_sub(bodies[f"teacher/{d}"], "sampling") for d in "abc")
    assert (a["model_name"], a["inference_config"]["n_gpus"], a["inference_config"]["max_seq_len"]) == (
        "Qwen/Qwen3.8-27B",
        4,
        32768,
    )
    assert a["inference_config"]["vllm_config"]["tensor_parallel_size"] == 4
    assert b["model_name"] == "org/T" and b["inference_config"]["max_seq_len"] == 999
    # Unset sizes fall back to the run's teacher_max_seq_len= and teacher_gpus=.
    assert (c["inference_config"]["n_gpus"], c["inference_config"]["max_seq_len"]) == (2, 20480)
    assert c["source_checkpoint_info"] == {"external_stage_path": "@DB.SCHEMA.MODEL_IMPORT/teacher-c"}
    assert "source_checkpoint_info" not in a
    assert "teacher" not in bodies


def test_a_checkpoint_teacher_starts_its_sampler_from_the_checkpoint(tmp_path):
    teachers = [
        {"domain": "a", "checkpoint_id": "cp_a", "source_job_id": "trainer-a", "gpus": 1},
        {"domain": "b", "job_config": str(_sampler_file(tmp_path, "b", "org/T")), "checkpoint_id": "cp_b"},
        {"domain": "c"},
    ]
    bodies = runner.job_bodies(_MultiConfig(teachers=teachers))

    a, b, c = (_sub(bodies[f"teacher/{d}"], "sampling") for d in "abc")
    assert a["source_checkpoint_info"] == {"checkpoint_id": "cp_a", "source_job_id": "trainer-a"}
    assert a["model_name"] == "Qwen/Qwen3.8-27B" and a["inference_config"]["n_gpus"] == 1
    # Without source_job_id the server looks for the checkpoint in the teacher's own job.
    assert b["source_checkpoint_info"] == {"checkpoint_id": "cp_b"}
    assert b["model_name"] == "org/T"
    assert "source_checkpoint_info" not in c
    assert "source_checkpoint_info" not in _sub(bodies["student"], "sampling")


def test_a_checkpoint_conflicting_with_the_teacher_file_is_rejected(tmp_path):
    path = _sampler_file(tmp_path, "b", "org/T", source_checkpoint_info={"external_stage_path": "@DB.SCHEMA.STAGE/x"})
    teachers = [{"domain": "b", "job_config": str(path), "checkpoint_id": "cp", "source_job_id": "j"}]

    with pytest.raises(ValueError, match="drop the entry's checkpoint_id and source_job_id"):
        runner.job_bodies(_MultiConfig(teachers=teachers))


def test_a_stage_path_conflicting_with_the_teacher_file_is_rejected(tmp_path):
    path = _sampler_file(tmp_path, "b", "org/T", source_checkpoint_info={"checkpoint_id": "cp", "source_job_id": "j"})
    teachers = [{"domain": "b", "job_config": str(path), "external_stage_path": "@DB.SCHEMA.STAGE/x"}]

    with pytest.raises(ValueError, match="already sets source_checkpoint_info"):
        runner.job_bodies(_MultiConfig(teachers=teachers))


def test_write_job_records_names_each_domains_teacher(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "CONFIGS_DIR", tmp_path)
    teachers = [{"domain": "a"}, {"domain": "b", "job_id": "attached"}]
    config = _MultiConfig(teachers=teachers)

    paths = runner.write_job_records(config, runner.job_bodies(config))

    assert {p.name for p in paths} == {
        "qwen3.5-2b-standard-h200-full-student.json",
        "qwen3.8-27b-a-teacher.json",
        "qwen3-30b-a3b-judge.json",
    }


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"teacher_tau": 0.0, "reward_coef": 1.0}, "needs teacher_tau > 0"),
        ({"teacher_job_id": "t"}, "per teacher instead of teacher_job_id"),
        ({"teacher_job_config": "t.json"}, "per teacher instead of teacher_job_config"),
        ({"peak_lr": 0.0}, "peak_lr"),
    ],
)
def test_validate_config_rejects_unusable_multi_teacher_settings(overrides, message):
    with pytest.raises(ValueError, match=message):
        runner.validate_config(_MultiConfig(**overrides))


def test_mopd_settings_are_valid_and_reach_the_loss_config():
    config = _MultiConfig(teacher_clip=5.0, teacher_clip_negative=5.0, group_size=1, reward_coef=0.0, lr_schedule="constant", warmup_steps=0)

    runner.validate_config(config)
    block = runner.processing_block(config, global_batch_size=512)

    assert (block["config"]["teacher_clip"], block["config"]["teacher_clip_negative"]) == (5.0, 5.0)
    assert runner.lr_at(100, 2e-6, config, total_steps=250) == 2e-6


# --- end to end with a fake client ---------------------------------------------------


def _row_domain(input_ids) -> str:
    text = _decode(input_ids)
    assert ("a-q" in text) != ("b-q" in text)
    return "a" if "a-q" in text else "b"


def test_end_to_end_routes_each_domain_to_its_teacher(monkeypatch, tmp_path):
    client = _RoutingClient()
    logged = _patch_runner(monkeypatch, client)

    runner._train(_MultiConfig(log_path=str(tmp_path)), _two_domain_task())

    assert client.created == ["student-job", "teacher-job-0", "teacher-job-1", "judge-job"]
    assert sorted(client.cancelled) == ["judge-job", "student-job", "teacher-job-0", "teacher-job-1"]
    scored = _scored(client)
    assert scored["teacher-job-0"] and all("a-q" in s and "b-q" not in s for s in scored["teacher-job-0"])
    assert scored["teacher-job-1"] and all("b-q" in s and "a-q" not in s for s in scored["teacher-job-1"])
    # Each domain's tools ran for its own episodes.
    assert all("RESULT-A" in s and "RESULT-B" not in s for s in scored["teacher-job-0"])
    assert all("RESULT-B" in s and "RESULT-A" not in s for s in scored["teacher-job-1"])

    assert len(client.frames) == 2
    for frame in client.frames:
        mask = frame["context"]["loss_mask"] > 0
        shifted = frame["context"]["teacher_log_probs_shifted"]
        assert torch.equal(shifted != 0, mask)
        rows = [_row_domain(ids) for ids in frame["kwargs"]["input_ids"]]
        # 4 questions per step, 2 per domain, 2 episodes each, interleaved.
        assert sorted(rows) == ["a"] * 4 + ["b"] * 4
        for row, domain in enumerate(rows):
            expected = client.teacher_values["teacher-job-0" if domain == "a" else "teacher-job-1"]
            assert torch.all(shifted[row][mask[row]] == expected)

    trained = [m for _, m in logged if "train/kl/k1_per_token" in m]
    assert len(trained) == 2
    for m in trained:
        assert m["train/a/kl/k1_per_token"] == pytest.approx(0.5)
        assert m["train/b/kl/k1_per_token"] == pytest.approx(1.5)
        assert m["train/kl/k1_per_token"] == pytest.approx((0.5 * m["train/a/agent_tokens"] + 1.5 * m["train/b/agent_tokens"]) / m["train/agent_tokens"])
        assert (m["teacher/a/clipped_fraction"], m["teacher/b/clipped_fraction"]) == (0.0, 1.0)
        assert m["rollout/a/end_answer"] == m["rollout/b/end_answer"] == 1.0
        assert m["train/a/sequences"] == m["train/b/sequences"] == 4.0
    first_eval = next(m for _, m in logged if "test/correct" in m)
    assert {"test/a/correct", "test/b/correct", "teacher/a/test/correct", "teacher/b/test/correct"} <= set(first_eval)
    assert "teacher/test/correct" not in first_eval
    rows = [json.loads(line) for line in (tmp_path / "train_episodes.jsonl").read_text().splitlines()]
    assert {row["domain"] for row in rows} == {"a", "b"}
    assert all(row["problem"]["domain"] == row["domain"] for row in rows)


def test_teacher_evaluation_uses_each_teachers_own_domain(monkeypatch, tmp_path):
    _patch_runner(monkeypatch, _RoutingClient())
    runner._train(_MultiConfig(log_path=str(tmp_path), max_steps=1, eval_every=0), _two_domain_task())
    assert not (tmp_path / "teacher_eval_episodes.jsonl").exists()

    _patch_runner(monkeypatch, _RoutingClient())
    runner._train(_MultiConfig(log_path=str(tmp_path), max_steps=1), _two_domain_task())
    rows = [json.loads(line) for line in (tmp_path / "teacher_eval_episodes.jsonl").read_text().splitlines()]
    assert sorted(row["domain"] for row in rows) == ["a", "a", "b", "b"]


def test_domain_weights_set_each_steps_questions(monkeypatch, tmp_path):
    client = _RoutingClient()
    _patch_runner(monkeypatch, client)
    teachers = [{"domain": "a", "weight": 1.0}, {"domain": "b", "weight": 3.0}]

    runner._train(
        _MultiConfig(teachers=teachers, group_size=1, log_path=str(tmp_path), eval_every=0),
        _two_domain_task(n_a=6, n_b=10),
    )

    for frame in client.frames:
        rows = [_row_domain(ids) for ids in frame["kwargs"]["input_ids"]]
        assert sorted(rows) == ["a", "b", "b", "b"]


def test_attached_teachers_are_left_running_and_get_their_domains_episodes(monkeypatch, tmp_path):
    client = _RoutingClient(teacher_values={"attached-a": -1.0, "teacher-job-0": -2.0})
    _patch_runner(monkeypatch, client)
    teachers = [{"domain": "a", "job_id": "attached-a"}, {"domain": "b"}]

    runner._train(_MultiConfig(teachers=teachers, log_path=str(tmp_path)), _two_domain_task())

    assert client.created == ["student-job", "teacher-job-0", "judge-job"]
    assert sorted(client.cancelled) == ["judge-job", "student-job", "teacher-job-0"]
    scored = _scored(client)
    assert all("a-q" in s for s in scored["attached-a"]) and all("b-q" in s for s in scored["teacher-job-0"])


def test_mopd_style_run_trains_on_the_teacher_term_alone(monkeypatch, tmp_path):
    client = _RoutingClient()
    _patch_runner(monkeypatch, client)

    runner._train(
        _MultiConfig(
            teacher_clip=5.0,
            teacher_clip_negative=5.0,
            group_size=1,
            reward_coef=0.0,
            lr_schedule="constant",
            warmup_steps=0,
            peak_lr=2e-6,
            log_path=str(tmp_path),
        ),
        _two_domain_task(),
    )

    assert client.learning_rates == [2e-6, 2e-6]
    for frame in client.frames:
        assert torch.equal(frame["context"]["advantages"], torch.zeros_like(frame["context"]["loss_mask"]))
        assert frame["processing"]["config"]["teacher_clip_negative"] == 5.0


# --- single-teacher compatibility -----------------------------------------------------


def _traffic(client) -> dict:
    return {
        "scored": [(prompts, params) for _, prompts, params in client.generated if params.get("prompt_logprobs") == 0],
        "frames": [
            {
                "input_ids": f["kwargs"]["input_ids"],
                "loss_mask": f["context"]["loss_mask"],
                "advantages": f["context"]["advantages"],
                "teacher": f["context"]["teacher_log_probs_shifted"],
                "processing": f["processing"],
            }
            for f in client.frames
        ],
    }


def test_one_domain_trains_exactly_like_the_single_teacher_run(monkeypatch, tmp_path):
    single = _RoutingClient(teacher_values={"teacher-job-0": -1.0})
    _patch_runner(monkeypatch, single)
    runner._train(_Config(log_path=str(tmp_path / "single"), questions_per_step=2), _Task())

    routed = _RoutingClient(teacher_values={"teacher-job-0": -1.0})
    _patch_runner(monkeypatch, routed)
    runner._train(
        _MultiConfig(teachers=[{"domain": "all"}], log_path=str(tmp_path / "routed"), questions_per_step=2),
        domains.MultiDomainTask([("all", _Task())]),
    )

    a, b = _traffic(single), _traffic(routed)
    assert a["scored"] == b["scored"]
    assert len(a["frames"]) == len(b["frames"]) == 2
    for x, y in zip(a["frames"], b["frames"]):
        assert x["processing"] == y["processing"]
        for key in ("input_ids", "loss_mask", "advantages", "teacher"):
            assert torch.equal(x[key], y[key]), key


def test_the_single_teacher_run_logs_no_domains(monkeypatch, tmp_path):
    client = _FakeClient()
    logged = _patch_runner(monkeypatch, client)

    runner._train(_Config(log_path=str(tmp_path)), _Task())

    keys = {key for _, metrics in logged for key in metrics}
    assert {"train/kl/k1_per_token", "teacher/clipped_fraction", "teacher/test/correct"} <= keys
    per_domain = re.compile(r"^(rollout|test)/[^/]+/|^train/(?!kl/)[^/]+/|^teacher/(?!test/)[^/]+/")
    assert not [key for key in keys if per_domain.match(key)]
    rows = [json.loads(line) for line in (tmp_path / "train_episodes.jsonl").read_text().splitlines()]
    assert not any("domain" in row for row in rows)


# --- validation per teacher, before any job --------------------------------------------


class _OtherVocab(_Tokenizer):
    def get_vocab(self):
        return {"y": 0}


def test_a_teacher_with_another_tokenizer_is_rejected_by_domain(monkeypatch, tmp_path):
    client = _RoutingClient()
    _patch_runner(monkeypatch, client, tokenizer_for=lambda name: _OtherVocab() if name == "org/other-tok" else _Tokenizer())
    teachers = [{"domain": "a"}, {"domain": "b", "tokenizer": "org/other-tok"}]

    with pytest.raises(ValueError, match=r"the 'b' teacher \(Qwen/Qwen3.8-27B\): student and teacher tokenizers differ"):
        runner._train(_MultiConfig(teachers=teachers, log_path=str(tmp_path)), _two_domain_task())
    assert client.created == []


def test_a_teacher_whose_template_breaks_tool_turns_is_rejected_by_domain(monkeypatch, tmp_path):
    class _NoToolTemplate(_Tokenizer):
        def apply_chat_template(self, messages, tools=None, **kwargs):
            return super().apply_chat_template([m for m in messages if m["role"] != "tool"], tools=tools, **kwargs)

    client = _RoutingClient()
    _patch_runner(monkeypatch, client, tokenizer_for=lambda name: _NoToolTemplate() if name == "org/odd" else _Tokenizer())
    teachers = [{"domain": "a", "tokenizer": "org/odd"}, {"domain": "b"}]

    with pytest.raises(ValueError, match="the 'a' teacher .*appended tool turns do not match"):
        runner._train(_MultiConfig(teachers=teachers, log_path=str(tmp_path)), _two_domain_task())
    assert client.created == []


def test_each_teachers_window_must_cover_its_domains_conversations(monkeypatch, tmp_path):
    client = _RoutingClient()
    _patch_runner(monkeypatch, client, tokenizer_for=_without_think_header_for_the_student)
    teachers = [{"domain": "a"}, {"domain": "b", "max_seq_len": 16385}]

    with pytest.raises(ValueError, match="'b' teacher max_seq_len 16385 must exceed"):
        runner._train(_MultiConfig(teachers=teachers, log_path=str(tmp_path)), _two_domain_task())
    assert client.created == []

    runner._train(_MultiConfig(log_path=str(tmp_path)), _two_domain_task())
    assert client.steps == ["student-job", "student-job"]


@pytest.mark.parametrize(
    ("task", "message"),
    [
        (_Task(), "needs a multi-domain task"),
        (domains.MultiDomainTask([("a", _DomainTask("a")), ("c", _DomainTask("c"))]), "must match the teachers' domains"),
    ],
)
def test_the_task_domains_must_match_the_teachers(monkeypatch, tmp_path, task, message):
    client = _RoutingClient()
    _patch_runner(monkeypatch, client)

    with pytest.raises(ValueError, match=message):
        runner._train(_MultiConfig(log_path=str(tmp_path)), task)
    assert client.created == []


def test_a_domain_too_small_for_its_share_fails_before_any_job(monkeypatch, tmp_path):
    client = _RoutingClient()
    _patch_runner(monkeypatch, client)
    teachers = [{"domain": "a", "weight": 3.0}, {"domain": "b", "weight": 1.0}]

    with pytest.raises(ValueError, match="'a' has 2 training questions, fewer than its 3"):
        runner._train(_MultiConfig(teachers=teachers, log_path=str(tmp_path)), _two_domain_task(n_a=4, n_b=10))
    assert client.created == []


@pytest.mark.parametrize(
    ("training", "message"),
    [
        ({"ep_size": 1}, None),
        ({}, None),
        ({"ep_size": 8, "model_options": {"lm_head": {"cross_entropy": False}}}, None),
        ({"ep_size": 8, "prime_rl": {"fused_cross_entropy": False}}, None),
        ({"ep_size": 8}, "set training_config.model_options.lm_head.cross_entropy=false"),
        ({"ep_size": 8, "model_options": {"lm_head": {"cross_entropy": "liger"}}}, "cross_entropy=false"),
        (
            {"ep_size": 8, "model_options": {"lm_head": {"cross_entropy": False}}, "prime_rl": {"fused_cross_entropy": True}},
            "disagree",
        ),
    ],
)
def test_per_token_logprob_errors(training, message):
    errors = runner.per_token_logprob_errors(training)
    if message is None:
        assert errors == []
    else:
        assert len(errors) == 1 and message in errors[0]


def test_an_expert_parallel_student_with_the_fused_head_fails_before_any_job(monkeypatch, tmp_path):
    client = _RoutingClient()
    _patch_runner(monkeypatch, client)
    path = tmp_path / "student.json"
    model = _MultiConfig().student
    path.write_text(
        json.dumps(
            {
                "hardware": "H200",
                "sub_job_configs": [
                    {
                        "job_type": "training",
                        "model_name": model,
                        "training_config": {"n_gpus": 8, "ep_size": 8, "max_seq_len": 4096, "optimizer": {"lr": 1e-6}},
                    },
                    {"job_type": "sampling", "model_name": model, "inference_config": {"n_gpus": 1, "max_seq_len": 4096}},
                ],
            }
        )
    )

    with pytest.raises(ValueError, match="cannot run the grpo loss: with ep_size 8"):
        runner._train(_MultiConfig(job_config=str(path), log_path=str(tmp_path)), _two_domain_task())
    assert client.created == []


@pytest.fixture
def restore_root_logging():
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    for handler in root.handlers[:]:
        if handler not in handlers:
            root.removeHandler(handler)
            handler.close()
    root.handlers[:] = handlers
    root.setLevel(level)


def test_created_job_ids_reach_the_log_before_the_jobs_run(monkeypatch, tmp_path, restore_root_logging):
    client = _RoutingClient()
    # setup_logging (patched out here) only runs once every job is up; the ids must be logged earlier.
    _patch_runner(monkeypatch, client)

    runner.train(_MultiConfig(log_path=str(tmp_path), max_steps=1, eval_every=0), _two_domain_task())

    log = (tmp_path / "logs.log").read_text()
    for role, job_id in [("student", "student-job"), ("teacher/a", "teacher-job-0"), ("teacher/b", "teacher-job-1")]:
        assert f"created {role} job {job_id}; waiting for workers" in log


# --- entrypoint -------------------------------------------------------------------------


def test_entrypoint_splits_wiki_search_across_the_example_teachers(monkeypatch):
    pytest.importorskip("chz")
    from recipes.distillation.multi_teacher import train as entry

    captured = {}
    monkeypatch.setattr(entry, "train", lambda config, task: captured.update(config=config, task=task))
    config = entry.Config(config="unused")
    entry.main(config)

    task = captured["task"]
    assert task.domains == ["wiki-a", "wiki-b"]
    assert [type(task.task(d)).__name__ for d in task.domains] == ["SplitTask", "SplitTask"]
    assert task.task("wiki-a").base is task.task("wiki-b").base
    assert [(t.part, t.parts) for t in map(task.task, task.domains)] == [(0, 2), (1, 2)]
    runner.validate_config(config)
    bodies = runner.job_bodies(config)
    assert list(bodies) == ["student", "teacher/wiki-a", "teacher/wiki-b", "judge"]
    assert {_sub(bodies[f"teacher/{d}"], "sampling")["model_name"] for d in task.domains} == {"Qwen/Qwen3.8-27B"}


def test_the_entrypoint_exposes_the_trust_region(monkeypatch):
    pytest.importorskip("chz")
    from recipes.distillation.multi_teacher import train as entry

    assert runner.loss_controls(entry.Config(config="unused")) == {}
    config = entry.Config(
        config="unused",
        trust_region=True,
        prob_diff_mask_max_neg=0.3,
        teacher_clip=5.0,
        teacher_clip_negative=5.0,
    )
    runner.validate_config(config)

    loss = runner.processing_block(config, global_batch_size=32)["config"]
    assert {key: loss[key] for key in ("teacher_tau", "teacher_clip", "teacher_clip_negative")} == {
        "teacher_tau": 1.0,
        "teacher_clip": 5.0,
        "teacher_clip_negative": 5.0,
    }
    assert {key: loss[key] for key in runner.TRUST_REGION_DEFAULTS} == {
        "is_weight_clip_max": 1e4,
        "prob_diff_mask_max_neg": 0.3,
        "log_ratio_sq_coef": 1e-3,
    }
    assert loss["use_cispo_loss"] is True


def test_domain_tasks_give_each_teacher_its_own_task_and_split_shared_ones(monkeypatch):
    pytest.importorskip("chz")
    from recipes.distillation.multi_teacher import train as entry

    teachers = json.dumps([{"domain": "math"}, {"domain": "wiki-a"}, {"domain": "wiki-b"}])
    config = entry.Config(config="unused", teachers=teachers, domain_tasks="gsm8k-calculator, wiki-search,wiki-search")

    task = entry.domain_task(config)

    assert task.domains == ["math", "wiki-a", "wiki-b"]
    assert type(task.task("math")).__name__ == "Gsm8kCalculatorTask"
    assert [(t.part, t.parts) for t in (task.task("wiki-a"), task.task("wiki-b"))] == [(0, 2), (1, 2)]
    assert task.task("wiki-a").base is task.task("wiki-b").base
    assert task.tools_for(domains.DomainProblem("math", None))[0]["function"]["name"] == "calculate"


@pytest.mark.parametrize(
    ("domain_tasks", "message"),
    [("wiki-search", "names 1 tasks for 2 teachers"), ("wiki-search,chess", r"unknown tasks \['chess'\]")],
)
def test_domain_tasks_must_name_a_known_task_per_teacher(domain_tasks, message):
    pytest.importorskip("chz")
    from recipes.distillation.multi_teacher import train as entry

    with pytest.raises(ValueError, match=message):
        entry.domain_task(entry.Config(config="unused", domain_tasks=domain_tasks))


# --- gsm8k-calculator -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("48 + 48/2", "72"), ("1,200 * 3", "3600"), ("(5 - 2) ** 2 % 4", "1"), ("7 / 2", "3.5"), ("-3 // 2", "-2")],
)
def test_calculate_evaluates_arithmetic(expression, expected):
    from recipes.distillation.tasks import gsm8k_calculator

    assert gsm8k_calculator.calculate(expression) == expected


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"expression": "__import__('os')"}, "unsupported expression element"),
        ({"expression": "2 ** 1000"}, "exponent 1000 is larger"),
        ({"expression": "1 / 0"}, "division by zero"),
        ({"expression": "1 +"}, "Error:"),
        ({}, "requires the argument 'expression'"),
    ],
)
def test_calculator_errors_come_back_as_text(arguments, message):
    from recipes.distillation.tasks import gsm8k_calculator

    text = gsm8k_calculator.Gsm8kCalculatorTask().call_tool("calculate", arguments)
    assert text.startswith("Error:") and message in text


def test_gsm8k_loads_train_and_a_fixed_test_sample_with_final_answers(monkeypatch):
    pytest.importorskip("datasets")
    from recipes.distillation.tasks import gsm8k_calculator

    def fake_load_dataset(name, config, split, revision):
        assert (name, config, revision) == (gsm8k_calculator.DATASET, "main", gsm8k_calculator.REVISION)
        return [{"question": f"{split} q{i}", "answer": f"work\n#### 1,00{i}"} for i in range(5)]

    monkeypatch.setattr("datasets.load_dataset", fake_load_dataset)
    task = gsm8k_calculator.Gsm8kCalculatorTask()

    problems = task.load(seed=0, n_eval=2)

    assert len(problems.train) == 5 and len(problems.eval) == 2
    assert {q.question.split()[0] for q in problems.train} == {"train"}
    assert {q.question.split()[0] for q in problems.eval} == {"test"}
    assert {q.answer for q in problems.train} == {f"100{i}" for i in range(5)}
    assert problems == task.load(seed=0, n_eval=2)
    prompt = task.judge_prompt(problems.eval[0], "The answer is 1001.")
    assert problems.eval[0].answer in prompt and "The answer is 1001." in prompt
    assert task.judge_verdict("Yes") == 1.0 and task.judge_verdict("no") == 0.0
