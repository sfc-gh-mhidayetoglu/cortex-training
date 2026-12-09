# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multi-teacher routing: several task domains, each scored by its own frozen teacher.

A :class:`MultiDomainTask` combines tasks, one per domain, behind the single
task interface the runner plays episodes with; every problem it loads carries
its domain, and so does every episode played on it. Each step's batch draws
from the domains in proportion to their weights. At scoring time
:func:`score_by_domain` groups the episodes by domain, sends each group to its
domain's teacher job (all teachers at once), and puts the scores back in the
original episode order. The server never learns which teacher produced a row:
the routing is entirely on this side.

A :class:`TeacherSpec` describes one domain's teacher: a catalog model, a job
body file, or a running job to attach to, optionally initialized from weights
on a stage.
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
import re
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from recipes.distillation.episodes import Episode
from recipes.distillation.episodes import agent_teacher_logprobs
from recipes.distillation.episodes import episode_metrics
from recipes.distillation.episodes import teacher_scoring_inputs
from recipes.distillation.teacher import clipped_fraction
from recipes.distillation.teacher import reverse_kl_estimates
from recipes.distillation.teacher import score_with_teachers

# Domain names appear in metric names and job record file names.
_DOMAIN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
# "test" would read as the evaluation prefix in teacher/<domain>/... metrics.
_RESERVED_DOMAINS = frozenset({"test"})


@dataclasses.dataclass(frozen=True)
class TeacherSpec:
    """One domain's frozen teacher.

    The job comes from ``job_config`` (a create-job JSON file used as is) or
    from the catalog model ``teacher``; with neither, the run's ``teacher=``.
    ``job_id`` attaches to a running job the body describes instead of creating
    one. ``external_stage_path`` starts the teacher from weights on a stage, and
    ``checkpoint_id`` from a weights-only checkpoint saved by Cortex Training in
    job ``source_job_id`` (both become the sampling sub-job's
    ``source_checkpoint_info``); ``tokenizer`` then names a local directory or
    hub id holding those weights' tokenizer, for the shared-tokenizer check.
    ``context``, ``max_seq_len`` and ``gpus`` size a catalog teacher and default
    to the run's ``teacher_context=``, ``teacher_max_seq_len=`` and
    ``teacher_gpus=``. ``weight`` is the domain's share of each step's questions;
    with no weights, domains are sampled in proportion to their training sets.
    """

    domain: str
    teacher: str | None = None
    job_id: str | None = None
    job_config: str | None = None
    external_stage_path: str | None = None
    checkpoint_id: str | None = None
    source_job_id: str | None = None
    tokenizer: str | None = None
    context: str | None = None
    max_seq_len: int | None = None
    gpus: int | None = None
    weight: float | None = None

    @property
    def role(self) -> str:
        """The job's name in the runner's job set."""
        return f"teacher/{self.domain}"

    @property
    def source_checkpoint_info(self) -> dict[str, str] | None:
        """The weights the teacher's sampling sub-job starts from, or None for the model's own."""
        if self.external_stage_path is not None:
            return {"external_stage_path": self.external_stage_path}
        if self.checkpoint_id is not None:
            info = {"checkpoint_id": self.checkpoint_id}
            if self.source_job_id is not None:
                info["source_job_id"] = self.source_job_id
            return info
        return None


_SPEC_FIELDS = {f.name for f in dataclasses.fields(TeacherSpec)}


def _spec_from_mapping(entry: Any, index: int) -> TeacherSpec:
    if not isinstance(entry, Mapping):
        raise ValueError(f"teachers[{index}] must be an object, got {type(entry).__name__}")
    unknown = sorted(set(entry) - _SPEC_FIELDS)
    if unknown:
        raise ValueError(f"teachers[{index}] has unknown keys {unknown}; known: {sorted(_SPEC_FIELDS)}")
    if "domain" not in entry:
        raise ValueError(f"teachers[{index}] needs a 'domain'")
    return TeacherSpec(**entry)


def load_teacher_specs(
    value: str | Sequence[Mapping[str, Any] | TeacherSpec],
    search_dirs: Sequence[Path] = (),
) -> list[TeacherSpec]:
    """Teacher specs from a JSON file, an inline JSON string, or a list.

    The JSON is a list of teacher objects, or ``{"teachers": [...]}``. A
    relative file path is also looked up in ``search_dirs``.
    """
    entries: Any = value
    if isinstance(value, str):
        text = value.strip()
        if text.startswith(("[", "{")):
            entries = json.loads(text)
        else:
            path = Path(text).expanduser()
            candidates = [path] + [Path(d) / path for d in search_dirs if not path.is_absolute()]
            found = next((p for p in candidates if p.is_file()), None)
            if found is None:
                raise FileNotFoundError(f"teachers file not found: {value}")
            try:
                entries = json.loads(found.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{found} is not valid JSON") from exc
    if isinstance(entries, Mapping):
        if set(entries) - {"teachers", "_comment"}:
            raise ValueError("a teachers object holds only 'teachers' (and an optional '_comment')")
        entries = entries.get("teachers")
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise ValueError("teachers must be a list of teacher objects")
    specs = [
        entry if isinstance(entry, TeacherSpec) else _spec_from_mapping(entry, i)
        for i, entry in enumerate(entries)
    ]
    validate_teacher_specs(specs)
    return specs


def validate_teacher_specs(specs: Sequence[TeacherSpec]) -> None:
    """Reject teacher specs that cannot describe one teacher per domain."""
    if not specs:
        raise ValueError("teachers must name at least one teacher")
    seen: set[str] = set()
    for spec in specs:
        where = f"teacher for domain {spec.domain!r}"
        if not isinstance(spec.domain, str) or not _DOMAIN_NAME.fullmatch(spec.domain):
            raise ValueError(
                f"domain {spec.domain!r} must be letters, digits, '_' or '-', starting with a letter or digit"
            )
        if spec.domain in _RESERVED_DOMAINS:
            raise ValueError(f"domain {spec.domain!r} is reserved")
        if spec.domain in seen:
            raise ValueError(f"domain {spec.domain!r} has more than one teacher")
        seen.add(spec.domain)
        if spec.teacher is not None and spec.job_config is not None:
            raise ValueError(f"{where}: set teacher or job_config, not both")
        if spec.external_stage_path is not None and not str(spec.external_stage_path).startswith("@"):
            raise ValueError(
                f"{where}: external_stage_path must be a fully qualified stage path starting with '@', "
                f"got {spec.external_stage_path!r}"
            )
        for name in ("checkpoint_id", "source_job_id"):
            value = getattr(spec, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{where}: {name} must be a non-empty string or null, got {value!r}")
        if spec.external_stage_path is not None and (spec.checkpoint_id or spec.source_job_id):
            raise ValueError(f"{where}: set external_stage_path or checkpoint_id/source_job_id, not both")
        if spec.source_job_id is not None and spec.checkpoint_id is None:
            raise ValueError(f"{where}: source_job_id names the job that saved checkpoint_id; set checkpoint_id too")
        for name in ("max_seq_len", "gpus"):
            value = getattr(spec, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"{where}: {name} must be a positive integer or null, got {value!r}")
        if spec.weight is not None and not (
            isinstance(spec.weight, (int, float)) and math.isfinite(spec.weight) and spec.weight > 0
        ):
            raise ValueError(f"{where}: weight must be a finite positive number or null, got {spec.weight!r}")
    weighted = [spec.weight is not None for spec in specs]
    if any(weighted) and not all(weighted):
        raise ValueError("set weight on every teacher or on none")


# --- tasks ---------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class DomainProblem:
    """A problem from one domain's task."""

    domain: str
    problem: Any


@dataclasses.dataclass(frozen=True)
class Problems:
    train: list[DomainProblem]
    eval: list[DomainProblem]


class MultiDomainTask:
    """Several tasks, one per domain, played as one task.

    Problems are :class:`DomainProblem` values, and every per-problem call
    goes to the problem's own task: the user message, its tools
    (``tools_for``, ``call_tool_for``), and its judge (``judge_prompt``,
    ``judge_verdict_for``).
    """

    def __init__(self, domains: Mapping[str, Any] | Sequence[tuple[str, Any]]):
        items = list(domains.items()) if isinstance(domains, Mapping) else list(domains)
        if not items:
            raise ValueError("a multi-domain task needs at least one domain")
        names = [name for name, _ in items]
        if len(set(names)) != len(names):
            raise ValueError(f"domain names must be unique, got {names}")
        self._tasks = dict(items)
        self.name = "+".join(f"{name}:{task.name}" for name, task in items)
        self.train_sizes: dict[str, int] = {}

    @property
    def domains(self) -> list[str]:
        return list(self._tasks)

    @property
    def tools(self) -> list:
        """The first domain's tools; per-problem calls use :meth:`tools_for`."""
        return next(iter(self._tasks.values())).tools

    def task(self, domain: str) -> Any:
        return self._tasks[domain]

    def domain_of(self, problem: DomainProblem) -> str:
        return problem.domain

    def load(self, *, seed: int, n_eval: int) -> Problems:
        train: list[DomainProblem] = []
        evaluation: list[DomainProblem] = []
        for name, task in self._tasks.items():
            problems = task.load(seed=seed, n_eval=n_eval)
            train += [DomainProblem(name, p) for p in problems.train]
            evaluation += [DomainProblem(name, p) for p in problems.eval]
            self.train_sizes[name] = len(problems.train)
        return Problems(train=train, eval=evaluation)

    def user_message(self, problem: DomainProblem) -> str:
        return self._tasks[problem.domain].user_message(problem.problem)

    def tools_for(self, problem: DomainProblem) -> list:
        return self._tasks[problem.domain].tools

    def call_tool_for(self, problem: DomainProblem, name: str, arguments: dict) -> str:
        return self._tasks[problem.domain].call_tool(name, arguments)

    def call_tool(self, name: str, arguments: dict) -> str:
        raise TypeError("a multi-domain task runs tools per problem; use call_tool_for")

    def judge_prompt(self, problem: DomainProblem, response: str) -> str:
        return self._tasks[problem.domain].judge_prompt(problem.problem, response)

    def judge_verdict_for(self, problem: DomainProblem, text: str) -> float:
        return self._tasks[problem.domain].judge_verdict(text)

    def judge_verdict(self, text: str) -> float:
        raise TypeError("a multi-domain task judges per problem; use judge_verdict_for")


class SplitTask:
    """Part ``part`` of ``parts`` disjoint slices of another task's problems.

    Splits one task into several domains, for example to route halves of one
    dataset to different teachers. Problem ``i`` of the base task's training
    (and evaluation) list belongs to part ``i % parts``.
    """

    def __init__(self, task: Any, part: int, parts: int):
        if parts < 1 or not 0 <= part < parts:
            raise ValueError(f"part {part} of {parts} is out of range")
        self.base = task
        self.part = part
        self.parts = parts
        self.name = f"{task.name}[{part}/{parts}]"
        self.tools = task.tools

    def load(self, *, seed: int, n_eval: int) -> Problems:
        problems = self.base.load(seed=seed, n_eval=n_eval)
        return Problems(
            train=list(problems.train)[self.part :: self.parts],
            eval=list(problems.eval)[self.part :: self.parts],
        )

    def user_message(self, problem: Any) -> str:
        return self.base.user_message(problem)

    def call_tool(self, name: str, arguments: dict) -> str:
        return self.base.call_tool(name, arguments)

    def judge_prompt(self, problem: Any, response: str) -> str:
        return self.base.judge_prompt(problem, response)

    def judge_verdict(self, text: str) -> float:
        return self.base.judge_verdict(text)


# --- batches -------------------------------------------------------------------


def domain_quotas(weights: Mapping[Any, float], n: int) -> dict[Any, int]:
    """Split ``n`` questions across domains in proportion to ``weights`` (largest remainder)."""
    total = sum(weights.values())
    if total <= 0:
        raise ValueError(f"domain weights must sum to a positive number, got {dict(weights)}")
    exact = {domain: n * w / total for domain, w in weights.items()}
    quotas = {domain: math.floor(value) for domain, value in exact.items()}
    order = sorted(exact, key=lambda d: (quotas[d] - exact[d], list(exact).index(d)))
    for domain in order[: n - sum(quotas.values())]:
        quotas[domain] += 1
    return quotas


class DomainBatcher:
    """Each step's questions: a fixed quota per domain, cycling through each domain's shuffled pool.

    With one domain this is exactly the single-task loop: the pool is shuffled
    once, read in order, and reshuffled when the next batch would run past it.
    With several, each domain does the same with its quota, and the combined
    batch is shuffled so domains interleave.
    """

    def __init__(
        self,
        pools: Mapping[Any, Sequence[Any]],
        weights: Mapping[Any, float],
        questions_per_step: int,
        rng: random.Random,
    ):
        if set(pools) != set(weights):
            raise ValueError(f"pools {sorted(map(str, pools))} and weights {sorted(map(str, weights))} differ")
        self.quotas = domain_quotas(weights, questions_per_step)
        for domain, quota in self.quotas.items():
            if quota == 0:
                raise ValueError(
                    f"domain {domain!r} gets 0 of {questions_per_step} questions per step; "
                    "raise questions_per_step or its weight"
                )
            if quota > len(pools[domain]):
                raise ValueError(
                    f"domain {domain!r} has {len(pools[domain])} training questions, fewer than its "
                    f"{quota} questions per step"
                )
        self.rng = rng
        self.pools = {domain: list(pool) for domain, pool in pools.items()}
        for pool in self.pools.values():
            rng.shuffle(pool)
        self.cursors = {domain: 0 for domain in self.pools}

    def next(self) -> list[Any]:
        batch: list[Any] = []
        for domain, quota in self.quotas.items():
            pool = self.pools[domain]
            if self.cursors[domain] + quota > len(pool):
                self.rng.shuffle(pool)
                self.cursors[domain] = 0
            start = self.cursors[domain]
            batch += pool[start : start + quota]
            self.cursors[domain] += quota
        if len(self.pools) > 1:
            self.rng.shuffle(batch)
        return batch


# --- scoring -------------------------------------------------------------------


class TeacherWindowError(RuntimeError):
    """A sequence to score does not fit its teacher's window."""


@dataclasses.dataclass(frozen=True)
class TeacherRoute:
    """Where one domain's episodes are scored.

    ``k`` is the index of the teacher's chat format among each episode's
    formats, and ``window`` the teacher's ``max_seq_len``. ``sub_job_id`` names
    the teacher's sampling sub-job when ``job_id`` holds several (the student's
    job, with every teacher inside it); None for a teacher in its own job.
    """

    domain: str | None
    job_id: str
    k: int
    window: int
    sub_job_id: str | None = None

    @property
    def label(self) -> str:
        return "teacher" if self.domain is None else f"teacher {self.domain!r}"


def score_by_domain(
    client: Any,
    episodes: Sequence[Episode],
    routes: Sequence[TeacherRoute],
    max_prompts_per_request: int | None = None,
) -> list[list[float]]:
    """Each episode's teacher logprob per agent token, from its own domain's teacher.

    Episodes are grouped by ``Episode.domain``, every group is sent to its
    route's teacher job in one round of requests, and the scores come back in
    the order of ``episodes``. A route with no episodes this step sends nothing.
    """
    groups: dict[Any, list[int]] = {route.domain: [] for route in routes}
    if len(groups) != len(routes):
        raise ValueError("each domain needs exactly one teacher route")
    for i, e in enumerate(episodes):
        if e.domain not in groups:
            raise ValueError(f"episode {i} has domain {e.domain!r}, which no teacher scores")
        groups[e.domain].append(i)
    active: list[tuple[TeacherRoute, list[int], list[Episode]]] = []
    requests = []
    for route in routes:
        indices = groups[route.domain]
        if not indices:
            continue
        group = [episodes[i] for i in indices]
        prompts, rests = teacher_scoring_inputs(group, route.k)
        longest = max(len(p) + len(r) for p, r in zip(prompts, rests))
        if longest >= route.window:
            owner = "the teacher" if route.domain is None else f"the {route.domain!r} teacher"
            raise TeacherWindowError(
                f"a teacher sequence of {longest} tokens does not fit {owner}'s max_seq_len {route.window}"
            )
        requests.append((route.job_id, prompts, rests))
        active.append((route, indices, group))
    results = score_with_teachers(
        client,
        requests,
        max_prompts_per_request,
        labels=[route.label for route, _, _ in active],
        sub_job_ids=[route.sub_job_id for route, _, _ in active],
    )
    out: list[list[float]] = [[] for _ in episodes]
    for (route, indices, group), scores in zip(active, results):
        for i, values in zip(indices, agent_teacher_logprobs(group, scores, route.k)):
            out[i] = values
    return out


# --- metrics -------------------------------------------------------------------


def domain_metrics(
    episodes: Sequence[Episode],
    student_logprobs: Sequence[Sequence[float]],
    teacher_logprobs: Sequence[Sequence[float]],
    *,
    clip: float,
    clip_negative: float,
) -> dict[str, float]:
    """Per-domain reverse KL, clipped fraction, episode count and agent tokens of a training batch."""
    rows: dict[str, list[int]] = {}
    for i, e in enumerate(episodes):
        if e.domain is not None:
            rows.setdefault(e.domain, []).append(i)
    metrics: dict[str, float] = {}
    for domain, indices in rows.items():
        student = [student_logprobs[i] for i in indices]
        teacher = [teacher_logprobs[i] for i in indices]
        for name, value in reverse_kl_estimates(student, teacher).items():
            metrics[f"train/{domain}/{name}"] = value
        fraction = clipped_fraction(student, teacher, clip=clip, clip_negative=clip_negative)
        if fraction is not None:
            metrics[f"teacher/{domain}/clipped_fraction"] = fraction
        metrics[f"train/{domain}/sequences"] = float(len(indices))
        metrics[f"train/{domain}/agent_tokens"] = float(sum(episodes[i].agent_tokens for i in indices))
    return metrics


def episode_metrics_by_domain(prefix: str, episodes: Sequence[Episode]) -> dict[str, float]:
    """:func:`episode_metrics` for each domain's episodes, as ``<prefix>/<domain>/...``."""
    groups: dict[str, list[Episode]] = {}
    for e in episodes:
        if e.domain is not None:
            groups.setdefault(e.domain, []).append(e)
    metrics: dict[str, float] = {}
    for domain, group in groups.items():
        metrics.update(episode_metrics(f"{prefix}/{domain}", group))
    return metrics
