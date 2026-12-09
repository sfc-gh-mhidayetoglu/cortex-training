# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reusable on-policy distillation runner for multi-turn tool-use tasks.

The student (training + sampling sub-jobs) plays episodes: it calls the task's
tools until it gives a final answer. A frozen teacher (a separate sampling-only
job) scores every token the student wrote, in one prefill over the same
conversation in the teacher's chat format. Each episode is one training
sequence whose loss covers only the student's own tokens; tool results are
context. The student trains on the ``grpo`` loss with its teacher term enabled,
which adds ``teacher_tau * clamp(log p_teacher - log p_student)`` to every
token's advantage. A judge (a sampling-only job, by default its own model)
grades final answers for evaluation and for the optional task reward
(``reward_coef``); ``teacher_tau=0`` turns the teacher off for an RL-only
comparison. ``trust_region=True`` (or the individual controls in
:func:`loss_controls`) switches the loss to CISPO: each token's gradient is
weighted by its importance ratio against the student's sampler, with the
server's one-sided trust region and squared log-ratio penalty.

With ``teachers=`` (see ``domains.py``) the task is a multi-domain task and
each domain's episodes are scored by that domain's own teacher job; without it,
the run has the one teacher described by the ``teacher*`` settings.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import math
import os
import random
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from typing import Protocol

from recipes.distillation.checkpoints import ResumeError
from recipes.distillation.checkpoints import batcher_state
from recipes.distillation.checkpoints import check_fingerprint
from recipes.distillation.checkpoints import checkpoint_record
from recipes.distillation.checkpoints import fingerprint
from recipes.distillation.checkpoints import new_state
from recipes.distillation.checkpoints import parse_resume
from recipes.distillation.checkpoints import read_state
from recipes.distillation.checkpoints import restore_batcher
from recipes.distillation.checkpoints import select_record
from recipes.distillation.checkpoints import set_aside
from recipes.distillation.checkpoints import state_path
from recipes.distillation.checkpoints import supersede
from recipes.distillation.checkpoints import write_state
from recipes.distillation.domains import DomainBatcher
from recipes.distillation.domains import TeacherRoute
from recipes.distillation.domains import TeacherSpec
from recipes.distillation.domains import TeacherWindowError
from recipes.distillation.domains import domain_metrics
from recipes.distillation.domains import episode_metrics_by_domain
from recipes.distillation.domains import load_teacher_specs
from recipes.distillation.domains import score_by_domain
from recipes.distillation.episodes import ChatFormat
from recipes.distillation.episodes import episode_metrics
from recipes.distillation.episodes import judge
from recipes.distillation.episodes import run_episodes
from recipes.distillation.episodes import shifted_rows
from recipes.distillation.episodes import shifted_tensor
from recipes.distillation.episodes import train_sequences
from recipes.distillation.episodes import write_episodes
from recipes.distillation.teacher import check_shared_tokenizer
from recipes.distillation.teacher import clipped_fraction
from recipes.distillation.teacher import reverse_kl_estimates
from recipes.logging import setup_logging
from recipes.utils import collate
from recipes.utils import forward_backward
from recipes.utils import load_job_body
from recipes.utils import make_client
from recipes.utils import make_config
from recipes.utils import make_distillation_config
from recipes.utils import model_slug
from recipes.utils import optimizer_step
from recipes.utils import parallelism_errors
from recipes.utils import running_jobs
from recipes.utils import same_adapter
from recipes.utils import save_checkpoint
from recipes.utils import save_example_checkpoints
from recipes.utils import sync_weights

from cortex_training.client import DEBUG_OPTIONS_ENV

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARN)
logging.getLogger("urllib3").setLevel(logging.WARN)

_EXAMPLE_DIR = Path(__file__).resolve().parent
_CONFIG_SEARCH_DIRS = (_EXAMPLE_DIR,)
_OVERRIDES = _EXAMPLE_DIR / "overrides.json"
_LR_SCHEDULES = ("constant", "cosine")
TEACHER_LAYOUTS = ("separate", "same_job")
# trust_region=True: prime-rl's ref_kl importance-ratio cap and one-sided trust region,
# and MOPD's squared log-ratio term. Each is also a config field that overrides its default.
TRUST_REGION_DEFAULTS = {
    "is_weight_clip_max": 1e4,
    "prob_diff_mask_max_neg": 0.2,
    "log_ratio_sq_coef": 1e-3,
}
# The grpo loss's ratio controls among them: the server reports ratio metrics when one is set.
_RATIO_CONTROLS = ("prob_diff_mask_max_neg", "log_ratio_sq_coef")
# Job-level keys a teacher body can carry into the student's job; the rest are dropped.
_SAME_JOB_TEACHER_KEYS = {"sub_job_configs", "hardware", "debug"}


class Config(Protocol):
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None
    teacher_job_id: str | None
    judge_job_id: str | None
    student: str
    teacher: str
    judge: str | None
    context: str
    teacher_context: str | None
    judge_context: str
    hardware: str
    lora: bool
    student_max_seq_len: int | None
    teacher_max_seq_len: int | None
    judge_max_seq_len: int | None
    teacher_gpus: int | None
    judge_gpus: int | None
    job_config: str | None
    teacher_job_config: str | None
    judge_job_config: str | None
    questions_per_step: int
    group_size: int
    max_turns: int
    turn_max_tokens: int
    temperature: float
    top_p: float
    eval_temperature: float
    eval_top_p: float
    eval_top_k: int
    max_steps: int
    warmup_steps: int
    lr_schedule: str
    min_lr_ratio: float
    teacher_tau: float
    teacher_clip: float
    teacher_clip_negative: float | None
    reward_coef: float
    eps_clip: float
    loss_agg_mode: str
    entropy_coeff: float
    eval_every: int
    n_eval: int
    eval_samples: int
    evaluate_teacher: bool
    max_prompts_per_request: int | None
    teacher_prompts_per_request: int | None
    seed: int
    weight_sync_bucket_size: int | None
    debug_image_tag: str | None
    log_path: str
    # Optional, read with getattr so single-teacher configs need not declare them:
    # teachers (a teachers file, inline JSON, or a list; see domains.TeacherSpec),
    # peak_lr (replaces the student body's optimizer lr as the schedule's peak), and
    # teacher_layout ("separate": one job per teacher; "same_job": every teacher is a
    # sampling sub-job of the student's job). A config without teacher_layout runs
    # "separate"; the multi-teacher entrypoint defaults to "same_job". The CISPO
    # controls (see loss_controls) are optional too and default to off, as are
    # save_every (a resumable checkpoint every N steps), resume ("latest", a step,
    # or a checkpoint id from the run state in log_path) and resume_source_job_id
    # (only that job's checkpoints).
    teachers: Any = None
    peak_lr: float | None = None
    teacher_layout: str = "separate"
    trust_region: bool = False
    use_cispo_loss: bool | None = None
    is_weight_clip_max: float | None = None
    prob_diff_mask_max_neg: float | None = None
    log_ratio_sq_coef: float | None = None
    save_every: int = 0
    resume: Any = None
    resume_source_job_id: str | None = None


class Task(Protocol):
    name: str
    tools: list

    def load(self, *, seed: int, n_eval: int) -> Any: ...

    def user_message(self, problem: Any) -> str: ...

    def call_tool(self, name: str, arguments: dict) -> str: ...

    def judge_prompt(self, problem: Any, response: str) -> str: ...

    def judge_verdict(self, text: str) -> float: ...


def teacher_specs(config: Config) -> list[TeacherSpec] | None:
    """The per-domain teachers from ``teachers=``, or None for the single-teacher run."""
    value = getattr(config, "teachers", None)
    if value is None:
        return None
    return load_teacher_specs(value, search_dirs=_CONFIG_SEARCH_DIRS)


def loss_controls(config: Config) -> dict[str, Any]:
    """The CISPO keys this run adds to the ``grpo`` processing config; empty leaves the loss unchanged.

    ``trust_region=True`` turns on :data:`TRUST_REGION_DEFAULTS`, and a field set
    on the config replaces its default. Any control turns on ``use_cispo_loss``,
    which weights each token's policy gradient by its importance ratio against
    the student's sampler, capped at ``is_weight_clip_max``.
    """
    trust_region = getattr(config, "trust_region", False)
    if not isinstance(trust_region, bool):
        raise ValueError(f"trust_region must be true or false, got {trust_region!r}")
    use_cispo = getattr(config, "use_cispo_loss", None)
    if use_cispo is not None and not isinstance(use_cispo, bool):
        raise ValueError(f"use_cispo_loss must be true, false or None, got {use_cispo!r}")
    values = {name: getattr(config, name, None) for name in TRUST_REGION_DEFAULTS}
    if trust_region:
        values = {name: TRUST_REGION_DEFAULTS[name] if value is None else value for name, value in values.items()}
    active = {name: value for name, value in values.items() if value is not None}
    for name, value in active.items():
        positive = name == "is_weight_clip_max"
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            or (positive and value == 0)
        ):
            kind = "positive" if positive else "non-negative"
            raise ValueError(f"{name} must be a finite {kind} number or None, got {value!r}")
    if use_cispo is False:
        if active:
            raise ValueError(
                f"{', '.join(sorted(active))} need use_cispo_loss; drop use_cispo_loss=False"
                + (" or trust_region" if trust_region else "")
            )
        return {}
    if not (use_cispo or active):
        return {}
    return {"use_cispo_loss": True, **{name: float(value) for name, value in active.items()}}


def ratio_metrics(controls: dict[str, Any], server: dict[str, Any]) -> dict[str, float]:
    """Readable ratios of the server's ratio-control metrics, when a ratio control is active.

    ``ratio/dropped_fraction`` is the share of policy tokens the masks drop,
    ``ratio/kept_k3_per_token`` the mean ``exp(d) - 1 - d`` over the kept tokens
    (``d`` the trainer minus the sampler log probability), and
    ``ratio/<pos|neg>_kept_mass_fraction`` the share of each advantage sign's
    mass that survives the masks.
    """
    if not any(name in controls for name in _RATIO_CONTROLS):
        return {}
    if "ratio_trainable_token_count" not in server:
        raise RuntimeError(
            "the server returned no ratio metrics for the active ratio controls "
            f"{[name for name in _RATIO_CONTROLS if name in controls]}; stopped before the optimizer step"
        )
    metrics: dict[str, float] = {}
    trainable = float(server["ratio_trainable_token_count"])
    dropped = float(server.get("ratio_mask_dropped_token_count") or 0.0)
    if trainable > 0:
        metrics["ratio/dropped_fraction"] = dropped / trainable
    if trainable > dropped and "ratio_mask_kept_k3_sum" in server:
        metrics["ratio/kept_k3_per_token"] = float(server["ratio_mask_kept_k3_sum"]) / (trainable - dropped)
    for sign in ("pos", "neg"):
        pre = float(server.get(f"ratio_mask_{sign}_pre_mass_sum") or 0.0)
        if pre > 0:
            kept = float(server.get(f"ratio_mask_{sign}_kept_mass_sum") or 0.0)
            metrics[f"ratio/{sign}_kept_mass_fraction"] = kept / pre
    return metrics


def validate_config(config: Config) -> None:
    if loss_controls(config) and (config.temperature != 1.0 or config.top_p != 1.0):
        raise ValueError(
            "the CISPO importance ratio compares the trainer's log probabilities with the sampler's, "
            f"which match only for untempered, untruncated rollouts; got temperature={config.temperature} "
            f"and top_p={config.top_p}, set both to 1"
        )
    if not math.isfinite(config.teacher_tau) or config.teacher_tau < 0:
        raise ValueError(
            f"teacher_tau must be a finite non-negative number, got {config.teacher_tau}"
        )
    if config.teacher_tau > 0 and not (
        math.isfinite(config.teacher_clip) and config.teacher_clip > 0
    ):
        raise ValueError(
            f"teacher_tau > 0 needs a finite positive teacher_clip, got {config.teacher_clip}"
        )
    if config.teacher_clip_negative is not None and not (
        math.isfinite(config.teacher_clip_negative) and config.teacher_clip_negative >= 0
    ):
        raise ValueError(
            "teacher_clip_negative must be a finite non-negative number, "
            f"got {config.teacher_clip_negative}"
        )
    if config.teacher_tau == 0 and config.reward_coef == 0:
        raise ValueError(
            "teacher_tau=0 and reward_coef=0 leave no training signal; set one of them"
        )
    if config.teacher_tau == 0 and not (
        config.judge or config.judge_job_config or config.judge_job_id
    ):
        raise ValueError("teacher_tau=0 needs a judge: set judge, judge_job_config, or judge_job_id")
    if config.lr_schedule not in _LR_SCHEDULES:
        raise ValueError(
            f"lr_schedule must be one of {_LR_SCHEDULES}, got {config.lr_schedule!r}"
        )
    if config.group_size < 1 or config.questions_per_step < 1:
        raise ValueError("questions_per_step and group_size must be positive")
    if config.max_turns < 1 or config.turn_max_tokens < 1:
        raise ValueError("max_turns and turn_max_tokens must be positive")
    if config.eval_samples < 1:
        raise ValueError("eval_samples must be positive")
    for name in (
        "max_prompts_per_request",
        "teacher_prompts_per_request",
        "teacher_gpus",
        "judge_gpus",
    ):
        value = getattr(config, name)
        if value is not None and value < 1:
            raise ValueError(f"{name} must be positive or None, got {value}")
    if config.group_size == 1 and config.reward_coef > 0:
        logger.warning(
            "group_size=1 centres each reward on itself, so reward_coef=%s adds nothing", config.reward_coef
        )
    peak_lr = getattr(config, "peak_lr", None)
    if peak_lr is not None and not (math.isfinite(peak_lr) and peak_lr > 0):
        raise ValueError(f"peak_lr must be a finite positive number or None, got {peak_lr}")
    save_every = getattr(config, "save_every", 0)
    if isinstance(save_every, bool) or not isinstance(save_every, int) or save_every < 0:
        raise ValueError(f"save_every must be a non-negative integer (0 saves no resumable checkpoints), got {save_every!r}")
    if getattr(config, "resume", None) is not None:
        parse_resume(config.resume)
    elif getattr(config, "resume_source_job_id", None) is not None:
        raise ValueError("resume_source_job_id picks the job whose checkpoint resume= names; set resume too")
    specs = teacher_specs(config)
    if specs is not None:
        if config.teacher_tau == 0:
            raise ValueError("teachers= needs teacher_tau > 0")
        for name in ("teacher_job_id", "teacher_job_config"):
            if getattr(config, name) is not None:
                raise ValueError(f"with teachers=, set job_id or job_config per teacher instead of {name}")
    layout = teacher_layout(config)
    if layout not in TEACHER_LAYOUTS:
        raise ValueError(f"teacher_layout must be one of {TEACHER_LAYOUTS}, got {layout!r}")
    if layout == "same_job":
        if config.teacher_tau == 0:
            raise ValueError("teacher_layout=same_job needs a teacher; teacher_tau=0 runs none")
        attached = [f"teacher_job_id={config.teacher_job_id}"] if config.teacher_job_id else []
        attached += [f"{spec.domain}: job_id={spec.job_id}" for spec in specs or () if spec.job_id]
        if attached:
            raise ValueError(
                "teacher_layout=same_job runs every teacher inside the student's job, so a teacher "
                f"cannot attach to another job ({', '.join(attached)}); use teacher_layout=separate"
            )


def teacher_layout(config: Config) -> str:
    """Where the teachers run: ``separate`` (a job each) or ``same_job`` (sub-jobs of the student's job)."""
    return getattr(config, "teacher_layout", None) or "separate"


def _with_debug(body: dict, config: Config) -> dict:
    if config.debug_image_tag:
        body["debug"] = {"job": {"image_tag": config.debug_image_tag}}
    return body


def _student_overrides() -> list:
    """The example's ``overrides.json`` (the distillation student footprint), if present."""
    return [_OVERRIDES] if _OVERRIDES.is_file() else []


def _sampler_override(max_seq_len: int | None, gpus: int | None) -> list[dict]:
    """Size a sampling-only job: its window, and its GPU count with matching tensor parallelism."""
    inference: dict[str, Any] = {}
    if max_seq_len is not None:
        inference["max_seq_len"] = max_seq_len
    if gpus is not None:
        inference["n_gpus"] = gpus
        inference["vllm_config"] = {"tensor_parallel_size": gpus}
    if not inference:
        return []
    return [{"sub_job_configs": [{"job_type": "sampling", "inference_config": inference}]}]


def _student_from_catalog(config: Config) -> dict:
    """The student body (training + sampling) from the catalog, with overrides and sizing."""
    overrides = _student_overrides()
    if config.student_max_seq_len is not None:
        overrides = [
            *overrides,
            {
                "sub_job_configs": [
                    {"job_type": "training", "training_config": {"max_seq_len": config.student_max_seq_len}},
                    {"job_type": "sampling", "inference_config": {"max_seq_len": config.student_max_seq_len}},
                ]
            },
        ]
    return make_config(
        config.student,
        config.context,
        hardware=config.hardware,
        lora=config.lora,
        rl=True,
        overrides=overrides,
        router_replay=False,
    )


def _teacher_from_catalog(config: Config) -> dict:
    """The teacher body: the teacher's full-weights, sampling-only inference file, sized."""
    return make_config(
        config.teacher,
        config.teacher_context or config.context,
        hardware=config.hardware,
        inference=True,
        overrides=_sampler_override(config.teacher_max_seq_len, config.teacher_gpus),
    )


def _judge_from_catalog(config: Config) -> dict:
    """The judge body: the judge's full-weights, sampling-only inference file, sized."""
    return make_config(
        config.judge,
        config.judge_context,
        hardware=config.hardware,
        inference=True,
        overrides=_sampler_override(config.judge_max_seq_len, config.judge_gpus),
    )


def per_token_logprob_errors(training: dict) -> list[str]:
    """Why a student's training sub-job cannot return the per-token log-probs ``grpo`` needs (empty when it can).

    With ``ep_size`` > 1 the server runs the PrimeRL model, whose fused
    cross-entropy head (``liger`` by default) returns only a scalar loss; the
    first forward-backward then fails after the jobs have started.
    """
    ep_size = training.get("ep_size")
    if not isinstance(ep_size, int) or isinstance(ep_size, bool) or ep_size <= 1:
        return []
    lm_head = ((training.get("model_options") or {}).get("lm_head") or {}).get("cross_entropy")
    block = (training.get("prime_rl") or {}).get("fused_cross_entropy")
    if lm_head is not None and block is not None and lm_head != block:
        return [
            f"model_options.lm_head.cross_entropy={lm_head!r} and prime_rl.fused_cross_entropy={block!r} "
            "disagree; drop prime_rl.fused_cross_entropy"
        ]
    if (lm_head if lm_head is not None else block) is False:
        return []
    return [
        f"with ep_size {ep_size}, the fused cross-entropy head returns no per-token log-probs; "
        "set training_config.model_options.lm_head.cross_entropy=false"
    ]


def _check_student_body(body: dict, source: str) -> None:
    """A student body must hold exactly one training and one sampling sub-job of one model."""
    subs = [sub.get("job_type") for sub in body.get("sub_job_configs") or () if isinstance(sub, dict)]
    if sorted(subs) != ["sampling", "training"]:
        raise ValueError(
            f"the student job ({source}) must hold exactly one training and one sampling sub-job, "
            f"got {sorted(map(str, subs))}"
        )
    models = {
        sub["job_type"]: sub.get("model_name")
        for sub in body["sub_job_configs"]
        if isinstance(sub, dict) and sub.get("job_type") in ("training", "sampling")
    }
    if models["training"] != models["sampling"]:
        raise ValueError(
            f"the student job ({source})'s training and sampling sub-jobs must name the same model, "
            f"got {models['training']!r} and {models['sampling']!r}"
        )


def _check_sampler_body(body: dict, role: str, source: str) -> None:
    """A teacher or judge body must hold exactly one sampling sub-job (the runner uses only one)."""
    subs = [sub.get("job_type") for sub in body.get("sub_job_configs") or () if isinstance(sub, dict)]
    if subs != ["sampling"]:
        raise ValueError(
            f"the {role} job ({source}) must hold exactly one sampling sub-job, got {sorted(map(str, subs))}"
        )


def _spec_teacher_model(config: Config, spec: TeacherSpec) -> str:
    return spec.teacher or config.teacher


def _spec_teacher_body(config: Config, spec: TeacherSpec) -> dict:
    """One domain's teacher: its job file, or its catalog model as a sized sampling-only job."""
    if spec.job_config is not None:
        body = load_job_body(spec.job_config, search_dirs=_CONFIG_SEARCH_DIRS)
    else:
        body = make_config(
            _spec_teacher_model(config, spec),
            spec.context or config.teacher_context or config.context,
            hardware=config.hardware,
            inference=True,
            overrides=_sampler_override(
                spec.max_seq_len if spec.max_seq_len is not None else config.teacher_max_seq_len,
                spec.gpus if spec.gpus is not None else config.teacher_gpus,
            ),
        )
    _check_sampler_body(body, f"{spec.domain!r} teacher", spec.job_config or "built from the catalog")
    source = spec.source_checkpoint_info
    if source is not None:
        sampling = _sub_job(body, "sampling")
        if sampling.get("source_checkpoint_info"):
            raise ValueError(
                f"the {spec.domain!r} teacher's job already sets source_checkpoint_info; "
                f"drop the entry's {' and '.join(source)} or the file's source_checkpoint_info"
            )
        sampling["source_checkpoint_info"] = source
    return body


def job_bodies(config: Config) -> dict[str, dict]:
    """Job bodies by role: ``student``, plus ``teacher`` and ``judge`` when the run creates them.

    With ``teachers=``, there is one ``teacher/<domain>`` body per teacher
    instead of ``teacher``, each built from its spec (see ``domains.TeacherSpec``).

    By default all come from the model catalog. The student and teacher are
    built by :func:`make_distillation_config`: the student is the training and
    inference files of ``config.student`` combined (training + sampling) with
    the example's ``overrides.json`` applied and the window sized by
    ``student_max_seq_len``; the teacher is ``config.teacher``'s full-weights
    inference file as a sampling-only job, sized by ``teacher_max_seq_len`` and
    ``teacher_gpus``. The judge is ``config.judge``'s inference file, sized the
    same way; with ``judge=None`` the teacher job judges. ``job_config=``,
    ``teacher_job_config=``, and ``judge_job_config=`` replace a body with a file
    used as is; only the sides not supplied as a file are built from the catalog.
    """
    bodies: dict[str, dict] = {}
    specs = teacher_specs(config)
    if specs is not None:
        bodies["student"] = (
            load_job_body(config.job_config, search_dirs=_CONFIG_SEARCH_DIRS)
            if config.job_config is not None
            else _student_from_catalog(config)
        )
        if config.job_config is not None:
            _check_student_body(bodies["student"], config.job_config)
        for spec in specs:
            bodies[spec.role] = _spec_teacher_body(config, spec)
    elif config.teacher_tau == 0:
        student = (
            load_job_body(config.job_config, search_dirs=_CONFIG_SEARCH_DIRS)
            if config.job_config is not None
            else _student_from_catalog(config)
        )
        if config.job_config is not None:
            _check_student_body(student, config.job_config)
        bodies["student"] = student
    elif config.job_config is None and config.teacher_job_config is None:
        # Both from the catalog: make_distillation_config composes the pair and
        # enforces the teacher window above the student's.
        bodies["student"], bodies["teacher"] = make_distillation_config(
            config.student,
            config.teacher,
            config.context,
            hardware=config.hardware,
            lora=config.lora,
            teacher_context=config.teacher_context,
            student_max_seq_len=config.student_max_seq_len,
            teacher_max_seq_len=config.teacher_max_seq_len,
            overrides=_student_overrides(),
            teacher_overrides=_sampler_override(None, config.teacher_gpus),
        )
    else:
        # Build only the side not supplied as a file; the supplied side is used
        # as is. The teacher-window check in the runner still covers both.
        bodies["student"] = (
            load_job_body(config.job_config, search_dirs=_CONFIG_SEARCH_DIRS)
            if config.job_config is not None
            else _student_from_catalog(config)
        )
        bodies["teacher"] = (
            load_job_body(config.teacher_job_config, search_dirs=_CONFIG_SEARCH_DIRS)
            if config.teacher_job_config is not None
            else _teacher_from_catalog(config)
        )
        if config.job_config is not None:
            _check_student_body(bodies["student"], config.job_config)
    if "teacher" in bodies:
        _check_sampler_body(
            bodies["teacher"], "teacher", config.teacher_job_config or "built from the catalog"
        )
    if config.judge_job_config is not None:
        bodies["judge"] = load_job_body(config.judge_job_config, search_dirs=_CONFIG_SEARCH_DIRS)
    elif config.judge is not None:
        bodies["judge"] = _judge_from_catalog(config)
    if "judge" in bodies:
        _check_sampler_body(bodies["judge"], "judge", config.judge_job_config or "built from the catalog")
    return {role: _with_debug(body, config) for role, body in bodies.items()}


def _teacher_roles(bodies: dict[str, dict]) -> list[str]:
    return [role for role in bodies if role == "teacher" or role.startswith("teacher/")]


def _hardware(body: dict) -> str:
    # The service runs a job without hardware on H200.
    return str(body.get("hardware") or "H200").upper()


def teacher_sub_job_indices(bodies: dict[str, dict]) -> dict[str, int]:
    """Each teacher role's sampling sub-job index in the student's job, for ``same_job``.

    The student's own sampler is index 0; the teachers follow in order.
    """
    return {role: i + 1 for i, role in enumerate(_teacher_roles(bodies))}


def layout_bodies(config: Config, bodies: dict[str, dict]) -> dict[str, dict]:
    """The jobs to submit for ``bodies`` (from :func:`job_bodies`) under the teacher layout.

    ``separate`` submits ``bodies`` as they are. ``same_job`` submits one
    ``student`` job holding the student's training sub-job, the student's
    sampling sub-job (index 0), and each teacher's sampling sub-job in teacher
    order (see :func:`teacher_sub_job_indices`), each with its own size and
    ``source_checkpoint_info``; the judge stays its own job. Every sub-job of a
    job runs on the job's hardware, so a teacher asking for other hardware is
    rejected.
    """
    if teacher_layout(config) != "same_job":
        return bodies
    roles = _teacher_roles(bodies)
    if not roles:
        raise ValueError("teacher_layout=same_job needs a teacher")
    student = copy.deepcopy(bodies["student"])
    samplers = [sub for sub in student["sub_job_configs"] if sub.get("job_type") == "sampling"]
    if len(samplers) != 1:
        raise ValueError(f"the student job must hold exactly one sampling sub-job, got {len(samplers)}")
    for role in roles:
        teacher = bodies[role]
        if _hardware(teacher) != _hardware(student):
            raise ValueError(
                f"teacher_layout=same_job: the {role} job asks for {_hardware(teacher)} but the student's "
                f"job runs on {_hardware(student)}; every sub-job of a job shares its hardware"
            )
        dropped = sorted(set(teacher) - _SAME_JOB_TEACHER_KEYS)
        if dropped:
            logger.warning("teacher_layout=same_job: the %s job's %s are not carried into the student's job", role, dropped)
        student["sub_job_configs"].append(copy.deepcopy(_sub_job(teacher, "sampling")))
    out = {"student": student}
    if "judge" in bodies:
        out["judge"] = bodies["judge"]
    return out


def weight_sync_targets(student_job: str, routes: Sequence[TeacherRoute]) -> list[str]:
    """The sub-jobs a weight sync updates: the student's sampler, never a teacher's."""
    targets = [f"{student_job}:sampling:0"]
    teachers = {route.sub_job_id for route in routes if route.job_id == student_job}
    if set(targets) & teachers:
        raise RuntimeError(f"weight sync targets {targets} include a teacher's sampling sub-job")
    return targets


def gpu_table(bodies: dict[str, dict]) -> list[dict[str, Any]]:
    """One row per sub-job of the submitted jobs: its job, id within the job, model, GPUs, and window."""
    rows = []
    for role, body in bodies.items():
        counts: dict[str, int] = {}
        for sub in body.get("sub_job_configs") or ():
            job_type = sub.get("job_type")
            index = counts.get(job_type, 0)
            counts[job_type] = index + 1
            settings = sub.get("training_config" if job_type == "training" else "inference_config") or {}
            source = sub.get("source_checkpoint_info") or {}
            rows.append(
                {
                    "job": role,
                    "sub_job": f"{job_type}:{index}",
                    "model": sub.get("model_name"),
                    "n_gpus": int(settings.get("n_gpus") or 0),
                    "max_seq_len": settings.get("max_seq_len"),
                    "source": source.get("external_stage_path")
                    or (f"checkpoint {source.get('checkpoint_id')}" if source else "base"),
                    "hardware": _hardware(body),
                }
            )
    return rows


def _log_gpu_table(rows: list[dict[str, Any]]) -> None:
    lines = [
        f"  {r['job']:<16} {r['sub_job']:<12} {r['hardware']:<5} {r['n_gpus']:>3} GPUs  "
        f"max_seq_len {r['max_seq_len']}  {r['model']}  ({r['source']})"
        for r in rows
    ]
    total = sum(r["n_gpus"] for r in rows)
    jobs = len({r["job"] for r in rows})
    logger.info("GPUs by sub-job (%d jobs, %d GPUs in all):\n%s", jobs, total, "\n".join(lines))


def job_records_dir(config: Config) -> Path:
    """Where a run writes the jobs it built: ``configs/`` under its ``log_path``."""
    return Path(config.log_path) / "configs"


def write_job_records(config: Config, bodies: dict[str, dict]) -> list[Path]:
    """Write the jobs this run built to :func:`job_records_dir`, before submitting them.

    The files are this run's generated bodies -- a reproducible starting point to
    copy, edit, and pass back with ``job_config=`` / ``teacher_job_config=`` /
    ``judge_job_config=``. They keep any debug image tag and live with the run's
    logs, outside the source tree. A job built from a file, or attached to with
    a job id, writes no record.
    """
    records_dir = job_records_dir(config)
    mode = "lora" if config.lora else "full"
    targets = {
        "student": (
            config.job_config is None and config.job_id is None,
            f"{model_slug(config.student)}-{config.context}-{config.hardware.lower()}-{mode}-student.json",
        ),
        "teacher": (
            config.teacher_job_config is None and config.teacher_job_id is None,
            f"{model_slug(config.teacher)}-teacher.json",
        ),
        "judge": (
            config.judge_job_config is None and config.judge_job_id is None,
            f"{model_slug(config.judge)}-judge.json" if config.judge else "",
        ),
    }
    for spec in teacher_specs(config) or ():
        targets[spec.role] = (
            spec.job_config is None and spec.job_id is None,
            f"{model_slug(_spec_teacher_model(config, spec))}-{spec.domain}-teacher.json",
        )
    if teacher_layout(config) == "same_job":
        # The merged job is built here even from job files, so record it unless attached,
        # under the model it trains (a job_config= file may name another than student=).
        student_model = _sub_job(bodies["student"], "training").get("model_name") or config.student
        targets["student"] = (
            config.job_id is None,
            f"{model_slug(student_model)}-{config.context}-{config.hardware.lower()}-{mode}-student-with-teachers.json",
        )
    written: list[Path] = []
    for role, body in bodies.items():
        built, name = targets[role]
        if built and name:
            records_dir.mkdir(parents=True, exist_ok=True)
            path = records_dir / name
            path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
            written.append(path)
    if written:
        logger.info(
            "Wrote this run's jobs to %s; edit and pass back with job_config=/teacher_job_config=/judge_job_config=",
            ", ".join(str(path) for path in written),
        )
    return written


def processing_block(config: Config, global_batch_size: int) -> dict:
    loss_config: dict[str, Any] = {
        "eps_clip": config.eps_clip,
        "loss_agg_mode": config.loss_agg_mode,
        "entropy_coeff": config.entropy_coeff,
        "global_batch_size": global_batch_size,
    }
    if config.teacher_tau > 0:
        loss_config["teacher_tau"] = config.teacher_tau
        loss_config["teacher_clip"] = config.teacher_clip
        if config.teacher_clip_negative is not None:
            loss_config["teacher_clip_negative"] = config.teacher_clip_negative
    loss_config.update(loss_controls(config))
    return {"loss_fn": "grpo", "post": ["compute_logprobs"], "config": loss_config}


def lr_at(step: int, peak_lr: float, config: Config, total_steps: int) -> float:
    """Linear warmup, then constant or cosine decay to ``min_lr_ratio * peak_lr``."""
    if config.warmup_steps > 0 and step < config.warmup_steps:
        return peak_lr * (step + 1) / config.warmup_steps
    if config.lr_schedule == "constant":
        return peak_lr
    span = max(1, total_steps - config.warmup_steps)
    frac = min(1.0, max(0.0, (step - config.warmup_steps) / span))
    floor = config.min_lr_ratio
    return peak_lr * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * frac)))


def _sub_job(body: dict, job_type: str) -> dict:
    for sub in body.get("sub_job_configs") or ():
        if sub.get("job_type") == job_type:
            return sub
    raise ValueError(f"job config has no {job_type} sub-job")


def _window(body: dict) -> int:
    return int((_sub_job(body, "sampling").get("inference_config") or {}).get("max_seq_len") or 0)


def teacher_overhead(
    student: ChatFormat,
    teacher: ChatFormat,
    task: Task,
    problems: Sequence[Any],
    max_turns: int,
) -> int:
    """The most tokens a teacher-format conversation can exceed the student's by.

    The agent's turns and the tool results are the same tokens in both formats;
    only the first prompt and the header after each tool turn can differ.
    """
    first = max(
        len(teacher.first_prompt(task.user_message(p), task.tools))
        - len(student.first_prompt(task.user_message(p), task.tools))
        for p in problems
    )
    per_turn = len(teacher.tool_turn(["x"])) - len(student.tool_turn(["x"]))
    return max(0, first) + max(0, per_turn) * max(0, max_turns - 1)


@dataclasses.dataclass(frozen=True)
class _Teacher:
    """One teacher job, checked against the student: its domain, model, format and window."""

    domain: str | None
    role: str
    model: str
    fmt: ChatFormat
    # Index of fmt among each episode's formats.
    k: int
    window: int
    attach: str | None


def _domain_tasks(task: Task, specs: list[TeacherSpec] | None) -> dict[str | None, Task]:
    """Each domain's own task, in teacher order; ``{None: task}`` for the single-teacher run."""
    if specs is None:
        return {None: task}
    domains = getattr(task, "domains", None)
    if domains is None:
        raise ValueError(f"teachers= needs a multi-domain task; {task.name} has no domains")
    wanted = [spec.domain for spec in specs]
    if sorted(domains) != sorted(wanted):
        raise ValueError(f"the task's domains {sorted(domains)} must match the teachers' domains {sorted(wanted)}")
    return {domain: task.task(domain) for domain in wanted}


def _teachers(
    config: Config,
    bodies: dict[str, dict],
    specs: list[TeacherSpec] | None,
    domain_tasks: dict[str | None, Task],
    student: ChatFormat,
    formats: list[ChatFormat],
    get_tokenizer: Any,
) -> list[_Teacher]:
    """Check every teacher against the student before any job exists, appending new chat formats to ``formats``.

    Each teacher must share the student's tokenizer and append tool turns the
    way its chat template renders them, for its own domain's tools. Teachers
    loading the same tokenizer share one chat format.
    """
    if specs is None:
        if "teacher" not in bodies:
            return []
        model = _sub_job(bodies["teacher"], "sampling")["model_name"]
        fmt = ChatFormat(get_tokenizer(model))
        check_shared_tokenizer(student.tok, fmt.tok)
        if not fmt.check_tool_turn(domain_tasks[None].tools):
            raise ValueError(f"{model}: appended tool turns do not match its chat template")
        formats.append(fmt)
        window = _window(bodies["teacher"])
        return [_Teacher(None, "teacher", model, fmt, len(formats) - 1, window, config.teacher_job_id)]
    teachers = []
    index_by_tokenizer: dict[str, int] = {}
    for spec in specs:
        model = _sub_job(bodies[spec.role], "sampling")["model_name"]
        where = f"the {spec.domain!r} teacher ({model})"
        tokenizer = spec.tokenizer or model
        if tokenizer not in index_by_tokenizer:
            index_by_tokenizer[tokenizer] = len(formats)
            formats.append(ChatFormat(get_tokenizer(tokenizer)))
        k = index_by_tokenizer[tokenizer]
        try:
            check_shared_tokenizer(student.tok, formats[k].tok)
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from None
        if not formats[k].check_tool_turn(domain_tasks[spec.domain].tools):
            raise ValueError(f"{where}: appended tool turns do not match its chat template")
        teachers.append(
            _Teacher(spec.domain, spec.role, model, formats[k], k, _window(bodies[spec.role]), spec.job_id)
        )
    return teachers


def resume_plan(config: Config, bodies: dict[str, dict]) -> tuple[dict, dict] | None:
    """The run state and the record ``resume=`` picks from ``log_path``, or None without ``resume=``.

    For a new student job (no ``job_id=``), the student's training sub-job in
    ``bodies`` starts from the record's resumable checkpoint, which restores the
    model and the optimizer; an attached job loads it at startup instead.
    """
    value = getattr(config, "resume", None)
    if value is None:
        return None
    state = read_state(config.log_path)
    if state is None:
        raise ResumeError(
            f"no run state at {state_path(config.log_path)}: resume= needs the log_path of a run that "
            "saved resumable checkpoints with save_every="
        )
    record = select_record(state["records"], parse_resume(value), getattr(config, "resume_source_job_id", None))
    if not record.get("checkpoint_id") or not record.get("job_id"):
        raise ResumeError(f"the record of step {record['step']} names no checkpoint_id and job_id")
    if record["step"] >= config.max_steps:
        raise ResumeError(
            f"the checkpoint of step {record['step']} is at or past max_steps {config.max_steps}; raise max_steps to train on"
        )
    if config.job_id is None:
        training = _sub_job(bodies["student"], "training")
        if training.get("source_checkpoint_info"):
            raise ValueError(
                "the student's training sub-job already sets source_checkpoint_info; a resume starts it "
                "from the run's checkpoint, so drop it from the job file"
            )
        training["source_checkpoint_info"] = {
            "checkpoint_id": record["checkpoint_id"],
            "source_job_id": record["job_id"],
        }
    return state, record


def run_fingerprint(
    config: Config, bodies: dict[str, dict], task: Task, quotas: dict[Any, int], peak_lr: float
) -> dict[str, Any]:
    """What this run's checkpoints depend on (see :func:`checkpoints.fingerprint`)."""
    training_sub = _sub_job(bodies["student"], "training")
    training = training_sub.get("training_config") or {}
    teachers = []
    for role in _teacher_roles(bodies):
        sampler = _sub_job(bodies[role], "sampling")
        teachers.append(
            {"role": role, "model": sampler.get("model_name"), "source": sampler.get("source_checkpoint_info")}
        )
    schedule: dict[str, Any] = {
        "peak_lr": peak_lr,
        "lr_schedule": config.lr_schedule,
        "warmup_steps": config.warmup_steps,
        "min_lr_ratio": config.min_lr_ratio,
    }
    if config.lr_schedule == "cosine":
        # The cosine decays over max_steps; a constant schedule can be extended.
        schedule["max_steps"] = config.max_steps
    return fingerprint(
        student={
            "model": training_sub.get("model_name"),
            "n_gpus": training.get("n_gpus"),
            "lora": bool(training.get("peft_config")),
        },
        teachers=teachers,
        data={
            "task": task.name,
            "seed": config.seed,
            "n_eval": config.n_eval,
            "questions_per_step": config.questions_per_step,
            "group_size": config.group_size,
            "quotas": {str(domain): quota for domain, quota in quotas.items()},
        },
        schedule=schedule,
    )


def _resumable_checkpoint_id(client: Any, job_id: str, result: dict) -> str:
    """The id of the resumable checkpoint a save just made: from its result, else the job's newest."""
    if result.get("checkpoint_id"):
        return str(result["checkpoint_id"])
    listed = [cp for cp in client.list_checkpoints(job_id) if cp.get("checkpoint_type") == "resumable"]
    if not listed:
        raise RuntimeError(f"job {job_id} lists no resumable checkpoint after a save")
    return str(max(listed, key=lambda cp: str(cp.get("created_at") or ""))["checkpoint_id"])


def _train(config: Config, task: Task) -> None:
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    validate_config(config)
    bodies = job_bodies(config)
    resume = resume_plan(config, bodies)
    # bodies has one body per role and drives the checks below; submitted is what
    # the layout creates (the same, or one student job holding every teacher).
    submitted = layout_bodies(config, bodies)
    write_job_records(config, submitted)
    _log_gpu_table(gpu_table(submitted))
    same_job = submitted is not bodies
    student_body = bodies["student"]
    training_sub = _sub_job(student_body, "training")
    sampling_sub = _sub_job(student_body, "sampling")
    training = training_sub.get("training_config") or {}
    sampling = sampling_sub.get("inference_config") or {}
    # The single-GPU student footprint must not keep a catalog sp_size/ep_size that
    # cannot run on its n_gpus (a non-default student, or a hand-written job_config=).
    topology = parallelism_errors(training)
    if topology:
        raise ValueError(
            "the student job's parallelism does not fit its GPU count: " + "; ".join(topology)
        )
    logprobs = per_token_logprob_errors(training)
    if logprobs:
        raise ValueError("the student's training sub-job cannot run the grpo loss: " + "; ".join(logprobs))
    peak_lr = float(getattr(config, "peak_lr", None) or (training.get("optimizer") or {}).get("lr"))
    # The student trains and samples the same model; a divergent window (possible
    # with a hand-written job_config=) would let admission pass a prompt the smaller
    # window rejects at generation, so require the two to match.
    student_train_window = training.get("max_seq_len")
    student_sample_window = sampling.get("max_seq_len")
    if student_train_window != student_sample_window:
        raise ValueError(
            f"the student's training max_seq_len {student_train_window} and sampling max_seq_len "
            f"{student_sample_window} must match"
        )
    max_seq_len = int(student_train_window or student_sample_window)
    if config.turn_max_tokens >= max_seq_len:
        raise ValueError(
            f"turn_max_tokens {config.turn_max_tokens} leaves no room for a prompt in "
            f"max_seq_len {max_seq_len}"
        )
    # Derive LoRA from the actual student body (a catalog build or a job_config=
    # file), so weight sync copies the trained adapter with weight_format="lora"
    # instead of the full-weight server default.
    student_lora = bool(training.get("peft_config") or sampling.get("peft_config"))
    if student_lora and not same_adapter(training.get("peft_config"), sampling.get("peft_config")):
        raise ValueError(
            "a LoRA student's training and sampling sub-jobs must carry the same peft_config "
            "adapter, so weight sync can copy it to the sampler"
        )

    specs = teacher_specs(config)
    domain_tasks = _domain_tasks(task, specs)
    student_model = training_sub["model_name"]
    student = ChatFormat(get_tokenizer(student_model))
    for domain_task in domain_tasks.values():
        if not student.check_tool_turn(domain_task.tools):
            raise ValueError(f"{student_model}: appended tool turns do not match its chat template")
    # Every episode keeps one running copy of its conversation per chat format:
    # the student's first, then one per distinct teacher tokenizer.
    formats = [student]
    teachers = _teachers(config, bodies, specs, domain_tasks, student, formats, get_tokenizer)
    for teacher in teachers:
        logger.info(
            "teacher %s%s, teacher_tau=%s, teacher_clip=%s, teacher_clip_negative=%s",
            teacher.model,
            "" if teacher.domain is None else f" for domain {teacher.domain}",
            config.teacher_tau,
            config.teacher_clip,
            config.teacher_clip_negative,
        )
    controls = loss_controls(config)
    if controls:
        logger.info(
            "CISPO loss against the student's sampler: %s",
            ", ".join(f"{name}={value}" for name, value in controls.items()),
        )
    judge_body = bodies.get("judge") or (bodies.get(teachers[0].role) if teachers else None)
    if judge_body is not None:
        judge_fmt = ChatFormat(get_tokenizer(_sub_job(judge_body, "sampling")["model_name"]))
    elif config.judge_job_id is not None and teachers:
        judge_fmt = teachers[0].fmt
    else:
        raise ValueError(
            "no judge: set judge or judge_job_config (judge_job_id attaches to a job one of them describes)"
        )

    problems = task.load(seed=config.seed, n_eval=config.n_eval)
    train_problems = list(problems.train)
    if len(train_problems) < config.questions_per_step:
        raise ValueError(
            f"{len(train_problems)} training questions, fewer than questions_per_step "
            f"{config.questions_per_step}"
        )
    logger.info(
        "%s: %d training questions, %d evaluation questions",
        task.name,
        len(train_problems),
        len(problems.eval),
    )
    multi = specs is not None
    if multi:
        train_pools = {d: [p for p in train_problems if task.domain_of(p) == d] for d in domain_tasks}
        eval_pools = {d: [p for p in problems.eval if task.domain_of(p) == d] for d in domain_tasks}
        empty = [d for d, pool in train_pools.items() if not pool]
        if empty:
            raise ValueError(f"domains {empty} have no training questions")
        if specs[0].weight is not None:
            weights = {spec.domain: float(spec.weight) for spec in specs}
        else:
            weights = {d: float(len(pool)) for d, pool in train_pools.items()}
    else:
        train_pools = {None: train_problems}
        eval_pools = {None: list(problems.eval)}
        weights = {None: 1.0}
    for teacher in teachers:
        domain_problems = [*train_pools[teacher.domain], *eval_pools[teacher.domain]]
        required = max_seq_len + teacher_overhead(
            student,
            teacher.fmt,
            domain_tasks[teacher.domain],
            [p.problem for p in domain_problems] if multi else domain_problems,
            config.max_turns,
        )
        if teacher.window <= required:
            owner = "teacher" if teacher.domain is None else f"{teacher.domain!r} teacher"
            raise ValueError(
                f"{owner} max_seq_len {teacher.window} must exceed {required}: the student's "
                f"max_seq_len {max_seq_len} plus the longer prompt and turn headers in the "
                "teacher's chat format, because the teacher scores whole conversations"
            )
    rollout_sampling = {"temperature": config.temperature, "top_p": config.top_p}
    eval_sampling = {
        "temperature": config.eval_temperature,
        "top_p": config.eval_top_p,
        "top_k": config.eval_top_k,
    }
    episode_args = dict(
        user_message=task.user_message,
        tools=task.tools,
        call_tool=task.call_tool,
        max_turns=config.max_turns,
        turn_max_tokens=config.turn_max_tokens,
        max_seq_len=max_seq_len,
        max_prompts_per_request=config.max_prompts_per_request,
    )
    judge_args: dict[str, Any] = dict(
        judge_prompt=task.judge_prompt,
        judge_verdict=task.judge_verdict,
        max_prompts_per_request=config.max_prompts_per_request,
    )
    # A multi-domain task runs each problem's own tools and judge.
    if hasattr(task, "tools_for"):
        episode_args.update(tools_for=task.tools_for, call_tool_for=task.call_tool_for)
    if hasattr(task, "judge_verdict_for"):
        judge_args["judge_verdict_for"] = task.judge_verdict_for
    if multi:
        episode_args["domain_of"] = task.domain_of
    # Built before any job, so a domain too small for its quota fails here.
    batcher = DomainBatcher(train_pools, weights, config.questions_per_step, random.Random(config.seed))
    if multi:
        logger.info(
            "questions per step by domain: %s",
            ", ".join(f"{d}={q}" for d, q in batcher.quotas.items()),
        )
    save_every = getattr(config, "save_every", 0)
    current = run_fingerprint(config, bodies, task, batcher.quotas, peak_lr)
    start_step = 0
    state: dict[str, Any] | None = None
    if resume is not None:
        state, record = resume
        check_fingerprint(state["fingerprint"], current, state_path(config.log_path))
        restore_batcher(batcher, train_pools, record["batcher"])
        start_step = record["step"]
        logger.info(
            "resuming after step %d from checkpoint %s of job %s, %s",
            start_step,
            record["checkpoint_id"],
            record["job_id"],
            f"loading it into job {config.job_id}" if config.job_id else "in a new student job",
        )
    elif save_every:
        earlier = set_aside(config.log_path)
        if earlier is not None:
            logger.warning("moved the earlier run state in %s to %s", config.log_path, earlier)
        state = new_state(current)
    log_dir = Path(config.log_path)
    log_dir.mkdir(parents=True, exist_ok=True)

    client = make_client(config.config, config.connection)
    attach = {
        "student": config.job_id,
        "teacher": config.teacher_job_id,
        "judge": config.judge_job_id,
        **{teacher.role: teacher.attach for teacher in teachers},
    }
    with running_jobs(client, submitted, attach) as job_ids:
        student_job = job_ids["student"]
        if same_job:
            # Every generate names its sampler: the job has several, and the server
            # rejects an unrouted request.
            indices = teacher_sub_job_indices(bodies)
            student_sampler: str | None = f"{student_job}:sampling:0"
            routes = [
                TeacherRoute(
                    teacher.domain,
                    student_job,
                    teacher.k,
                    teacher.window,
                    sub_job_id=f"{student_job}:sampling:{indices[teacher.role]}",
                )
                for teacher in teachers
            ]
        else:
            student_sampler = None
            routes = [
                TeacherRoute(teacher.domain, job_ids[teacher.role], teacher.k, teacher.window)
                for teacher in teachers
            ]
        sync_targets = weight_sync_targets(student_job, routes)
        if "judge" in job_ids or config.judge_job_id is not None or not routes:
            judge_job, judge_sampler = job_ids.get("judge") or config.judge_job_id, None
        else:
            # judge=None: the first teacher judges, in its own job or sub-job.
            judge_job, judge_sampler = routes[0].job_id, routes[0].sub_job_id
        weight_format = "lora" if student_lora else None
        if resume is not None:
            if config.job_id is not None:
                source = record["job_id"] if record["job_id"] != student_job else None
                request_id = client.load(student_job, record["checkpoint_id"], source_job_id=source)
                client.poll_request(student_job, request_id)
            # A new job's sampler starts from the base weights, and an attached one serves later steps.
            sync_weights(
                client,
                student_job,
                weight_format=weight_format,
                bucket_size=config.weight_sync_bucket_size,
                target_sub_job_ids=sync_targets,
            )
            dropped = supersede(state, start_step)
            if dropped:
                logger.info("set aside the records of steps %s, past the resume point", dropped)
        if state is not None:
            write_state(config.log_path, state)
        ml_logger = setup_logging(config, client=client, job_id=student_job)
        history: list[dict[str, float]] = []

        def save_resumable(steps_done: int, metrics: dict[str, float]) -> None:
            if not save_every or steps_done % save_every:
                return
            save_start = time.time()
            result = save_checkpoint(client, student_job, checkpoint_type="resumable")
            result["checkpoint_id"] = _resumable_checkpoint_id(client, student_job, result)
            state["records"].append(
                checkpoint_record(
                    steps_done,
                    result,
                    job_id=student_job,
                    batcher=batcher_state(batcher, train_pools),
                    jobs=job_ids,
                )
            )
            write_state(config.log_path, state)
            metrics["time/save"] = time.time() - save_start
            logger.info(
                "step %d: saved resumable checkpoint_id=%s from job %s",
                steps_done,
                result["checkpoint_id"],
                student_job,
            )

        def evaluate(step: int) -> dict[str, float]:
            start = time.time()
            agents = [("test", student_job, student_sampler, student, problems.eval)]
            if step == 0 and routes and config.evaluate_teacher:
                for teacher, route in zip(teachers, routes):
                    if teacher.domain is None:
                        agents.append(("teacher/test", route.job_id, route.sub_job_id, teacher.fmt, problems.eval))
                    elif eval_pools[teacher.domain]:
                        prefix = f"teacher/{teacher.domain}/test"
                        agents.append(
                            (prefix, route.job_id, route.sub_job_id, teacher.fmt, eval_pools[teacher.domain])
                        )
            metrics: dict[str, float] = {}
            for prefix, job, sampler, fmt, eval_problems in agents:
                episodes = run_episodes(
                    client,
                    job,
                    [fmt],
                    eval_problems,
                    repeats=config.eval_samples,
                    sampling=eval_sampling,
                    want_logprobs=False,
                    sub_job_id=sampler,
                    **episode_args,
                )
                judge(client, judge_job, judge_fmt, episodes, sub_job_id=judge_sampler, **judge_args)
                metrics.update(episode_metrics(prefix, episodes))
                if multi and prefix == "test":
                    metrics.update(episode_metrics_by_domain(prefix, episodes))
                name = "teacher_eval_episodes.jsonl" if prefix != "test" else "eval_episodes.jsonl"
                write_episodes(log_dir / name, step, episodes, fmt, transcripts=3)
            metrics["time/eval"] = time.time() - start
            teacher_accuracy = [
                (name.removeprefix("teacher/").removesuffix("/test/correct"), value)
                for name, value in metrics.items()
                if name.startswith("teacher/") and name.endswith("test/correct")
            ]
            logger.info(
                "step %d: %s accuracy %.4f%s",
                step,
                task.name,
                metrics["test/correct"],
                (
                    f", teacher {metrics['teacher/test/correct']:.4f}"
                    if "teacher/test/correct" in metrics
                    else "".join(f", {d} teacher {value:.4f}" for d, value in teacher_accuracy)
                ),
            )
            history.append({"step": step, **metrics})
            return metrics

        for step in range(start_step, config.max_steps):
            start = time.time()
            metrics: dict[str, float] = {
                "progress/step": step,
                "progress/done_frac": (step + 1) / config.max_steps,
            }
            if config.eval_every > 0 and step % config.eval_every == 0:
                metrics.update(evaluate(step))

            batch = batcher.next()
            episodes = run_episodes(
                client,
                student_job,
                formats,
                batch,
                repeats=config.group_size,
                sampling=rollout_sampling,
                want_logprobs=True,
                sub_job_id=student_sampler,
                **episode_args,
            )
            judge(client, judge_job, judge_fmt, episodes, sub_job_id=judge_sampler, **judge_args)
            metrics.update(episode_metrics("rollout", episodes))
            if multi:
                metrics.update(episode_metrics_by_domain("rollout", episodes))
            metrics["time/rollouts"] = time.time() - start
            write_episodes(log_dir / "train_episodes.jsonl", step, episodes, student, transcripts=2)

            advantages: list[float] = []
            for g in range(0, len(episodes), config.group_size):
                group = episodes[g : g + config.group_size]
                mean = statistics.fmean(e.reward for e in group)
                advantages += [config.reward_coef * (e.reward - mean) for e in group]
            kept = [(e, a) for e, a in zip(episodes, advantages) if e.spans[0]]
            if not kept:
                logger.warning("step %d: every episode was empty, skipping the update", step)
                save_resumable(step + 1, metrics)
                ml_logger.log_metrics(metrics, step=step)
                continue
            episodes = [e for e, _ in kept]

            teacher_lps = None
            if routes:
                score_start = time.time()
                try:
                    teacher_lps = score_by_domain(
                        client,
                        episodes,
                        routes,
                        max_prompts_per_request=config.teacher_prompts_per_request,
                    )
                except TeacherWindowError as exc:
                    raise TeacherWindowError(f"step {step}: {exc}") from None
                student_lps = [e.logprobs for e in episodes]
                metrics.update(
                    {
                        f"train/{name}": value
                        for name, value in reverse_kl_estimates(student_lps, teacher_lps).items()
                    }
                )
                clip_negative = (
                    config.teacher_clip
                    if config.teacher_clip_negative is None
                    else config.teacher_clip_negative
                )
                fraction = clipped_fraction(
                    student_lps,
                    teacher_lps,
                    clip=config.teacher_clip,
                    clip_negative=clip_negative,
                )
                if fraction is not None:
                    metrics["teacher/clipped_fraction"] = fraction
                if multi:
                    metrics.update(
                        domain_metrics(
                            episodes,
                            student_lps,
                            teacher_lps,
                            clip=config.teacher_clip,
                            clip_negative=clip_negative,
                        )
                    )
                metrics["time/teacher_score"] = time.time() - score_start

            sequences, shifted = train_sequences(episodes, [a for _, a in kept], teacher_lps)
            kwargs, context = collate(
                sequences,
                pad_token_id=student.tok.pad_token_id or student.tok.eos_token_id,
                max_seq_len=max_seq_len,
                temperature=config.temperature,
            )
            n_tokens = sum(e.agent_tokens for e in episodes)
            if shifted is not None:
                context["teacher_log_probs_shifted"] = shifted_tensor(shifted, context["loss_mask"])
            if controls:
                # The importance ratio's denominator: the sampler's log-prob of each trained token.
                sampler_rows = shifted_rows(episodes, [e.logprobs for e in episodes], "sampler log-probs")
                context["old_log_probs_shifted"] = shifted_tensor(sampler_rows, context["loss_mask"])

            learning_rate = lr_at(step, peak_lr, config, config.max_steps)
            train_start = time.time()
            fwd_bwd_result = forward_backward(
                client,
                student_job,
                kwargs,
                context=context,
                processing=processing_block(config, global_batch_size=len(sequences)),
            )
            server = fwd_bwd_result.get("metrics") or {}
            if routes:
                covered = float(server.get("teacher_term_token_count") or 0.0)
                if covered != n_tokens:
                    raise RuntimeError(
                        f"step {step}: the teacher term covered {covered} tokens, "
                        f"expected {n_tokens}; stopped before the optimizer step"
                    )
            try:
                metrics.update(ratio_metrics(controls, server))
            except RuntimeError as exc:
                raise RuntimeError(f"step {step}: {exc}") from None
            step_result = optimizer_step(client, student_job, learning_rate=learning_rate)
            metrics.update(server)
            metrics.update(step_result.get("metrics") or {})
            if step_result.get("grad_norm") is not None:
                metrics["optim/grad_norm"] = float(step_result["grad_norm"])
            sync_weights(
                client,
                student_job,
                weight_format=weight_format,
                bucket_size=config.weight_sync_bucket_size,
                target_sub_job_ids=sync_targets,
            )
            metrics.update(
                {
                    "optim/lr": learning_rate,
                    "train/avg_loss": float(fwd_bwd_result.get("avg_loss", float("nan"))),
                    "train/sequences": float(len(sequences)),
                    "train/agent_tokens": float(n_tokens),
                    "time/train": time.time() - train_start,
                }
            )
            save_resumable(step + 1, metrics)
            metrics["time/total"] = time.time() - start
            ml_logger.log_metrics(metrics, step=step)

        if config.eval_every > 0:
            ml_logger.log_metrics(evaluate(config.max_steps), step=config.max_steps)
            logger.info(
                "%s accuracy: step %d %.4f, final %.4f",
                task.name,
                history[0]["step"],
                history[0]["test/correct"],
                history[-1]["test/correct"],
            )

        saved = save_example_checkpoints(client, student_job)
        logger.info(
            "Saved weights-only checkpoint_id=%s from job %s",
            saved["weights-only"].get("checkpoint_id"),
            student_job,
        )
    ml_logger.close()


def train(config: Config, task: Task) -> None:
    from tinker_cookbook.utils.ml_log import configure_logging_module

    # setup_logging reconfigures the same handlers once the jobs run; until then
    # these keep each created job id in the log, so an interrupted start can be cancelled.
    Path(config.log_path).mkdir(parents=True, exist_ok=True)
    configure_logging_module(str(Path(config.log_path) / "logs.log"))
    if config.debug_image_tag:
        os.environ[DEBUG_OPTIONS_ENV] = "1"
        logger.info("Using debug image_tag=%s", config.debug_image_tag)
    _train(config, task)
    logger.info("Training completed")
