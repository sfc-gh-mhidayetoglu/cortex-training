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

"""Periodic resumable checkpoints of a distillation run, and the state a resume restores.

The student's model and optimizer live in the training sub-job's resumable
checkpoints, in the job's checkpoint store. Everything else a resume needs is on
this side and goes in ``run_state.json`` under the run's ``log_path``: the
settings the checkpoints depend on (``fingerprint``), and one record per save
with the step, the checkpoint id, the job that holds it, and the batcher's
position in every domain's question pool and its random state. The learning
rate is a function of the step, so the step restores the schedule too.

Teachers are frozen and keep no state: a resume recreates them, or attaches to
running ones.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from recipes.distillation.domains import DomainBatcher

STATE_FILE = "run_state.json"
STATE_VERSION = 1


class ResumeError(ValueError):
    """The run state cannot resume this run."""


def state_path(log_path: str | Path) -> Path:
    return Path(log_path) / STATE_FILE


def read_state(log_path: str | Path) -> dict[str, Any] | None:
    path = state_path(log_path)
    if not path.is_file():
        return None
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("version") != STATE_VERSION:
        raise ResumeError(f"{path} has state version {state.get('version')!r}, not {STATE_VERSION}")
    return state


def write_state(log_path: str | Path, state: dict[str, Any]) -> Path:
    """Replace the run state atomically, so an interrupted write leaves the previous one."""
    path = state_path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def new_state(fingerprint: dict[str, Any]) -> dict[str, Any]:
    return {"version": STATE_VERSION, "fingerprint": fingerprint, "records": [], "superseded": []}


def set_aside(log_path: str | Path) -> Path | None:
    """Rename an earlier run's state out of the way of a fresh run; returns the new name."""
    path = state_path(log_path)
    if not path.is_file():
        return None
    target = path.with_name(f"{path.stem}.{int(time.time())}{path.suffix}")
    os.replace(path, target)
    return target


# --- what a checkpoint depends on -------------------------------------------------


def fingerprint(
    *,
    student: Mapping[str, Any],
    teachers: Sequence[Mapping[str, Any]],
    data: Mapping[str, Any],
    schedule: Mapping[str, Any],
) -> dict[str, Any]:
    """The settings a resumed run must share with the run that saved the checkpoint.

    ``student`` is the training sub-job's model, GPU count and adapter (the
    optimizer state is sharded over the GPUs), ``teachers`` each teacher's role,
    model and starting weights in order, ``data`` what decides each step's
    questions, and ``schedule`` the learning-rate schedule.
    """
    return json.loads(
        json.dumps({"student": student, "teachers": list(teachers), "data": data, "schedule": schedule})
    )


def check_fingerprint(saved: Mapping[str, Any], current: Mapping[str, Any], where: Path) -> None:
    """Reject a resume whose settings differ from the run that saved the state."""
    diffs = []
    for section in sorted(set(saved) | set(current)):
        old, new = saved.get(section), current.get(section)
        if old == new:
            continue
        if isinstance(old, Mapping) and isinstance(new, Mapping):
            for key in sorted(set(old) | set(new)):
                if old.get(key) != new.get(key):
                    diffs.append(f"{section}.{key}: saved {old.get(key)!r}, now {new.get(key)!r}")
        else:
            diffs.append(f"{section}: saved {old!r}, now {new!r}")
    if diffs:
        raise ResumeError(
            f"the run state in {where} was saved with other settings; resume with the same teachers= "
            "and settings, or start a new run in another log_path:\n  " + "\n  ".join(diffs)
        )


# --- the batcher ------------------------------------------------------------------


def _encode_rng(rng: random.Random) -> list:
    version, internal, gauss = rng.getstate()
    return [version, list(internal), gauss]


def _decode_rng(value: Sequence) -> tuple:
    version, internal, gauss = value
    return (version, tuple(internal), gauss)


def batcher_state(batcher: DomainBatcher, pools: Mapping[Any, Sequence[Any]]) -> dict[str, Any]:
    """The batcher's position: each domain's pool order (as indices into ``pools``), cursor, and the RNG."""
    domains = []
    for domain, pool in batcher.pools.items():
        index = {id(problem): i for i, problem in enumerate(pools[domain])}
        domains.append(
            {"domain": domain, "order": [index[id(p)] for p in pool], "cursor": batcher.cursors[domain]}
        )
    return {"rng": _encode_rng(batcher.rng), "domains": domains}


def restore_batcher(batcher: DomainBatcher, pools: Mapping[Any, Sequence[Any]], state: Mapping[str, Any]) -> None:
    """Put ``batcher`` (built from the same ``pools``) back where :func:`batcher_state` found it."""
    saved = {entry["domain"]: entry for entry in state["domains"]}
    if set(saved) != set(batcher.pools):
        raise ResumeError(f"the saved batcher has domains {sorted(map(str, saved))}, not {sorted(map(str, batcher.pools))}")
    for domain, entry in saved.items():
        pool = pools[domain]
        order = entry["order"]
        if sorted(order) != list(range(len(pool))):
            raise ResumeError(f"the saved order of domain {domain!r} does not cover its {len(pool)} training questions")
        if not 0 <= entry["cursor"] <= len(pool):
            raise ResumeError(f"the saved cursor of domain {domain!r} is out of range")
    for domain, entry in saved.items():
        batcher.pools[domain] = [pools[domain][i] for i in entry["order"]]
        batcher.cursors[domain] = entry["cursor"]
    batcher.rng.setstate(_decode_rng(state["rng"]))


# --- records ----------------------------------------------------------------------


def parse_resume(value: Any) -> int | str:
    """``resume=``: ``latest``, a step number, or a checkpoint id."""
    if isinstance(value, bool):
        raise ValueError(f"resume must be 'latest', a step, or a checkpoint id, got {value!r}")
    if isinstance(value, int):
        if value < 1:
            raise ValueError(f"resume step must be at least 1, got {value}")
        return value
    text = str(value).strip()
    if not text:
        raise ValueError("resume must be 'latest', a step, or a checkpoint id, got an empty string")
    if text.isdigit():
        return parse_resume(int(text))
    return text


def select_record(
    records: Sequence[Mapping[str, Any]], resume: int | str, source_job_id: str | None = None
) -> dict[str, Any]:
    """The record ``resume`` names among the records of ``source_job_id`` (any job when None).

    ``latest`` is the highest step; a step saved twice resolves to its last record.
    """
    candidates = [r for r in records if source_job_id is None or r.get("job_id") == source_job_id]
    if not candidates:
        jobs = sorted({str(r.get("job_id")) for r in records})
        raise ResumeError(
            f"no checkpoint saved by job {source_job_id} (saved by {jobs})" if records else "no checkpoint records"
        )
    if resume == "latest":
        return dict(max(reversed(candidates), key=lambda r: r["step"]))
    key = "step" if isinstance(resume, int) else "checkpoint_id"
    matches = [r for r in candidates if r.get(key) == resume]
    if not matches:
        have = sorted({str(r.get(key)) for r in candidates})
        raise ResumeError(f"no checkpoint record with {key} {resume!r} (have {have})")
    return dict(matches[-1])


def supersede(state: dict[str, Any], step: int) -> list[int]:
    """Move the records past ``step`` aside: the resumed run trains those steps again."""
    kept = [r for r in state["records"] if r["step"] <= step]
    dropped = [r for r in state["records"] if r["step"] > step]
    state["records"] = kept
    state["superseded"] = [*state.get("superseded", []), *({**r, "superseded_at": time.time()} for r in dropped)]
    return [r["step"] for r in dropped]


def checkpoint_record(
    step: int, result: Mapping[str, Any], *, job_id: str, batcher: dict[str, Any], jobs: Mapping[str, str]
) -> dict[str, Any]:
    """One save: ``step`` steps done, its resumable checkpoint, and the batcher before step ``step``."""
    return {
        "step": step,
        "checkpoint_id": result.get("checkpoint_id"),
        "checkpoint_type": "resumable",
        "stage_path": result.get("stage_path"),
        "job_id": job_id,
        "jobs": dict(jobs),
        "saved_at": time.time(),
        "batcher": batcher,
    }
