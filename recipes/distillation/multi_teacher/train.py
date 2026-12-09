"""Multi-teacher entrypoint: wiki-search split into domains, each scored by its own teacher."""

from pathlib import Path

import chz
from recipes.distillation.domains import MultiDomainTask
from recipes.distillation.domains import SplitTask
from recipes.distillation.runner import job_bodies
from recipes.distillation.runner import teacher_specs
from recipes.distillation.runner import train
from recipes.distillation.runner import validate_config
from recipes.distillation.tasks.wiki_search import DEFAULT_INDEX_DIR
from recipes.distillation.tasks.wiki_search import WikiSearchTask
from recipes.utils import DEFAULT_DISTILLATION_CONTEXT
from recipes.utils import DEFAULT_DISTILLATION_JUDGE
from recipes.utils import DEFAULT_DISTILLATION_JUDGE_GPUS
from recipes.utils import DEFAULT_DISTILLATION_JUDGE_MAX_SEQ_LEN
from recipes.utils import DEFAULT_DISTILLATION_STUDENT
from recipes.utils import DEFAULT_DISTILLATION_STUDENT_MAX_SEQ_LEN
from recipes.utils import DEFAULT_DISTILLATION_TEACHER
from recipes.utils import DEFAULT_DISTILLATION_TEACHER_GPUS
from recipes.utils import DEFAULT_DISTILLATION_TEACHER_MAX_SEQ_LEN

DEFAULT_TEACHERS = str(Path(__file__).resolve().with_name("teachers.json"))


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None
    judge_job_id: str | None = None

    # One teacher per domain: a JSON file or inline JSON (see teachers.json). Each
    # teacher's job comes from its own entry; teacher=, teacher_context=,
    # teacher_max_seq_len= and teacher_gpus= are the defaults for entries that omit them.
    teachers: str = DEFAULT_TEACHERS
    # "separate": one sampling-only job per teacher. "same_job": every teacher is a
    # sampling sub-job of the student's job, after the student's own sampler.
    teacher_layout: str = "separate"
    student: str = DEFAULT_DISTILLATION_STUDENT
    teacher: str = DEFAULT_DISTILLATION_TEACHER
    # The model that grades final answers; None lets the first teacher's job judge.
    judge: str | None = DEFAULT_DISTILLATION_JUDGE
    context: str = DEFAULT_DISTILLATION_CONTEXT
    teacher_context: str | None = None
    judge_context: str = DEFAULT_DISTILLATION_CONTEXT
    hardware: str = "h200"
    lora: bool = False
    student_max_seq_len: int | None = DEFAULT_DISTILLATION_STUDENT_MAX_SEQ_LEN
    teacher_max_seq_len: int | None = DEFAULT_DISTILLATION_TEACHER_MAX_SEQ_LEN
    judge_max_seq_len: int | None = DEFAULT_DISTILLATION_JUDGE_MAX_SEQ_LEN
    teacher_gpus: int | None = DEFAULT_DISTILLATION_TEACHER_GPUS
    judge_gpus: int | None = DEFAULT_DISTILLATION_JUDGE_GPUS
    job_config: str | None = None
    judge_job_config: str | None = None
    index_dir: str = str(DEFAULT_INDEX_DIR)

    questions_per_step: int = 32
    group_size: int = 4
    max_turns: int = 10
    turn_max_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 1.0
    eval_temperature: float = 0.7
    eval_top_p: float = 0.8
    eval_top_k: int = 20

    max_steps: int = 40
    warmup_steps: int = 2
    lr_schedule: str = "cosine"
    min_lr_ratio: float = 0.1
    # None keeps the student job's optimizer lr as the schedule's peak.
    peak_lr: float | None = None

    teacher_tau: float = 1.0
    teacher_clip: float = 3.0
    teacher_clip_negative: float | None = 1.0
    reward_coef: float = 0.0
    eps_clip: float = 0.2
    loss_agg_mode: str = "token-mean"
    entropy_coeff: float = 0.0

    eval_every: int = 5
    n_eval: int = 100
    eval_samples: int = 2
    evaluate_teacher: bool = True
    max_prompts_per_request: int | None = 32
    teacher_prompts_per_request: int | None = 8
    seed: int = 0

    weight_sync_bucket_size: int | None = None
    debug_image_tag: str | None = None
    log_path: str = "/tmp/cortex-training-recipes/multi-teacher-distillation"
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False

    # Single-teacher settings, rejected when set: per-teacher job ids and files go in teachers=.
    teacher_job_id: str | None = None
    teacher_job_config: str | None = None


def wiki_search_domains(config: Config) -> MultiDomainTask:
    """Wiki-search split into one disjoint question slice per teacher, in the teachers' order."""
    specs = teacher_specs(config) or []
    base = WikiSearchTask(index_dir=config.index_dir)
    return MultiDomainTask([(spec.domain, SplitTask(base, i, len(specs))) for i, spec in enumerate(specs)])


def main(config: Config) -> None:
    train(config, wiki_search_domains(config))


__all__ = [
    "Config",
    "job_bodies",
    "main",
    "train",
    "validate_config",
    "wiki_search_domains",
]

if __name__ == "__main__":
    chz.nested_entrypoint(main)
