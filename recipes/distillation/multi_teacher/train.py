"""Multi-teacher entrypoint: wiki-search split into domains, each scored by its own teacher."""

from pathlib import Path

import chz
from recipes.distillation.domains import MultiDomainTask
from recipes.distillation.domains import SplitTask
from recipes.distillation.runner import job_bodies
from recipes.distillation.runner import teacher_specs
from recipes.distillation.runner import train
from recipes.distillation.runner import validate_config
from recipes.distillation.tasks.gsm8k_calculator import Gsm8kCalculatorTask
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
    # "same_job": every teacher is a sampling sub-job of the student's job, after the
    # student's own sampler. "separate": one sampling-only job per teacher.
    teacher_layout: str = "same_job"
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
    # Each teacher's task, comma-separated in the teachers' order (see TASKS); teachers
    # naming the same task get disjoint slices of it. None gives every teacher wiki-search.
    domain_tasks: str | None = None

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
    # CISPO loss against the student's sampler (off by default). trust_region=True turns on
    # is_weight_clip_max=1e4, prob_diff_mask_max_neg=0.2 and log_ratio_sq_coef=1e-3; a value
    # set here replaces its default, and any value set turns on use_cispo_loss.
    trust_region: bool = False
    use_cispo_loss: bool | None = None
    is_weight_clip_max: float | None = None
    prob_diff_mask_max_neg: float | None = None
    log_ratio_sq_coef: float | None = None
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

    # A resumable checkpoint (model and optimizer) every save_every steps, recorded with the
    # data position in run_state.json under log_path; 0 saves none.
    save_every: int = 0
    # Resume the run in log_path: "latest", a step, or a checkpoint id from run_state.json.
    # With job_id= the checkpoint loads into that running student job; without it a new
    # student job starts from it, and the teachers are created again from teachers=.
    resume: str | None = None
    # Only resume from checkpoints this job saved.
    resume_source_job_id: str | None = None

    weight_sync_bucket_size: int | None = None
    debug_image_tag: str | None = None
    log_path: str = "/tmp/cortex-training-recipes/multi-teacher-distillation"
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False

    # Single-teacher settings, rejected when set: per-teacher job ids and files go in teachers=.
    teacher_job_id: str | None = None
    teacher_job_config: str | None = None


TASKS = {
    "wiki-search": lambda config: WikiSearchTask(index_dir=config.index_dir),
    "gsm8k-calculator": lambda config: Gsm8kCalculatorTask(),
}


def task_names(config: Config) -> list[str]:
    """Each teacher's task, in the teachers' order: ``domain_tasks=``, or wiki-search for every teacher."""
    specs = teacher_specs(config) or []
    if config.domain_tasks is None:
        return ["wiki-search"] * len(specs)
    names = [name.strip() for name in config.domain_tasks.split(",")]
    if len(names) != len(specs):
        raise ValueError(f"domain_tasks names {len(names)} tasks for {len(specs)} teachers; name one per teacher")
    unknown = sorted(set(names) - set(TASKS))
    if unknown:
        raise ValueError(f"unknown tasks {unknown} in domain_tasks; known: {sorted(TASKS)}")
    return names


def domain_task(config: Config) -> MultiDomainTask:
    """One domain per teacher, in the teachers' order; a task named by several teachers is split between them."""
    specs = teacher_specs(config) or []
    names = task_names(config)
    tasks = {name: TASKS[name](config) for name in dict.fromkeys(names)}
    domains = []
    for spec, name in zip(specs, names):
        sharing = [i for i, other in enumerate(names) if other == name]
        part = sharing.index(len(domains))
        task = tasks[name] if len(sharing) == 1 else SplitTask(tasks[name], part, len(sharing))
        domains.append((spec.domain, task))
    return MultiDomainTask(domains)


def wiki_search_domains(config: Config) -> MultiDomainTask:
    """Wiki-search split into one disjoint question slice per teacher, in the teachers' order."""
    specs = teacher_specs(config) or []
    base = WikiSearchTask(index_dir=config.index_dir)
    return MultiDomainTask([(spec.domain, SplitTask(base, i, len(specs))) for i, spec in enumerate(specs)])


def main(config: Config) -> None:
    train(config, domain_task(config))


__all__ = [
    "TASKS",
    "Config",
    "domain_task",
    "job_bodies",
    "main",
    "train",
    "validate_config",
    "wiki_search_domains",
]

if __name__ == "__main__":
    chz.nested_entrypoint(main)
