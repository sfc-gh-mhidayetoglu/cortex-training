# On-Policy Distillation

Train a small student model to use tools like a larger teacher, on the
student's own attempts. Each step, the student answers trivia questions by
searching a fixed Wikipedia corpus with three tools over several turns, a
frozen teacher scores every token the student wrote, and the student is updated
toward the tokens the teacher prefers. The default run distills Qwen3.8-27B into
Qwen3.5-4B and raises held-out accuracy from about 69% to about 82% in 40
steps; with Qwen3.5-2B as the student, accuracy rises from about 40% to 67–74%.

## How it works

The example creates three jobs:

- **Student**: a training sub-job and a sampling sub-job of the same model.
  The sampling sub-job plays episodes, and weight sync copies each update from
  training to sampling.
- **Teacher**: a separate sampling-only job. It never trains and never
  receives weight syncs.
- **Judge**: a separate sampling-only job that grades final answers against
  the reference answer. With `judge=None` the teacher job judges.

An **episode** is one attempt at one question: the student calls tools
(`wiki_search_pages`, `wiki_view_sections`, `wiki_read_section`) until it gives
a final answer, uses `max_turns` turns, writes a `turn_max_tokens`-token turn,
or fills its context. Each training step:

1. The student plays `group_size` episodes for each of `questions_per_step`
   questions. Episodes advance in lockstep: each round is one batched generate
   request for every episode still running, followed by the tool calls it
   produced. Tool results are appended as tokens, so the conversation is never
   re-rendered and the training sequence is exactly what the student was
   sampled on.
2. The judge grades each final answer (logged, and used only with
   `reward_coef > 0`).
3. The teacher scores each episode in one prefill: the same conversation in the
   teacher's chat format, sent as one pre-tokenized prompt with
   `prompt_logprobs: 0` and `max_tokens: 1` (see
   [Per-token log probabilities](../../docs/reference/rest-api.md#per-token-log-probabilities)).
   The student and teacher share a tokenizer, so the student's tokens are
   scored exactly as written.
4. Each episode is one training sequence. The loss covers only the student's
   own tokens, including the end-of-turn token after each turn; tool results,
   prompts and chat-template markup are context. The teacher scores go in
   `context["teacher_log_probs_shifted"]`, aligned so that position `i` scores
   the token at `i + 1`, and the student trains with the `grpo` loss's teacher
   term (see
   [Teacher term for on-policy distillation](../../docs/reference/rest-api.md#teacher-term-for-on-policy-distillation)).
   Each token's advantage becomes
   `teacher_tau * clamp(log p_teacher - log p_student, -teacher_clip_negative, teacher_clip)`,
   which on average follows the gradient of the reverse KL from student to
   teacher.

This is the formulation from Thinking Machines'
[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
and tinker-cookbook's `distillation/train_on_policy.py`, applied per token over
whole multi-turn episodes, with the KL advantage clipped and the learning rate
decayed.

The student and teacher must share a tokenizer, so pick a teacher from the
student's model family. Before it creates any job, the example checks this,
checks that the tool turns it appends match each model's chat template, and
checks that the teacher's window fits the longest conversation it will score.
It also checks every teacher score, and checks that the server's teacher term
covered exactly the scored tokens. Updates are fully on-policy: by default no
`old_log_probs_shifted` is sent, so `eps_clip` has no effect; with
`trust_region=true` (see [Trust region](#trust-region)) the student's sampler
log probabilities are sent for the CISPO importance ratio.

## Run

The default distills Qwen3.8-27B into Qwen3.5-4B, using six H200 GPUs: one
training and one sampling GPU for the student, two for the teacher, and two for
the judge. Check capacity first with `cortex-training capacity`. Install the
dependencies listed in the [examples prerequisites](../README.md#prerequisites),
including `chromadb`, which only this example needs (for the wiki-search title
index):

```bash
uv pip install chromadb
python -m recipes.distillation.on_policy.train
```

The other validated pair:

```bash
# Qwen3.8-27B -> Qwen3.5-2B
python -m recipes.distillation.on_policy.train \
  student=Qwen/Qwen3.5-2B
```

A default run takes about 3 hours: about 4 minutes per training step plus about
2.5 minutes per evaluation, with `eval_every=5`. All jobs are cancelled after
the final checkpoint is saved.

- **Questions:** [`willcb/wiki-trivia-questions-v4`](https://huggingface.co/datasets/willcb/wiki-trivia-questions-v4),
  478 trivia questions, each written from one page of the corpus. The dataset
  has a single split, so a fixed sample of `n_eval=100` questions (chosen by
  `seed`) is held out for evaluation and the other 378 are training questions.
  It is loaded at a pinned revision (`QUESTIONS_REVISION` in
  `tasks/wiki_search.py`), so the split matches the results below.
- **Corpus:** [`willcb/rare-wiki-pages`](https://huggingface.co/datasets/willcb/rare-wiki-pages),
  2,590 Wikipedia articles stored as markdown, loaded at a pinned revision
  (`CORPUS_REVISION`). It is static: no live Wikipedia or network search is
  involved. `wiki_search_pages` searches page **titles** with ChromaDB's
  default local embedding model and returns the 10 closest. The title index is
  built on the first run (about a minute, including an 80 MB model download)
  and cached under `index_dir/<corpus revision>`. Tool results are cut at 8,000
  characters. The task, tools, system prompt and judge prompt follow
  PrimeIntellect's `wiki_search` environment.
- **Student:** `Qwen/Qwen3.5-4B` (or `Qwen/Qwen3.5-2B`), full-parameter,
  thinking off.
- **Teacher:** `Qwen/Qwen3.8-27B` (92.5% on the same evaluation), thinking off,
  sampling only.
- **Judge:** `Qwen/Qwen3-30B-A3B`, thinking off, temperature 0, answering yes or
  no. It is fixed across teachers so their results are comparable.

## How the jobs are built

`make_distillation_config` builds the student and teacher from the
[model catalog](../../model-catalog/README.md), and `make_config` builds the
judge:

- **Student:** the training and inference files for `student=`, `context=`,
  `hardware=` and `lora=` (default `false`), combined like an RL job but without
  router replay. Then `distillation/overrides.json` shrinks it to the validated
  footprint (1 + 1 GPUs, batch 1, peak learning rate 1e-6, micro-batches of up
  to 16,384 tokens), and `student_max_seq_len=` (default 16384) sizes both
  sub-jobs. Keep the training and sampling GPU counts equal: on H200, weight
  sync between a 1-GPU and a multi-GPU sub-job fails.
- **Teacher:** the full-weights inference file for `teacher=` (in
  `teacher_context=`, which defaults to `context=`), sized by
  `teacher_max_seq_len=` (default 20480) and `teacher_gpus=` (default 2, which
  also sets tensor parallelism). The teacher scores whole conversations in its
  own chat format, so its window must exceed the student's by the extra tokens
  its prompt and turn headers add; the example computes that margin before
  creating any job. For the validated pairs the margin is 0.
- **Judge:** the full-weights inference file for `judge=` (in `judge_context=`,
  default `standard`), sized by `judge_max_seq_len=` (default 20480) and
  `judge_gpus=` (default 2).

Each run writes the jobs it builds from the catalog (not `job_config=` files or
attached jobs) to `configs/` under its `log_path`, next to its logs. To
customize them, edit copies and pass their paths back with `job_config=`,
`teacher_job_config=` and `judge_job_config=`. To attach to running jobs
instead, use `job_id=`, `teacher_job_id=` and `judge_job_id=`; attached jobs
are left running, so several runs can share one teacher and one judge. To build
the student and teacher jobs without running the example:

```bash
python -m recipes.utils --distillation \
  --student Qwen/Qwen3.5-4B --teacher Qwen/Qwen3.8-27B --context standard \
  --student-max-seq-len 16384 --teacher-max-seq-len 20480 \
  --override recipes/distillation/overrides.json -o dist.json
```

This writes `dist.json` (student) and `dist.teacher.json` (teacher). Without
`--override`, the student gets the catalog's full size: 8 training and 8
sampling GPUs. The command does not apply `teacher_gpus=`, so the teacher keeps
the catalog's GPU count.

## Expected Results

Validated on H200s with the default settings except `eval_every=1`. Accuracy is
the share of 200 held-out episodes (100 questions × `eval_samples=2`,
temperature 0.7) that the judge accepts; each evaluation has a standard error of
about ±4 points, so the table also gives the mean of the last ten evaluations.

| Teacher → student | Step 0 | Lowest (step) | Mean of steps 31–40 | Step 40 |
|---|---|---|---|---|
| Qwen3.8-27B → Qwen3.5-4B (default) | 68.5% | 52.5% (5) | 82.2% | 82.5% |
| Qwen3.8-27B → Qwen3.5-2B | 43.5% | 8.5% (6) | 67.3% | 70.0% |

Every run dips around steps 3–8, near the peak learning rate: the student
starts calling more tools instead of answering, and the share of episodes that
reach `max_turns` without an answer jumps (to 89–100% for the 2B runs). The
students then recover and end well above where they started: they answer more
often (the 2B's answered share rises from about 50% to 74–78%) and use fewer
turns. Logged metrics:

| Metric | Meaning |
|---|---|
| `test/correct` | Share of held-out episodes the judge accepts |
| `test/end_answer`, `test/end_max_turns`, `test/end_context`, `test/end_length`, `test/end_empty` | How evaluation episodes ended |
| `test/turns`, `test/tool_calls`, `test/agent_tokens` | Turns, tool calls, and student tokens per evaluation episode |
| `teacher/test/*` | The same, with the teacher as the agent, at step 0 |
| `rollout/*` | The same for the training episodes |
| `train/kl/k1_per_token`, `train/kl/k3_per_token` | Reverse-KL estimates on the training episodes, from the student's sampling log probabilities |
| `teacher_term_token_count`, `teacher_log_ratio_sum`, `teacher_clipped_log_ratio_sum` | The server's teacher-term metrics |
| `teacher/clipped_fraction` | Share of trained tokens whose `log p_teacher - log p_student` falls outside the clip, using the student's sampling log probabilities |

Every episode is also written to `log_path`: `train_episodes.jsonl` and
`eval_episodes.jsonl` record each final answer, its grade, and how the episode
ended, with a few full transcripts per step.

## Options

| Argument | Default | Meaning |
|---|---|---|
| `student=`, `teacher=`, `judge=`, `context=`, `hardware=`, `lora=` | see above | Which catalog files to use. `judge=None` lets the teacher judge |
| `student_max_seq_len=`, `teacher_max_seq_len=`, `judge_max_seq_len=` | 16384, 20480, 20480 | Context windows. The teacher's must cover the student's plus its header margin |
| `teacher_gpus=`, `judge_gpus=` | 2, 2 | GPUs and tensor parallelism for the teacher and judge. `None` keeps the catalog's |
| `max_steps=`, `questions_per_step=`, `group_size=` | 40, 32, 4 | Loop size. `group_size` matters only for `reward_coef` |
| `max_turns=`, `turn_max_tokens=` | 10, 1024 | Episode limits |
| `lr_schedule=` | `cosine` | Decays to `min_lr_ratio` of the peak after `warmup_steps` (default 2) |
| `teacher_clip=`, `teacher_clip_negative=` | 3, 1 | Limit how hard any one token is pushed up and down |
| `teacher_tau=` | 1 | Weight of the teacher term |
| `trust_region=` | `false` | CISPO loss with a one-sided trust region and a squared log-ratio penalty against the student's sampler; see [Trust region](#trust-region) |
| `use_cispo_loss=`, `is_weight_clip_max=`, `prob_diff_mask_max_neg=`, `log_ratio_sq_coef=` | unset | Set one CISPO control, or replace one of the `trust_region` values |
| `reward_coef=` | 0 | Adds a group-centred judge reward. `teacher_tau=0 reward_coef=1` runs plain GRPO on that reward with no teacher job |
| `eval_every=`, `n_eval=`, `eval_samples=` | 5, 100, 2 | Held-out evaluation. Evaluation does not change training |
| `max_prompts_per_request=`, `teacher_prompts_per_request=` | 32, 8 | Split generate and teacher-scoring requests into chunks |
| `wandb_project=`, `sf_tracking=` | off | [Experiment tracking](../../docs/guides/operations/wandb.md) |

## Trust region

By default the student trains on the plain `grpo` policy gradient, and each
token's advantage carries the teacher term. `trust_region=true` switches both
examples to the loss of multi-teacher on-policy distillation (MOPD) papers and
prime-rl's `ref_kl` loss, using the `grpo` loss's
[ratio controls for the CISPO loss](../../docs/reference/rest-api.md#ratio-controls-for-the-cispo-loss):

| Key in `processing.config` | `trust_region=true` | Effect |
|---|---|---|
| `use_cispo_loss` | `true` | Weights each token's gradient by its importance ratio `r = p_student / p_sampler`, detached and capped: `-min(r, is_weight_clip_max) * A * log p_student` |
| `is_weight_clip_max` | `1e4` | The cap on `r`, as in prime-rl's `ref_kl` loss |
| `prob_diff_mask_max_neg` | `0.2` | One-sided trust region: drops tokens with a negative advantage whose probability fell more than 0.2 below the sampler's |
| `log_ratio_sq_coef` | `1e-3` | Adds `1e-3 * (log p_student - log p_sampler)^2` over every trained token, MOPD's penalty on drift from the sampler |

`A` is the token's advantage: the teacher term
`teacher_tau * clamp(log p_teacher - log p_student, -teacher_clip_negative, teacher_clip)`,
plus the judge reward with `reward_coef`. Each step trains once on the
episodes the student just sampled, so `r` departs from 1 only by the
difference between the trainer's and the sampler's numerics; the trust region
and the penalty keep that difference from steering the update. prime-rl drops a
token whose probability fell by more than 0.2 whatever its advantage; the
server's mask drops it only when its advantage, teacher term included, is
negative, so a token the teacher prefers is kept.

Setting `is_weight_clip_max=`, `prob_diff_mask_max_neg=` or `log_ratio_sq_coef=`
replaces that value; without `trust_region` each one turns on
`use_cispo_loss` alone, and `use_cispo_loss=true` with no other key runs CISPO
with the server's default cap. With any of them, every training request also
carries the student's sampler log probabilities in
`context["old_log_probs_shifted"]`, aligned like the teacher's, and the run
requires `temperature=1` and `top_p=1`, because a tempered or truncated
sampler's log probabilities are not comparable with the trainer's. Values must
be finite, and non-negative (`is_weight_clip_max` positive).
`use_cispo_loss=false` together with another control is rejected.

When `prob_diff_mask_max_neg` or `log_ratio_sq_coef` is set, the server returns
its ratio metrics (`ratio_trainable_token_count`,
`ratio_mask_dropped_token_count`, `ratio_mask_kept_k3_sum`, and the mass
sums), and the run logs them with:

| Metric | Meaning |
|---|---|
| `ratio/dropped_fraction` | Share of trained tokens the trust region drops |
| `ratio/kept_k3_per_token` | Mean `exp(d) - 1 - d` over the kept tokens, `d` being the trainer's minus the sampler's log probability |
| `ratio/pos_kept_mass_fraction`, `ratio/neg_kept_mass_fraction` | Share of the positive and negative advantage mass the trust region keeps |

A server that returns no ratio metrics stops the run before the optimizer step,
like a teacher term that covered the wrong tokens.

```bash
python -m recipes.distillation.multi_teacher.train \
  group_size=1 reward_coef=0 teacher_clip=5 teacher_clip_negative=5 \
  lr_schedule=constant warmup_steps=0 peak_lr=2e-6 trust_region=true
```

## Multiple teachers

A student can learn several task domains at once, each from its own frozen
teacher: for example, one teacher per domain, each RL-trained from the
student's base model. `recipes/distillation/multi_teacher/train.py` runs the
same loop with `teachers=`, a JSON file (or inline JSON) that names one teacher
per domain:

```json
{
  "teachers": [
    {"domain": "swe", "teacher": "Qwen/Qwen3.6-35B-A3B", "gpus": 4,
     "external_stage_path": "@MY_DB.MY_SCHEMA.MODEL_IMPORT/swe-teacher"},
    {"domain": "math", "teacher": "Qwen/Qwen3.6-35B-A3B", "gpus": 1,
     "checkpoint_id": "cp_...", "source_job_id": "MATH_RL_JOB_ID"},
    {"domain": "sql", "job_id": "TEACHER_JOB_ID"},
    {"domain": "docs", "job_config": "docs-teacher.json", "weight": 0.5}
  ]
}
```

Each entry takes `domain` plus one way to get the job: `teacher` (a catalog
model, defaulting to `teacher=`), `job_config` (a job file used as is), or
`job_id` (attach to a running job that the entry describes; it is left
running; `teacher_layout=separate` only). `external_stage_path` starts the teacher from your own weights on a
stage (see [Start a Job From Your Own Weights](../../docs/guides/training/external-weights.md));
set `tokenizer` to a local copy of those weights' tokenizer files if it differs
from the base model's. `checkpoint_id` starts the teacher from a weights-only
checkpoint saved by Cortex Training, for example an RL run of the student's
base model; `source_job_id` names the job that saved it (the job need not still
be running). Both become the teacher sampling sub-job's `source_checkpoint_info`,
in either teacher layout, and cannot be combined with `external_stage_path` or
with a `job_config` file that sets its own. `context`, `max_seq_len` and `gpus` size a catalog
teacher and default to `teacher_context=`, `teacher_max_seq_len=` and
`teacher_gpus=`. `weight` is the domain's share of each step's questions; set
it on every teacher or none. Without weights, domains are sampled in
proportion to their training questions.

The task is a `MultiDomainTask` that combines one task per domain, and every
episode records its domain. Each step takes a fixed number of questions from
each domain, scores each domain's episodes with that domain's teacher (all
teachers at once), and puts the scores back in episode order before building
`teacher_log_probs_shifted`. The server applies one `grpo` teacher term to
every row and never sees which teacher scored it. Before it creates any job,
the example runs the single-teacher checks for every teacher against its own
domain: a shared tokenizer, tool turns that match its chat template, and a
window that fits that domain's longest conversation. `job_config=`, `job_id=`,
`judge=` and the other options work as above; set teacher job ids and files
per entry instead of `teacher_job_id=` and `teacher_job_config=`. With
`judge=None` the first teacher judges. `save_every=` and `resume=` save
resumable checkpoints and resume from them (see
[Resumable checkpoints and resume](#resumable-checkpoints-and-resume)).

The example splits wiki-search into one disjoint half of the questions per
entry of `multi_teacher/teachers.json`, and routes each half to its own
Qwen3.8-27B teacher. Both teachers are the same model, so the run exercises
the routing rather than different expertise. By default every teacher is a
sampling sub-job of the student's job (see [Teacher layouts](#teacher-layouts)),
so the run uses eight H200 GPUs in two jobs, two more than the single-teacher
run: a six-GPU job holding the student's training and sampling sub-jobs (one
GPU each) and both teachers (two GPUs each), and the two-GPU judge:

```bash
python -m recipes.distillation.multi_teacher.train
```

`domain_tasks=` gives each teacher its own task instead, as a comma-separated
list in `teachers=` order: `wiki-search`, or `gsm8k-calculator` (GSM8K math
word problems with one `calculate` tool for arithmetic, judged against the
reference's final number). Teachers that name the same task get disjoint
slices of it. For example, with teachers `math`, `wiki-a` and `wiki-b`,
`domain_tasks=gsm8k-calculator,wiki-search,wiki-search` gives the first all of
GSM8K and splits wiki-search between the other two. GSM8K has far more
questions than wiki-search, so set each teacher's `weight` to balance the
steps.

To train like multi-teacher on-policy distillation papers (one rollout per
question, no reward in the loss, a symmetric clip, and a constant learning
rate), add:

```bash
python -m recipes.distillation.multi_teacher.train \
  group_size=1 reward_coef=0 teacher_clip=5 teacher_clip_negative=5 \
  lr_schedule=constant warmup_steps=0 peak_lr=2e-6
```

`peak_lr=` replaces the student job's learning rate as the schedule's peak.
Add `trust_region=true` for their importance ratio, trust region and drift
penalty (see [Trust region](#trust-region)). A symmetric clip of 5 pushes answer tokens down as hard as it pushes them up;
see the troubleshooting note on students that stop answering before using it
with a weak student.

Besides the metrics above, which cover all domains together, a multi-teacher
run logs, for each domain:

| Metric | Meaning |
|---|---|
| `train/<domain>/kl/k1_per_token`, `train/<domain>/kl/k3_per_token` | Reverse-KL estimates against that domain's teacher |
| `teacher/<domain>/clipped_fraction` | Share of the domain's trained tokens outside the clip |
| `train/<domain>/sequences`, `train/<domain>/agent_tokens` | The domain's share of the step |
| `rollout/<domain>/*`, `test/<domain>/*` | Episode metrics for the domain's training and held-out episodes |
| `teacher/<domain>/test/*` | The domain's teacher as the agent on its own held-out questions, at step 0 |

Each line of `train_episodes.jsonl` and `eval_episodes.jsonl` also records its
`domain`.

### Teacher layouts

`teacher_layout=` chooses where the teachers run:

- `same_job` (the default): every teacher is a sampling sub-job of the
  student's job. The job holds the student's training sub-job
  (`training:0`), the student's sampling sub-job (`sampling:0`), then one
  sampling sub-job per teacher in `teachers=` order (`sampling:1`,
  `sampling:2`, ...). Each teacher sub-job is built from its catalog model,
  its `job_config` file's sampling sub-job, or its `external_stage_path` or
  `checkpoint_id`, and keeps its own GPUs, window and tensor parallelism.
- `separate`: every teacher is its own sampling-only job, built the same way.

```bash
python -m recipes.distillation.multi_teacher.train teacher_layout=separate
```

With `separate`, the default run uses the same eight GPUs in four jobs: the
two-GPU student, two two-GPU teachers, and the two-GPU judge.

| | `separate` | `same_job` |
|---|---|---|
| Jobs to create, wait for and cancel | One per teacher, plus student and judge | Student (with teachers) and judge |
| Scheduling | Each job is placed on its own; one can wait while others idle | All teachers are placed together with the student |
| Reuse | A teacher job can be attached with `job_id` and shared by several runs | Teachers live and die with the student's job |
| Hardware | Per job | Shared: every teacher must ask for the student's `hardware=` |

In `same_job`, every request names its sub-job: rollouts and evaluations go
to `sampling:0`, each domain's teacher scoring and step-0 teacher evaluation
go to that teacher's sub-job, and each weight sync updates `sampling:0` only
(the run stops if a teacher sub-job would be a target). The judge stays a
separate job; with `judge=None` the first teacher's sub-job (`sampling:1`)
judges. A teacher cannot set `job_id`, and `teacher_job_id=` is rejected,
because there is no separate teacher job to attach to. `job_id=` attaches to a
student job that was created with this layout and the same `teachers=`. The
run fails before creating any job if a teacher asks for other hardware, warns
when a teacher's job file sets job-level options it cannot carry over (only
its sampling sub-job is used), and logs a table of every sub-job's GPUs with
the total. The merged job is written to
`<log_path>/configs/<student>-<context>-<hardware>-<mode>-student-with-teachers.json`.

In testing, a job started sampling sub-jobs of different models (a Qwen3.5-4B
student next to Qwen3.8-27B teachers) and of different weights (a
Qwen3.6-35B-A3B student next to three teachers, each started from a
`checkpoint_id` saved by another job), and weight syncs to `sampling:0` left
every teacher's log-probs bit-identical. Sub-jobs started from
`external_stage_path` weights have not been tried in this layout.

### A Qwen3.6-35B-A3B student

`multi_teacher/qwen3.6-35b-a3b-student.json` is a full-weights
Qwen3.6-35B-A3B student: the catalog's training file (8 GPUs, `sp_size` 4,
`ep_size` 8) with a 16,384-token window, a 2e-6 learning rate, and the fused
cross-entropy head turned off, plus a one-GPU sampler (tensor parallelism 1).
`multi_teacher/teachers-qwen3.6-35b-a3b.json` adds three one-GPU
Qwen3.6-35B-A3B teachers, so in the default `same_job` layout the run is one
12-GPU job:

```bash
python -m recipes.distillation.multi_teacher.train judge=None \
  job_config=multi_teacher/qwen3.6-35b-a3b-student.json \
  teachers=multi_teacher/teachers-qwen3.6-35b-a3b.json \
  group_size=1 reward_coef=0 teacher_clip=5 teacher_clip_negative=5 \
  lr_schedule=constant warmup_steps=0 peak_lr=2e-6 \
  questions_per_step=32 max_turns=8 turn_max_tokens=1024 max_steps=20 eval_every=1000 n_eval=24
```

The file is used as is, so `overrides.json` and `student_max_seq_len=` do not
apply. With `ep_size` above 1 the service trains the model through PrimeRL,
whose default fused (`liger`) cross-entropy head returns only a loss and no
per-token log-probs; the `grpo` loss needs them, so the file sets
`model_options.lm_head.cross_entropy` to `false`, and the example rejects an
expert-parallel student that does not. These teachers are the student's own
base model, so the teacher term stays near zero; give each entry the
`checkpoint_id` and `source_job_id` of a domain-trained checkpoint to distil
real expertise.

## Checkpoint and Evaluation

At the end, the run saves a weights-only checkpoint of the student and logs
its `checkpoint_id`. Serve it with the inference example:

```bash
python -m recipes.inference.serve \
  model=Qwen/Qwen3.5-4B context=standard \
  source_job_id=STUDENT_JOB_ID checkpoint_id=CHECKPOINT_ID
```

The catalog's Qwen3.5-4B inference file uses eight GPUs. To serve on fewer,
write the job with
`python -m recipes.utils --model Qwen/Qwen3.5-4B --context standard --inference -o serve.json`,
lower its `n_gpus`, and pass `job_config=serve.json` instead of `model=` and
`context=`. To generate from or evaluate the checkpoint, also pass
`renderer_name=qwen3_5_disable_thinking`, as training uses thinking off.

### Resumable checkpoints and resume

The multi-teacher entrypoint can also save the student's training state as it
goes and resume an interrupted run. `save_every=N` saves a `resumable`
checkpoint (model weights and optimizer state) after every `N`th step,
including the last, and records it in `run_state.json` under `log_path`, next
to the run's logs. Each record holds the number of steps done, the
`checkpoint_id`, the student job that holds it, the ids of every job of the
run, and the batcher's state: each domain's shuffled question order and
position, and its random state. The file also keeps the settings the
checkpoints depend on. A run with `save_every` that finds an earlier
`run_state.json` in its `log_path` renames it to `run_state.<time>.json`.
`log_path` defaults to a folder under `/tmp`; give a run you may resume one
that lasts.

`resume=` restarts the run in `log_path` from one of its records: `latest`
(the highest step), a step number, or a `checkpoint_id`.
`resume_source_job_id=` limits the choice to the checkpoints one job saved.
The run then continues with the next step: its learning rate, which is a
function of the step, its questions, which come from the restored batcher,
and its logged metrics all continue from there. There are two ways to resume:

- **A new student job** (without `job_id=`): the student's training sub-job
  starts from the checkpoint through its `source_checkpoint_info`
  (`checkpoint_id` and the `source_job_id` that saved it), which restores the
  model and the optimizer. The job that saved it need not still be running.
  In the `same_job` layout the teacher sub-jobs are created again from
  `teachers=`; teachers are frozen, so they have no state to restore. In the
  `separate` layout teacher jobs are created again too, or attached with each
  entry's `job_id`.
- **The running student job** (`job_id=`): the run loads the checkpoint into
  the job's training sub-job (`/load`, naming the saving job when it is
  another), for example after the client stopped while the job kept running.

Either way, a weight sync copies the restored student to its sampler before
the first rollout. Records past the resume point move to `superseded` in
`run_state.json`, because the resumed run trains those steps again and
records its own.

```bash
# Save every 10 steps.
python -m recipes.distillation.multi_teacher.train save_every=10 \
  log_path=$HOME/runs/mopd-1
# After an interruption, continue from the last checkpoint in a new job.
python -m recipes.distillation.multi_teacher.train save_every=10 \
  log_path=$HOME/runs/mopd-1 resume=latest
# Or load step 20 into the student job that is still running.
python -m recipes.distillation.multi_teacher.train save_every=10 \
  log_path=$HOME/runs/mopd-1 resume=20 job_id=STUDENT_JOB_ID
```

Before it creates any job, a resume checks that the run matches the one that
saved the state, and fails otherwise: the same student model, training GPU
count and adapter (the optimizer state is sharded over the GPUs), the same
teachers in the same order with the same models and starting weights, the same
task, `seed`, `n_eval`, `questions_per_step`, `group_size` and per-domain
quotas, and the same learning-rate schedule. GPUs, windows and job ids of the
teachers, the teacher layout, and evaluation settings can change. A cosine
schedule decays over `max_steps`, so `max_steps` must match; with
`lr_schedule=constant` it can be raised to train on. A record at or past
`max_steps`, and a student job file that already sets its training
sub-job's `source_checkpoint_info`, are rejected too. Episodes in flight when
the run stopped are played again, so a resumed run matches the uninterrupted
one up to sampling randomness. Evaluations run at the next multiple of
`eval_every`, and the teachers' step-0 evaluation does not run again.

## Troubleshooting

- `student and teacher tokenizers differ`: pick a teacher from the same model
  family; the teacher scores the student's token ids directly.
- `appended tool turns do not match its chat template`: the model's chat
  template formats tool results differently from the Qwen layout this example
  appends; pick a Qwen3 or Qwen3.5-family model.
- `teacher max_seq_len ... must exceed ...`: raise `teacher_max_seq_len=`, or
  the named domain's `max_seq_len` with `teachers=`.
- `generate result has no 'prompt_logprobs'`: the teacher job must be a
  sampling job on a server version that passes `prompt_logprobs` through.
- `Unknown config keys` naming `teacher_tau`: the training server does not
  support the `grpo` teacher term.
- `the teacher term covered N tokens, expected M`: the server trained on
  different tokens than the teacher scored; check that the student job config
  has not been changed to pack or truncate sequences.
- `NCCL error: internal error` at the first weight sync: the student's
  training and sampling sub-jobs have different GPU counts, one of them 1; give
  both the same count.
- Accuracy falls to 0% and `test/end_max_turns` reaches 100%: the student has
  stopped answering. When the student answers too early, the teacher scores the
  first token of its answer much lower than the first token of another tool
  call, so a weak student can learn to never answer, and then no answer tokens
  remain to correct. Keep `teacher_clip_negative=1`, use a teacher closer to the
  student, or add `reward_coef`.
- A generate request fails because its response is too large (long episodes
  with per-token log probabilities): lower `teacher_prompts_per_request=` for
  teacher scoring, or `max_prompts_per_request=` for rollouts and evaluation.

## Provenance

Adapted from tinker-cookbook's on-policy distillation
(`tinker_cookbook/distillation/train_on_policy.py`) and Thinking Machines'
[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/).
The wiki-search task follows PrimeIntellect's `wiki_search` environment
([prime-rl example](https://github.com/PrimeIntellect-ai/prime-rl/tree/main/examples/basic/wiki-search)).
