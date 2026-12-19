# Checkpoint evaluation during training

A trainer can keep working while another job scores a verified checkpoint.
For example, training can already be at step 3500 when a score for step 2000
arrives. The point appears on the trainer's evaluation curve at 2000. The
training progress still reads 3500.

## Select the curves

Add display rules to `ml-exp.toml`. In `pyproject.toml`, prefix the sections
with `tool.ml-exp.`. The rules are saved at submission. They do not change
the validation schema or edit previously recorded measurements.

```toml
[display."train/loss"]
group = "Training"
kind = "curve"
goal = "minimize"
primary = true

[display."eval/*"]
kind = "detail"
visible = false

[display."eval/quick/recall"]
group = "Quick evaluation"
kind = "score"
goal = "maximize"
visible = true
primary = true
```

An exact match takes precedence over a prefix ending in `*`. Longer prefixes
win over shorter ones. Each property is inherited independently. Kinds are
`curve`, `score`, `diagnostic` and `detail`. Curves and scores are visible by
default. The project `metrics` list marks primary metrics. Primary metrics stay
in the CLI overview. `visible` controls default W&B visibility. Use separate
metric paths for different tasks, datasets or evaluation protocols on external
trackers. The CLI further separates units, datasets, variants and protocols.

```sh
ml-exp run metrics PROJECT/RUN --overview
ml-exp run metrics PROJECT/RUN --overview --details --final-step 9537
ml-exp --json run metrics PROJECT/RUN --overview
```

Latest uses the greatest measured step. Best needs an explicit goal. Final
requires an exact observation at the step you supply. If evaluations stopped at
8000 and the final checkpoint was 9537, final stays empty. The primary
indicators keep their history. The overview uses valid scalar measurements,
excludes explicit summaries, and flags conflicting values at one coordinate.
If a periodic Run exceeds the journal read budget, the server can return a
recent window marked partial. Its best value covers only that window.

## Enable one bounded evaluator per training Run

Use a trainer with checkpoint scanning and OSS archiving, such as PAI or a managed Slurm gateway on 0.44 or newer. Save a
checkpoint on every desired evaluation step. The following root settings go
before any section headers.

```toml
checkpoint_glob = "work/train/checkpoints/step_*.pt"
checkpoint_archive = "all"

[periodic_eval]
label = "quick"
every_steps = 2000
max_jobs = 4
gpus = 1
cpus = 8
memory_gb = 32
walltime_seconds = 1800
command = ["python", "evaluate_checkpoint.py"]
```

By default, the evaluator uses the training runtime, code and datasets.
For a different target, add `executor = "polaris-slurm-h200"` and
`runtime = "host"` inside `[periodic_eval]`. The client resolves the target's
prebuilt runtime name to an immutable ID. A pinned `runtime_id` also works.
The target must support code delivery and archived checkpoint restore.
Supply data paths and environment setup on the target. Training environment
variables, state mounts and automatic retry settings are never copied.
Preflight checks the declared executor, resource limits and prebuilt runtime.
It cannot verify that an evaluation script runs or that a cluster has free capacity.

```python
import os
import ml_exp
from evaluation import score_checkpoint

step = int(os.environ["RESUME_STEP"])
checkpoint = os.environ["RESUME_CHECKPOINT_ID"]
recall, rows = score_checkpoint(os.environ["RESUME_DIR"])
with ml_exp.init() as run:
    run.log({"eval/recall": recall}, step=step, checkpoint_id=checkpoint)
    run.log_table("eval/lengths", ["length", "recall"], rows,
                  step=step, checkpoint_id=checkpoint)
```

Replace `score_checkpoint` with your model's evaluation code. Each evaluator
must emit at least one valid `eval/` scalar at the restored step, with one
value per name. The server checks the checkpoint identity when supplied.
Use a distinct label such as `full` for another protocol. Reserve
`eval/quick/` for the evaluator. A task that emits `eval/recall` maps to
`eval/quick/recall` on the parent. The child has its own logs and output
archive. The parent publishes to its own configured trackers.

```sh
ml-exp submit trial --periodic-eval --preflight -- python train.py
ml-exp submit trial --periodic-eval -- python train.py
ml-exp status trial
ml-exp run metrics trial --overview
```

Configuration alone creates no jobs. Each submitted trainer, including
each seed, gets its own budget. The example authorizes at most four additional
half-hour jobs on one GPU each, up to two GPU-hours per training Run. Set
`max_jobs` from 1 through 256. Only positive exact multiples of `every_steps`
qualify. The first qualifying archive receipts consume the budget, including
failed jobs. A final checkpoint off this cadence needs a separate evaluation.
The service reserves one slot per training attempt and step and reuses the same
child Run and submission on restart. Pending evaluations keep their archive
protected. An uncertain scheduler submission goes through reconciliation.

`PUBLISHED` means that results reached the parent journal. Check
`ml-exp run tracking PROJECT/RUN` separately for delivery to W&B and MLflow.
A failed job, invalid output or missing completion receipt cannot publish scores.
Training continues independently. Manual post-hoc attachment still requires
an ended attempt.

## ReCon example

Copy [the adapter](examples/recon_periodic.py) to `scripts/recon_periodic.py`
in a ReCon checkout containing `scripts/polaris/eval_restore.sh`. Merge
[the example sections](examples/recon-periodic.toml) into its existing config.
Match the YAML, model overrides, dataset and checkpoint interval to the trainer.
Include the adapter and scripts in the source snapshot. The adapter reads one
fresh `eval_results.json`, publishes selected scores and its `tables` entries,
and leaves the full report in the child output. It uses existing cluster data
and environment setup. The example does not change any running experiment.
