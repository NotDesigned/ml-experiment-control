# Run an experiment through the API

This is the path for a researcher using an existing service. Operators start with
the [operator guide](operator-guide.md). The [native usage guide](../rust/README.md)
has further examples, and `ml-exp <group> --help` gives exact flags.

## Install and connect

Ask the operator for an HTTPS API base URL (including any proxy prefix), a private
API token and an approved Project. You need no Python, Docker, SSH or backend
credentials on this machine.

Download `install-native.sh` from the
[latest release](https://github.com/NotDesigned/ml-experiment-control/releases/latest)
and replace `X.Y.Z` with that release's version. On Windows use
`./install-native.ps1 -Version X.Y.Z`.

```sh
bash install-native.sh --version X.Y.Z
ml-exp --url https://api.example/ml-expd config set --token-file /private/api-token \
  --project my-study --executor pai-h200
ml-exp backend    # the executors, and what each allows
```

The installer places `ml-exp` in `~/.local/bin` unless you pass `--prefix`. The saved
Project and executor are only defaults; see [configuration](configuration.md). When the
server enables managed project creation (`project-creation.v1` in `/api/health`), a new
`--project NAME` is created automatically after `ml-exp submit` confirmation, or ahead of
time with `ml-exp project create NAME [--title TITLE]`.

## Run a repository

Drop a minimal `ml-exp.toml` in your repository root (or `[tool.ml-exp]` in `pyproject.toml`) so you never have to repeat boilerplate flags:

```toml
project = "my-study"
wandb_project = "my-repo"          # decouples W&B project name from ML-Expd project namespace
executor = "pai-h200"
dockerfile = "Docker/Dockerfile"
allocation = "allow_idle"
retry_on_preempt = 5               # auto-resume preempted idle jobs up to 5 times
path_prepend = ["/opt/venv/bin"]   # lets commands invoke `python` without full `/opt/venv/bin/python`
metrics = ["val/loss", "eval/acc"] # default columns in `ml-exp list` and `ml-exp metrics`

[env]
OMP_NUM_THREADS = "4"
PYTHONUNBUFFERED = "1"

[data]
fineweb = "@fineweb-edu"           # auto-mounted at ./data/fineweb and in $DATASETS_JSON
```

The repository needs a Dockerfile whose external `FROM` lines are pinned by digest;
`docker buildx imagetools inspect IMAGE` prints the digest to pin, and the
[Dockerfile rules](builds.md#dockerfile-contract) say what else is required. Have it `COPY`
only the files that decide your dependencies, and changing the code will not rebuild the
image:

```dockerfile
FROM registry.example/base@sha256:...
WORKDIR /opt/app
COPY pyproject.toml uv.lock ./
RUN uv sync --no-install-project
```

Training code writes structured JSONL metrics to `METRICS_PATH` and checkpoints to `STATE_DIR`. Small summary files (`*.json`, `*.yaml`, `*.jsonl`, `*.csv`, `*.txt`, `*.md` up to 16 MiB) written to either `OUTPUT_DIR` or top-level `STATE_DIR` are collected automatically:

```python
import json, os

with open(os.environ["METRICS_PATH"], "a") as metrics:
    metrics.write(json.dumps({"name": "val/loss", "value": 2.41, "unit": "nats/token", "step": 100}) + "\n")
with open(os.path.join(os.environ["OUTPUT_DIR"], "summary.json"), "w") as summary:
    json.dump({"final_loss": 2.41}, summary)
```

Submit asynchronously in one line (like `sbatch` / `kubectl apply`):

```sh
ml-exp submit exp-baseline --gpus 4 --time 4h --torchrun -- src/train.py --lr 3e-4
```

- By default `submit` packages source, builds or reuses the Runtime image, dispatches the Run without interactive prompts, prints a concise submission line (`Submitted my-study/exp-baseline ...`), and returns immediately.
- Add `-w` (`--wait`) to follow live progress until completion, or `--confirm` for an interactive spend/resource prompt before dispatch.
- `--torchrun` automatically wraps your Python script in `python -u -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=$GPUS` (recomputing `$GPUS` dynamically if `--min-gpus` steps down on queue fragmentation or `retry --gpus` changes shape).
- `--seeds 0,1,2` packages and uploads source **once** and spawns `exp-baseline-s0`, `exp-baseline-s1`, `exp-baseline-s2` (`SEED` env var injected into each Run).

Inspect, compare, and retrieve results using explicit Run names (`<RUN>` or `<PROJECT>/<RUN>`):

```sh
ml-exp status                                    # tabular summary of recent 10 Runs
ml-exp list --metric val/loss                    # list Runs with pinned north-star metric
ml-exp status exp-baseline                       # stage-folded status of one Run (-w to watch, -v for details)
ml-exp logs exp-baseline -n 50 --grep "val/loss" # plain-text log tail with substring filtering
ml-exp metrics exp-baseline,exp-v2               # step-aligned multi-Run metric table
ml-exp results exp-baseline                      # verify & unpack files to ./results/exp-baseline/ (read-only)
ml-exp cancel exp-baseline -y                    # cancel a Run (always requires explicit <RUN>)
ml-exp retry exp-baseline --gpus 4 --time 6h     # resume ended/failed Run (inherits previous STATE_DIR)
ml-exp purge exp-baseline -y                     # explicitly free remote CPFS state/ early
```

If a job ended before its result archive was published, `ml-exp results exp-baseline --collect` publishes it via a zero-GPU collector job without rerunning training.

**Idempotency & sweeps.** Repeating the exact same `submit` command reconciles the existing Run without duplicating jobs. Change the `<RUN>` name, parameters, `--seed`, or `--seeds 0,1,2` for new experiments.

**Source limits.** Git-tracked and non-ignored files are packed (up to 20,000 files, 256 MiB uncompressed, 64 MiB compressed). Put datasets in [`ml-exp data upload <DIR> --alias NAME`](data.md) or write online-tokenized shards to `$PROJECT_CACHE_DIR` on shared backend storage so every Run in the project reuses them without re-downloading.

### Key `submit` options

| Need | Option |
| --- | --- |
| Explicit Run name | Positional `ml-exp submit <RUN> ...` or `--run <RUN>` (`<PROJECT>/<RUN>` also supported) |
| Elastic GPU step-down | `--gpus 8 --min-gpus 4 --queue-timeout 3m` (auto-falls back to 4 GPUs if 8-GPU slot is fragmented) |
| Idle preemption auto-retry | `--allocation allow_idle --retry-on-preempt 5` (server auto-creates new Attempts with `$RESUME_STATE_DIR`) |
| Multi-GPU PyTorch launcher | `--torchrun` (wraps script in `torch.distributed.run --standalone --nproc_per_node=$GPUS`) |
| Multi-seed single upload | `--seeds 0,1,2` (packs source once and dispatches `<run>-s0`, `<run>-s1`, `<run>-s2`) |
| Read-only checkpoint mount | `--mount-run train-2p5b` or `--mount-run base=train-2p5b` (exposes `./mounted_runs/<alias>` & `$MOUNTED_RUNS_JSON`, and pins source `state/` from auto-purge while active) |
| Resume into a new Run | `--resume-from <SOURCE_RUN>` or `--resume-from <RUN>:<CHECKPOINT_ID>` |
| Uploaded dataset | `--data train=@my-alias` or `--data train=asset.HASH` (auto-symlinked at `./data/train` + `$DATASETS_JSON`) |
| Retain `state/` beyond TTL | `--keep-state` (exempts Run from automatic `purge_delay_seconds` CPFS cleanup) |
| Tracking overrides | `--tracking mlflow,wandb`, `--wandb-project NAME`, `--mlflow-experiment NAME` |
| Advanced schema JSON | `--file experiment.json` |

`--file` takes the experiment file below, with everything `submit` derives left out, for
metrics, W&B, scheduling and required files. Options win over the file, and the file over
saved settings. It cannot set `request_id`, `source_id`, `code_source_id`, `base_image` or
`runtime_id`; to fix those, use the steps below.

## Each step separately

`submit` runs existing operations in order. Run them yourself to reuse a Runtime, to use a
fixed source, or to look at each step. Keep each kind of file separate:

```text
study/
  source/                 # Dockerfile, train.py
  data/                   # optional dataset, separate upload
  experiment.json
  trial.state.json        # created by the client; preserve for recovery
  results/                # downloads; never include in source
```

Upload the source and keep the returned source ID:

```sh
ml-exp source import --project my-study --directory ./source
```

Create `experiment.json` using an executor from `ml-exp backend`, the source ID and
the digest of your Dockerfile's final `FROM`:

```json
{
  "request_id": "11111111111111111111111111111111",
  "runtime": {
    "source_id": "source.REPLACE_WITH_64_HEX",
    "executor": "slurm-gpu",
    "base_image": "registry.example/base@sha256:REPLACE_WITH_64_HEX",
    "dockerfile": "Dockerfile"
  },
  "run": {
    "run_id": "trial-001",
    "executor": "slurm-gpu",
    "command": ["python3", "train.py"],
    "resources": {"gpus": 1, "cpus": 8, "memory_gb": 32},
    "walltime_seconds": 600,
    "seed": 42,
    "metrics_schema": {"definitions": {"loss": {"unit": "dimensionless"}}},
    "artifacts": {"required_files": ["summary.json"]}
  },
  "approval": {"max_gpu_hours": 0.2, "reason": "bounded validation"}
}
```

`request_id` is 32 lowercase hex characters and is a durable recovery slot;
changing the payload under the same ID is a conflict. For an existing Runtime,
omit `runtime` and set `run.runtime_id`. The executor decides whether the requested
resources fit. Slurm rejects the cloud-only `scheduling` and `code_source_id` options.
Set `run.code_source_id` to a source ID on a cloud executor to deliver that code to each
Attempt, instead of working from the code in the image. It cannot go with
`data_preparation`.

Preparation and dispatch are separate commands:

```sh
ml-exp run start --project my-study --file experiment.json --state trial.state.json
ml-exp run continue PREPARATION_ID --project my-study --confirmation 'PREPARE PREPARATION_ID'
ml-exp run execute SUBMISSION_ID --confirmation 'CONFIRMATION_RETURNED_BY_THE_API' --reason 'bounded validation'
```

`run start` saves the recovery identity before sending anything. `run continue`
builds or reconciles the environment, stages data and prepares a Submission. Repeat
it for the same preparation until a Submission is returned. It does not start
training. Use the IDs and confirmations the API returns. Closing the client does
not cancel a submitted job.

W&B training publication is requested by default but stays off unless the operator
configured it. Set `"wandb": {"enabled": false}` in `run` to opt out; see [W&B](wandb.md).

## Observe the exact execution

```sh
ml-exp run status --state trial.state.json
ml-exp run status --state trial.state.json --watch --seconds 60
ml-exp run status --state trial.state.json --details --json
ml-exp run logs --state trial.state.json --stream both --lines 80
ml-exp run metrics --state trial.state.json --name loss --max-points 2000
```

These reads use the original identities from state. Without state, pass `--project`
and `--run`. They do not contact the provider or submit work: the
optional background observer or an explicit `ml-exp run reconcile SUBMISSION_ID`
refreshes the original job. HTTP 503 `CLOUD_RUN_BUSY` means repeat the same query.

| Observation | What it establishes |
|---|---|
| Runtime `READY` | An image was published |
| Submission `VERIFIED` | The exact scheduler job is visible |
| Scheduler `RUNNING` | The job has started; training may still be preparing data |
| Training `COMPLETED`, exit code 0 | Worker training completion evidence exists |
| Collection `AVAILABLE`, `SHA256_VERIFIED` | Results can be downloaded |

`--watch` observes the same execution for a bounded period. It never submits or
restarts a job. Logs may be delayed or unavailable; missing evidence remains
unknown. See [recovery](recovery.md).

## Download and acknowledge

```sh
ml-exp run files SUBMISSION_ID
ml-exp run file SUBMISSION_ID --path summary.json --output results/summary.json
ml-exp run download SUBMISSION_ID --output results/trial-001.tar
```

`run files` and `run file` send no ACK and authorize no release. `run download`
verifies the archive and every member, fsyncs the local file, then acknowledges; by
default that releases the generated transfer copy. Use `--keep` to retain it. ACK
does not delete datasets, persistent checkpoints or the metric journal. If the ACK
is lost, repeat the same command: it reconciles without downloading again.

When results are not published yet, use `ml-exp run artifacts SUBMISSION_ID` and
`ml-exp run collect SUBMISSION_ID`, or `run sync` for cloud Runs; see
[recovery](recovery.md). A failed or uncertain collection needs diagnosis, not
another training run.

## Add data, checkpoints and scientific metrics

| Need | Run field or convention | Reference |
|---|---|---|
| Upload local training data | `ml-exp data upload --project P --executor E --directory ./data` | [Data](data.md) |
| Use an uploaded asset | `"data": [{"name": "training", "asset_id": "asset.HASH"}]`; read the path from `DATASETS_JSON` | [Data](data.md) |
| Download on the backend | `data_preparation` script writes `DATA_DIR` | [Native usage guide](../rust/README.md#one-experiment-configuration) |
| Keep complete recovery state | Atomically publish a ready generation in `STATE_DIR`; register with `ml-exp run checkpoint SUBMISSION_ID` | [Checkpoints](persistent-checkpoints.md) |
| Restore an exact checkpoint | New Run with `resume_from`, or `ml-exp run retry` with `--checkpoint` | [Restore](persistent-checkpoints.md#register-and-restore) |
| Emit curves and chosen results | JSONL records in `METRICS_PATH` | [Metrics](metrics.md) |
| Require exported files | `artifacts.required_files` | [Result recovery](recovery.md) |
| Run a parameter matrix | `ml-exp run batch` | [Batches](../rust/README.md#batches) |

## Recover safely

Keep the original experiment file and state. Lost responses are observed through
saved identities: use `ml-exp run preparation --project P --run R` or
`ml-exp run submission SUBMISSION_ID`, then `run reconcile`. Uncertain scheduler
requests are not replayed. Changed code or configuration needs a new Run ID,
request ID and state file.

Cancel and retry are explicit:

```sh
ml-exp run cancel SUBMISSION_ID --confirmation 'CONFIRMATION_RETURNED_BY_THE_API'
ml-exp run retry SUBMISSION_ID --run trial-001 --from-start
```

Use `--checkpoint CHECKPOINT_ID` instead of `--from-start` to restore saved state.
A retry continues the same Run and does not submit training or choose a
checkpoint for you. An expired gate needs `ml-exp run renew`. See
[recovery](recovery.md#cancel-or-retry-an-exact-attempt) and
[administrative deletion](resource-deletion.md).
