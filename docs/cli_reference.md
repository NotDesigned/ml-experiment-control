# Native client commands

Run `ml-exp --help`, then `ml-exp <command> --help` for the installed version's
exact flags. The CLI has a clean two-layer architecture:
- **Layer 1 (`ml-exp --help`)**: concise, human-first commands centered on a single **Run** (`submit`, `list`, `status`, `logs`, `metrics`, `results`, `retry`, `cancel`, `purge`) plus resource/config utilities (`backend`, `data`, `env`, `config`, `update`).
- **Layer 2 (`ml-exp --help-all`)**: low-level protocol, audit, and recovery operations (`run`, `project`, `source`, `debug`, `admin`, `check`, `get`) that emit structured JSON.

The client stores its default URL and token in private config (`~/.config/ml-exp/client.json`) and automatically discovers repository-level defaults from `ml-exp.toml` or `pyproject.toml` (`[tool.ml-exp]`); commands require no local SSH, Docker, or cloud credentials.

## Layer-1 everyday commands (`ml-exp --help`)

Every single-Run command requires an explicit `<RUN>` argument (`<RUN>` in the active project, or `<PROJECT>/<RUN>` across projects) rather than implicitly acting on the last local submission, preventing accidental cancellations or cross-run confusion during concurrent experiments.

| Command | Purpose |
| --- | --- |
| `checkpoints RUN` | Read registrations and archive receipts. With `--attempt N --archive-final` explicitly queue a [legacy Slurm final archive](persistent-checkpoints.md#backfill-a-legacy-slurm-checkpoint). |
| `submit [RUN_OR_DIR]` | Package source, build/reuse Runtime, and submit a Run asynchronously by default (`--preflight`/`--dry-run` validates config, Dockerfile, limits & backend capacity without uploading or submitting; `-w` to follow, `--confirm` to prompt); supports `--profile NAME`, `--launcher torchrun`, `--fork-state SRC_RUN` (injects `$RESUME_STATE_DIR` on PAI & Slurm without requiring a registered checkpoint), `--batch spec.toml` (serialized matrix submission returning a single summary table), `--allocation auto`, `--torchrun`, `--seeds`, `--min-gpus`, `--retry-on-preempt`, `--mount-run`, and `--resume-from` |
| `list` (`ls`) | Fast indexed overview of Runs in the project (hides abandoned `NOT_SUBMITTED` rows unless `--all`/`--state`; `--active` for active runs including `PREPARING_IMAGE` and `AWAITING_SUBMISSION`; `--cols` / `--metric val/loss` pins north-star metric columns) |
| `status [RUN...]` | Bare `ml-exp status` shows `ml-exp list -n 10`; `ml-exp status <RUN>` shows a stage-folded Run summary with `Timing:` (`running ... (queued ...) · ... left`), `PREPARING_IMAGE` phase/elapsed, `AWAITING_SUBMISSION` for ready runtimes awaiting dispatch, and `--min-gpus` step-down shape (`-w` to watch, `-v` for diagnostic detail; `--json` emits compact JSON, `--verbose-json` emits full payload); multiple Runs or wildcards (`ml-exp status "pc-rgdn-*"`) render a 1-line-per-Run compact table |
| `logs <RUN>` | Plain-text stdout/stderr tail with automatic multi-rank/duplicate stderr warning collapsing (`[xN] ...`; `--raw` disables folding); supports `-n N`, `--head N`, `--no-stderr`, `--summary` (~12-line startup + milestones + perf + alerts digest), `--stream`, and `--grep PATTERN` |
| `metrics <RUN1,RUN2,...>` (`compare`) | Step-aligned multi-Run structured metric comparison table (`--metrics` / `--keys k1,k2`, `--steps 500,1000,1908` for a compact Markdown pipe table, `--max-points`) |
| `results <RUN>...` | Verify and extract result files for one or more Runs directly into `./results/<RUN>/` (`-o DIR` or `-o archive.tar`, `-q`/`--quiet` for 1-line `<run>: N files OK` summary), keeping server copies by default (`--release` to free OSS archive) |
| `wait <RUN>...` | Block until all (or `--any`) Runs satisfy `--until running\|terminal\|step>=N`; exits early with tail logs on failure (`--timeout 30m\|2h\|1800`, `--interval`, `--tail`) |
| `cat <RUN> [PATH]` | Stream a single file from a Run's verified result archive to `stdout` without unpacking (omit `PATH` to list available files; `--max-bytes` caps output) |
| `reconcile <RUN>` | Inspect and reconcile an uncertain or `RECONCILE_REQUIRED` scheduler submission against the live provider/Slurm queue |
| `retry <RUN>` | Start a new Attempt on an ended Run; supports cross-shape adjustments (`--gpus`, `--min-gpus`, `--cpus`, `--memory`, `--time`, `--allocation`) and automatic `STATE_DIR` inheritance |
| `rescale <RUN>` | Gracefully cancel an active Run, wait until stopped, and automatically continue with a new GPU/time/allocation shape inheriting `STATE_DIR` -> `$RESUME_STATE_DIR` |
| `state ls\|pull <RUN>` | Trigger zero-GPU collection if needed and list or pull lightweight small files (JSON/logs/summaries) from a Run's outputs & `state/` (including `CANCELLED` Runs with `--keep-state`) |
| `cancel <RUN>` | Stop a running or queued Run (`-y` skips interactive confirmation) |
| `purge <RUN>` | Explicitly purge an ended Attempt's remote `state/` directory on CPFS (`-y` skips prompt) |
| `backend [EXECUTOR]` | Inspect executors, quota usage, and live queue fragmentation (`--refresh` queries provider) |
| `data` | Upload (`ml-exp data upload <DIR> --alias NAME`), list (`data ls`), alias, inspect, or download dataset assets |
| `env` | List (`ml-exp env ls`), inspect, or stream build logs/progress of immutable Runtimes |
| `config` | Save or inspect the API connection (`set`, `show`), default Project/executor, and opt-in outbound proxy (`--proxy`, `--use-system-proxy`) |
| `update` | Check (`--check`) or install the latest stable native `ml-exp` client (respects `--proxy` / `config` proxy settings); automatic update notices run by default on human commands |

### Configuration inheritance order

Options resolve in strict precedence from highest to lowest:
1. Explicit CLI flags (`--project`, `--executor`, `--gpus`, `--env`, `--wandb-project`, ...)
2. `--file experiment.json` (on `submit`)
3. Repository config (`ml-exp.toml` or `pyproject.toml` `[tool.ml-exp]` discovered from current/parent directories)
4. User client config (`~/.config/ml-exp/client.json` via `ml-exp config set`)

Pass `--json` to any command for machine-parseable JSON output on `stdout` (with automatic update banners suppressed on `stderr`).

## Layer-2 protocol & administrative commands (`ml-exp --help-all`)

| Group | Purpose |
| --- | --- |
| `check` | Validate the authenticated connection and read `/api/health` capabilities & `server_version` |
| `run` | Low-level two-phase protocol (`start`, `continue`, `prepare`, `execute`, `reconcile`, `sync`, `checkpoints`, `append-derived`, `rebuild-wandb`, `attach`, `purge-state`) |
| `source` | Upload immutable source or inspect its `source.<sha256>` identity |
| `project` | Create, register, pause, resume, archive, or restore Project tracking |
| `debug` | Create, inspect, refresh, stop, and delete leased SSH debug machines (PAI DSW) |
| `admin` | Plan and execute administrative storage deletion or Run retirement |
| `get` | Read a supported exact `/api/...` resource |

Recovery examples:

```bash
# Discover the retained preparation even before a Run/Submission exists.
ml-exp run preparation --project study --run trial-001

# Local observation only; no provider query or CPU creation.
ml-exp run sync ACTION --request-id REQUEST --status

# Explicit one-child recovery, preserving the original sync request.
ml-exp run sync ACTION --request-id REQUEST --retry-failed-job FAILED_CPU_JOB \
  --confirmation 'RETRY SYNC ACTION REQUEST FAILED_CPU_JOB'

# Remove an ended PAI Run's state/ once its checkpoints are verified on OSS.
# A wrong confirmation prints the exact one, which names the execution.
ml-exp run purge-state --project study --run trial-001 \
  --confirmation 'PURGE study/trial-001/attempt-001'

# Prepare PAI CPFS data with an existing READY Runtime and zero GPUs.
ml-exp data publish --project study --executor pai-h200 --asset ASSET \
  --runtime RUNTIME --request-id REQUEST --confirmation 'PUBLISH ASSET'
```

Replace placeholders with saved API identities; request IDs are 32 lowercase
hex characters. Keep the same IDs after an uncertain response. See
[data](data.md), [recovery](recovery.md) and [the HTTP contract](http_contract.md)
for resources, durable evidence and retry behavior.
