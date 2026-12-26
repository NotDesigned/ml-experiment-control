# Architecture and boundaries

ML-Expd runs a frozen experiment on a configured backend, records its progress,
and returns verified results. Experiment code defines the scientific computation,
metrics, checkpoint contents and model selection. The platform does not interpret
weights, choose hyperparameters or decide whether a scientific result is correct.

The default implementation is the Rust workspace in `rust/`. What has passed on
real providers is recorded separately in [acceptance status](acceptance-status.md).

## Crates

See the [workspace](../rust/Cargo.toml), [dependency check](../rust/tests/check_layers.py)
and [core effect lints](../rust/crates/core/clippy.toml). The lints cover named
APIs. Review indirect effects and sources of randomness separately.

The client has no Python dependency and needs no Docker, SSH or backend credentials.
Training images receive the static release worker, not the server environment.
User training code can use any language its image provides.

## Execution flow

```mermaid
flowchart TD
    Client[ml-exp: source, data and experiment file] --> API[Authenticated ml-expd-rs API]
    API --> Prepare[Preparation: freeze executor, build Runtime, verify data]
    Prepare --> Review[Submission: prepared gates and explicit authorization]
    Review --> Dispatch[Backend adapter]
    Dispatch --> Slurm[SSH Slurm gateway and Apptainer]
    Dispatch --> DLC[PAI DLC over REST]
    Slurm --> Worker[ml-exp-worker-rs and user command]
    DLC --> Worker
    Worker --> State[Persistent checkpoint on backend storage]
    Worker --> Records[Canonical API metric and event journal]
    Records --> Query[Client API queries]
    Records --> WandB[Optional official W&B SDK process]
    Worker --> Results[Declared outputs: archive and verify]
    Results --> Download[Client downloads and verifies]
    Download --> Ack[Explicit verified ACK and release]
```

The API freezes and orchestrates work; backend schedulers allocate resources.
Image builds run in a separate private builder (see
[the Python bridge](#python-bridge-boundary)), by default on a CPU PAI DSW that
publishes to a configured registry. DSW also supports temporary debugging; **DLC is
PAI's training backend**.

Cloud workers report process evidence, input progress, history pages and
checkpoint metadata over a scoped HTTPS exchange, about every five seconds. The
server says in its answers that it takes gzip, and a worker compresses its reports only
then. Slurm collects equivalent evidence through its gateway, over compressed SSH, so
compute nodes need no internet.

Large files do not pass through the server on PAI: workers and clients exchange
datasets, checkpoints and results with the object store directly. Slurm checkpoints also
go straight from the gateway to the object store. Slurm datasets and results do pass
through the server.

A scheduler RUNNING state does not prove training has started. Process exit,
checkpoint registration, archive publication, client verification and W&B remote
confirmation remain separate evidence. Read-only status never starts a job or
repairs an uncertain operation automatically. Missing evidence remains unknown.

## Module map

Start at [Run routing](../rust/crates/server/src/runs/) for backend ownership
or the [HTTP effect boundary](../rust/crates/server/src/http_effect.rs) for
permits, deadlines and uncertain responses.

Slurm and cloud are separate services behind one API. They share core types and
Action storage but have distinct adapters and effect stores. `server/src/runs/` decides
which one owns a Run or Action, from the format its frozen manifest or Action declares;
a failed read is an answer of its own and never falls through to the other backend.
Each service keeps its own execute and reconcile ordering. Adding a backend requires its
capability declaration, adapter and storage operations; there is no dynamic
plugin loader or second scheduler.

## Identities and storage

| Entity | Frozen meaning |
| --- | --- |
| Source | Immutable uploaded code tree |
| Runtime | Source, Dockerfile/build recipe, worker identity and published image |
| Asset | Archive/file hashes and explicit backend storage locations |
| Preparation | Original request, frozen executor and dependency identities |
| Run | Image, input data, command, resources and metric protocol |
| Attempt | One execution with its submission intent and exact backend identity |
| Action / Submission | Reviewed mutation, authorization, execution and recovery evidence |
| Checkpoint | Complete generation, file hashes and backend storage scope |
| Result receipt | Published archive and file hashes; download ACK is a separate record |

One registry root holds a daemon's control state. It carries a marker
(`.ml-expd-workspace.json`), so a daemon cannot adopt a directory it did not
initialize and ordinary startup never creates one. A registry holding the retired
marker `.rust-preview-workspace.json` is refused by name and is never read. Actions
use transactional SQLite under `actions/` ([storage notes](action-storage.md)). The canonical
records journal is `tracking/outbox.sqlite`; optional W&B cursors do not create
another copy of experiment history. File-backed resources use cross-process
locks, revision checks and atomic transitions.

The API keeps source, control metadata and receipts, not full dataset or weight
archives. Transfers use 16 MiB parts numbered from zero. Slurm payloads go to
shared storage through the gateway. PAI datasets stay in approved OSS and are verified into a personal CPFS
cache. Recovery state stays on backend persistent storage. Source, outputs,
checkpoints and journals have separate lifetimes. See [data](data.md),
[checkpoints](persistent-checkpoints.md) and
[retention](recovery.md#download-confirmation-and-server-storage).

## Python bridge boundary

The client, API, worker and state machines need no Python. Two optional effects
keep it, and neither is needed for basic API or client reads:

| Effect | Code | Boundary |
| --- | --- | --- |
| Image build and copy | `server/src/ml_exp_server/builds/` (`native_image.py`), which also imports other modules of that package; it also needs `worker/src/ml_exp_worker/` and `src/experiment_control/` on its import path | Separate process behind a private socket. Rust owns recipes, frozen Runtime identity and durable dispatch intent |
| W&B publication | `rust/crates/server/src/tracking/sdk.py`, run with the configured interpreter and the official SDK | Effect shell only. Rust compares identities and advances cursors |

Neither is an install path for the client or API. Two short launchers embedded in
native jobs also use Python, inside the training image and only when those jobs
run: `core/src/cloud/materialize.py` (PAI data materialization) and
`server/src/backends/cloud/service/engine/sync_diagnostic.py` (read-only diagnostics). Release
and CI scripts and the `deploy_native.py` install tool are operator tooling.

## Upgrades

This release starts from an empty registry and reads nothing older; see
[clean start](operator-guide.md#clean-start). From there on, Run, Attempt and source
identities, immutable image references, review digests, publication routes and
saved client operation IDs stay frozen across upgrades. Unknown submissions and
uncertain W&B sends stay reserved and are reconciled under their original identity,
never replayed.

A Runtime receipt freezes the exact worker hash, so updating the API cannot change
what an immutable image does. New builds obtain the current worker; a started Attempt
keeps its original command. READY Runtime receipts keep their published identity. A
not-yet-published Runtime whose frozen recipe differs from the installed builder may
need fresh preparation; inspect diagnostics and reconcile effects first. Do not
mutate that record, reuse an old confirmation or replay an uncertain build.

Client and server come from one release; see the [HTTP contract](http_contract.md).
An upgrade does not imply database restoration,
automatic rollback, resource cleanup or a GPU run. Operators follow the
[operator guide](operator-guide.md).
