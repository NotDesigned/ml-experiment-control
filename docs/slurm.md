# SSH Slurm

This backend connects to an existing Slurm cluster through an operator-configured
SSH alias. The adapter has no site name or fixed shared filesystem path. The
current implementation supports one node. The scheduler owns queueing, accounting,
cancellation and observations. Operators choose two independent profile settings:

| Profile field | Default | Alternative |
|---|---|---|
| `launcher` | `apptainer` runs a verified SIF | `ht-run` runs a delivered worker in the cluster environment |
| `gpu_request` | `typed-gres` requests `--gres=gpu:MODEL:COUNT` | `gpus-per-node` requests a count on a homogeneous partition |

Both choices are frozen in the Attempt. Omitted defaults preserve existing documents.
Use distinct executor identities for different site policies. For a HyperTrain
partition set `"launcher": "ht-run", "gpu_request": "gpus-per-node"` inside
`profile`. Keep the account, partition, QoS, GPU model, storage roots and SSH
jump host in deployment configuration. Use a partition dedicated to that model
when requesting GPUs by count.

Each Attempt keeps the cache of Triton in a directory of its own in the local `/tmp`, and
the worker removes it when the job ends. Triton writes about nine small files for every
kernel, and these would use up the inodes of a shared filesystem. If the
`base_environment` of a Runtime's `worker` sets `XDG_CACHE_HOME`, its jobs share the cache
of TorchInductor in `torchinductor/` there, otherwise that is in the local directory too.
A Runtime or a job that sets `TRITON_CACHE_DIR` or `TORCHINDUCTOR_CACHE_DIR` itself keeps
its own choice, and nothing is removed there.

With a cache of its own, each job also compiles Triton's CUDA driver. The PyPI packages
bring `cuda.h`. Triton from an NVIDIA image does not, so set `CPATH` in the
`base_environment` to the directory that has it, for example `/usr/local/cuda/include`.

## Submission and scheduling

On Slurm executors with code delivery, the daemon pre-stages the versioned
worker at startup. An accepted submission returns `SUBMITTING` while the
daemon delivers the worker and source, restores any checkpoints and calls
`sbatch`. Use `ml-exp status PROJECT/RUN` to see the phase. A scheduler job
ID confirms that Slurm accepted the job. `--wait` follows both delivery and
the job. Repeating the same request during delivery returns its progress.
The per-executor queue survives restarts. While the server waits for the gateway of
another cluster, an accepted submission stays in the queue until its approval expires.

When the server stops during `sbatch`, or the gateway's answer is lost, nobody knows
whether the job exists. For 24 hours the server asks the gateway about that exact
submission, less often each time, and never sends it again. An uncertain scheduler
submission still requires reconciliation before another attempt.

Job scripts written since 0.45.43 carry `--no-requeue`, because an Attempt starts only once. After a
node failure, a failed node boot or a preemption the job ends with that state,
and `ml-exp retry` starts the next Attempt. The server never does so by itself, so `ml-exp submit`
refuses `--max-continuations`, `--total-time` and `--target-gpus` here and prints a note for
`retry_on_preempt`.

When a capacity probe observes `SchedulerType=sched/backfill`, `ml-exp backend`
shows the policy and `submit` and `submit --preflight` report the requested
time limit. Short jobs with fewer GPUs can fit gaps in the schedule.
Use an upper bound based on comparable runs plus startup, checkpointing and
a safety margin, for example `--time 200m` for 3 hours 20 minutes. Slurm can
terminate a job at this limit. ml-exp never shortens the request for backfill.

## Background status checks

When a fresh scheduler query reports `PENDING` and there is no worker evidence,
the observer skips worker and metric reads for that round. A failed query
leaves those probes enabled so the server can still receive evidence from a
job that has started or finished.

When a query reports that a job ended, the observer reads its worker next, before
any other job. The exit receipt and the last log lines follow the final state within
seconds, unless the gateway does not answer. Until then `ml-exp status` says that no
exit receipt has reached the server.

Each job has its own scheduler retry deadline. With the default 10-second
interval, consecutive scheduler failures schedule a new query after 20, 40,
then 60 seconds. A successful scheduler read resets that delay. The cap
respects a configured interval longer than 60 seconds. Worker and metric
reads can run during the wait without extending it. A busy observer or a
slow SSH call can delay the actual query. Polling never resubmits the job.

When a job has ended, the observer still reads the worker receipt, the results
and the rest of the metrics. It gives up after several failed reads, and only
reads made after the end count. `ml-exp run history SUBMISSION` repeats the
last metrics read of such an Attempt.

## Host environment with ht-run

Configure `delivery.root` and an operator-registered `prebuilt: true` runtime.
Omit `sif_path`, `sif_sha256` and `oci_image`. Use a versioned runtime ID and
a SHA256 image_id identifying the operator's host environment manifest. Rotate
these identities when the environment changes. Unlike a SIF, the external
environment is maintained by the operator and is not verified as a container.
Set the worker's `runtime_environment` to include `CUDA_VISIBLE_DEVICES` and
set the worker base environment's PATH, HOME and cache paths for the shared
filesystem. Set `source_dir` to an absolute path. Delivered code supplies the
actual working directory. The client selects the default or sole runtime
without a Dockerfile; otherwise pass `--runtime NAME`.

Use shared storage for run, code and dataset roots. Each Attempt gets its own
`tmp` directory under the Attempt root for both the step and managed training.
The launcher reserves TMPDIR, TMP and TEMP. The initial host implementation
does not support container-only read-only dataset mounts or login-node
preparation scripts. Use files already available on shared storage.
The Apptainer-specific setup below applies to the default launcher.

## Executor and credentials

Copy [the Slurm example](../rust/deploy/slurm.example.json) to the file named by
`submission_config` in the [deployment file](native-deployment.md).
Change the backend ID, SSH alias, partition, account, QOS and GPU model to values
assigned by your cluster administrator.

| Setting | Meaning |
|---|---|
| `profile.target.backend_id` | Executor ID, unique across Slurm and cloud |
| `profile.ssh_alias` | SSH config alias usable by the daemon account without interactive login |
| `profile.partition`, `account`, `qos` | Existing Slurm placement and authorization |
| `profile.gpu_type` | GPU model in the typed GRES, for example `a100`; the Run's GPU count sets the count |
| `profile.mount_root` | Absolute shared filesystem root mounted into Apptainer |
| `profile.run_root` | ML-Expd Run storage below that shared root |
| `profile.data_root` | Dataset root inside the shared filesystem |
| `profile.max_gpus`, `max_cpus`, `max_memory_gb`, `max_walltime_seconds` | Finite limits for one Run |
| `ssh.config_file`, `ssh.known_hosts_file` | Pinned private SSH files on the API host |
| `ssh.helper_path`, `ssh.helper_config_path` | `ml-exp-worker-rs` and its private configuration on the gateway |
| `delivery.root` | Optional. Shared directory where the server places workers and code; see [below](#delivered-worker-and-code) |

For example, provision this under the daemon's own SSH configuration:

```sshconfig
Host hpc-login
    HostName login.cluster.example
    User REPLACE_CLUSTER_USER
    IdentityFile /etc/ml-exp/ssh/id_ed25519
    UserKnownHostsFile /etc/ml-exp/ssh/known_hosts
    BatchMode yes
    StrictHostKeyChecking yes
```

Keep the private key outside Git, source and images. Verify the server's host key
through your cluster administrator. The daemon needs local `ssh`. The gateway needs
`ml-exp-worker-rs` once, to initialize its stores, then Slurm tools, Apptainer, `sh`
and coreutils (`sha256sum`, `cp`, `mv`). With `delivery.root` the server keeps that
helper current itself. The gateway and compute nodes must see
the same `run_root`. Remote paths are not paths on the API server.

Private images use `registry_auth_file` in the worker's materialization configuration
on the gateway; prefer a scoped Docker auth file. Slurm converts the digest-pinned OCI image to SIF before scheduling. Conversion and source staging
have their own timeouts and receipts; CPU/GPU resources and walltime are then
passed to Slurm. See [builds](builds.md) and [preparation diagnostics](recovery.md).

## Data and compute connectivity

Uploaded parts pass through the bounded API transfer buffer and go over SSH to
shared storage. The remote receiver verifies the complete archive and files
before admitting a Run. Checkpoints stay on shared storage. Managed gateways can also
[scan and archive checkpoints](persistent-checkpoints.md#automatic-slurm-checkpoints). Result collection reads the frozen output path.

An Attempt lives at `profile.run_root/PROJECT/RUN/attempts/ATTEMPT`. Slurm uses the same path
variables as every other backend, documented in
[persistent checkpoints](persistent-checkpoints.md#enable-and-write):

| Path below the Attempt | Variable | Created by |
|---|---|---|
| `state` | `STATE_DIR` | Gateway staging, before the job is queued |
| `outputs` | `OUTPUT_DIR` | The worker, which refuses one that already exists |
| `outputs/metrics.jsonl` | `ml_exp.log()` | Training code |
| `worker` | None | The worker, for its own ledger and receipt |

`DATASETS_JSON` holds each receipt root, and the job binds that root read-only at its
own path over the read-write `mount_root` bind. The job script exports only Apptainer's
cache and temporary paths: the worker replaces the environment before starting
training, so anything else would stop there. Variables come from the sealed launch
manifest.

Compute nodes [need no Internet access](backends.md#slurm-compute-nodes-without-internet-access).
The SSH gateway needs access to image and data sources. A pre-job download script
runs there when `script_preparation` is on. Do not rely on an offline compute node
fetching data.

The [allocation status endpoint](backends.md#slurm-allocation-status) (`ml-exp backend <executor> --refresh`)
exposes Slurm partition idle slots, per-node GPU fragmentation (excluding `DOWN`/`DRAIN`/`MAINT`
nodes from usable counts), and pending queue counts:

```bash
ml-exp backend wyd-h200 --refresh
```

- **Contiguous slot & node breakdown**: `Usable GPUs` separates launchable free GPUs on healthy
  `IDLE`/`MIXED` nodes from unallocated GPUs sitting on `DRAIN`/`DOWN` nodes; `Slots Now` shows
  immediate single-node capacity (`8-GPU`, `4-GPU`, `2-GPU`, `1-GPU`) and flags cross-node
  fragmentation (e.g. `8-GPU: 0 (fragmented, max 4/node) · 4-GPU: 2`).
- **Queue position & reason**: For queued Slurm Runs, `ml-exp list` and `ml-exp status <RUN>`
  report both the Slurm `%R` pending reason (`Resources`, `Priority`, `QOSMaxGpuPerUserLimit`, ...)
  and the priority-ordered partition rank (`pos P/T`).
- **Elastic `--min-gpus` fallback & `--torchrun`**: `ml-exp submit <RUN> --gpus 8 --min-gpus 4 --queue-timeout 3m --torchrun -- train.py`
  monitors queued Slurm Attempts and automatically cancels + re-dispatches the next Attempt at
  half GPUs (`>= min_gpus`, accelerating to 20s when cached partition data already proves single-node
  GPU fragmentation), dynamically adjusting `--nproc_per_node` when `--torchrun` is enabled.
  CPUs and memory shrink in proportion. It stops at `min_gpus`. A job that started or ended
  before the cancellation arrived is left alone, `ml-exp cancel` stays final, and a step that
  could not be finished within 24 hours is dropped.

## Delivered worker and code

Without `delivery.root`, a job runs the worker built into its image, the code is in the
image too, and every code change builds the image and its SIF again. Set it to a
directory under `profile.mount_root`, apart from `run_root` and `data_root`, for
example the root that holds the helper's stores:

```json
"delivery": {"root": "/shared/researcher/ml-exp"}
```

It takes effect when the server also keeps a worker store (`builds.worker_store`,
which the deploy tool sets). The server then works as it does on PAI:

- A new Run freezes the server's worker, as `native_slurm_delivery.worker_sha256`. A
  retry or a resume keeps it, and the job runs exactly that file, not the image's.
- The executor lists `capabilities.code_delivery`, so `ml-exp submit` splits the
  directory as [on PAI](builds.md#code-delivered-to-the-job): the files the Dockerfile's
  `COPY` and `ADD` name build the environment, and the whole directory is the Run's
  `code_source_id`. The same fallbacks keep everything in the image: `COPY .`, a
  Dockerfile that cannot be read for certain, more than 64 MiB or 20,000 entries,
  or `data_preparation`.
- When only the code changes, the Run names the same Runtime: nothing is built and
  no SIF is converted.

Before the one submission, while the Action is still `PREPARED`, the server places
what the Attempt froze, over the same SSH channel. This is idempotent preparation and
asks the scheduler for nothing:

| What | Where | How it is proven |
|---|---|---|
| Worker | `ROOT/bin/workers/SHA256`, mode 0555 | A fixed `sh` command checks `sha256sum`; only if the file is absent the server sends it from its store, and it is renamed into place only after its hash matches |
| Gateway helper | `ssh.helper_path` | At each submission and dataset upload, made a verified copy of the server's own worker when it differs, through a copy beside it and one rename |
| Code | `ROOT/code/SOURCE_ID/code`, sealed read-only, with `.code-manifest.json` beside it | `ml-exp-worker-rs code-receive` checks every file and the tree's source identity; only if absent does the server send the listing and content, and the listing is published after the tree is proven |

Each copy is named by its content and never replaced or removed, so any number of Runs
and Attempts reuse it; do not delete `ROOT/bin/workers` or `ROOT/code`. A copy that differs
from its name stops the submission with `SLURM_DELIVERY_REFUSED`, before the scheduler, and
stays for an operator to look at: the server log names the file. Move it aside and execute
again. A transfer that cannot be confirmed answers `SLURM_DELIVERY_UNCONFIRMED`; the Action
is unchanged, so execute again.

The gateway checks the code's names and sizes before `sbatch`. On the compute node the job
script checks the worker's hash before Apptainer starts (`ML_EXPD_WORKER=VERIFIED`), and the
worker checks every code file against the frozen source before training
(`ML_EXPD_CODE=VERIFIED`); a difference is named in the job's error and training does not
start. The job works in the code directory, which is also `SOURCE_DIR`, with
`PYTHONDONTWRITEBYTECODE=1`. Write to `OUTPUT_DIR` and `STATE_DIR`. The shared root must be
executable inside the container, because the worker runs from it.

A Run frozen before delivery, or on a backend without it, keeps running the worker in its
image, and its documents and identity are unchanged.

## Storage identity

Changing an SSH alias or root can change the storage identity even when the physical filesystem
is the same, so do not rename frozen Runs, Attempts or checkpoint scopes.
