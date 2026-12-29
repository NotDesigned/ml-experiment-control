# Alibaba PAI: DLC training and DSW debugging/builds

DLC runs experiments. DSW supplies optional temporary debug machines and CPU
image builders. These are independent configurations: enabling a DLC executor
does not enable DSW, allocate public compute, or create storage or IAM roles.

## DLC executor

Copy one entry of `backends` from [the PAI example](../rust/deploy/pai.example.json)
into the file named by `cloud_config` in the
[deployment file](native-deployment.md). Set its `executor`,
and in `profile` its `region`, `workspace_id`, `quota_id`, verified capacity
(`max_gpus`, `max_cpus`, `max_memory_gb`), `gpu_type` and approved `storage`, plus
`run_root` and `data_root`. The adapter supports one worker with 1–8 GPUs. CPU and
memory are requested per Run within that capacity; provider role/quota limits also
apply. It does not implement multi-node distributed training.

Store credentials in the file named by `credentials_file`, with the shape shown in
the [deployment guide](native-deployment.md). The image
builder reads its own PAI file, selected by `ML_EXP_PAI_CONFIG`.

| Setting | Purpose |
| --- | --- |
| `access_key_id`, `access_key_secret` | Private host credentials |
| `security_token` | Optional temporary-credential token |
| `registry_auth_file` | Backend setting: exact-host Docker pull credentials |

Keep these outside source, experiment JSON and Git. The native CreateJob request
receives credentials for the selected image registry; frozen Runs do not contain
pull passwords. Runtime-role credentials are separate from host API credentials.

`ResourceId` is mandatory: there is no silent public or pay-as-you-go fallback.
On quotas that reject `ResourceConfig.GPUType`, omit `gpu_type` from the profile,
which also omits the per-pod GPU selector. The fixed quota and
requested GPU count remain explicit.

### Duration and scheduling

Every Run names how long it may run, with `--time` in `ml-exp submit` or
`run.walltime_seconds` in an experiment file; there is no default. Values above 24 hours
are rejected before image construction or submission. The provider receives
`JobMaxRunningTimeMinutes` and the worker receives the same effective timeout.
A frozen Run or preparation keeps its duration.

For longer training, save complete recovery state on CPFS and submit with
`--max-continuations N` or `--total-time`. When an Attempt reaches its time limit, the
server then sends the next Attempt of the same Run, at most N times. PAI says only
`Stopped` for such a job, so the platform compares its running time with the limit and
shows the provider state `TimedOut`. Without that option the Run ends there, and a
subsequent Run can start with `resume_from`. Provider restart and paid Spot are disabled,
and [idle resources can be reclaimed earlier](#dlc-scheduling-options). Client wait
timeouts do not terminate the remote job.

## DLC scheduling options

A job with GPUs from `ml-exp submit` defaults to `allow_idle` and priority **5**, and is
sent without a question. With `--confirm`, the question names the allocation and says when
the job may be preempted. Choose another with `--allocation`, or in the file `submit --file` reads:

```bash
ml-exp submit . --gpus 8 --time 8h --allocation guaranteed -- python train.py
```

```json
{"run":{"scheduling":{"allocation":"guaranteed","priority":5}}}
```

| `allocation` | `Settings.EnableTideResource` | `Settings.OversoldType` and `JobSpecs[].OversoldType` |
| --- | --- | --- |
| `guaranteed` | false | `ForbiddenQuotaOverSold` |
| `allow_idle` | true | `AcceptQuotaOverSold` |
| `idle_only` | true | `ForceQuotaOverSold` |

Both job-level permission and policy are set. A node policy alone does not enable
idle resources. `UseOversoldResource` reports actual allocation, not permission.
Priority is an integer from 1 to 9, with larger values scheduled at higher
priority. The catalogue advertises these options. Slurm refuses `scheduling` altogether.

**A job on idle resources can be preempted when they are reclaimed.** Provider-level
opaque restart is disabled so every execution remains an audited Attempt (`attempt-001`,
`attempt-002`, ...), but **server-managed preemption retry** is built in: pass
`--retry-on-preempt <N>` (up to 20, or set `retry_on_preempt = 5` in `ml-exp.toml`).
When `ml-expd` observes an `allow_idle` / `idle_only` Attempt end due to provider resource
reclamation (`UseOversoldResource` + preemption reason), it marks the Attempt `PREEMPTED`
and automatically creates & dispatches the next Attempt with `RESUME_STATE_DIR` pointing
to the preempted Attempt's `state/` directory (or verified OSS checkpoint archive).

The server sends a next Attempt by itself only within 24 hours of the end of the job. No
record holds that time, so it counts from the latest moment at which the job was certainly
there: its own last read of the live job, the last report of the worker, or the creation of
the Attempt, plus the time limit when the job ran to it. The server forgets its own reads
when it restarts. After files were collected from the Attempt (`ml-exp results --collect`,
`ml-exp state ls`), the reports do not count, because collecting repeats an old one. An
older Run waits for its owner: `ml-exp retry` still continues it.

If a multi-GPU job hits cluster fragmentation (for example, 8 GPUs free in total quota
but split across two 4-GPU half-nodes), pass `--gpus 8 --min-gpus 4 --queue-timeout 3m`
(or set `min_gpus` / `queue_timeout` in `ml-exp.toml`): if the 8-GPU Attempt remains queued
past the timeout with a fragmentation/resource blocker, the server cancels the queued pod
and automatically re-dispatches the next Attempt at 4 GPUs. Later retries of that Run keep the
smaller size, unless `--target-gpus` or `--auto-upscale` lets it grow again. `ml-exp cancel`
or `ml-exp pause` between the two Attempts stops the Run: the smaller job is not sent. Run `ml-exp backend pai-h200 --refresh`
to inspect live quota totals, `UsedQuota` breakdown, and active `ListQuotaWorkloads` queue
positions/blockers before submitting.

`max_gpu_hours` is a note kept with an Attempt and limits nothing. The GPU count and the
walltime decide what a job can use, whichever resources it runs on. A retry is a new
Attempt that asks and spends again.

Each Run freezes its choice, in the Run itself, and a retry keeps it; create a new Run
to change it. With `submit`, a different `--allocation` is a different job. Leaving the
option out keeps the identity a repeat of an older command had, so:

- A Run, Attempt or preparation stored with no `scheduling` keeps meaning what it meant,
  guaranteed, and a retry of it stays guaranteed. Repeating the command that saved such
  a preparation finds it and shows `guaranteed`.
- The default applies when `ml-exp submit` creates a new preparation, which then holds
  `allow_idle` explicitly. Changing the default later changes no existing Run.

Only `ml-exp submit` applies this default. A job with no
GPUs, such as on a CPU executor, stays guaranteed, and so do the platform's own copy,
collection, sync, script-preparation and diagnostic jobs. `run start`, `run create`,
`run batch`, the HTTP API and clients older than this release freeze what they are
given, and without `scheduling` that is guaranteed.

The backend's `allocation` setting is what a Run with no `scheduling` asks for, stored
ones included. Leave it at `guaranteed`: changing it changes what old Runs and their
retries ask for, and an Action already prepared under the old value then refuses to
run. It does not set the default for new Runs.

Idle permission does not bypass role limits, increase the per-job GPU ceiling,
guarantee admission, or enable Spot.

### Interpreting successful jobs

In status JSON, `scheduler.state` is the provider outcome. Check `run_state`
and `training.diagnostic` for the selected attempt. Lists and details recheck
saved evidence. A later collection read can revise the same job's verdict.

- `CONFLICTING_PROCESS_EXIT` and `TRAINING_LOG_HASH_MISMATCH` mean `UNVERIFIED`.
  Only a complete matching log clears a known conflict for that stream.
- `EMPTY_TRAINING_LOGS` means both receipt hashes identify empty logs with no
  dropped bytes. Even intentional silence needs imported records for success.
- `REQUIRED_METRICS_UNVERIFIED` means history is partial, over budget, malformed
  or missing required metrics in an applicable context. Periodic and post-hoc
  evaluations cannot satisfy training requirements. A matching `FILLED` archive
  suffix counts records and invalid lines. A refused fill leaves history partial.

Status never starts a fill and cannot infer the intended last training step.

### Resource and queue evidence

`GET /api/backends/{executor}/capacity` returns the bound quota's `ActualMinQuota` and
`AllocatedQuota` as GPU, CPU and memory-byte totals. It checks region/workspace
binding and uses the shared 25-second OBSERVED/STALE/UNKNOWN cache. Arithmetic
unallocated quota is not physical GPU utilization or an admission guarantee.

For queued jobs the adapter also queries `ListQuotaWorkloads` for the exact
workspace, quota and job. Submission progress returns bounded, redacted evidence
under `queue`; Run evidence exposes it in `evidence.scheduler.detail.queue`:

```json
{
  "code": "roleMaximumResource",
  "provider_code": "CheckSelfQuotaFailed",
  "code_type": "ConfigRule",
  "reason": "Current Limit is GPU: 8 limited by Role PAI.AlgoDeveloper.",
  "blocker": {
    "CodeType": "ConfigRule",
    "Code": "roleMaximumResource",
    "Reason": "Current Limit is GPU: 8 limited by Role PAI.AlgoDeveloper."
  },
  "position": 1,
  "availability": "OBSERVED"
}
```

Missing workload evidence is `NOT_OBSERVED`; query errors are `UNAVAILABLE` with
`query_error`. They do not replace the known scheduler state or authorize a new
submission. Queue position is not an ETA. Status and current/historical pod logs
are supported; exit/preemption reasons remain unknown when the provider does not
supply reliable evidence. A lost submission response is reconciled using the
original exact identity, with no automatic create retry.

The running time counts from the start that PAI gives for the job, so the time in the
queue is shown apart. A job that ended before the server kept that time counts from its
submission, or shows no running time when that would exceed its time limit.

### Approved CPFS personal workspace

Configure this block in the backend's `profile` after the administrator approves the
personal path, role and endpoint:

```json
{
  "storage": {
    "cpfs_uri": "bmcpfs://cpfs-FILESYSTEM-TARGET.REGION.cpfs.aliyuncs.com/",
    "workspace_user": "YOUR_RAM_USER",
    "role_arn": "acs:ram::ACCOUNT_ID:role/pai-data-YOUR_RAM_USER"
  }
}
```

| Container path | CPFS directory | Access |
| --- | --- | --- |
| `/mnt/workspace` | `/users/YOUR_RAM_USER/` | RW |
| `/mnt/models` | `/public/models/` | RW |
| `/mnt/datasets` | `/public/datasets/` | RW |

All users of the file system share the two public directories, and a job works there as
root: it can change or delete what other people stored. Write only below a directory of
your own. A read-only job (`ml-exp exec` and the diagnostics) mounts everything read-only,
and a debug machine or an image build mounts the public directories read-only.

A job that names a [public OSS directory](data.md#directories-of-the-oss-bucket) gets one
more read-only mount for each, at `/mnt/oss/NAME`. OSS `public/datasets/` and CPFS
`/public/datasets/` are different stores. The personal role may not write to the OSS one:
a job on 2026-12-27 had it mounted read-write and its write failed.

The platform mounts no root, other user's directory or project directory. Set
matching `user_vpc` values (`VpcId`, `VSwitchId`, `SecurityGroupId`) when required
by the mount target; verify filesystem/quota affinity rather than guessing an
endpoint. Direct personal storage identities bind the endpoint and approved
user, so identical container paths do not make another user's state reusable.

DLC injects the approved personal role through `EnableCredentialInject` and
`CredentialConfigItems`. A job has no other mounts than those above: the profile has
no setting for one and refuses unknown fields. A declared `storage` is
configuration, not proof that the remote mount works.

### Data and recovery limits

Configure [OSS dataset assets](data.md#pai-preparation-using-an-existing-image)
for versioned originals, [direct upload](data.md#direct-upload), import and signed
downloads. DLC first delivery
uses the exact-Attempt API transfer into a verified personal CPFS cache. This
happens inside the allocated job and consumes its time/GPU budget, unless you
publish the asset first with a CPU job; subsequent jobs can reuse verified cache
bytes. An alternative is an experiment-authored
download script writing to persistent `DATA_DIR` before training. Successful
image pulls do not prove general Internet connectivity for that script.

DLC mounts a public OSS directory with the job's own personal role. A zero-GPU job on
2026-12-25 listed one, read 512 MiB from it and was refused a write.

Native OSS filesystem mounts remain **blocked and disabled** on DSW machines, because
provider mount authorization failed there before user code started. The DSW builder has no
setting for one. Do not add OSS `Datasets` mounts by hand as a workaround, change the
role, or make the bucket public.

A Run created with `artifacts` and `exchange` configured copies every registered
checkpoint to OSS while it trains, and the verified copy is the checkpoint's authority;
personal CPFS is only a working area. A preempted job can therefore resume from OSS
after its CPFS state is gone. See
[object-store copies](persistent-checkpoints.md#object-store-copies-on-pai-dlc).
Runs created before this keep their checkpoints only on CPFS.

With a `collector` configured, zero-GPU CPU jobs run on explicit request: `data publish`
prepares a dataset before training ([data](data.md#pai-preparation-using-an-existing-image)),
`run sync` recovers results and copies checkpoints after training
([recovery](recovery.md#native-cpu-sync-recovery)), `ml-exp purge <RUN>` (or low-level
`run purge-state`) removes an ended Attempt's `state/`
([state purge](recovery.md#checkpoint-copies-and-the-state-purge)) and
`admin execute` removes an Attempt's bytes ([deletion](resource-deletion.md)). The one CPU
job the server starts by itself is that same state purge, when
`checkpoint_archive.automatic_purge` is on (the default) and every condition has held for
`purge_delay_seconds` (configurable per deployment, e.g. 72 hours so post-training
evaluation Runs can mount recent weights directly from CPFS). Pass `--keep-state` on `submit`
to exempt a Run from automatic purge, or `--mount-run <SOURCE_RUN>` on a downstream evaluation
Run to mount the source Run's `state/` read-only (`$MOUNTED_RUNS_JSON` and `./mounted_runs/<alias>`)
while automatically pinning the source `state/` against TTL purge until the evaluation finishes.
For large online-tokenized datasets generated on-cluster, write to `$PROJECT_CACHE_DIR`
(`<run_root>/<project>/_shared_cache`) so all Runs in the project share a persistent cache on CPFS.

Ended Attempts' `state/` used to stay on CPFS for ever. On 2026-11-08 about 330 GB of it
filled the personal directory's quota while `df` showed the filesystem 29% used, and
every new job failed at startup with errno 28. `df` does not show such a quota; the
purge is what keeps `state/` from accumulating.

## DSW builder without enterprise ACR

The optional builder starts a private 4-CPU/8-GiB/zero-GPU DSW, builds a sealed
source context and publishes to the configured OCI registry. It does not call
PAI's enterprise-ACR image-build API. See [DSW builder setup](builds.md#pai-dsw-publisher)
for configuration, registry authentication, timeouts and reconciliation.

DSW's hard cap is **4 hours**. Debug leases can be shorter; the recommended build
configuration explicitly sets **20 minutes**, with a verified cloud shutdown
budget of build timeout plus 20 minutes, capped at four hours. These values
are different from the DLC job duration. DSW is not used for training.

For a CPFS-backed DSW, the personal dataset is registered at
`/mnt/ml-expd-personal` and selected as `WorkspaceSource`; DSW also binds that
same personal directory at `/mnt/workspace`. Registering it directly at the
latter path can create duplicate mounts. Public mounts stay read-only. Registry
secrets and build controls use the owned temporary directory; a persistent CPFS
workspace is not a persistent Docker layer cache.

### Shared registry

A shared private registry can serve all backends. The default publisher pushes
from a CPU DSW to the configured registry, such as Docker Hub. PAI/Slurm pull directly.
These are operator
choices, not requirements for an unrelated Slurm installation.
Follow [build publication](builds.md#pai-dsw-publisher);
existing Runtime/Run image references are never rewritten when defaults change.

## Result objects

A result archive is uploaded in parts below the `prefix` of the backend's `artifacts`
block, at `PREFIX/results/PROJECT/RUN/ATTEMPT/ARCHIVE_SHA256/parts/NUMBER`. A
release-enabled ACK deletes those parts and `--keep` leaves them. There is no second
long-term copy, and no timer expires them. After a release, what remains is your
download and the original `OUTPUT_DIR` on CPFS. See [recovery](recovery.md#collect-and-download).

Checkpoint copies live below the same prefix, at
`PREFIX/checkpoints/PROJECT/RUN/ATTEMPT/CHECKPOINT_HASH/FILE_SHA256/PART`, one 16 MiB
object per part of each file. No ACK or timer removes them; they are the checkpoints.

For optional SSH machines see [debug sessions](debug-sessions.md); for storage
transfer configuration see [data](data.md). Provider reference:
[DLC CreateJob](https://help.aliyun.com/zh/pai/developer-reference/api-pai-dlc-2020-12-03-createjob).
