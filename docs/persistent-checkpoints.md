# Persistent checkpoints and restore

Complete recovery state can include model, optimizer, scheduler, RNG and data
cursor. Keep it on backend storage in `STATE_DIR`. Write what you want to take
away, such as selected weights, into `OUTPUT_DIR`. The platform hashes files but
never interprets or unpickles training state.

## Enable and write

These variables are the same on Slurm and PAI DLC:

| Variable | Purpose |
|---|---|
| `DATA_DIR` | This Project's data directory on backend storage, or with `data_preparation` the verified tree that script wrote. See [data](data.md#paths-in-the-job) |
| `DATASETS_JSON` | Declared `data` inputs: each name maps to its verified directory (also symlinked at `./data/<name>`, with [exceptions](data.md)). Set only when the Run declares `data` |
| `PROJECT_CACHE_DIR` | Persistent shared writable cache directory for this Project (`<mount_root>/project-cache/<project>`) across Runs on both PAI CPFS and Slurm shared storage |
| `MOUNTED_RUNS_JSON` | Read-only map of upstream Runs mounted via `--mount-run` (also symlinked at `./mounted_runs/<alias>`) |
| `STATE_DIR` | This Attempt's persistent complete recovery generations |
| `RESUME_STATE_DIR` | The `state/` directory of the last Attempt that ran, when continuing after preemption or `ml-exp retry`. An Attempt that only waited in the queue is skipped. Not set when no Attempt ran, unless the Run itself was forked from another one |
| `OUTPUT_DIR` | Results. Everything below it (plus small text/JSON summaries in top-level `STATE_DIR`) is archived on collection |
| `ml_exp.log()` | [Metric records](metrics.md), at `OUTPUT_DIR/metrics.jsonl` |
| `RESUME_DIR` | Exact verified prior generation. Set only on a restoring Attempt |
| `RESUME_CHECKPOINT_ID`, `RESUME_STEP` | That generation's checkpoint ID and step. Set only on a restoring Attempt |

The platform owns these names, so a Run's `env` cannot set them.

`STATE_DIR` and `OUTPUT_DIR` are the sibling directories `state` and `outputs` of
one Attempt directory within the configured shared mount: Slurm uses shared
storage and PAI DLC uses its approved personal CPFS/NAS
workspace. New Attempts do not overwrite the restore source. A profile change
does not move a Run's frozen paths or image.

A result archive holds everything below `OUTPUT_DIR`, including a directory you
happen to call `checkpoints` or `outputs` and any hidden file, and nothing below
`STATE_DIR`. See [what an archive can leave out](recovery.md#what-an-archive-can-leave-out).

Write all recovery files below `STATE_DIR/checkpoints/UNIQUE_GENERATION/`.
Finish/flush the files, then atomically replace `STATE_DIR/checkpoint.ready.json`:

```json
{
  "step": 4000,
  "files": [
    {"path":"checkpoints/step-004000/state.pt","bytes":12345,"sha256":"ACTUAL_64_HEX_HASH"},
    {"path":"checkpoints/step-004000/config.json","bytes":456,"sha256":"ACTUAL_64_HEX_HASH"}
  ]
}
```

The list must exactly cover one generation of regular files. Links, special
files, traversal and changing bytes are rejected. Never modify/reuse a published
generation. The worker verifies size/SHA/stability and seals files 0400 and directories
0500. This is permission protection, which does not stop root, not a kernel read-only
mount or off-site backup.
On cloud backends the worker does this once for each ready marker and does not hash
the same marker again, so damage after sealing is found when a restore hashes the
generation, not by a later report.

### Save before the time limit

`--drain-grace 4m` sends `SIGUSR1` four minutes before the time limit, counted from
the start of the job. Catch it in the training program, save, and exit with 99:
with `--max-continuations` the Run then continues from that checkpoint. If the start
of the job used up most of the time limit, the signal comes later and the job log says
how much time is left.

- For Attempts created since 0.45.44 the signal goes to the outermost process that
  catches it. Before, it went to the whole process group, and a shell in front died of it.
  So it reaches a program
  behind a shell, and each rank of a `torchrun`. A shell in front ends at once and runs
  no further command. A launcher ends when its ranks have ended.
- A command in which nothing catches the signal ends from it.
- An agent with `--max-session-hours` sends the same signal before its machine goes. It
  reaches a job without `--drain-grace` only if a program in it catches the signal.

A cancel sends `SIGTERM` to the command's process group, and two seconds later `SIGKILL`
to what is still running, also to processes that started a session of their own. On an
agent the worker then has up to 30 minutes to deliver the results and the last checkpoint.

## Register and restore

Registration uploads only metadata. On PAI DLC and managed Slurm gateways with
archiving enabled the bytes then also go to the object store.
For PAI DLC see [object-store copies](#object-store-copies-on-pai-dlc). The checkpoint ID binds project/Run/Attempt,
source/image/storage context and sorted file hashes. Registration is idempotent
and reports REGISTERED / worker-sha256: the worker verified bytes, not an
independent server read of backend storage. The platform exports acknowledged references
and restore provenance in `checkpoints.json`.

```bash
ml-exp run checkpoints --project my-study --run training
ml-exp run checkpoints --project my-study --run training --checkpoint CHECKPOINT_ID
```

Queries: `GET /api/runs/P/R/checkpoints` and `/checkpoints/CHECKPOINT_ID`; `--json`
returns the documents unchanged. Create a **new Run** with its exact reference:

```json
{
  "resume_from": {
    "run_id":"training",
    "checkpoint_id":"checkpoint.ACTUAL_64_HEX_HASH"
  }
}
```

The server freezes the reference together with the execution that registered the
checkpoint, so the new Run is the same as one created with that `attempt_id` given;
a given `attempt_id` must be that one.

The worker rehashes the
actual generation before training and exposes it through RESUME_DIR. On PAI DLC,
in a Run that copies checkpoints, RESUME_DIR is the new Attempt's own copy below its
`STATE_DIR/.restore/`; see below. On every executor the same holds for a checkpoint that
a glob found, because its trainer may still write in the original directory. Your code
restores all scientific state. Missing/corrupt files block training without a
latest/older fallback. References stay within one Project. In-place restores require the same storage
scope. DLC scope also binds the approved user and storage endpoint.

### What a glob registers

These rules apply to `--checkpoint-glob` on every executor. A Run keeps the worker it was
created with, so a Run from an earlier release can follow older ones.

- A match is one file, or one directory with every file below it. Files with a temporary
  suffix such as `.tmp` are left out.
- The step is the number in the file name, `step_N` before any other number. A file name
  without a number takes the step of its directory when that directory is the only wildcard
  of the glob, as in `checkpoint-*/model.safetensors` or `iter_*/model.pt`, and its name
  says what it counts: `step`, `checkpoint`, `ckpt`, `epoch`, `iter` or `iteration`.
- All other matches are numbered in the order of their age. On PAI DLC and agents a file
  such as `last.pt` is a new checkpoint with the next number each time it is written. On
  Slurm a name is registered once.
- One step is one checkpoint. When the names of several files hold the same step, as in
  `step_100_model.pt` and `step_100_optim.pt`, only one of them is registered. PAI DLC and
  agents then report `CHECKPOINT_STEP_REPLACED`. Match the directory that holds them.
- `checkpoints/` holds one directory per generation. A file directly in it, as with
  `checkpoints/step_*.pt`, is never registered. Use `checkpoints/step-*/model.pt`, or
  another directory such as `work/checkpoints/step_*.pt`.
- A directory with a hidden file, such as the `.metadata` of a PyTorch distributed
  checkpoint, is not registered. Its copy could not be loaded without that file.
  On Slurm the other checkpoints are still copied, and retention keeps the whole `state/`
  while such a file is there (`UNARCHIVED_FILES`).

On PAI DLC and agents the job log names a match that cannot be registered
(`ML_EXPD_CHECKPOINT_SCAN=NOT_REGISTERED`), and the automatic purge leaves `state/` alone
while such a file is there. When training ends, the worker registers every match that this
training wrote and every queued `checkpoint-register --async` request before it exits. The
highest step of the matches comes first.

### Automatic Slurm checkpoints

Starting in 0.44, check `ml-exp backend --json` for `checkpoint_glob` and
`oss_checkpoint_archive`. Both need Slurm polling and a managed delivery worker.
Archive uploads also need the object store and gateway HTTPS access.
Use an executor section in ml-exp.toml or supply the equivalent submit options.

```toml
[executors.polaris-slurm-h200]
checkpoint_glob = "work/train/checkpoints/step_*.pt"
checkpoint_archive = "all"
```

Save to a temporary file under STATE_DIR and atomically rename it to a unique
final name including the step. Keep the generation available and immutable
until the archive receipt arrives. The gateway checks for stable files during
training and drains remaining matches after a terminal scheduler observation.
Rolling retention that deletes a file before scanning or upload can lose it.
Each poll handles one generation. The gateway sends parts directly to OSS
with short-lived URLs over SSH stdin. The server verifies part sizes and CRC64
against OSS and checks uploaded file hashes against the registration.
Retries reuse completed registrations and verified archives after restart.

- `all` archives every registered generation. This is the default with a glob.
- `final` registers matches and archives the highest step after the final scan.
- `off` registers matches without an OSS copy.

Inspect `ml-exp run checkpoints PROJECT/RUN --json`. The checkpoint ID must
appear in `archives` with a verified receipt before treating it as backed up.
`checkpoint_sync` reports background progress and the failed phase when retrying.
A completed scan can have zero matches. Registration, scan completion and
training success alone do not prove an OSS copy.

### Backfill a legacy Slurm checkpoint

For an ended managed Slurm attempt created before automatic scanning,
request a final archive explicitly. The original training request must have
specified a checkpoint glob and must not have disabled archiving.

```bash
ml-exp checkpoints PROJECT/TRAIN --attempt 1 --archive-final
ml-exp checkpoints PROJECT/TRAIN --attempt 1 --json
```

The first command queues a scan of the original attempt. One dedicated worker processes manual backfills independently of automatic uploads. Repeating it uses
the same queue entry and verified receipts. It does not schedule training,
enable retention or delete local files. Check that the highest step has a
verified receipt in `archives` before restoring. A scan can finish with no matches.

A local `--mount-run` or `--fork-state` needs the same storage.
To evaluate a Polaris checkpoint on PAI, use `--resume-from TRAIN:CHECKPOINT`
and read the selected file from `RESUME_DIR`. No source state directory
is mounted. A request waiting for automatic submission after its runtime
is ready appears as `AWAITING_SUBMISSION`.

### Managed Slurm retention

Starting with 0.45, new managed Slurm Runs with a glob and archive mode
`all` freeze a local retention policy at creation. Check `submit --preflight`
for `state_retention`. Use `--keep-state` to opt out, including for readers
outside ml-exp. Previous Runs, `off`, `final` and Runs without a glob keep
their existing behavior. Disable trainer-side rotation to let ml-exp see
each generation. Publish unique immutable step paths.

- The observer keeps the two highest registered steps on local storage.
  When uploads have drained it rechecks older objects against OSS, then
  removes matching local weights by content. Live companion metadata stays.
- After successful scheduler and worker receipts, metrics collection,
  result publication and at least one verified checkpoint, a 24-hour
  delay starts. `--auto-purge-state` sets the delay to zero. A final OSS
  recheck and an inventory under the worker lock guard removal of this
  Attempt's `state/` only. Reserve `state/cache/` for disposable files.
- Files outside the cache that no checkpoint names, such as the output of an
  evaluation, first get a verified OSS copy of their own. `state_files` in the
  view below lists them. `ml-exp checkpoints PROJECT/RUN --checkpoint ID --json`
  with its ID gives links in `downloads` that work for twenty minutes. A file in
  several parts has several links, in order.
- Outside the cache, a link, a hidden name, unregistered weights, more than 1000
  such files or more than 1 GiB of them hold the workspace.
  Outputs, worker evidence, source, registry and OSS copies remain available.
- Local dependencies including mounts, forks and local retries hold cleanup
  until their scheduler state is terminal. Missing reader evidence also
  holds cleanup. `exec --mount-run` and `attach-eval` hold it while their
  command runs, and refuse a `state/` that was removed. After a purge, use
  `--resume-from` on a new Run with the selected archive. In-place retry
  requires the local checkpoint.
- Inspect `ml-exp run checkpoints PROJECT/RUN --json` without changing
  anything. `state_purge` reports the policy, protected steps, candidates,
  pruned IDs, pruning bytes, active readers, due time and status. A completed
  checkpoint scan can still have pending cleanup. `UNARCHIVED_FILES` keeps
  local state and looks at it again once a day, and after each release.
  `STATE_FILES_PENDING` retries
  the copy of the other files, and `OSS_RECHECK_FAILED` the verification.
  Uploads of running Attempts, uploads of ended ones and the clean-up have a worker
  each, so none waits for another.

### Restore a cloud checkpoint on Slurm

With client and server 0.41.20 or later, a Slurm executor advertising
`capabilities.oss_checkpoint_restore` can restore a cloud Run's registered
checkpoint with a verified archive. For example, from an evaluation project
with the runtime and resources configured, check the reference first.

```bash
ml-exp submit eval-oss --executor polaris-slurm-h200 --resume-from training:checkpoint.ACTUAL_64_HEX_HASH --preflight -- python eval.py
```

Remove `--preflight` to submit. Use a fresh Run name for a previously failed
preparation. Omit `--checkpoint-glob` on evaluation jobs that produce no checkpoints.
New Runs can also select verified Slurm archives starting with 0.44. Only the selected files are delivered, not the entire source
state directory.

The gateway needs HTTPS access to the object store and sufficient space under
the shared runs root. Immediately before submission, the service verifies the
source Attempt and archive receipt again and sends temporary read URLs through
SSH stdin. The gateway checks each part's CRC64 and each file's SHA256 before
the scheduler is contacted. The worker verifies the sealed copy at launch.
`RESUME_DIR` points into the new Attempt's `STATE_DIR/.restore/`. For flexible
manifests keep the original paths relative to that directory. Legacy manifests
point directly at the restored generation. The source can have its state purged
as long as its archive and registration still exist.

The initial `resume_from` is frozen in the Run. A retry can explicitly select a
checkpoint the Run registered before it stopped:

```bash
ml-exp retry training --checkpoint checkpoint.ACTUAL_64_HEX_HASH
# Or adjust GPU/time/allocation shape while inheriting STATE_DIR / checkpoint:
ml-exp retry training --gpus 4 --time 6h
# Or evaluate an ended Run's weights read-only without copying or risking purge:
ml-exp submit eval-training --gpus 1 --mount-run base=training -- python eval.py
```

On Slurm the retried Run needs a worker that can copy a checkpoint which a glob found. A
Run created before this release has an older one, and its retry stops before training. Use
`ml-exp submit NEW_RUN --resume-from training:CHECKPOINT_ID` for it.

This continues the same Run from that checkpoint as a new
[Attempt](recovery.md#cancel-or-retry-an-exact-attempt), leaving what was already
recorded unchanged. `ml-exp retry` sends the job at once; add `--confirm` to see what it
will use and answer first. Without `--checkpoint` it starts where the Run first started.
`--gpus`, `--time` and other changes to the job make a new Run that inherits `state/`.
The parent can have completed successfully;
its checkpoint must match the same source, image and storage scope. Changed
scientific configuration requires a new Run. See [recovery](recovery.md).

Without `--checkpoint`, `ml-exp resume`, `ml-exp submit --resume-from RUN` and the automatic
continuations of a PAI or agent Run take the latest step that is sure to restore. That is
a step with a verified copy in object storage, or one whose weights lie alone on the same
storage. When no step is sure, they take the latest one.

When the newest Attempt registered no checkpoint, `submit --resume-from RUN` takes the
newest earlier Attempt that has one. So do `resume` and `retry --gpus` on PAI and agents,
which then fall back to the checkpoint that the Run itself started from. Once `state/` is
purged only a verified copy counts, and the new Run gets `RESUME_DIR` without
`RESUME_STATE_DIR`. `resume --executor OTHER` cannot take `state/` along. If training left
state and no checkpoint exists, it answers `NO_CHECKPOINT_TO_CONTINUE` instead of starting
at step 0.

With another `--gpus`, a PAI or agent Run keeps the CPUs and memory per GPU that it asked
for, up to the executor's limits. `--cpus` and `--memory` set them directly. `--override`
cannot reach into `bash -c 'SCRIPT'` unless the script passes on `"$@"`, so there it answers
`OVERRIDE_NOT_READ`. Give the complete command after `--` instead.

## Object-store copies on PAI DLC

CPFS is a working area, not where checkpoints are kept. A new PAI Run freezes
`native_cloud.checkpoint_archive: true` when the backend has `artifacts` and `exchange`
and the worker the Run freezes declares that it can copy (`ml-exp-worker-rs
capabilities` prints `ml-expd-worker-capability:checkpoint-archive.v1`, and the server
finds those bytes in the stored worker). Every Attempt of such a Run copies each
registered checkpoint to OSS, and the verified copy becomes the checkpoint's authority.
Other Runs, including every Run created before this release, keep their checkpoints
only on CPFS, as before, and are never purged. A new Run without the copy cannot
`resume_from` a checkpoint of a Run with it (`RESUME_FROM_ARCHIVED_CHECKPOINT_NEEDS_ARCHIVE`),
because it would read that generation in place from a `state/` that is purged.

- **Upload.** While training runs, a worker thread looks every minute for registered
  checkpoints without a verified copy and sends them, newest first, one 16 MiB part at
  a time, at most at the backend's `upload_bytes_per_second`. Each part goes straight
  to `PREFIX/checkpoints/PROJECT/RUN/ATTEMPT/CHECKPOINT_HASH/FILE_SHA256/PART` with a
  5-minute write ticket that cannot replace an object. Training never waits for it.
  When training ends the worker finishes the pass, drains the last ready marker and
  copies what is left before it exits, whatever the training outcome. `ml-exp run
  sync` does the same for a job that was preempted or killed.
- **Verification.** No checkpoint byte passes through the API host. While it sends
  each part, the worker computes the part's CRC-64/XZ and each file's SHA256 from the
  same bytes and reports them. The server sends a `HEAD` for every part and requires
  the object store's own size and `x-oss-hash-crc64ecma` to match the worker's, and
  requires every reported file SHA256 to be the registered one. Only then does it keep
  a sealed receipt, `verification: oss-crc64+worker-sha256`, with each part's CRC-64,
  beside the document. A missing or different object answers
  `CHECKPOINT_ARCHIVE_MISMATCH`; an unreadable store records nothing. The SHA256 is
  the worker's, as at registration; the CRC-64 is the object store's.
- **Restore.** A new Attempt that resumes from a checkpoint gets its own copy at
  `STATE_DIR/.restore/CHECKPOINT_HASH/checkpoints/GENERATION` before training: a hard
  link to the original Attempt's sealed file when it still has its registered size and
  SHA256; where the filesystem refuses the link, a copy on backend storage hashed as it
  is written (the job log names the errno); otherwise a download of the verified copy,
  each part's CRC-64 checked against the receipt and each file hashed before it is
  sealed. A checkpoint that a glob found is never linked: its weights are copied, and of
  each text file beside them the snapshot that registration took. Then the usual check
  hashes the whole generation. No copy,
  or a copy that does not verify, stops the start; no older checkpoint is chosen.
- **Purge.** An ended Attempt's `state/` is removed once every condition in
  [recovery](recovery.md#checkpoint-copies-and-the-state-purge) holds, by default 15
  minutes later. This is on by default for every Run that copies. Snapshots, unpacked
  data and anything else in `STATE_DIR` that is not a registered checkpoint are not
  copied and go with it: keep what you need from them in `OUTPUT_DIR` or register it.

`ml-exp run checkpoints` lists the receipts as `archives` and the purge as `state_purge`.

## Limits and failures

Backend state bypasses API archive byte limits but remains subject to backend
disk/quota. Checkpoint metadata is limited to 256 KiB/20,000 files. The complete native
worker package, including input definitions and restore metadata, must fit
8 MiB; its serialized size determines whether preparation can proceed.
Outside the object-store copies above, the platform exports nothing from `STATE_DIR`.
To take other recovery state off backend storage, write a copy into `OUTPUT_DIR`,
where archive and part limits apply.

Registration failures retry while the worker remains alive. No acknowledged
metadata means no registered API reference yet. Result-upload failure does not
delete persistent state, but a REGISTERED checkpoint alone is not a downloadable
archive. See [output recovery](recovery.md#output-recovery). Without object-store
copies there is no automatic state removal; retain referenced generations deliberately.
A registered generation whose files were removed from CPFS before its copy was made
can never be copied, so it keeps its Attempt's `state/` from being purged until an
administrator removes that checkpoint.
An administrator can explicitly [remove](resource-deletion.md) a terminal Attempt's
`outputs`, its `state` or one generation, on Slurm and PAI DLC. On PAI
this runs as a zero-GPU job and needs the backend's `collector`. A generation
that a frozen `resume_from` names blocks the plan. Real provider cleanup has not been
accepted on any backend. Dataset assets have a separate lifecycle.

Checkpoint/snapshot queries read registered metadata and validate its frozen
Run/Attempt identity without downloading or expanding result archives. A released
archive or unavailable object store does not prevent metadata queries. Retrieving
actual files still requires a supported file/archive export or backend access.
