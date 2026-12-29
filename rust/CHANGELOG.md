# Changelog

All notable changes to `ml-exp` / `ml-expd` are documented in this file.
Run `ml-exp update --changelog` (or `ml-exp changelog --since <VER>` / `ml-exp --json update --changelog`) to inspect release notes directly from the CLI.

## 0.45.54 (2026-12-29)

- **Changed:** the cache of Triton is always in a local directory of the Attempt, also if a Slurm Runtime sets `XDG_CACHE_HOME`. On one shared filesystem it had grown to about 560,000 small files. Each job compiles its kernels again. A `TRITON_CACHE_DIR` that a Runtime or a job sets still counts.
- The worker removes the local compiler caches of an Attempt when the job ends. They used to stay in `/tmp` of the node.

## 0.45.53 (2026-12-27)

- A Slurm gateway sends up to 8 parts of a checkpoint to the object store at once, as PAI jobs already do. From one cluster a test went from 5 to 25 MB/s. Older Runs use it too, so their last checkpoints no longer wait for hours and hold up the clean-up of `state/`.

## 0.45.52 (2026-12-27)

- The clean-up of ended Slurm Runs has a worker of its own. It still waited for the last uploads of other ended Runs, which take minutes each on a slow line, and got through about 5 Runs an hour.
- Snapshots that ml-exp itself made for a checkpoint that was deleted before its copy no longer keep `state/`.

## 0.45.51 (2026-12-27)

- Links in `state/cache/`, as the Hugging Face hub makes them, no longer keep the `state/` of an ended Slurm Run. They are removed with the cache, and what they point to stays.
- A `state/` that one release could not clean up is looked at again after the next release, not only a day later.

## 0.45.50 (2026-12-27)

The clean-up of `state/` on Slurm works through its backlog. On one cluster 177 ended Runs kept 0.5 TB of archived weights.

- **Changed:** files that no checkpoint names no longer keep the `state/` of an ended Run for ever. An evaluation that wrote a few small files there did. They get a verified OSS copy first, and `ml-exp checkpoints RUN --checkpoint ID --json` gives links to download them. This holds for older Runs with a retention policy too. A link, a hidden name, unregistered weights, more than 1000 such files or more than 1 GiB still keep `state/`.
- Ended Runs have a worker of their own. They used to wait for the uploads of all running Runs, some for more than a day after they were due.
- If a Slurm Runtime sets `XDG_CACHE_HOME`, the compiler cache of `torch.compile` goes there and not to the local `/tmp`.

## 0.45.49 (2026-12-27)

- **Changed:** a PAI job can write to the public directories `/mnt/models` and `/mnt/datasets`, which were read-only. All users share them and a job works there as root, so it can also change or delete what other people stored. This holds for jobs that start after the upgrade, also for a retry of an older Run. `/mnt/oss/NAME`, `ml-exp exec`, debug machines and image builds stay read-only.

## 0.45.48 (2026-12-26)

The server needs less network traffic. Nothing changes in what is shown or how soon.

- A PAI job compresses its reports, which repeat the ends of its logs every five seconds. A report of 279 KiB from production shrinks to 40 KiB. This holds for jobs that start after the upgrade; a running job keeps its worker.
- PAI jobs keep the 12.6 MB worker on their shared storage for each other. Each job used to download it from the server after a release. This holds for environments built after the upgrade.
- Uploads to W&B are compressed, to about a tenth in a local test with generated metrics.

## 0.45.47 (2026-12-26)

- `ml-exp cancel` takes back a Slurm submission at once while its files are still on their way to the cluster. It answered `SUBMISSION_BUSY` until the transfer had ended, which could take a quarter of an hour on a slow line. FB-f2cc3436fc89cd4f.
- A new worker is compressed on its way to a Slurm cluster, which saved about 30 percent of the data in production. After each server release the first submission to a cluster waits for this transfer. FB-f2cc3436fc89cd4f.
- The first `ml-exp ps` after a server restart answers sooner. The server empties the log of its Action database when it starts, not only with the next submission.

## 0.45.46 (2026-12-25)

**Changed: `ml-exp submit --file`.** A setting of the experiment file now wins over the same setting of ml-exp.toml, as the guide always said, and one line names the settings of ml-exp.toml that were not used. ml-exp.toml used to win for the executor, GPUs, time, command, environment, data, tracking and most others. `keep_state = true` in ml-exp.toml still holds. Submissions without `--file` are not affected.

How a job is put together:

- `--max-continuations 0`, `--retry-on-preempt 0` and `--launcher direct` turn off what the experiment file asks for. A W&B `mirror` of `off` or `always` in the file stays as it is. Both used to become `on_metric`.
- Slurm, bare-metal and agent executors refuse `--max-continuations`, `--total-time`, `--target-gpus` and `--auto-upscale`. They used to accept them and never act on them. A note names such defaults of ml-exp.toml.
- Repeating `ml-exp retry RUN` after a lost reply reports what became of the first retry. It could start another job. Repeating a `resume` finds the Run it made even after a purge.
- `ml-exp resume` and `rescale` refuse a size above the limits of the executor before they stop the running job. `ml-exp pause` also stops the job with other GPUs that the server was about to send next.
- `ml-exp run batch-status` and batch dispatch work after one Run of the batch was retried. A TOML batch may use `group` and lists over several lines, and refuses a priority out of range.
- A purged Run that registered no checkpoint of its own continues from the stored checkpoint that it started from.
- `ml-exp storage` and `ml-exp purge` leave out an Attempt whose state/ its own next Attempt still reads. The state/ of an unfinished Attempt is purged 48 hours after its last reader ended.

The server under load and after a failure:

- `ml-exp ps` and `ml-exp list` answer sooner after a server restart, and the server reads much less while little is running. For one to two minutes after each restart they could end with HTTP 504. FB-f7265cc5b46e4142, FB-c57d3a93fb41bd9a.
- One damaged submission record no longer stops the server from watching all other jobs. A disk that was full for a moment no longer ends the submission queue of a Slurm cluster.
- One silent Slurm gateway holds up the other clusters for at most 20 seconds per call, and a submission that was accepted meanwhile waits instead of being dropped.
- When the server restarts during `sbatch`, or the gateway's answer is lost, the server looks for that job by itself for 24 hours. It never sends the job again.
- An administrative deletion that runs at the same moment only delays an automatic retry or a new Run.
- The server checks a job's token before it reads the body of a request. The default compiler caches of a job are in a directory in `/tmp` that only your account can write to.

Agents. Most of this needs the new worker (`ml-exp agent upgrade`):

- Agent Runs made before 0.45.20 can be retried, continued, mounted and cancelled again. Every such request was refused with `CLOUD_EVIDENCE_UNAVAILABLE`.
- A GPU that `ml-exp exec` or `attach-eval` uses stays reserved until the command ends, and an idle limit or an upgrade waits for it. A training job could start on the same GPU, and the machine could go away in the middle of the command.
- `exec` keeps the end of a long output, survives bytes that are no text, and works up to four hours. More than 512 KiB of output could hide the exit code, and the limit was one hour.
- A job whose claim or end was lost on the way is settled within minutes and can be cancelled. It used to block a slot of the agent until the agent restarted. Exit code 0 during a drain is SUCCEEDED.
- A requirements file for an agent installs, its commands start, and it sees the packages of a venv runtime. The job used to fail before training.
- A rented machine ends at its idle limit also while its executor is drained, and an upgrade keeps the end of its session. A second agent of the same executor refuses to start in the same directory, and machines that share a hostname no longer end each other's jobs.
- `exec` no longer passes the agent's token to the command, and secrets in its output are hidden.
- `ml-exp debug delete` closes a debug machine that PAI never created, four hours after its lease has ended.

What status, list and wait say:

- `ml-exp wait` keeps waiting when a PAI Run is preempted, or changes its GPUs, and the server sends the next Attempt by itself. `status` says so too. `wait` used to end as failed in the minutes between the two Attempts.
- `status`, `list` and `ps` count the running time of a PAI job from the start to the end that PAI gives, and show its time limit and the time left. The time in the queue used to count, and a late sync could add days.
- `status RUN --attempt attempt-001` shows why that Attempt failed. It said `NO_EXACT_SUBMISSION` once the Run had a newer Attempt.
- A short server outage during an image build no longer ends `wait` and `status --watch` with `not found`.
- `ml-exp show` prints the time limit, checkpoint options, `--torchrun` and `--env` in the repeat command of Slurm and bare-metal Runs, and the same state as `status`.
- `ps` and `ls -A` give the number of all matching Runs and the GPUs of all active ones. They used to count only the rows of the page.
- `run diagnose` and `show` remove control characters from the text of jobs and of other users. A log that ends in the middle of a character is shown up to that character.
- `--env LD_LIBRARY_PATH=...` works on PAI and agents. `CUDA_VISIBLE_DEVICES`, `NVIDIA_VISIBLE_DEVICES` and `NVIDIA_DRIVER_CAPABILITIES` are refused before anything is created. A Run with one of these names was created and could never be submitted.
- When the server stopped while it was sending a job, `status` names the `ml-exp run reconcile` command that finds the job.

Rented machines (`ml-exp agent colab`, `runpod` and `modal`). RunPod and Modal were not tried against the real provider:

- Ctrl-C, a termination or a closed terminal during `up` and `autoscale` stops the rented machines and revokes the token before the command ends. The command used to die at once, and the machine and its token stayed. A second interrupt leaves at once.
- A RunPod Pod deletes itself when its agent exits, unless you pass `--keep`. A Modal agent drains its job before the time limit of its container.
- The autoscalers rent one machine for each waiting job, and none for a job that they cannot run or for an executor that you drained. They print why.
- `down` names each machine that it could not stop, and fails. It used to say that nothing matched.
- `ml-exp agent colab` passes a long time limit to the Colab CLI, which otherwise gives up after 30 seconds without output and stopped the VM during training. The agent token is no longer on its command line.
- `ml-exp agent runpod up --gpu L4` rents an L4 or reports that none is offered. It could rent an L40S at a higher price.

Rollback: agent Runs started under this release answer `CLOUD_EVIDENCE_UNAVAILABLE` under 0.45.45 until the next upgrade.

## 0.45.45 (2026-12-25)

Submissions that wait on the server:

- A detached `ml-exp submit` no longer loses its job when a step fails after the image is ready, such as a busy lock, low storage or a server stop at the wrong moment. The server repeats the step. It ends a submission that waited for 24 hours, with a reason, and tells you to submit under a new Run name.
- The server prepares and sends a detached job in one go. It used to refuse its own request at that point, and the job stayed unsent until someone ran the command again.
- A Slurm job whose delivery to the gateway fails is delivered again for up to 30 minutes, unless the gateway refused the login. One SSH failure used to drop a detached job.
- A server restart during an image build no longer ends the submissions that wait for that build, and a build that never reached the builder is started later. The server gives up after 3 hours.
- A failed dataset copy is repeated, three copies in all, and then the reason is given. Two Runs that need the same new dataset at the same moment wait for each other.
- When `ml-exp submit` stops at a failed copy or delivery, it says that the server may still start the job later and that `ml-exp cancel RUN` stops that.
- `ml-exp cancel RUN` works again when an earlier attempt with the same Run name failed or was cancelled. It also stops a job that was prepared but never sent.
- `ml-exp ps` and `ml-exp list --active` show Runs that wait for the server to submit them (`AWAITING_SUBMISSION`).

Commands that run or read something:

- `exec` and `attach-eval` show each line of a long output once and say where lines may be missing. After 4000 lines they used to show nothing more, and an evaluation lost all its scores. `--time` counts from the moment the job runs, and a job that outlasts it is named and not stopped.
- A NaN, an infinite value or an invalid byte in an evaluation no longer costs the other scores. `attach-eval --checkpoint NAME` stops when nothing in `state/` has that name. It used to evaluate the latest checkpoint without saying so.
- `attach-eval RUN --attempt ATTEMPT` on PAI and agents evaluates the Attempt that gets the scores. It used to evaluate the current one.
- With `--json`, `exec`, `data sync` and `cancel` exit with a nonzero status when they fail, and `wait` prints one document. They used to exit with 0.
- `cancel A B C` tries every Run and names each one that failed. It used to stop at the first error. `status --watch` ends as soon as a Run has failed or was stopped.
- `results --collect` stops once the Run and its collector job have both ended without publishing, says where the files are, and prints the command for the one retry that is left. It used to wait for its whole timeout.
- A command on a Slurm executor sends the end of a long output, and is stopped at its time limit with everything it left in the background. Twelve long commands or downloads at once no longer block submissions, cancels and status reads.
- A client newer than the server can submit. `submit --confirm` shows the GPU hours that the job can really use.

Reported by users:

- When a Slurm job fails or is cancelled, its exit receipt and last log lines follow within seconds. They used to come 30 to 40 seconds later, and until then `ml-exp status` said that there was no exit receipt and `ml-exp logs` was empty. FB-3915ce0a4decdf09, FB-68797a1813bd77a3.
- `ml-exp reconcile` on a Slurm submission that was never sent says so, and why. It used to answer HTTP 500. FB-166a2737f5a55346.
- `ml-exp exec` without `--image` finds the last image used on its executor, however many Runs of other executors are newer. When there is none, the message names `--image` and `--mount-run`. The same search serves `ml-exp data sync`. FB-a981ee7288e8b86a.
- Reading results of a Slurm Run that are not published yet names the command that publishes them, and `ml-exp logs` for a job that still runs. FB-028b669ed62f2ced, FB-2826bd7ea92e6e41, FB-d8a3aaeabe4191d6, FB-701f9d19a67a0a68, FB-0837853f59fb6553.
- `ml-exp logs` with too many lines says that `--lines` and `--head` take 1 to 10000 and that `--all` reads the whole log. FB-28e5563484472457.
- Automatic feedback names the cause of a rejected `submit`, `cat`, `results`, `state` or `data`, or else its option, and never a value. FB-2b9d78d88ac09f0e, FB-78929a5814869c9f, FB-b14984b12511ca13.
- A Run name that does not exist or is already taken, an unknown shared dataset, and a resume that needs an archived checkpoint are no longer reported as bugs of the program. FB-f8fb3b058d5e8f29, FB-c22b4ba50751ad50, FB-3ef6598e77fb2470.

Operators:

- `deploy_native.py --rollback` works when the installed server crashes at every start. It first checks that the old release accepts the present configuration, keeps the changes made to `cloud.json` since the deploy, and refuses while an image build runs unless `--interrupt-builds` is given.
- When an automatic upgrade fails, the server has enough time to bring the old release back, and the failed release is not installed again. A refused upgrade leaves the retained release alone. A server installed with `--first-install` gets automatic upgrades.
- `deploy_native.py` refuses at once when the `client_config` file or its token file is missing, and `ml-expd-rs --check` names a store that was never initialized. The guides explain how to add a backend to an installed service.

## 0.45.44 (2026-12-25)

Training and checkpoints. These take effect for Attempts created from this release on, and agents need the new worker:

- `--drain-grace` gives training its time to save when it runs behind a shell or `torchrun`: the signal reaches the program or the ranks that catch it, and the rest ends after they have saved. A shell or launcher that did not know `SIGUSR1` used to die of it, and training was killed at once.
- The drain signal counts from the start of the job. It used to come late by the time that code, data and checkpoints took to arrive.
- A job on an agent with `--max-session-hours` gets the `SIGUSR1` that the agent sends before its machine goes. After a cancel or a deadline the worker has up to 30 minutes to upload the last checkpoint and the results. It used to be killed after 15 to 30 seconds.
- A cancel, timeout or stall gives every process of the command its two seconds, and ends processes that moved to a session of their own. A hung rank could keep its GPU on an agent machine.
- A Run can resume from a checkpoint that `--checkpoint-glob` found before its OSS copy exists, and also when copies are switched off. The start used to fail because the metrics file beside the weights had grown.
- On Slurm, `ml-exp retry RUN --checkpoint ID` works for a checkpoint that a glob found. The job used to wait for its GPUs and then stop with `managed launch identity differs`.
- Every checkpoint that a PAI or agent Run saved is registered before its worker exits or by a later sync, and copied where copies are on. Only the highest step used to be, and the automatic purge could delete the others.
- Weights that cannot be registered are named in the job log, and the automatic purge leaves them alone: a file directly in `checkpoints/`, and a directory with a hidden file such as `.metadata`. `ml-exp submit` prints a note for a glob such as `checkpoints/step_*.pt`, which never registers a file.
- With a glob such as `checkpoint-*/model.safetensors`, the step comes from the directory. On Slurm, a second file for the same step no longer stops the other checkpoints from being copied.
- A Run whose code rewrote `metrics.jsonl` still reports its end and its results.
- A job that starts while the server restarts waits for its launch package. It used to give up after a few seconds and fail.

Storage and data:

- An upload of results, checkpoints or datasets survives one lost request to the object store. It used to be given up as refused.
- `ml-exp data import-oss` survives a short network failure, gets a time limit that fits the archive, and refuses an archive above 337 GiB or with too many files at once.
- `ml-exp data sync` ends as FAILED with advice to repeat it when the server restarts during the sync, and removes its upload job and temporary copy. It used to stay RUNNING for ever.
- `ml-exp results RUN --glob ...` keeps your local file until a verified new one replaces it. Downloads of results and datasets fetch a broken part again instead of starting over.
- Code upload stops with the reason when `.mlexpignore` is a link, larger than 256 KiB or not UTF-8 text. Such a file was ignored, and excluded files were uploaded.
- `ml-exp debug delete` sends the request as PAI documents it, and a refused deletion waits for `debug refresh` or `debug delete`. It used to be sent again every 30 seconds.
- A Run on PAI may have a name that starts with `exec-`. A crash while a submission or a checkpoint is being saved no longer blocks others. A dataset upload that was killed while it wrote a part no longer makes that dataset fail for ever.

Metrics, W&B and MLflow:

- One odd record no longer stops the publication of a whole Run: a table with numbers and text in one column, a metric name with `*`, a parameter that appears twice.
- When W&B says it cannot find a Run, the server retries for 24 hours before it stops. MLflow Runs continue after a deleted experiment is restored.
- A Run that logged no metric stays `SKIPPED_NO_METRICS`. Older ones that showed `W&B: PENDING 0/N events` are corrected.
- Evaluating an earlier Run after it was continued no longer replaces the training step and the final state of the shared W&B Run. The automatic note of a continued Run includes its GPU count and code ID.
- `ml-exp status` and `ml-exp metrics` work for a Run that logged a blank or multi-line `dataset_id`, `checkpoint_id`, `protocol_id` or `timestamp`.
- `ml-exp metrics` lists the newest points last, and downsampling keeps the final point. `ml-exp status` keeps the training step after metrics are added for an older checkpoint. The SDK's config and table lines no longer appear as a metric named `ml_exp`.
- `ml-exp list --metric A --metric B` shows the columns it found for a very long Run. `ml-exp logs RUN --head -n 1000` returns more than 500 lines while the server still holds the log from its start.

Bare metal:

- A job is no longer marked FAILED, and its NPUs freed, because Docker did not answer for a moment. A container that started although `docker run` reported a failure is followed as a normal job. Finished containers of jobs 3 to 14 days old are removed when a new job starts.

Operators: `ml-expd-rs --check` warns with `WANDB_ENTITY_NOT_SET` when W&B is enabled without `entity`.

## 0.45.43 (2026-12-25)

PAI and agents:

- A Run that went down to fewer GPUs (`--min-gpus`) can be retried again, by the server and with `ml-exp retry`, and keeps the smaller size. Every retry of such a Run used to be refused.
- `--max-continuations` and `--total-time` continue a PAI Run that reaches its time limit, and its provider state reads `TimedOut`. PAI's `Stopped` used to be taken for a cancellation, and the Run ended there.
- The server continues a PAI Run by itself only within 24 hours of the end of its job. There was no limit, so an old Run could start a GPU job weeks later. `ml-exp retry` still continues an older Run.
- `ml-exp cancel` is final also in the minutes when the server has stopped a queued job to send a smaller one. The smaller job used to start anyway.
- A smaller job, or one with another allocation, that replaces a queued job restores the same checkpoint. A program that reads only `RESUME_DIR` used to start from step 0.
- A failed PAI read or a busy checkpoint registry only delays an automatic retry. When the reply to an automatic submission is lost, the server finds the job itself and never sends it twice.
- `ml-exp resume`, `retry --gpus` and `submit --resume-from RUN` work after the Run's state/ was purged, from the verified copy of its checkpoint. They used to be refused with `STATE_SOURCE_PURGED`.
- A Run continues from the newest Attempt that has a checkpoint. When the last Attempt ended before its first checkpoint, the new job used to start without `RESUME_DIR`, and nothing said so. On another executor the answer is now `NO_CHECKPOINT_TO_CONTINUE` when there is none at all.
- A Run that continues with another GPU count keeps the CPUs and memory per GPU it asked for, up to the executor's limits. It used to get 8 CPUs and 32 GB per GPU.
- `--auto-upscale` aims at the GPU count of the chosen executor. It used to aim at 8 or more everywhere, which could stop a job that nothing could replace.
- The state/ of an ended Attempt stays until the next Attempt that reads it has ended. `--auto-purge-state` skips the delay only for a Run that succeeded.

All executors:

- `ml-exp resume` and `rescale` ask the server before they stop a running job. When the change is refused, the job runs on. They used to stop it first.
- `--override KEY=VALUE` on a command like `bash -c 'SCRIPT'` is refused when the script cannot read it. It used to be recorded as applied while training kept the old value. Give the complete command after `--` instead.

Slurm and bare metal:

- Runs without a metrics file are followed to their end: receipt, results and last metrics are read, MLflow and W&B are closed, and `attach-eval` works. Failed reads during the job used to use up the tries for after its end. `ml-exp run history SUBMISSION` closes a Run that was given up earlier.
- Checkpoints of running jobs are copied to OSS before those of ended jobs, which can take longer now. A running job could wait up to 97 minutes.
- A pending heterogeneous job or a long job array of another cluster user no longer turns the gateway `OFFLINE` and stops `ml-exp submit`.
- Jobs are submitted with `--no-requeue`: after a node failure or a preemption the Run ends with that state, and `ml-exp retry` starts the next Attempt. A requeued job was shown as RUNNING while it waited, then failed as soon as it got GPUs. BOOT_FAIL and DEADLINE read as FAILED.
- `ml-exp exec --mount-run` and `attach-eval` keep the mounted state from being removed while they run.
- An ended Run stays open to `ml-exp retry`, `resume`, `rescale` and `attach-eval` after an operator edits the SSH settings of its cluster.
- `ml-exp retry` sets `RESUME_STATE_DIR` to the state/ of the last Attempt that ran, and keeps the checkpoint the Run was created with. Training used to begin again at step 0.
- `--min-gpus` stops at the smallest size and then waits. The smaller job used to be cancelled and sent again at every timeout. A job that started or ended first is left alone.
- A submission is sent only when the gateway helper answers, and on bare metal only when enough devices are free (`EXECUTOR_CAPACITY_FULL`). Otherwise it stays `PREPARED`. The Run used to stay in `RECONCILE_REQUIRED` for ever.
- A `data_preparation` script no longer blocks status, cancel, retry and submit of other Runs. Two partitions that share a gateway can receive new code at the same time.
- A Run creation can be repeated after its source checkpoint was copied to OSS, and a failed job can be retried when the answer of an earlier cleanup was lost.

Rollback: 0.45.42 cannot prepare or retry an Attempt that replaced a queued PAI job with a checkpoint, and cannot read a Slurm job saved as BOOT_FAIL or DEADLINE.

## 0.45.42 (2026-12-25)

- `ml-exp data sync` to PAI works in an image without `curl`. The download job needed that program, the image chosen for it had none, and so no sync from Slurm to PAI had ever succeeded. FB-2309449c32b3018b.
- A failed `ml-exp data sync` says why: the last line of its PAI job, or the provider's reason. FB-2309449c32b3018b.
- `ml-exp data sync` copies a directory that holds a link to a file outside it, continues a part that broke off, and leaves no staging directory behind when it fails.

## 0.45.41 (2026-12-25)

- A Run on PAI or an agent continues from its latest checkpoint. The server listed checkpoints by their hash, so `ml-exp resume`, `ml-exp submit --resume-from RUN` and automatic continuations took an arbitrary older step. A step that is not copied to OSS yet is left out when its restore could fail and an earlier one is safe.
- A batch `ml-exp purge` without a Project is refused. It used to cover every Project, other people's Runs included. `-A` still selects them all, and the output names the scope.
- `ml-exp purge RUN` no longer takes `--failed`, `--cancelled`, `--terminal` or `--older-than` beside the name. The name was ignored, and every matching Run was purged.
- `ml-exp data sync --dst-path DIR` refuses a directory that already holds other files. It used to delete them.
- `ml-exp submit --batch FILE --confirm` asks before each Run. It used to submit them all without a question.

## 0.45.40 (2026-12-25)

- A Run on PAI or an agent whose last checkpoint was registered twice reports its end and its results again. The metrics file beside a checkpoint had grown, so the last scan gave the same step a second identity, and the server refused that packet and every later one.
- When a trainer writes other weights under a registered step, the server keeps `state/` until someone decides, and shows `CHECKPOINT_STEP_REPLACED`.
- A busy checkpoint registry asks workers to try again. It used to refuse, which ended a restore and dropped an upload.

## 0.45.39 (2026-12-25)

- `ml-exp exec` and `ml-exp attach-eval` stop a PAI job that still waits for a machine when they give up. It used to stay in the queue, run later for nobody and hold its GPU.
- `ml-exp exec --cancel EXEC_ID` stops a PAI exec job.

## 0.45.38 (2026-12-25)

- Runs on PAI can mount a directory below `public/datasets/` in OSS, read-only and without a copy: `ml-exp submit --shared-data NAME`. `ml-exp data ls --shared` lists these directories. A real job read one at `/mnt/oss/NAME`. FB-686e316a02809ae7.
- `ml-exp attach-eval` mounts the OSS directories that its Run mounted.
- An unknown `--shared-data` name is refused before an image is built, and so are two names that share one `ML_EXP_SHARED_` variable. An automatic step to more GPUs leaves the job alone when its inputs are gone.
- `ml-exp exec` prints the provider's reason when a PAI job fails before its command starts.
- `ml-exp data ls --oss` reports an address where nothing exists, a wrong page token and a missing permission each in its own words.
- `ml-exp exec --shared-data` also works with registered shared datasets on a server without an OSS bucket.

## 0.45.37 (2026-12-25)

- `ml-exp data ls --oss [DIR]` lists a directory of the OSS bucket with file sizes, below `public/datasets/` or the operator's own `datasets/`. FB-686e316a02809ae7.
- `ml-exp exec --shared-data NAME` opens a shared dataset by name. On PAI it can also mount a directory below `public/datasets/` in OSS, read-only and without a copy. This mount is on trial, and Runs do not use it yet.

## 0.45.36 (2026-12-24)

- `PROJECT_INACTIVE` tells a paused or archived Project from a name that does not exist. A name with the wrong case, such as `R-GDN` for `r-gdn`, used to read as an inactive Project. FB-51cf61dd11d70ba8, FB-195c2387a0451458, FB-92de005a7116d200, FB-a49e79ea2ff9252b.
- Automatic feedback reports a command that failed inside `ml-exp exec` as `EXEC_COMMAND_FAILED`, apart from failures of `exec` itself. FB-c59cb901116a9e4a.

## 0.45.35 (2026-12-24)

- `ml-exp wait` on a queued Slurm job asks the scheduler for its state. It used to ask for a worker that did not exist yet, so each poll failed with `WORKER_OBSERVATION_UNAVAILABLE`. FB-c9e6009cf2050052, FB-39ab626775c01d1a.
- The server log names the cause of a failed read from a Slurm cluster.
- Automatic feedback on a rejected `ml-exp submit` names the option, never its value. `ml-exp results` reports a timeout and a missing confirmation under their own names. FB-2b9d78d88ac09f0e, FB-b01fc15b8d6a3134.

## 0.45.34 (2026-12-24)

- W&B no longer shows a running Run as `finished` after a server restart or while more than 16 Runs publish at once. Only the end of the Attempt sets the final state. FB-c3441e93d956c54c.

## 0.45.33 (2026-12-24)

- A dataset copy whose PAI job was preempted fails at once. It used to wait up to two hours before it said so.
- `ml-exp exec` reports exit code 1 for a preempted PAI job instead of none.
- A purge of `state/` that timed out on an agent is tried again, three times at most when it is automatic. It used to stop with an evidence error.

## 0.45.32 (2026-12-24)

- Automatic reports of `attach-eval` name the cause, such as a missing metric or an unreadable file. Reports of an observation keep the fixed text of the message. FB-db6e614e1c0f507e, FB-2ea4a2ec1cc6a1fd.
- Asking for results that are not published yet is reported as waiting, not as a bug. FB-c0f4b9f53c549fb8, FB-964bedb71b256acd, FB-ac495ee8639e91db.
- Slurm and PAI write and read the options of a Run through the same code. Existing Runs and their worker configurations keep the same bytes.

## 0.45.31 (2026-12-24)

- A Run is continued after a server restart only within 24 hours of the automatic cancellation. 0.45.30 had no limit and submitted jobs for Runs that were cancelled weeks earlier.

## 0.45.30 (2026-12-24)

- A Run whose job the service cancelled to change its GPUs or allocation (`--min-gpus`, `--target-gpus`, `--auto-upscale`, `--allocation auto`) is now continued after a server restart. Before, a restart between the two steps left the Run cancelled.
- A job that a user cancels stays cancelled, also when an earlier automatic step to fewer or more GPUs had failed.
- `ml-exp exec` on PAI uses the image of the Run it mounts, as `--image` documents. It used the image prepared last on the executor.
- `ml-exp --json exec` and `ml-exp --json attach-eval` read the project, executor and excludes of `ml-exp.toml`, as they do without `--json`.
- `ml-exp submit --batch FILE -- --flag value` adds arguments that start with a dash to the command of `ml-exp.toml`, as a single submit does.
- The help of `retry`, `resume` and `rescale` describes their shared options in the same words and order.
- The client no longer lists active Runs project by project for servers before 0.21, and no longer looks for agents before 0.29. The server gives training jobs only to agents from 0.39.
- `preparation_enabled` in W&B options is documented as having no effect. It never published anything.

## 0.45.29 (2026-12-24)

- Fix read-side behavior and input checks in capacity with regression coverage. FB-df0055cfa309715a.

## 0.45.28 (2026-12-24)

- Cancelling a Run that is still preparing tries again when the server answers `CLOUD_RUN_BUSY`, up to four times. FB-0f8a8d047e163d97.

## 0.45.27 (2026-12-24)

- `ml-exp submit --preflight` shows the same warning as a submission when `--exclude` leaves out a nested directory. FB-ce44e652454801fc.

## 0.45.26 (2026-12-24)

- `ml-exp submit --exclude data` warns when it also leaves out a nested directory such as `src/data`. Write `/data` to exclude only the top-level one. FB-ce44e652454801fc.
- Automatic reports name a cancellation that the backend did not confirm and a batch with failed submissions. FB-dc25ae5135a8e352.

## 0.45.25 (2026-12-24)

- `ml-exp submit --data` checks a new submission's datasets first and lists the usable ones when a name is wrong. Datasets that the operator configured for import are listed too. FB-86d2563a9620c76f.
- Continuing a prepared but unsent submission checks its environment, shared data and resume source again, and says why it refuses. FB-800a95ff2cddc174, FB-071b55208d2690c6, FB-3fb451eca984c183.
- `ml-exp backend --refresh` tries again, twice at most, when the server is briefly unavailable. FB-b1b43c9c4b447571.
- A job that an agent lost because it restarted has the reason `AGENT_RESTARTED`. FB-288f655f466ac318.

## 0.45.24 (2026-12-23)

- The reply for an API path that the server does not have names its error code in a header, so the client reports `ENDPOINT_NOT_IMPLEMENTED` instead of a general API error. FB-1135776a2726b6f3.

## 0.45.23 (2026-12-23)

- `ml-exp purge` says that a Run with `checkpoint_archive=off` needs `--discard` before its state can be removed. FB-3a2ee59b2f80163c.

## 0.45.22 (2026-12-23)

- After a successful upgrade, `auto_deploy.py` replaces its own files in `/opt/ml-expd/tools` with those of the release. Copy the three files by hand once to start this.
- The agent's claim loop and the `agent` and `run` command handlers are split into smaller functions. No behavior changes.

## 0.45.21 (2026-12-23)

- Source files are reorganized into smaller modules. No command, response or stored format changes.
- The documentation lists every command and every environment variable.
- The deploy tool now consists of three files. When you update the copies in `/opt/ml-expd/tools`, copy `auto_deploy.py`, `deploy_native.py` and `release_bundle.py` together. The server bundle also contains the deployment guide.

## 0.45.20 (2026-12-23)

- An agent machine may miss heartbeats for 120 seconds, up from 45, before its jobs are marked PREEMPTED. A busy host no longer loses healthy jobs. Saved 45-second leases are raised to 120 when the server starts (FB-96be86c1918f9802).
- Cancelling a Slurm Run while its files are still being delivered waits up to two seconds and then answers `SUBMISSION_BUSY`, which means try again. It used to report unavailable evidence (FB-2398fd6217e4b6e9).
- A missing Run and an unregistered Project now have different messages under the same `EXPERIMENT_NOT_FOUND` code (FB-7308ca532a175b51, FB-8066070dd42a2c2c, FB-65b88542af69abd8).
- `RUN_CREATION_CONFLICT` says whether the Run's own evidence conflicts or its approval changed (FB-57155ff64240e49e).

## 0.45.19 (2026-12-23)

- Continuing a Slurm Run with new resources or settings (`rescale`, `resume`, `retry`) names the new Run after the original, as `<RUN>-c1a2b3`, instead of `continue-<digest>`. The client prints the new name before it submits. Use `--new-run` to choose one (FB-d1db43c0fb51f4e8).

## 0.45.18 (2026-12-23)

- Status and Run lists warn when the training step has not advanced for 15 minutes or when the log shows a Python traceback, so a stalled multi-GPU job is visible while it still holds GPUs (FB-0f5f58a3bba72d5d).
- Backend and submission output show free space and inodes on a Slurm cluster's shared storage, and warn before submission when either is low (FB-199799fa57cbff92).
- A Slurm checkpoint whose weights training deleted before upload leaves the upload queue instead of being retried forever. The newest checkpoint is never withdrawn.
- `ml-exp status` gives Slurm's exit code or signal for a failed job whose worker sent no exit receipt (FB-0d13a1a9309870eb).
- `ml-exp exec` and `attach-eval` refuse `--gpus` above 0 on a Slurm executor. They run on the login node and used to ignore the request (FB-902903faecf280c1). Pass `--gpus 0` to evaluate on CPU, or use `ml-exp submit` for GPUs.
- `ml-exp submit` warns when a login shell such as `bash -lc` can replace the PATH set by `path_prepend` (FB-2ff434cbcc9b042f).

## 0.45.17 (2026-12-23)

Jobs and training
- `path_prepend` directories now come before an active virtual environment or Conda bin on Slurm and bare metal, so the interpreter you name is the one that runs (FB-da547cdcebf801ba, FB-37c8ca2fed6e14c3).
- Metric history stays readable while training appends to it. The SDK gives a reader at most five seconds and then writes, so a stuck reader cannot stall training. Metrics from a job that is still running are read consistently (FB-fe6b183cb1a4553d).
- Retry a Slurm Run whose project was discovered under the server's projects directory. It was refused as creation disabled (FB-e497610ecfe4f59a, FB-e68d15448d87ad32).
- Show logs for a preparation that failed or was never submitted (FB-20ce92e11fc4ceb7).
- Slurm running and remaining time now come from the scheduler, so waiting and file delivery no longer count as runtime (FB-6f74bccbf4746e3b).
- Stop a Slurm checkpoint upload when its connection to the server is lost, so it cannot keep a deleted checkpoint open on shared storage (FB-fc1f84027a07b361).
- Slurm code delivery accepts a login notice before the receiver's reply and says when the gateway timed out or the upload was incomplete.
- A cloud Run whose receipt arrives between two status reads is shown as finished instead of unverified (FB-3ccdbfde3a5d8dc9).

Commands
- `ml-exp exec` waits for a Slurm command to finish. After a lost connection it reads the original result and never runs the command again; without a result it reports the outcome as unknown (FB-55b800dbae3bb7b6, FB-f10e3a1c10b01e10).
- `ml-exp logs --submission ACTION_ID` reads the exact Attempt of a verified submission (FB-4392c5868b1964e6).
- `ml-exp exec` keeps output lines longer than 4096 characters, compresses large scripts, and answers `EXEC_CONFIG_TOO_LARGE` before the provider would refuse them (FB-64658e3d26dfff3d, FB-c6ba88e8289c43c4).
- `ml-exp results -o DIR` unpacks verified files before acknowledging the archive, handles long member paths, names the saved archive when an acknowledgement is lost, and accepts an output directory reached through a symbolic link (FB-dc3ea752ae956d12, FB-3579fecf50cff883). It also waits longer for a busy Slurm submission and retries an interrupted archive reply (FB-e65534ffe1f52ae9, FB-d9d7e6fc00471b90).
- `ml-exp wait --until step>=N` reports a Run that failed after passing the step. One unreachable Run in a group now reaches the retry limit even while its siblings respond (FB-151a8750de8adaad).
- `--time` and other durations accept `3h30m` (FB-17cd74a563fac4e2). Add `--no-wandb`, `submit -d` and `data list -p` (FB-a368c84a055d9806, FB-e00f9d779d0281f8, FB-0f9638045eb558cc).
- `ml-exp cancel` says when a Run had already finished successfully (FB-3a2ee59b2f80163c). `submit --help` says that the code directory is read-only and where to write, and `admin retire` explains its confirmation (FB-2f839524c69abe08, FB-a3c5a4b6ab9575ef, FB-25852c198456eca3, FB-060098fce7487726).
- `ml-exp data list` on a paused or archived project answers `PROJECT_INACTIVE` instead of an evidence error (FB-368d8467e9db7cca, FB-8161111bcb314486, FB-077d9ba902904e64).

## 0.45.16 (2026-12-21)

- Let `--no-checkpoints` drop inherited scan and archive settings for an evaluation. Conflicting options supplied together and state retention pins still require a decision (FB-adfbedf41ae959a2, FB-6443cf0a008d5a9b, FB-5519aaf2421baa14, FB-056000f48c95a661).
- Add `ml-exp wait PROJECT/RUN --until results-ready` for a verified, downloadable archive on the first observed Attempt. Multi-Run waits now finish watching the other Runs after one fails. Use `--any` for an early wakeup (FB-52c92bcf71aa803b).
- Check the original submission for a delayed Slurm delivery or reconciliation receipt before reporting uncertainty. Recovery reads never repeat the write (FB-38d2ba6f581463da, FB-48627bcad81a8574, FB-10216d92a637fce8, FB-ebc25e519cef0563).
- Classify local validation feedback by the command that failed and keep file names and arguments out of the report (FB-287c3a9bbeb686a6, FB-61833806cb5ad8f2, FB-db6e614e1c0f507e).

## 0.45.15 (2026-12-21)

- Show the Run name alone on W&B for the first Attempt and append `/a2`, `/a3` and so on for independent retries. Keep existing W&B names on resume and when publishing late metrics. Run IDs, groups, metric history and MLflow names are unchanged.

## 0.45.14 (2026-12-21)

- Correct CLI help or output formatting. FB-03ad1871fb6fbbbb.

## 0.45.13 (2026-12-21)

- Accept either DSW interface or an empty route string after checking the configured VPC, switch and security group. Report which fields differ on a mismatch (FB-b43f7def9361ef99, FB-816fc007037d457c, FB-b54eb96d7be7fadd, FB-046dda0648950841).
- Reuse verified PAI images across active projects in the same workspace with identical sealed sources, executor, Dockerfile, base image and worker bootstrap contract. Each project retains its own runtime ID and logs. Use `ml-exp env reconcile` to check a previously prepared environment without starting a new build (FB-cb4e28d6fd09262b).

## 0.45.12 (2026-12-21)

- Queue Slurm delivery durably and show its progress in submit, status and list. A slow worker upload can now outlive the HTTP request. Repeated requests join the same submission. The daemon stages the versioned worker at startup (FB-110536cf91b0c748, FB-95956ff6636ff025).
- Report Slurm backfill when the cluster advertises it. Submission and preflight show the requested time limit and guidance for sizing it. The requested limit is unchanged.

## 0.45.11 (2026-12-21)

- Fix read-side behavior and input checks in transport with regression coverage. FB-8933d3c4dac6202f.

## 0.45.10 (2026-12-21)

- Read requested list columns from the newest journal entries and stop when all values are found. This avoids rebuilding each run's entire history for large pages (FB-b846840a701a5e0c, FB-e3d88f8ce2f9bbb6).
- Recover named metrics when the full journal exceeds the response budget. The response distinguishes validation of selected metrics from validation of the entire history. Unfiltered requests keep their existing limits (FB-db86d39d0c50023b, FB-d8af3f4087ebf83e).
- Show the reported state of an attached local run in listings and state filters, including after completion (FB-5c1ec677d69f2882).

## 0.45.9 (2026-12-21)

- Check Slurm checkpoint backfill scheduling and training completion against TLA+ cases in quality and release CI. All six modeled flows now require Rust test results.
- Replay concurrent and repeated backfills, restart after an upload error, worker receipts arriving in either order, polling exhaustion and late recovery with isolated fixtures. No change to archive policies or the receipt retry limit.

## 0.45.8 (2026-12-21)

- Check submission, W&B publication, Slurm checkpoint cleanup and cross-storage restore decisions against TLA+ cases in quality and release CI. Require isolated fault replays and report affected flows on pull requests.
- The Slurm service shares its retention and receipt checks with the tests. Existing retention periods, archive requirements and client commands are unchanged.

## 0.45.7 (2026-12-20)

- Process explicit Slurm checkpoint backfills independently of live training uploads. Repeated requests still share one queue entry.
- Bound each 16 MiB Slurm checkpoint PUT to 45 seconds on the new gateway worker. A stalled part uses the existing write-once retry and archive verification protocol.

## 0.45.6 (2026-12-20)

- Reject inaccessible --mount-run and --fork-state sources before preparing a new job. An existing unsubmitted request with an invalid mount stops with a reason. Ready runtimes waiting for submission now show AWAITING_SUBMISSION.
- Run ml-exp checkpoints PROJECT/RUN --attempt 1 --archive-final to queue a verified OSS copy of the highest step on a terminal managed Slurm attempt that predates automatic scanning. This uses the original checkpoint glob and leaves local state intact.

## 0.45.5 (2026-12-20)

- Resume the same W&B Run when worker or result archive metrics arrive after it closed. Previously unresolved closed journals stay untouched on upgrade.
- Verify new history by Attempt, sequence and event ID before advancing the W&B cursor. After partial writes and restarts, wait for indexing and retry only the missing rows.

## 0.45.4 (2026-12-19)

- Stop revisiting drained W&B runs that never logged a metric. A late first metric or evaluation can still start publication for a newly skipped run.
- Skip repeated Slurm project scans for idle W&B and MLflow runs. A journal change or provider terminal signal still triggers full publication checks.

## 0.45.3 (2026-12-19)

- Reduce idle CPU use in the W&B and MLflow publishers. They filter finished runs in SQLite and check for new journal entries every two seconds on idle runs. Full checks gradually slow to once every 30 seconds while a run stays quiet. Backlogs remain eligible immediately and send failures keep their retry delays.

## 0.45.2 (2026-12-19)

- Slurm skips worker and metrics reads while a fresh scheduler check confirms a job is still waiting to start. FB-4267080f52c40e4f.
- Slurm now schedules retries from consecutive scheduler failures alone. With the default interval, retry delays are 20, 40 and at most 60 seconds. A successful scheduler query resets the delay.

## 0.45.1 (2026-12-19)

- Report AWAITING_ARCHIVE as soon as Slurm registers a checkpoint without an OSS receipt. The read-only retention view now counts registered and verified generations from the same inventory as the checkpoint list. FB-c105762b2d362561.

## 0.45.0 (2026-12-19)

- New managed Slurm runs with a checkpoint glob and archive=all keep the latest two local generations. Reclaim older weights only after verifying OSS and checking local content. Use --keep-state to disable both cleanup stages.
- After successful training, collection and a 24-hour grace period, reclaim covered state. --auto-purge-state skips the delay. Inspect holds and removals with ml-exp run checkpoints and restore verified copies on a new run with --resume-from.

## 0.44.0 (2026-12-19)

- Enable checkpoint scanning for managed Slurm gateways. Register stable files and verify OSS copies with the existing archive receipts. FB-7056d8e96cc6f1d7.
- Inspect archived checkpoints and sync progress with ml-exp run checkpoints. Slurm keeps local files until explicit cleanup.
