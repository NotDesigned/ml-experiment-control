# Changelog

All notable changes to `ml-exp` / `ml-expd` are documented in this file.
Run `ml-exp update --changelog` (or `ml-exp changelog --since <VER>` / `ml-exp --json update --changelog`) to inspect release notes directly from the CLI.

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

## 0.43.1 (2026-12-19)

- Keep training progress at its measured step in status and list when an older checkpoint finishes evaluation. Raw history retains the evaluation step.
- Human status now respects display rules for evaluation scores. Full results remain available in JSON and with run metrics --overview --details.

## 0.43.0 (2026-12-19)

- Log training, validation and checkpoint scores with log_train, log_val and log_eval. Pass breakdowns as tables. Upgrade workers or export the new SDK with ml-exp sdk.
- Keep selected scalars in ml-exp with publish = false. One rule applies to W&B and MLflow. Raw observations stay queryable.
- Enable an automatically maintained W&B group workspace. Single evaluation scores become curves after the second measured step. Inspect the link with ml-exp run tracking.
- Start with ml-exp init --template llm-training, inspect a Run with ml-exp tracking suggest PROJECT/RUN and queue an existing group with ml-exp workspace sync --group GROUP.

## 0.42.0 (2026-12-19)

- Define metric display groups, priorities and goals in ml-exp.toml. Inspect point counts, latest, best and exact checkpoint values with `ml-exp run metrics RUN --overview`.
- Authorize a separate, bounded evaluator with `submit --periodic-eval`. A verified checkpoint can start an independent job with frozen code and report scores at the original step, including while training continues.
- Use `ml_exp.log_table` for per-checkpoint breakdowns. W&B receives native tables and MLflow managed artifact stores receive JSON. Keep the shared `global_step` axis aligned when evaluations arrive late.

## 0.41.23 (2026-12-19)

- macOS client releases now target Apple Silicon only. Intel Mac builds have been removed from the release workflow, installer and updater. Earlier release assets remain available.

## 0.41.22 (2026-12-19)

- Slurm history can now finish draining metrics when a large working directory yields different size estimates between samples. Jobs without a metrics file can accept post-run evaluation metrics once their worker receipt is confirmed.

## 0.41.21 (2026-12-18)

- Slurm can now stage verified OSS checkpoints on GPFS clusters such as Polaris. The helper reserves a new private destination before moving the sealed files, so an unsupported no-replace rename no longer stops the submission before sbatch.

## 0.41.20 (2026-12-18)

- Slurm executors with worker delivery and object storage now accept `--resume-from RUN:CHECKPOINT` for a verified OSS archive in the same Project. The gateway downloads and verifies the checkpoint before scheduler submission. Training reads its own copy through `RESUME_DIR`. Upgrade the CLI to use the new preflight check. FB-800a95ff2cddc174.

## 0.41.19 (2026-12-18)

- Stop automatic submission when Run creation rejects the configuration before any Run exists. Status, wait and logs now distinguish a failed preparation from an image build and preserve the refusal reason. This includes unsupported cloud checkpoint restores on Slurm. FB-819e93a6438f3cc2, FB-800a95ff2cddc174.
- Use `ml-exp cancel PROJECT/RUN` to stop a pending preparation before it creates a Run. Cancellation disarms automatic submission and leaves shared image builds intact. FB-dc25ae5135a8e352.

## 0.41.18 (2026-12-18)

- Hide unconfirmed submissions from default lists after 24 hours from the original execution claim. Use `ml-exp ps --state unconfirmed`, `--all` or the individual run status to investigate. Expiration changes visibility only and never permits another submission.
- When Slurm accounting omits Comment, the helper can verify a terminal job from the exact sbatch invocation in the same accounting row. This read-only fallback requires an existing submission receipt and cannot authorize cancellation.

## 0.41.17 (2026-12-18)

- Give each Slurm training attempt its own mounted_runs directory when using shared source. Validate mount identity and storage scope, and keep exec and attach-eval source delivery isolated. FB-e832488fa8092a1d, FB-b5221a1ffdc33076.
- Distinguish preparation, unconfirmed execution and reconciliation in status. Show confirmed Slurm delivery failure categories without printing gateway output. FB-694aa40285fd5e23, FB-1ac2713812a31949.
- Include unconfirmed Slurm submissions in active views without counting requested GPUs as allocated. Report confirmation wait separately and flag missing preparation records when an exact claim can be identified. FB-9fa62773982a537c.
- Explain why logs are unavailable while a run is preparing its image and has no attempt. FB-39ef9dcda8cda55b.
- Report the last recorded collector state while results remain unpublished. Accept unfinished cloud outputs only after verifying terminal job, synchronization and checkpoint evidence. Training success still requires its own receipt. FB-4b0ecae34fd9d76e.
- Show the last automatic Slurm collection outcome and a targeted recovery command for verified training with unpublished results. FB-95b7ac70b86b02b4.

## 0.41.16 (2026-12-18)

- Look up exec projects in the project catalog and propagate catalog failures. Check the supported client version before submission and show actionable upgrade guidance. FB-9e496d116c634ce1, FB-1ada760edd495ff1.
- Show why an agent cannot claim work, align the displayed queue with claim order and surface startup failure details. FB-a8a6221a87bf7691, FB-1d7b18d58dea0be1.
- Reject unsupported checkpoint globs on Slurm before submission. Register checkpoints explicitly. Existing submitted jobs remain accessible. FB-7056d8e96cc6f1d7.
- Report verified archive receipt bytes per attempt in storage and mark uncertain totals as unknown. FB-948b988366b8a858.
- When execution returns SUBMISSION_OPERATION_UNCERTAIN, allow up to three delayed reads of the original submission while delivery or execution is pending. Check identity and revision on every read and never replay the execute request. FB-60d0f509a7132721.

## 0.41.15 (2026-12-18)

- Slurm attach-eval now delivers the authorized source snapshot, mounts the selected completed attempt, and collects fresh results from an isolated output directory. Evaluation scratch space uses the configured run filesystem. FB-6834770d399775ca.
- Validate the expanded Slurm torchrun command before upload and admission. Report reserved environment keys without printing their values. FB-00bd27d5b0588289.
- On an uncertain execution or reconciliation response, check the original submission, attempt and ledger revision. Never replay execution. Stop the batch if the outcome cannot be confirmed and retain the submission ID and HTTP diagnostics. FB-683d36a4ab749d97, FB-efe9b5ab55483417, FB-10216d92a637fce8.

## 0.41.14 (2026-12-18)

- Fix read-side behavior and input checks in transport with regression coverage. FB-031aeb1f27622a13, FB-9a24f2782ae83ece.

## 0.41.13 (2026-12-18)

- Fix read-side behavior and input checks in capacity with regression coverage. FB-4d458d0c9e4c2bed.

## 0.41.12 (2026-12-18)

- Fix read-side behavior and input checks in listing with regression coverage. FB-b846840a701a5e0c.

## 0.41.11 (2026-12-18)

- Fix read-side behavior and input checks in wait with regression coverage. FB-283d4870bdf02e25.

## 0.41.10 (2026-12-18)

- Give Slurm dataset uploads enough time to deliver the worker on first use and stream a full 16 MiB part over a slow gateway. Align worker, SSH and CLI deadlines without changing asset IDs or replaying writes. FB-1f5971357cae23e0, FB-a5c9b5d674170386.

## 0.41.9 (2026-12-18)

- Enable managed uploads and `--data` on ht-run executors with a configured data helper. Update the CLI and read the named path from `DATASETS_JSON`. The worker verifies sealed files and content hashes before launch. Host file permissions do not isolate same-user processes like a container bind. Arbitrary `--shared-data` paths remain unsupported. FB-1f5971357cae23e0.
- Check upload support before packing. Distinguish disabled uploads and missing assets from uncertain transfers. Reconcile lost Slurm begin and part replies against the exact remote asset without replaying writes. FB-a5c9b5d674170386, FB-d84cb9be0d1261e1.

## 0.41.8 (2026-12-18)

- Hide idle offline agent pools in default backend and agent listings. Online agents, autoscaling standby pools and offline pools with outstanding jobs stay visible. Use --all for the full inventory. Operators can also hide specific executors from these lists without disabling them.

## 0.41.7 (2026-12-17)

- Attach evaluation metrics to the exact ended Slurm attempt with `attach-eval --metrics-file`. Repeating a file reuses the accepted batch. FB-16a4468c4b71b332, FB-40ac662e9ccbd066.
- Reserve `$OUTPUT_DIR/metrics.jsonl` for the SDK. Submission help and status diagnostics now explain how to spot a conflicting export and suggest a separate history file. FB-1888f31157c86533.
- Resume an ended Slurm run with updated code or overrides on the original executor and runtime. Check the parent submission and keep the selected checkpoint's owning attempt separate from the current state directory. Update the CLI for parent validation and GPU-hour estimates. FB-09672f161da47e9c, FB-13acf2c159a194f0.

## 0.41.6 (2026-12-17)

- Speed up cold list queries. Skip unrelated executor and group observations before reading receipts and reuse each Slurm row's committed action for scheduler and worker checks. FB-b846840a701a5e0c.

## 0.41.5 (2026-12-17)

- Cloud runs with scheduler success and no verified training receipt now report `UNVERIFIED`. Update the CLI to see the training verdict in status and wait. FB-9b262545392ef391.
- For uncertain submissions, show the reconcile command only when a matching action requires reconciliation. FB-30a7456797e9740d.
- Reduce list read work by reusing manifest creation times and limiting the default live step and throughput lookup to the last 16 metric batches (512 KiB). Older samples can be omitted. Explicit metric selection still uses history. FB-b846840a701a5e0c.
- Generic exec failures now report EXEC_ERROR in feedback while preserving specific diagnostics. FB-b83e98280e45d200.

## 0.41.4 (2026-12-17)

- Fix quoting in the Slurm exec launcher so Python can parse the command before execution. FB-8ec3ddb3d52cd180, FB-f2477c1e6eec9981.

## 0.41.3 (2026-12-16)

- Slurm now checks the worker on the next observer turn after scheduler success. Status, lists and wait report `FINALIZING` until a verified training receipt arrives. Five unsuccessful post-completion worker checks yield `UNVERIFIED` and a failed wait. Use `run_state` for the training verdict when present. `scheduler.state` remains scheduler evidence and publication is separate. Update the CLI for single-run status and wait. FB-ff3d5f090916123b, FB-b2dcdedde86167b1, FB-0cf031e02ae1996a, FB-a1f187fe5e425702.
- Completed Slurm jobs use scheduler elapsed time, excluding receipt synchronization delays. FB-42917f3b68474121.

## 0.41.2 (2026-12-16)

- Automatic CLI feedback now records `RESULTS_ERROR` when `ml-exp results` encounters a shared submit error, such as an invalid archive path. Submit diagnostics and command exit codes are unchanged. FB-9d85688133fa7cfa (#271).

## 0.41.1 (2026-12-16)

- The server now keeps redacted startup errors after PREPARED, including checkpoint restore failures. STARTED and FINISHED suppress these reports. Earlier discarded reports cannot be recovered. FB-a8a6221a87bf7691.
- Agents running 0.41.1 wait for active jobs to finish before downloading an upgrade, keep heartbeats active during download, and retry failed transfers. For the first upgrade from older agents, use `ml-exp-worker-rs update --graceful` on the agent host.

## 0.41.0 (2026-12-16)

- Resolve Slurm results by Run across clients. Use `ml-exp results PROJECT/RUN --attempt attempt-001 --list` to select a specific submission. Full logs reuse complete snapshots or verify both streams in one archive pass. Collection retries are independent of metric history. SSH transport uses compression and reports incomplete control frames separately. FB-1964576656943691, FB-7cfb86c0f38d275f, FB-58e7ea0cc37753cf.
- Check reserved environment keys, read-only mount support on ht-run and cross-executor restore before creating a Run. FB-071b55208d2690c6, FB-3fb451eca984c183, FB-800a95ff2cddc174.
- Finish the first SDK writer before using `ml_exp.init(append=True)` in a second process of the same Attempt. Upgrade agents to 0.41.0 for this feature. Agents before 0.39.0 cannot claim training jobs. FB-8ddfd896f2c859da.
- A graceful daemon restart stops new agent claims and suspends heartbeat expiry while HTTP is offline. Sessions get a fresh lease window on startup. FB-288f655f466ac318.
- Status flags missing training receipts and shows terminal agent reasons. Agent queue time uses the attempt enqueue and claim times. Earlier attempts without a recorded claim omit that duration. FB-1d7b18d58dea0be1, FB-9b262545392ef391.
- Known server upgrades bypass the daily session check cache. Pinned clients receive a reminder. Feedback separates wait outcomes, submission validation and recovered HTTP errors, with counts by version and executor. FB-a7bf9bec3fb235fb, FB-44b0a7c22fd80c30, FB-0a49f448e843b8eb, FB-1ada760edd495ff1.
