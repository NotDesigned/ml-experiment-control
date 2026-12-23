# Changelog

All notable changes to `ml-exp` / `ml-expd` are documented in this file.
Run `ml-exp update --changelog` (or `ml-exp changelog --since <VER>` / `ml-exp --json update --changelog`) to inspect release notes directly from the CLI.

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

## 0.40.0 (2026-12-16)

- Source revisions now share immutable files by SHA-256 and executable mode. The original directory structure, source IDs, receipts and worker downloads are unchanged. No client upgrade is required for deduplication.
- Operators can audit, migrate and verify historical snapshots with `ml-expd-rs migrate-sources`. Old layouts are retained until explicitly pruned. See the source storage section of the operator guide.

## 0.39.0 (2026-12-16)

- Breaking change for new training runs and local attachments. Upgrade clients and workers, then use the bundled Python module with `import ml_exp`, `ml_exp.init()`, `ml_exp.log({"train/loss": loss}, step=global_step)` and `ml_exp.finish()`. The worker injects it automatically. Export it locally with `ml-exp sdk > ml_exp.py`. Retire manual METRICS_PATH writers and wide JSON. Existing runs retain their frozen ingestion protocol.
- `ml-exp status` reports accepted journal observations, invalid inputs, receipt time, and independent W&B and MLflow cursors and errors. W&B curves share global_step across restarts. Pass the actual restored step to log().
- Source packing excludes training logs, metric streams and downloaded result trees by default. Old clients uploading complete result bundles must upgrade and repack.

## 0.38.0 (2026-12-16)

- Slurm capacity views now separate standard and preemptible GPU allocations and show the SSH user's GPU usage against the configured QoS limit when available. Free GPUs and immediate slots still exclude all occupied GPUs.
- Multi-executor capacity tables now read Slurm GPU totals from the node snapshot.

## 0.37.0 (2026-12-16)

- Run `ml-exp session-start` at the beginning of an agent session to install verified updates and show release notes. Routine commands no longer self-update. Set `ML_EXPD_PIN_VERSION=1` to keep the installed version.
- Send feedback with `ml-exp feedback "description" --kind bug --run PROJECT/RUN` and review grouped reports with `ml-exp feedback --list`. The client automatically reports structured failures to compatible servers. Set `ML_EXPD_FEEDBACK=0` to disable automatic reports.
- `ml-exp backend --refresh` now waits up to 30 seconds by default. Slurm counts remaining capacity on nodes with confirmed partial CPU-only reservations.
- `ml-exp purge RUN --dry-run` now rejects explicit names before making any changes, including when combined with `--unpin`. Batch previews remain available.

## 0.36.0 (2026-12-16)

- Slurm profiles can choose the step launcher (`apptainer` or `ht-run`) separately from the GPU request syntax (`typed-gres` or `gpus-per-node`). Existing profiles retain their previous defaults.
- Host steps use delivered workers and code, per-attempt shared scratch and the scheduler's CUDA allocation. The client selects an operator-provided default runtime on prebuilt-only executors.

## 0.35.0 (2026-12-14)

- **Fixed `PURGE_PENDING(#0)` & `SYNC_IN_PROGRESS` storage reclamation deadlocks + transient `.restore`/`cache` pruning**:
  - **Fixed `SYNC_IN_PROGRESS` deadlock**: Fixed a double-`.json` filename lookup in `sync_job_active` (`sync-effects/<slot>.json.json`) that prevented `SYNC_LEASE_STALE_SECONDS` from expiring stale CPU sync leases, fixed `cloud-launch --sync` exiting non-zero when syncing a `FAILED`/`CANCELLED`/`PREEMPTED` Attempt (or a never-booted Attempt without `attempt_root`), bumped unfinished auto-sync recovery to `v2`, and updated `ml-exp purge --force` (`PurgeMode::Discard`) to actively reconcile & stop in-flight CPU sync jobs on ended Attempts rather than returning `BLOCKED (SYNC_IN_PROGRESS)`.
  - **Fixed zombie `.mounted-by.json` permanent `keep_state` pins & `PENDING(#0)` classification**: Downstream mounts (`--mount-run`, `attach-eval`, `exec --mount-run`, `--fork-state`) now block purging (`MOUNTED_BY_ACTIVE_RUN`, enforced across all modes including `--force`) **only while at least one consumer Run is non-terminal**, instead of permanently flipping `keep_state = true` forever after consumers finish. Unsubmitted retention-delay records (`submitted_at: null`) are now classified as `LIVE` (`LIVE(wait)` in `ml-exp purge --usage`) rather than `PURGE_PENDING(#0)`, and Agent executors execute `storage-maintain` via 0-GPU `exec` (or auto-complete offline ephemeral sessions) without getting stuck in `PENDING(#0)`.
  - **Batch unpin & pinned reclamation (`--unpin`, `--include-pinned`)**: Added `ml-exp purge --unpin` and `--include-pinned` to batch-clear or override explicit `keep_state` pins while strictly protecting active downstream mounts (`active_dependents`).
  - **Automatic `state/.restore` & `state/cache` cleanup**: Worker teardown now unseals and removes `state/.restore`, `state/cache`, and `state/.cache` once an Attempt reaches `Phase::Finished` (and skips `cache`/`.cache` during `seed_resume_state` copies), eliminating multi-GB staging and Triton/Inductor cache duplication across ended Runs.

## 0.34.2 (2026-12-14)

- **Actionable `HTTP 409 RUN_ALREADY_EXISTS` diagnostics & `--preflight` Run-ID collision check + `ml-exp.toml` `drain_grace` auto-clamping**:
  - Submitting a new or modified configuration under an already-existing Run name now returns `HTTP 409 RUN_ALREADY_EXISTS` with clear remediation (`choose a new Run name e.g. <run>-v2 or use ml-exp resume <run> --update-code`) instead of the generic `CLOUD_EVIDENCE_UNAVAILABLE`, and `ml-exp submit --preflight` proactively warns when `<RUN>` already exists in the Project.
  - Top-level `drain_grace` in `ml-exp.toml` is now automatically omitted (with a notice) when a short smoke/diagnostic submission passes `--time <= drain_grace` without explicit `--drain-grace`.
  - Quieted periodic `automatic state purge ... deferred: CLOUD_CONFIGURATION_INVALID` daemon logs on Agent executors (which manage local workspace GC directly).

## 0.34.1 (2026-12-14)

- **Fixed `ml-exp resume / rescale / retry --update-code` (and `exec` / `attach-eval --with-code`) source receipt parsing**:
  - Fixed `sources::ensure_published_directory` reading top-level `source_id` (instead of nested `source.source_id`) from `/api/source-imports/archive` and `/api/projects/{project}/source-imports/{sha256}` receipts, resolving the `API response failed size, format or identity validation` error on `--update-code` and `--with-code` and enabling instant `0 B` archive-hash deduplication.

## 0.34.0 (2026-12-14)

- **Continuous W&B curves across `resume`, `rescale`, and `submit --fork-state` + standard `step` X-axis + transition markers**:
  - `ml-exp resume`, `ml-exp rescale`, and same-project `ml-exp submit --fork-state <PARENT>` now automatically inherit `<PARENT>`'s `wandb_run_id` (`resume="allow"`) to write one unbroken multi-segment training curve, record transition metadata (`ml_expd/last_transition` & `ml_expd/transition`, e.g. `continued from <parent> (2->4 GPU, code=534919c, train.micro_batch_size=16)`), publish top-level `step` and `global_step` keys alongside `ml_expd/axes/<metric>/step` (`define_metric`), and support `--new-wandb-run` to explicitly fork a new W&B Run.
- **Tiered W&B mirroring (`wandb_mirror = "off" | "on_metric" | "always"`)**:
  - Added `wandb_mirror` (`"on_metric"` default on `ml-exp submit`, plus `[profiles.<name>]` `wandb_mirror` & `wandb_project` overrides and `--wandb-mirror`) so 1-second failed jobs, zero-metric diagnostics, and local ablation profiles never create empty W&B Run shells (`SKIPPED_NO_METRICS`).
- **Hot code updates & hyperparameter overrides on `resume` / `rescale` (`--update-code`, `-o KEY=VAL`, `--env`, `-- <CMD>`)**:
  - Added `--update-code` (alias for `--reupload-code`, honoring `.mlexpignore` and `exclude`), repeatable `-o / --override KEY=VALUE` (updating or appending `--key val`, `--key=val`, or Hydra/OmegaConf `dot.key=val` tokens in-place), `--env KEY=VALUE`, and `-- <CMD...>` to `ml-exp resume`, `ml-exp rescale`, and `ml-exp retry` while preserving `state/` and the continuous W&B curve.
- **Fixed `--min-gpus` elastic step-down (`HTTP 409` under dynamic `--allocation auto`) & added whole-node `--target-gpus` / `--auto-upscale`**:
  - Fixed `CLOUD_EVIDENCE_INVALID` (`HTTP 409`) during `--min-gpus` fallback and `retry` when live `--allocation auto` quota fluctuated between preparation and execution.
  - Added `--target-gpus <N>` and `--auto-upscale` (`ml-exp.toml`, `submit`, `resume`, `rescale`): when a running Run (`gpus < target_gpus`) lands a fresh checkpoint and a contiguous single-node GPU slot (`max_single_node_free_gpus >= target_gpus`) opens within quota, the observer cleanly stops and dispatches an upgraded `target_gpus` continuation Run inheriting `state/` and W&B.
- **Path-accurate `errno=28` (`ENOSPC` / `EDQUOT`) startup diagnostics, fault-tolerant batch `purge`, and reliable `ml-exp exec` output streaming**:
  - Enriched worker `Startup` errors on `errno=28`/`122` with exact target path, `statvfs` free GiB, free inodes, and `DIRECTORY_OR_USER_QUOTA_EXCEEDED` vs `INODE_EXHAUSTED` vs `FILESYSTEM_FULL` classification.
  - Made batch `ml-exp purge --failed --force` and multi-run `ml-exp purge` fault-tolerant so an `HTTP 409` on one Run logs `SKIPPED` and completes the rest of the batch.
  - Added direct HMAC-authenticated `/exec-output` streaming from `ml-exp exec` pods so fast commands (`df -h`, quick probes) never return empty `"logs": []` when PAI DLC tears down short-lived pods immediately after exit.
- **Per-metric `ml-exp compare` completeness & `ml-exp logs --grep --all` full-log search**:
  - Replaced flat strided metric downsampling (which could parity-alias interleaved `[val/loss, val/bpb]` rows and drop one metric over mid-training windows) with water-filling per-metric downsampling and raised `compare` default `max_points` to `10,000` (scaled by key count).
  - Added `--all` (`-a`) to `ml-exp logs` to scan complete verified result archives (`stdout.log`/`stderr.log`) or stitched byte-0 startup head + provider pod logs + 10,000-line live tail without truncating `--grep` matches.

## 0.33.0 (2026-12-13)

- **Streamlined 17-command grouped CLI (`ml-exp --help`) with 100% backwards compatibility**:
  - Reorganized top-level `ml-exp --help` / `-h` / `help` from 29 flat ungrouped subcommands into **17 focused commands across 4 workflow groups** (`Execute & Evaluate`, `Observe & Compare`, `Lifecycle & Artifacts`, `Compute, Data & Setup`), while keeping every legacy verb (`ps`, `show`, `checkpoints`, `metrics`, `cat`, `state`, `pause`, `storage`, `retry`, `rescale`, `reconcile`, `env`, `changelog`) 100% functional and listed in `ml-exp --help-all`.
- **State-aware `ml-exp resume <RUN>` (unifies `resume`, `retry`, `rescale`, and `reconcile`)**:
  - Upgraded `ml-exp resume <RUN>` with the full continuation flag set (`--checkpoint`, `--executor`, `--runtime`, `--gpus`, `--cpus`, `--memory`, `--time`, `--allocation`, `--priority`, `--min-gpus`, `--queue-timeout`, `--retry-on-preempt`, `--max-continuations`, `--drain-grace`, `--stall-timeout`, `--reupload-code`, `--new-run`, `--rescale`, `--reconcile`).
  - Passing shape/resource overrides (`--gpus`, `--time`, `--allocation`, `--executor`, etc.) on an **active** Run automatically performs a graceful live rescale (cancel + wait + continue inheriting `state/`), while an **ended or paused** Run continues or retries immediately.
- **Unified artifact inspection on `ml-exp results <RUN>` (absorbs `cat` & `state`)**:
  - Added `--cat <PATH>` (alias `--file`, plus `-o <FILE>`, `--max-bytes`, `--no-limit`) and `-l` on `--list` to `ml-exp results <RUN>`, and allowed `--collect` to combine with `--list`, `--cat`, `--glob`, or `--output` (automatically waiting for 0-GPU collection on uncollected or `CANCELLED` Runs).
- **Consolidated lifecycle, storage, observation, and release-note flags**:
  - `ml-exp cancel <RUN>... --pause` (alias `--keep-state`) pins `state/` and waits for a clean stop so `<RUN>` can be resumed later.
  - `ml-exp purge --usage` (aliases `--ls`, `--list`, `--storage`, plus `-A` / `--all`) inspects backend `state/` inventory without deleting anything.
  - `ml-exp status <RUN> --checkpoints` lists or inspects registered checkpoints alongside `--spec`; promoted `ml-exp compare` as primary command name (with `metrics` as visible alias) and added short `ml-exp eval` alias on `attach-eval`; added `ml-exp update --changelog` (`--whatsnew` / `--since`).

## 0.32.0 (2026-12-13)

- **Resilient `ml-exp wait` & `status --watch` transient gateway backoff + `ml-exp compare --at-steps`**:
  - `ml-exp wait` and `ml-exp status --watch` now ride through transient `HTTP 502 / 503 / 504`, `429`, `408`, and reverse-proxy/transport blips with exponential backoff (~105s resilience window) and clear `[wait] transient API error ... retrying` / `API connection recovered` notices instead of aborting long multi-hour waits.
  - Added `--at-steps <S1,S2,...>` (aliases `--steps`, `--at-step`) to `ml-exp compare` (`metrics`), automatically expanding `max_points` to preserve early milestones on 10k+ step runs, annotating nearest-step observations (`(@step)`) when evaluation intervals differ slightly, prioritizing `val/*` & `eval/*` curves in multi-run comparisons, and emitting a structured JSON alignment matrix under `--json`.
- **Smart disambiguating `RUN` truncation & `--wide` / `--no-truncate` (`ml-exp list`, `ps`, `status`)**:
  - Added `--wide` (alias `--no-truncate`) to `ml-exp list` (`ls`), `ml-exp ps`, and multi-run `ml-exp status`.
  - Replaced naive tail truncation on `RUN` columns with `smart_truncate_ids`, preserving campaign prefix, diverging middle variant tokens across sibling rows, and trailing size/seed suffixes (e.g. `recon-v2-vec…dec-sharp-125m-2p5b-s2` vs `recon-v2-vec…dec-sharew-125m-2p5b-s0`) with guaranteed zero row-label collisions.
- **One-command post-hoc in-place re-evaluation (`ml-exp attach-eval <RUN> -- <CMD...>`)**:
  - Added `ml-exp attach-eval <RUN> [--gpus 1] [--with-code] [--checkpoint <HINT>] [--metrics-file <JSON/JSONL>] -- <CMD...>` (alias `re-eval`), mounting `<RUN>`'s read-only `state/` & auto-discovered `$CHECKPOINT_PATH` on `<RUN>`'s executor (supporting 0-GPU and GPU evaluations on PAI and Agent hosts without creating a separate Run in `ml-exp list`) and appending `eval/*` scalar metrics directly back onto `<RUN>`'s Attempt.
  - Extended `/api/attempts/{project}/{identity}/metrics`, `ml-exp list --cols`, `ml-exp status <RUN>` (`Eval:` summary & `eval_metrics`), and `ml-exp compare` to surface post-hoc derived evaluation metrics seamlessly alongside training metrics.
- **Selective `ml-exp results --glob` & `ml-exp.toml` executor filtering (`ignore_executors`, `active_executors`, `backend_timeout`)**:
  - Added repeatable `--glob <PATTERN>` (e.g. `ml-exp results <RUN> --glob '*eval_results.json'`) and `--list` (`--ls`) to `ml-exp results`, streaming and verifying only matching files without unpacking full result bundles.
  - Added `ignore_executors = ["wyd-*"]`, `active_executors = [...]`, and `backend_timeout = "3s"` in `ml-exp.toml` (plus `ml-exp backend --all` and short default per-backend timeouts) so unreachable clusters never stall or clutter `ml-exp backend`.
- **Unified positional `<RUN>` syntax across single-run subcommands**:
  - Added top-level `ml-exp checkpoints <RUN>` and unified positional `<RUN>` (`RUN` or `PROJECT/RUN`) + automatic `ml-exp.toml` `project` inheritance across `ml-exp run checkpoints <RUN>`, `diagnose`, `tracking`, `preparation`, `purge-state`, `append-derived`, and `rebuild-wandb`, plus `--data-asset` alias and clearer `--data` vs `--shared-data` guidance.

## 0.31.0 (2026-12-11)

- **Zero-downtime Worker self-upgrade (`ml-exp agent upgrade` & `ml-exp-worker-rs update --graceful`)**:
  - Added `POST /api/agents/{executor}/upgrade` and `ml-exp agent upgrade <executor>...` to remotely trigger a graceful worker binary upgrade on online Agent sessions, plus local `ml-exp-worker-rs update [--graceful]` (auto-discovering `--server`, `--token-file`, and target binary from installed `ml-exp-agent-*.service` units).
  - Running `ml-exp-worker-rs agent` daemons automatically drain new claims, download and verify `GET /api/agent/v1/worker-binary` (`x-ml-exp-worker-sha256`), atomically swap the binary on disk, wait for active child jobs to finish undisturbed, and `execv()` in-place into the new binary.
- **Configurable checkpoint object-store upload policy (`checkpoint_archive = "off" | "final" | "all"`) & persistent Agent disk GC**:
  - Added `--checkpoint-archive <all|final|off>` and `checkpoint_archive = "off" | "final" | "all"` in `ml-exp.toml` / `[profiles.<name>]` so fast local workstation ablations can skip mid-training or all OSS/S3 uploads while still scanning and registering checkpoints locally.
  - Added `--max-work-gb` and `--gc-older-than` (e.g. `48h`, `7d`) to `ml-exp-worker-rs agent` and `install-systemd` for automatic LRU pruning of completed attempts on persistent hosts while preserving active attempts and `.code-cache/`.
- **Real-time free-VRAM guard (`--min-free-vram-gb`) & pre-spawn NVML TOCTOU requeue**:
  - Added `--min-free-vram-gb <GiB>` to `ml-exp-worker-rs agent` & `install-systemd` and re-verified assigned GPUs immediately before spawning `cloud-launch`, losslessly returning jobs to `QUEUED` (`AgentJobState::Requeued`) if an external baremetal script occupied VRAM during the long-poll claim window.
- **`.mlexpignore`, `ml-exp.toml` `exclude = [...]`, and large code bundle warnings**:
  - Source packing now honors `.mlexpignore` (with negation `!`, directory `/`, and glob rules), `exclude = [...]` in `ml-exp.toml`, and CLI `--exclude`, and emits a top-3 largest directories hint whenever an unpacked bundle exceeds `5 MiB`.
- **`ml-exp show <RUN>` (`describe` / `status --spec`) & pinned `logs --head` buffer**:
  - Added `ml-exp show <RUN>` (alias `describe`, plus `ml-exp status <RUN> --spec`) outputting frozen submission resources, source/runtime hashes, datasets, overrides, and a copy-pasteable `ml-exp submit` reproduction command.
  - Pinned byte-0 `stdout_head` / `stderr_head` buffers on the server across rolling worker observations and local truncated log files so `ml-exp logs <RUN> --head` always returns the true startup lines even on multi-hour runs.
- **`ml-exp exec --with-code` & `ml-exp backend --timeout`**:
  - Added `--with-code [<DIR>]` to `ml-exp exec` (reusing content-addressed `source.<hash>` uploads and `.code-cache/` on PAI and Agent hosts with `SOURCE_DIR` & `PYTHONPATH` preconfigured), plus `--timeout <DURATION>` on `ml-exp backend` and fast server-side short-circuiting for offline SSH gateways.

## 0.30.0 (2026-12-11)

- **Multi-cloud object storage (`AlibabaOss` + AWS SigV4 `S3Compatible` for AWS S3, Cloudflare R2, MinIO)**:
  - `ml_exp_server::objects::Store` now abstracts object storage providers behind `ObjectProvider::Oss` (default, preserving zero-copy Alibaba OSS `x-oss-hash-crc64ecma` and `x-oss-forbid-overwrite` invariants) and `ObjectProvider::S3` (pure-Rust AWS SigV4 presigned URLs supporting virtual-hosted and `path_style` endpoints, custom `region` / `prefix`, and zero-copy `HEAD` CRC-64 verification via `x-amz-meta-crc64ecma`).
  - Generalized presigned URL & upload header validation across `ml-exp-core`, `ml-exp-worker` (`cloud_checkpoints`, `cloud_artifacts`, `data_import`), and `ml-exp-client` (`datasets`, `transport`), removing `.aliyuncs.com` hardcoding while keeping strict HTTPS/443 and signature-structure validation.
- **First-class RunPod (`ml-exp agent runpod`) and Modal Serverless (`ml-exp agent modal`) GPU Cloud provisioners**:
  - Added `ml-exp agent runpod {quote, usage, ls, up, down, autoscale}`: pure-Rust RunPod GraphQL integration supporting live GPU marketplace stock & On-Demand vs Spot pricing (`quote`), USD balance & burn-rate telemetry (`usage`), On-Demand and `--spot` interruptible multi-GPU Pod deployment (`up`), and queue-driven autoscaling with automatic `podTerminate` teardown on idle/completion.
  - Added `ml-exp agent modal {ls, up, down, autoscale}`: zero-code-intrusion Serverless GPU container provisioning (`T4`, `L4`, `A10G`, `L40S`, `A100`, `A100-80GB`, `H100`, `H200`, `B200`), optional persistent `modal.Volume` cache mounts, per-second billing, and queue-driven autoscaling.
- **Universal scheduling tier aliases & backend-neutral CLI UX**:
  - `--allocation` and `ml-exp.toml` `allocation` now accept universal tier names (`dedicated` / `on-demand`, `spot` / `preemptible`, `spot-only`, `auto`) alongside Alibaba PAI names (`guaranteed`, `allow_idle`, `idle_only`), and CLI help/backend storage labels use backend-neutral terminology (`Shared Storage` / `Workspace` instead of `CPFS`).
  - Extended `ProvisionerHeartbeatRequest`, `ml-exp backend`, and `ml-exp agent ls` to display USD account balance (`$`) and hourly pricing (`$/hr`) alongside Colab Compute Units (`CU`).

## 0.29.2 (2026-12-11)

- **Preserve prebuilt Agent Run compatibility across `builds.worker_sha256` (`/api/agent/v1/worker-binary`) upgrades**:
  - `Service::documents` and `Service::current_execution` in `authority.rs` now bind an existing prebuilt Agent Run's frozen `native_cloud.worker_sha256` (and `default` flag) onto dynamically resolved prebuilt `Runtime` values, allowing `builds.worker_sha256` (served by `GET /api/agent/v1/worker-binary`) to upgrade cleanly without invalidating active or historical Agent Runs.
- **Fix Agent `session expired on server; re-registering` loop, persist `sessions.json` across `ml-expd` restarts, and reconcile orphaned jobs**:
  - `ml-exp-worker-rs agent` now re-registers immediately on `need_reregister` even while child `cloud-launch` jobs are running, carrying `active_leases` so `ml-expd` seamlessly rebinds active jobs onto the new `session_id`, and waiter threads report terminal states using the latest `session_id`.
  - `AgentBroker` now persists `sessions.json` across `ml-expd` restarts, accepts terminal/running `/api/agent/v1/jobs/<id>/state` reports authenticated by valid `(token, lease_id)` even if `session_id` rotated or expired, and reconciles expired/orphaned jobs against their sealed `.exchange.json` worker receipts (`Succeeded` / `Failed` / `Timeout` / `Cancelled`) before falling back to `Preempted`.
- **Detached background OSS checkpoint archiving on persistent Agent hosts + 4-way parallel part upload**:
  - On persistent Agent hosts (`--agent-mode` with `ephemeral = false`), `cloud-launch` now finishes `scan_final`, `cloud_exchange::drain`, and lightweight result upload synchronously, then hands off multi-GB OSS checkpoint uploads to a detached serialized background process (`--archive-checkpoints-only`, logged to `<attempt_root>/checkpoint-archive.log`) so the GPU slot and terminal `SUCCEEDED` state release immediately instead of blocking teardown for 15–20 minutes over residential uplinks.
  - `cloud_checkpoints::upload` now uploads up to 4 presigned OSS parts concurrently per batch with periodic `ML_EXPD_CHECKPOINT_ARCHIVE=PROGRESS` logs while preserving deterministic sequential CRC-64, SHA256, and rate-pacing invariants.

## 0.29.1 (2026-12-11)

- **Fix `ml-exp wait --any --until terminal` not returning immediately when a watched Run enters `FAILED` (or `CANCELLED` / `PREEMPTED` / `TIMEOUT`)**:
  - Fixed a bug in `ml_exp_client::wait` where `WaitUntil::Terminal` mapped `FAILED` to `RunOutcome::FailedEarly` while `--any` gated `done_fail` on `all_done` (requiring every watched Run to terminate before waking up, causing multi-run `wait --any --until terminal` to block until `--timeout` whenever long training runs were still `RUNNING`).
  - `WaitUntil::Terminal` with `--any` now returns immediately as soon as any watched Run reaches any terminal state (printing tail logs / launch diagnostics and exiting non-zero on failure), observes image-build preparation failures instead of staying at `NOT_SUBMITTED`, and marks still-running sibling Runs as `PENDING` instead of `TIMEOUT` on early exit.

## 0.29.0 (2026-12-11)

- **Preserve Agent/host `--runtime` `$VIRTUAL_ENV/bin` & `$CONDA_PREFIX/bin` on `PATH` when `ml-exp.toml` sets `path_prepend`**:
  - Fixed a bug where top-level `path_prepend = ["/opt/venv/bin"]` in `ml-exp.toml` synthesized a container `PATH` (`<path_prepend>:/usr/local/sbin:...`) into `request.env` before executor resolution, causing `enable_host_runtime_env()` on Agent executors to drop `"PATH"` from `runtime_environment` while keeping `"VIRTUAL_ENV"` (resulting in `SPAWN: NOT_FOUND` when invoking `python`).
  - Prebuilt host/Agent runtimes now forward `ML_EXP_PATH_PREPEND` without clobbering host `PATH`, `runtime_env_overlay` always moves the selected runtime's `bin/` to the front of `PATH`, and the worker guarantees `$VIRTUAL_ENV/bin` / `$CONDA_PREFIX/bin` take precedence at the front of `PATH`.
- **Surface `SPAWN` / process launch diagnostics in `ml-exp status` and `ml-exp logs`**:
  - `ml_exp_core::managed::evidence::training` and `read_model::projection` now classify receipts with `launch_error` (such as `{"stage": "SPAWN", "code": "NOT_FOUND"}`) as `FAILED` (including retroactively for historical runs) and attach `launch_error` + `launch_command` to collection and `/logs` projections.
  - `ml-exp status` now displays `Reason: SPAWN: NOT_FOUND (executable '<cmd>' not found in PATH)` even when empty output artifacts were published, and `ml-exp logs` explains empty 0-line stdout/stderr when the process failed before starting.
- **Mount `--shared-data <name>` into `DATASETS_JSON`, `SHARED_DATASETS_JSON`, `ML_EXP_SHARED_<ALIAS>`, and `./data/<name>` workspace symlinks**:
  - `ml-exp submit --shared-data <name>` (and `ml-exp.toml` `shared_datasets`) now freezes verified `shared_datasets` bindings on Cloud, Agent, and Slurm Runs, merges them into `DATASETS_JSON` alongside `--data`, creates `./data/<name>` workspace symlinks on Cloud/Agent jobs, bind-mounts `:ro` into Apptainer on Slurm, and checks that target Agent sessions run `ml-exp-worker-rs >= 0.29.0`.

## 0.28.3 (2026-12-10)

- **Disambiguate `Code` vs `Dockerfile context` upload logs on `ml-exp submit`**:
  - Fixed a misleading CLI progress message where `publish()` hardcoded the `"Code: reused existing ... (0 B uploaded)"` prefix for both the project code archive and the `Dockerfile` build-context archive (`Dockerfile` + `requirements.txt`), and omitted a post-upload confirmation line when new code was uploaded — making a modified-code submission with an unchanged `Dockerfile` print `"uploading code"` followed by `"Code: reused existing source.<dockerfile_ctx> (0 B uploaded)"`.
  - `ml-exp submit` now logs each archive under its exact role and confirms newly uploaded archives explicitly (e.g. `Code: uploaded new source.<id> (148 files, 312.4 KiB uploaded)` + `Dockerfile context: reused existing source.<id> (2 files unchanged, 0 B uploaded)`).
- **Align `--preflight` storage warning threshold for Agent hosts**:
  - Updated `preflight_capacity_warnings` to use the `20 GiB` local-SSD threshold (matching `ml-exp submit`) instead of the `200 GiB` / `10%` shared-CPFS threshold when targeting `kind == "agent"` hosts.

## 0.28.2 (2026-12-09)

- **Fix cross-executor `submit --resume-from` to Agent / other Cloud executors (`pai-h200` -> `local-5090` / `colab-*`)**:
  - Fixed a bug where `ml_exp_core::cloud::run::documents()` validated `--resume-from` checkpoints against the *target* executor's `storage_scope` and `run_root`, causing every cross-executor `submit --resume-from` (even for OSS-archived checkpoints) to fail with `HTTP 409 CLOUD_EVIDENCE_UNAVAILABLE` (`cloud checkpoint scope`). Now `authority.rs` passes the verified source Attempt's `(storage_scope, state_root)` after proving the OSS archive receipt, preserving strict scope verification while routing `RESUME_DIR` to the target worker/agent's local OSS restore directory.
- **Actionable 409 error codes instead of generic `CLOUD_EVIDENCE_UNAVAILABLE`**:
  - Mapped `CROSS_EXECUTOR_CHECKPOINT_NOT_ARCHIVED`, `RESUME_FROM_ARCHIVED_CHECKPOINT_NEEDS_ARCHIVE`, `CLOUD_CHECKPOINT_SCOPE_MISMATCH`, `CLOUD_CHECKPOINT_RESTORE_INVALID`, `CLOUD_DATASET_SCOPE_MISMATCH`, `CLOUD_STORAGE_LOW`, `CHECKPOINT_ARCHIVE_UNAVAILABLE`, and `CHECKPOINT_ARCHIVE_MISMATCH` to explicit HTTP 409 codes and actionable error messages in `crates/server/src/error.rs` and `authority.rs::planning_error`.
- **Pre-submit `--preflight` validation for `--resume-from` and cross-executor OSS availability**:
  - `ml-exp submit --preflight` now checks that the source Run and checkpoint exist, verifies OSS archive availability and server OSS support when crossing executors (failing fast before upload/submit if unarchived or unsupported), warns on cross-executor `--fork-state`, and displays a `Resume:` summary line (`cross-executor <src> -> <dst> via OSS archive: OK`).

## 0.28.1 (2026-12-09)

- **Accurate two-gate PAI quota modeling (personal cap vs shared oversubscribed sub-quota pool)**:
  - Fixed a misleading cap-inference heuristic in `ml_exp_core::cloud::pai::quota_capacity_summary_with_quota` that fabricated `guaranteed_cap_gpus = currently_running` whenever a queued job hit `GuaranteedCheckSelfFail` (e.g. reporting `Self Guaranteed: 5 / 5` or `7 / 7` on an oversubscribed `10 users × 8g` shared `64g` pool). `guaranteed_cap_gpus` is now populated only from explicit `self_guaranteed_gpu_cap` config or PAI `roleMaximumResource` (`GPU: N limited by Role`).
  - Split guaranteed quota diagnostics into two explicit gates (`personal_gpu_quota_blocked` vs `subquota_guaranteed_blocked`, plus `min_blocked_request_gpus`, `workspace_guaranteed_total_gpus`, and `workspace_guaranteed_free_gpus`), and fixed `roleMaximumResource` disambiguation when PAI prints both CPU and GPU limits together.
  - Updated `--allocation auto` upfront selection, `ml-exp submit --preflight` warnings, and `ml-exp backend` (`Self Guaranteed`, `Workspace Pool: ... (allocated; X/64 guaranteed, Y idle-preemptible)`, and `Queue Insight`) to evaluate both the personal guaranteed cap and the shared sub-quota guaranteed pool independently.

## 0.28.0 (2026-12-08)

- **First-class Google Colab & Cloud TPU support (`v5e1` / `v6e1` / `v5p` / `v4` / `v2`)**:
  - `ml-exp-worker-rs agent` now natively detects Google TPUs via PCI vendor `0x1ae0` (`/sys/bus/pci/devices`), `/dev/accel*` / `/dev/vfio/*`, TPU environment variables, and `--tpu-model`, auto-enrolling `colab-tpu-v5e1` / `colab-tpu-v6e1` (plus `colab-h100` / `colab-g4`) with the same `--executor-prefix colab-` token.
  - Added safe TPU runtime environment forwarding (`PJRT_DEVICE`, `TPU_NAME`, `TPU_ACCELERATOR_TYPE`, `TPU_LIBRARY_PATH`, `TPU_CHIPS_PER_HOST_BOUNDS`, `TPU_HOST_BOUNDS`, `TPU_VISIBLE_CHIPS`, `COLAB_TPU_ADDR`, `XRT_TPU_CONFIG`, `JAX_PLATFORMS`, `LIBTPU_INIT_ARGS`, `TF_PLUGGABLE_DEVICE_LIBRARY_PATH`) and `--tpus` CLI alias alongside `--gpus` / `--npus`.
  - On TPU hosts, the agent automatically sets `PJRT_DEVICE=TPU`, `JAX_PLATFORMS=tpu,cpu`, and `TPU_VISIBLE_CHIPS` instead of `CUDA_VISIBLE_DEVICES`, and `ml-exp backend` renders `TPU Model(s)` / `TPUs:`.
- **Official `google-colab-cli` Headless Provisioner & Queue-Driven Auto-Scaler (`ml-exp agent colab ...`)**:
  - New `ml-exp agent colab usage`, `ls`, `up`, `down`, and `autoscale` commands integrate Google's official Apache-2.0 `google-colab-cli` (`uv tool install google-colab-cli`) with zero browser tabs and zero custom auth hacks.
  - `ml-exp agent colab up --gpu A100 --high-mem` or `--tpu v5e1` automatically provisions 1..N headless Colab VMs (even auto-minting and revoking an ephemeral `colab-*` token when `$ML_EXP_AGENT_TOKEN` is unset), connects them to `ml-exp`, and guarantees `colab stop` on exit or idle timeout.
  - `ml-exp agent colab autoscale --executors colab-t4,colab-a100,colab-tpu-v5e1 --max-vms 2 --min-balance-cu 5` sends `POST /api/agents/provisioner/heartbeat` so watched executors appear as **`STANDBY`** (with live Compute Units balance & burn rate in `ml-exp backend` and `ml-exp agent ls`), accept `ml-exp submit` immediately without `ML_EXP_ALLOW_OFFLINE=1`, spin up Colab GPU/TPU VMs on demand when jobs queue, and tear them down when idle.
- **Agent local-SSD storage thresholds**: Lowered pre-submit storage warning/fail thresholds for `kind == "agent"` hosts from shared-CPFS `200/50 GiB` to local-SSD `20/5 GiB` so 40–150 GiB Colab and workstation disks submit cleanly without spurious CPFS warnings.

## 0.27.0 (2026-12-08)

- **Worker Agent Phase 2 — `ml-exp exec`, `uv` Delta Venvs, Cross-Executor OSS Checkpoint Resume & `install-systemd`**:
  - **Zero-GPU live `ml-exp exec` on Agent hosts**: `POST /api/exec` and `ml-exp exec --executor colab-a100 -- ...` (including `--script` and `--mount-run`) now dispatch directly to online Agent sessions over the existing long-poll `/api/agent/v1/claim` channel (with `supports_exec` capability negotiation so `v0.26.0` agents remain 100% compatible), streaming stdout/stderr in real time (~500ms) even while GPU slots are busy training and leaving zero entries in `ml-exp ls`.
  - **Content-addressed `uv` / `pip` `--system-site-packages` delta venvs**: Submitting a directory containing `requirements-agent.txt` (or passing `ml-exp submit --requirements <rel_path>`, `--requirements none` to disable) automatically builds and caches `<work_root>/.venvs/<sha256[:16]>` inheriting Colab/host CUDA + PyTorch and installing only delta packages via `uv` (falling back to `pip`), protected by per-hash advisory `flock`.
  - **Cross-executor OSS checkpoint resume**: Relaxed `restore_reference` across executors when the source checkpoint carries a verified OSS archive receipt (refusing unarchived checkpoints with `409 CROSS_EXECUTOR_CHECKPOINT_NOT_ARCHIVED`), and added `--executor` / `--runtime` overrides on `ml-exp retry`, `ml-exp rescale`, and `ml-exp resume` so runs can seamlessly continue across `colab-a100` <-> `pai-h200` <-> `local-5090`.
  - **1-command persistent daemon installer (`ml-exp-worker-rs agent install-systemd`)**: Generates and installs hardened system or user systemd units (`Restart=always`, `NoNewPrivileges=true`, `UMask=0077`, private `0600` `--token-file` without embedding secrets in unit files; supports `--print-only`).
- **Fixes & UX Polish from live Colab & RTX 5090 testing**:
  - **Fast `ml-exp submit --wait` polling**: Fixed `submit --wait` sleeping a hardcoded 30s between status checks (causing short 2s Colab runs to sit at `[job] RUNNING` for >33s). Now adaptively polls every 2s for Agent jobs and ramps smoothly (`3s -> 5s -> 15s`) for PAI/Slurm.
  - **Consistent Agent status in `--preflight` and `ml-exp backend <agent>`**: Server agent capacity now emits top-level `status` (`ONLINE` / `DRAINING` / `OFFLINE`) with client-side fallback, eliminating `Backend: colab-cpu (UNKNOWN)` while `Agent Pool` reports online.
  - **Cleaner `GPUS(ALLOC)` display for Agent runs**: `ml-exp ls` and `ml-exp ps` now report `0(agent)` / `1(agent)` instead of PAI's `0(guaranteed)` on Agent executors, and `ml-exp backend` shows live `gpus=free/total` and GPU models for Agent pools.

## 0.26.0 (2026-12-08)

- **Reverse-Pull Worker Agent protocol (`ml-exp agent` / `ml-exp-worker-rs agent`)**:
  - Added first-class compliant outbound-HTTPS reverse-pull Agent executors (`Profile::Agent` inside `cloud::Service` + durable `AgentBroker`), enabling seamless integration of Google Colab GPUs (A100 / L4 / T4), NAT-bound local multi-GPU workstations (e.g. `2x RTX 5090` without SSH/`frpc`), and ephemeral spot VMs.
  - **Zero-restart enrollment & scoped revocable tokens**: `ml-exp agent token create --executor <ID>` and prefix-pool tokens (`--executor-prefix colab-`, auto-enrolling `colab-a100` / `colab-l4` / `colab-t4`), `ml-exp agent token ls/revoke`, `ml-exp agent ls`, `ml-exp agent drain`, and `ml-exp agent colab-snippet`. Agent tokens (`ml_exp_agt_...`) are SHA-256 hashed at rest and strictly isolated to `/api/agent/v1/*` (never accepted on operator routes).
  - **Concurrent multi-session pools & multi-GPU VRAM-aware scheduling**: Ephemeral Colab pools default to `max_sessions = 4` (multiple Colab notebooks draining one sweep queue in parallel) while persistent workstations default to `max_sessions = 1`. Local `nvidia-smi` polling detects externally busy GPUs (>1024 MiB VRAM) so `ml-exp` never collides with non-`ml-exp` processes, while packing `1g+1g` or `2g` jobs across free GPUs via `CUDA_VISIBLE_DEVICES`.
  - **Zero-Dockerfile execution & full `ml-exp` parity**: Agent executors advertise prebuilt `host` and named conda/venv runtimes (`oci_images: false`) so `ml-exp submit --executor colab-a100 -- python train.py` runs directly against host CUDA/PyTorch with full code delivery, 5s log/metric streaming, W&B/MLflow publishing, OSS checkpoint archiving & `results.tar` upload, 25s long-poll claim wakeup, 45s lease-expiry preemption (`--retry-on-preempt`), proactive `--max-session-hours` `SIGUSR1` drain, ephemeral disk GC, and `--idle-shutdown-minutes` + `google.colab.runtime.unassign()` compute-unit protection.
  - **Worker cancel-drain flush fix**: Fixed `cloud.rs` exchange drain so `Training::Cancelled` receipts always flush cleanly even when OSS `checkpoint_archive` is disabled.

## 0.25.1 (2026-12-08)

- **Automatic Slurm gateway health probe & auto-OFFLINE / auto-ONLINE circuit breaker**:
  - `ml-expd` now runs a lightweight, deduplicated background SSH gateway probe (`ssh ... true`, every 60s + initial check at startup, plus immediate update on `backend --refresh`): after 2 consecutive failures (or immediate refresh failure), all executors sharing that unreachable gateway are automatically marked `OFFLINE` in `/api/executors` (`online: false`, `health: { status: "OFFLINE", offline_since, last_error }`) and `/api/backends/{executor}/capacity`, and automatically recover to `ONLINE` on the first successful probe after reconnection.
  - `ml-exp backend` (catalogue table, single executor view, and multi-executor table) now explicitly shows `OFFLINE` and hides misleading stale slot counts (`1/2/4/8`) while a gateway is disconnected.
  - `ml-exp submit` and `--preflight` fail fast before uploading/packing when targeting an `OFFLINE` executor (set `ML_EXP_ALLOW_OFFLINE=1` to override).

## 0.25.0 (2026-12-08)

- **Smart `--allocation auto` fallback on `CheckSelfQuotaFailed` + 3-column `ml-exp backend` quota**:
  - Fixed PAI runtime `maybe_fallback_self_quota_allocation` to inspect `provider_code` and `blocker.{Code,Reason}` (in addition to `reason`/`code`), apply automatically when `--allocation` inherits backend default `auto`, skip futile fallback on pure CPU-only role caps, and verify live/cached idle GPU slots (or personal cap < requested GPUs) before flipping `guaranteed -> allow_idle`.
  - Split `ml-exp backend` quota display cleanly into 3 distinct views: Workspace/Quota Pool, `Self Guaranteed`, and `Self Allow-Idle` (plus `SELF(GUAR|IDLE|CPU)` in the multi-executor summary table).
- **Automatic read-only HTTP retries & CLI flag aliases**:
  - Idempotent read-only `GET` endpoints (`ls`, `ps`, `status`, `metrics`, `backend`, `logs`, `storage`, `data ls`) now automatically retry up to 2 times with exponential backoff (250ms, 750ms) on transient transport drops and `502`/`503`/`504` responses, while all `POST`/`PUT` mutations remain strictly single-shot.
  - Added high-frequency CLI aliases: `results --out` (same as `--output`), `submit --name` (same as `--run`), and `logs --head -n 15` / `logs --head 15` / `logs --head` compatibility.
- **Zero-GPU ephemeral diagnostic command (`ml-exp exec --mount-run ...`)**:
  - New `POST /api/exec` + `GET /api/exec/{id}` and `ml-exp exec` run lightweight 0-GPU read-only CPFS diagnostic pods on PAI (or instant SSH commands on Slurm) with `--mount-run` (`./mounted_runs/<alias>`, `/ml-exp/mounts/<alias>`, `ML_EXP_MOUNT_<ALIAS>`, `MOUNTED_RUNS_JSON`), inline `--script <file>`, live stdout streaming, and zero pollution in `ml-exp ls` / `ml-exp status`.
- **Cross-cluster shared dataset sync (`ml-exp data sync`)**:
  - New `POST /api/data/sync` + `GET /api/data/sync/{id}` and `ml-exp data sync <NAME> --from <SRC> --to <DST>` support zero-copy alias registration (< 1s) across Slurm executors sharing a `mount_root`, and resumable SHA256-verified chunked OSS relay across PAI <-> Slurm with automatic `shared_datasets` registration and OSS staging cleanup.
- **Pre-submit storage health check, batch `ml-exp purge`, & content-addressed code dedup**:
  - `ml-exp submit` and `--preflight` check cached CPFS free space before uploading/submitting (warning below 200 GiB / 10%, failing fast below 50 GiB with actionable `purge` guidance; server `prepare` also guards < 20 GiB).
  - Added batch `ml-exp purge --failed --older-than 1d` (plus `--cancelled`, `--terminal`, `--dry-run`, `-A`/`--all-projects`), automatically skipping `keep_state` pinned checkpoints.
  - Worker `cloud_code` now deduplicates identical `source.<hash>` trees via a content-addressed CPFS hardlink cache (`<run_root>/.code-cache/<source_id>/`), eliminating redundant downloads and duplicate CPFS storage blocks across sweeps; client `submit` explicitly logs when an existing code hash is reused (`0 B uploaded`).

## 0.24.3 (2026-12-07)

- **Clarify PAI shared sub-quota full messaging in `ml-exp backend`**: when PAI's leaf sub-quota guaranteed pool is occupied by teammates while your own guaranteed usage is `0g` (or below your personal cap), report `shared sub-quota guaranteed pool full (you: 0g running; quota using Ng)` and `, sub-quota full` instead of the misleading `self guaranteed cap reached (0g running)`.

## 0.24.2 (2026-12-07)

- **Break PAI CPFS `ENOSPC` / `QuotaExceeded` purge deadlock**:
  - PAI `storage-maintain` purge jobs now bootstrap the current server worker into container-local `/tmp` (via `GET /api/worker-exchange/.../worker` with `X-ML-Exp-Worker-Role: maintenance`) instead of running the outdated worker binary baked into older container images, so quota-safe unlinking (delete `state/` before writing `.storage-maintenance/` and defer local receipt writes on `ENOSPC`/`EDQUOT`) applies to every historical Run.
  - Preserves full compatibility with existing outbox slots created before bootstrap and automatically grants one bootstrapped follow-up attempt to stuck legacy-failed `PENDING` purges so CPFS space recovers automatically.
  - Also guards resumed maintenance receipt updates against `ENOSPC`/`EDQUOT` after all targets are unlinked.

## 0.24.1 (2026-12-06)

- **Fix Slurm `HTTP 503 SUBMISSION_BUSY` & `action-... is still PREPARED` stalls**:
  - Moved idempotent Slurm worker/code SSH delivery (`deliver()`) out of the global `.submissions.lock` into a per-backend delivery mutex and extended the submission lock wait budget from 10s to 25s, so a slow code upload or SSH stall on one cluster never blocks submissions on other Slurm clusters (e.g., `wyd-l40s`).
  - Stopped `native-auto-submit` from infinitely retrying expired (`next_action == "REPREPARE"`) or permanently refused (`4xx`, e.g. `409 SLURM_DELIVERY_REFUSED`) `PREPARED` submissions every 10s.
  - Stopped `native-observer` from endlessly polling already-terminal Slurm jobs whose worker failed before reaching `FINISHED` (e.g., 1s container launch crashes with repeated `History`/`Worker` failures).
  - Added automatic bounded retry with backoff in `ml-exp submit` (`dispatch`) on transient `HTTP 503 SUBMISSION_BUSY`, re-checking server status before each retry.

## 0.24.0 (2026-12-06)

- **Stop terminal preparation resurrection & decoupled `ml-exp runtime build`**: abandoned/failed preparations are permanently marked settled so rebuilding a shared `runtime_id` can never pull historical `FAILED` Runs back into `PREPARING_IMAGE` or auto-submit; added `ml-exp runtime build [DIR] --executor <EXEC>` (alias `ml-exp env build`), verbose Apptainer OCI -> SIF progress (`APPTAINER_VERBOSE=true` + live `partial_bytes`/`cache_bytes`/`tmpdir_bytes`), and clearer `read_private` permission diagnostics.
- **`SYNC_IN_PROGRESS` lease expiry & `auto_purge_state_on_success`**: stale unobserved sync locks expire after 10 minutes and never block `ml-exp purge --force` (`PURGE DISCARD`) on ended Runs; added `--auto-purge-state` / `auto_purge_state_on_success = true` in `ml-exp.toml` to reclaim `state/` immediately after a `SUCCEEDED` Run's artifacts & checkpoints are verified.
- **`ml-exp backend` Self CPU/Mem quota & live CPFS free space**: parses personal CPU/Memory usage and PAI role CPU limits (`Current Limit is CPU: 200 ...` + optional `self_cpu_cap`), plus live worker-reported `statvfs` CPFS free space with low-water warnings.
- **Active-first `ml-exp status` dashboard**: bare `ml-exp status` (and `ml-exp list --active-first`) pins all active Runs (`RUNNING > STARTING > PREPARING_IMAGE > BUILDING > QUEUED`) at the top followed by the 5 most recent terminal Runs.
- **Lightweight queue control (`ml-exp pause`, `ml-exp resume`, `--priority 1..=9`)**: `pause` pins `keep_state = true` and stops cleanly without discarding `state/`; `resume` restarts inheriting provenance `$RESUME_STATE_DIR` with optional `--priority`, shape, or `--reupload-code` overrides.
- **First-class shared read-only datasets (`ml-exp data ls --shared` & `--preflight`)**: executors advertise pre-staged read-only datasets in `capabilities.shared_datasets`; `ml-exp submit --preflight` validates `--shared-data` / `ml-exp.toml` `shared_datasets` against the target executor.
- **Multi-executor parallel `ml-exp backend` & active progress/ETA**: `ml-exp backend --refresh pai-h200 wyd-h200 wyd-h100 wyd-l40s` probes all executors in parallel into one compact table; `ml-exp list --active` / `ml-exp ps` display `step/total_steps (pct%, ~ETA)` and live `tok/s` when available.

## 0.23.1 (2026-12-04)

- **CLI `ml-exp changelog` (alias `whatsnew`)**: offline, zero-latency release notes viewer embedded in the binary (`--version`, `--since`, `--limit`, `--all`, and structured `--json` output).
- **`ml-exp update` changelog integration**: upgrading to a newer version automatically prints the release notes covering `old -> new` directly after installation.
- **Automated GitHub Release notes**: `native-release.yml` extracts the exact version section from `rust/CHANGELOG.md` into the published GitHub Release body.

## 0.23.0 (2026-12-04)

- **Walltime auto-continuation under the same Run ID (`--max-continuations N` / `--total-time 72h --time 24h`)**: automatically launches `attempt-(k+1)` on walltime expiry, pre-expiry drain (`exit 99` / `138` / `SIGUSR1`), or stall watchdog (`WATCHDOG:STALLED`); strictly stops on `exit 0` (`SUCCEEDED`), manual cancel, or ordinary crashes (`exit 1` / OOM / NaN).
- **Pre-Expiry Drain signal (`--drain-grace 4m`)**: worker sends `SIGUSR1` to the child process group `N` seconds before walltime on both PAI and Slurm, and exports `ML_EXP_DRAIN_GRACE_SECONDS` + `ML_EXP_WALLTIME_SECONDS`.
- **Provenance-aware `$RESUME_STATE_DIR`**: walks backward across same-Run attempts and cross-Run `resume_state_from` ancestors (up to 16 hops) to find the latest non-purged attempt with usable `state/` or checkpoints, fixing multi-attempt `retry` and chained `rescale A -> B (QUEUED) -> C`.
- **Training Stall Watchdog (`--stall-timeout 20m`)**: monitors stdout/stderr, `METRICS_PATH`, and `$ML_EXP_HEARTBEAT_PATH` (`$STATE_DIR/.heartbeat`); terminates hung jobs with `WATCHDOG:STALLED` so auto-continuation can self-heal.
- **Explicit code snapshot policy on `retry` / `rescale` (`--reupload-code [--dir PATH]`)**: freezes the parent's `code_source_id` by default, or packs and uploads fresh local source when `--reupload-code` is passed; also supports overriding `--max-continuations`, `--drain-grace`, and `--stall-timeout`.
- **PAI `cancel` terminal sync**: evicts cancelled slots from `settled_slots`, extends post-stop settle polling to 15s, and normalizes additional PAI terminal states (`Pending`, `Timeout`, `TimedOut`, `Canceled`, `Cancelled`, `UserStopped`, `Killed`, `Deleted`).

## 0.22.2 (2026-12-04)

- **10x faster `ml-exp storage`**: cached per-slot storage metadata in `storage_slot_cache` (~2.0s -> ~0.20s).
- **Workspace modularization & OpenAPI drift guard**: split `client/src/main.rs` into `cli_args.rs` + `cli_submit.rs`, split `server/src/api.rs` into `api/query.rs` + `api/listing.rs`, and added CI schema drift assertions.

## 0.22.1 (2026-12-04)

- **`ml-exp storage` & `GET /api/storage`**: inspect backend CPFS `state/` inventory across Projects and Attempts (`LIVE` / `ACTIVE` / `PENDING` / `PURGED`, worker-reported `state_bytes` & `state_files`, pins, and checkpoint policy).
- **Admission-time checkpoint governance (`checkpoint_archive.policy` & `--no-checkpoints`)**: optionally enforce explicit checkpoint lifecycle choices (`--checkpoint-glob`, `--keep-state`, or `--no-checkpoints`) for long GPU jobs and cap pinned `keep_state` Runs per Project.
- **Half-initialized attempt purge fix**: resolved a `storage-maintain` deadlock on partially initialized Attempts, plus workspace helper deduplication (`toml_lite`, `resolve_tracking_route`, `inject_mount_env`).

## 0.22.0 (2026-12-04)

- **Default `/tmp` Triton & TorchInductor cache isolation**: injects `TRITON_CACHE_DIR=/tmp/triton_cache` and `TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache` by default (overridable by user env) to prevent CPFS inode/quota `Errno 122`.
- **`--mount-run` / `--fork-state` dependency protection & deterministic mount paths**: blocks `purge` of `state/` still referenced by active Runs; exposes `/ml-exp/mounts/<alias>` and `$ML_EXP_MOUNT_<ALIAS>`.
- **Native W&B lineage continuation (`--wandb-resume-from` / `--lineage`)**: reuses the parent W&B run ID across `continue_run` / `rescale` chains aligned by `global_step`.
- **Singular `[executor.<name>]` TOML section alias** and **`settled_setups` cache** (7.7x faster `ml-exp list --active --all-projects`).

## 0.21.9 (2026-12-04)

- Unified pending preparation classification and eliminated historical zombie `PREPARING_IMAGE` entries and repeated auto-submit loops.

## 0.21.8 (2026-12-03)

- Sidecar OSS checkpoint scanner (`--checkpoint-glob`), flexible `$STATE_DIR` paths, rolling-delete handling, and zero-space purge hardening.

## 0.21.7 (2026-12-03)

- Added `ml-exp purge --force` (`PURGE DISCARD`) to reclaim CPFS quota on unsynced ended Runs.

## 0.21.6 (2026-12-03)

- Auto-truncate SQLite WAL at >= 4 MiB, promote worker-live runs to `RUNNING`, and cache settled Slurm attempts.

## 0.21.5 (2026-12-02)

- Eliminated observer discovery WAL-scan stalls and zombie retry loops.

## 0.21.4 (2026-12-02)

- Synchronized PAI `cancel`, `reconcile`, and `wait` terminal `CANCELLED` states.

## 0.21.3 (2026-12-02)

- Added `ml-exp cat --no-limit` / `-o` with a 4 MiB default limit, plus clear command-length validation on `submit`.

## 0.21.2 (2026-12-02)

- Promoted `STARTING` / `QUEUED` display state to `RUNNING` once live step metrics start streaming.

## 0.21.1 (2026-12-02)

- Merged `/releases/latest` into `ml-exp update` discovery.

## 0.21.0 (2026-12-02)

- Added `ml-exp ps` (all-project active Run overview), `--group` / `ML_EXP_GROUP`, and fixed Ascend cancel & empty log handling.
