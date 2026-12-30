# Commands

Every command of `ml-exp`. Use `ml-exp COMMAND --help` for its options. A Rust test,
`every_command_is_listed`, fails when a visible command is missing here.

## Everyday commands

| Command | Purpose |
|---|---|
| `ml-exp session-start` | Check for a verified update at an agent session boundary and emit new release notes |
| `ml-exp init` | Write an example and a new config or merge snippet |
| `ml-exp tracking` | Inspect existing metrics and propose a project configuration |
| `ml-exp workspace` | Queue W&B workspace creation or refresh from a Run group |
| `ml-exp feedback` | Send sanitized feedback to the configured server or list grouped reports |
| `ml-exp submit` | Submit an experiment asynchronously |
| `ml-exp ps` | Show active Runs of all Projects |
| `ml-exp list` | List recent Runs of the Project |
| `ml-exp status` | Show the status of one Run or a table of several |
| `ml-exp show` | Show the frozen submission and a command that repeats it |
| `ml-exp logs` | Stream logs of a Run |
| `ml-exp compare` | Compare and align structured metric curves across one or more Runs by step |
| `ml-exp results` | Verify and unpack results of Runs |
| `ml-exp checkpoints` | List registered checkpoints of `<RUN>` |
| `ml-exp wait` | Wait until one or more Runs reach a condition |
| `ml-exp cat` | Print a single file |
| `ml-exp cancel` | Cancel one or more explicitly named Runs |
| `ml-exp purge` | Remove `state/` of ended Runs, or show usage |
| `ml-exp exec` | Run a zero-GPU diagnostic command on an executor without creating a Run |
| `ml-exp attach-eval` | Evaluate an ended Run's latest checkpoint and write `eval/*` metrics back to it |
| `ml-exp storage` | List retained `state/` across Projects and Attempts |
| `ml-exp reconcile` | Check an uncertain Run against its scheduler |
| `ml-exp retry` | Retry or continue `<RUN>` |
| `ml-exp rescale` | Stop an active Run and continue it as a new Run with another shape |
| `ml-exp pause` | Stop an active Run and keep its `state/` |
| `ml-exp resume` | Continue an ended or paused Run, or rescale an active one |
| `ml-exp backend` | Show executors and their capacity |
| `ml-exp update` | Check or install a checksum-verified standalone native release |
| `ml-exp changelog` | Show the release notes built into the client |
| `ml-exp check` | Validate the authenticated connection |
| `ml-exp get` | Read a JSON endpoint under /api/ |
| `ml-exp sdk` | Print the standalone Python training module for local use |
| `ml-exp version` | Print the installed `ml-exp` version |

`ml-exp ps` and `ml-exp list -A` give the total of all matching Runs, not only of the rows
shown. `list -A` also shows ended Runs, but the use of each executor, `summary.by_executor`
in `--json`, covers only the active ones and does not add up to `summary.total_runs`.

While `ml-exp submit` waits for a submission response, it prints elapsed time
on standard error every five seconds, even without `--wait`. These messages
make no additional requests. If output stops at “Requesting submission” or
“Still waiting for submission confirmation”, the job may already exist.
Check the printed `ml-exp status PROJECT/RUN` command before resubmitting,
even if another Run has since become the latest one.

Even without `--wait`, the CLI checks the project, Run, Submission and any
Attempt named by the preparation before accepting the first response or
resuming an existing submission. A mismatch stops the command with an error
and leaves the outcome unconfirmed. Check the requested Run before resubmitting.

When the server returns `VERIFIED` for the requested submission, the CLI also
prints “Submission confirmed” with the Run and Attempt once on standard error.
This includes repeat invocations that recover a verified submission directly
or through reconciliation after a lost reply.
With `--wait`, a pending delivery gets this confirmation once polling verifies
the same Attempt, before job tracking starts. During delivery and job tracking,
the CLI rejects mismatched projects, Runs, Submissions or Attempts, older
execution revisions and conflicting statuses at the same revision. After
confirmation, the submission must stay verified. Ten consecutive failed or
inconsistent reads stop tracking and preserve the last trusted state.
Delivery alone is not confirmation.
The job may still be queued or may have ended.
The final text or JSON report remains on standard output.

### Jobs that a command waits for

`exec`, `attach-eval`, `data sync`, `wait`, `cancel` and `results --collect` exit with a
nonzero status when the job failed, was not confirmed, or still runs when the command
stops waiting. `--json` changes only the output, which stays one document. `cancel A B C`
tries every Run and names each one that failed.

`--time` of `exec` and `attach-eval` counts from the moment the job runs. Before that the
job may wait for a machine for about as long, and is stopped when none came. A job that
outlasts its time is not stopped: the command names it, and `ml-exp get /api/exec/ID`
reads its output. The server keeps the last 4000 lines, at most 2 MiB on PAI and
512 KiB on an agent. On a Slurm executor a command runs over SSH for at most 30 minutes,
and the middle of an output over 960 KiB is left out.

`attach-eval` evaluates the Attempt that gets the scores. `--checkpoint` takes a path or a
name in its `state/`, and stops before the evaluation when nothing has that name. A score
that is NaN or infinite is named and left out.

## Collected state

| Command | Purpose |
|---|---|
| `ml-exp state ls` | List small collected files of a Run |
| `ml-exp state pull` | Print or save one collected file |

## Agents

| Command | Purpose |
|---|---|
| `ml-exp agent ls` | List active agent executors, standby pools and pending work |
| `ml-exp agent token create` | Create a scoped agent token bound to one executor |
| `ml-exp agent token ls` | List agent tokens |
| `ml-exp agent token revoke` | Revoke an agent token and disconnect any live sessions using it |
| `ml-exp agent drain` | Gracefully stop an agent executor from claiming new jobs. A rented machine still ends after its idle limit |
| `ml-exp agent upgrade` | Upgrade the worker of online agents, each one when its jobs and `exec` commands have ended |
| `ml-exp agent colab-snippet` | Print a Colab cell that starts an agent |
| `ml-exp agent colab usage` | Show Google Colab Compute Units balance, burn rate, and active assignments via `colab usage` |
| `ml-exp agent colab ls` | List active `colab sessions` alongside `ml-exp` agent pools |
| `ml-exp agent colab up` | Start headless Colab machines |
| `ml-exp agent colab down` | Stop one or more Colab CLI sessions |
| `ml-exp agent colab autoscale` | Start and stop Colab machines with the job queue |
| `ml-exp agent runpod quote` | Show live RunPod GPU stock and prices |
| `ml-exp agent runpod usage` | Show RunPod USD account balance, live burn rate |
| `ml-exp agent runpod ls` | List active RunPod GPU Pods alongside `ml-exp` `runpod-*` agent pools |
| `ml-exp agent runpod up` | Start a RunPod Pod as an agent |
| `ml-exp agent runpod down` | Terminate one or more RunPod GPU Pods |
| `ml-exp agent runpod autoscale` | Start and stop RunPod Pods with the job queue |
| `ml-exp agent modal ls` | List active `ml-exp-*` Modal serverless apps alongside `ml-exp` `modal-*` agent pools |
| `ml-exp agent modal up` | Launch a Modal GPU container |
| `ml-exp agent modal down` | Stop one or more active Modal serverless apps |
| `ml-exp agent modal autoscale` | Start and stop Modal containers with the job queue |

## Administrative removal

| Command | Purpose |
|---|---|
| `ml-exp admin plan` | Prepare removal of one terminal Attempt's outputs or persistent state |
| `ml-exp admin show` | Read the plan, receipt and release progress of one maintenance |
| `ml-exp admin execute` | Execute one reviewed plan |
| `ml-exp admin retire` | Retire a terminal Run registration, keeping small audit records |

## Debug machines

| Command | Purpose |
|---|---|
| `ml-exp debug list` | List temporary SSH machines |
| `ml-exp debug create` | Create a temporary SSH machine |
| `ml-exp debug show` | Show one machine from cached state |
| `ml-exp debug refresh` | Read the machine state from the provider |
| `ml-exp debug stop` | Stop an owned machine |
| `ml-exp debug delete` | Delete an owned machine |

## Runtime environments

| Command | Purpose |
|---|---|
| `ml-exp env list` | List reusable Dockerfile runtime environments in the Project |
| `ml-exp env build` | Build a reusable environment without submitting a job |
| `ml-exp env prepare` | Freeze a source + Dockerfile build |
| `ml-exp env show` | Show one runtime environment |
| `ml-exp env execute` | Start the frozen build |
| `ml-exp env materialize` | Convert a built image for a Slurm executor |
| `ml-exp env reconcile` | Check an uncertain build against its original evidence |
| `ml-exp env logs` | Read build logs |
| `ml-exp env progress` | Read build progress |

## Datasets

| Command | Purpose |
|---|---|
| `ml-exp data diagnose` | Inspect an existing PAI data copy with one read-only, zero-GPU diagnostic |
| `ml-exp data import-oss` | Import a complete plain tar already in an approved OSS dataset prefix |
| `ml-exp data list` | List dataset identities and delivery readiness, shared datasets (`--shared`) or a directory of the OSS bucket (`--oss`) |
| `ml-exp data alias` | Bind or delete a project-scoped dataset short alias |
| `ml-exp data aliases` | List project-scoped dataset aliases |
| `ml-exp data sync` | Copy or link a shared dataset to another executor. A server restart ends a running sync as FAILED; repeat the command |
| `ml-exp data download` | Download a dataset archive |
| `ml-exp data publish` | Prepare data on persistent storage with a zero-GPU copy |
| `ml-exp data upload` | Upload a directory as an immutable dataset |
| `ml-exp data show` | Show one dataset |

## Detailed Run steps

| Command | Purpose |
|---|---|
| `ml-exp run attach` | Upload an existing local JSONL stream |
| `ml-exp run local-status` | Read local ingress cursor and daemon W&B progress |
| `ml-exp run batch` | Prepare a bounded parameter/seed matrix |
| `ml-exp run batch-status` | Read one status row per saved experiment without submitting any work |
| `ml-exp run batch-continue` | Advance environment and data preparation for every saved experiment |
| `ml-exp run batch-submit` | Submit prepared children once, within this batch's concurrency cap |
| `ml-exp run start` | Freeze one experiment configuration |
| `ml-exp run continue` | Advance the same environment/Run preparation |
| `ml-exp run sync` | Deliver retained cloud metadata with an explicit zero-GPU CPU job |
| `ml-exp run tracking` | Show the frozen W&B route and local publication cursors/errors |
| `ml-exp run history` | Ingest the next metrics history page |
| `ml-exp run retry` | Append a new Attempt from an explicit checkpoint or full restart |
| `ml-exp run cancel` | Cancel an exact owned job |
| `ml-exp run create` | Create immutable Run/Attempt metadata from one local JSON configuration |
| `ml-exp run prepare` | Prepare the already-authored first Run/Attempt |
| `ml-exp run preparation` | Recover the original preparation after a lost response, without creating one |
| `ml-exp run submission` | Read the exact original Submission |
| `ml-exp run renew` | Replace an expired, never-started gate with a fresh one |
| `ml-exp run execute` | Dispatch once using the exact confirmation shown by preparation |
| `ml-exp run reconcile` | Inspect the original scheduler identity |
| `ml-exp run refresh` | Sample bounded logs, metrics and process evidence from the exact remote worker |
| `ml-exp run collect` | Collect completed process outputs on backend storage |
| `ml-exp run artifacts` | Read the original backend result bundle and retention |
| `ml-exp run files` | List files in the verified result archive |
| `ml-exp run file` | Download one file while verifying the archive |
| `ml-exp run download` | Download, verify every file, then acknowledge |
| `ml-exp run checkpoint` | Verify a complete backend checkpoint and register its metadata |
| `ml-exp run checkpoints` | List registered checkpoints, or read one exact --checkpoint identity |
| `ml-exp run purge-state` | Remove an ended Attempt's `state/` once its checkpoints have verified copies |
| `ml-exp run status` | Show independent scheduler, training and result-publication evidence |
| `ml-exp run logs` | Read bounded logs from the bound Attempt |
| `ml-exp run diagnose` | Ask the provider why this Attempt is in its state |
| `ml-exp run append-derived` | Add post-hoc metrics to an ended Attempt as one separate batch |
| `ml-exp run rebuild-wandb` | Publish a finished Attempt again to a new W&B Run without some metric names |
| `ml-exp run metrics` | Query arbitrary declared metrics with their original context and units |

## Projects

| Command | Purpose |
|---|---|
| `ml-exp project list` | List registered projects and lifecycle audit events |
| `ml-exp project create` | Create or confirm a managed Project on the server |
| `ml-exp project register` | Register an approved manifest already on the daemon host |
| `ml-exp project pause` | Pause daemon tracking without stopping training jobs |
| `ml-exp project resume` | Resume a paused project |
| `ml-exp project archive` | Archive daemon tracking |
| `ml-exp project restore` | Restore an archived project to paused |
| `ml-exp project unregister` | Remove one registration |
| `ml-exp project unregister-all` | Remove all registrations |

## Sources

| Command | Purpose |
|---|---|
| `ml-exp source import` | Pack local code without running it, then upload once to an approved Project |
| `ml-exp source show` | Read and verify one immutable source metadata record |
| `ml-exp source lookup` | Reconcile a possibly lost publication response using its archive SHA |

## Client settings

| Command | Purpose |
|---|---|
| `ml-exp config set` | Save client settings |
| `ml-exp config show` | Show client settings without secrets |
