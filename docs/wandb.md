# Optional W&B publication

ML-Expd mirrors accepted experiment records to W&B official Cloud from the
server. Starting with 0.45.5, the publisher checks new history against W&B
before advancing its cursor. The platform journal, its result archives and
[MLflow](mlflow.md) remain authoritative. The training container needs no W&B
SDK, key or network access.
Slurm workers write to shared storage and the server reads them. Metrics remain stored
and queryable in ML-Expd without W&B.

## Managed group views

Install wandb-workspaces==0.5.0 in the server tracking interpreter. The optional
workspace worker uses the same private W&B settings and its own bounded process.
A failed workspace write can retry independently of metric delivery.

Enable automatic views with the [llm-training template](../rust/sdk/examples/llm-training.toml).
The frozen W&B entity, project and group select one saved view. Without a group
each Run has its own view. Choose unique groups within a W&B project. The service
sets the global_step axis and filters the view by group. It adds visible metrics,
collapsed diagnostics and native tables, up to 128 panels. Scores start as bars
and become curves when a single history contains two measured steps. Use distinct
metric names for final and periodic protocols when needed. Tables remain available
at their original steps in W&B history. The panel shows the latest table.

Inspect the state and link with ml-exp run tracking PROJECT/RUN. A user edit
detected by the remote revision puts the view in EDITED and stops further writes.
Other saved views and personal defaults stay unchanged. If updates fail five
times, resolve the dependency or access issue and run ml-exp workspace sync
--project PROJECT --group GROUP. The same command creates views for older Runs
with confirmed W&B metrics. It does not republish history. Manual discovery samples
up to 64 Runs, four attempts each and 4096 recent events or 4 MiB per attempt.
A partial flag indicates sampling. The asynchronous HTTP operation is POST
/api/runs/{project}/{run}/workspace-sync with an empty JSON object.

## Enable the integration

The operator points `tracking_config` in the deployment file at a private JSON file:

```json
{
  "schema_version": 1,
  "python": "/absolute/path/to/interpreter-with-wandb-sdk",
  "api_key_file": "/etc/ml-exp/wandb.key"
}
```

Optional `entity` and `project` set server defaults, and `enabled: false` pauses
publishing. The client and worker do not need the SDK, and the key is not a
training-process environment variable. See the
[operator guide](operator-guide.md#optional-wb). The native client has no command
that changes these settings.

Set `entity`. Without it the server asks W&B once, when it starts, for the default
entity of the key. If that fails, a Run that names no entity itself has W&B disabled
for good (`DEFAULT_ENTITY_UNAVAILABLE`) when it is created before the next restart.
`ml-expd-rs --check` reports a missing entity as `WANDB_ENTITY_NOT_SET` in `warnings`.

## Choose publication per experiment

With `ml-exp submit` (or in `ml-exp.toml`), `--tracking` (`tracking = ...`) chooses
`mlflow,wandb`, `wandb`, `mlflow` or `none` (defaulting to every configured destination),
and `--wandb-project` (`wandb_project = "my-repo"` in `ml-exp.toml`) sets the W&B project
name independently from the ML-Expd `--project` namespace.

In an experiment JSON or `POST /api/projects/P/runs` request:

```json
{
  "wandb": {
    "enabled": true,
    "project": "fineweb-lr-search"
  },
  "parameters": {"lr": 0.001, "wd": 0.1, "seed": 42}
}
```

| Option/default | Meaning |
|---|---|
| Training `enabled:true`, including omitted `wandb` | Request publication; effective enablement still needs server settings/key/entity |
| `enabled:false` | Disable training publication for this Run |
| `preparation_enabled` | Accepted from older requests, without effect. Build and data progress are not published |
| Project omitted | Use server default project, then ML-Expd project name |
| Entity omitted | Use configured/resolved default entity |

Without credentials, a usable entity, or an enabled server, the effective route
is disabled with a reason and training continues. With a configured route but no
SDK, settings/tracking instead report:

```json
{"publisher":{"available":false,"error":"WANDB_SDK_NOT_INSTALLED"}}
```

Publication remains pending; platform records and frozen routes remain intact.
Installing the extra restores the dependency, not cloud permission/connectivity.
The preparation response freezes the effective routes. Later defaults affect new
Runs only; retry Attempts inherit the Run's destination. A different destination
or different research parameters requires a new Run. A requested entity override
must be accessible to the server's stored credential.

`parameters` is finite JSON up to 16 KiB. It records research configuration but
does not change command arguments or define scientific success.

## Curves and chosen results

Enabling W&B does not extract loss automatically. Training/evaluation code must
use the [ml_exp SDK](metrics.md#record-and-query):

- Records without `summary` are history points. Multiple measured steps/epochs form a curve.
- `summary:true` declares the result selected by experiment code. It does not add a curve point or select the best checkpoint.

Each independent Attempt has a stable W&B ID. The default display name is
`RUN` for `attempt-001`, then `RUN/a2`, `RUN/a3` and so on. Custom observation
labels keep their full suffix. A continuation sharing a W&B ID or a publisher
reopening an existing Run keeps its current name, including manual edits.
Grouping and full Attempt IDs in ML-Expd are unchanged.

**The client owns metric names**:

| W&B field | Content |
|---|---|
| Exact supplied `name`, such as `train/loss` | History and the current/final summary under the same key |
| `ml_expd/state` and lifecycle metadata | Observed platform state and stages |
| `ml_expd/display_definitions_json` | Units, protocol, dataset, variant, checkpoint, counts and summary-selection source |

The service adds no prefix, hash, variant label or `/by_epoch` suffix to scientific
metric names. Use distinct names when curves should be separate; reusing a name
intentionally shares one W&B metric. Protocol/dataset/variant provenance remains
in accepted records and does not rename the metric. Across Runs, choose
compatible units/protocols for comparisons. Two observations with the same key
inside a single history row cannot be represented without overwriting, and
publication reports `DISPLAY_NAME_CONFLICT` instead.

W&B metric definitions use a shared `global_step` axis, or `global_epoch`
for epoch-only curves. W&B's internal `_step` counts publication rows, including
metadata and lifecycle rows. A resumed run can have many rows per training step.
Always log the restored global training step. Set existing custom panels to
`global_step` explicitly. Previously published rows are never rewritten.
W&B reads `*` in a definition as a wildcard, so a metric with `*` in its name is
sent without a definition: its points and summary arrive, but select `global_step`
as its axis yourself.

The same exact name appears in the live and final summary. An explicit summary
wins; otherwise the latest accepted observation is used, never minimum loss or
automatic model selection. When several contexts intentionally share a name,
the most recent explicit summary (otherwise observation) in journal order wins.
Invalid explicit results retain their diagnostic and remove that metric's
summary value instead of falling back to unrelated history. Unrelated
client-owned summary keys are not removed. Failed Attempts can retain valid
measurements; filter `ml_expd/state` when comparing successful runs.

When worker records, archived results or a [derived batch](#derived-metrics-after-a-run-ended)
arrive after a W&B Run closes, ML-Expd resumes the same ID and finishes it again.
Replaying identical input does not create new journal rows. The upgrade does
not automatically publish old unresolved tails from already closed Runs.
To remove metric names from a finished W&B Run, publish a new one with
[`run rebuild-wandb`](#rebuild-a-finished-wb-run-without-some-metrics).
Publication does not rename accepted points or reset
its cursor. Publications use exact names. Checkpoint changes remain per-point
provenance. Numerator/denominator are metadata, not extra result metrics.

## What reaches W&B

Publication contains source/image/data identities, explicit parameters, frozen
schema/protocol, restore lineage, lifecycle/exit evidence, metric records,
checkpoint manifests and verified output receipts. It does not upload complete
weights, datasets, recovery state or raw logs. Private commands, SSH settings,
transfer credentials, signed URLs and object keys are excluded. The SDK disables
host/git/code telemetry so API-server hardware is not reported as training usage.
Uploads are compressed if the installed SDK has `x_file_stream_no_gzip` and W&B takes gzip.

Saved JSONL can fill gaps; sampled stdout observations remain labelled incomplete.
Missing history is not invented.

## Inspect publication

```bash
ml-exp run tracking --project my-study --run trial-001
```

The status API returns the frozen route, W&B URLs, sent/pending counts,
timestamps and a fixed diagnostic. It makes no cloud request.

**How rows are sent.** The publisher reserves one window of up to 8192 journal
rows per Attempt before sending any history. The reservation records the W&B
Run ID, the journal range and the first physical W&B step to check. The official
SDK can accept a row before it reaches the cloud. The publisher checks every
physical step on a bounded history page. If the step numbers skip positions,
the tail must account for the entire increase in W&B's row count. It matches `ml_expd/scope`,
`ml_expd/sequence` and `ml_expd/event_id` against the journal. The scope
distinguishes Attempts that share a W&B Run during a lineage resume.

`confirmed` advances only after the entire new window is present. `pending`
includes uploaded rows still awaiting verification. `last_confirmed_at` is
when the cursor last moved. The summary watermark tracks SDK acceptance
separately. Pre-upgrade confirmations retain their original meaning.

**Idle runs.** Every 30 seconds the publisher looks for new runs and late
training or evaluation results in the local journal. For an idle run already in the queue,
it checks the latest sequence and W&B run ID every two seconds. A change makes
that run eligible for the next turn. While the journal stays quiet, checks for the job
ending slow from two seconds to 30 seconds. An unchanged run with no provider
transition skips the full project scan.

With `on_metric`, a job that drains without metrics is marked
`SKIPPED_NO_METRICS`. Its SDK cursor stays at zero and no W&B run is created.
Starting with 0.45.4, the publisher remembers how far it checked when skipping
an empty run, so a late first metric or evaluation can still start publication.

**Errors and restarts.** A pending window survives an interrupted write, a
restart or an unavailable read. The publisher checks again after ten seconds
while the W&B index catches up. Other Runs get their own turns. An incomplete
page or an index lagging behind the reported row count cannot authorize a
retry. Failed requests back off for up to five minutes.

If rows are still missing after two minutes, the publisher flushes the SDK
session. It requires a complete, stable read at least one minute later before
sending only the absent identities. Already verified rows stay recorded across
restarts. Repairs appear at later physical steps. Use the training axis on charts.
W&B offers no atomic commit shared with the local journal. Extremely delayed
external writes can still race a repair. Conflicting identities block progress.
No periodic scan reconciles old confirmations or changes made to them later.

An orderly API stop flushes SDK sessions. Use `KillMode=mixed` as in
[`ml-expd.service`](../rust/deploy/ml-expd.service). The deploy tool leaves
existing units unchanged. The retired `ml-expd-rs --repair-tracking` flag
prints an explanation and changes nothing.

| `status` | Meaning |
|---|---|
| `PENDING` | Rows are waiting to be sent |
| `SYNCED` | New history has been verified and the SDK accepted the summary |
| `FINISHED` | The W&B Run was finished: `finished` for a Run that succeeded, `failed` otherwise |
| `RETRY_PENDING` | The last attempt failed. Check `error` for the reason |
| `REMOTE_RUN_MISSING` | W&B has said for 24 hours that the Run does not exist, normally because a person deleted it. It is never recreated and the scope stops |
| `LOCAL_ONLY` | W&B publication is disabled for this Run |

| `error` | Meaning |
|---|---|
| `WANDB_SDK_NOT_INSTALLED` | Operator must install the optional SDK |
| `WANDB_AUTHENTICATION_FAILED`, `WANDB_PERMISSION_DENIED` | The server's key cannot write to the route |
| `WANDB_INIT_FAILED`, `WANDB_WRITE_FAILED`, `WANDB_REMOTE_READ_FAILED` | An SDK call failed; retried |
| `WANDB_HISTORY_NOT_READY` | The index or history page lacks enough evidence to proceed safely |
| `WANDB_HISTORY_CONFLICT` | A sequence or event ID conflicts with the pending window. Inspect the Run before retrying |
| `WANDB_REMOTE_RUN_MISSING` | W&B does not show the Run. The key may have lost access to the project, or a person deleted the Run. Retried for 24 hours, then `REMOTE_RUN_MISSING` |
| `DISPLAY_NAME_CONFLICT` | Two observations with one name in one row |
| `JOURNAL_HISTORY_PROJECTION_INVALID`, `JOURNAL_METRIC_DEFINITIONS_INVALID`, `JOURNAL_AUTHORITY_UNAVAILABLE` | A journal record could not be published |
| `PUBLICATION_STATE_INVALID` | The saved publication state cannot be used |
| `PUBLISHER_UNAVAILABLE` | The SDK process or the local store failed; retried |

States saved by an earlier release, which waited to read rows back from W&B
(`ACK_PENDING`, `RECOVERY_SETTLING`, `REPAIR_ACK_PENDING` and their reservations,
repair records and duplicate counts), load unchanged and move on by themselves on
the first visit. Rows that release had handed to the SDK, from the cursor up to
the first one it had not, count as sent; later ones are sent again. That earlier
release cannot load a state this one has saved, so after a downgrade it reports
`PUBLICATION_RECONCILE_REQUIRED` for that scope instead of publishing.

Worker acceptance, W&B publication and artifact upload are independent. W&B's
green session indicator tracks the server publisher session and can lag during
outages; it is not direct proof that GPU training is alive. Use platform state,
logs and steps together.

The native API has no backfill route for disabled Runs, and
publication cannot recreate observations that were never saved. Publication cursors
live in the registry's `tracking/` directory; keep it with service state.

At most 16 W&B Runs stay open in the SDK. Opening another closes the least
recently used one, which resumes at its next row. A closed session never says that
its Run ended, and neither does a restart of the server. Without new rows for a few
minutes W&B may show such a Run as `crashed` until the next one arrives. Only the end of
the Attempt sets `finished` or `failed`. This needs a W&B SDK with the setting
`x_update_finish_state`, such as 0.30. The publisher turns to the next
Run after each batch, so one large backlog cannot hold back a live Run, and a Run
with nothing new makes no W&B request. Each journal record is one W&B row with its
own `ml_expd/sequence` and `ml_expd/event_id`, so a repeated row can be recognised
and filtered by those fields.

## Derived metrics after a Run ended

A [derived batch](metrics.md#add-derived-metrics-to-an-ended-run) added to an
Attempt whose W&B Run is already finished resumes that same W&B Run; no new Run is
created. Its rows continue the Attempt's `ml_expd/sequence` after the last training
row, and each carries `ml_expd/source=derived`, `ml_expd/kind=derived_metrics` and
`ml_expd/derived_sha256`. Charts use the record's own `step` or `epoch`, so a step
before the last training step is drawn where it belongs. The summary shows each
derived name's latest value like any other metric.

The rows go through the same publication as training rows: sent in order from
the cursor and retried on error. When every row and the summary are sent, the W&B
Run is finished again: `finished` for a Run that succeeded, `failed` otherwise. The same file sent again changes nothing,
so the W&B Run is not reopened for it. Training rows are not resent or changed.

A continuation or a later Attempt can share the W&B Run. The summary, the training
step and the final state then belong to the latest of them. An evaluation of an
earlier one adds its rows and its own summary values and changes nothing else.

## Rebuild a finished W&B Run without some metrics

W&B cannot delete one metric key from a Run. To remove metric names from an
Attempt's finished W&B Run, the platform publishes a new W&B Run for the
Attempt from its own records, leaving out every observation with a listed name,
and binds the Attempt to the new W&B id. New rows undergo the same verification. It never deletes or changes a W&B Run:
check the new Run, then delete the old one yourself in W&B.

```bash
printf 'loss/old\neval/old_accuracy\n' > names.txt
ml-exp run rebuild-wandb --project demo --run train \
  --exclude-names names.txt --confirmation 'REBUILD demo/train/attempt-001'
```

The Attempt is chosen as for `run append-derived`; `--attempt` defaults to the
Run's current Attempt. A wrong confirmation is refused before anything is sent,
and the message gives the exact one.

**The list.** One full metric name per line, compared exactly; `*` and other
characters have no special meaning. Surrounding spaces and blank lines are
ignored and a repeated name counts once. At most 5000 names and 256 KiB; a larger
list is refused with `WANDB_REBUILD_LIST_TOO_LARGE`, and one with no name or a
control character with `WANDB_REBUILD_NAMES_INVALID`. The file is sent and stored
verbatim with its SHA256.

**When.** Only an Attempt whose Run ended (its journal recorded the end, or the
provider proved the job stopped) and whose W&B publication has sent every
record, derived batches included, and finished the W&B Run. Otherwise nothing changes:
`WANDB_REBUILD_PUBLICATION_NOT_FINISHED` while publication is still running or a
derived batch is not yet on W&B, `WANDB_REBUILD_RUN_NOT_ENDED` for a Run that has
not ended. This is available for cloud Runs.

**What the new Run holds.** Every row of the training journal and the Attempt's
derived batches, in sequence order, as the publisher always publishes them, minus
the listed observations: the same `ml_expd/sequence`, `ml_expd/event_id`, steps,
summary rules, configuration and group. The rebuilt Run uses the default display
name for the Attempt. The old Run keeps its name. A row whose only
metrics were all excluded is still published, with only its `ml_expd/*` metadata
and its `ml_expd/record` showing no observation, so every sequence is sent to the
new Run. Excluded names get no chart, no
summary value and no metric definition. The new Run ends `finished` for a Run that
succeeded and `failed` otherwise.

**The new id.** It is made from the old W&B id and the list's SHA256, so a server
restart in the middle resumes the same new Run from its cursor, as for any
publication. Nothing is sent to the old
W&B id after the rebuild starts.

**Repeating and chaining.** The list of the latest rebuild again returns that
rebuild (`status: ALREADY_REQUESTED`) and starts nothing, so a lost response is safe
to repeat. A different list, once the previous rebuild's Run is finished, starts
another rebuild from the full records to another new id made from the current
one; lists do not accumulate, so each list names everything to leave out. While a
rebuild is still publishing, a different list is refused with
`WANDB_REBUILD_PUBLICATION_NOT_FINISHED`.

**Afterwards.** The Attempt publishes as before, to the new id: a later
[derived batch](#derived-metrics-after-a-run-ended) resumes the new Run, and the
latest list still applies to it. The training journal, derived batches, results
and `run metrics` reads are unchanged; only what W&B shows differs.

**Audit.** `ml-exp run tracking` shows each scope's current `wandb_id` and a
`wandb_rebuilds` list, oldest first. Each entry has `ordinal`, `sha256`,
`previous_wandb_id`, `wandb_id`, `requested_at`, `finished_at` (the first time the
new Run was finished), `status` (`PUBLISHING` or `FINISHED`), `names`, `excluded`
(each excluded name with its observation count), `excluded_observations`,
`unmatched_names` (listed names no record has), `emptied_rows` and
`previous_wandb_run_deleted: false`. The verbatim list and the old publication
state are kept in `tracking/outbox.sqlite`.

| Method and path | Body or result |
|---|---|
| `POST /api/runs/{project}/{run}/attempts/{attempt}/wandb-rebuilds` | `sha256` (lowercase hex of the UTF-8 list), `names` (the list text) and `confirmation` (`REBUILD {project}/{run}/{attempt}`); returns `status` (`STARTED` or `ALREADY_REQUESTED`), the `rebuild` above and `wandb` with both ids and URLs |

The server checks the SHA256 against the text (`WANDB_REBUILD_DIGEST_MISMATCH`).
A server older than this feature cannot load a rebuilt scope's publication state,
so after a downgrade it reports `PUBLICATION_RECONCILE_REQUIRED` for that scope
rather than publishing the excluded names.

## Display rules and checkpoint tables

[Display rules](periodic-evaluation.md) control default visibility on Runs
that declare them. Hidden series remain in history. Plot a comparison against
`global_step`, the measured coordinate. W&B's internal step counts delivered
rows. Older evaluations can arrive after newer training points. The publisher
applies the summary after each history batch and maintains
`ml_expd/last_training_step` for `train/` metrics. The SDK sends tables under
`tables/<name>` with their measured step. A table with a column that mixes numbers
and text is sent without column types, because W&B refuses it otherwise.
