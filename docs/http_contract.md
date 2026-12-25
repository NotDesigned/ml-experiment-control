# HTTP contract

## Discover and authenticate

Client and server come from one release. `GET /api/health` returns
`server_version`, `capabilities`, enabled policy and `openapi_path`
(`/api/v2/openapi.json`). Package versions alone do not prove a capability is
available.
Platform metrics are accepted and queried independently of W&B. Without the
optional SDK, publication reports `WANDB_SDK_NOT_INSTALLED`; it does not rewrite
the frozen Run route or discard accepted records.

Health also returns `deployment` (the readiness document). Mutation permissions
and executor capabilities remain separate checks; the capability list does not
grant authorization. Authenticated `GET /api/readiness` returns the same document
and sends no provider request. `training=INCOMPLETE` is always reported today with
`training_status_scope=acceptance_evidence`: it describes recorded acceptance, not
whether submission is available. Read `submission_available_backends` and each
backend's `submission_blockers`. Clients should use the normal experiment preflight
before submitting a job.

Every normal API request sends:

```text
Authorization: Bearer <private token>
```

A missing, wrong or repeated Authorization header receives HTTP 401 before
dispatch. A proxy must retain Authorization and the API prefix.

The daemon token file must be regular, daemon-owned, mode 0600 or stricter, with
at least 32 non-whitespace characters. This is shared-token authentication, not
per-user/project RBAC. The client supports `ML_EXPD_API_TOKEN_FILE` or
`ML_EXPD_API_TOKEN`; prefer the file. Cloud and registry credentials stay server-side.
The daemon binds loopback only and has no native TLS. A TLS proxy fronts it, and
remote clients use HTTPS.

Use the [API resource reference](#api-resource-reference) for the deployed
schema and the [quickstart](api-quickstart.md) for the workflow.

## Async state and retries

Execute durably claims an Action and returns EXECUTING
while a daemon-owned thread continues. Runtime/data delivery have their own
durable async resources. Poll the returned ID; disconnecting does not cancel.
After daemon interruption, in-flight operations require reconciliation, not replay.

Action execution includes a monotonic `revision` for compare-and-set updates.
Use `resolution`, `safe_to_retry` and `next_action`, not HTTP timeout text, to
decide recovery. Important resolutions include SUBMITTED, STILL_IN_PROGRESS,
UNKNOWN_DO_NOT_RETRY, FAILED_BEFORE_SUBMISSION and NOT_SUBMITTED_SAFE_TO_RETRY.
Only an operation's read-only reconciliation can prove an uncertain effect absent.
Prepare a fresh reviewed operation when instructed; do not reuse stale gates.

Archive part retries are different: identical target/hash/size/part bytes are
idempotent. Those transport rules do not authorize retrying Run or scheduler create.

## Backend-independent progress

`GET /api/submissions/{id}/progress` reports retained evidence for the exact Run and
Attempt, without contacting a provider. It carries `submission_id`, `project`,
`run_id`, `attempt_id` and `availability`, which is `AVAILABLE` once a cloud worker has
reported and `NOT_REPORTED` otherwise, including for all Slurm Submissions.

| Field | Meaning |
| --- | --- |
| `worker_phase` | Last reported worker stage and its observation time; a transition is not a heartbeat |
| `input_delivery` | The most informative input record: a failure first, then unfinished work |
| `inputs` | All retained input delivery records for this Attempt |
| `startup_failure` | Present only while the Attempt has sent no worker packet: the latest `message` its cloud worker sent when its launch failed, and `received_at` |

`GET /api/experiments/{project}/{run}/submissions` lists the current Attempt's cloud
Submission for clients without saved state.

Null evidence means unknown. A scheduler
terminal state is not overwritten by an earlier worker stage. The last received
metric is not the largest step or best model, and an absent metric timestamp
does not prove recent progress. These GETs do not refresh providers, create
record scopes, retry training or change publication routes.

The client combines these fields with indexed Run evidence and collection
receipts for `ml-exp run status`. Its presentation does not branch on backend type;
unsupported diagnostics remain unavailable. See [recovery](recovery.md) for
saved-state observation and the distinct meanings of retry and checkpoint resume.

## Structured errors and execution capacity

Background execution has separate bounded action, preparation, build, data and
collection lanes. Capacity counts running work, queued work and reservations
before durable execution claims. A saturated lane rejects new execution admission
with HTTP 503 before that request claims or enqueues work:

```json
{"detail": "execution capacity is full or stopping; retry this request later", "code": "EXECUTION_CAPACITY_UNAVAILABLE", "lane": "action", "retry_after_seconds": 2}
```

The response includes `X-ML-Expd-Error-Code: EXECUTION_CAPACITY_UNAVAILABLE` and
`Retry-After: 2`. Observation GETs remain available while execution is saturated.
After an accepted claim, disconnecting does not abandon its enqueue or background
work; shutdown keeps the workspace lease until admitted handoffs and workers
finish. A queue 503 does not authorize replaying a different, earlier request whose
outcome is unknown. Query its saved resource first; the client never automatically
repeats scheduler POSTs.

HTTP failures preserve their status and sanitized code without becoming
automatically retried. The client prints one sanitized line to stderr and exits
nonzero, excluding query strings, raw bodies, headers and signed URLs. Inspect the
original resource's diagnostics, and observe saved IDs before deciding on an
explicit retry.

## Client observation and explicit training operations

`ml-exp run logs` and `ml-exp run metrics` use
`GET /api/attempts/P/R::A/logs` and `GET /api/attempts/P/R::A/metrics`. When no
Attempt is supplied, the client first reads `GET /api/runs/P/R/attempts` and binds
the request to its current Attempt. These reads do not submit work.

Repeat `name` to filter metric names. The compact response contains normalized
`records`, full history `validation`, `total_records`, `downsampled`,
`missing_names`, frozen `protocol_id` and exact Run/Attempt identity. Validation
runs before filtering or sampling. Unknown query parameters are refused. See
[metrics](metrics.md) for explicit result summaries and scoped requirements.

`ml-exp run cancel` and `ml-exp run retry` POST
`/api/submissions/ID/cancel` and `/api/submissions/ID/retry`. Dispatch uses
`/api/submissions/ID/execute`, with the exact returned confirmation and an optional
`reason`, recorded with the execution. Observation uses `GET /api/submissions/ID`; explicit
`/api/submissions/ID/reconcile` never resubmits the operation. A Slurm Submission that was
never sent answers with its saved `PREPARED` view and any `delivery_failure`. Retry creates a new
Attempt in the same frozen Run from an explicit checkpoint or `--from-start`; it does
not select a checkpoint or submit. In `resume_from` (retry or Run creation) and
`restart_from`, `attempt_id` may be left out when the server lists the
`run-centric-attempts.v1` capability: it takes the Attempt that registered
`checkpoint_id`, or for a restart the retried Attempt, and freezes the complete
reference, so the Run, Attempt and `request_sha256` are those of the request that
names it. A named `attempt_id` must match. The creation receipt then also returns the
frozen `resume_from`. See [recovery](recovery.md).

The native API has no SSE stream. Poll the HTTP resources.

Preparation checks actual provider resources and referenced inputs, without estimating worker-package size from dataset inventories. The actual compiled package retains its transport-size bound. A rejected request has no server preparation slot; retrying the exact original POST after correcting the cause preserves the deterministic request identity. GET never creates it.

For a known cloud Submission whose archive is not published, `GET /api/submissions/{id}/artifacts` returns `409 ARTIFACT_NOT_PUBLISHED`; a missing Submission remains 404. This response does not request collection or replay training. Saved client status continues reading the other evidence when optional progress is unavailable, and still fails on authentication errors.

## API resource reference

Read the deployed service's method and path list from the `paths` object.
The sections below also cover routes that some releases omit from the schema.

```sh
ml-exp --json get /api/v2/openapi.json
```

### Discover, import and build

For [source imports](../rust/crates/server/src/sources/http.rs), send the
archive to `POST /api/source-imports/archive`. After a lost response, query
`GET /api/projects/{project}/source-imports/{archive_sha256}` before proceeding.
Read the frozen source at `GET /api/projects/{project}/sources/{source_id}`.

Keep secrets out of the archive. Admission can accept files named `.env.local`
or `keys/model.bin`. See the [source path tests](../rust/crates/core/src/sources.rs).
A READY image keeps its worker. An unbuilt recipe that no longer matches the
builder needs [new preparation](builds.md).

### Data and server preparation

Use the exact [multipart paths and resume rules](data.md#native-http-endpoints),
including zero-based part numbers. Completion establishes destination durability,
not GPU training.
Slurm target-backed assets do not provide client archive downloads;
approved OSS datasets have a separate signed-download route. Do not use output
routes to retrieve datasets.

### Freeze, review and submit

After HTTP 202, poll the returned identity. Prepare again when review expires.
Reconcile uncertain effects before any new submission. A retry creates another
Attempt of the same Run. Use a new Run to change the source or parameters.

### Read evidence and retrieve results

Use the exact Attempt ID for logs, metrics and checkpoint receipts.
The log and metric routes use `RUN::ATTEMPT` as the identity. Repeat the
`name` parameter to select multiple [metrics](metrics.md).
Check the [archive and retention rules](recovery.md#checkpoint-copies-and-the-state-purge)
before removing any state.

`POST /api/submissions/{action}/sync` can start a zero-GPU collector.
For a lost reply follow [CPU sync recovery](recovery.md#native-cpu-sync-recovery).
`POST /api/submissions/{action}/download-ticket` returns a short-lived signed
part URL. Send no API token on the signed object GET. A download ticket may carry `crc64`, the
CRC-64/XZ (OSS's `x-oss-hash-crc64ecma`) of that part as its uploader computed it; check
each part against it when present. Then validate archive and file hashes, and follow
the ticket's acknowledgement contract. The server publishes a result archive, or marks
a directly uploaded dataset `ARCHIVED`, after comparing OSS's size and CRC-64 of each
part with the uploader's (`HEAD` only); it trusts the uploader's SHA256 values, and
consumers re-verify before use. See [result archive verification](recovery.md#how-a-result-archive-is-verified)
and [direct dataset uploads](data.md#how-a-direct-upload-is-verified). Signed URLs are temporary;
do not treat them as artifact identities. Download ACK can release the server
archive; it does not delete checkpoints or the metric journal.

A scheduler terminal state does not prove training/result success. Empty delayed
logs, missing files or a 404 are not proof that backend storage is empty.
Provider diagnostics are bound to the original job; refreshing submits no training.
For incomplete archives, repair and other recovery options see [recovery](recovery.md).
Internal launch/data/checkpoint/record transfer routes use narrow worker
capabilities, not the administrative client token. A cloud worker whose launch fails
posts one `{"message": "..."}` (at most 4 KiB, else 413) to
`POST /api/worker-exchange/{project}/{run}/{attempt}/startup-failure` with its Attempt
capability. The server redacts the text, makes it one line of at most 1000 characters
and keeps only the latest report, with its receive time, beside the Attempt's other
cloud state. It answers `{"recorded": true}`, or `{"recorded": false}` once the Attempt
has sent a worker packet, after which reports are ignored and none is shown. A report
changes no Run state and starts no retry. Scientific evaluation uses an
ordinary Run with checkpoint/data/protocol inputs, not a project-specific metric
or research-question prerequisite.
