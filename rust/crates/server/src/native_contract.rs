//! Documentation of the new native boundaries, kept beside the HTTP shells.
use serde_json::{Value, json};
fn object(required: &[&str], properties: Value) -> Value {
    json!({"type":"object","additionalProperties":false,"required":required,"properties":properties})
}
fn parameters(path: &str) -> Vec<Value> {
    let mut result = Vec::new();
    for name in path
        .split('/')
        .filter_map(|s| s.strip_prefix('{').and_then(|s| s.strip_suffix('}')))
    {
        result.push(json!({"in":"path","name":name,"required":true,"schema":{"type":"string"}}));
    }
    result
}
fn operation(path: &str, description: &str, body: Option<Value>) -> Value {
    let mut value = json!({"description":description,"parameters":parameters(path),"responses":{
        "200":{"description":"Bounded result for the exact identity; availability and diagnostic fields remain independent"},
        "401":{"description":"Authentication required"},"403":{"description":"Disabled by operator"},
        "404":{"description":"Identity not found"},"409":{"description":"Frozen identity, state or effect cannot be confirmed; inspect the original record"},
        "410":{"description":"Object released or administratively retired"},"422":{"description":"Invalid request"},
        "429":{"description":"Local capacity full"},
        "501":{"description":"Capability is not configured"},"503":{"description":"Effect or provider observation unavailable; original evidence retained"}}});
    if let Some(schema) = body {
        value["requestBody"] =
            json!({"required":true,"content":{"application/json":{"schema":schema}}});
    }
    if path.starts_with("/api/worker-exchange/") {
        value["security"] = json!([{"attemptCapability":[]}]);
    } else if path.starts_with("/api/dataset-exchange/") {
        value["security"] = json!([{"datasetCapability":[]}]);
    }
    value
}
pub(crate) fn extend(document: &mut Value) {
    document["components"]["securitySchemes"]["attemptCapability"] = json!({"type":"http","scheme":"bearer","description":"Exact Attempt capability; cannot authenticate ordinary client or administrative routes"});
    document["components"]["securitySchemes"]["datasetCapability"] = json!({"type":"http","scheme":"bearer","description":"Exact Project/executor/asset and download-or-READY capability; never the API token"});
    let scheduling = object(
        &[],
        json!({"allocation":{"type":"string","enum":["auto","guaranteed","allow_idle","idle_only"],"default":"guaranteed"},"priority":{"type":"integer","minimum":1,"maximum":9,"default":5}}),
    );
    let mut run=document["paths"]["/api/projects/{project}/runs"]["post"]["requestBody"]["content"]["application/json"]["schema"].clone();
    run["properties"]["scheduling"] = scheduling;
    run["properties"]["env"] = json!({"type":"object","additionalProperties":{"type":"string"},"description":"Frozen per-Run environment. Platform directory, identity and ML_EXPD_ variables are reserved. Store credentials separately."});
    run["properties"]["code_source_id"] = json!({"type":"string","description":"Optional, on an executor whose capabilities list code_delivery: PAI, or Slurm with a delivery root. Code delivered to each Attempt, or once to a Slurm cluster's shared storage, and used as its working directory, instead of the code in the image. At most 64 MiB; not with data_preparation."});
    run["properties"]["resume_from"] = object(
        &["run_id", "checkpoint_id"],
        json!({"run_id":{"type":"string"},"attempt_id":{"type":"string","description":"Optional: the server fills in the Attempt that registered checkpoint_id, and the Run freezes it. Given, it must be that Attempt."},"checkpoint_id":{"type":"string"}}),
    );
    document["paths"]["/api/projects/{project}/runs"]["post"]["requestBody"]["content"]["application/json"]
        ["schema"] = run.clone();
    // Inline runtime definitions supply runtime_id during resolution; the
    // ordinary standalone Run endpoint still requires it explicitly.
    run["required"]
        .as_array_mut()
        .expect("Run required fields")
        .retain(|v| v != "runtime_id");
    let definition = object(
        &["source_id", "executor", "base_image", "dockerfile"],
        json!({
        "source_id":{"type":"string"},"executor":{"type":"string"},"base_image":{"type":"string","description":"Digest-pinned base"},"dockerfile":{"type":"string"}}),
    );
    let confirmation = object(&["confirmation"], json!({"confirmation":{"type":"string"}}));
    let empty = object(&[], json!({}));
    let approval = object(
        &[],
        json!({"max_gpu_hours":{"type":"number","default":0,"description":"Optional cost metadata; not a submission limit"},"reason":{"type":"string","default":""}}),
    );
    let paths = document["paths"].as_object_mut().expect("OpenAPI paths");
    let mut insert = |path: &str, method: &str, description: &str, body: Option<Value>| {
        let row = paths.entry(path.to_owned()).or_insert_with(|| json!({}));
        row[method] = operation(path, description, body);
    };
    insert(
        "/api/submissions/{identity}/progress",
        "get",
        "Read retained worker phase and input delivery evidence for one Submission; no provider query. A Scheduler state or absent report does not prove training started.",
        None,
    );
    insert(
        "/api/experiments/{project}/{run}/submissions",
        "get",
        "List the current Attempt's Submission for clients without saved state; no provider query.",
        None,
    );
    insert(
        "/api/worker-exchange/{project}/{run}/{attempt}/package",
        "get",
        "Read the same frozen launch JSON using its existing exact Attempt capability; no provider query or state mutation.",
        None,
    );
    insert(
        "/api/worker-exchange/{project}/{run}/{attempt}/code",
        "get",
        "List the code source frozen in this Attempt, with each file's size and SHA256, using its exact Attempt capability; no state mutation.",
        None,
    );
    insert(
        "/api/worker-exchange/{project}/{run}/{attempt}/code-content",
        "get",
        "Read the files of the code source frozen in this Attempt, one after another in the order of its code listing, using its exact Attempt capability; no state mutation.",
        None,
    );
    insert(
        "/api/worker-exchange/{project}/{run}/{attempt}/worker",
        "get",
        "Read the worker program frozen in this Attempt, whose hash its package names, using its exact Attempt capability; no state mutation.",
        None,
    );
    insert(
        "/api/worker-exchange/{project}/{run}/{attempt}/status",
        "get",
        "Read only accepted exchange/artifact stage booleans using this exact Attempt capability; never refresh or write.",
        None,
    );
    for path in [
        "/api/submissions/{action}/sync/{request}/diagnostic",
        "/api/projects/{project}/datasets/{executor}/{asset}/publications/{request}/diagnostic",
    ] {
        insert(
            path,
            "get",
            "Read retained diagnostic evidence only; no provider query or job creation.",
            None,
        );
        insert(
            path,
            "post",
            "Create or observe one persisted 0GPU/2CPU/4GiB/300s diagnostic under the original lineage, CPFS mounted read-only. No worker replay, archive publication or automatic recovery.",
            Some(empty.clone()),
        );
    }
    insert(
        "/api/runs/{project}/{run}/attempts/{attempt}/provider-diagnostics/refresh",
        "post",
        "Explicitly ask the provider for one Attempt's reason, pods, events and bounded log tail (optional lines=1..2000). Read-only at the provider; nothing is stored.",
        Some(empty.clone()),
    );
    insert(
        "/api/runs/{project}/{run}/attempts/{attempt}/derived-metrics",
        "post",
        "Append one complete post-hoc JSONL file of metric records to an Attempt whose Run has ended, as a separate derived batch with its SHA256 and submission time. At most 5000 records and 2 MiB; names must differ from the Attempt's training-time metrics. The training journal and result archive are unchanged. The same SHA256 again returns the same batch and adds nothing. The W&B publisher adds each record to the same W&B Run marked ml_expd/source=derived, then finishes it again.",
        Some(object(
            &["sha256", "records", "confirmation"],
            json!({"sha256":{"type":"string","description":"Lowercase SHA256 of the UTF-8 records text"},"records":{"type":"string","description":"The JSONL file: one record per line with name, value and unit"},"confirmation":{"type":"string","description":"APPEND {project}/{run}/{attempt}"}}),
        )),
    );
    insert(
        "/api/runs/{project}/{run}/workspace-sync",
        "post",
        "Queue the confirmed W&B group panels from this Run. Inspect progress and the view link with Run tracking.",
        Some(empty.clone()),
    );
    insert(
        "/api/runs/{project}/{run}/attempts/{attempt}/wandb-rebuilds",
        "post",
        "Publish one Attempt again to a new W&B Run, from its training journal and derived batches in sequence order, without every observation whose metric name is in the exclusion list (one full name per line, at most 5000 names and 256 KiB). Only an Attempt whose Run ended and whose W&B Run holds every record and is finished. The scope is bound to the new W&B id, made from the old id and the list's SHA256; the old W&B Run is never changed or deleted. The list of the latest rebuild again returns it and changes nothing; another list starts another rebuild from the current id. The list, its SHA256, both ids and the excluded names with their counts are kept and shown by the Run's tracking status. The training journal, derived batches and result archive are unchanged.",
        Some(object(
            &["sha256", "names", "confirmation"],
            json!({"sha256":{"type":"string","description":"Lowercase SHA256 of the UTF-8 names text"},"names":{"type":"string","description":"The exclusion list: one full metric name per line; blank lines are ignored"},"confirmation":{"type":"string","description":"REBUILD {project}/{run}/{attempt}"}}),
        )),
    );
    insert(
        "/api/projects/{project}/datasets/{executor}/{asset}/publications/{request}/provider-diagnostics/refresh",
        "post",
        "Explicitly ask the provider for the reason, pods, events and bounded log tail (optional lines=1..2000) of one data copy and its read-only diagnostic. Read-only at the provider; nothing is stored.",
        Some(empty.clone()),
    );
    insert(
        "/api/submissions/{identity}/renew",
        "post",
        "Explicitly replace an expired never-started gate under one durable request ID. Preserve Run/Attempt, resources, budget and scheduler token; return a PREPARED replacement with a fresh gate. Possible prior effects block renewal.",
        Some(object(
            &["request_id", "confirmation"],
            json!({"request_id":{"type":"string"},"confirmation":{"type":"string"}}),
        )),
    );
    insert(
        "/api/projects/{project}/dataset-aliases",
        "get",
        "List project-scoped dataset aliases mapping short names to immutable asset.<sha256> identities; no provider query",
        None,
    );
    insert(
        "/api/projects/{project}/dataset-aliases",
        "post",
        "Bind or remove a project-scoped dataset alias pointing to an immutable asset.<sha256> identity",
        Some(object(
            &["alias", "asset_id"],
            json!({"alias":{"type":"string"},"asset_id":{"type":["string","null"]}}),
        )),
    );
    insert(
        "/api/projects/{project}/datasets/{executor}",
        "get",
        "List retained immutable dataset identities and upload/cache readiness; no payload read or provider request. ARCHIVED means uploaded bytes are verified, not that the backend cache is READY.",
        None,
    );
    insert(
        "/api/executors",
        "get",
        "Configured backend capabilities; no credentials, private paths or implicit provider query",
        None,
    );
    insert(
        "/api/backends/{executor}/capacity",
        "get",
        "Cached capacity with original observation time; UNKNOWN or STALE is not a free-GPU guarantee",
        None,
    );
    insert(
        "/api/backends/{executor}/capacity/refresh",
        "post",
        "Read provider allocation/quota evidence into the cache; no scheduler mutation",
        Some(empty.clone()),
    );
    insert(
        "/api/projects/{project}/runtimes",
        "get",
        "List native Runtime records belonging to this Project",
        None,
    );
    insert(
        "/api/projects/{project}/runtimes",
        "post",
        "Freeze a native Dockerfile recipe; does not start a build",
        Some(definition.clone()),
    );
    insert(
        "/api/projects/{project}/runtimes/{runtime}",
        "get",
        "Read immutable recipe and retained build state",
        None,
    );
    for action in ["execute", "reconcile", "materialize"] {
        insert(
            &format!("/api/projects/{{project}}/runtimes/{{runtime}}/{action}"),
            "post",
            "Explicit native image operation; reconcile observes the original publication without a second builder",
            Some(if action == "execute" {
                confirmation.clone()
            } else {
                empty.clone()
            }),
        );
    }
    for view in ["logs", "progress"] {
        insert(
            &format!("/api/projects/{{project}}/runtimes/{{runtime}}/{view}"),
            "get",
            "Bounded redacted build evidence",
            None,
        );
    }
    insert(
        "/api/projects/{project}/experiment-preparations",
        "post",
        "Freeze one experiment configuration and deterministic recovery slot; no training authorization",
        Some(object(
            &["request_id", "run"],
            json!({"request_id":{"type":"string"},"run":run,"runtime":{"anyOf":[definition,{"type":"null"}]},"approval":approval}),
        )),
    );
    insert(
        "/api/projects/{project}/experiment-preparations/{identity}",
        "get",
        "Read retained preparation evidence; does not advance preparation",
        None,
    );
    insert(
        "/api/projects/{project}/experiment-preparations/{identity}/continue",
        "post",
        "Advance original environment/data preparation and prepare an ordinary Submission; does not authorize training",
        Some(confirmation.clone()),
    );
    insert(
        "/api/projects/{project}/experiment-preparations/{identity}/auto-submit",
        "post",
        "Authorize server-side automatic completion and single idempotent scheduler submission once the runtime environment is READY",
        Some(confirmation.clone()),
    );
    insert(
        "/api/projects/{project}/datasets/{executor}/{asset}/download-ticket",
        "post",
        "Obtain a short-lived direct object part URL; full verification belongs to the client; no ACK or deletion",
        Some(object(
            &["part"],
            json!({"part":{"type":"integer","minimum":0}}),
        )),
    );
    let direct_part = object(
        &["part", "sha256", "crc64"],
        json!({"part":{"type":"integer","minimum":0},"sha256":{"type":"string"},
            "crc64":{"type":"integer","minimum":0,"description":"CRC-64/XZ of the part's bytes, which OSS reports as x-oss-hash-crc64ecma"}}),
    );
    insert(
        "/api/projects/{project}/datasets/{executor}/{asset}/upload-ticket",
        "post",
        "Obtain a short-lived signed PUT for one part, which cannot overwrite an object. 422 DATASET_DIRECT_UPLOAD_UNSUPPORTED means this executor has no object store or the request has no crc64; send the parts through the server.",
        Some(direct_part.clone()),
    );
    insert(
        "/api/projects/{project}/datasets/{executor}/{asset}/part-uploaded",
        "post",
        "Record a part sent directly to the object store once a HEAD shows its exact size and that the object store's CRC-64 equals crc64; complete HEADs every part again and reads no byte",
        Some(direct_part),
    );
    insert(
        "/api/runs/{project}/{run}/preparation",
        "get",
        "Discover the retained experiment preparation before a Run exists; fall back to an existing submission. Multiple preparations require the saved exact ID. No provider or write operation.",
        None,
    );
    insert(
        "/api/submissions/{action}/sync/{request}",
        "get",
        "Read retained original/recovery CPU synchronization evidence only; no job creation, refresh or replay.",
        None,
    );
    insert(
        "/api/submissions/{action}/sync/{request}/retry",
        "post",
        "One explicit deterministic CPU recovery child under the original sync request; requires exact FAILED original job and terminal training evidence, retains all original ledgers. Repeated or uncertain replies observe the same child.",
        Some(object(
            &["expected_failed_job_id", "confirmation"],
            json!({"expected_failed_job_id":{"type":"string"},"confirmation":{"type":"string"}}),
        )),
    );
    insert(
        "/api/projects/{project}/datasets/{executor}/{asset}/publish",
        "post",
        "Prepare data on backend storage before training. PAI uses an existing READY runtime_id, 0GPU/2CPU/4GiB/3600s, verified OSS parts and personal CPFS. Never reports READY without a full verified receipt.",
        Some(object(
            &["request_id", "confirmation"],
            json!({"request_id":{"type":"string"},"confirmation":{"type":"string"},"runtime_id":{"type":["string","null"]}}),
        )),
    );
    insert(
        "/api/debug",
        "get",
        "Configured DSW profiles and retained machine state",
        None,
    );
    insert(
        "/api/debug",
        "post",
        "Create one owned SSH test machine with explicit bounded resources and lease",
        Some(object(
            &[
                "profile",
                "request_id",
                "ssh_public_key",
                "lease_seconds",
                "gpus",
                "cpus",
                "memory_gb",
            ],
            json!({
        "profile":{"type":"string"},"request_id":{"type":"string"},"ssh_public_key":{"type":"string","maxLength":8192},"lease_seconds":{"type":"integer","minimum":1,"description":"DSW maximum 14400 seconds; other profiles use provider limits"},"gpus":{"type":"integer","minimum":0},"cpus":{"type":"integer","minimum":1},"memory_gb":{"type":"integer","minimum":1}}),
        )),
    );
    insert(
        "/api/debug/{identity}",
        "get",
        "Retained machine and connection evidence; no provider operation",
        None,
    );
    for action in ["refresh", "stop", "delete"] {
        insert(
            &format!("/api/debug/{{identity}}/{action}"),
            "post",
            "Observe or stop the original owned machine; delete is DSW-only",
            Some(if action == "refresh" {
                empty.clone()
            } else {
                confirmation.clone()
            }),
        );
    }
    insert(
        "/api/admin/submissions/{action}/maintenance",
        "post",
        "Prepare scoped deletion after terminal scheduler and checkpoint dependency checks; does not remove payloads",
        Some(object(
            &["request_id", "selection"],
            json!({"request_id":{"type":"string"},"selection":{"oneOf":[object(&["kind"],json!({"kind":{"const":"outputs"}})),object(&["kind"],json!({"kind":{"const":"state"}})),object(&["kind","checkpoint_id"],json!({"kind":{"const":"checkpoint"},"checkpoint_id":{"type":"string"}}))]}}),
        )),
    );
    insert(
        "/api/admin/maintenance/{identity}",
        "get",
        "Read deletion plan, receipt and durable object release cursor",
        None,
    );
    insert(
        "/api/admin/maintenance/{identity}/execute",
        "post",
        "Execute original reviewed plan; never treats administrative deletion as download verification",
        Some(confirmation.clone()),
    );
    insert(
        "/api/admin/runs/{project}/{run}/retire",
        "post",
        "Retire a terminal Run and keep small audit evidence. Removes no bytes and later plans are refused, so run scoped cleanup first",
        Some(confirmation),
    );
    insert(
        "/api/worker-exchange/{project}/{run}/{attempt}",
        "post",
        "Commit a bounded, ordered worker packet before ACK; repeated packets are idempotent and a conflicting sequence is rejected",
        Some(object(
            &[
                "contract",
                "sequence",
                "previous_sha256",
                "package_sha256",
                "evidence",
                "history",
                "checkpoint",
            ],
            json!({
                "contract":{"const":"native-cloud-exchange.v1"},"sequence":{"type":"integer","minimum":1},
                "previous_sha256":{"type":["string","null"]},"package_sha256":{"type":"string"},
                "evidence":{"type":"object"},"history":{"type":["object","null"]},"checkpoint":{"type":["object","null"]},
                "inputs":{"type":"array","items":{"type":"object"}},"checkpoint_error":{"enum":["CHECKPOINT_VERIFICATION_FAILED",null]}
            }),
        )),
    );
    insert(
        "/api/worker-exchange/{project}/{run}/{attempt}/startup-failure",
        "post",
        "Keep a worker's report of why it could not start, redacted and clipped, as evidence only. The latest report replaces an earlier one; it is ignored once this Attempt has sent a worker packet. It changes no Run state and starts no retry",
        Some(object(
            &["message"],
            json!({"message":{"type":"string","minLength":1,"description":"One line; the whole body is at most 4 KiB"}}),
        )),
    );
    insert(
        "/api/worker-exchange/{project}/{run}/{attempt}/exec-output",
        "post",
        "Receive streamed stdout/stderr lines and exit code from an ephemeral zero-GPU exec launcher before pod teardown",
        Some(object(
            &["lines"],
            json!({
                "lines":{"type":"array","items":{"type":"string"}},
                "exit_code":{"type":["integer","null"]},
                "finished":{"type":"boolean"}
            }),
        )),
    );
    insert(
        "/api/worker-exchange/{project}/{run}/{attempt}/datasets/{asset}/{part}",
        "post",
        "Return a short-lived URL for one frozen input part; no API payload spooling",
        Some(empty.clone()),
    );
    insert(
        "/api/worker-exchange/{project}/{run}/{attempt}/artifacts",
        "post",
        "Prepare verified result metadata, obtain a part upload ticket or complete publication: the server HEADs every part and requires the object store's size and x-oss-hash-crc64ecma to match part_crc64, and reads no byte. A worker that sends no part_crc64 predates this, and the server reads its archive back. Independent from training completion",
        Some(object(
            &["package_sha256", "operation"],
            json!({"package_sha256":{"type":"string"},"operation":{"oneOf":[
                object(&["kind","bundle"],json!({"kind":{"const":"prepare"},"bundle":{"type":"object"}})),
                object(&["kind","part"],json!({"kind":{"const":"ticket"},"part":{"type":"integer","minimum":0}})),
                object(&["kind"],json!({"kind":{"const":"complete"},"part_crc64":{"type":"array","items":{"type":"integer","minimum":0},"description":"CRC-64/XZ of each part the worker sent, in part order"}}))
            ]}}),
        )),
    );
    insert(
        "/api/worker-exchange/{project}/{run}/{attempt}/checkpoints",
        "post",
        "Object-store copies of this Attempt's registered checkpoints: list them with whether each has a verified copy, read one document, obtain write tickets for its parts, or complete it: the server HEADs every part, requires the object store's size and x-oss-hash-crc64ecma to match the worker's, requires the worker's file SHA256 values to be the registered ones, and records the receipt that makes the copy the checkpoint's authority. No checkpoint byte passes through the server. download returns read tickets for the verified copy of the checkpoint this Attempt restores. Independent from training; nothing is started or replayed",
        Some(object(
            &["package_sha256", "operation"],
            json!({"package_sha256":{"type":"string"},"operation":{"oneOf":[
                object(&["kind"],json!({"kind":{"const":"list"}})),
                object(&["kind","checkpoint_id"],json!({"kind":{"const":"document"},"checkpoint_id":{"type":"string"}})),
                object(&["kind","checkpoint_id","start"],json!({"kind":{"const":"upload"},"checkpoint_id":{"type":"string"},"start":{"type":"integer","minimum":0}})),
                object(&["kind","checkpoint_id","part_crc64","file_sha256"],json!({"kind":{"const":"complete"},"checkpoint_id":{"type":"string"},"part_crc64":{"type":"array","items":{"type":"integer","minimum":0},"description":"CRC-64/XZ of each part the worker sent, in part order"},"file_sha256":{"type":"array","items":{"type":"string"},"description":"SHA256 of each file computed from the same bytes, in manifest order"}})),
                object(&["kind","start"],json!({"kind":{"const":"download"},"start":{"type":"integer","minimum":0}})),
                object(&["kind"],json!({"kind":{"const":"synced"},"description":"From a sync job of an Attempt whose worker never reported its end, after it delivered the current state and every copy is verified; kept only once the training job has ended"})),
                object(&["kind","checkpoint_id"],json!({"kind":{"const":"withdraw_vanished"},"checkpoint_id":{"type":"string"},"description":"Withdraw an unarchived intermediate checkpoint removed by training rolling retention when a strictly newer step is registered"}))
            ]}}),
        )),
    );
    insert(
        "/api/runs/{project}/{run}/attempts/{attempt}/purge-state",
        "post",
        "Remove one ended Attempt's state/ on backend storage now, through the backend's CPU job, under the conditions of the automatic purge without its delay: the scheduler job ended, its worker reported its end, published results are published, and every registered checkpoint has a verified object-store copy. A blocked request changes nothing and answers BLOCKED with blocked_by. outputs/ and checkpoint records are kept. Repeating it observes the same job",
        Some(object(
            &["confirmation"],
            json!({"confirmation":{"type":"string","description":"PURGE {project}/{run}/{attempt}, PURGE UNFINISHED {project}/{run}/{attempt} (after sync), or PURGE DISCARD {project}/{run}/{attempt} to force-discard unsynced state/ of an ended Attempt"}}),
        )),
    );
    insert(
        "/api/runs/{project}/{run}/attempts/{attempt}/keep-state",
        "post",
        "Hold or release automatic state/ purge for one Attempt while preserving explicit purge-state",
        Some(object(
            &["keep_state"],
            json!({"keep_state":{"type":"boolean"}}),
        )),
    );
    insert(
        "/api/storage",
        "get",
        "Summarize backend state/ storage inventory across Projects and Attempts (LIVE, ACTIVE, PURGE_PENDING, PURGED), worker-reported state bytes, pins, and checkpoint archive policy",
        None,
    );
    insert(
        "/api/runs/{project}/{run}/continue-run",
        "post",
        "Author an idempotent continuation Run from a terminal cloud Run with updated GPU/walltime/allocation overrides, reusing its built Runtime and inheriting state/",
        Some(object(
            &[],
            json!({
                "new_run_id":{"type":["string","null"]},
                "gpus":{"type":["integer","null"],"minimum":1},
                "cpus":{"type":["integer","null"],"minimum":1},
                "memory_gb":{"type":["integer","null"],"minimum":1},
                "walltime_seconds":{"type":["integer","null"],"minimum":1},
                "allocation":{"type":["string","null"],"enum":["auto","guaranteed","allow_idle","idle_only",null]},
                "priority":{"type":["integer","null"],"minimum":1,"maximum":9},
                "retry_on_preempt":{"type":["integer","null"],"minimum":0,"maximum":20},
                "max_continuations":{"type":["integer","null"],"minimum":0,"maximum":50},
                "drain_grace_seconds":{"type":["integer","null"],"minimum":10,"maximum":3600},
                "stall_timeout_seconds":{"type":["integer","null"],"minimum":60,"maximum":86400},
                "min_gpus":{"type":["integer","null"],"minimum":1},
                "fallback_timeout_seconds":{"type":["integer","null"],"minimum":15,"maximum":86400},
                "target_gpus":{"type":["integer","null"],"minimum":1,"maximum":1024},
                "checkpoint_id":{"type":["string","null"]},
                "code_source_id":{"type":["string","null"]},
                "executor":{"type":["string","null"]},
                "runtime_id":{"type":["string","null"]},
                "command":{"type":["array","null"],"items":{"type":"string"}},
                "overrides":{"type":"array","items":{"type":"string"}},
                "env":{"type":"object","additionalProperties":{"type":"string"}},
                "new_wandb_run":{"type":"boolean"}
            }),
        )),
    );
    insert(
        "/api/worker-exchange/{project}/{run}/{attempt}/maintenance",
        "post",
        "Receive the exact reviewed maintenance receipt; it cannot authorize another deletion plan",
        Some(object(
            &[
                "contract",
                "plan_sha256",
                "plan_id",
                "identity",
                "paths",
                "status",
            ],
            json!({
                "contract":{"const":"native-storage-maintenance.v1"},"plan_sha256":{"type":"string"},"plan_id":{"type":"string"},
                "identity":{"type":"object"},"paths":{"type":"array","items":{"type":"string"}},"status":{"const":"REMOVED"}
            }),
        )),
    );
    insert(
        "/api/dataset-exchange/{project}/{executor}/{asset}/{operation}",
        "post",
        "Data-only capability: operation is a canonical zero-based part number with an empty body, or ready with the complete verified dataset receipt",
        Some(json!({"type":"object"})),
    );
}
