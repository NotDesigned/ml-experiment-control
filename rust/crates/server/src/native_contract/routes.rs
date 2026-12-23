//! Routes of datasets, debug machines and workers.
use super::*;

/// Datasets, debug machines and administration.
pub(super) fn dataset_paths(insert: &mut Insert<'_>, empty: &Value, confirmation: &Value) {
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
        Some(confirmation.clone()),
    );
}

/// Worker exchange, retained state and continuation.
pub(super) fn worker_paths(insert: &mut Insert<'_>, empty: &Value) {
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
