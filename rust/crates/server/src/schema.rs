//! The OpenAPI document.
use super::*;

pub(super) fn schema_document() -> serde_json::Value {
    let parameter = |name: &str| json!({"$ref":format!("#/components/parameters/{name}")});
    let operation = |description: &str, parameters: Vec<serde_json::Value>| {
        json!({"get":{"description":description,"parameters":parameters,"responses":{
            "200":{"description":"Bounded read-only observation; diagnostics distinguish missing and unavailable evidence"},
            "401":{"description":"Bearer authentication required"},
            "404":{"description":"Exact configured identity is unavailable"},
            "409":{"description":"Evidence, deletion fence or journal identity cannot be validated"},
            "413":{"description":"Evidence history or response exceeds its explicit read budget"},
            "422":{"description":"Invalid identity or query"},
            "429":{"description":"Four read operations are already in flight; retry later"},
            "501":{"description":"Isolated read configuration is not enabled"},
            "504":{"description":"Observation deadline elapsed; blocking filesystem I/O may still finish"}
        }}})
    };
    let exact = || vec![parameter("project"), parameter("identity")];
    let run = || vec![parameter("project"), parameter("run")];
    let query = |name: &str, schema: serde_json::Value, description: &str| json!({"in":"query","name":name,"schema":schema,"description":description});
    let mut logs = exact();
    logs.extend([
        query(
            "stream",
            json!({"type":"string","enum":["both","stdout","stderr"],"default":"both"}),
            "Select captured log streams",
        ),
        query(
            "lines",
            json!({"type":"integer","minimum":1,"maximum":10000,"default":80}),
            "Maximum returned lines per stream; bounded source tails report truncation",
        ),
    ]);
    let mut metrics = exact();
    metrics.extend([
        query("max_points", json!({"type":"integer","minimum":1,"default":2000}), "Maximum downsampled output points; validation precedes filtering"),
        json!({"in":"query","name":"name","style":"form","explode":true,"schema":{"type":"array","items":{"type":"string"}},"description":"Repeat to select exact record metric names"})
    ]);
    let mut collection = run();
    collection.push(parameter("attempt"));
    let mut document = json!({"openapi":"3.1.0", "info":{"title":"ML-Expd native API", "version":env!("CARGO_PKG_VERSION"),
    "description":"Experiment GETs only observe approved evidence. Explicit project lifecycle POSTs update their dedicated registry ledger. Separately configured native submissions can prepare, execute once and reconcile the original owned job. The optional artifact path explicitly collects backend results, streams exact archives and accepts verified ACKs; original outputs and checkpoints remain. Collection JSON alone never establishes download availability."},
    "components":{"securitySchemes":{"bearer":{"type":"http","scheme":"bearer"}},"parameters":{
        "project":{"in":"path","name":"project","required":true,"schema":{"type":"string"}},
        "run":{"in":"path","name":"run","required":true,"schema":{"type":"string"}},
        "attempt":{"in":"path","name":"attempt","required":true,"schema":{"type":"string","pattern":"^attempt-[0-9]{3,}$"}},
        "submission":{"in":"path","name":"identity","required":true,"schema":{"type":"string","pattern":"^action-[a-f0-9]{16}$"}},
        "identity":{"in":"path","name":"identity","required":true,"schema":{"type":"string"},"description":"Exact Run::Attempt identity, e.g. train::attempt-001"}
    }},"security":[{"bearer":[]}],"paths":{
        "/api/feedback":{"get":{"responses":{"200":{"description":"Feedback grouped by signature"}}},"post":{"responses":{"200":{"description":"Record sanitized feedback and return its ID and count"}}}},
        "/api/health":{"get":{"description":"Authenticated health with active project count","responses":{"200":{"description":"Enabled capabilities and incomplete training readiness"},"401":{"description":"Authentication required"},"409":{"description":"Project lifecycle evidence is unavailable"},"429":{"description":"Local observation concurrency is full"},"504":{"description":"Observation deadline elapsed; underlying I/O can continue"}}}},
        "/api/readiness":operation("Readiness; training stays INCOMPLETE until acceptance evidence exists",vec![]),
        "/api/observer":operation("Local background observer progress and sanitized failure; never performs a provider query",vec![]),
        "/api/runs/{project}/{run}/tracking":operation("Frozen W&B and MLflow destinations and local publication cursors; never queries external services or creates a binding",run()),
        "/api/v2/openapi.json":operation("This static contract",vec![]),
        "/api/projects":operation("List only configured projects, without filesystem paths or private configuration",vec![]),
        "/api/runs/{project}":operation("Compact project-wide Run overview using retained local scheduler and metric evidence; never queries external providers",vec![parameter("project"),json!({"in":"query","name":"limit","schema":{"type":"integer","minimum":1,"maximum":500,"default":30}}),json!({"in":"query","name":"include_expired","description":"Include unconfirmed claims at least 24 hours old. Explicit unconfirmed queries include them by default.","schema":{"type":"boolean"}}),json!({"in":"query","name":"state","schema":{"type":"string"}}),json!({"in":"query","name":"prefix","schema":{"type":"string"}}),json!({"in":"query","name":"group","schema":{"type":"string"}}),json!({"in":"query","name":"executor","schema":{"type":"string"}})]),
        "/api/active-runs":operation("Cross-project active Run overview and per-executor resource usage summary using retained local evidence; never queries external providers",vec![json!({"in":"query","name":"limit","schema":{"type":"integer","minimum":1,"maximum":500,"default":50}}),json!({"in":"query","name":"include_expired","description":"Include unconfirmed claims at least 24 hours old. Explicit unconfirmed queries include them by default.","schema":{"type":"boolean"}}),json!({"in":"query","name":"state","schema":{"type":"string"}}),json!({"in":"query","name":"group","schema":{"type":"string"}}),json!({"in":"query","name":"executor","schema":{"type":"string"}}),json!({"in":"query","name":"project","schema":{"type":"string"}})]),
        "/api/submissions/{identity}":operation("Read one committed Submission from existing Action storage; never repairs or submits",vec![parameter("submission")]),
        "/api/runs/{project}/{run}":operation("Current explicitly bound Attempt and independent evidence layers; missing scheduler evidence is unknown",run()),
        "/api/runs/{project}/{run}/attempts":operation("Verified Attempt manifests; no latest-attempt guessing",run()),
        "/api/runs/{project}/{run}/attempts/{attempt}/collection":operation("Read process completion separately from unobserved artifact publication; never starts collection",collection),
        "/api/attempts/{project}/{identity}/show":operation("Exact Attempt metadata and evidence provenance",exact()),
        "/api/attempts/{project}/{identity}/logs":operation("Exact Attempt bounded captured log tails with source diagnostics",logs),
        "/api/attempts/{project}/{identity}/metrics":operation("Exact Attempt scientific metrics; truncated raw history is PARTIAL, oversized canonical journal is refused",metrics)
    }});
    let revision = json!({"type":["integer","null"],"minimum":0,"maximum":u64::MAX,"description":"Optional exact registry revision for compare-and-set; null omits the precondition"});
    let lifecycle_body = json!({"type":"object","additionalProperties":false,"properties":{"reason":{"type":"string","maxLength":4000,"default":""},"expected_revision":revision}});
    let source = json!({"type":"object","additionalProperties":false,"required":["manifest_path"],"properties":{"kind":{"type":"string","enum":["daemon_path"],"default":"daemon_path"},"manifest_path":{"type":"string","minLength":1,"maxLength":4096}}});
    let register_body = json!({"type":"object","additionalProperties":false,"properties":{
        "project_file":{"type":["string","null"],"minLength":1,"maxLength":4096},
        "source":{"anyOf":[source,{"type":"null"}]},"expected_revision":revision},
        "oneOf":[{"required":["project_file"],"properties":{"project_file":{"type":"string"}}},{"required":["source"],"properties":{"source":{"type":"object"}}}]});
    let post = |description: &str, body: serde_json::Value, parameters: Vec<serde_json::Value>| {
        json!({"post":{
        "description":description,"parameters":parameters,"requestBody":{"required":true,"description":"Strict JSON mapping; at most 64 KiB","content":{"application/json":{"schema":body}}},
        "responses":{"200":{"description":"Durable operation result with the original identity and state"},"401":{"description":"Bearer authentication required"},"403":{"description":"Operation is disabled by the operator"},"404":{"description":"Exact configured identity is unavailable"},"409":{"description":"Operation state conflict, binding mismatch or invalid durable evidence"},"413":{"description":"Request exceeds the 64 KiB body limit"},"422":{"description":"Invalid or unsupported request"},"429":{"description":"Local operation concurrency is full; no operation admitted"},"500":{"description":"Operation may have changed state, including after timeout or response failure; query the original identity before deciding whether to retry"},"501":{"description":"Operation was not explicitly configured"},"503":{"description":"Operation lock or transition context is unavailable"}}}})
    };
    let mlflow_schema = json!({"type":["object","null"],"additionalProperties":false,"properties":{"enabled":{"type":"boolean","default":true},"experiment":{"type":["string","null"]}}});
    let paths = document["paths"]
        .as_object_mut()
        .expect("static OpenAPI paths object");
    let create_project = post(
        "Create or confirm an active Project in the server's managed projects_root; idempotent when already active, accepts no client filesystem paths",
        json!({"type":"object","additionalProperties":false,"required":["project"],"properties":{"project":{"type":"string"},"title":{"type":["string","null"]}}}),
        vec![],
    );
    paths.get_mut("/api/projects").expect("/api/projects")["post"] = create_project["post"].clone();
    let mut register_local = post(
        "Register an explicit local execution; identical definition reuses the Run, no process or scheduler effects",
        json!({"type":"object","additionalProperties":false,"required":["run_id","execution_id"],"properties":{
            "run_id":{"type":"string"},"execution_id":{"type":"string","pattern":"^[0-9a-f]{32}$"},
            "metrics_schema":{"type":"object"},"evaluation":{"type":"object"},"parameters":{"type":"object"},
            "seed":{"type":"integer","minimum":0},"wandb":{"type":["object","null"]},"mlflow":mlflow_schema.clone()}}),
        vec![parameter("project")],
    );
    register_local["post"]["requestBody"]["description"] =
        json!("Strict local definition, normalized at most 64 KiB; HTTP body at most 128 KiB");
    paths.insert("/api/projects/{project}/local-runs".into(), register_local);
    paths.insert(
        "/api/local-runs/{project}/{run}".into(),
        operation(
            "Read durable local cursor and W&B/MLflow progress, process liveness remains unknown",
            run(),
        ),
    );
    let mut local_metrics = post(
        "Append the next canonical JSONL packet; exact replay returns the original receipt without duplicate events",
        json!({"type":"object","additionalProperties":false,"required":["execution_id","offset","previous_chain_sha256","bytes"],"properties":{
            "execution_id":{"type":"string","pattern":"^[0-9a-f]{32}$"},"offset":{"type":"integer","minimum":0},
            "previous_chain_sha256":{"type":"string","pattern":"^[0-9a-f]{64}$"},
            "bytes":{"type":"array","maxItems":65536,"items":{"type":"integer","minimum":0,"maximum":255}},
            "finish":{"enum":[null,"SUCCEEDED","FAILED","CANCELLED"]}}}),
        run(),
    );
    local_metrics["post"]["requestBody"]["description"] =
        json!("At most 64 KiB of raw JSONL input; encoded HTTP body at most 512 KiB");
    local_metrics["post"]["responses"]["413"] =
        json!({"description":"Encoded request body exceeds 512 KiB"});
    paths.insert(
        "/api/local-runs/{project}/{run}/metrics".into(),
        local_metrics,
    );

    let checkpoint_parameters = vec![
        parameter("project"),
        parameter("run"),
        json!({"name":"attempt","in":"path","required":true,"schema":{"type":"string","pattern":"^attempt-[0-9]{3,}$"}}),
    ];
    paths.insert(
        "/api/runs/{project}/{run}/attempts/{attempt}/archive-final".into(),
        post("Queue final checkpoint archival for a terminal legacy managed Slurm attempt",
        json!({"type":"object","additionalProperties":false,"required":["confirmation"],"properties":{"confirmation":{"type":"string"}}}),checkpoint_parameters.clone()),
    );
    paths.insert(
        "/api/runs/{project}/{run}/attempts/{attempt}/checkpoints".into(),
        operation(
            "Read registered backend checkpoint metadata; no remote file access",
            checkpoint_parameters.clone(),
        ),
    );
    paths.insert(
        "/api/runs/{project}/{run}/checkpoints".into(),
        operation(
            "Read the registered checkpoint metadata of the Run's current Attempt; the answer names that Attempt",
            vec![parameter("project"), parameter("run")],
        ),
    );
    paths.insert(
        "/api/runs/{project}/{run}/checkpoints/{checkpoint}".into(),
        operation(
            "Read one exact registered checkpoint of the Run in whichever Attempt registered it; the answer names that Attempt",
            vec![
                parameter("project"),
                parameter("run"),
                json!({"name":"checkpoint","in":"path","required":true,"schema":{"type":"string","pattern":"^checkpoint[.][0-9a-f]{64}$"}}),
            ],
        ),
    );
    let mut checkpoint = checkpoint_parameters;
    checkpoint.push(json!({"name":"checkpoint","in":"path","required":true,"schema":{"type":"string","pattern":"^checkpoint[.][0-9a-f]{64}$"}}));
    paths.insert(
        "/api/runs/{project}/{run}/attempts/{attempt}/checkpoints/{checkpoint}".into(),
        operation(
            "Read one exact registered checkpoint and provenance",
            checkpoint,
        ),
    );
    paths.insert(
        "/api/submissions/{identity}/artifacts".into(),
        operation(
            "Read exact native bundle and retention metadata; no backend payload read",
            vec![parameter("submission")],
        ),
    );
    let mut stream = operation(
        "Stream the exact backend tar with bounded memory and no API disk spool; this GET sends no ACK",
        vec![
            parameter("submission"),
            json!({"in":"path","name":"sha256","required":true,"schema":{"type":"string","pattern":"^[a-f0-9]{64}$"}}),
        ],
    );
    stream["get"]["responses"]["200"] = json!({"description":"Exact immutable archive; a truncated transfer is not verified","content":{"application/x-tar":{"schema":{"type":"string","format":"binary"}}}});
    stream["get"]["responses"]["410"] = json!({"description":"Generated archive released after verified ACK; original outputs and checkpoints remain"});
    stream["get"]["responses"]["503"] = json!({"description":"Backend stream unavailable or archive release still pending; no acknowledgement is inferred"});
    paths.insert(
        "/api/submissions/{identity}/artifacts/{sha256}".into(),
        stream,
    );
    paths.insert("/api/project-lifecycle".into(),operation("Observe the existing lifecycle registry and audit tail without repairing its pending journal",vec![]));
    paths.insert("/api/project-lifecycle/register".into(),post("Register one configured approved daemon manifest path; this does not discover arbitrary client paths or import a source tree",register_body,vec![]));
    paths.insert(
        "/api/project-lifecycle/unregister-all".into(),
        post(
            "Remove all daemon tracking registrations; research files, artifacts and jobs remain",
            lifecycle_body.clone(),
            vec![],
        ),
    );
    for action in ["pause", "resume", "archive", "restore", "unregister"] {
        paths.insert(
            format!("/api/project-lifecycle/{{project}}/{action}"),
            post(
                "Change daemon project tracking only; archive requires a nonempty reason",
                lifecycle_body.clone(),
                vec![parameter("project")],
            ),
        );
    }
    paths.insert("/api/runs/{project}/{run}/submission".into(),operation("Read the original native preparation slot after response loss; never creates an identity",run()));
    let data_parameters = || {
        vec![
            parameter("project"),
            json!({"in":"path","name":"executor","required":true,"schema":{"type":"string"}}),
        ]
    };
    let data_asset_parameters = || {
        let mut p = data_parameters();
        p.push(json!({"in":"path","name":"asset","required":true,"schema":{"type":"string","pattern":"^asset[.][a-f0-9]{64}$"}}));
        p
    };
    paths.insert("/api/projects/{project}/datasets/{executor}".into(),post("Create or reconcile the same immutable dataset on an explicitly configured gateway; no scheduler operation",
        json!({"type":"object","additionalProperties":false,"required":["sha256","archive_bytes","files"],"properties":{"sha256":{"type":"string"},"archive_bytes":{"type":"integer","minimum":1},"files":{"type":"array","items":{"type":"object","additionalProperties":false,"required":["path","bytes","sha256"],"properties":{"path":{"type":"string"},"bytes":{"type":"integer","minimum":0},"sha256":{"type":"string"}}}}}}),data_parameters()));
    paths.insert(
        "/api/projects/{project}/datasets/{executor}/{asset}".into(),
        operation(
            "Read cached durable dataset receipts; does not reverify backend bytes",
            data_asset_parameters(),
        ),
    );
    paths.insert("/api/projects/{project}/datasets/{executor}/{asset}/complete".into(),post("Verify and publish the existing backend dataset, then remove owned parts and archive; send an empty request body",json!({"type":"object","maxProperties":0}),data_asset_parameters()));
    paths.insert("/api/projects/{project}/datasets/{executor}/import-oss".into(),post("Start or reconcile one durable zero-GPU in-region OSS import; no payload relay or local disk spool",
        json!({"type":"object","additionalProperties":false,"required":["object_key","sha256","archive_bytes"],"properties":{"object_key":{"type":"string","maxLength":1024},"sha256":{"type":"string","pattern":"^[a-f0-9]{64}$"},"archive_bytes":{"type":"integer","minimum":1}}}),data_parameters()));
    let mut data_part = post(
        "Persist one exact zero-based part on the gateway; fixed 16 MiB maximum; no API disk spool",
        json!({"type":"string","format":"binary","maxLength":ml_exp_core::multipart::PART_BYTES}),
        {
            let mut p = data_asset_parameters();
            p.push(json!({"in":"path","name":"number","required":true,"schema":{"type":"integer","minimum":0,"maximum":ml_exp_core::multipart::MAX_PARTS - 1}}));
            p.push(json!({"in":"path","name":"sha256","required":true,"schema":{"type":"string"}}));
            p
        },
    );
    let mut part_operation = data_part
        .as_object_mut()
        .expect("operation object")
        .remove("post")
        .expect("post operation");
    part_operation["requestBody"]["content"] = json!({"application/octet-stream":{"schema":{"type":"string","format":"binary","maxLength":ml_exp_core::multipart::PART_BYTES}}});
    data_part["put"] = part_operation;
    paths.insert(
        "/api/projects/{project}/datasets/{executor}/{asset}/parts/{number}/{sha256}".into(),
        data_part,
    );
    paths.insert("/api/projects/{project}/runs".into(),post("Create one immutable standalone Run and first Attempt in an explicitly approved canonical root; never submits a scheduler job",
        json!({"type":"object","additionalProperties":false,"required":["run_id","runtime_id","executor","command","resources","walltime_seconds","seed"],"properties":{
            "run_id":{"type":"string"},"runtime_id":{"type":"string"},"executor":{"type":"string"},"command":{"type":"array","minItems":1,"maxItems":128,"items":{"type":"string"}},
            "resources":{"type":"object","additionalProperties":false,"required":["gpus","memory_gb"],"properties":{"gpus":{"type":"integer","minimum":1},"cpus":{"type":"integer","minimum":1,"default":8},"nodes":{"type":"integer","const":1,"default":1},"memory_gb":{"type":"integer","minimum":1}}},
            "walltime_seconds":{"type":"integer","minimum":1,"maximum":3600000},"seed":{"type":"integer"},"keep_state":{"type":"boolean","default":false},"auto_purge_state_on_success":{"type":"boolean","default":false},"checkpoint_glob":{"type":["string","null"]},"checkpoint_archive":{"type":["string","null"],"enum":["all","final","off",null]},"no_checkpoints":{"type":"boolean","default":false},"retry_on_preempt":{"type":"integer","minimum":0,"maximum":20,"default":0},"max_continuations":{"type":"integer","minimum":0,"maximum":50,"default":0},"drain_grace_seconds":{"type":["integer","null"],"minimum":10,"maximum":3600},"stall_timeout_seconds":{"type":["integer","null"],"minimum":60,"maximum":86400},"resume_state_from":{"type":"object","additionalProperties":false,"required":["run_id","attempt_id"],"properties":{"project":{"type":["string","null"]},"run_id":{"type":"string"},"attempt_id":{"type":"string"}}},"wandb":{"type":"object","additionalProperties":false,"properties":{"enabled":{"type":"boolean","default":true},"preparation_enabled":{"type":"boolean","default":false},"entity":{"type":["string","null"]},"project":{"type":["string","null"]},"resume_from":{"type":["string","null"]}}},"mlflow":mlflow_schema,"data":{"type":"array","maxItems":32,"items":{"type":"object","additionalProperties":false,"required":["name","asset_id"],"properties":{"name":{"type":"string"},"asset_id":{"type":"string"}}}},"parameters":{"type":"object"},"evaluation":{"type":"object"},"metrics_schema":{"type":"object"},"artifacts":{"type":"object","additionalProperties":false,"properties":{"required_files":{"type":"array","items":{"type":"string"},"maxItems":20000}}}}}),vec![parameter("project")]));
    paths.insert("/api/runs/{project}/{run}/submissions".into(),post("Prepare the first authored Run/Attempt with trusted source and materialized-image receipts; never submits a scheduler job",json!({"type":"object","additionalProperties":false,"properties":{"max_gpu_hours":{"type":"number","default":0},"reason":{"type":"string","default":""}}}),run()));
    for (name, description, body) in [
        (
            "history",
            "Ingest one bounded metrics page into the canonical local journal; persist events before advancing the exact Attempt cursor; never submits",
            json!({"type":"object","additionalProperties":false}),
        ),
        (
            "retry",
            "Append a new Attempt from an explicit checkpoint or full restart after exact terminal scheduler evidence; never submits",
            json!({"type":"object","additionalProperties":false,"oneOf":[{"required":["resume_from"]},{"required":["restart_from"]}],"properties":{"confirmation":{"type":"string","default":""},"max_gpu_hours":{"type":"number","default":0},"reason":{"type":"string"},"restart_from":{"type":"object","additionalProperties":false,"required":["run_id"],"properties":{"run_id":{"type":"string"},"attempt_id":{"type":"string","description":"Optional: the retried Attempt"}}},"resume_from":{"type":"object","additionalProperties":false,"required":["run_id","checkpoint_id"],"properties":{"run_id":{"type":"string"},"attempt_id":{"type":"string","description":"Optional: the server fills in the Attempt that registered checkpoint_id and freezes it; given, it must be that Attempt"},"checkpoint_id":{"type":"string"}}}}}),
        ),
        (
            "cancel",
            "Persist an exact owned-job cancellation intent and reconcile the helper cancel outbox; terminal observation is required for termination verification",
            json!({"type":"object","additionalProperties":false,"required":["confirmation"],"properties":{"confirmation":{"type":"string","pattern":"^CANCEL action-[a-f0-9]{16}$"}}}),
        ),
        (
            "execute",
            "Execute a ready prepared native Action once, recording an optional reason; response loss requires same-identity reconciliation",
            json!({"type":"object","additionalProperties":false,"required":["confirmation"],"properties":{"confirmation":{"type":"string","pattern":"^EXECUTE action-[a-f0-9]{16}$"},"reason":{"type":"string","maxLength":4000,"default":""}}}),
        ),
        (
            "reconcile",
            "Inspect the original helper ledger and owned scheduler evidence; never submits or replays",
            json!({"type":"object","additionalProperties":false}),
        ),
        (
            "refresh",
            "Read bounded exact-worker logs, metrics and process evidence into the local observation cache; never changes a Submission or provider job",
            json!({"type":"object","additionalProperties":false}),
        ),
        (
            "collect",
            "Collect completed process outputs on backend shared storage; never starts a training job",
            json!({"type":"object","additionalProperties":false}),
        ),
        (
            "acknowledge",
            "Acknowledge an exact fully verified download; optionally release only the generated backend archive",
            json!({"type":"object","required":["proof","release"],"properties":{"proof":{"type":"object"},"release":{"type":"boolean"}},"additionalProperties":false}),
        ),
        (
            "checkpoint",
            "Verify and seal the named complete generation on backend storage and register metadata only; never resubmits training",
            json!({"type":"object","additionalProperties":false}),
        ),
    ] {
        let mut operation = post(description, body, vec![parameter("submission")]);
        operation["post"]["requestBody"]["description"] =
            json!("Strict JSON mapping; at most 8 MiB including a complete download proof");
        operation["post"]["responses"]["413"]["description"] =
            json!("Request exceeds the 8 MiB body limit");
        operation["post"]["responses"]["200"]["description"] = json!(
            "Original native Submission, exact Run/Attempt, durable execution revision and retry advice"
        );
        operation["post"]["responses"]["500"]["description"] = json!(
            "Submission outcome is uncertain; query the original Run preparation or Submission before reconciliation; no automatic retry"
        );
        operation["post"]["responses"]["403"] =
            json!({"description":"Native scheduler execution is disabled by the operator"});
        if matches!(name, "collect" | "acknowledge") {
            operation["post"]["responses"]["200"]["description"] = json!(
                "Original Submission and its result state; cloud collection may have submitted a synchronization job, and an acknowledgement with release may have deleted the generated archive"
            );
            operation["post"]["responses"]["500"]["description"] = json!(
                "Outcome is uncertain: a synchronization job or an archive release may have happened; query the original Submission and reconcile; do not repeat execution"
            );
            operation["post"]["responses"]["503"] = json!({"description":"Result evidence is unavailable or the response is uncertain; original outputs and checkpoints are retained; query the original Submission before repeating"});
        }
        if matches!(name, "refresh" | "checkpoint") {
            operation["post"]["responses"]["200"]["description"] = json!(
                "Original Submission plus sampled worker phase and receive time; no Action or scheduler mutation"
            );
            operation["post"]["responses"]["500"]["description"] =
                json!("Observation response failed; no scheduler effect was requested");
            operation["post"]["responses"]["503"] = json!({"description":"Sample unavailable or cache response uncertain; accepted evidence retained; safe to query or repeat refresh"});
            operation["post"]["responses"]
                .as_object_mut()
                .expect("response mapping")
                .remove("403");
        }
        if name == "checkpoint" {
            operation["post"]["responses"]["200"]["description"] = json!(
                "Original Submission identity and registered checkpoint metadata; payload remains on backend storage; no scheduler operation"
            );
            operation["post"]["responses"]["503"] = json!({"description":"Ready marker or generation verification unavailable; prior registrations retained; query the checkpoint list before repeating registration"});
        }
        paths.insert(format!("/api/submissions/{{identity}}/{name}"), operation);
    }
    native_contract::extend(&mut document);
    document
}

pub(super) async fn schema() -> Json<serde_json::Value> {
    Json(schema_document())
}

pub(super) async fn unavailable(request: Request) -> Response {
    if request.uri().path().starts_with("/api/") {
        (
            StatusCode::NOT_IMPLEMENTED,
            [("x-ml-expd-error-code", "ENDPOINT_NOT_IMPLEMENTED")],
            Json(json!({"code":"ENDPOINT_NOT_IMPLEMENTED", "detail":"this server does not implement the endpoint"})),
        )
            .into_response()
    } else {
        StatusCode::NOT_FOUND.into_response()
    }
}
