//! Retries, evaluations and queued delivery.
use super::*;

#[test]
fn retry_accepts_a_project_found_under_the_projects_root() {
    let (mut d, service, first) = running_diagnostic();
    fail_diagnostic(&d);
    drop(service);
    let projects = d.f.root.path().join("projects");
    ml_exp_io::create_private_dir(&projects).unwrap();
    fs::rename(d.f.root.path().join("project"), projects.join("demo")).unwrap();
    d.f.settings.projects.clear();
    d.f.settings.projects_root = Some(projects.clone());
    d.f.source = Arc::new(sources::Service::open(&d.f.settings, None).unwrap());
    let restart = serde_json::from_value(json!({"restart_from":{"run_id":"diagnostic"}})).unwrap();
    d.service()
        .retry(&first, restart, NOW, &AtomicBool::new(false))
        .unwrap();
    assert!(
        projects
            .join("demo/runs/diagnostic/attempts/attempt-002/attempt.json")
            .is_file()
    );
}

pub(super) fn foreign_eval_source(f: &Fixture) -> Value {
    // Same registry, different approved project and distinct source contents.
    let project = f.root.path().join("other");
    fs::create_dir_all(project.join("runs")).unwrap();
    write(
        &project.join("project.json"),
        &json!({
            "schema_version":1,"project":"other","title":"Other","run_roots":["runs"]
        }),
    );
    let settings = read_config::Settings::from_json(
        &serde_json::to_vec(&json!({
            "schema_version":1,"registry_root":f.settings.registry_root,
            "projects":[{"project":"other","project_file":project.join("project.json"),
                         "run_roots":[project.join("runs")]}]
        }))
        .unwrap(),
    )
    .unwrap();
    let sources = sources::Service::open(&settings, None).unwrap();
    let tree = project.join("snapshot");
    fs::create_dir(&tree).unwrap();
    fs::write(tree.join("other.py"), "# Other snapshot").unwrap();
    let mut archive = ml_exp_client::sources::pack_directory(&tree).unwrap();
    let receipt = sources
        .publish("other", &mut archive.file, &archive.sha256, NOW)
        .unwrap();
    receipt["source_id"].clone()
}

#[tokio::test]
async fn attach_eval_exec_delivers_only_owned_code_and_mounts_the_requested_attempt() {
    let d = Delivering::new();
    let f = &d.f;
    let root = f.root.path();
    let service = d.service();
    let mut creation = creation_request(f);
    creation.code_source_id = Some(f.runtime.source_id.clone());
    service.create_run("demo", creation, NOW).unwrap();
    service
        .prepare("demo", "created", approval(), context(1))
        .unwrap();
    let run = root.join("project/runs/created");
    let manifest: Value =
        serde_json::from_slice(&fs::read(run.join("manifest.json")).unwrap()).unwrap();
    let status =
        json!({"project":"demo","run_id":"created","attempt_id":"attempt-001","state":"SUCCEEDED"});
    write(&run.join("status.json"), &status);
    write(&run.join("attempts/attempt-001/status.json"), &status);
    service.seed_lifecycle(
        &d.slot("created"),
        json!({"phase":"METRICS_DRAINED","state":"SUCCEEDED"}),
    );
    let app = http_app_with_service(f, Arc::new(service));
    fs::write(root.join("mode"), "capture-exec").unwrap();
    let script = ml_exp_client::attach_eval::build_attach_eval_python_wrapper();
    let mut body = json!({
        "executor":f.profile.target.backend_id, "project":"demo",
        "mount_runs":["demo/created"], "command":[], "script":script,
        "env":{"ML_EXP_ATTACH_EVAL_RUN":"created","ML_EXP_ATTACH_EVAL_ATTEMPT":"attempt-001",
               "ML_EXP_ATTACH_EVAL_ARGV_JSON":"[\"$SOURCE_DIR\"]","PYTHONPATH":"existing"},
        "code_source_id":manifest["code_source_id"]
    });
    let capture =
        || -> Value { serde_json::from_slice(&fs::read(root.join("exec.json")).unwrap()).unwrap() };
    let work = format!("{}/code/{}/code", d.root, f.runtime.source_id);
    body["gpus"] = json!(1);
    let (status, reply) = http_request(app.clone(), "POST", "/api/exec", &body.to_string()).await;
    assert_eq!(status, 422, "{reply}");
    assert!(
        reply.to_string().contains("EXEC_GPUS_UNSUPPORTED"),
        "{reply}"
    );
    assert!(!root.join("exec.json").exists());
    body["gpus"] = json!(0);
    assert!(!Path::new(&work).exists());
    let (status, reply) = http_request(app.clone(), "POST", "/api/exec", &body.to_string()).await;
    assert_eq!(status, 200, "{reply}");
    let payload = capture();
    let state = format!(
        "{}/demo/created/attempts/attempt-001/state",
        f.profile.run_root
    );
    assert_eq!(payload["mounted_runs"], json!({"created":state}));
    assert_eq!(payload["eval_root"], f.profile.run_root);
    assert_eq!(payload["script"], script);
    assert_eq!(payload["env"]["SOURCE_DIR"], work);
    assert_eq!(payload["env"]["ML_EXP_SLURM_EVAL_SOURCE"], "1");
    // The wrapper prepends the snapshot only for the evaluation child.
    assert_eq!(payload["env"]["PYTHONPATH"], "existing");
    assert_eq!(
        fs::read(Path::new(&work).join("train.py")).unwrap(),
        fs::read(root.join("code/train.py")).unwrap()
    );
    let delivered = d.deliveries();
    assert!(!delivered.is_empty());

    body["code_source_id"] = Value::Null;
    let (status, reply) = http_request(app.clone(), "POST", "/api/exec", &body.to_string()).await;
    assert_eq!(status, 200, "{reply}");
    let bare = capture();
    assert_eq!(bare["mounted_runs"], payload["mounted_runs"]);
    assert_eq!(bare["env"], body["env"]);
    assert_eq!(calls(root), 2);

    body["env"]["MOUNTED_RUNS_JSON"] = json!("{}");
    let (status, _) = http_request(app.clone(), "POST", "/api/exec", &body.to_string()).await;
    assert_eq!(status, 409);
    body["env"]
        .as_object_mut()
        .unwrap()
        .remove("MOUNTED_RUNS_JSON");
    body["code_source_id"] = foreign_eval_source(f);
    let (status, _) = http_request(app.clone(), "POST", "/api/exec", &body.to_string()).await;
    assert_eq!(status, 409);
    body["code_source_id"] = manifest["code_source_id"].clone();
    body["env"]["ML_EXP_ATTACH_EVAL_ATTEMPT"] = json!("attempt-002");
    let (status, _) = http_request(app, "POST", "/api/exec", &body.to_string()).await;
    assert_eq!(status, 409);
    assert_eq!(calls(root), 2);
    assert_eq!(d.deliveries(), delivered);
    assert_eq!(d.sbatch_calls(), 0);
}

/// Each of these requests lasts as long as its command, up to half an hour.
#[tokio::test]
async fn commands_on_a_gateway_leave_room_for_every_other_request() {
    const COMMANDS: usize = 12;
    let f = Fixture::new();
    let root = f.root.path();
    let app = http_app(&f, true);
    let (calls, hold) = (root.join("calls"), root.join("hold"));
    fs::write(&hold, "").unwrap();
    fs::write(
        root.join("fake-ssh"),
        format!(
            "#!/bin/sh\ncat > /dev/null\nprintf 'call\\n' >> {}\nwhile test -f {}; do sleep 0.05; done\nprintf 'half\\nML_EXPD_EXEC_EXIT=timeout\\n'\n",
            quote(&calls),
            quote(&hold)
        ),
    )
    .unwrap();
    let body = json!({"executor":f.profile.target.backend_id,"command":["true"]}).to_string();
    let commands: Vec<_> = (0..COMMANDS)
        .map(|_| {
            let (app, body) = (app.clone(), body.clone());
            tokio::spawn(async move { http_request(app, "POST", "/api/exec", &body).await })
        })
        .collect();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    let started = || fs::read_to_string(&calls).map_or(0, |text| text.lines().count());
    while started() < COMMANDS && std::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    let (status, reply) = http_request(app, "GET", "/api/runs/demo", "").await;
    fs::remove_file(&hold).unwrap();
    assert_eq!(status, 200, "{reply}");
    for command in commands {
        let (status, reply) = command.await.unwrap();
        assert_eq!(status, 200, "{reply}");
        // The gateway ended this command at its limit and still sent its output.
        assert_eq!(reply["state"], "TIMEOUT");
        assert_eq!(reply["exit_code"], 124);
        assert_eq!(reply["logs"][0], "half");
        assert!(reply["logs"][1].as_str().unwrap().contains("600s"));
    }
}

#[test]
fn slow_slurm_delivery_is_accepted_once_before_sbatch() {
    let d = Delivering::new();
    let service = Arc::new(d.service());
    let (now, transition_id) = crate::projects::transition_context().unwrap();
    let expires = crate::renewal::expiry(&now).unwrap();
    let clock = || Context {
        now: &now,
        expires: &expires,
        transition_id: &transition_id,
    };
    let mut request = creation_request(&d.f);
    request.run_id = "queued".into();
    request.code_source_id = Some(d.f.runtime.source_id.clone());
    service.create_run("demo", request, &now).unwrap();
    let value = service
        .prepare("demo", "queued", approval(), clock())
        .unwrap();
    let id = value["submission_id"].as_str().unwrap();
    let prepared = d.slot("queued");
    d.f.tools(&prepared);
    d.observed(&prepared, "24827");
    // Hold the synthetic SSH process until the HTTP path has returned twice.
    let hold = d.f.root.path().join("hold");
    fs::write(&hold, "").unwrap();
    let script = d.f.root.path().join("fake-ssh");
    let original = fs::read_to_string(&script).unwrap();
    fs::write(
        &script,
        original.replacen(
            "#!/bin/sh\n",
            &format!(
                "#!/bin/sh\nwhile test -f {}; do sleep 0.02; done\n",
                quote(&hold)
            ),
            1,
        ),
    )
    .unwrap();
    service.start_dispatchers().unwrap();
    let send = || {
        service
            .dispatch(
                id,
                &format!("EXECUTE {id}"),
                "",
                clock(),
                &AtomicBool::new(false),
            )
            .unwrap()
    };
    for _ in 0..2 {
        let view = send();
        assert_eq!(view["status"], "PREPARED");
        assert_eq!(view["next_action"], "WAIT");
        assert_eq!(view["ready"], false);
        assert!(view["dispatch_phase"].is_string());
        let row = service
            .run_list_meta("demo", "queued", None)
            .unwrap()
            .unwrap();
        assert_eq!(row["run_state"], "SUBMITTING");
        assert!(row["queue_reason"].is_string());
        assert_eq!(d.sbatch_calls(), 0);
    }
    let queue =
        d.f.settings
            .registry_root
            .join("submissions/slots")
            .join(format!(
                "dispatch-{}.json",
                prepared.request.intent().target.backend_id
            ));
    let entries: Value = serde_json::from_slice(&fs::read(&queue).unwrap()).unwrap();
    assert_eq!(entries.as_array().unwrap().len(), 1);
    assert_eq!(entries[0]["action"], id);
    fs::remove_file(hold).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    while fs::read(&queue).unwrap() != b"[]" {
        assert!(
            std::time::Instant::now() < deadline,
            "delivery did not finish"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert_eq!(send()["status"], "VERIFIED");
    assert_eq!(d.sbatch_calls(), 1);
    assert_eq!(d.sent(), 1);

    // A crash after the scheduler receipt but before removing the queue
    // entry must not cause a second sbatch when the service reopens.
    while Arc::strong_count(&service) > 1 {
        assert!(
            std::time::Instant::now() < deadline,
            "dispatch thread did not go idle"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    drop(service);
    fs::write(&queue, serde_json::to_vec(&entries).unwrap()).unwrap();
    let reopened = Arc::new(d.service());
    reopened.start_dispatchers().unwrap();
    while fs::read(&queue).unwrap() != b"[]" {
        assert!(
            std::time::Instant::now() < deadline,
            "saved queue was not drained"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert_eq!(reopened.get(id, &now).unwrap()["status"], "VERIFIED");
    assert_eq!(d.sbatch_calls(), 1);
}

#[test]
fn cancel_waits_for_real_dispatch_phase_then_reuses_cancel_record() {
    let d = Delivering::new();
    let service = Arc::new(d.service());
    let (now, transition_id) = crate::projects::transition_context().unwrap();
    let expires = crate::renewal::expiry(&now).unwrap();
    let clock = || Context {
        now: &now,
        expires: &expires,
        transition_id: &transition_id,
    };
    let mut request = creation_request(&d.f);
    request.run_id = "cancel-dispatch".into();
    request.code_source_id = Some(d.f.runtime.source_id.clone());
    service.create_run("demo", request, &now).unwrap();
    let value = service
        .prepare("demo", "cancel-dispatch", approval(), clock())
        .unwrap();
    let id = value["submission_id"].as_str().unwrap();
    let prepared = d.slot("cancel-dispatch");
    d.f.tools(&prepared);
    d.observed(&prepared, "24827");

    let hold = d.f.root.path().join("cancel-hold");
    fs::write(&hold, "").unwrap();
    let script = d.f.root.path().join("fake-ssh");
    let original = fs::read_to_string(&script).unwrap();
    fs::write(
        &script,
        original.replacen(
            "#!/bin/sh\n",
            &format!(
                "#!/bin/sh\nwhile test -f {}; do sleep 0.02; done\n",
                quote(&hold)
            ),
            1,
        ),
    )
    .unwrap();
    service.start_dispatchers().unwrap();
    let send = || {
        service
            .dispatch(
                id,
                &format!("EXECUTE {id}"),
                "",
                clock(),
                &AtomicBool::new(false),
            )
            .unwrap()
    };
    let phase_deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    let view = loop {
        let view = send();
        if view["dispatch_phase"] == "DELIVERING_WORKER" {
            break view;
        }
        assert!(
            std::time::Instant::now() < phase_deadline,
            "delivery did not enter worker phase"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    assert_eq!(view["status"], "PREPARED");

    let queue =
        d.f.settings
            .registry_root
            .join("submissions/slots")
            .join(format!(
                "dispatch-{}.json",
                prepared.request.intent().target.backend_id
            ));
    let queued: Vec<Value> = serde_json::from_slice(&fs::read(&queue).unwrap()).unwrap();
    assert_eq!(queued.len(), 1);
    assert_eq!(queued[0]["action"], id);

    let flag = AtomicBool::new(false);
    assert!(matches!(
        service.cancel(id, &format!("CANCEL {id}"), &now, &flag),
        Err(ServiceError::Busy)
    ));
    let busy = crate::error::Error::from(ServiceError::Busy);
    assert_eq!(busy.status, 503);
    assert_eq!(busy.code, "SUBMISSION_BUSY");
    assert!(!d.f.root.path().join("cancel-calls").exists());
    assert!(!service.get(id, &now).unwrap().get("cancellation").is_some());

    fs::remove_file(hold).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    while fs::read(&queue).unwrap() != b"[]" {
        assert!(
            std::time::Instant::now() < deadline,
            "delivery did not finish"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert_eq!(send()["status"], "VERIFIED");

    let scancel = d.f.root.path().join("scancel");
    fs::write(
        &scancel,
        "#!/bin/sh\n[ \"$#\" = 1 ] && [ \"$1\" = 24827 ] || exit 99\nprintf 'call\\n' >> \"$CANCEL_CALLS\"\n",
    )
    .unwrap();
    fs::set_permissions(&scancel, fs::Permissions::from_mode(0o700)).unwrap();
    let cancelled = service
        .cancel(id, &format!("CANCEL {id}"), &now, &flag)
        .unwrap();
    assert_eq!(cancelled["cancellation"]["job_id"], "24827");
    assert_eq!(cancelled["cancellation"]["termination_verified"], true);
    let calls = d.f.root.path().join("cancel-calls");
    assert_eq!(fs::read_to_string(&calls).unwrap(), "call\n");

    service
        .cancel(id, &format!("CANCEL {id}"), &now, &flag)
        .unwrap();
    assert_eq!(fs::read_to_string(&calls).unwrap(), "call\n");
}
