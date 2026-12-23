//! An upgrade needs no rebuild.
use super::*;

#[test]
fn an_upgrade_needs_no_rebuild_and_an_attempt_fetches_only_the_worker_it_froze() {
    use ml_exp_core::cloud::build::{BOOTSTRAP, Definition};
    let mut world = world();
    let peer = world.temp.path().join("peer");
    fs::create_dir(&peer).unwrap();
    fs::create_dir(peer.join("runs")).unwrap();
    private(
        &peer.join("project.json"),
        &json!({"schema_version":1,"project":"peer","title":"Peer","run_roots":["runs"]}),
    );
    world.settings.projects.push(read_config::Project {
        project: "peer".into(),
        project_file: peer.join("project.json"),
        run_roots: vec![peer.join("runs")],
        runs: Vec::new(),
        discover_runs: None,
    });
    world.sources = Arc::new(sources::Service::open(&world.settings, None).unwrap());
    let temp = world.temp.path().to_path_buf();
    let environment = world.publish(&[("Dockerfile", &b"FROM x\n"[..])]);
    let code_id = world.publish(&[("train.py", &b"print('code')\n"[..])]);
    let store = temp.join("workers");
    fs::create_dir(&store).unwrap();
    let keep = |bytes: &[u8]| {
        let digest = digest_of(bytes);
        fs::write(store.join(digest.strip_prefix("sha256:").unwrap()), bytes).unwrap();
        digest
    };
    let (first, second) = (keep(b"worker one"), keep(b"worker two"));
    let absent = format!("sha256:{}", "9".repeat(64));
    let old_worker = format!("sha256:{}", "3".repeat(64));
    let old_runtime = runtime_built_before(environment.clone(), old_worker.clone());
    let credentials = temp.join("credentials.json");
    private(
        &credentials,
        &json!({"provider":"pai","access_key_id":"synthetic","access_key_secret":"never-sent"}),
    );
    let signing_key = temp.join("worker-signing-key");
    ml_exp_io::write_atomic(
        &signing_key,
        b"synthetic-exchange-key-0000000000000000000000",
        true,
    )
    .unwrap();
    let storage = pai::Storage {
        cpfs_uri: "bmcpfs://cpfs-example.us-southeast-1.cpfs.aliyuncs.com/".into(),
        workspace_user: "researcher".into(),
        role_arn: "acs:ram::12345:role/pai-data-researcher".into(),
    };
    let socket = temp.join("builder.sock");
    let requests = fake_builder(&socket);
    let config = |worker: &str, with_store: bool| {
        let mut builds = json!({"socket":socket,"peer_uid":ml_exp_io::directory::effective_uid(),
            "worker_sha256":worker});
        if with_store {
            builds["worker_store"] = json!(store);
        }
        json!({"schema_version":1,"enabled":true,"allow_run_creation":true,"builds":builds,
            "exchange":{"public_url":"https://api.example/ml-expd","signing_key_file":signing_key},
            "backends":[{"executor":"pai-h200","profile":{"provider":"pai","region":"us-southeast-1",
                "workspace_id":"253","quota_id":"quota1","max_gpus":8,"max_cpus":200,"max_memory_gb":1600,
                "storage":storage},"run_root":"/mnt/workspace/ml-expd/runs","credentials_file":credentials,
                "registry_auth_file":null,"runtimes":{old_runtime.runtime_id.clone():old_runtime}}]})
    };
    Service::initialize(&world.settings).unwrap();
    let open = |config: &Value| {
        Arc::new(
            Service::open(
                world.settings.clone(),
                Settings::from_slice(&serde_json::to_vec(config).unwrap()).unwrap(),
                world.sources.clone(),
                None,
                Default::default(),
            )
            .unwrap(),
        )
    };
    let definition = Definition {
        source_id: environment.clone(),
        executor: "pai-h200".into(),
        base_image: format!("registry.example/base@sha256:{}", "4".repeat(64)),
        dockerfile: "Dockerfile".into(),
    };
    let built = |service: &Arc<Service>, id: &str| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let view = service.runtime_status("demo", id).unwrap();
            if view["status"] == "READY" {
                return view;
            }
            assert!(std::time::Instant::now() < deadline, "{view}");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    };

    // Without a store of workers nothing has changed: the identity names the worker.
    let legacy = open(&config(&first, false));
    let legacy_view = legacy.prepare_runtime("demo", definition.clone()).unwrap();
    let legacy_id = legacy_view["runtime_id"].as_str().unwrap().to_owned();
    assert_eq!(legacy_id, definition.id("demo", &first).unwrap());
    drop(legacy);

    // Prepared with one worker, and built with the one current when the build begins.
    let service = open(&config(&first, true));
    let prepared = service.prepare_runtime("demo", definition.clone()).unwrap();
    let id = prepared["runtime_id"].as_str().unwrap().to_owned();
    assert_eq!(id, definition.id("demo", BOOTSTRAP).unwrap());
    assert_ne!(id, legacy_id);
    let upgraded = open(&config(&second, true));
    upgraded
        .execute_runtime("demo", &id, &format!("BUILD {id}"))
        .unwrap();
    let view = built(&upgraded, &id);
    assert_eq!(view["runtime"]["worker_sha256"], second.as_str());
    assert_eq!(requests.lock().unwrap().len(), 1);
    assert_eq!(
        requests.lock().unwrap()[0]["worker_sha256"],
        second.as_str()
    );
    // The upgrade itself: the same recipe finds the same Runtime and asks for no build.
    let later = open(&config(&first, true));
    let again = later.prepare_runtime("demo", definition.clone()).unwrap();
    assert_eq!(again["runtime_id"], id.as_str());
    assert_eq!(again["status"], "READY");
    assert_eq!(requests.lock().unwrap().len(), 1);
    assert!(again.get("operator_step").is_none());
    // A Runtime stored before this is still read, under the identity it always had.
    assert_eq!(
        later.runtime_status("demo", &legacy_id).unwrap()["runtime_id"],
        legacy_id.as_str()
    );

    // A second project cannot name the original runtime or skip proving its source.
    assert!(later.runtime_status("peer", &id).is_err());
    assert!(later.prepare_runtime("peer", definition.clone()).is_err());
    let bytes = archive_of(&[("Dockerfile", &b"FROM x\n"[..])]);
    world
        .sources
        .publish(
            "peer",
            &mut Cursor::new(&bytes),
            &ml_exp_core::slurm::helper::sha256_bytes(&bytes)[7..],
            NOW,
        )
        .unwrap();
    let mut different = definition.clone();
    different.dockerfile = "other/Dockerfile".into();
    assert_eq!(
        later.prepare_runtime("peer", different).unwrap()["status"],
        "PREPARED"
    );
    assert_eq!(requests.lock().unwrap().len(), 1);
    let shared = later.prepare_runtime("peer", definition.clone()).unwrap();
    let peer_id = definition.id("peer", BOOTSTRAP).unwrap();
    assert_eq!(shared["runtime_id"], peer_id);
    assert_eq!(shared["runtime"]["runtime_id"], peer_id);
    assert_eq!(shared["runtime"]["image"], again["runtime"]["image"]);
    assert_eq!(shared["runtime"]["worker_sha256"], second);
    assert_eq!(shared["image_reused"], true);
    assert_eq!(shared["status"], "READY");
    assert!(!shared.to_string().contains(&id));
    assert_eq!(
        later.runtime_logs("peer", &peer_id, true).unwrap()["progress"]["status"],
        "READY"
    );
    assert_eq!(
        later.prepare_runtime("peer", definition.clone()).unwrap(),
        shared
    );
    assert_eq!(requests.lock().unwrap().len(), 2);
    assert_eq!(requests.lock().unwrap()[1]["operation"], "native-verify");
    // A Run freezes the worker of the server that creates it, and may carry code at once.
    let request = |run: &str, runtime: &str, code: bool| -> Request {
        let mut value = json!({"run_id":run,"runtime_id":runtime,"executor":"pai-h200",
            "command":["python","train.py"],"resources":{"gpus":1,"cpus":8,"memory_gb":64},
            "walltime_seconds":300,"seed":42});
        if code {
            value["code_source_id"] = json!(code_id);
        }
        serde_json::from_value(value).unwrap()
    };
    let saved_package = |run: &str| {
        let slot = world
            .settings
            .registry_root
            .join("cloud-submissions/slots")
            .join(format!(
                "{}.json",
                attempt_slot("demo", run, "attempt-001").unwrap()
            ));
        let saved: Value = serde_json::from_slice(&fs::read(slot).unwrap()).unwrap();
        let execution: Execution = serde_json::from_value(saved["execution"].clone()).unwrap();
        execution.package().unwrap()
    };
    let prepare = |service: &Service, run: &str, transition: &str| {
        service
            .prepare(
                "demo",
                run,
                Approval {
                    max_gpu_hours: 1.,
                    reason: String::new(),
                },
                "2026-10-29T00:01:00Z",
                "2026-10-29T01:01:00Z",
                &transition.repeat(32),
            )
            .unwrap();
    };
    let manifest = |run: &str| -> Value {
        serde_json::from_slice(&fs::read(world.runs().join(run).join("manifest.json")).unwrap())
            .unwrap()
    };
    upgraded
        .create_run("demo", request("fresh", &id, true), NOW)
        .unwrap();
    prepare(&upgraded, "fresh", "a");
    assert_eq!(
        manifest("fresh")["native_cloud"]["worker_sha256"],
        second.as_str()
    );
    let package = saved_package("fresh");
    assert_eq!(package.worker_sha256, second);
    assert_eq!(package.code_source_id.as_deref(), Some(code_id.as_str()));

    // A Runtime that cannot bootstrap freezes nothing, on the same server.
    upgraded
        .create_run(
            "demo",
            request("old-image", &old_runtime.runtime_id, false),
            NOW,
        )
        .unwrap();
    prepare(&upgraded, "old-image", "b");
    assert!(
        manifest("old-image")["native_cloud"]
            .get("worker_sha256")
            .is_none()
    );
    assert_eq!(saved_package("old-image").worker_sha256, old_worker);
    // And cannot be paired with code it may not know how to fetch.
    assert_eq!(
        upgraded
            .create_run(
                "demo",
                request("old-code", &old_runtime.runtime_id, true),
                NOW
            )
            .unwrap_err()
            .code,
        "CODE_DELIVERY_WORKER_OUTDATED"
    );

    // A later server keeps both Runs as they were, and they can still be spent.
    let newest = open(&config(&absent, true));
    assert_eq!(
        newest
            .create_run("demo", request("fresh", &id, true), NOW)
            .unwrap()["reused"],
        true
    );
    prepare(&newest, "fresh", "a");
    assert_eq!(
        manifest("fresh")["native_cloud"]["worker_sha256"],
        second.as_str()
    );
    // A worker no job could fetch stops a new Run before anything is spent.
    assert_eq!(
        newest
            .create_run("demo", request("no-worker", &id, false), NOW)
            .unwrap_err()
            .code,
        "WORKER_BINARY_UNAVAILABLE"
    );
    assert!(!world.runs().join("no-worker").exists());
    // Nor can a file of the store that is not what its name says.
    let damaged = keep(b"worker three");
    fs::write(
        store.join(damaged.strip_prefix("sha256:").unwrap()),
        b"worker 3hree",
    )
    .unwrap();
    assert_eq!(
        open(&config(&damaged, true))
            .create_run("demo", request("damaged-worker", &id, false), NOW)
            .unwrap_err()
            .code,
        "WORKER_BINARY_UNAVAILABLE"
    );

    // An unbuilt preparation with an old identity moves to the new one, and no further.
    let recipe = Definition {
        source_id: world.publish(&[("Dockerfile.other", &b"FROM y\n"[..])]),
        dockerfile: "Dockerfile.other".into(),
        ..definition.clone()
    };
    let on_old_scheme = open(&config(&first, false));
    let saved: ml_exp_core::preparation::Request = serde_json::from_value(json!({
        "request_id":"a".repeat(32),"run":{"run_id":"waited","executor":"pai-h200",
        "command":["train"],"resources":{"gpus":1,"cpus":8,"memory_gb":64},
        "walltime_seconds":300,"seed":42},"runtime":recipe,"approval":{"max_gpu_hours":1.0}}))
    .unwrap();
    let waiting = on_old_scheme
        .experiment_prepare("demo", saved, None)
        .unwrap();
    assert_eq!(
        waiting["runtime"]["runtime_id"],
        recipe.id("demo", &first).unwrap().as_str()
    );
    let preparation = waiting["preparation_id"].as_str().unwrap().to_owned();
    drop(on_old_scheme);
    let on_new_scheme = open(&config(&second, true));
    assert!(
        on_new_scheme
            .experiment_continue(
                "demo",
                &preparation,
                &format!("PREPARE {preparation}"),
                None,
                ml_exp_server::runs::Context {
                    now: "2026-10-29T00:02:00Z",
                    expires: "2026-10-29T01:02:00Z",
                    transition_id: &"f".repeat(32),
                },
            )
            .is_ok()
    );
    let moved = recipe.id("demo", BOOTSTRAP).unwrap();
    built(&on_new_scheme, &moved);
    assert_eq!(
        on_new_scheme
            .experiment_status("demo", &preparation)
            .unwrap()["runtime"]["runtime_id"],
        moved.as_str()
    );
    // A build stuck with no proof keeps its identity, so the view names the way out, and
    // the record's removal is one: the next attempt begins again and builds once more.
    let stuck_recipe = Definition {
        base_image: format!("registry.example/base@sha256:{}", "6".repeat(64)),
        ..definition.clone()
    };
    let stuck = on_new_scheme
        .prepare_runtime("demo", stuck_recipe.clone())
        .unwrap()["runtime_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let record = world
        .settings
        .registry_root
        .join(format!("cloud-submissions/slots/{stuck}.runtime.json"));
    let mut saved: Value = serde_json::from_slice(&fs::read(&record).unwrap()).unwrap();
    saved["started"] = json!(true);
    saved["diagnostic"] = json!({"code":"PAI_DSW_CLEANUP_REQUIRED","retry_safe":false});
    fs::remove_file(&record).unwrap();
    fs::write(&record, serde_json::to_vec(&saved).unwrap()).unwrap();
    fs::set_permissions(&record, fs::Permissions::from_mode(0o600)).unwrap();
    let held = on_new_scheme.runtime_status("demo", &stuck).unwrap();
    assert_eq!(held["status"], "RECONCILE_REQUIRED");
    let step = held["operator_step"].as_str().unwrap();
    assert!(step.contains(&format!("{stuck}.runtime.json")), "{step}");
    let builds = requests.lock().unwrap().len();
    assert_eq!(
        on_new_scheme
            .execute_runtime("demo", &stuck, &format!("BUILD {stuck}"))
            .unwrap()["status"],
        "RECONCILE_REQUIRED"
    );
    assert_eq!(requests.lock().unwrap().len(), builds);
    fs::remove_file(&record).unwrap();
    let fresh = on_new_scheme.prepare_runtime("demo", stuck_recipe).unwrap();
    assert_eq!(fresh["runtime_id"], stuck.as_str());
    assert_eq!(fresh["status"], "PREPARED");
    drop((service, upgraded, later, newest, on_new_scheme));

    // Through the real server executable, as a job would.
    let read_file = temp.join("reads.json");
    private(&read_file, &serde_json::to_value(&world.settings).unwrap());
    let cloud_file = temp.join("cloud.json");
    private(&cloud_file, &config(&second, true));
    let token = "native-cloud-http-synthetic-token-000000000000";
    let token_file = temp.join("token");
    ml_exp_io::write_atomic(&token_file, token.as_bytes(), true).unwrap();
    let child = std::process::Command::new(env!("CARGO_BIN_EXE_ml-expd-rs"))
        .args(["--bind", "127.0.0.1:0", "--token-file"])
        .arg(&token_file)
        .arg("--read-config")
        .arg(&read_file)
        .arg("--source-archives")
        .arg("--cloud-config")
        .arg(&cloud_file)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::inherit())
        .spawn()
        .unwrap();
    let mut server = Server(child);
    let stdout = server.0.stdout.take().unwrap();
    let (sent, received) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        use std::io::BufRead;
        let line = std::io::BufReader::new(stdout)
            .lines()
            .next()
            .unwrap()
            .unwrap();
        let _ = sent.send(line);
    });
    let address = received
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("server startup");
    let http = reqwest::blocking::Client::new();
    let get = |credential: Option<&str>, path: &str| {
        let request = http.get(format!("http://{address}{path}"));
        match credential {
            Some(credential) => request.bearer_auth(credential),
            None => request,
        }
        .send()
        .unwrap()
    };
    let executors: Value =
        serde_json::from_slice(&get(Some(token), "/api/executors").bytes().unwrap()).unwrap();
    assert_eq!(
        executors["executors"][0]["capabilities"]["code_delivery"]["runtime_identity"],
        BOOTSTRAP
    );
    let path = "/api/worker-exchange/demo/fresh/attempt-001/worker";
    let own = package.channel.token.as_str();
    let other = saved_package("old-image").channel.token;
    let fetched = get(Some(own), path);
    assert_eq!(fetched.status().as_u16(), 200);
    assert_eq!(fetched.content_length(), Some(10));
    assert_eq!(fetched.bytes().unwrap().as_ref(), b"worker two");
    // The worker is reached by no other credential, and no request can name another.
    for (credential, path, status) in [
        (None, path, 401),
        (Some("0".repeat(64)), path, 401),
        (Some(other.clone()), path, 401),
        (Some(token.to_owned()), path, 401),
        (
            Some(own.to_owned()),
            "/api/worker-exchange/demo/fresh/attempt-002/worker",
            401,
        ),
        (
            Some(own.to_owned()),
            "/api/worker-exchange/demo/old-image/attempt-001/worker",
            401,
        ),
    ] {
        assert_eq!(
            get(credential.as_deref(), path).status().as_u16(),
            status,
            "{path}"
        );
    }
    assert_eq!(
        get(
            Some(own),
            &format!("{path}?worker=sha256:{}", "1".repeat(64))
        )
        .status()
        .as_u16(),
        422
    );
    // An Attempt on an old image names a worker this store never held.
    let refused = get(
        Some(&other),
        "/api/worker-exchange/demo/old-image/attempt-001/worker",
    );
    assert_eq!(refused.status().as_u16(), 409);
    // A stored file that is not what its name says is never served, nor is a link to it.
    let held = store.join(second.strip_prefix("sha256:").unwrap());
    fs::write(&held, b"worker 2wo").unwrap();
    let tampered = get(Some(own), path);
    assert_eq!(tampered.status().as_u16(), 409);
    assert!(
        tampered
            .text()
            .unwrap()
            .contains("WORKER_BINARY_UNAVAILABLE")
    );
    fs::remove_file(&held).unwrap();
    std::os::unix::fs::symlink(store.join(first.strip_prefix("sha256:").unwrap()), &held).unwrap();
    assert_eq!(get(Some(own), path).status().as_u16(), 409);
}
