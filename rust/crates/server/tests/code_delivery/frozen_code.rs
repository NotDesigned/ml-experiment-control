//! An Attempt reads only its frozen code.
use super::*;

#[test]
fn an_attempt_reads_only_its_own_frozen_code_and_the_run_can_say_what_it_was_made_from() {
    let world = world();
    let environment = world.publish(&[("Dockerfile", &b"FROM x\n"[..])]);
    let code_id = world.publish(&[
        ("src/train.py", &b"print('code')\n"[..]),
        ("uv.lock", &b"x\n"[..]),
    ]);
    // In the same Project, and no request can name it.
    let other = world.publish(&[("other.py", &b"never served\n"[..])]);
    let runtime = Runtime {
        runtime_id: format!("runtime.{}", "1".repeat(64)),
        source_id: environment.clone(),
        image: format!("registry.example/team/code@sha256:{}", "2".repeat(64)),
        source_dir: "/workspace".into(),
        worker_path: "/opt/ml-expd/worker".into(),
        worker_sha256: format!("sha256:{}", "3".repeat(64)),
        prebuilt: false,
        name: None,
        default: false,
    };
    let credentials = world.temp.path().join("credentials.json");
    private(
        &credentials,
        &json!({"provider":"pai","access_key_id":"synthetic","access_key_secret":"never-sent"}),
    );
    let storage = pai::Storage {
        cpfs_uri: "bmcpfs://cpfs-example.us-southeast-1.cpfs.aliyuncs.com/".into(),
        workspace_user: "researcher".into(),
        role_arn: "acs:ram::12345:role/pai-data-researcher".into(),
    };
    let signing_key = world.temp.path().join("worker-signing-key");
    ml_exp_io::write_atomic(
        &signing_key,
        b"synthetic-exchange-key-0000000000000000000000",
        true,
    )
    .unwrap();
    let worker = runtime.worker_sha256.clone();
    let socket = world.temp.path().join("builder.sock");
    let peer = ml_exp_io::directory::effective_uid();
    let config = json!({"schema_version":1,"enabled":false,"allow_run_creation":true,
        "builds":{"socket":socket,"peer_uid":peer,"worker_sha256":worker},
        "exchange":{"public_url":"https://api.example/ml-expd","signing_key_file":signing_key},
        "backends":[{"executor":"pai-h200","profile":{"provider":"pai","region":"us-southeast-1",
            "workspace_id":"253","quota_id":"quota1","max_gpus":8,"max_cpus":200,"max_memory_gb":1600,
            "storage":storage},"run_root":"/mnt/workspace/ml-expd/runs","credentials_file":credentials,
            "registry_auth_file":null,"runtimes":{runtime.runtime_id.clone():runtime}}]});
    Service::initialize(&world.settings).unwrap();
    let service = Service::open(
        world.settings.clone(),
        Settings::from_slice(&serde_json::to_vec(&config).unwrap()).unwrap(),
        world.sources.clone(),
        None,
        Default::default(),
    )
    .unwrap();
    let request = |run: &str, code: Option<&str>| -> Request {
        let mut value = json!({"run_id":run,"runtime_id":runtime.runtime_id,"executor":"pai-h200",
            "command":["python","train.py"],"resources":{"gpus":1,"cpus":8,"memory_gb":64},
            "walltime_seconds":300,"seed":42});
        if let Some(code) = code {
            value["code_source_id"] = json!(code);
        }
        serde_json::from_value(value).unwrap()
    };
    let package = |run: &str, transition: &str| {
        service.create_run("demo", request(run, None), NOW).ok();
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
    service
        .create_run("demo", request("code-run", Some(&code_id)), NOW)
        .unwrap();
    let code_package = package("code-run", "a");
    let plain_package = package("plain-run", "b");
    assert_eq!(
        code_package.code_source_id.as_deref(),
        Some(code_id.as_str())
    );
    assert!(
        code_package
            .manifest
            .workdir
            .ends_with("/code-run/attempt-001/code")
    );
    assert_eq!(plain_package.manifest.workdir, "/workspace");
    // A Run may be named like an exec job. It reads its own code all the same.
    service
        .create_run("demo", request("exec-code", Some(&code_id)), NOW)
        .unwrap();
    let named = package("exec-code", "c");
    let served = |token: &str| service.worker_code("demo", "exec-code", "attempt-001", token);
    assert_eq!(
        served(&named.channel.token).unwrap()["source_id"],
        code_id.as_str()
    );
    let refused = served(&plain_package.channel.token).unwrap_err();
    assert_eq!(refused.http_status, Some(401));
    let frozen: Value =
        serde_json::from_slice(&fs::read(world.runs().join("code-run/manifest.json")).unwrap())
            .unwrap();
    assert_eq!(frozen["code_source_id"], code_id.as_str());
    assert_eq!(frozen["source_id"], environment.as_str());

    // A code source that is absent, or above the limit, stops the Run being created.
    let absent = format!("source.{}", "f".repeat(64));
    assert!(
        service
            .create_run("demo", request("code-absent", Some(&absent)), NOW)
            .is_err()
    );
    assert!(!world.runs().join("code-absent").exists());
    let weights = vec![0; MAX_CODE_BYTES as usize + 1];
    let large = world.publish(&[("weights.bin", weights.as_slice())]);
    drop(weights);
    let refused = service
        .create_run("demo", request("code-large", Some(&large)), NOW)
        .unwrap_err();
    assert_eq!(refused.code, "CODE_SOURCE_TOO_LARGE");
    assert_eq!(refused.http_status, Some(422));
    assert!(!world.runs().join("code-large").exists());
    // A Runtime with another worker cannot be paired with code, and a Run already created
    // stays valid when the configured worker moves on.
    let mut upgraded = config.clone();
    upgraded["builds"]["worker_sha256"] = json!(format!("sha256:{}", "9".repeat(64)));
    let later = Service::open(
        world.settings.clone(),
        Settings::from_slice(&serde_json::to_vec(&upgraded).unwrap()).unwrap(),
        world.sources.clone(),
        None,
        Default::default(),
    )
    .unwrap();
    let refused = later
        .create_run("demo", request("code-old-worker", Some(&code_id)), NOW)
        .unwrap_err();
    assert_eq!(refused.code, "CODE_DELIVERY_WORKER_OUTDATED");
    assert!(!world.runs().join("code-old-worker").exists());
    assert_eq!(
        later
            .create_run("demo", request("code-run", Some(&code_id)), NOW)
            .unwrap()["reused"],
        true
    );
    drop(later);
    // An explicit Runtime saved in a preparation, and then the server is upgraded. One
    // whose Run exists goes on; one that would create a Run is refused, and says why.
    let saved = |id: &str, run: &str| -> ml_exp_core::preparation::Request {
        serde_json::from_value(
            json!({"request_id":id.repeat(32),"run":request(run, Some(&code_id)),
            "approval":{"max_gpu_hours":1.0}}),
        )
        .unwrap()
    };
    let continuing = service
        .experiment_prepare("demo", saved("c", "code-run"), None)
        .unwrap()["preparation_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let creating = service
        .experiment_prepare("demo", saved("d", "code-never"), None)
        .unwrap()["preparation_id"]
        .as_str()
        .unwrap()
        .to_owned();
    upgraded["enabled"] = json!(true);
    let later = Arc::new(
        Service::open(
            world.settings.clone(),
            Settings::from_slice(&serde_json::to_vec(&upgraded).unwrap()).unwrap(),
            world.sources.clone(),
            None,
            Default::default(),
        )
        .unwrap(),
    );
    let go_on = |id: &str| {
        later
            .experiment_continue(
                "demo",
                id,
                &format!("PREPARE {id}"),
                None,
                ml_exp_server::runs::Context {
                    now: "2026-10-29T00:02:00Z",
                    expires: "2026-10-29T01:02:00Z",
                    transition_id: &"f".repeat(32),
                },
            )
            .err()
            .map(|error| error.code)
    };
    assert_eq!(go_on(&continuing), None);
    assert_eq!(
        go_on(&creating).as_deref(),
        Some("CODE_DELIVERY_WORKER_OUTDATED")
    );
    assert!(!world.runs().join("code-never").exists());
    drop(later);
    // Refused before any image is built for a Run a Slurm executor could never create.
    let on_slurm: ml_exp_core::preparation::Request = serde_json::from_value(json!({
        "request_id":"e".repeat(32),"run":{"run_id":"code-on-slurm",
        "runtime_id":format!("runtime.{}","1".repeat(64)),"executor":"slurm-test",
        "command":["train"],"resources":{"gpus":1,"cpus":8,"memory_gb":64},
        "walltime_seconds":300,"seed":42,"code_source_id":code_id},
        "approval":{"max_gpu_hours":1.0}}))
    .unwrap();
    let refused = service
        .experiment_prepare(
            "demo",
            on_slurm,
            Some(
                &ml_exp_server::backends::cloud::service::ExternalExecutors {
                    executors: BTreeMap::from([("slurm-test".to_owned(), true)]),
                    code_delivery: Default::default(),
                },
            ),
        )
        .unwrap_err();
    assert_eq!(refused.code, "CODE_DELIVERY_UNSUPPORTED");
    // A Slurm executor that delivers code takes it, under the same limit as PAI.
    let delivering = ml_exp_server::backends::cloud::service::ExternalExecutors {
        executors: BTreeMap::from([("slurm-test".to_owned(), true)]),
        code_delivery: ["slurm-test".to_owned()].into(),
    };
    let on_slurm = |request_id: &str, run: &str, code: &str, runtime: Value| {
        let mut value = json!({
            "request_id":request_id.repeat(32),"run":{"run_id":run,
            "runtime_id":format!("runtime.{}","1".repeat(64)),"executor":"slurm-test",
            "command":["train"],"resources":{"gpus":1,"cpus":8,"memory_gb":64},
            "walltime_seconds":300,"seed":42,"code_source_id":code},
            "approval":{"max_gpu_hours":1.0}});
        if !runtime.is_null() {
            value["run"].as_object_mut().unwrap().remove("runtime_id");
            value["runtime"] = runtime;
        }
        serde_json::from_value::<ml_exp_core::preparation::Request>(value).unwrap()
    };
    let accepted = service
        .experiment_prepare(
            "demo",
            on_slurm("7", "code-on-slurm", &code_id, Value::Null),
            Some(&delivering),
        )
        .unwrap();
    assert_eq!(accepted["frozen"]["code_source_id"], code_id.as_str());
    let refused = service
        .experiment_prepare(
            "demo",
            on_slurm("8", "large-on-slurm", &large, Value::Null),
            Some(&delivering),
        )
        .unwrap_err();
    assert_eq!(refused.code, "CODE_SOURCE_TOO_LARGE");
    // A change to the code alone names the same Runtime, so there is nothing to build
    // and no SIF to convert: a Slurm Runtime is materialized once.
    let recipe = json!({"source_id":environment,"executor":"slurm-test",
        "base_image":format!("registry.example/base@sha256:{}", "4".repeat(64)),
        "dockerfile":"Dockerfile"});
    let other_code = world.publish(&[("train.py", &b"print('changed')\n"[..])]);
    let worker = format!("sha256:{}", "9".repeat(64));
    let first = on_slurm("5", "first", &code_id, recipe.clone())
        .resolve("demo", &worker)
        .unwrap();
    let second = on_slurm("6", "second", &other_code, recipe)
        .resolve("demo", &worker)
        .unwrap();
    assert_ne!(first.code_source_id, second.code_source_id);
    assert_eq!(first.runtime_id, second.runtime_id);

    let temp = world.temp.path();
    let read_file = temp.join("reads.json");
    private(&read_file, &serde_json::to_value(&world.settings).unwrap());
    let cloud_file = temp.join("cloud.json");
    private(&cloud_file, &config);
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

    // The real server tells a client what it needs, and the Run says what it is.
    let client = ml_exp_client::Client::new(&format!("http://{address}"), token.into()).unwrap();
    let health = client.health().unwrap();
    let status = |run: &str| {
        ml_exp_client::status::observe(
            &client,
            &health,
            None,
            ml_exp_client::observation::Selection {
                project: Some("demo"),
                run: Some(run),
                attempt: Some("attempt-001"),
            },
            false,
        )
        .unwrap()
    };
    let shown = status("code-run");
    assert_eq!(shown["identity"]["code_source_id"], code_id.as_str());
    assert_eq!(
        shown["identity"]["environment_source_id"],
        environment.as_str()
    );
    assert_eq!(
        shown["identity"]["runtime_id"],
        format!("runtime.{}", "1".repeat(64))
    );
    let text = ml_exp_client::presentation::status_summary(&shown).unwrap();
    assert!(text.contains(&code_id), "{text}");
    let plain = status("plain-run");
    assert!(plain["identity"].get("code_source_id").is_none());
    assert!(
        ml_exp_client::presentation::status_summary(&plain)
            .unwrap()
            .contains("code in the image")
    );

    // The token of this Attempt reaches exactly the code frozen in this Attempt.
    let http = reqwest::blocking::Client::new();
    let base = "/api/worker-exchange/demo/code-run/attempt-001";
    let code_token = code_package.channel.token.as_str();
    let plain_token = plain_package.channel.token.as_str();
    let read = |credential: Option<&str>, path: &str| {
        let request = http.get(format!("http://{address}{path}"));
        match credential {
            Some(credential) => request.bearer_auth(credential),
            None => request,
        }
        .send()
        .unwrap()
    };
    let listing: CodeManifest = serde_json::from_slice(
        &read(Some(code_token), &format!("{base}/code"))
            .bytes()
            .unwrap(),
    )
    .unwrap();
    let plan = listing.validate(&code_id).unwrap();
    assert_eq!(listing.directories, ["src"]);
    assert_eq!(
        listing
            .files
            .iter()
            .map(|file| file.path.as_str())
            .collect::<Vec<_>>(),
        ["src/train.py", "uv.lock"]
    );
    assert_ne!(listing.source_id, other);
    let content = read(Some(code_token), &format!("{base}/code-content"));
    assert_eq!(content.status().as_u16(), 200);
    assert_eq!(content.content_length(), Some(listing.total_bytes()));
    let content = content.bytes().unwrap();
    assert_eq!(content.as_ref(), b"print('code')\nx\n");
    // What a worker computes from these bytes is what the store published.
    let mut offsets = BTreeMap::new();
    let mut at = 0;
    for file in &listing.files {
        offsets.insert(file.path.clone(), at);
        at += file.bytes as usize;
    }
    let found = tree_source_id(plan, |path, offset, len| {
        let start = offsets[path] + offset as usize;
        Ok(content[start..start + len].to_vec())
    })
    .unwrap();
    assert_eq!(found, code_id);
    for suffix in ["code", "code-content"] {
        let path = format!("{base}/{suffix}");
        for credential in [None, Some("wrong"), Some(plain_token), Some(token)] {
            assert_eq!(
                read(credential, &path).status().as_u16(),
                401,
                "{path} {credential:?}"
            );
        }
        // A real capability reaches no other Attempt.
        assert_eq!(
            read(
                Some(code_token),
                &format!("/api/worker-exchange/demo/code-run/attempt-002/{suffix}")
            )
            .status()
            .as_u16(),
            401
        );
        // A Run with no delivered code has nothing to serve, even to its own token.
        assert_eq!(
            read(
                Some(plain_token),
                &format!("/api/worker-exchange/demo/plain-run/attempt-001/{suffix}")
            )
            .status()
            .as_u16(),
            404
        );
    }
    // And no ordinary route.
    assert_eq!(read(Some(code_token), "/api/health").status().as_u16(), 401);
}
