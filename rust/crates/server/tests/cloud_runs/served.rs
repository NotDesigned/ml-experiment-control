//! The real server binary answers a client and a worker.
use super::*;

pub(super) fn a_worker_reports_through_the_server(
    fixture: &Fixture,
    request: &Request,
    action: &str,
    original_run: &[u8],
    discovered: &Value,
    inventory: &Inventory,
) -> (
    ml_exp_core::cloud::action::Execution,
    ml_exp_core::cloud::exchange::Packet,
) {
    let Fixture {
        temp,
        registry,
        runs,
        settings,
        config,
        ..
    } = fixture;
    // Start the actual server executable with cloud-only configuration and use
    // the official client. This also checks blocking clients stay off Tokio.
    let read_file = temp.path().join("reads.json");
    private(&read_file, &serde_json::to_value(settings).unwrap());
    let cloud_file = temp.path().join("cloud.json");
    private(&cloud_file, config);
    let token = "native-cloud-http-synthetic-token-000000000000";
    let token_file = temp.path().join("token");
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
    struct Server(std::process::Child);
    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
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
        .expect("native cloud startup");
    let client = ml_exp_client::Client::new(&format!("http://{address}"), token.into()).unwrap();
    let health = client.health().unwrap();
    assert_eq!(health["scheduler_mutations"], false);
    let capabilities = health["capabilities"].as_array().unwrap();
    assert!(capabilities.iter().any(|v| v == "source-archive.v1"));
    assert!(!capabilities.iter().any(|v| v == "native-administration.v1"));
    assert_eq!(
        client.get("/api/readiness").unwrap()["training"],
        "INCOMPLETE"
    );
    let slots = registry.join("cloud-submissions/slots");
    let listing = || {
        let mut names = fs::read_dir(&slots)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect::<Vec<_>>();
        names.sort();
        names
    };
    let before = listing();
    let datasets = client.get("/api/projects/demo/datasets/pai-h200").unwrap();
    assert_eq!(
        client
            .get("/api/runs/demo/discover-only/preparation")
            .unwrap(),
        *discovered
    );
    assert!(matches!(
        client.get(&format!(
            "/api/projects/demo/experiment-preparations/preparation-{}",
            "9".repeat(32)
        )),
        Err(ml_exp_client::Error::Http(error)) if error.status == 404
    ));
    assert_eq!(datasets["datasets"][0]["asset_id"], inventory.listed_asset);
    assert_eq!(listing(), before);
    let capacity = client.get("/api/backends/pai-h200/capacity").unwrap();
    assert_eq!(capacity["status"], "UNKNOWN");
    assert_eq!(listing(), before); // no lock, cache or provider work on GET
    assert_eq!(
        client.get("/api/executors").unwrap()["executors"][0]["executor_id"],
        "pai-h200"
    );
    assert!(
        health["capabilities"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "native-cloud-submissions.v1")
    );
    assert!(
        health["capabilities"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "checkpoint-record-read.v1")
    );
    let plan = ml_exp_client::submissions::plan(ml_exp_client::submissions::Command::Create {
        project: "demo",
        request,
    })
    .unwrap();
    assert_eq!(
        ml_exp_client::submissions::execute(&client, &plan, &health).unwrap()["reused"],
        true
    );
    assert_eq!(
        client.get(&format!("/api/submissions/{action}")).unwrap()["status"],
        "PREPARED"
    );
    assert_eq!(
        client.get("/api/runs/demo/train").unwrap()["native_submission"]["status"],
        "PREPARED"
    );
    // A provider observation can hold the outbox lock across a slow GET. A
    // concurrent cached read must report temporary contention, not corrupt
    // frozen evidence, and cannot dispatch or change the original Action.
    let effects_lock =
        fs::File::open(registry.join("cloud-submissions/effects/.cloud-effects.lock")).unwrap();
    fs2::FileExt::lock_exclusive(&effects_lock).unwrap();
    let http = reqwest::blocking::Client::new();
    for path in [
        format!("/api/submissions/{action}"),
        "/api/runs/demo/train".into(),
    ] {
        let response = http
            .get(format!("http://{address}{path}"))
            .bearer_auth(token)
            .send()
            .unwrap();
        assert_eq!(response.status().as_u16(), 503);
        let error: Value = serde_json::from_slice(&response.bytes().unwrap()).unwrap();
        assert_eq!(error["code"], "CLOUD_RUN_BUSY", "{error}");
    }
    fs2::FileExt::unlock(&effects_lock).unwrap();
    assert_eq!(
        client.get(&format!("/api/submissions/{action}")).unwrap()["status"],
        "PREPARED"
    );
    assert_eq!(
        fs::read(runs.join("train/manifest.json")).unwrap(),
        original_run
    );
    let initial_status = ml_exp_client::status::observe(
        &client,
        &health,
        None,
        ml_exp_client::observation::Selection {
            project: Some("demo"),
            run: Some("train"),
            attempt: Some("attempt-001"),
        },
        true,
    )
    .unwrap();
    assert_eq!(initial_status["tracking"]["status"], "NOT_STARTED");
    assert!(initial_status["worker"]["state"].is_null());
    assert!(initial_status["training"]["process_state"].is_null());
    assert_eq!(initial_status["training"]["status"], "UNKNOWN");
    assert_eq!(
        initial_status["publication"]["diagnostic"],
        "ARTIFACT_PUBLICATION_NOT_OBSERVED"
    );
    // A synthetic Action receipt exercises ingress without calling any cloud
    // provider. This is a state-machine/HTTP fixture, not GPU acceptance.
    let actions =
        ml_exp_server::operations::Store::open_existing(registry.join("actions")).unwrap();
    let execution = actions.cloud_request(action).unwrap();
    let package = execution.package().unwrap();
    let binding = package.config.binding().unwrap();
    let sha = ml_exp_core::slurm::helper::sha256_bytes;
    let bytes=b"{\"ml_exp\":1,\"name\":\"loss\",\"unit\":\"nats/token\",\"step\":10,\"value\":1.2,\"variant_id\":\"one\"}\n{\"ml_exp\":1,\"name\":\"loss\",\"unit\":\"nats/token\",\"step\":10,\"value\":1.7,\"variant_id\":\"two\"}\n".to_vec();
    let config_sha256 = sha(&serde_json::to_vec(&package.config).unwrap());
    let packet:ml_exp_core::cloud::exchange::Packet=serde_json::from_value(json!({"contract":ml_exp_core::cloud::exchange::CONTRACT,"sequence":1,"previous_sha256":null,"package_sha256":sha(&serde_json::to_vec(&package).unwrap()),
        "evidence":{"contract":ml_exp_core::managed::remote::OBSERVATION_CONTRACT,"config_sha256":config_sha256,"job_id":binding.sha256,
            "worker":{"contract":ml_exp_core::managed::evidence::CONTRACT,"identity":binding.identity,"manifest_sha256":binding.sha256,"phase":"STARTED","safe_to_retry":false,"receipt":null,"runtime_environment_sha256":"a".repeat(64)},
            "stdout":{"text":"native worker fixture\n","offset_bytes":0,"total_bytes":22,"problem":null},
            "stderr":{"text":"","offset_bytes":0,"total_bytes":0,"problem":null},
            "metrics":{"text":String::from_utf8(bytes.clone()).unwrap(),"offset_bytes":0,"total_bytes":bytes.len(),"problem":null}},
        "history":{"contract":ml_exp_core::managed::history::CONTRACT,"config_sha256":config_sha256,"start":null,"next":{"inode":2,"offset_bytes":bytes.len(),"prefix_sha256":sha(&bytes)},"bytes":bytes,"total_bytes":bytes.len(),"process_finished":false},"checkpoint":null})).unwrap();
    let payload = serde_json::to_vec(&packet).unwrap();
    let http = reqwest::blocking::Client::new();
    let channel = &package.channel;
    let download_channel = &inventory.package.channel;
    let download_path = "/api/worker-exchange/demo/download-inventory/attempt-001/package";
    for _ in 0..2 {
        let response = http
            .get(format!("http://{address}{download_path}"))
            .bearer_auth(&download_channel.token)
            .send()
            .unwrap();
        assert_eq!(response.status().as_u16(), 200);
        let body = response.bytes().unwrap();
        assert_eq!(body.as_ref(), inventory.bytes.as_slice());
        let fetched: ml_exp_core::cloud::launch::Package = serde_json::from_slice(&body).unwrap();
        fetched.validate().unwrap();
        assert_eq!(
            fetched.config.datasets[0].receipt.definition.files.len(),
            304
        );
    }
    for (credential, path) in [
        ("wrong", download_path),
        (
            download_channel.token.as_str(),
            "/api/worker-exchange/demo/download-inventory/attempt-002/package",
        ),
        (download_channel.token.as_str(), "/api/health"),
    ] {
        assert_eq!(
            http.get(format!("http://{address}{path}"))
                .bearer_auth(credential)
                .send()
                .unwrap()
                .status()
                .as_u16(),
            401
        );
    }
    assert_eq!(
        fs::read(&inventory.slot).unwrap(),
        serde_json::to_vec(&inventory.saved).unwrap()
    );
    let post = |token: &str, path: &str, body: Vec<u8>| {
        http.post(format!("http://{address}{path}"))
            .bearer_auth(token)
            .header("content-type", "application/json")
            .body(body)
            .send()
            .unwrap()
    };
    let path = "/api/worker-exchange/demo/train/attempt-001";
    assert_eq!(
        post("wrong-worker-token", path, payload.clone())
            .status()
            .as_u16(),
        401
    );
    assert!(!registry.join("tracking").exists());
    assert_eq!(
        post(&channel.token, path, payload.clone())
            .status()
            .as_u16(),
        409
    );
    let mut current = actions.observe(action).unwrap()["execution"].clone();
    current["status"] = json!("VERIFIED");
    actions
        .commit(
            action,
            &ml_exp_core::operations::Transition {
                execution: current,
                event: json!({"event":"SYNTHETIC_TEST_RECEIPT"}),
                expected_status: Some("PREPARED".into()),
            },
            &"4".repeat(32),
            "2026-10-29T00:04:01Z",
        )
        .unwrap();
    for _ in 0..2 {
        let response = post(&channel.token, path, payload.clone());
        let status = response.status().as_u16();
        let ack: Value = serde_json::from_slice(&response.bytes().unwrap()).unwrap();
        assert_eq!(status, 200, "{ack}");
        assert_eq!(ack["packet_sha256"], packet.sha256().unwrap());
    }
    // The diagnostic capability reads only its exact Attempt, without a global
    // API token or a mutation packet. It grants no ordinary API access.
    let status_path = format!("{path}/status");
    let get_status = |token: &str, path: &str| {
        http.get(format!("http://{address}{path}"))
            .bearer_auth(token)
            .send()
            .unwrap()
    };
    for _ in 0..2 {
        let response = get_status(&channel.token, &status_path);
        assert_eq!(response.status().as_u16(), 200);
        let value: Value = serde_json::from_slice(&response.bytes().unwrap()).unwrap();
        assert_eq!(value["contract"], "sync-diagnostic-status.v1");
        assert_eq!(value["exchange"]["sequence"], 1);
        assert_eq!(value["artifacts"]["prepared"], false);
        assert!(value.get("package").is_none());
        assert!(!value.to_string().contains(&channel.token));
    }
    assert_eq!(
        get_status("wrong-worker-token", &status_path)
            .status()
            .as_u16(),
        401
    );
    assert_eq!(
        get_status(
            &channel.token,
            "/api/worker-exchange/demo/train/attempt-002/status"
        )
        .status()
        .as_u16(),
        401
    );
    assert_eq!(
        get_status(&channel.token, "/api/health").status().as_u16(),
        401
    );
    assert_eq!(
        get_status(&channel.token, &format!("{status_path}?refresh=true"))
            .status()
            .as_u16(),
        422
    );
    assert!(
        ml_exp_client::Client::new(&format!("http://{address}"), channel.token.clone())
            .unwrap()
            .health()
            .is_err()
    );
    let records = client
        .get("/api/attempts/demo/train::attempt-001/metrics")
        .unwrap();
    assert_eq!(records["records"].as_array().unwrap().len(), 2, "{records}");
    let logs = client
        .get("/api/attempts/demo/train::attempt-001/logs")
        .unwrap();
    assert!(logs.to_string().contains("native worker fixture"));
    let mut skipped = packet.clone();
    skipped.sequence = 3;
    skipped.previous_sha256 = Some(packet.sha256().unwrap());
    assert_eq!(
        post(&channel.token, path, serde_json::to_vec(&skipped).unwrap())
            .status()
            .as_u16(),
        409
    );
    assert_eq!(
        post(
            &channel.token,
            "/api/worker-exchange/demo/train/attempt-002",
            payload
        )
        .status()
        .as_u16(),
        401
    );
    assert_eq!(
        client.get("/api/runs/demo/train/tracking").unwrap()["scopes"][0]["total"],
        3
    );
    drop(server);
    (execution, packet)
}
