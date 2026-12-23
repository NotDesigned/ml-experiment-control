//! Builds that were lost, refused or never sent.
use super::*;

pub(super) fn check_builder_dispatch_evidence(
    settings: &read_config::Settings,
    base: &Value,
    sources: Arc<sources::Service>,
    original: &Runtime,
    root: &std::path::Path,
) {
    use std::{
        io::{BufRead, Read, Write},
        os::unix::net::UnixListener,
        time::{Duration, Instant},
    };
    let socket = root.join("owned-builder.sock");
    let mut config = base.clone();
    config["enabled"] = json!(true);
    config["builds"] = json!({"socket":socket,"peer_uid":ml_exp_io::directory::effective_uid(),
        "worker_sha256":original.worker_sha256});
    let service = Arc::new(
        Service::open(
            settings.clone(),
            Settings::from_slice(&serde_json::to_vec(&config).unwrap()).unwrap(),
            sources.clone(),
            None,
            Default::default(),
        )
        .unwrap(),
    );
    let definition = ml_exp_core::cloud::build::Definition {
        source_id: original.source_id.clone(),
        executor: "pai-h200".into(),
        base_image: original.image.clone(),
        dockerfile: "Dockerfile".into(),
    };
    let prepared = service.prepare_runtime("demo", definition.clone()).unwrap();
    let id = prepared["runtime_id"].as_str().unwrap();
    let wait = |id: &str, expected: &str| {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let value = service.runtime_status("demo", id).unwrap();
            if value["status"] == expected {
                break value;
            }
            assert!(
                Instant::now() < deadline,
                "builder state did not settle: {value}"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    service
        .execute_runtime("demo", id, &format!("BUILD {id}"))
        .unwrap();
    let failed = wait(id, "PREPARED");
    assert_eq!(failed["retry_safe"], true);
    assert_eq!(failed["build_error"]["code"], "NATIVE_BUILD_NOT_DISPATCHED");
    // A stale socket has the same proven pre-send boundary as a missing one.
    drop(UnixListener::bind(&socket).unwrap());
    service
        .execute_runtime("demo", id, &format!("BUILD {id}"))
        .unwrap();
    assert_eq!(
        wait(id, "PREPARED")["build_error"]["code"],
        "NATIVE_BUILD_NOT_DISPATCHED"
    );
    fs::remove_file(&socket).unwrap();
    let listener = UnixListener::bind(&socket).unwrap();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (finish_tx, finish_rx) = std::sync::mpsc::channel();
    let builder = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut reader = std::io::BufReader::new(stream);
        let mut length = 0;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line == "\r\n" {
                break;
            }
            if let Some(value) = line.strip_prefix("Content-Length: ") {
                length = value.trim().parse::<usize>().unwrap();
            }
        }
        assert!(length > 0 && length < 65536);
        let mut body = vec![0; length];
        reader.read_exact(&mut body).unwrap();
        let request: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(request["operation"], "native-build");
        entered_tx.send(()).unwrap();
        finish_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let reply = json!({"project":request["project"],"runtime_id":request["runtime_id"],
            "source_id":request["source_id"],"recipe":ml_exp_core::cloud::build::CONTRACT,
            "runtime":{"runtime_id":request["runtime_id"],"source_id":request["source_id"],
                "image":request["base_image"],"source_dir":"/workspace","worker_path":"/worker",
                "worker_sha256":request["worker_sha256"]}})
        .to_string();
        write!(
            reader.get_mut(),
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{}",
            reply.len(),
            reply
        )
        .unwrap();
    });
    service
        .execute_runtime("demo", id, &format!("BUILD {id}"))
        .unwrap();
    entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(
        service.runtime_status("demo", id).unwrap()["status"],
        "EXECUTING"
    );
    assert_eq!(
        service.reconcile_runtime("demo", id).unwrap()["status"],
        "EXECUTING"
    );
    let reopened = Service::open(
        settings.clone(),
        Settings::from_slice(&serde_json::to_vec(&config).unwrap()).unwrap(),
        sources.clone(),
        None,
        Default::default(),
    )
    .unwrap();
    assert_eq!(
        reopened.runtime_status("demo", id).unwrap()["status"],
        "RECONCILE_REQUIRED"
    );
    finish_tx.send(()).unwrap();
    assert_eq!(wait(id, "READY")["retry_safe"], false);
    builder.join().unwrap();
    check_materializer_diagnostics(settings, &config, sources.clone(), id, original, root);
    fs::remove_file(&socket).unwrap();
    let listener = UnixListener::bind(&socket).unwrap();
    let ambiguous = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut bytes = [0; 1];
        stream.read_exact(&mut bytes).unwrap(); // A partial send is already uncertain.
    });
    let mut lost = definition;
    lost.dockerfile = "Lost.Dockerfile".into();
    let lost = service.prepare_runtime("demo", lost).unwrap();
    let lost_id = lost["runtime_id"].as_str().unwrap();
    service
        .execute_runtime("demo", lost_id, &format!("BUILD {lost_id}"))
        .unwrap();
    ambiguous.join().unwrap();
    // The in-flight view is EXECUTING; a lost reply must settle as uncertain.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let value = service.runtime_status("demo", lost_id).unwrap();
        if value["build_error"]["code"] == "NATIVE_BUILD_RPC_UNCERTAIN" {
            break;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(5));
    }
    let value = service
        .execute_runtime("demo", lost_id, &format!("BUILD {lost_id}"))
        .unwrap();
    assert_eq!(value["status"], "RECONCILE_REQUIRED");
    assert_eq!(value["retry_safe"], false);
    fs::remove_file(&socket).unwrap();
    let listener = UnixListener::bind(&socket).unwrap();
    let proof = json!({"source":"pai-dsw-reconcile.v1","bundle_id":lost_id.strip_prefix("runtime.").unwrap(),
        "observed_at":time::OffsetDateTime::now_utc().format(&time::format_description::well_known::Rfc3339).unwrap(),
        "registry_manifest_status":404,"active_builders":0,"leases_clear":true});
    let replies = vec![
        json!({"code":"PAI_DSW_BUILD_UNCERTAIN","details":{"phase":"BUILDING_ON_DSW","reason":"DSW_OBSERVATION_UNAVAILABLE","log_offset":40330,"password":"never-exposed"}}),
        json!({"code":"BUILD_RECEIPT_MISSING"}),
        json!({"code":"BUILD_RECEIPT_MISSING","retry_proof":{}}),
        json!({"code":"BUILD_RECEIPT_MISSING","retry_proof":proof}),
    ];
    let recovery = std::thread::spawn(move || {
        for reply in replies {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = std::io::BufReader::new(stream);
            let mut length = 0;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" {
                    break;
                }
                if let Some(value) = line.strip_prefix("Content-Length: ") {
                    length = value.trim().parse::<usize>().unwrap();
                }
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            let request: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(request["operation"], "native-reconcile");
            let reply = reply.to_string();
            write!(
                reader.get_mut(),
                "HTTP/1.1 409 Conflict\r\nContent-Length: {}\r\n\r\n{}",
                reply.len(),
                reply
            )
            .unwrap();
        }
    });
    let failed = service.reconcile_runtime("demo", lost_id).unwrap();
    assert_eq!(failed["build_error"]["details"]["log_offset"], 40330);
    assert!(failed["build_error"]["details"].get("password").is_none());
    for _ in 0..2 {
        let missing = service.reconcile_runtime("demo", lost_id).unwrap();
        assert_eq!(missing["retry_safe"], false);
        assert_eq!(
            missing["build_error"]["build_failure"]["code"],
            "PAI_DSW_BUILD_UNCERTAIN"
        );
    }
    // Upgrading the configured worker must not block reading an earlier build.
    let mut upgraded_config = config.clone();
    upgraded_config["builds"]["worker_sha256"] = json!(format!("sha256:{}", "9".repeat(64)));
    let upgraded = Arc::new(
        Service::open(
            settings.clone(),
            Settings::from_slice(&serde_json::to_vec(&upgraded_config).unwrap()).unwrap(),
            sources.clone(),
            None,
            Default::default(),
        )
        .unwrap(),
    );
    let ready = upgraded.reconcile_runtime("demo", lost_id).unwrap();
    assert_eq!(ready["runtime_id"], lost_id);
    assert_eq!(ready["status"], "PREPARED");
    assert_eq!(ready["retry_safe"], true);
    assert_eq!(ready["scheduler_submitted"], false);
    assert_eq!(
        ready["build_error"]["build_failure"]["code"],
        "PAI_DSW_BUILD_UNCERTAIN"
    );
    recovery.join().unwrap();
    // A new build with the old worker was never sent, so it stays retry-safe
    // instead of being recorded as an uncertain effect.
    upgraded
        .execute_runtime("demo", lost_id, &format!("BUILD {lost_id}"))
        .unwrap();
    let stale = wait(lost_id, "PREPARED");
    assert_eq!(stale["retry_safe"], true);
    assert_eq!(stale["build_error"]["code"], "NATIVE_BUILD_NOT_DISPATCHED");
}

fn check_materializer_diagnostics(
    settings: &read_config::Settings,
    base: &Value,
    sources: Arc<sources::Service>,
    id: &str,
    original: &Runtime,
    root: &std::path::Path,
) {
    let binary = root.join("materializer-ssh");
    fs::write(&binary, b"#!/bin/sh\ncat >/dev/null\nprintf 'access denied password=materializer-canary' >&2\nexit 255\n").unwrap();
    fs::set_permissions(&binary, fs::Permissions::from_mode(0o700)).unwrap();
    let mut config = base.clone();
    config["builds"]["slurm"] = json!({"pai-h200":{
        "target":{"backend_id":"pai-h200","profile_sha256":ml_exp_core::slurm::helper::sha256_bytes(b"profile"),"storage_scope":ml_exp_core::slurm::helper::sha256_bytes(b"scope")},
        "ssh_alias":"fixture-gateway",
        "ssh":{"binary":binary,"config_file":root.join("ssh-config"),"known_hosts_file":root.join("known-hosts"),
            "helper_path":"/bin/worker","helper_config_path":"/config/materializer.json","local_cwd":root,
            "agent_socket":null,"timeout_seconds":30,"connect_timeout_seconds":5}
    }});
    let open = || {
        Service::open(
            settings.clone(),
            Settings::from_slice(&serde_json::to_vec(&config).unwrap()).unwrap(),
            sources.clone(),
            None,
            Default::default(),
        )
        .unwrap()
    };
    let service = open();
    // The build thread that published READY may still hold the metadata lock.
    let materialize = || {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let result = service.materialize_runtime("demo", id, true);
            match &result {
                Err(error)
                    if error.code == "CLOUD_RUN_BUSY" && std::time::Instant::now() < deadline =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                _ => return result,
            }
        }
    };
    assert_eq!(materialize().unwrap_err().code, "OCI_TO_SIF_UNCONFIRMED");
    let failed = open().runtime_status("demo", id).unwrap();
    assert_eq!(failed["status"], "RECONCILE_REQUIRED");
    assert_eq!(failed["scheduler_submitted"], false);
    assert_eq!(failed["build_error"]["phase"], "OCI_TO_SIF");
    assert_eq!(failed["build_error"]["process"]["exit_code"], 255);
    assert!(
        failed["build_error"]["process"]["stderr"]["text"]
            .as_str()
            .unwrap()
            .contains("access denied")
    );
    assert!(!failed.to_string().contains("materializer-canary"));

    let reply = json!({"runtime":{"runtime_id":id,"source_id":original.source_id,
        "image_id":original.image.rsplit_once('@').unwrap().1,"sif_path":"/shared/test.sif",
        "sif_sha256":ml_exp_core::slurm::helper::sha256_bytes(b"SIF"),"oci_image":original.image,
        "source_dir":"/workspace","worker":{"program":"/worker","base_environment":{},"runtime_environment":[]}}});
    private(&root.join("materializer-reply.json"), &reply);
    fs::write(
        &binary,
        b"#!/bin/sh\ncat >/dev/null\ncat materializer-reply.json\n",
    )
    .unwrap();
    let ready = materialize().unwrap();
    assert_eq!(ready["status"], "READY");
    assert!(ready["build_error"].is_null());
}
