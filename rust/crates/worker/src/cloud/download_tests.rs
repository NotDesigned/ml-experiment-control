use super::*;
use std::{
    io::{Read, Write},
    net::TcpListener,
    time::Duration,
};

fn server(responses: Vec<(u16, Vec<u8>)>) -> (String, std::thread::JoinHandle<Vec<String>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/package", listener.local_addr().unwrap());
    let thread = std::thread::spawn(move || {
        let mut requests = Vec::new();
        for (status, body) in responses {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut request = Vec::new();
            while !request.windows(4).any(|v| v == b"\r\n\r\n") {
                let mut chunk = [0u8; 1024];
                let read = socket.read(&mut chunk).unwrap();
                assert!(read > 0);
                request.extend_from_slice(&chunk[..read]);
            }
            requests.push(String::from_utf8(request).unwrap());
            write!(
                socket,
                "HTTP/1.1 {status} fixture\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .unwrap();
            socket.write_all(&body).unwrap();
        }
        requests
    });
    (url, thread)
}
fn client() -> reqwest::blocking::Client {
    reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap()
}
fn large_package() -> Package {
    use ml_exp_core::{
        artifacts::FileReceipt,
        datasets::{self, Definition, Mount, Receipt},
    };
    let channel = ml_exp_core::cloud::exchange::Channel {
        url: "https://api.example/api/worker-exchange/demo/train/attempt-001".into(),
        token: "b".repeat(64),
    };
    let mut package = ml_exp_core::cloud::launch::compile(ml_exp_core::cloud::launch::Input {
        root: "/mnt/runs",
        project: "demo",
        run: "train",
        attempt: "attempt-001",
        workdir: "/workspace",
        argv: &["/bin/true".into()],
        timeout_seconds: 60,
        worker_sha256: &format!("sha256:{}", "a".repeat(64)),
        storage: ml_exp_core::cloud::launch::StorageLayout {
            mount: "/mnt".into(),
            runs: "/mnt/runs".into(),
            datasets: "/mnt/data".into(),
        },
        channel: channel.clone(),
    })
    .unwrap();
    let target = helper::Target {
        backend_id: "pai".into(),
        profile_sha256: format!("sha256:{}", "c".repeat(64)),
        storage_scope: format!("sha256:{}", "d".repeat(64)),
    };
    let definition = Definition {
        sha256: "e".repeat(64),
        archive_bytes: 1024 * 1024,
        files: (0..304)
            .map(|i| FileReceipt {
                path: format!("dataset/full-inventory/part-{i:04}.bin"),
                bytes: 128,
                sha256: "f".repeat(64),
            })
            .collect(),
    };
    package
        .attach(
            "/mnt/data",
            vec![Mount {
                name: "data".into(),
                receipt: Receipt {
                    contract: datasets::CONTRACT.into(),
                    project: "demo".into(),
                    target: target.clone(),
                    asset_id: definition.asset_id(),
                    root: format!("/mnt/data/demo/{}/tree", definition.asset_id()),
                    definition: definition.clone(),
                },
            }],
            None,
        )
        .unwrap();
    package.imports.push(datasets::import::Config {
        root: "/mnt/data".into(),
        project: "demo".into(),
        target,
        definition,
        source: datasets::import::Source::ExchangeParts { channel },
        timeout_seconds: 3600,
    });
    package.validate().unwrap();
    package
}
#[test]
fn full_304_file_package_downloads_and_decodes_without_entering_argv_or_starting_training() {
    let package = large_package();
    let bytes = serde_json::to_vec(&serde_json::to_value(&package).unwrap()).unwrap();
    assert!(bytes.len() > 64 * 1024);
    let command = package.download_command("/worker").unwrap();
    assert!(command.join(" ").len() < 1024);
    let expected = helper::sha256_bytes(&bytes);
    assert_eq!(command[7], expected);
    let (url, server) = server(vec![(200, bytes.clone())]);
    let got = download_bytes(
        &client(),
        &url,
        &package.channel.token,
        &expected,
        Duration::from_secs(5),
    )
    .unwrap();
    assert_eq!(got, bytes);
    let decoded = decode(&got).unwrap();
    assert_eq!(
        decoded.config.datasets[0].receipt.definition.files.len(),
        304
    );
    assert_eq!(decoded.imports.len(), 1);
    assert!(decoded == package);
    assert_eq!(server.join().unwrap().len(), 1);
}
#[test]
fn request_status_and_checksum_failures_are_actionable_without_exposing_credentials() {
    for (status, expected, operation, http_status) in [
        (503, helper::sha256_bytes(b"body"), "request", Some(503)),
        (200, helper::sha256_bytes(b"different"), "sha256", Some(200)),
    ] {
        let (url, server) = server(vec![(status, b"body".to_vec())]);
        let error = download_bytes(
            &client(),
            &url,
            "fixture-private-token",
            &expected,
            Duration::from_secs(5),
        )
        .unwrap_err();
        assert!(
            matches!(&error, managed::Error::PackageDownload { operation: op, http_status: code } if *op == operation && *code == http_status)
        );
        assert!(!error.to_string().contains("fixture-private-token"));
        assert!(!error.to_string().contains(&url));
        assert_eq!(server.join().unwrap().len(), 1);
    }
}
#[test]
fn transient_503_retries_only_the_same_metadata_get() {
    let body = b"same frozen metadata".to_vec();
    let (url, server) = server(vec![(503, Vec::new()), (200, body.clone())]);
    assert_eq!(
        download_with_retries(
            &client(),
            &url,
            "fixture-token",
            &helper::sha256_bytes(&body),
            |_| {}
        )
        .unwrap(),
        body
    );
    let requests = server.join().unwrap();
    assert_eq!(requests.len(), 2);
    assert!(
        requests
            .iter()
            .all(|r| r.starts_with("GET /package HTTP/1.1\r\n"))
    );
    assert_eq!(requests[0], requests[1]);
}

#[test]
fn a_server_that_restarts_for_a_minute_does_not_cost_the_job_its_package() {
    let body = b"same frozen metadata".to_vec();
    let mut replies = vec![(503, Vec::new()); 5];
    replies.push((200, body.clone()));
    let (url, server) = server(replies);
    let waited = std::cell::Cell::new(Duration::ZERO);
    let got = download_with_retries(
        &client(),
        &url,
        "fixture-token",
        &helper::sha256_bytes(&body),
        |pause| waited.set(waited.get() + pause),
    );
    assert_eq!(got.unwrap(), body);
    assert!(waited.get() >= Duration::from_secs(60));
    assert_eq!(server.join().unwrap().len(), 6);
}

#[test]
fn prune_transient_state_path_unseals_restore_and_removes_cache_while_keeping_checkpoints() {
    use std::os::unix::fs::PermissionsExt;
    let temp = tempfile::tempdir().unwrap();
    std::fs::set_permissions(temp.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    let state = temp.path().join("state");
    let restore_sub = state.join(".restore/abc123/work/train");
    let cache_sub = state.join("cache/inductor");
    let dot_cache = state.join(".cache/triton");
    let ckpt_sub = state.join("work/train/checkpoints");
    std::fs::create_dir_all(&restore_sub).unwrap();
    std::fs::create_dir_all(&cache_sub).unwrap();
    std::fs::create_dir_all(&dot_cache).unwrap();
    std::fs::create_dir_all(&ckpt_sub).unwrap();
    let sealed_file = restore_sub.join("step_0001000.pt");
    std::fs::write(&sealed_file, b"restored-weights").unwrap();
    std::fs::set_permissions(&sealed_file, std::fs::Permissions::from_mode(0o444)).unwrap();
    std::fs::set_permissions(&restore_sub, std::fs::Permissions::from_mode(0o555)).unwrap();
    std::fs::set_permissions(
        state.join(".restore/abc123/work"),
        std::fs::Permissions::from_mode(0o555),
    )
    .unwrap();
    std::fs::set_permissions(
        state.join(".restore/abc123"),
        std::fs::Permissions::from_mode(0o555),
    )
    .unwrap();
    std::fs::write(cache_sub.join("kernel.so"), b"jit").unwrap();
    std::fs::write(dot_cache.join("kernel.cubin"), b"cubin").unwrap();
    std::fs::write(ckpt_sub.join("step_0002000.pt"), b"live-weights").unwrap();

    // If checkpoint_glob explicitly points under `cache/`, `cache/` is preserved while `.restore` is removed.
    prune_transient_state_path(&state, Some("cache/*.so"));
    assert!(!state.join(".restore").exists());
    assert!(cache_sub.join("kernel.so").exists());

    // Under standard checkpoint_glob, `cache/` and `.cache/` are also removed, leaving live checkpoints intact.
    prune_transient_state_path(&state, Some("work/train/checkpoints/step_*.pt"));
    assert!(!state.join("cache").exists());
    assert!(!state.join(".cache").exists());
    assert_eq!(
        std::fs::read(ckpt_sub.join("step_0002000.pt")).unwrap(),
        b"live-weights"
    );
}
