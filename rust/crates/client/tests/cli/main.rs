//! Real CLI process tests: no global environment mutation or external service.

use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Output};
use std::time::Duration;

use ml_exp_io::{create_private_dir, write_atomic};

mod commands;
mod errors;
mod observation;
mod outcomes;
use observation::serve_responses;

fn command(home: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_ml-exp"));
    command.env_clear().env("HOME", home);
    #[cfg(windows)]
    command.env("SystemRoot", std::env::var_os("SystemRoot").unwrap());
    command
}

#[test]
fn canonical_version_is_verified_without_configuration() {
    ml_exp_client::update::verify_executable(
        Path::new(env!("CARGO_BIN_EXE_ml-exp")),
        env!("CARGO_PKG_VERSION"),
    )
    .unwrap();
    assert!(
        ml_exp_client::update::verify_executable(Path::new(env!("CARGO_BIN_EXE_ml-exp")), "99.0.0")
            .is_err()
    );
}

fn json_output(output: Output) -> serde_json::Value {
    assert!(
        output.status.success(),
        "client failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty());
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn default_config_is_private_and_leaves_the_python_client_config_alone() {
    let temp = tempfile::tempdir().unwrap();
    let python = temp.path().join(".config/ml-expd/client.json");
    create_private_dir(python.parent().unwrap()).unwrap();
    let original = br#"{"url":"https://python.invalid","token":"python-test-secret"}"#;
    write_atomic(&python, original, true).unwrap();

    let displayed = json_output(
        command(temp.path())
            .args(["config", "show"])
            .output()
            .unwrap(),
    );
    assert_eq!(displayed["url"], serde_json::Value::Null);
    assert_eq!(displayed["token_configured"], false);
    let token = temp.path().join("token");
    write_atomic(&token, b"cli-test-secret\n", true).unwrap();
    let displayed = json_output(
        command(temp.path())
            .args([
                "--url",
                "https://api.invalid/ml-expd/",
                "config",
                "set",
                "--token-file",
            ])
            .arg(&token)
            .output()
            .unwrap(),
    );
    assert_eq!(displayed["url"], "https://api.invalid/ml-expd");
    assert_eq!(displayed["token_configured"], true);
    assert!(!displayed.to_string().contains("cli-test-secret"));
    assert!(temp.path().join(".config/ml-exp/client.json").is_file());
    assert_eq!(std::fs::read(&python).unwrap(), original);

    let explicit = command(temp.path())
        .arg("--config")
        .arg(&python)
        .args(["config", "show"])
        .output()
        .unwrap();
    assert!(!explicit.status.success());
    assert!(explicit.stdout.is_empty());
    assert!(!String::from_utf8_lossy(&explicit.stderr).contains("python-test-secret"));
    assert_eq!(std::fs::read(&python).unwrap(), original);
}

#[test]
fn environment_url_and_token_candidates_drive_the_real_read_only_request() {
    let temp = tempfile::tempdir().unwrap();
    let saved_token = temp.path().join("saved-token");
    write_atomic(&saved_token, b"saved-test-secret\n", true).unwrap();
    let config = temp.path().join("settings.json");
    write_atomic(
        &config,
        &serde_json::to_vec(
            &serde_json::json!({"url":"https://saved.invalid","token_file":saved_token}),
        )
        .unwrap(),
        true,
    )
    .unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/ml-expd", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        socket.set_nonblocking(false).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut request = Vec::new();
        while !request.ends_with(b"\r\n\r\n") {
            let mut byte = [0];
            socket.read_exact(&mut byte).unwrap();
            request.push(byte[0]);
            assert!(request.len() < 8192);
        }
        let request = String::from_utf8(request).unwrap().to_lowercase();
        assert!(request.starts_with("get /ml-expd/api/health http/1.1"));
        assert_eq!(
            request
                .matches("authorization: bearer environment-test-secret\r\n")
                .count(),
            1
        );
        assert!(!request.contains("saved-test-secret"));
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Length: 29\r\nConnection: close\r\n\r\n{\"ok\":true,\"capabilities\":[]}",
            )
            .unwrap();
    });
    let displayed = json_output(
        command(temp.path())
            .env("ML_EXPD_API_URL", &base)
            .env("ML_EXPD_API_TOKEN", "environment-test-secret")
            .env("ML_EXPD_CLIENT_CONFIG", &config)
            .arg("check")
            .output()
            .unwrap(),
    );
    assert_eq!(displayed, serde_json::json!({"ok":true,"capabilities":[]}));
    server.join().unwrap();

    let conflict = command(temp.path())
        .env("ML_EXPD_API_URL", &base)
        .env("ML_EXPD_CLIENT_CONFIG", &config)
        .arg("check")
        .output()
        .unwrap();
    assert!(!conflict.status.success());
    assert!(conflict.stdout.is_empty());
    assert!(String::from_utf8_lossy(&conflict.stderr).contains("different API URL"));
    assert!(!String::from_utf8_lossy(&conflict.stderr).contains("saved-test-secret"));
}

#[test]
fn environment_token_file_does_not_use_an_ambient_system_proxy() {
    let temp = tempfile::tempdir().unwrap();
    let token_file = temp.path().join("environment-token");
    write_atomic(&token_file, b"environment-file-test-secret\n", true).unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        socket.set_nonblocking(false).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut request = Vec::new();
        while !request.ends_with(b"\r\n\r\n") {
            let mut byte = [0];
            socket.read_exact(&mut byte).unwrap();
            request.push(byte[0]);
            assert!(request.len() < 8192);
        }
        let request = String::from_utf8(request).unwrap().to_lowercase();
        assert!(request.starts_with("get /api/health http/1.1"));
        assert_eq!(
            request
                .matches("authorization: bearer environment-file-test-secret\r\n")
                .count(),
            1
        );
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Length: 29\r\nConnection: close\r\n\r\n{\"ok\":true,\"capabilities\":[]}",
            )
            .unwrap();
    });
    let displayed = json_output(
        command(temp.path())
            .env("ML_EXPD_API_URL", &base)
            .env("ML_EXPD_API_TOKEN_FILE", &token_file)
            .env("HTTP_PROXY", "http://127.0.0.1:1")
            .env("ALL_PROXY", "http://127.0.0.1:1")
            .env("NO_PROXY", "")
            .arg("check")
            .output()
            .unwrap(),
    );
    assert_eq!(displayed, serde_json::json!({"ok":true,"capabilities":[]}));
    server.join().unwrap();
}

#[test]
fn environment_token_file_and_xdg_config_paths_remain_supported() {
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    let token = temp.path().join("private-token");
    write_atomic(&token, b"file-test-secret", true).unwrap();
    let output = command(temp.path())
        .env("XDG_CONFIG_HOME", &xdg)
        .args([
            "--url",
            "https://api.invalid",
            "config",
            "set",
            "--token-file",
        ])
        .arg(&token)
        .output()
        .unwrap();
    assert_eq!(json_output(output)["token_configured"], true);
    assert!(xdg.join("ml-exp/client.json").is_file());
    assert!(!temp.path().join(".config/ml-exp/client.json").exists());

    let ambiguous = command(temp.path())
        .env("ML_EXPD_API_URL", "https://api.invalid")
        .env("ML_EXPD_API_TOKEN", "inline-test-secret")
        .env("ML_EXPD_API_TOKEN_FILE", &token)
        .arg("check")
        .output()
        .unwrap();
    assert!(!ambiguous.status.success());
    assert!(ambiguous.stdout.is_empty());
    assert_eq!(
        String::from_utf8(ambiguous.stderr).unwrap().trim(),
        "invalid API token"
    );
}

#[test]
fn state_preflight_rejects_misdirected_credentials_before_any_request() {
    use serde_json::json;
    let temp = tempfile::tempdir().unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let state = temp.path().join("saved.json");
    let saved = json!({"server":base,"project":"p","run_id":"r","config_sha256":"frozen"});
    write_atomic(&state, &serde_json::to_vec(&saved).unwrap(), true).unwrap();
    for (url, project) in [
        (None, None),
        (Some("https://foreign.invalid"), None),
        (Some(base.as_str()), Some("foreign")),
    ] {
        let mut cmd = command(temp.path());
        cmd.env("ML_EXPD_API_TOKEN", "private-preflight-test-secret");
        if let Some(url) = url {
            cmd.args(["--url", url]);
        }
        cmd.args(["run", "status", "--state"]).arg(&state);
        if let Some(project) = project {
            cmd.args(["--project", project]);
        }
        let output = cmd.output().unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(!stderr.contains("private-preflight-test-secret"));
        assert!(!stderr.contains("frozen"));
        assert!(matches!(listener.accept(), Err(e) if e.kind()==std::io::ErrorKind::WouldBlock));
    }
    let invalid = temp.path().join("invalid.json");
    write_atomic(&invalid, b"{\"server\":\"https://foreign.invalid\"}", true).unwrap();
    let output = command(temp.path())
        .args(["--url", &base, "run", "status", "--state"])
        .arg(invalid)
        .env("ML_EXPD_API_TOKEN", "private-preflight-test-secret")
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(matches!(listener.accept(), Err(e) if e.kind()==std::io::ErrorKind::WouldBlock));
}

#[test]
fn real_status_cli_preserves_json_evidence_and_has_a_human_summary() {
    use serde_json::Value;
    use std::net::TcpListener;
    let fixture: Value = serde_json::from_str(r#"{"health":{"capabilities":["execution-progress.v1"]},"requests":["/api/runs/p/r","/api/runs/p/r/attempts","/api/experiments/p/r/submissions","/api/submissions/action-aaaaaaaaaaaaaaaa/progress","/api/runs/p/r/attempts/attempt-001/collection"],"responses":{"/api/runs/p/r":{"project":"p","run_id":"r","evidence":{"scheduler":{"attempt_id":"attempt-001","state":"RUNNING"}}},"/api/runs/p/r/attempts":{"project":"p","run_id":"r","current_attempt_id":"attempt-001","attempts":[{"attempt_id":"attempt-001","identity":"r::attempt-001","state":"RUNNING"}]},"/api/experiments/p/r/submissions":{"project":"p","run_id":"r","submissions":[{"project":"p","run_id":"r","attempt_id":"attempt-001","submission_id":"action-aaaaaaaaaaaaaaaa","status":"SUCCEEDED"}]},"/api/submissions/action-aaaaaaaaaaaaaaaa/progress":{"submission_id":"action-aaaaaaaaaaaaaaaa","run_id":"r","attempt_id":"attempt-001","phase":"TRAINING","availability":"AVAILABLE","last_metric":{"sequence":9,"event_id":"m9","source":"canonical-journal","observation":{"name":"loss","value":3.2,"unit":"nats/token","step":10,"variant_id":"v2"}}},"/api/runs/p/r/attempts/attempt-001/collection":{"project":"p","run_id":"r","attempt_id":"attempt-001","status":"AVAILABLE","verification":"SHA256_VERIFIED","download_available":true,"training":{"status":"COMPLETED","exit_code":0}}},"expected":{"project":"p","run_id":"r","attempt_id":"attempt-001","preparation":{"status":"NOT_OBSERVED","phase":null},"scheduler":{"state":"RUNNING","backend":null,"job_id":null,"native_state":null,"observed_at":null,"stale":true,"reason":null},"training":{"status":"COMPLETED","exit_code":0,"process_state":null,"observed_at":null,"stale":true},"publication":{"status":"AVAILABLE","phase":null,"download_available":true,"diagnostic":null,"error":null},"verification":{"status":"SHA256_VERIFIED"},"progress":{"availability":"AVAILABLE","phase":"TRAINING"},"queue":null,"worker":{"state":null,"observed_at":null,"stale":true},"model":{"state":"step 10","step":10,"last_metric":{"name":"loss","value":3.2,"unit":"nats/token","step":10,"variant_id":"v2"},"metric_record":{"sequence":9,"event_id":"m9","source":"canonical-journal"},"observed_at":null,"stale":true},"input_delivery":null,"worker_phase":null}}"#).unwrap();
    for (human, watch) in [(false, false), (true, false), (false, true)] {
        let temp = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let base = format!("http://{}/ml-expd", listener.local_addr().unwrap());
        let mut responses = vec![("/api/health".to_string(), fixture["health"].clone())];
        responses.extend(fixture["requests"].as_array().unwrap().iter().map(|p| {
            let path = p.as_str().unwrap();
            (path.to_owned(), fixture["responses"][path].clone())
        }));
        let server = serve_responses(listener, responses, "cli-status-test-secret");
        let mut cmd = command(temp.path());
        cmd.env("ML_EXPD_API_TOKEN", "cli-status-test-secret")
            .args([
                "--url",
                &base,
                "run",
                "status",
                "--project",
                "p",
                "--run",
                "r",
            ]);
        if !human {
            cmd.arg("--json");
        }
        if watch {
            cmd.args(["--watch", "--seconds", "0"]);
        }
        let output = cmd.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.stderr.is_empty());
        assert!(!String::from_utf8_lossy(&output.stdout).contains("cli-status-test-secret"));
        if human {
            let summary = String::from_utf8(output.stdout).unwrap();
            assert!(summary.contains("RUNNING"));
            assert!(!summary.starts_with('{'));
        } else {
            let value: Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(value, fixture["expected"]);
        }
        server.join().unwrap();
    }
}
