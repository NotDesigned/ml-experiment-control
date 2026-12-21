//! Real CLI process tests: no global environment mutation or external service.

use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Output};
use std::time::Duration;

use ml_exp_io::{create_private_dir, write_atomic};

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

#[test]
fn real_logs_and_metrics_commands_follow_the_original_saved_attempt() {
    use serde_json::{Value, json};
    use std::net::TcpListener;
    for (case, view) in [
        (
            r#"{"health":{"capabilities":[]},"saved":{"server":"https://example.test/ml-expd","project":"p","run_id":"r","config_sha256":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc","submission":{"project":"p","run_id":"r","attempt_id":"attempt-001","submission_id":"action-aaaaaaaaaaaaaaaa","status":"SUCCEEDED"}},"requests":["/api/submissions/action-aaaaaaaaaaaaaaaa","/api/attempts/p/r%3A%3Aattempt-001/logs?stream=both&lines=80"],"responses":{"/api/submissions/action-aaaaaaaaaaaaaaaa":{"project":"p","run_id":"r","attempt_id":"attempt-001","submission_id":"action-aaaaaaaaaaaaaaaa","status":"SUCCEEDED"},"/api/attempts/p/r%3A%3Aattempt-001/logs?stream=both&lines=80":{"project":"p","run_id":"r","attempt_id":"attempt-001","stdout":["loss 3.1"],"stderr":[],"metrics":[{"name":"validation_loss","value":3.1,"unit":"nats/token","step":10,"variant_id":"masked","protocol_sha256":"sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd","checkpoint_sha256":"sha256:eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee","numerator":31.0,"denominator":10,"dataset":"fineweb-v1"}],"evaluation_status":"PARTIAL","next_cursor":null}},"expected":{"project":"p","run_id":"r","attempt_id":"attempt-001","stdout":["loss 3.1"],"stderr":[],"metrics":[{"name":"validation_loss","value":3.1,"unit":"nats/token","step":10,"variant_id":"masked","protocol_sha256":"sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd","checkpoint_sha256":"sha256:eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee","numerator":31.0,"denominator":10,"dataset":"fineweb-v1"}],"evaluation_status":"PARTIAL","next_cursor":null}}"#,
            "logs",
        ),
        (
            r#"{"health":{"capabilities":[]},"saved":{"server":"https://example.test/ml-expd","project":"p","run_id":"r","config_sha256":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc","submission":{"project":"p","run_id":"r","attempt_id":"attempt-002","submission_id":"action-aaaaaaaaaaaaaaaa","status":"SUCCEEDED"}},"requests":["/api/submissions/action-aaaaaaaaaaaaaaaa","/api/attempts/p/r%3A%3Aattempt-002/metrics?max_points=2000"],"responses":{"/api/submissions/action-aaaaaaaaaaaaaaaa":{"project":"p","run_id":"r","attempt_id":"attempt-002","submission_id":"action-aaaaaaaaaaaaaaaa","status":"SUCCEEDED"},"/api/attempts/p/r%3A%3Aattempt-002/metrics?max_points=2000":{"project":"p","run_id":"r","attempt_id":"attempt-002","stdout":["loss 3.1"],"stderr":[],"metrics":[{"name":"validation_loss","value":3.1,"unit":"nats/token","step":10,"variant_id":"masked","protocol_sha256":"sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd","checkpoint_sha256":"sha256:eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee","numerator":31.0,"denominator":10,"dataset":"fineweb-v1"}],"evaluation_status":"PARTIAL","next_cursor":null}},"expected":{"project":"p","run_id":"r","attempt_id":"attempt-002","stdout":["loss 3.1"],"stderr":[],"metrics":[{"name":"validation_loss","value":3.1,"unit":"nats/token","step":10,"variant_id":"masked","protocol_sha256":"sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd","checkpoint_sha256":"sha256:eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee","numerator":31.0,"denominator":10,"dataset":"fineweb-v1"}],"evaluation_status":"PARTIAL","next_cursor":null}}"#,
            "metrics",
        ),
    ] {
        let fixture: Value = serde_json::from_str(case).unwrap();
        let temp = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let base = format!("http://{}/ml-expd", listener.local_addr().unwrap());
        let state = temp.path().join("saved.json");
        let mut saved = fixture["saved"].clone();
        saved["server"] = json!(&base);
        write_atomic(&state, &serde_json::to_vec(&saved).unwrap(), true).unwrap();
        let mut responses = vec![("/api/health".to_string(), fixture["health"].clone())];
        responses.extend(fixture["requests"].as_array().unwrap().iter().map(|p| {
            let path = p.as_str().unwrap();
            (path.to_owned(), fixture["responses"][path].clone())
        }));
        let server = serve_responses(listener, responses, "cli-read-test-secret");
        let result = json_output(
            command(temp.path())
                .env("ML_EXPD_API_TOKEN", "cli-read-test-secret")
                .args(["--url", &base, "--json", "run", view, "--state"])
                .arg(&state)
                .output()
                .unwrap(),
        );
        assert_eq!(result, fixture["expected"]);
        server.join().unwrap();

        if view == "logs" {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let base = format!("http://{}/ml-expd", listener.local_addr().unwrap());
            let plain_state = temp.path().join("saved-plain.json");
            let mut saved = fixture["saved"].clone();
            saved["server"] = json!(&base);
            write_atomic(&plain_state, &serde_json::to_vec(&saved).unwrap(), true).unwrap();
            let mut responses = vec![("/api/health".to_string(), fixture["health"].clone())];
            responses.extend(fixture["requests"].as_array().unwrap().iter().map(|p| {
                let path = p.as_str().unwrap();
                (path.to_owned(), fixture["responses"][path].clone())
            }));
            let server = serve_responses(listener, responses, "cli-read-test-secret");
            let plain = command(temp.path())
                .env("ML_EXPD_API_TOKEN", "cli-read-test-secret")
                .args(["--url", &base, "run", "logs", "--state"])
                .arg(&plain_state)
                .output()
                .unwrap();
            assert!(plain.status.success());
            assert_eq!(String::from_utf8(plain.stdout).unwrap().trim(), "loss 3.1");
            server.join().unwrap();
        }
    }
}

fn serve_responses(
    listener: std::net::TcpListener,
    responses: Vec<(String, serde_json::Value)>,
    token: &'static str,
) -> std::thread::JoinHandle<()> {
    use std::time::Instant;
    std::thread::spawn(move || {
        for (path, body) in responses {
            let deadline = Instant::now() + Duration::from_secs(10);
            let (mut socket, _) = loop {
                match listener.accept() {
                    Ok(value) => break value,
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            && Instant::now() < deadline =>
                    {
                        std::thread::sleep(Duration::from_millis(5))
                    }
                    Err(e) => panic!("missing CLI request {path}: {e}"),
                }
            };
            socket.set_nonblocking(false).unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut bytes = Vec::new();
            while !bytes.ends_with(b"\r\n\r\n") {
                let mut byte = [0];
                socket.read_exact(&mut byte).unwrap();
                bytes.push(byte[0]);
                assert!(bytes.len() < 8192);
            }
            let request = String::from_utf8(bytes).unwrap();
            assert!(
                request.starts_with(&format!("GET /ml-expd{path} HTTP/1.1")),
                "{request}"
            );
            assert!(
                request
                    .to_ascii_lowercase()
                    .contains(&format!("authorization: bearer {token}\r\n"))
            );
            let body = serde_json::to_vec(&body).unwrap();
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .unwrap();
            socket.write_all(&body).unwrap();
        }
    })
}

#[test]
fn invalid_watch_duration_is_rejected_before_connection_or_configuration_io() {
    let temp = tempfile::tempdir().unwrap();
    for seconds in ["NaN", "inf", "-1", "1e300"] {
        let output = command(temp.path())
            .args(["run", "status", "--watch"])
            .arg(format!("--seconds={seconds}"))
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert_eq!(
            String::from_utf8(output.stderr).unwrap().trim(),
            "status --seconds must be finite and nonnegative"
        );
    }
    assert_eq!(std::fs::read_dir(temp.path()).unwrap().count(), 0);
}
#[test]
fn invalid_native_submission_is_rejected_before_loading_credentials() {
    let temp = tempfile::tempdir().unwrap();
    for args in [
        vec![
            "run",
            "prepare",
            "--project",
            "demo",
            "--run",
            "train",
            "--max-gpu-hours=NaN",
        ],
        vec![
            "run",
            "execute",
            "action-0123456789abcdef",
            "--confirmation",
            "wrong",
        ],
        vec![
            "run",
            "preparation",
            "--project",
            "../foreign",
            "--run",
            "train",
        ],
    ] {
        let output = command(temp.path()).args(args).output().unwrap();
        assert!(!output.status.success());
        assert!(
            String::from_utf8(output.stderr)
                .unwrap()
                .contains("invalid submission")
        );
        assert!(output.stdout.is_empty());
    }
    assert_eq!(std::fs::read_dir(temp.path()).unwrap().count(), 0);
}

#[test]
fn create_run_rejects_bad_request_before_configuration_or_credentials() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("request.json");
    std::fs::write(
        &input,
        br#"{"run_id":"invalid/identity","runtime_id":"invalid"}"#,
    )
    .unwrap();
    let output = command(temp.path())
        .args(["run", "create", "--project", "demo", "--file"])
        .arg(&input)
        .env(
            "ML_EXPD_CLIENT_CONFIG",
            temp.path().join("must-not-read.json"),
        )
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("Run request")
    );
    assert_eq!(std::fs::read_dir(temp.path()).unwrap().count(), 1);
}

#[test]
fn derived_metrics_have_their_own_command_with_an_exact_confirmation() {
    let temp = tempfile::tempdir().unwrap();
    let help = command(temp.path())
        .args(["run", "append-derived", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success());
    let text = String::from_utf8(help.stdout).unwrap();
    for option in [
        "--project",
        "--run",
        "--attempt",
        "--metrics",
        "--confirmation",
    ] {
        assert!(text.contains(option), "{option}");
    }
    let missing = command(temp.path())
        .args([
            "run",
            "append-derived",
            "--project",
            "demo",
            "--run",
            "train",
        ])
        .output()
        .unwrap();
    assert!(!missing.status.success());
}

#[test]
fn a_wandb_rebuild_has_its_own_command_with_an_exact_confirmation() {
    let temp = tempfile::tempdir().unwrap();
    let help = command(temp.path())
        .args(["run", "rebuild-wandb", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success());
    let text = String::from_utf8(help.stdout).unwrap();
    for option in [
        "--project",
        "--run",
        "--attempt",
        "--exclude-names",
        "--confirmation",
    ] {
        assert!(text.contains(option), "{option}");
    }
    let missing = command(temp.path())
        .args([
            "run",
            "rebuild-wandb",
            "--project",
            "demo",
            "--run",
            "train",
        ])
        .output()
        .unwrap();
    assert!(!missing.status.success());
}

#[test]
fn local_attachment_has_official_help_and_watch_finish_are_exclusive() {
    let temp = tempfile::tempdir().unwrap();
    let help = command(temp.path())
        .args(["run", "attach", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success());
    let text = String::from_utf8(help.stdout).unwrap();
    for option in ["--metrics", "--state", "--watch", "--finish"] {
        assert!(text.contains(option));
    }
    let conflict = command(temp.path())
        .args([
            "run",
            "attach",
            "--project",
            "demo",
            "--file",
            "local.json",
            "--metrics",
            "metrics.jsonl",
            "--state",
            "attach.json",
            "--watch",
            "--finish",
            "succeeded",
        ])
        .output()
        .unwrap();
    assert!(!conflict.status.success());
    assert!(String::from_utf8_lossy(&conflict.stderr).contains("cannot be used"));
}

#[test]
fn the_default_help_is_short_and_help_all_hides_nothing() {
    let temp = tempfile::tempdir().unwrap();
    let help = |argument: &str| {
        let output = command(temp.path()).arg(argument).output().unwrap();
        assert!(output.status.success());
        String::from_utf8(output.stdout).unwrap()
    };
    let short = help("--help");
    for word in [
        "submit",
        "list",
        "status",
        "logs",
        "metrics",
        "results",
        "cancel",
        "retry",
        "purge",
        "update",
        "--help-all",
    ] {
        assert!(short.contains(word), "{word}");
    }
    for word in ["admin", "contract", "project", "run "] {
        assert!(
            !short
                .lines()
                .any(|line| line.trim_start().starts_with(word)),
            "{word}"
        );
    }
    let all = help("--help-all");
    for word in ["submit", "run", "admin", "project", "source", "debug"] {
        assert!(
            all.lines().any(|line| line.trim_start().starts_with(word)),
            "{word}"
        );
    }
}

#[test]
fn single_run_commands_require_explicit_run_even_when_latest_json_exists() {
    let temp = tempfile::tempdir().unwrap();
    let sub_dir = temp.path().join(".config/ml-exp/submissions");
    create_private_dir(&sub_dir).unwrap();
    write_atomic(
        &sub_dir.join("latest.json"),
        br#"{"project":"demo","run_id":"implicit-trap","submission_id":"action-0123456789abcdef","unsettled":false}"#,
        true,
    )
    .unwrap();
    for args in [
        vec!["logs"],
        vec!["results"],
        vec!["retry"],
        vec!["cancel"],
        vec!["purge"],
        vec!["metrics"],
        vec!["status", "-w"],
    ] {
        let output = command(temp.path()).args(&args).output().unwrap();
        assert!(!output.status.success(), "unexpected success for {args:?}");
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("<RUN>") || stderr.contains("<RUNS>"),
            "expected explicit <RUN> guidance for {args:?}, got: {stderr}"
        );
    }
}

#[test]
fn server_version_auto_update_notice_appears_in_human_mode_and_stays_silent_in_json() {
    use serde_json::json;
    use std::net::TcpListener;

    for (json_flag, no_check) in [(false, false), (true, false), (false, true)] {
        let temp = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let base = format!("http://{}/ml-expd", listener.local_addr().unwrap());
        let responses = vec![
            (
                "/api/health".to_string(),
                json!({"ok": true, "server_version": "99.1.0", "capabilities": []}),
            ),
            (
                "/api/runs/demo?limit=20".to_string(),
                json!({"project": "demo", "runs": []}),
            ),
        ];
        let server = serve_responses(listener, responses, "cli-update-test-secret");
        let mut cmd = command(temp.path());
        cmd.env("ML_EXPD_API_TOKEN", "cli-update-test-secret")
            .args(["--url", &base, "list", "--project", "demo"]);
        if json_flag {
            cmd.arg("--json");
        }
        if no_check {
            cmd.env("ML_EXPD_NO_UPDATE_CHECK", "1");
        }
        let output = cmd.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        if !json_flag && !no_check {
            assert!(stderr.contains("Update available: v99.1.0"), "{stderr}");
            assert!(stderr.contains("ml-exp update"), "{stderr}");
            assert!(
                temp.path()
                    .join(".config/ml-exp/update-check.json")
                    .is_file()
            );
        } else {
            assert!(stderr.is_empty(), "unexpected stderr: {stderr}");
        }
        server.join().unwrap();
    }
}

/// Health answers, then the next request is refused as the server refuses a busy lock.
fn serve_busy(listener: std::net::TcpListener) -> std::thread::JoinHandle<Vec<String>> {
    use std::time::Instant;
    std::thread::spawn(move || {
        let mut paths = Vec::new();
        for index in 0..2 {
            let deadline = Instant::now() + Duration::from_secs(10);
            let (mut socket, _) = loop {
                match listener.accept() {
                    Ok(value) => break value,
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            && Instant::now() < deadline =>
                    {
                        std::thread::sleep(Duration::from_millis(5))
                    }
                    Err(e) => panic!("missing CLI request {index}: {e}"),
                }
            };
            socket.set_nonblocking(false).unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut bytes = Vec::new();
            while !bytes.ends_with(b"\r\n\r\n") {
                let mut byte = [0];
                socket.read_exact(&mut byte).unwrap();
                bytes.push(byte[0]);
                assert!(bytes.len() < 8192);
            }
            let request = String::from_utf8(bytes).unwrap();
            paths.push(request.lines().next().unwrap().to_owned());
            let (status, code, body) = if index == 0 {
                ("200 OK", "", r#"{"ok":true,"capabilities":[]}"#)
            } else {
                (
                    "503 Service Unavailable",
                    "X-ML-Expd-Error-Code: CLOUD_RUN_BUSY\r\n",
                    r#"{"code":"CLOUD_RUN_BUSY","detail":"another cloud operation is in progress"}"#,
                )
            };
            write!(
                socket,
                "HTTP/1.1 {status}\r\n{code}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        }
        paths
    })
}

#[test]
fn json_mode_prints_one_error_document_on_stdout_and_still_fails() {
    use serde_json::Value;
    use std::net::TcpListener;
    for (view, json) in [("status", true), ("diagnose", true), ("status", false)] {
        let temp = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let base = format!("http://{}/ml-expd", listener.local_addr().unwrap());
        let server = serve_busy(listener);
        let mut cmd = command(temp.path());
        cmd.env("ML_EXPD_API_TOKEN", "cli-busy-test-secret").args([
            "--url",
            &base,
            "run",
            view,
            "--project",
            "p",
            "--run",
            "r",
        ]);
        if json {
            cmd.arg("--json");
        }
        let output = cmd.output().unwrap();
        let paths = server.join().unwrap();
        assert!(!output.status.success(), "{view}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("CLOUD_RUN_BUSY"), "{view}: {stderr}");
        assert!(paths[1].starts_with("GET /ml-expd/api/"), "{paths:?}");
        if !json {
            assert!(output.stdout.is_empty(), "{view}");
            continue;
        }
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(!stdout.contains("cli-busy-test-secret"));
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["error"]["code"], "CLOUD_RUN_BUSY", "{view}");
        assert_eq!(value["error"]["http_status"], 503, "{view}");
        assert!(
            value["error"]["message"]
                .as_str()
                .unwrap()
                .contains("CLOUD_RUN_BUSY")
        );
        assert_eq!(value.as_object().unwrap().len(), 1);
    }
}

#[test]
fn explicit_proxy_config_redacts_secrets_and_routes_when_enabled() {
    let temp = tempfile::tempdir().unwrap();
    let token_file = temp.path().join("token");
    write_atomic(&token_file, b"proxy-cli-test-secret\n", true).unwrap();

    // 1. Saving an authenticated proxy URL redacts credentials in `config show`.
    let saved = json_output(
        command(temp.path())
            .args([
                "config",
                "set",
                "--proxy",
                "http://alice:proxy-super-secret@127.0.0.1:7897",
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(saved["proxy"], "http://alice:***@127.0.0.1:7897");
    assert!(!saved.to_string().contains("proxy-super-secret"));

    // 2. Explicit `--proxy` routes API traffic through the specified HTTP proxy.
    let proxy_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy_addr = proxy_listener.local_addr().unwrap();
    let proxy_server = std::thread::spawn(move || {
        let (mut socket, _) = proxy_listener.accept().unwrap();
        socket.set_nonblocking(false).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut req = Vec::new();
        while !req.ends_with(b"\r\n\r\n") {
            let mut b = [0];
            socket.read_exact(&mut b).unwrap();
            req.push(b[0]);
            assert!(req.len() < 8192);
        }
        let req = String::from_utf8(req).unwrap().to_lowercase();
        assert!(
            req.starts_with("get http://127.0.0.1:9/api/health http/1.1"),
            "{req}"
        );
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Length: 29\r\nConnection: close\r\n\r\n{\"ok\":true,\"capabilities\":[]}",
            )
            .unwrap();
    });
    let checked = json_output(
        command(temp.path())
            .env("ML_EXPD_API_URL", "http://127.0.0.1:9")
            .env("ML_EXPD_API_TOKEN_FILE", &token_file)
            .args(["--proxy", &format!("http://{proxy_addr}"), "check"])
            .output()
            .unwrap(),
    );
    assert_eq!(checked, serde_json::json!({"ok":true,"capabilities":[]}));
    proxy_server.join().unwrap();

    // 3. `config set --proxy system` clears saved explicit proxy and opts in to HTTP_PROXY.
    let sys_saved = json_output(
        command(temp.path())
            .args(["config", "set", "--proxy", "system"])
            .output()
            .unwrap(),
    );
    assert!(sys_saved.get("proxy").is_none());
    assert_eq!(sys_saved["use_system_proxy"], true);

    let sys_proxy_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let sys_proxy_addr = sys_proxy_listener.local_addr().unwrap();
    let sys_proxy_server = std::thread::spawn(move || {
        let (mut socket, _) = sys_proxy_listener.accept().unwrap();
        socket.set_nonblocking(false).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut req = Vec::new();
        while !req.ends_with(b"\r\n\r\n") {
            let mut b = [0];
            socket.read_exact(&mut b).unwrap();
            req.push(b[0]);
            assert!(req.len() < 8192);
        }
        let req = String::from_utf8(req).unwrap().to_lowercase();
        assert!(
            req.starts_with("get http://127.0.0.1:9/api/health http/1.1"),
            "{req}"
        );
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Length: 29\r\nConnection: close\r\n\r\n{\"ok\":true,\"capabilities\":[]}",
            )
            .unwrap();
    });
    let sys_checked = json_output(
        command(temp.path())
            .env("ML_EXPD_API_URL", "http://127.0.0.1:9")
            .env("ML_EXPD_API_TOKEN_FILE", &token_file)
            .env("HTTP_PROXY", format!("http://{sys_proxy_addr}"))
            .env("NO_PROXY", "")
            .arg("check")
            .output()
            .unwrap(),
    );
    assert_eq!(
        sys_checked,
        serde_json::json!({"ok":true,"capabilities":[]})
    );
    sys_proxy_server.join().unwrap();

    // 4. `--proxy direct` overrides saved `use_system_proxy: true` and ignores HTTP_PROXY.
    let direct_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let direct_base = format!("http://{}", direct_listener.local_addr().unwrap());
    let direct_server = std::thread::spawn(move || {
        let (mut socket, _) = direct_listener.accept().unwrap();
        socket.set_nonblocking(false).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut req = Vec::new();
        while !req.ends_with(b"\r\n\r\n") {
            let mut b = [0];
            socket.read_exact(&mut b).unwrap();
            req.push(b[0]);
            assert!(req.len() < 8192);
        }
        let req = String::from_utf8(req).unwrap().to_lowercase();
        assert!(req.starts_with("get /api/health http/1.1"), "{req}");
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Length: 29\r\nConnection: close\r\n\r\n{\"ok\":true,\"capabilities\":[]}",
            )
            .unwrap();
    });
    let direct_checked = json_output(
        command(temp.path())
            .env("ML_EXPD_API_URL", &direct_base)
            .env("ML_EXPD_API_TOKEN_FILE", &token_file)
            .env("HTTP_PROXY", "http://127.0.0.1:1")
            .env("ALL_PROXY", "http://127.0.0.1:1")
            .args(["--proxy", "direct", "check"])
            .output()
            .unwrap(),
    );
    assert_eq!(
        direct_checked,
        serde_json::json!({"ok":true,"capabilities":[]})
    );
    direct_server.join().unwrap();
}

#[test]
fn grouped_help_and_consolidated_v033_commands_preserve_backwards_compatibility() {
    let temp = tempfile::tempdir().unwrap();

    // 1. Top-level `--help`, `-h`, and `help` render the 4-group layout with 17 primary commands.
    for flag in ["--help", "-h", "help"] {
        let out = command(temp.path()).arg(flag).output().unwrap();
        assert!(out.status.success(), "{flag}");
        let text = String::from_utf8(out.stdout).unwrap();
        for heading in [
            "Execute & Evaluate:",
            "Observe & Compare:",
            "Lifecycle & Artifacts:",
            "Compute, Data & Setup:",
        ] {
            assert!(text.contains(heading), "missing {heading} in {flag}");
        }
        for cmd in [
            "submit",
            "attach-eval",
            "exec",
            "list",
            "status",
            "logs",
            "compare",
            "wait",
            "resume",
            "cancel",
            "results",
            "purge",
            "backend",
            "agent",
            "data",
            "config",
            "update",
        ] {
            assert!(text.contains(cmd), "missing {cmd} in {flag}");
        }
    }

    // 2. `update --changelog` works offline in both human text and `--json` modes.
    let cl_text = command(temp.path())
        .args(["update", "--changelog"])
        .output()
        .unwrap();
    assert!(cl_text.status.success());
    assert!(String::from_utf8_lossy(&cl_text.stdout).contains(env!("CARGO_PKG_VERSION")));

    let cl_json = json_output(
        command(temp.path())
            .args(["--json", "update", "--changelog"])
            .output()
            .unwrap(),
    );
    assert!(cl_json["entries"].as_array().is_some_and(|a| !a.is_empty()));

    // 3. Bare `resume` and `compare` refuse implicit targets with `<RUN>` / `<RUNS>`.
    for bare in ["resume", "compare"] {
        let out = command(temp.path()).arg(bare).output().unwrap();
        assert!(!out.status.success(), "{bare}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains("<RUN>") || err.contains("<RUNS>"), "{err}");
    }

    // 4. Folded legacy subcommands retain working `--help` pages for scripts & muscle memory.
    for legacy in [
        "ps",
        "show",
        "checkpoints",
        "metrics",
        "cat",
        "state",
        "pause",
        "storage",
        "retry",
        "rescale",
        "reconcile",
        "env",
        "changelog",
    ] {
        let out = command(temp.path())
            .args([legacy, "--help"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{legacy} --help failed");
    }
}

#[test]
fn purge_preview_reports_a_pinned_attempt_without_sending_mutations() {
    use serde_json::json;
    use std::net::TcpListener;

    for filter_failed in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let base = format!("http://{}/ml-expd", listener.local_addr().unwrap());
        let responses = vec![
            ("/api/health".into(), json!({"ok":true,"capabilities":[]})),
            (
                "/api/storage?project=demo&live=true".into(),
                json!({"attempts":[{
                    "project":"demo","run_id":"train","attempt_id":"attempt-002",
                    "state_storage":"LIVE","run_state":"FAILED","state_bytes":42,
                    "keep_state":true,"active_dependents":[]
                }]}),
            ),
        ];
        let server = serve_responses(listener.try_clone().unwrap(), responses, "preview-secret");
        let mut cmd = command(temp.path());
        cmd.current_dir(temp.path())
            .env("ML_EXPD_API_TOKEN", "preview-secret")
            .args([
                "--url",
                &base,
                "--json",
                "purge",
                "--project",
                "demo",
                "--unpin",
                "--dry-run",
            ]);
        if filter_failed {
            cmd.arg("--failed");
        }
        let output = cmd.output().unwrap();
        server.join().unwrap();
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
        let preview = json_output(output);
        assert_eq!(preview["dry_run"], true);
        if !filter_failed {
            assert_eq!(preview["unpin_only"], true);
        }
        assert_eq!(preview["matched"][0]["attempt_id"], "attempt-002");
        assert_eq!(preview["matched"][0]["keep_state"], true);
        assert_eq!(preview["total_bytes"], 42);
    }
}

#[test]
fn results_ready_pins_the_first_attempt_and_only_reads_after_training() {
    use serde_json::json;
    let temp = tempfile::tempdir().unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let base = format!("http://{}/ml-expd", listener.local_addr().unwrap());
    let mut responses = vec![(
        "/api/health".into(),
        json!({
            "ok":true, "capabilities":["native-scheduler-observation.v1"]
        }),
    )];
    let mut attempts =
        vec![json!({"attempt_id":"attempt-001","identity":"r::attempt-001","state":"SUCCEEDED"})];
    for (current, state, ready) in [
        ("attempt-001", "SUCCEEDED", false),
        ("attempt-002", "RUNNING", true),
    ] {
        if ready {
            attempts.push(json!({"attempt_id":current,"identity":"r::attempt-002","state":state}));
        }
        responses.extend([
            (
                "/api/runs/p/r".into(),
                json!({"project":"p","run_id":"r",
                "evidence":{"scheduler":{"attempt_id":current,"state":state}}}),
            ),
            (
                "/api/runs/p/r/attempts".into(),
                json!({"project":"p","run_id":"r",
                "current_attempt_id":current,"attempts":attempts}),
            ),
            (
                "/api/runs/p/r/attempts/attempt-001/collection".into(),
                json!({
                "project":"p","run_id":"r","attempt_id":"attempt-001",
                "training":{"status":"COMPLETED","exit_code":0},
                "status":if ready {"AVAILABLE"} else {"NOT_OBSERVED"},
                "verification":if ready {"SHA256_VERIFIED"} else {"PENDING"},
                "download_available":ready}),
            ),
        ]);
    }
    responses.push(("/api/attempts/p/r%3A%3Aattempt-001/show".into(),json!({
        "run_id":"r","scope":{"project":"p","scope_type":"attempt","object_id":"r::attempt-001"},
        "attempt":{"attempt_id":"attempt-001"},
        "evidence":{"scheduler":{"attempt_id":"attempt-001","state":"SUCCEEDED"}}
    })));
    let server = serve_responses(listener, responses, "wait-secret");
    let output = command(temp.path())
        .current_dir(temp.path())
        .env("ML_EXPD_API_TOKEN", "wait-secret")
        .args([
            "--url",
            &base,
            "--json",
            "wait",
            "p/r",
            "--until",
            "results-ready",
            "--interval",
            "2",
            "--timeout",
            "10",
            "--tail",
            "0",
        ])
        .output()
        .unwrap();
    server.join().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "SATISFIED");
    assert_eq!(result["runs"][0]["attempt_id"], "attempt-001");
    assert_eq!(result["runs"][0]["publication"]["download_available"], true);
}
