//! Logs, metrics, derived metrics and help.
use super::*;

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

pub(super) fn serve_responses(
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
fn too_many_log_lines_are_refused_with_the_option_that_reads_them_all() {
    for count in ["0", "20000"] {
        let temp = tempfile::tempdir().unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let base = format!("http://{}/ml-expd", listener.local_addr().unwrap());
        let health = serde_json::json!({"ok":true,"capabilities":[]});
        let server = serve_responses(
            listener,
            vec![("/api/health".into(), health)],
            "cli-lines-test-secret",
        );
        let output = command(temp.path())
            .env("ML_EXPD_API_TOKEN", "cli-lines-test-secret")
            .args(["--url", &base, "logs", "demo/train", "-n", count])
            .output()
            .unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("--lines"), "{stderr}");
        assert!(stderr.contains("1 to 10000"), "{stderr}");
        assert!(stderr.contains("--all"), "{stderr}");
        server.join().unwrap();
    }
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
