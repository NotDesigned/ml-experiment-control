//! Consolidated commands, purge previews and result waits.
use super::*;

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

/// The server sends the next Attempt of a preempted Run a moment later. A failed `wait` in
/// between makes a script submit the same work again.
#[test]
fn wait_follows_a_run_that_the_server_continues() {
    use serde_json::json;
    let temp = tempfile::tempdir().unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let base = format!("http://{}/ml-expd", listener.local_addr().unwrap());
    let mut responses = vec![("/api/health".into(), json!({"ok":true,"capabilities":[]}))];
    let mut attempts = Vec::new();
    for (current, state, pending) in [
        ("attempt-001", "PREEMPTED", true),
        ("attempt-002", "SUCCEEDED", false),
    ] {
        let identity = format!("r::{current}");
        attempts.push(json!({"attempt_id":current,"identity":identity,"state":state}));
        responses.extend([
            (
                "/api/runs/p/r".into(),
                json!({"project":"p","run_id":"r","current_attempt_id":current,
                "native_submission":{"submission_id":"action-0123456789abcdef",
                    "status":"VERIFIED","continuation_pending":pending},
                "evidence":{"scheduler":{"attempt_id":current,"state":state}}}),
            ),
            (
                "/api/runs/p/r/attempts".into(),
                json!({"project":"p","run_id":"r","current_attempt_id":current,
                "attempts":attempts}),
            ),
            (
                format!("/api/runs/p/r/attempts/{current}/collection"),
                json!({"project":"p","run_id":"r","attempt_id":current}),
            ),
        ]);
    }
    let server = serve_responses(listener, responses, "wait-secret");
    let output = command(temp.path())
        .current_dir(temp.path())
        .env("ML_EXPD_API_TOKEN", "wait-secret")
        .args(["--url", &base, "--json", "wait", "p/r"])
        .args(["--until", "succeeded", "--interval", "2"])
        .args(["--timeout", "20", "--tail", "0"])
        .output()
        .unwrap();
    server.join().unwrap();
    let progress = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{progress}");
    assert!(
        progress.contains("PREEMPTED; the server sends the next Attempt"),
        "{progress}"
    );
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["runs"][0]["attempt_id"], "attempt-002");
}

/// `--json` changes the output only. The executor of ml-exp.toml must not depend on it.
#[test]
fn exec_takes_its_executor_from_the_repository_with_and_without_json() {
    use std::io::{BufRead, BufReader, Read, Write};
    for json in [true, false] {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(
            temp.path().join("ml-exp.toml"),
            "project = \"demo\"\nexecutor = \"from-the-repository\"\n",
        )
        .unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/ml-expd", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            loop {
                let mut socket = BufReader::new(listener.accept().unwrap().0);
                let mut head = String::new();
                while !head.ends_with("\r\n\r\n") {
                    assert!(socket.read_line(&mut head).unwrap() > 0);
                }
                let length = head
                    .lines()
                    .find_map(|l| {
                        l.to_ascii_lowercase()
                            .strip_prefix("content-length: ")?
                            .parse()
                            .ok()
                    })
                    .unwrap_or(0);
                let mut body = vec![0; length];
                socket.read_exact(&mut body).unwrap();
                let started = head.starts_with("POST /ml-expd/api/exec ");
                let reply = if started {
                    r#"{"exec_id":"x","state":"SUCCEEDED","logs":[],"exit_code":0}"#
                } else {
                    r#"{"ok":true,"capabilities":[]}"#
                };
                write!(
                    socket.get_mut(),
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()
                )
                .unwrap();
                if started {
                    return serde_json::from_slice::<serde_json::Value>(&body).unwrap();
                }
            }
        });
        let mut cmd = command(temp.path());
        cmd.current_dir(temp.path())
            .env("ML_EXPD_API_TOKEN", "exec-secret")
            .args(["--url", &base]);
        if json {
            cmd.arg("--json");
        }
        cmd.args(["exec", "--detach", "--", "true"]);
        cmd.output().unwrap();
        let request = server.join().unwrap();
        assert_eq!(request["executor"], "from-the-repository");
        assert_eq!(request["project"], "demo");
    }
}

#[test]
fn a_batch_purge_needs_a_scope_and_never_takes_a_run_name_beside_a_filter() {
    let temp = tempfile::tempdir().unwrap();
    for extra in ["--failed", "--cancelled", "--terminal", "--older-than=30d"] {
        let output = command(temp.path())
            .args(["purge", "my-run", extra, "--discard"])
            .output()
            .unwrap();
        assert!(!output.status.success());
        let text = String::from_utf8_lossy(&output.stderr);
        assert!(text.contains("cannot be used with"), "{text}");
    }
    for (file, expected) in [
        (None, "-A for every Project"),
        (Some("project ="), "repo config line 1"),
    ] {
        if let Some(text) = file {
            std::fs::write(temp.path().join("ml-exp.toml"), text).unwrap();
        }
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/ml-expd", listener.local_addr().unwrap());
        let health = serde_json::json!({"ok":true,"capabilities":[]});
        let server = serve_responses(
            listener.try_clone().unwrap(),
            vec![("/api/health".into(), health)],
            "purge-secret",
        );
        let output = command(temp.path())
            .current_dir(temp.path())
            .env("ML_EXPD_API_TOKEN", "purge-secret")
            .args(["--url", &base, "purge", "--failed", "--discard"])
            .output()
            .unwrap();
        server.join().unwrap();
        assert!(!output.status.success());
        let text = String::from_utf8_lossy(&output.stderr);
        assert!(text.contains(expected), "{text}");
    }
}
