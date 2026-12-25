//! Update notices, JSON errors and proxy settings.
use super::*;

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

#[test]
fn list_active_asks_for_every_state_before_a_job_ends() {
    use serde_json::json;
    let temp = tempfile::tempdir().unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let base = format!("http://{}/ml-expd", listener.local_addr().unwrap());
    let states = "running,starting,queued,building,preparing_image,awaiting_submission,finalizing,submitting,unconfirmed";
    let answer = json!({"project": "demo", "runs": []});
    let responses = vec![
        ("/api/health".to_string(), json!({"capabilities": []})),
        (
            format!("/api/runs/demo?limit=20&include_expired=false&state={states}"),
            answer.clone(),
        ),
    ];
    let server = serve_responses(listener, responses, "cli-active-test-secret");
    let output = command(temp.path())
        .env("ML_EXPD_API_TOKEN", "cli-active-test-secret")
        .args(["--url", &base, "--json", "list", "--active", "--project"])
        .arg("demo")
        .output()
        .unwrap();
    assert_eq!(json_output(output), answer);
    server.join().unwrap();
}

/// Health answers, then the next request is refused as the server refuses a busy lock.
pub(super) fn serve_busy(listener: std::net::TcpListener) -> std::thread::JoinHandle<Vec<String>> {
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
