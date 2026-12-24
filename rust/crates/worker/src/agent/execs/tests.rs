//! What the server hears about a diagnostic command, for each way it can end.
use super::*;
use serde_json::{Value, json};
use std::net::TcpListener;

fn exec(command: &[&str]) -> ClaimedExec {
    serde_json::from_value(json!({
        "exec_id":"x","lease_id":"lease","runtime_name":"host","cpus":1,"memory_gb":1,
        "max_time_seconds":60,"command":command,
        "mounted_runs":{"base-run":"/data/base/state"},"env":{"GIVEN":"by-the-user"}
    }))
    .unwrap()
}
/// Run it against a server that accepts every report, and return them all.
fn reports(ex: ClaimedExec, work_root: &Path) -> Vec<ExecStateReport> {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let server = format!("http://{}", listener.local_addr().unwrap());
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .unwrap();
    let heard = thread::spawn(move || {
        let mut heard = Vec::new();
        loop {
            let mut socket = BufReader::new(listener.accept().unwrap().0);
            let mut head = String::new();
            while !head.ends_with("\r\n\r\n") {
                assert!(socket.read_line(&mut head).unwrap() > 0);
            }
            assert!(head.starts_with("POST /api/agent/v1/exec/x/state "));
            let length = head
                .lines()
                .find_map(|line| {
                    let line = line.to_ascii_lowercase();
                    line.strip_prefix("content-length: ")?.parse().ok()
                })
                .unwrap();
            let mut body = vec![0; length];
            socket.read_exact(&mut body).unwrap();
            let report: ExecStateReport = serde_json::from_slice(&body).unwrap();
            let reply = r#"{"ok":true,"exec_id":"x","state":"RUNNING"}"#;
            write!(
                socket.get_mut(),
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                reply.len()
            )
            .unwrap();
            let ended = report.state != AgentJobState::Running;
            heard.push(report);
            if ended {
                return heard;
            }
        }
    });
    let runtimes = BTreeMap::from([("host".to_owned(), PathBuf::from("python3"))]);
    let path = "/usr/bin:/bin";
    spawn_claimed_exec(
        ex, "session", &runtimes, path, &server, "token", work_root, &client,
    );
    let heard = heard.join().unwrap();
    for report in &heard {
        assert_eq!(
            (report.session_id.as_str(), report.lease_id.as_str()),
            ("session", "lease")
        );
        assert!(!report.replace_logs);
    }
    heard
}
/// The last report: its state, its exit code and every line that was sent.
fn end(ex: ClaimedExec) -> (AgentJobState, Option<i32>, Vec<String>) {
    let root = tempfile::tempdir().unwrap();
    let heard = reports(ex, root.path());
    let gone = Instant::now() + Duration::from_secs(5);
    while root.path().join("runs/.exec/x").exists() {
        assert!(
            Instant::now() < gone,
            "the directory of an ended exec stays"
        );
        thread::sleep(Duration::from_millis(20));
    }
    let last = heard.last().unwrap();
    let lines = heard.iter().flat_map(|r| r.log_lines.clone()).collect();
    (last.state, last.exit_code, lines)
}

#[test]
fn a_command_sees_its_mounts_and_its_exit_code_is_reported() {
    let show = "echo $ML_EXP_MOUNT_BASE_RUN $ML_EXP_EXECUTOR_KIND $GIVEN; echo \"[$CUDA_VISIBLE_DEVICES]\" >&2; echo $MOUNTED_RUNS_JSON; readlink mounted_runs/base-run";
    let (state, code, mut lines) = end(exec(&["sh", "-c", show]));
    lines.sort();
    assert_eq!((state, code), (AgentJobState::Succeeded, Some(0)));
    assert_eq!(
        lines,
        [
            "/data/base/state",
            "/data/base/state agent by-the-user",
            "[]",
            r#"{"base-run":"/data/base/state"}"#,
        ]
    );
    let mut on_gpus = exec(&["sh", "-c", "echo $CUDA_VISIBLE_DEVICES; exit 3"]);
    on_gpus.assigned_gpu_indices = vec![2, 5];
    assert_eq!(
        end(on_gpus),
        (AgentJobState::Failed, Some(3), vec!["2,5".into()])
    );
    let mut script = exec(&[]);
    script.script = Some("import sys; print('from a script'); sys.exit(4)".into());
    assert_eq!(
        end(script),
        (AgentJobState::Failed, Some(4), vec!["from a script".into()])
    );
}

#[test]
fn a_command_that_cannot_start_says_why_and_is_never_running() {
    let root = tempfile::tempdir().unwrap();
    let blocked = root.path().join("a-file");
    fs::write(&blocked, b"").unwrap();
    for (ex, work_root, code, cause) in [
        (exec(&[]), root.path(), 2, "no command or script provided"),
        (
            exec(&["/no/such/program"]),
            root.path(),
            127,
            "failed to spawn '/no/such/program'",
        ),
        (
            exec(&["true"]),
            blocked.as_path(),
            1,
            "failed to create exec workdir",
        ),
    ] {
        let heard = reports(ex, work_root);
        assert_eq!(heard.len(), 1, "{cause}");
        assert_eq!(
            (heard[0].state, heard[0].exit_code),
            (AgentJobState::Failed, Some(code))
        );
        assert!(
            heard[0].log_lines[0].contains(cause),
            "{:?}",
            heard[0].log_lines
        );
    }
}

#[test]
fn a_command_over_its_time_is_stopped_with_its_children() {
    let mut slow = exec(&["sh", "-c", "echo started; sleep 60 & wait"]);
    slow.max_time_seconds = 1; // The agent gives at least ten seconds.
    let (state, code, lines) = end(slow);
    assert_eq!((state, code), (AgentJobState::Timeout, Some(124)));
    assert_eq!(lines, ["started", "[ml-exp exec] timed out after 1s"]);
}

#[test]
fn a_running_command_is_reported_before_its_output() {
    let root = tempfile::tempdir().unwrap();
    let heard = reports(
        exec(&["sh", "-c", "echo one; sleep 1; echo two"]),
        root.path(),
    );
    let first: Value = json!(heard[0]);
    assert_eq!(
        (heard[0].state, heard[0].exit_code),
        (AgentJobState::Running, None)
    );
    assert!(first.get("log_lines").is_none());
    // The first line does not wait for the second.
    assert_eq!(heard[1].log_lines, ["one"]);
    let lines: Vec<_> = heard.iter().flat_map(|r| &r.log_lines).collect();
    assert_eq!(lines, ["one", "two"]);
}
