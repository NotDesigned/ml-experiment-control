//! What the server hears about a diagnostic command, for each way it can end.
use super::*;
use crate::agent::tests::{accepting, direct_client, shared_state};
use serde_json::{Value, json};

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
    let shared = shared_state();
    let heard = reports_with(ex, work_root, "token", &shared);
    // Nothing of an ended command keeps the agent from its idle end or an upgrade.
    let gone = Instant::now() + Duration::from_secs(5);
    while shared.lock().unwrap().busy() > 0 {
        assert!(Instant::now() < gone, "an ended exec still holds the agent");
        thread::sleep(Duration::from_millis(20));
    }
    heard
}
fn reports_with(
    ex: ClaimedExec,
    work_root: &Path,
    token: &str,
    shared: &Arc<Mutex<SharedState>>,
) -> Vec<ExecStateReport> {
    let (server, requests) = accepting();
    let runtimes = BTreeMap::from([("host".to_owned(), PathBuf::from("python3"))]);
    let path = "/usr/bin:/bin";
    let client = direct_client();
    spawn_claimed_exec(
        ex, shared, &runtimes, path, &server, token, work_root, &client,
    );
    let mut heard: Vec<ExecStateReport> = Vec::new();
    while heard
        .last()
        .is_none_or(|report| !report.state.is_terminal())
    {
        let (path, body) = requests.recv().unwrap();
        assert_eq!(path, "/api/agent/v1/exec/x/state");
        assert!(body.len() <= 512 * 1024, "the server refuses a larger body");
        heard.push(serde_json::from_slice(&body).unwrap());
    }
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
    // In the second one only a child is left, which still holds the output.
    let ended = ["echo started; sleep 60 & wait", "echo started; sleep 60 &"].map(|script| {
        thread::spawn(move || {
            let mut slow = exec(&["sh", "-c", script]);
            slow.max_time_seconds = 1; // The agent gives at least ten seconds.
            end(slow)
        })
    });
    for ended in ended {
        let (state, code, lines) = ended.join().unwrap();
        assert_eq!((state, code), (AgentJobState::Timeout, Some(124)));
        assert_eq!(lines, ["started", "[ml-exp exec] timed out after 10s"]);
    }
}

#[test]
fn the_end_of_a_long_output_and_the_exit_code_arrive() {
    let (state, code, lines) = end(exec(&["sh", "-c", "seq 1 200000; exit 3"]));
    assert_eq!((state, code), (AgentJobState::Failed, Some(3)));
    assert_eq!(lines.last().unwrap(), "200000");
    // Everything is there, or a line says that something is not.
    let gap = lines.iter().any(|line| line.contains("left out here"));
    assert!(gap || lines.len() == 200_000, "{}", lines.len());

    // A line without an end, such as a progress bar, comes in pieces.
    let (_, _, lines) = end(exec(&["sh", "-c", "head -c 300000 /dev/zero | tr '\\0' x"]));
    assert!(lines.len() > 1);
    assert_eq!(lines.concat(), "x".repeat(300_000));
}

#[test]
fn a_byte_that_is_no_text_does_not_end_the_command() {
    let script = r"printf 'a\377b\r\n'; echo after; exit 5";
    let (state, code, lines) = end(exec(&["sh", "-c", script]));
    assert_eq!((state, code), (AgentJobState::Failed, Some(5)));
    assert_eq!(lines, ["a\u{fffd}b", "after"]);
}

#[test]
fn a_command_does_not_see_the_token_of_its_agent() {
    // Any variable that holds the token is the agent's own.
    let token = std::env::var("HOME").unwrap();
    let root = tempfile::tempdir().unwrap();
    let show = exec(&["sh", "-c", "echo \"[$HOME][$GIVEN]\""]);
    let heard = reports_with(show, root.path(), &token, &shared_state());
    let lines: Vec<_> = heard.iter().flat_map(|r| &r.log_lines).collect();
    assert_eq!(lines, ["[][by-the-user]"]);
}

#[test]
fn a_running_command_keeps_its_gpus_and_its_agent() {
    let root = tempfile::tempdir().unwrap();
    let shared = shared_state();
    let mut on_gpu = exec(&["sleep", "2"]);
    on_gpu.assigned_gpu_indices = vec![2];
    thread::scope(|scope| {
        let ended = scope.spawn(|| reports_with(on_gpu, root.path(), "token", &shared));
        while shared.lock().unwrap().execs.is_empty() {
            thread::sleep(Duration::from_millis(5));
        }
        // An idle end and an upgrade wait for it.
        let busy = shared.lock().unwrap().busy();
        assert_eq!(drain_action(busy, false, false, true), DrainAction::Wait);
        // A job for the same GPU goes back to the queue.
        let (server, requests) = accepting();
        let job: ClaimedJob = serde_json::from_value(json!({
            "job_id":"job","lease_id":"other","project":"demo","run_id":"train",
            "attempt_id":"attempt-001","runtime_name":"host","assigned_gpu_indices":[2],
            "gpus":1,"cpus":1,"memory_gb":1,"max_time_seconds":60,
            "package_url":"http://127.0.0.1:1/package","package_token":"t","package_sha256":"s"
        }))
        .unwrap();
        spawn_claimed_job(
            job,
            Path::new("/no/such/worker"),
            &BTreeMap::new(),
            "",
            &server,
            "token",
            root.path(),
            false,
            GcPolicy::default(),
            None,
            None,
            1024,
            None,
            false,
            false,
            0,
            &direct_client(),
            &shared,
        );
        let (path, body) = requests.recv().unwrap();
        assert_eq!(path, "/api/agent/v1/jobs/job/state");
        let report: JobStateReport = serde_json::from_slice(&body).unwrap();
        assert_eq!(report.state, AgentJobState::Requeued);
        assert!(report.reason.unwrap().contains("GPU 2 is already leased"));
        ended.join().unwrap();
    });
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
