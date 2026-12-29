use super::*;
mod action_tests;
mod submission_tests;
use ml_exp_core::slurm::{
    helper::{self, FrozenIntent, OperationTag, ReplyOutcome, Request, Scope, Target},
    scheduler_job_name,
};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    fs,
    io::Read,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
pub(super) use submission_tests::ModelAttempt;

mod uncertain;

const CHILD_ROOT: &str = "ML_EXPD_SYNTHETIC_SSH_ROOT";
const SECRET: &str = "SYNTHETIC_CAPABILITY_DO_NOT_LOG";

fn target() -> Target {
    Target {
        backend_id: "slurm-test".into(),
        profile_sha256: helper::sha256_bytes(b"profile"),
        storage_scope: helper::sha256_bytes(b"storage"),
    }
}

thread_local! {
    /// The shared runs of the newest `ledger_config`. `action_tests.rs` is pinned
    /// and calls `request()` with no argument right after that config.
    static SHARED_RUNS: RefCell<PathBuf> =
        RefCell::new(PathBuf::from("/synthetic/shared-runs"));
}

pub(super) fn request() -> Request {
    let token = "a".repeat(32);
    let runs_root = SHARED_RUNS.with(|path| path.borrow().clone());
    let root = runs_root.parent().unwrap().to_str().unwrap();
    let mut document: serde_json::Value = serde_json::from_str(
        &include_str!("../../../../core/tests/fixtures/slurm/attempt.json").replace("@ROOT@", root),
    )
    .unwrap();
    document["command"]
        .as_array_mut()
        .unwrap()
        .push(SECRET.into());
    let manifest = document.to_string();
    let name = scheduler_job_name("train", "attempt-001").unwrap();
    let script = format!(
        "#!/usr/bin/env bash\n#SBATCH --job-name={name}\n#SBATCH --comment=ml-exp-{token}\n\ntrue\n"
    );
    let intent = FrozenIntent {
        staging: ml_exp_core::slurm::staging::Requirement {
            runs_root: runs_root.display().to_string(),
            worker: ml_exp_core::slurm::managed::Runtime {
                program: "/opt/ml-expd/bin/ml-exp-worker-rs".into(),
                base_environment: BTreeMap::from([("PATH".into(), "/usr/bin:/bin".into())]),
                runtime_environment: Vec::new(),
            },
        },
        target: target(),
        scope: Scope {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
        },
        submission_token: token,
        scheduler_name: name,
        manifest_sha256: helper::sha256_bytes(manifest.as_bytes()),
        script_sha256: helper::sha256_bytes(script.as_bytes()),
    };
    Request::prepare(intent, manifest, script).unwrap()
}

fn quote(path: &Path) -> String {
    ml_exp_core::slurm::shell_quote(path.to_str().unwrap()).unwrap()
}

fn config(root: &Path, mode: &str) -> SshConfig {
    fs::write(root.join("mode"), mode).unwrap();
    fs::write(
        root.join("ssh-config"),
        "Host fake-gateway\n  HostName invalid.example\n",
    )
    .unwrap();
    fs::write(root.join("known-hosts"), "synthetic test fixture\n").unwrap();
    let script = root.join("fake-ssh");
    // The test harness's own stdout is redirected: only the framed response
    // file becomes fake SSH stdout. The child is native Rust, not a Python
    // bridge, and never reaches a network or an actual scheduler.
    // A delivery command after the alias is run here, as the gateway's login shell runs
    // it: OpenSSH joins the remote words with spaces. Helper calls go to the child.
    let program = format!(
        "#!/bin/sh\nset -eu\nremote=''\nseen=0\nfor word in \"$@\"; do\n  case $seen in\n    0) if [ \"$word\" = -- ]; then seen=1; fi ;;\n    1) seen=2 ;;\n    *) remote=\"$remote $word\" ;;\n  esac\ndone\ncase \"$remote\" in\n  ' sh -c '*|*' code-receive '*) printf '%s\\n' \"$remote\" >> {deliveries}; exec sh -c \"$remote\" ;;\nesac\nprintf 'call\\n' >> {calls}\nprintf '%s\\0' \"$@\" > {argv}\nexport {CHILD_ROOT}={root}\n{executable} --exact backends::slurm::tests::fake_ssh_child --nocapture > {harness} 2>&1\ncat {response}\ncat {diagnostic} >&2\nexit \"$(cat {exit})\"\n",
        deliveries = quote(&root.join("deliveries")),
        calls = quote(&root.join("calls")),
        argv = quote(&root.join("argv")),
        root = quote(root),
        executable = quote(&std::env::current_exe().unwrap()),
        harness = quote(&root.join("harness.log")),
        response = quote(&root.join("response.bin")),
        diagnostic = quote(&root.join("diagnostic.bin")),
        exit = quote(&root.join("exit"))
    );
    fs::write(&script, program).unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o700)).unwrap();
    SshConfig {
        target: target(),
        ssh_binary: script,
        config_file: root.join("ssh-config"),
        known_hosts_file: root.join("known-hosts"),
        target_alias: "fake-gateway".into(),
        helper_path: "/opt/ml-expd/bin/ml-exp-worker-rs".into(),
        helper_config_path: "/etc/ml-expd/slurm-helper.json".into(),
        local_cwd: root.into(),
        agent_socket: Some(root.join("agent.sock")),
        budget: Budget {
            timeout: Duration::from_secs(5),
            connect_timeout_seconds: 1,
            termination_grace: Duration::from_millis(20),
            drain_grace: Duration::from_millis(100),
        },
    }
}

fn ledger_config(root: &Path) -> ml_exp_worker::slurm::HelperConfig {
    // Trusted test-operator configuration, independent of the request frame.
    let marker = root.join("native-shared-root");
    if !marker.exists() {
        let shared = root.join("shared-runs");
        fs::create_dir_all(&shared).unwrap();
        fs::write(&marker, shared.to_str().unwrap()).unwrap();
    }
    let shared = PathBuf::from(fs::read_to_string(marker).unwrap());
    SHARED_RUNS.with(|path| *path.borrow_mut() = shared.clone());
    ml_exp_worker::slurm::HelperConfig {
        root: root.join("remote-helper"),
        shared_run_root: Some(shared),
        target: target(),
        sbatch_program: root.join("sbatch"),
        environment: BTreeMap::from([
            ("PATH".into(), "/usr/bin:/bin".into()),
            (
                "COUNTER".into(),
                root.join("sbatch-calls").display().to_string(),
            ),
            (
                "EVIDENCE".into(),
                root.join("evidence").display().to_string(),
            ),
            (
                "CANCEL_CALLS".into(),
                root.join("cancel-calls").display().to_string(),
            ),
        ]),
        lock_timeout: Duration::from_secs(2),
        execution_timeout: Duration::from_secs(1),
        data_preparer: None,
        scheduler: Some(ml_exp_worker::slurm::SchedulerTools {
            sacct_program: root.join("sacct"),
            squeue_program: root.join("squeue"),
            scancel_program: root.join("scancel"),
            scontrol_program: None,
            partition: "h100".into(),
        }),
    }
}

#[test]
fn fake_ssh_child() {
    let Some(root) = std::env::var_os(CHILD_ROOT) else {
        return;
    };
    let root = PathBuf::from(root);
    let mode = fs::read_to_string(root.join("mode")).unwrap();
    fs::write(root.join("started"), b"started").unwrap();
    assert!(std::env::var_os("HOME").is_none());
    assert!(std::env::var_os("SSH_ASKPASS").is_none());
    assert_eq!(std::env::var("PATH").unwrap(), "/usr/bin:/bin");
    assert_eq!(
        std::env::var_os("SSH_AUTH_SOCK"),
        Some(root.join("agent.sock").into_os_string())
    );
    if mode == "hang" {
        std::thread::sleep(Duration::from_secs(20));
        return;
    }
    let mut frame = Vec::new();
    std::io::stdin().read_to_end(&mut frame).unwrap();
    if mode == "capture-exec" {
        // Capture the launcher's stdin without executing the supplied script.
        let payload: serde_json::Value = serde_json::from_slice(&frame).unwrap();
        assert!(payload["script"].is_string());
        fs::write(root.join("exec.json"), frame).unwrap();
        fs::write(root.join("response.bin"), b"").unwrap();
        fs::write(root.join("diagnostic.bin"), b"").unwrap();
        fs::write(root.join("exit"), b"0").unwrap();
        return;
    }
    let request = helper::decode_request(&frame).unwrap();
    fs::write(root.join("stdin.bin"), &frame).unwrap();
    let reply = if mode.starts_with("ledger") {
        let ledger = ml_exp_worker::slurm::Helper::open(ledger_config(&root)).unwrap();
        ledger.handle(&request, &AtomicBool::new(false)).unwrap()
    } else {
        let outcome = match request.operation() {
            OperationTag::PrepareSubmission => ReplyOutcome::Prepared,
            OperationTag::Submit | OperationTag::InspectSubmission => ReplyOutcome::Submitted {
                job_id: "24827".into(),
            },
            OperationTag::ObserveJob
            | OperationTag::ReadMetricHistory
            | OperationTag::ObserveWorker
            | OperationTag::ObserveCheckpoint
            | OperationTag::Artifacts
            | OperationTag::CancelJob => ReplyOutcome::Rejected {
                code: helper::Rejection::UnsupportedOperation,
            },
        };
        helper::Reply::for_request(&request, outcome).unwrap()
    };
    let mut response = helper::encode_reply(&reply).unwrap();
    let mut diagnostic = Vec::new();
    let mut exit = 0;
    match mode.as_str() {
        "normal" | "ledger" => {}
        "ledger-lost-submit" => {
            if request.operation() == OperationTag::Submit {
                response.clear();
                exit = 17;
            }
        }
        "ledger-lost-response" => {
            // The remote effect and durable receipt precede transport failure.
            // A later explicit Inspect can read it; the transport never retries.
            response.clear();
            exit = 255;
        }
        "malformed" => response = b"not a reply".to_vec(),
        "truncated" => {
            response.pop();
        }
        "trailing" => response.extend_from_slice(b"extra"),
        "foreign" => {
            let other = Request::inspect(request.intent().clone()).unwrap();
            let other = helper::Reply::for_request(&other, ReplyOutcome::Prepared).unwrap();
            response = helper::encode_reply(&other).unwrap();
        }
        "flood" => response = vec![b'x'; helper::MAX_FRAME_BYTES + 64],
        "secret-echo" => {
            response = frame.clone();
            diagnostic = frame;
        }
        "ssh255" => {
            diagnostic = b"Host key verification failed".to_vec();
            exit = 255;
        }
        "remote-unknown" => {
            response = helper::encode_reply(
                &helper::Reply::for_request(
                    &request,
                    ReplyOutcome::Unknown {
                        reason: helper::UnknownReason::SubmitStarted,
                    },
                )
                .unwrap(),
            )
            .unwrap()
        }
        "remote-rejected" => {
            response = helper::encode_reply(
                &helper::Reply::for_request(
                    &request,
                    ReplyOutcome::Rejected {
                        code: helper::Rejection::Unprepared,
                    },
                )
                .unwrap(),
            )
            .unwrap()
        }
        "stderr-flood" => diagnostic = vec![b'x'; 9000],
        other => panic!("unknown synthetic case: {other}"),
    }
    fs::write(root.join("response.bin"), response).unwrap();
    fs::write(root.join("diagnostic.bin"), diagnostic).unwrap();
    fs::write(root.join("exit"), exit.to_string()).unwrap();
}

fn calls(root: &Path) -> usize {
    fs::read_to_string(root.join("calls"))
        .unwrap()
        .lines()
        .count()
}

#[test]
fn prepare_submit_and_inspect_use_one_fixed_ssh_invocation_each_and_private_stdin() {
    let root = tempfile::tempdir().unwrap();
    let config = config(root.path(), "normal");
    let prepare = request();
    for request in [
        prepare.clone(),
        Request::submit(prepare.intent().clone()).unwrap(),
        Request::inspect(prepare.intent().clone()).unwrap(),
    ] {
        let result = call(&config, &request, &AtomicBool::new(false)).unwrap();
        assert!(!result.safe_to_retry());
        let CallOutcome::Receipt { reply, local } = result else {
            panic!("expected a bound reply");
        };
        assert_eq!(reply.identity, request.identity().unwrap());
        assert!(
            local.spawned && local.stdin_complete && local.stdout_complete && local.stderr_complete
        );
        assert_eq!(local.exit_code, Some(0));
        assert_eq!(
            fs::read(root.path().join("stdin.bin")).unwrap(),
            helper::encode_request(&request).unwrap()
        );
    }
    assert_eq!(calls(root.path()), 3);
    let argv = fs::read(root.path().join("argv")).unwrap();
    let argv = argv
        .split(|byte| *byte == 0)
        .filter(|part| !part.is_empty())
        .map(|part| String::from_utf8(part.to_vec()).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        &argv[argv.len() - 7..],
        [
            "--",
            "fake-gateway",
            "/opt/ml-expd/bin/ml-exp-worker-rs",
            "slurm-helper",
            "--stdio",
            "--config",
            "/etc/ml-expd/slurm-helper.json"
        ]
    );
    for required in [
        "StrictHostKeyChecking=yes",
        "ConnectionAttempts=1",
        "ForwardAgent=no",
        "ControlMaster=no",
        "PasswordAuthentication=no",
        "ForkAfterAuthentication=no",
        "StdinNull=no",
    ] {
        assert!(argv.iter().any(|value| value == required));
    }
    assert!(
        argv.iter()
            .any(|value| value
                == &format!("UserKnownHostsFile={}", config.known_hosts_file.display()))
    );
    assert!(
        !argv
            .iter()
            .any(|value| value.contains(SECRET)
                || value.contains(&prepare.intent().submission_token))
    );
}

#[test]
fn a_file_for_the_gateway_is_compressed_on_the_way_and_nothing_else_is() {
    let root = tempfile::tempdir().unwrap();
    let mut ssh = config(root.path(), "unused");
    ssh.ssh_binary = root.path().join("ssh");
    let program = "#!/bin/sh\ncat > /dev/null\nprintf %s \"$1\"\n";
    fs::write(&ssh.ssh_binary, program).unwrap();
    fs::set_permissions(&ssh.ssh_binary, fs::Permissions::from_mode(0o700)).unwrap();
    let worker = root.path().join("worker");
    fs::write(&worker, "bytes").unwrap();
    let file = fs::File::open(&worker).unwrap();
    let first_option = |stdin: ml_exp_io::process::Input<'_>| {
        let flag = std::sync::atomic::AtomicBool::new(false);
        let outcome = ssh.run(["true".to_owned()], stdin, (64, 64), &flag);
        String::from_utf8(outcome.unwrap().stdout.bytes).unwrap()
    };
    let upload = ml_exp_io::process::Input::File {
        file: &file,
        length: 5,
    };
    assert_eq!(first_option(upload), "-C");
    assert_eq!(first_option(ml_exp_io::process::Input::Null), "-F");
}
