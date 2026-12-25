//! Real `ml-exp agent colab` processes against a fake `colab` and a fake server: a machine
//! that is rented here is also given back.
#![cfg(unix)]
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    os::unix::{fs::PermissionsExt, process::CommandExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};

const TOKEN: &str = "ml_exp_agt_0123456789abcdef.secret";

/// Writes each call to `$HOME/calls`. The first `stop` fails, and `bad` never stops.
const COLAB: &str = r#"#!/bin/sh
echo "$@" >> "$HOME/calls"
case "$1" in
usage) echo "Current balance: 9.5 compute units" ;;
exec)
    for script; do :; done
    cp -p "$script" "$HOME/script"
    : > "$HOME/training"
    exec sleep 60 ;;
stop)
    if [ "$3" = bad ] || [ ! -e "$HOME/tried" ]; then
        : > "$HOME/tried"
        echo "no network" >&2
        exit 1
    fi ;;
esac
"#;

/// Written once before any process starts: Linux refuses to run a file that a process still
/// holds open for writing.
fn colab() -> &'static Path {
    static FILE: OnceLock<PathBuf> = OnceLock::new();
    FILE.get_or_init(|| {
        let file = Path::new(env!("CARGO_TARGET_TMPDIR")).join("fake-colab");
        fs::write(&file, COLAB).unwrap();
        fs::set_permissions(&file, fs::Permissions::from_mode(0o755)).unwrap();
        file
    })
}

fn command(home: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_ml-exp"));
    command
        .env_clear()
        .env("HOME", home)
        .env("PATH", "/usr/bin:/bin")
        .env("ML_EXPD_API_TOKEN", "test-secret");
    command
}

/// Answers every request, and returns its address and the request lines it has seen.
fn server() -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/ml-expd", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let requests = Arc::clone(&seen);
    std::thread::spawn(move || {
        for socket in listener.incoming() {
            let mut socket = BufReader::new(socket.unwrap());
            let mut head = String::new();
            while !head.ends_with("\r\n\r\n") {
                if socket.read_line(&mut head).unwrap_or(0) == 0 {
                    break;
                }
            }
            let length = head
                .to_ascii_lowercase()
                .lines()
                .find_map(|line| line.strip_prefix("content-length: ")?.parse().ok())
                .unwrap_or(0);
            let _ = socket.read_exact(&mut vec![0; length]);
            requests
                .lock()
                .unwrap()
                .push(head.lines().next().unwrap_or("").to_owned());
            let reply = json!({
                "ok": true, "capabilities": [], "token": TOKEN, "token_id": "tok1",
                "agents": [{
                    "executor_id": "colab-cpu", "max_sessions": 4, "sessions": [],
                    "queue": [{"job_id": "a", "run": "demo/a", "gpus": 1, "cpus": 2, "memory_gb": 8}],
                }],
            })
            .to_string();
            let _ = write!(
                socket.get_mut(),
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                reply.len()
            );
        }
    });
    (base, seen)
}

/// Start a command that rents a Colab VM, interrupt it while the job trains, and check that
/// nothing is left behind.
fn interrupted(args: &[&str], signal: i32, whole_terminal: bool) {
    let home = tempfile::tempdir().unwrap();
    let (base, requests) = server();
    let child = command(home.path())
        .args(["--url", &base, "agent", "colab"])
        .args(args)
        .args(["--server", "https://exp.example.com", "--colab-bin"])
        .arg(colab())
        .process_group(0)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let limit = Instant::now() + Duration::from_secs(60);
    while !home.path().join("training").exists() {
        assert!(Instant::now() < limit, "colab exec was not called");
        std::thread::sleep(Duration::from_millis(20));
    }
    let pid = child.id() as i32;
    // SAFETY: the process, and the group it leads, exist until `child` is waited for.
    let sent = unsafe { libc::kill(if whole_terminal { -pid } else { pid }, signal) };
    assert_eq!(sent, 0);
    let output = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(130), "{stderr}");

    let calls = fs::read_to_string(home.path().join("calls")).unwrap();
    let calls: Vec<&str> = calls.lines().filter(|call| *call != "usage").collect();
    let name = calls[0].split(' ').nth(2).unwrap();
    assert!(name.starts_with("ml-exp-cpu-"), "{calls:?}");
    let stop = format!("stop -s {name}");
    assert_eq!(calls[2..], [stop.as_str(), stop.as_str()], "{stderr}");
    assert!(!stderr.contains("could not release"), "{stderr}");
    let requests = requests.lock().unwrap();
    let revoked = "DELETE /ml-expd/api/agents/tokens/tok1 HTTP/1.1";
    assert_eq!(requests.last().map(String::as_str), Some(revoked));

    // 11 hours of session and one more. The token is only in a file that is gone by now.
    let exec = calls[1];
    assert!(
        exec.starts_with(&format!("exec -s {name} --timeout 43200 -f ")),
        "{exec}"
    );
    assert!(!exec.contains(TOKEN));
    assert!(!Path::new(exec.rsplit(' ').next().unwrap()).exists());
    let script = home.path().join("script");
    assert!(fs::read_to_string(&script).unwrap().contains(TOKEN));
    let mode = fs::metadata(&script).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);
}

#[test]
fn ctrl_c_stops_the_rented_vm_and_revokes_its_token() {
    interrupted(&["up"], libc::SIGINT, true);
}

#[test]
fn a_terminated_autoscaler_stops_its_vms_and_revokes_its_token() {
    interrupted(
        &["autoscale", "--executors", "colab-cpu"],
        libc::SIGTERM,
        false,
    );
}

#[test]
fn a_session_that_could_not_be_stopped_is_named_and_fails_the_command() {
    let home = tempfile::tempdir().unwrap();
    fs::write(home.path().join("tried"), "").unwrap();
    let down = |json: bool, sessions: &[&str]| {
        let mut command = command(home.path());
        if json {
            command.arg("--json");
        }
        command
            .args(["agent", "colab", "down"])
            .args(sessions)
            .arg("--colab-bin")
            .arg(colab())
            .output()
            .unwrap()
    };
    let output = down(false, &["good", "bad"]);
    assert!(!output.status.success());
    assert_eq!(output.stdout, b"Stopped Colab session(s): good\n");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("bad: ") && stderr.contains("no network"));
    assert!(!stderr.contains("good"));

    let output = down(false, &["bad"]);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty(), "nothing was stopped");

    let output = down(true, &["good", "bad"]);
    assert!(!output.status.success());
    let document: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(document["stopped"], json!(["good"]));
    assert_eq!(document["errors"][0]["session"], "bad");
    assert!(down(false, &["good"]).status.success());
}
