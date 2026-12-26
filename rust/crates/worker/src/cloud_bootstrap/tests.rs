use super::*;
use ml_exp_core::cloud::launch;
use std::net::TcpListener;

const RUNNING: &str = "sha256:1111111111111111111111111111111111111111111111111111111111111111";
const REQUIRED: &str = "sha256:2222222222222222222222222222222222222222222222222222222222222222";

fn shown(error: Error) -> String {
    error.to_string()
}
/// Answers each request in turn with a status and body, and says what it was asked.
fn server(replies: Vec<(u16, Vec<u8>)>) -> (String, std::thread::JoinHandle<Vec<String>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let thread = std::thread::spawn(move || {
        let mut seen = Vec::new();
        for (status, body) in replies {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut byte = [0u8; 1];
            while !request.ends_with(b"\r\n\r\n") {
                if stream.read(&mut byte).unwrap() == 0 {
                    break;
                }
                request.push(byte[0]);
            }
            let text = String::from_utf8_lossy(&request).to_string();
            let path = text.split_whitespace().nth(1).unwrap_or("").to_owned();
            let token = text
                .lines()
                .find_map(|line| {
                    line.to_ascii_lowercase()
                        .strip_prefix("authorization: bearer ")
                        .map(str::to_owned)
                })
                .unwrap_or_default();
            seen.push(format!("{path} {token}"));
            stream
                .write_all(
                    format!(
                        "HTTP/1.1 {status} X\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        body.len()
                    )
                    .as_bytes(),
                )
                .unwrap();
            stream.write_all(&body).unwrap();
        }
        seen
    });
    (url, thread)
}
#[test]
fn the_decision_runs_a_match_fetches_a_difference_and_never_fetches_twice() {
    assert_eq!(next(REQUIRED, REQUIRED, None).unwrap(), Step::Run);
    assert_eq!(next(REQUIRED, REQUIRED, Some(REQUIRED)).unwrap(), Step::Run);
    assert_eq!(next(RUNNING, REQUIRED, None).unwrap(), Step::Fetch);
    let refused = shown(next(RUNNING, REQUIRED, Some(REQUIRED)).unwrap_err());
    assert!(refused.contains(RUNNING), "{refused}");
    assert!(refused.contains(REQUIRED), "{refused}");
    assert!(refused.contains("training was not started"), "{refused}");
}
#[test]
fn a_package_from_a_later_server_is_read_for_its_worker_alone() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("runs");
    let package = launch::compile(launch::Input {
        root: root.to_str().unwrap(),
        project: "demo",
        run: "train",
        attempt: "attempt-001",
        workdir: "/workspace",
        argv: &["train".to_owned()],
        timeout_seconds: 30,
        worker_sha256: REQUIRED,
        storage: launch::StorageLayout {
            mount: temp.path().into(),
            runs: root.clone(),
            datasets: temp.path().join("datasets"),
        },
        channel: ml_exp_core::cloud::exchange::Channel {
            url: "https://127.0.0.1:1/api/worker-exchange/demo/train/attempt-001".into(),
            token: "b".repeat(64),
        },
    })
    .unwrap();
    let mut later = serde_json::to_value(&package).unwrap();
    crate::cloud::decode(&serde_json::to_vec(&later).unwrap()).unwrap();
    later["a_field_of_the_future"] = serde_json::json!({"x":1});
    let bytes = serde_json::to_vec(&later).unwrap();
    // Full decoding refuses it, which is why the bootstrap comes first.
    assert!(crate::cloud::decode(&bytes).is_err());
    assert_eq!(required(&bytes).unwrap(), REQUIRED);
    for bad in [
        serde_json::json!({}),
        serde_json::json!({"worker_sha256":"sha256:short"}),
        serde_json::json!({"worker_sha256":1}),
    ] {
        assert!(required(&serde_json::to_vec(&bad).unwrap()).is_err());
    }
    assert!(required(b"not json").is_err());
}
#[test]
fn a_worker_with_the_wrong_hash_is_refused_and_not_tried_again() {
    let good = b"the frozen worker".to_vec();
    let expected = helper::sha256_bytes(&good);
    let (url, thread) = server(vec![(200, b"another worker".to_vec())]);
    let refused = shown(fetch(&format!("{url}/worker"), "tok", &expected).unwrap_err());
    assert!(refused.contains(&expected), "{refused}");
    assert_eq!(thread.join().unwrap().len(), 1);
}
#[test]
fn jobs_of_one_storage_download_a_worker_once_and_never_trust_a_changed_copy() {
    let temp = tempfile::tempdir().unwrap();
    let runs = temp.path().canonicalize().unwrap().join("runs");
    let worker = b"the worker".to_vec();
    let required = helper::sha256_bytes(&worker);
    let package = serde_json::json!({"worker_sha256":required, "storage":{"runs":runs}});
    let package = serde_json::to_vec(&package).unwrap();
    let (url, thread) = server(vec![(200, worker.clone()); 4]);
    let obtain = |package: &[u8]| obtain(package, &url, "tok", &required).unwrap();
    // The storage is not there, and an older package names none.
    assert_eq!(obtain(&package), worker);
    assert!(!runs.exists());
    fs::create_dir(&runs).unwrap();
    assert_eq!(obtain(b"{}"), worker);
    assert_eq!(fs::read_dir(&runs).unwrap().count(), 0);
    // The third download is the last one, until somebody changes the copy.
    assert_eq!(obtain(&package), worker);
    assert_eq!(obtain(&package), worker);
    let copy = runs.join(SHARED).join(&required[7..]);
    fs::write(&copy, b"another program").unwrap();
    assert_eq!(obtain(&package), worker);
    assert_eq!(fs::read(&copy).unwrap(), worker);
    assert_eq!(obtain(&package), worker);
    assert_eq!(thread.join().unwrap().len(), 4);
}
#[test]
fn a_passing_failure_is_tried_again_and_a_refusal_is_not() {
    let good = b"the frozen worker".to_vec();
    let expected = helper::sha256_bytes(&good);
    let (url, thread) = server(vec![(503, Vec::new()), (200, good.clone())]);
    assert_eq!(
        fetch(&format!("{url}/worker"), "tok", &expected).unwrap(),
        good
    );
    assert_eq!(thread.join().unwrap(), ["/worker tok", "/worker tok"]);
    for (status, words) in [(401, "HTTP 401"), (404, "HTTP 404"), (409, "does not hold")] {
        let (url, thread) = server(vec![(status, Vec::new())]);
        let refused = shown(fetch(&format!("{url}/worker"), "tok", &expected).unwrap_err());
        assert!(refused.contains(words), "{refused}");
        assert!(!refused.contains("tok"), "{refused}");
        assert_eq!(thread.join().unwrap().len(), 1);
    }
}
#[test]
fn what_cannot_be_executed_names_each_place_and_stops() {
    let temp = tempfile::tempdir().unwrap();
    let missing = temp.path().join("absent");
    // Fails in the kernel. Plain junk would not: execvp hands that to /bin/sh.
    let bytes = b"#!/no/such/interpreter\n";
    let refused = shown(become_worker(
        &[missing.clone(), temp.path().into()],
        bytes,
        &helper::sha256_bytes(bytes),
        &[],
    ));
    assert!(refused.contains(missing.to_str().unwrap()), "{refused}");
    assert!(refused.contains("cannot be executed"), "{refused}");
    assert!(refused.contains("training was not started"), "{refused}");
    // Nothing that failed stays behind.
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 0);
    let refused = shown(become_worker(&[temp.path().into()], bytes, REQUIRED, &[]));
    assert!(refused.contains("reads back as"), "{refused}");
}
#[test]
fn a_stalled_download_is_bounded_well_below_a_read_per_attempt() {
    assert_eq!(next_read(Duration::ZERO), Some(ONE_READ));
    assert_eq!(
        next_read(ALL_READS - Duration::from_secs(5)),
        Some(Duration::from_secs(5))
    );
    assert_eq!(next_read(ALL_READS), None);
    assert_eq!(next_read(ALL_READS + Duration::from_secs(5)), None);
    assert!(ALL_READS < ONE_READ * crate::retry::ATTEMPTS);
}
#[test]
fn this_process_can_hash_its_own_program() {
    let expected = ml_exp_io::sha256_file(&std::env::current_exe().unwrap()).unwrap();
    assert_eq!(running().unwrap(), format!("sha256:{expected}"));
}
/// Run `test` in a process of its own, because a real exec replaces the caller.
fn in_child(test: &str, environment: &[(&str, &std::ffi::OsStr)]) -> bool {
    Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--ignored", "--nocapture"])
        .envs(environment.iter().copied())
        .status()
        .unwrap()
        .success()
}
#[test]
#[ignore = "started by the test below"]
fn fetch_and_exec_child() {
    let Ok(url) = std::env::var("BOOT_URL") else {
        return;
    };
    let required = std::env::var("BOOT_REQUIRED").unwrap();
    let script = std::env::var_os("BOOT_SCRIPT").unwrap();
    let package = serde_json::to_vec(&serde_json::json!({"worker_sha256":required})).unwrap();
    let error = enter_as(
        RUNNING,
        None,
        &package,
        &format!("{url}/api/worker-exchange/demo/train/attempt-001/package"),
        "tok",
        &[PathBuf::from(std::env::var_os("BOOT_DIR").unwrap())],
        &["-c".into(), script, "zero".into(), "one".into()],
    )
    .unwrap_err();
    panic!("still here: {error}");
}
#[test]
fn a_worker_fetched_from_the_attempts_endpoint_really_replaces_this_process() {
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("seen");
    let unused = temp.path().join("unused");
    fs::create_dir(&unused).unwrap();
    // A real program, as a worker is; a memory file cannot run a script.
    let program = fs::read("/bin/sh").unwrap();
    let required = helper::sha256_bytes(&program);
    let (url, thread) = server(vec![(200, program)]);
    let script = format!(
        "{{ printf '%s\\n' \"$0\" \"$1\" \"$ML_EXPD_WORKER_BOOTSTRAPPED\"; \
             readlink /proc/$$/exe; }} > {}",
        output.display()
    );
    assert!(in_child(
        "cloud_bootstrap::tests::fetch_and_exec_child",
        &[
            ("BOOT_URL", url.as_ref()),
            ("BOOT_DIR", unused.as_os_str()),
            ("BOOT_REQUIRED", required.as_ref()),
            ("BOOT_SCRIPT", script.as_ref()),
        ],
    ));
    assert_eq!(
        thread.join().unwrap(),
        ["/api/worker-exchange/demo/train/attempt-001/worker tok"]
    );
    let seen = fs::read_to_string(output).unwrap();
    let lines: Vec<&str> = seen.lines().collect();
    assert_eq!(lines[..3], ["zero", "one", required.as_str()], "{seen}");
    assert!(lines[3].starts_with("/memfd:"), "{seen}");
    // Nothing was written anywhere, and nothing stays behind.
    assert_eq!(fs::read_dir(&unused).unwrap().count(), 0);
}
#[test]
#[ignore = "started by the test below"]
fn exec_this_program_from_memory_child() {
    let Ok(output) = std::env::var("BOOT_OUTPUT") else {
        return;
    };
    if std::env::var_os(STARTED_AS).is_some() {
        // The worker's own checks, from a process that has no path.
        let hash = running().unwrap();
        assert_eq!(next(&hash, &required_of_env(), None).unwrap(), Step::Run);
        let path = std::env::current_exe().unwrap();
        fs::write(output, format!("{hash}\n{}\n", path.display())).unwrap();
        return;
    }
    let bytes = fs::read(std::env::current_exe().unwrap()).unwrap();
    let required = helper::sha256_bytes(&bytes);
    let why = in_memory(
        &bytes,
        &required,
        &[
            "--exact".into(),
            "cloud_bootstrap::tests::exec_this_program_from_memory_child".into(),
            "--ignored".into(),
            "--nocapture".into(),
        ],
    );
    panic!("still here: {why}");
}
fn required_of_env() -> String {
    std::env::var(STARTED_AS).unwrap()
}
#[test]
fn a_worker_started_from_memory_can_prove_what_it_is() {
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("seen");
    assert!(in_child(
        "cloud_bootstrap::tests::exec_this_program_from_memory_child",
        &[("BOOT_OUTPUT", output.as_os_str())],
    ));
    let seen = fs::read_to_string(output).unwrap();
    let lines: Vec<&str> = seen.lines().collect();
    assert_eq!(lines[0], running().unwrap(), "{seen}");
    assert!(lines[1].starts_with("/memfd:"), "{seen}");
}
#[test]
#[ignore = "started by the test below"]
fn exec_from_a_directory_child() {
    let Ok(directory) = std::env::var("BOOT_DIR") else {
        return;
    };
    let program = std::env::var("BOOT_PROGRAM").unwrap().into_bytes();
    let why = in_directories(
        &[PathBuf::from(directory)],
        &program,
        &helper::sha256_bytes(&program),
        &["same".into()],
    );
    panic!("still here: {why}");
}
#[test]
fn without_a_memory_file_a_worker_runs_from_a_private_directory() {
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("seen");
    let program = format!(
        "#!/bin/sh\nprintf '%s\\n' \"$0\" \"$@\" \"$ML_EXPD_WORKER_BOOTSTRAPPED\" > {}\n",
        output.display()
    );
    let required = helper::sha256_bytes(program.as_bytes());
    assert!(in_child(
        "cloud_bootstrap::tests::exec_from_a_directory_child",
        &[
            ("BOOT_DIR", temp.path().as_os_str()),
            ("BOOT_PROGRAM", program.as_ref()),
        ],
    ));
    let seen = fs::read_to_string(output).unwrap();
    let lines: Vec<&str> = seen.lines().collect();
    assert!(
        lines[0].starts_with(temp.path().to_str().unwrap()),
        "{seen}"
    );
    assert_eq!(lines[1..], ["same", required.as_str()], "{seen}");
}
