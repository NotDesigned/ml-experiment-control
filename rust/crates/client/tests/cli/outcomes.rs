//! What a command prints and returns when its job fails, writes a lot or outlasts it.
use super::*;
use serde_json::{Value, json};
use std::net::TcpListener;

/// A server for one test. `reply` gets the method and the path of each request.
fn serve(mut reply: impl FnMut(&str) -> (u16, Value) + Send + 'static) -> String {
    use std::io::{BufRead, BufReader};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/ml-expd", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for socket in listener.incoming() {
            let mut socket = BufReader::new(socket.unwrap());
            let mut head = String::new();
            while !head.ends_with("\r\n\r\n") {
                assert!(socket.read_line(&mut head).unwrap() > 0);
            }
            let length: usize = head
                .lines()
                .find_map(|line| {
                    line.to_ascii_lowercase()
                        .strip_prefix("content-length: ")?
                        .parse()
                        .ok()
                })
                .unwrap_or(0);
            socket.read_exact(&mut vec![0; length]).unwrap();
            let line = head.lines().next().unwrap().replace("/ml-expd", "");
            let (status, body) = reply(line.trim_end_matches(" HTTP/1.1"));
            let code = body["code"].as_str().unwrap_or("NONE");
            let text = body.to_string();
            write!(
                socket.get_mut(),
                "HTTP/1.1 {status} Synthetic\r\nX-ML-Expd-Error-Code: {code}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                text.len()
            )
            .unwrap();
        }
    });
    base
}

fn health(capabilities: &[&str]) -> (u16, Value) {
    (200, json!({"ok":true,"capabilities":capabilities}))
}

fn run(base: &str, args: &[&str]) -> (Output, String) {
    let temp = tempfile::tempdir().unwrap();
    let output = command(temp.path())
        .current_dir(temp.path())
        .env("ML_EXPD_API_TOKEN", "outcome-secret")
        .args(["--url", base])
        .args(args)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    (output, stderr)
}

/// The one JSON document of a command that failed.
fn failed_document((output, stderr): &(Output, String)) -> Value {
    assert!(!output.status.success(), "{stderr}");
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn a_failed_job_fails_the_command_with_json_too() {
    let id = "a".repeat(32);
    let exec = json!({"exec_id":id,"executor":"slurm","kind":"slurm-ssh","state":"FAILED",
        "job_id":null,"logs":["said"],"exit_code":7});
    let base = serve(move |request| match request {
        "POST /api/exec" => (200, exec.clone()),
        "GET /api/data/sync/sync-1" => (
            200,
            json!({"sync_id":"sync-1","state":"FAILED","detail":"no space"}),
        ),
        _ => health(&[]),
    });
    let command = ["--json", "exec", "--executor", "slurm", "--", "false"];
    let ran = run(&base, &command);
    assert_eq!(failed_document(&ran)["exit_code"], 7);
    assert!(ran.1.contains("exited with code 7"), "{}", ran.1);

    let synced = run(&base, &["--json", "data", "sync", "--status", "sync-1"]);
    assert_eq!(failed_document(&synced)["state"], "FAILED");
    assert!(synced.1.contains("no space"), "{}", synced.1);
}

#[test]
fn each_line_of_a_long_output_is_shown_once_and_a_gap_is_named() {
    let lines = |range: std::ops::Range<usize>| -> Vec<String> {
        range.map(|n| format!("line {n}")).collect()
    };
    let id = "b".repeat(32);
    let mut polls = 0;
    let base = serve(move |request| {
        let row = |state: &str, logs: Vec<String>, code: Value| {
            let exec = json!({"exec_id":id,"executor":"local","kind":"agent","state":state,
                "job_id":null,"logs":logs,"exit_code":code});
            (200, exec)
        };
        if request == "POST /api/exec" {
            return row("QUEUED", Vec::new(), Value::Null);
        }
        if !request.starts_with("GET /api/exec/") {
            return health(&[]);
        }
        polls += 1;
        // The server keeps the last 4000 lines.
        match polls {
            1 => row("RUNNING", lines(0..3000), Value::Null),
            2 => row("RUNNING", lines(2500..6500), Value::Null),
            _ => row("SUCCEEDED", lines(9000..13000), json!(0)),
        }
    });
    let (output, stderr) = run(&base, &["exec", "--executor", "local", "--", "true"]);
    assert!(output.status.success(), "{stderr}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let shown: Vec<&str> = stdout.lines().filter(|line| !line.is_empty()).collect();
    assert_eq!(shown[..6500], lines(0..6500));
    assert!(shown[6500].contains("output may be missing here"));
    assert_eq!(shown[6501..], lines(9000..13000));
}

/// The job waits longer than its own run time, and then runs for as long as it may.
#[test]
fn a_job_that_waited_for_a_machine_still_gets_its_whole_time() {
    let follow = |running: usize| {
        let id = "c".repeat(32);
        let mut polls = 0;
        let base = serve(move |request| {
            assert!(!request.starts_with("POST"), "a running job is left alone");
            polls += 1;
            let state = match polls {
                1 => "QUEUED",
                // The job starts, and this read fails while its time to wait runs out.
                2 => return (503, json!({"code":"BUSY"})),
                n if n <= 2 + running => "RUNNING",
                _ => "SUCCEEDED",
            };
            (
                200,
                json!({"exec_id":id,"kind":"agent","state":state,"logs":[],"exit_code":null}),
            )
        });
        let client = ml_exp_client::Client::new(&base, "outcome-secret".into()).unwrap();
        let started = json!({"exec_id":"c".repeat(32),"kind":"agent","state":"QUEUED","logs":[]});
        let allowed = Some(Duration::from_millis(1500));
        ml_exp_client::exec_follow::follow(&client, started, allowed, &mut |_| {}).unwrap()
    };
    assert_eq!(follow(2)["state"], "SUCCEEDED");
    let late = follow(usize::MAX - 2);
    assert_eq!(late["state"], "RUNNING");
    let told = ml_exp_client::exec_follow::still_going(&late).unwrap();
    assert!(told.contains(&"c".repeat(32)) && told.contains("was not stopped"));
}

#[test]
fn a_wait_that_ends_badly_prints_one_document() {
    for (state, status) in [("FAILED", "FAILED"), ("RUNNING", "TIMEOUT")] {
        let base = serve(move |request| {
            let run = |mut value: Value| {
                value["project"] = json!("p");
                value["run_id"] = json!("r");
                (200, value)
            };
            match request {
                "GET /api/runs/p/r" => run(
                    json!({"evidence":{"scheduler":{"attempt_id":"attempt-001","state":state}}}),
                ),
                "GET /api/runs/p/r/attempts" => run(json!({"current_attempt_id":"attempt-001",
                    "attempts":[{"attempt_id":"attempt-001","identity":"r::attempt-001","state":state}]})),
                "GET /api/runs/p/r/attempts/attempt-001/collection" => {
                    run(json!({"attempt_id":"attempt-001","status":"NOT_OBSERVED"}))
                }
                _ => health(&[]),
            }
        });
        let args = ["--json", "wait", "p/r", "--timeout", "1", "--tail", "0"];
        assert_eq!(failed_document(&run(&base, &args))["status"], status);
    }
}

#[test]
fn a_run_that_cannot_be_cancelled_does_not_keep_the_others_running() {
    let served = |request: &str| {
        let letter = |c: char| format!("action-{}", c.to_string().repeat(16));
        for (run, id) in [("a", letter('a')), ("c", letter('c'))] {
            if request == format!("GET /api/experiments/p/{run}/submissions") {
                return (200, json!({"submissions":[{"submission_id":id}]}));
            }
            if request.contains(&id) {
                let ended = request.starts_with("POST");
                return (
                    200,
                    json!({"submission_id":id,"project":"p","run_id":run,
                    "attempt_id":"attempt-001","operation":"SUBMIT_RUN","confirmation":format!("EXECUTE {id}"),
                    "status":"VERIFIED","execution":{"status":"VERIFIED","revision":1},
                    "cloud_observation":{"termination_verified":ended}}),
                );
            }
        }
        if request.contains("/experiments/p/b/") {
            return (404, json!({"code":"EXPERIMENT_NOT_FOUND"}));
        }
        let (status, mut health) = health(&["native-submissions.v1", "native-cancellation.v1"]);
        health["scheduler_mutations"] = json!(true);
        (status, health)
    };
    let base = serve(served);
    let cancelled = run(&base, &["--json", "cancel", "p/a", "p/b", "p/c"]);
    let document = failed_document(&cancelled);
    let runs: Vec<_> = document["cancelled"].as_array().unwrap().iter().collect();
    assert_eq!(runs.len(), 2, "{document}");
    assert_eq!(
        (&runs[0]["run_id"], &runs[1]["run_id"]),
        (&json!("a"), &json!("c"))
    );
    assert_eq!(document["failed"][0]["run"], "p/b");
    assert_eq!(
        document["failed"][0]["error"]["code"],
        "EXPERIMENT_NOT_FOUND"
    );

    let (output, stderr) = run(&base, &["cancel", "p/a", "p/b", "p/c"]);
    assert!(!output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("termination verified): a, c."),
        "{stdout}{stderr}"
    );
    assert!(stdout.contains("Failed for p/b:"), "{stdout}");
}

const OLD: &str = "action-0000000000000001";
const CURRENT: &str = "action-0000000000000002";
const LOOKUP: &str = "GET /api/experiments/sample/trial/submissions";

fn stale_results_cache(root: &Path) -> std::path::PathBuf {
    let dir = root.join("runs/sample/trial");
    std::fs::create_dir_all(&dir).unwrap();
    let cached = json!({"project":"sample","run_id":"trial","submission_id":OLD});
    write_atomic(
        &dir.join("latest.json"),
        &serde_json::to_vec(&cached).unwrap(),
        false,
    )
    .unwrap();
    assert_eq!(
        ml_exp_client::submit::latest(&dir)
            .unwrap()
            .submission_id
            .as_deref(),
        Some(OLD)
    );
    dir
}

fn published_results(action: &str, attempt: &str) -> Value {
    use ml_exp_core::artifacts::{
        ArchiveReceipt,
        publication::{Bundle, CONTRACT, State},
    };
    let sha = "a".repeat(64);
    let state = State::new(Bundle {
        contract: CONTRACT.into(),
        intent_sha256: format!("sha256:{}", "b".repeat(64)),
        config_sha256: format!("sha256:{}", "c".repeat(64)),
        archive: ArchiveReceipt {
            project: "sample".into(),
            run_id: "trial".into(),
            attempt_id: attempt.into(),
            object_key: format!("sample/trial/{attempt}/{sha}.tar"),
            sha256: sha,
            bytes: 1024,
            files: vec![],
        },
        skipped: Default::default(),
    })
    .unwrap();
    json!({"submission_id":action,"state":state,
        "download_available":true,"scheduler_mutation_performed":false})
}

#[test]
fn current_results_follow_discovery_even_when_cache_replacement_fails() {
    use ml_exp_client::{Client, Error, artifacts, submit};
    for current_published in [true, false] {
        for block_write in [true, false] {
            let temp = tempfile::tempdir().unwrap();
            let dir = stale_results_cache(temp.path());
            let pointer = dir.join("latest.json");
            let base = serve(move |request| {
                if request == LOOKUP {
                    if block_write {
                        // The stale record was readable at lookup. A directory now
                        // prevents atomic replacement even for a privileged test user.
                        std::fs::rename(&pointer, dir.join("previous.json")).unwrap();
                        std::fs::create_dir(&pointer).unwrap();
                    }
                    return (
                        200,
                        json!({"project":"sample","run_id":"trial","submissions":[{
                        "project":"sample","run_id":"trial","attempt_id":"attempt-002",
                        "submission_id":CURRENT}]}),
                    );
                }
                let (id, attempt) =
                    if request == format!("GET /api/submissions/{CURRENT}/artifacts") {
                        (CURRENT, "attempt-002")
                    } else if request == format!("GET /api/submissions/{OLD}/artifacts") {
                        (OLD, "attempt-001")
                    } else {
                        return (400, json!({"code":"UNEXPECTED_REQUEST"}));
                    };
                if (id == CURRENT) == current_published {
                    (200, published_results(id, attempt))
                } else {
                    (409, json!({"code":"ARTIFACT_NOT_PUBLISHED"}))
                }
            });
            let client = Client::new(&base, "synthetic-token".into()).unwrap();
            let selected =
                submit::result_submission(&client, temp.path(), None, None, "sample/trial", None)
                    .unwrap();
            let id = selected.submission_id.unwrap();
            assert_eq!(id, CURRENT);
            let cache = temp.path().join("runs/sample/trial");
            if block_write {
                assert!(cache.join("latest.json").is_dir());
            } else {
                assert_eq!(
                    submit::latest(&cache).unwrap().submission_id.as_deref(),
                    Some(CURRENT)
                );
            }
            let result =
                artifacts::observe(&client, &id, false, &health(&["native-artifacts.v1"]).1);
            if current_published {
                assert_eq!(
                    result.unwrap()["state"]["bundle"]["archive"]["attempt_id"],
                    "attempt-002"
                );
            } else {
                assert!(matches!(result, Err(Error::Http(failure))
                    if failure.status == 409 && failure.error_code == "ARTIFACT_NOT_PUBLISHED"));
            }
        }
    }
}

#[test]
fn only_failed_discovery_can_use_cached_results() {
    use ml_exp_client::{Client, Error, submit};
    let temp = tempfile::tempdir().unwrap();
    let dir = stale_results_cache(temp.path());
    for failed in [false, true] {
        let base = serve(move |request| {
            assert_eq!(request, LOOKUP);
            if failed {
                (404, json!({"code":"NOT_FOUND"}))
            } else {
                (
                    200,
                    json!({"project":"sample","run_id":"trial","submissions":[]}),
                )
            }
        });
        let client = Client::new(&base, "synthetic-token".into()).unwrap();
        let selected =
            submit::result_submission(&client, temp.path(), Some("sample"), None, "trial", None);
        if failed {
            assert_eq!(selected.unwrap().submission_id.as_deref(), Some(OLD));
        } else {
            assert!(
                matches!(selected, Err(Error::Submit(message)) if message.contains("no submission"))
            );
        }
        assert_eq!(
            submit::latest(&dir).unwrap().submission_id.as_deref(),
            Some(OLD)
        );
    }
}

#[test]
fn a_collector_that_failed_ends_the_command_at_once() {
    let action = "action-dddddddddddddddd";
    let request_id = ml_exp_core::canonical::digest(&json!(["native-cloud-collect.v1", action]))
        .unwrap()[..32]
        .to_owned();
    let base = serve(move |request| {
        if request == "GET /api/experiments/p/r/submissions" {
            return (200, json!({"submissions":[{"submission_id":action}]}));
        }
        if request == format!("POST /api/submissions/{action}/collect") {
            let reply = json!({"submission_id":action,"status":"COLLECTING","download_available":false,
                "training_replayed":false,"executor":"pai","run_ended":true,"exit_receipt":false,"output_path":"/mnt/r/outputs",
                "synchronization":{"request_id":request_id,"resources":{"gpus":0},"training_replayed":false,
                    "job":{"handle":{"job_id":"dlc-1"},"observation":{"job_id":"dlc-1","state":"FAILED"}}}});
            return (200, reply);
        }
        if request.contains(action) {
            return (409, json!({"code":"ARTIFACT_NOT_PUBLISHED"}));
        }
        health(&["native-artifacts.v1"])
    });
    let started = std::time::Instant::now();
    let wait = ["results", "p/r", "--collect", "--list", "--timeout", "10m"];
    let (output, stderr) = run(&base, &wait);
    assert!(!output.status.success());
    assert!(
        stderr.contains("the collector job ended FAILED"),
        "{stderr}"
    );
    assert!(stderr.contains("/mnt/r/outputs"), "{stderr}");
    let (output, stderr) = run(&base, &["results", "p/r", "--collect"]);
    assert!(!output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("Results: not published"),
        "{stdout}{stderr}"
    );
    assert!(started.elapsed() < Duration::from_secs(60));
}
