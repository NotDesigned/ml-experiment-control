//! Batches, retries of a repeat and new projects.
use super::*;

#[test]
fn repeating_submit_after_a_retry_keeps_the_newer_attempt_as_the_latest() {
    let files = Files::new();
    let fake = Fake::start(ended());
    submitted_train(&files, &fake);
    let states = files.root.path().join("states");
    submit::retry(&fake.client(), &states, None, quiet(&mut |_| Ok(true))).unwrap();
    fake.world.lock().unwrap().preparation_submission = Some(ID);
    submitted_train(&files, &fake);
    assert_eq!(
        submit::latest(&states).unwrap().submission_id.as_deref(),
        Some(SECOND)
    );
}

#[test]
fn submission_receipt_precedes_watching_and_matches_the_final_report() {
    for (follow, background) in [(false, false), (true, false), (false, true)] {
        let files = Files::new();
        let mut world = World::new();
        world.cloud = !background;
        world.delivers_first = background;
        let fake = Fake::start(world);
        let mut shown = Vec::new();
        let result = files
            .drive(&fake, true, &mut Vec::new(), follow, &mut shown)
            .unwrap();
        let run = result["run_id"].as_str().unwrap();
        let report = submit::report_any(&result);
        assert_eq!(result["submission_id"], ID);
        assert_eq!(fake.count("POST", "/execute"), 1);
        let receipt = if background {
            assert_eq!(result["status"], "SUBMITTING");
            assert!(report.starts_with(&format!("Accepted {run} for background submission.")));
            assert!(!shown.iter().any(|line| line.starts_with("Submitted ")));
            format!("Accepted {run} for background submission ({ID})")
        } else {
            assert_eq!(result["status"], "VERIFIED");
            let state = if follow { "SUCCEEDED" } else { "RUNNING" };
            assert_eq!(
                report.lines().next(),
                Some(format!("Submitted {run}: {state}").as_str())
            );
            format!("Submitted {run}: VERIFIED ({ID})")
        };
        let index = shown.iter().position(|line| line == &receipt).unwrap();
        assert!(
            shown[..index]
                .iter()
                .any(|line| line.starts_with("Requesting submission."))
        );
        if follow {
            let watching = shown
                .iter()
                .position(|line| line.starts_with("Ctrl-C"))
                .unwrap();
            assert!(index < watching);
        }
    }
}

#[test]
fn preparation_can_finish_with_a_verified_submission_without_client_execute() {
    for attempt in ["attempt-001", "attempt-002"] {
        let files = Files::new();
        let mut world = World::new();
        world.status = "VERIFIED";
        world.next_action = "NONE";
        world.attempt = attempt;
        let fake = Fake::start(world);
        let mut shown = Vec::new();
        let result = files.drive(&fake, true, &mut Vec::new(), false, &mut shown);
        assert_eq!(fake.count("POST", "/execute"), 0);
        if attempt == "attempt-001" {
            let value = result.unwrap();
            let run = value["run_id"].as_str().unwrap();
            assert!(shown.contains(&format!("Submitted {run}: VERIFIED ({ID})")));
            assert!(submit::report_any(&value).starts_with(&format!("Submitted {run}: RUNNING")));
        } else {
            assert!(matches!(result, Err(Error::Response)));
            assert!(!shown.iter().any(|line| line.starts_with("Submitted ")));
        }
    }
}

#[test]
fn explicit_refusal_does_not_print_a_receipt_or_stop_the_next_batch_item() {
    let files = Files::new();
    let mut world = World::new();
    world.execute_refused = true;
    let fake = Fake::start(world);
    let mut shown = Vec::new();
    let results: Vec<_> = submit::batch_outcomes(&[1, 2], |item| {
        if *item == 1 {
            files.drive(&fake, true, &mut Vec::new(), false, &mut shown)
        } else {
            Err(Error::Submit("synthetic validation failure".into()))
        }
    })
    .collect();
    assert_eq!(results.len(), 2);
    assert!(matches!(&results[0].1, Err(Error::Http(failure)) if failure.status == 409));
    assert_eq!(fake.count("POST", "/execute"), 1);
    assert!(
        !shown
            .iter()
            .any(|line| line.starts_with("Submitted ") || line.starts_with("Accepted "))
    );
}

/// One saved batch with one child, and the fake answering for that child.
pub(super) struct SavedBatch {
    pub(super) root: tempfile::TempDir,
    pub(super) fake: Fake,
    pub(super) client: Client,
    pub(super) health: Value,
}

impl SavedBatch {
    pub(super) fn new() -> Self {
        let batch: ml_exp_core::preparation::Batch = serde_json::from_value(json!({
            "request_id":"b".repeat(32),
            "experiment":{"request_id":"a".repeat(32),
                "run":{"run_id":"trial","runtime_id":RUNTIME,"executor":"dlc","command":["train"],
                    "resources":{"gpus":1,"cpus":2,"memory_gb":4},"walltime_seconds":300,"seed":42},
                "approval":{"max_gpu_hours":1.0,"reason":"test"}}}))
        .unwrap();
        let child = batch.expand("demo").unwrap().remove(0);
        let mut world = World::new();
        world.prepared = true;
        world.continues = 2;
        world.run_id = child.run["run_id"].as_str().unwrap().to_owned();
        let fake = Fake::start(world);
        let client = fake.client();
        let health = client.health().unwrap();
        let root = tempfile::tempdir().unwrap();
        let manifest = json!({"contract":"native-batch.v1","server":client.base_url(),
            "project":"demo","batch":batch});
        ml_exp_io::directory::Directory::open(root.path(), false)
            .unwrap()
            .publish_new(
                std::ffi::OsStr::new("batch.json"),
                &serde_json::to_vec(&manifest).unwrap(),
            )
            .unwrap();
        Self {
            root,
            fake,
            client,
            health,
        }
    }
    pub(super) fn dispatch(&self) -> Result<Value, Error> {
        ml_exp_client::batch::dispatch(
            &self.client,
            self.root.path(),
            1,
            &format!("SUBMIT BATCH {}", "b".repeat(32)),
            &self.health,
        )
    }
    pub(super) fn claim_file(&self) -> bool {
        self.root
            .path()
            .join(format!("{ID}.dispatch.json"))
            .exists()
    }
}

#[test]
fn a_batch_sends_a_ready_child_once_with_its_reason() {
    let batch = SavedBatch::new();
    let state = batch.dispatch().unwrap();
    assert_eq!(state["experiments"][0]["submission"]["status"], "VERIFIED");
    assert_eq!(state["occupied_slots"], 1);
    assert!(batch.claim_file());
    assert_eq!(
        batch.fake.execute_request(),
        json!({"confirmation":format!("EXECUTE {ID}"),
            "reason":format!("SUBMIT BATCH {}", "b".repeat(32))})
    );
    assert_eq!(batch.fake.mutations(), 1, "no other step");
    let again = batch.dispatch().unwrap();
    assert_eq!(again["occupied_slots"], 1);
    assert_eq!(batch.fake.count("POST", "/execute"), 1);
}

#[test]
fn a_batch_child_past_its_gate_writes_no_claim_and_takes_no_slot() {
    let batch = SavedBatch::new();
    batch.fake.world.lock().unwrap().next_action = "REPREPARE";
    let state = batch.dispatch().unwrap();
    assert_eq!(state["occupied_slots"], 0);
    let diagnostic = state["experiments"][0]["diagnostic"].as_str().unwrap();
    assert!(diagnostic.starts_with("GATE_EXPIRED"), "{diagnostic}");
    assert!(!batch.claim_file());
    assert_eq!(batch.fake.mutations(), 0);
}

#[test]
fn a_refused_batch_child_holds_its_slot_only_until_its_gate_expires() {
    let batch = SavedBatch::new();
    batch.fake.world.lock().unwrap().execute_refused = true;
    assert!(matches!(batch.dispatch(), Err(Error::Http(_))));
    assert!(batch.claim_file());
    // The client cannot tell this refusal from a request still in flight, so it is not
    // sent again and it keeps the slot.
    let state = batch.dispatch().unwrap();
    assert_eq!(state["occupied_slots"], 1);
    let diagnostic = state["experiments"][0]["diagnostic"].as_str().unwrap();
    assert!(
        diagnostic.starts_with("DISPATCH_ALREADY_REQUESTED"),
        "{diagnostic}"
    );
    assert_eq!(batch.fake.count("POST", "/execute"), 1);
    // Past the gate nothing can start from this Action, so the slot is free again.
    batch.fake.world.lock().unwrap().next_action = "REPREPARE";
    let state = batch.dispatch().unwrap();
    assert_eq!(state["occupied_slots"], 0);
    let diagnostic = state["experiments"][0]["diagnostic"].as_str().unwrap();
    assert!(diagnostic.starts_with("GATE_EXPIRED"), "{diagnostic}");
    assert_eq!(batch.fake.count("POST", "/execute"), 1);
}

#[test]
fn a_dockerfile_git_ignores_is_named_before_anything_is_sent() {
    let files = Files::new();
    let source = files.root.path().join("source");
    let status = std::process::Command::new("git")
        .arg("-C")
        .arg(&source)
        .args(["init", "-q"])
        .status()
        .unwrap();
    assert!(status.success());
    std::fs::write(source.join(".gitignore"), "Dockerfile\n").unwrap();
    let fake = Fake::start(World::new());
    let mut asked = Vec::new();
    let text = files.run(&fake, true, &mut asked).unwrap_err().to_string();
    assert!(text.contains(".gitignore"), "{text}");
    assert!(asked.is_empty());
    assert_eq!(fake.mutations(), 0);
}

#[test]
fn tracking_target_list_and_destination_names_resolve_without_changing_untouched_identities() {
    use ml_exp_client::submit::{Options, Tracking, parse_tracking};
    assert_eq!(
        parse_tracking("mlflow,wandb").unwrap(),
        Tracking {
            mlflow: true,
            wandb: true
        }
    );
    assert_eq!(
        parse_tracking("wandb,mlflow").unwrap(),
        Tracking {
            mlflow: true,
            wandb: true
        }
    );
    assert_eq!(
        parse_tracking("mlflow").unwrap(),
        Tracking {
            mlflow: true,
            wandb: false
        }
    );
    assert_eq!(
        parse_tracking("wandb").unwrap(),
        Tracking {
            mlflow: false,
            wandb: true
        }
    );
    assert_eq!(
        parse_tracking("none").unwrap(),
        Tracking {
            mlflow: false,
            wandb: false
        }
    );
    for bad in ["", ",", "mlflow,", "none,mlflow", "tensorboard"] {
        assert!(parse_tracking(bad).is_err(), "{bad}");
    }

    let base = || Options {
        command: vec!["python".into(), "train.py".into()],
        gpus: Some(1),
        walltime_seconds: Some(300),
        ..Default::default()
    };
    let untouched = submit::spec(base(), None, Some("demo"), Some("dlc")).unwrap();
    assert!(untouched.extra.is_empty());

    let mut mlflow_only = base();
    mlflow_only.tracking = Some(parse_tracking("mlflow").unwrap());
    mlflow_only.mlflow_experiment = Some("study/exp-1".into());
    let spec = submit::spec(
        mlflow_only,
        Some(br#"{"run":{"wandb":{"entity":"team-a"}}}"#),
        Some("demo"),
        Some("dlc"),
    )
    .unwrap();
    assert_eq!(
        spec.extra.get("mlflow"),
        Some(&json!({"enabled": true, "experiment": "study/exp-1"}))
    );
    assert_eq!(
        spec.extra.get("wandb"),
        Some(&json!({"entity": "team-a", "enabled": false}))
    );
    let dockerfile = format!("FROM {IMAGE}\n");
    let a = submit::identify(&untouched, &"0".repeat(64), &dockerfile, "src").unwrap();
    let b = submit::identify(&spec, &"0".repeat(64), &dockerfile, "src").unwrap();
    assert_ne!(a.request_id, b.request_id);

    let mut conflict = base();
    conflict.tracking = Some(parse_tracking("wandb").unwrap());
    conflict.mlflow_experiment = Some("study/exp-1".into());
    assert!(submit::spec(conflict, None, Some("demo"), Some("dlc")).is_err());

    let mut conflict = base();
    conflict.tracking = Some(parse_tracking("none").unwrap());
    conflict.wandb_project = Some("proj".into());
    assert!(submit::spec(conflict, None, Some("demo"), Some("dlc")).is_err());
}

#[test]
fn submit_creates_a_new_managed_project_only_after_confirmation() {
    let files = Files::new();
    let mut spec = files.spec();
    spec.project = "r-gdn".into();
    let state = files.root.path().join("states");

    let mut world = World::new();
    world.project_creation = true;
    world.created_projects = vec!["demo".into()];
    let fake = Fake::start(world);
    let client = fake.client();

    let mut prompt = String::new();
    let err = submit::run(
        &client,
        &spec,
        &state,
        Hooks {
            confirm: &mut |q| {
                prompt = q.to_owned();
                Ok(false)
            },
            progress: &mut |_| {},
            poll: Duration::from_millis(1),
            deadline: Duration::from_secs(5),
            follow: false,
            silence: Duration::from_millis(30),
            follow_poll: Duration::from_millis(1),
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("not submitted"));
    assert!(
        prompt.contains("  project   r-gdn (new project)"),
        "{prompt}"
    );
    assert_eq!(fake.mutations(), 0);

    let mut progress = Vec::new();
    let out = submit::run(
        &client,
        &spec,
        &state,
        Hooks {
            confirm: &mut |_| Ok(true),
            progress: &mut |line| progress.push(line.to_owned()),
            poll: Duration::from_millis(1),
            deadline: Duration::from_secs(5),
            follow: false,
            silence: Duration::from_millis(30),
            follow_poll: Duration::from_millis(1),
        },
    )
    .unwrap();
    assert_eq!(out["project"], "r-gdn");
    assert_eq!(out["status"], "VERIFIED");
    assert!(progress.iter().any(|l| l == "creating project r-gdn"));
    assert_eq!(fake.count("POST", "/api/projects"), 1);
}

#[test]
fn a_batch_with_confirm_sends_no_run_without_an_answer() {
    let files = Files::new();
    let fake = Fake::start(World::new());
    let home = files.root.path();
    let batch = home.join("runs.json");
    let runs = json!({"runs":[{"name":"one","command":["python","train.py"]},
        {"name":"two","command":["python","train.py"]}]});
    std::fs::write(&batch, runs.to_string()).unwrap();
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_ml-exp"));
    command.env_clear().env("HOME", home);
    #[cfg(windows)]
    command.env("SystemRoot", std::env::var_os("SystemRoot").unwrap());
    let output = command
        .current_dir(home.join("source"))
        .env("ML_EXPD_API_TOKEN", "synthetic-token")
        .args(["--url", fake.client().base_url(), "submit", "--confirm"])
        .args(["--project", "demo", "--executor", "pai", "--time", "10m"])
        .args(["--gpus", "1", "--no-wandb", "--batch"])
        .arg(&batch)
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    assert!(!output.status.success());
    let text = String::from_utf8_lossy(&output.stdout);
    assert_eq!(text.matches("pass --yes").count(), 2, "{text}");
    assert_eq!(fake.count("POST", "/execute"), 0);
    assert_eq!(fake.count("POST", "/experiment-preparations"), 0);
}

#[test]
fn a_retried_child_keeps_the_batch_readable_and_is_never_sent_by_it() {
    let batch = SavedBatch::new();
    let run = {
        let mut world = batch.fake.world.lock().unwrap();
        world.attempt = "attempt-002";
        world.action = SECOND;
        world.status = "VERIFIED";
        world.next_action = "NONE";
        world.run_id.clone()
    };
    let state = batch.dispatch().unwrap();
    let child = &state["experiments"][0];
    assert_eq!(child["submission"]["attempt_id"], "attempt-002");
    assert_eq!(state["occupied_slots"], 1);
    {
        let mut world = batch.fake.world.lock().unwrap();
        world.status = "PREPARED";
        world.next_action = "EXECUTE";
    }
    assert_eq!(batch.dispatch().unwrap()["occupied_slots"], 0);
    assert_eq!(batch.fake.count("POST", "/execute"), 0);
    // A child that cannot be read takes a slot and does not hide the others.
    let page = format!("/api/runs/demo/{run}/submission");
    let refused = (503, json!({"code":"BUSY"}));
    batch.fake.world.lock().unwrap().pages.insert(page, refused);
    let state = batch.dispatch().unwrap();
    assert_eq!(state["experiments"][0]["status"], "UNKNOWN");
    assert_eq!(state["occupied_slots"], 1);
}
