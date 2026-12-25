//! What `--resume-from RUN` and `--auto-upscale` ask for once the server was read.
use super::*;

const EARLIER: &str = "/api/runs/demo/earlier";

/// The Run that `submit` asks the server to create, if it got that far.
fn submitted(world: World, options: submit::Options) -> (Fake, Result<Value, Error>) {
    let files = Files::new();
    let fake = Fake::start(world);
    let options = submit::Options {
        directory: files.root.path().join("source"),
        command: vec!["python3".into(), "train.py".into()],
        gpus: Some(1),
        walltime_seconds: Some(600),
        ..options
    };
    let spec = submit::spec(options, None, Some("demo"), Some("pai")).unwrap();
    let states = files.root.path().join("states");
    let result = submit::run(&fake.client(), &spec, &states, quiet(&mut |_| Ok(true)));
    let run = result.map(|_| fake.prepared_request()["run"].clone());
    (fake, run)
}
fn resuming(first: (u16, Value)) -> (World, submit::Options) {
    let mut world = World::new();
    let current = json!({"current_attempt_id":"attempt-003"});
    let none = json!({"checkpoints":[],"archives":{}});
    let list = |attempt: &str| format!("{EARLIER}/attempts/{attempt}/checkpoints");
    // attempt-003 was never prepared, so the server knows no checkpoints of it at all.
    world.pages = BTreeMap::from([
        (EARLIER.to_owned(), (200, current)),
        (list("attempt-002"), (200, none)),
        (list("attempt-001"), first),
    ]);
    let options = submit::Options {
        resume_from: Some("earlier".into()),
        ..Default::default()
    };
    (world, options)
}

#[test]
fn a_run_resumes_from_its_newest_attempt_with_a_checkpoint() {
    let id = format!("checkpoint.{}", "a".repeat(64));
    let source = json!({"run_id":"earlier","attempt_id":"attempt-001"});
    for (purge, state) in [("WAITING", source.clone()), ("PURGED", Value::Null)] {
        let listing = json!({"checkpoints":[{"checkpoint_id":id,"step":7,"project":"demo",
                "run_id":"earlier","attempt_id":"attempt-001","files":[]}],
            "archives":{id.clone():{}},"state_purge":{"status":purge}});
        let (world, options) = resuming((200, listing));
        let run = submitted(world, options).1.unwrap();
        let mut checkpoint = source.clone();
        checkpoint["checkpoint_id"] = json!(id);
        assert_eq!(run["resume_from"], checkpoint);
        // A purged `state/` would be refused, and the copy of the checkpoint is enough.
        assert_eq!(run["resume_state_from"], state);
    }
}

#[test]
fn a_run_without_a_checkpoint_passes_on_its_state_and_an_unread_list_sends_nothing() {
    let (world, options) = resuming((200, json!({"checkpoints":[],"archives":{}})));
    let run = submitted(world, options).1.unwrap();
    assert_eq!(run["resume_from"], Value::Null);
    assert_eq!(
        run["resume_state_from"],
        json!({"run_id":"earlier","attempt_id":"attempt-003"})
    );

    let refusal = json!({"code":"CLOUD_EVIDENCE_UNAVAILABLE"});
    let (world, options) = resuming((409, refusal));
    let (fake, run) = submitted(world, options);
    assert!(run.is_err());
    assert_eq!(fake.mutations(), 0);
}

#[test]
fn auto_upscale_aims_at_the_gpus_of_the_executor() {
    let options = submit::Options {
        auto_upscale: true,
        ..Default::default()
    };
    // The fake's executor allows one GPU.
    let run = submitted(World::new(), options).1.unwrap();
    assert_eq!(run["target_gpus"], 1);
}

#[test]
fn pausing_a_job_that_the_server_stopped_itself_also_ends_what_was_to_follow() {
    for (state, cancels) in [("CANCELLED", 1), ("FAILED", 0)] {
        let files = Files::new();
        let mut world = World::new();
        world.job_states = vec![(state, "Stopped")];
        let fake = Fake::start(world);
        submitted_train(&files, &fake);
        let paused = submit::pause(
            &fake.client(),
            &files.root.path().join("states"),
            Duration::from_secs(5),
            quiet(&mut |_| Ok(true)),
        )
        .unwrap();
        assert_eq!(paused["previous_state"], state);
        assert_eq!(fake.count("POST", "/cancel"), cancels, "{state}");
    }
}

#[test]
fn a_job_elsewhere_is_not_stopped_for_an_option_that_only_pai_follows() {
    let files = Files::new();
    let mut world = World::new();
    world.job_states = vec![("RUNNING", "Running")];
    let fake = Fake::start(world);
    submitted_train(&files, &fake);
    {
        let mut world = fake.world.lock().unwrap();
        world.continuation = Some((409, json!({"code":"ATTEMPT_NOT_TERMINAL"})));
        let row = json!({"executor_id":"pai","kind":"slurm","limits":{"gpus":8}});
        let page = (200, json!({"executors":[row]}));
        world.pages.insert("/api/executors".into(), page);
    }
    let states = files.root.path().join("states");
    let resume = |overrides: submit::RetryOverrides| {
        submit::resume_with_overrides(
            &fake.client(),
            &states,
            &states,
            overrides,
            Duration::from_secs(5),
            quiet(&mut |_| Ok(true)),
        )
        .unwrap_err()
        .to_string()
    };
    for (overrides, option) in [
        (
            submit::RetryOverrides {
                max_continuations: Some(2),
                ..Default::default()
            },
            "--max-continuations",
        ),
        (
            submit::RetryOverrides {
                auto_upscale: true,
                ..Default::default()
            },
            "--target-gpus",
        ),
    ] {
        let refused = resume(overrides);
        assert!(refused.starts_with(option), "{refused}");
    }
    assert_eq!(fake.count("POST", "/cancel"), 0);
    // Retries after a preemption are only named, so the job is stopped as asked.
    let stopped = resume(submit::RetryOverrides {
        retry_on_preempt: Some(3),
        ..Default::default()
    });
    assert!(stopped.contains("AFTER_THE_JOB_STOPPED"), "{stopped}");
    assert_eq!(fake.count("POST", "/cancel"), 1);
}
