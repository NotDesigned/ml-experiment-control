//! One submission, its messages and repeats.
use super::*;

#[test]
fn code_above_the_limit_stays_in_the_image_and_says_why() {
    let files = Files::new();
    files.dependencies_only();
    std::fs::File::create(files.root.path().join("source/weights.bin"))
        .unwrap()
        .set_len(ml_exp_core::sources::MAX_CODE_BYTES + 1)
        .unwrap();
    let fake = delivering();
    let mut asked = Vec::new();
    let value = files.run(&fake, true, &mut asked).unwrap();
    assert_eq!(value["status"], "VERIFIED");
    assert!(
        asked[0].contains("will be built if needed with the code"),
        "{}",
        asked[0]
    );
    assert!(
        asked[0].contains("only 64 MiB can go with a job"),
        "{}",
        asked[0]
    );
    assert!(asked[0].contains("ml-exp data upload"), "{}", asked[0]);
    assert_eq!(fake.count("POST", ARCHIVE), 1);
    assert!(
        fake.prepared_request()["run"]
            .get("code_source_id")
            .is_none()
    );
}

#[test]
fn the_latest_submission_is_remembered_for_the_short_commands() {
    let files = Files::new();
    let states = files.root.path().join("states");
    assert!(submit::latest(&states).is_err());
    let fake = Fake::start(World::new());
    let value = files.run(&fake, true, &mut Vec::new()).unwrap();
    let latest = submit::latest(&states).unwrap();
    assert_eq!(latest.project, "demo");
    assert_eq!(value["run_id"], latest.run_id);
    assert_eq!(latest.submission_id.as_deref(), Some(ID));
    assert!(!latest.unsettled);
    assert_eq!(value["next"][0], "ml-exp status");
}

#[test]
fn repeating_the_command_after_it_was_sent_sends_nothing_new() {
    let files = Files::new();
    let fake = Fake::start(World::new());
    let mut asked = Vec::new();
    let first = files.run(&fake, true, &mut asked).unwrap();
    let mutations = fake.mutations();
    let again = files.run(&fake, true, &mut asked).unwrap();
    assert_eq!(asked.len(), 1, "no second question");
    assert_eq!(fake.mutations(), mutations, "no second request of any kind");
    assert_eq!(again["already_submitted"], true);
    assert_eq!(again["run_id"], first["run_id"]);
    assert_eq!(again["submission_id"], first["submission_id"]);
}

#[test]
fn a_dataset_is_checked_before_a_new_job_but_never_hides_a_sent_one() {
    let files = Files::new();
    let definition = ml_exp_core::datasets::Definition {
        sha256: "a".repeat(64),
        archive_bytes: 4096,
        files: vec![ml_exp_core::artifacts::FileReceipt {
            path: "train.bin".into(),
            bytes: 5,
            sha256: "b".repeat(64),
        }],
    };
    let parts = definition.part_count().unwrap();
    let row = json!({"asset_id":definition.asset_id(),"archive_bytes":4096,"file_count":1,
        "part_count":parts,"received_parts":parts,"status":"READY"});
    let mut spec = files.spec();
    spec.data = vec![("train".into(), definition.asset_id())];
    let states = files.root.path().join("states");
    let submit = |fake: &Fake| {
        submit::run(
            &fake.client(),
            &spec,
            &states,
            quiet(&mut |_: &str| Ok(true)),
        )
    };
    let mut world = World::new();
    world.datasets = Some(Vec::new());
    let fake = Fake::start(world);
    let refused = submit(&fake).unwrap_err().to_string();
    assert!(refused.contains("was not found; available: none"));
    assert_eq!(fake.mutations(), 0);

    fake.world.lock().unwrap().datasets = Some(vec![row]);
    let first = submit(&fake).unwrap();
    let mutations = fake.mutations();
    fake.world.lock().unwrap().datasets = None;
    let again = submit(&fake).unwrap();
    assert_eq!(again["already_submitted"], true);
    assert_eq!(again["submission_id"], first["submission_id"]);
    assert_eq!(fake.mutations(), mutations);
}

#[test]
fn declining_sends_nothing() {
    let files = Files::new();
    let fake = Fake::start(World::new());
    assert!(files.run(&fake, false, &mut Vec::new()).is_err());
    assert_eq!(fake.mutations(), 0);
}

#[test]
fn a_lost_execute_reply_is_observed_and_never_sent_again() {
    let files = Files::new();
    let mut world = World::new();
    world.lose_execute_reply = true;
    let fake = Fake::start(world);
    let value = files.run(&fake, true, &mut Vec::new()).unwrap();
    assert_eq!(fake.count("POST", "/execute"), 1);
    assert_eq!(fake.count("POST", "/reconcile"), 1);
    assert_eq!(value["status"], "VERIFIED");
}

#[test]
fn repeating_after_a_lost_reply_observes_the_original_job() {
    let files = Files::new();
    let mut world = World::new();
    world.status = "RECONCILE_REQUIRED";
    world.next_action = "RECONCILE";
    world.prepared = true;
    world.continues = 2;
    let fake = Fake::start(world);
    let mut asked = Vec::new();
    let value = files.run(&fake, true, &mut asked).unwrap();
    assert!(asked.is_empty());
    assert_eq!(fake.count("POST", "/execute"), 0);
    assert_eq!(fake.count("POST", "/reconcile"), 1);
    assert_eq!(value["already_submitted"], true);
}

#[test]
fn a_failed_build_stops_rather_than_building_again() {
    let files = Files::new();
    let mut world = World::new();
    world.build_failed = true;
    let fake = Fake::start(world);
    let error = files.run(&fake, true, &mut Vec::new()).unwrap_err();
    assert!(error.to_string().contains("BAD_DOCKERFILE"), "{error}");
    assert_eq!(fake.count("POST", "/continue"), 1);
    assert_eq!(fake.count("POST", "/execute"), 0);
}

#[test]
fn an_expired_submission_says_what_to_do_and_sends_no_job() {
    for status in ["PREPARED", "BLOCKED"] {
        let mut world = World::new();
        world.status = status;
        world.next_action = "REPREPARE";
        assert_expired(world, 0);
    }
}

#[test]
fn a_lost_execute_reply_followed_by_reprepare_stops_without_replay() {
    let mut world = World::new();
    world.expire_on_execute = true;
    assert_expired(world, 1);
}

fn assert_expired(world: World, executions: usize) {
    let files = Files::new();
    let fake = Fake::start(world);
    let mut shown = Vec::new();
    let error = files
        .drive(&fake, true, &mut Vec::new(), false, &mut shown)
        .unwrap_err();
    let (outcome, earlier) = shown.split_last().unwrap();
    let notice = earlier.last().unwrap();
    assert!(notice.starts_with("Requesting submission."));
    assert!(outcome.contains("Nothing was submitted."));
    assert!(outcome.contains(&format!("`ml-exp run submission {ID}`")));
    assert!(!shown.iter().any(|line| line.contains("outcome unknown")));
    let message = error.to_string();
    assert!(message.contains("nothing was submitted"), "{error}");
    assert_eq!(fake.count("POST", "/reconcile"), 0);
    assert!(message.contains("run renew"), "{error}");
    assert_eq!(fake.count("POST", "/execute"), executions);
}

#[test]
fn a_missing_dockerfile_is_explained_before_anything_is_sent() {
    let files = Files::new();
    std::fs::remove_file(files.root.path().join("source/Dockerfile")).unwrap();
    let fake = Fake::start(World::new());
    let mut asked = Vec::new();
    let error = files.run(&fake, true, &mut asked).unwrap_err();
    let text = error.to_string();
    assert!(
        text.contains("Dockerfile") && text.contains("imagetools inspect"),
        "{text}"
    );
    assert!(asked.is_empty());
    assert_eq!(fake.mutations(), 0);
}

#[test]
fn an_unknown_executor_or_too_many_gpus_is_refused_before_the_question() {
    let files = Files::new();
    let fake = Fake::start(World::new());
    let client = fake.client();
    let states = files.root.path().join("states");
    let mut bad_executor = files.spec();
    bad_executor.executor = "other".into();
    let mut too_many = files.spec();
    too_many.gpus = 2;
    for spec in [bad_executor, too_many] {
        let mut asked = 0;
        let result = submit::run(
            &client,
            &spec,
            &states,
            Hooks {
                confirm: &mut |_| {
                    asked += 1;
                    Ok(true)
                },
                progress: &mut |_| {},
                poll: Duration::from_millis(1),
                deadline: Duration::from_secs(5),
                follow: false,
                silence: Duration::from_millis(30),
                follow_poll: Duration::from_millis(1),
            },
        );
        assert!(result.is_err());
        assert_eq!(asked, 0);
    }
    assert_eq!(fake.mutations(), 0);
}

#[test]
fn the_build_shows_its_phase_and_each_log_line_once() {
    let files = Files::new();
    let fake = Fake::start(World::new());
    let mut shown = Vec::new();
    files
        .drive(&fake, true, &mut Vec::new(), false, &mut shown)
        .unwrap();
    let count = |text: &str| shown.iter().filter(|line| line.contains(text)).count();
    assert_eq!(count("BUILDING_ON_DSW"), 1, "{shown:?}");
    assert_eq!(count("step 1"), 1, "{shown:?}");
    assert_eq!(count("step 2"), 1, "{shown:?}");
}

#[test]
fn following_shows_the_backends_states_until_the_job_ends() {
    let files = Files::new();
    let mut world = World::new();
    world.job_states = vec![
        ("QUEUED", "EnvPreparing"),
        ("RUNNING", "Running"),
        ("SUCCEEDED", "Succeeded"),
    ];
    let fake = Fake::start(world);
    let mut shown = Vec::new();
    let value = files
        .drive(&fake, true, &mut Vec::new(), true, &mut shown)
        .unwrap();
    assert_eq!(value["job_state"], "SUCCEEDED");
    let jobs: Vec<&String> = shown
        .iter()
        .filter(|line| line.starts_with("[job]"))
        .collect();
    assert_eq!(
        jobs,
        [
            "[job] QUEUED (EnvPreparing)",
            "[job] RUNNING",
            "[job] SUCCEEDED"
        ]
    );
    assert_eq!(fake.count("POST", "/execute"), 1);
    assert_eq!(fake.count("POST", "/refresh"), 3);
}

#[test]
fn losing_the_status_stops_watching_and_touches_nothing() {
    let files = Files::new();
    let mut world = World::new();
    world.reads_down = true;
    let fake = Fake::start(world);
    let mut shown = Vec::new();
    let value = files
        .drive(&fake, true, &mut Vec::new(), true, &mut shown)
        .unwrap();
    assert_eq!(value["status"], "VERIFIED");
    assert!(
        shown.iter().any(|line| line.contains("keeps running")),
        "{shown:?}"
    );
    assert_eq!(fake.count("POST", "/execute"), 1);
    assert_eq!(fake.count("POST", "/cancel"), 0);
    assert!(fake.count("POST", "/refresh") > 1, "it kept trying");
}

#[test]
fn repeating_the_command_goes_back_to_watching_the_same_job() {
    let files = Files::new();
    let mut world = World::new();
    world.job_states = vec![("RUNNING", "Running"), ("FAILED", "Failed")];
    let fake = Fake::start(world);
    let mut shown = Vec::new();
    files
        .drive(&fake, true, &mut Vec::new(), false, &mut Vec::new())
        .unwrap();
    let mut asked = Vec::new();
    let value = files
        .drive(&fake, true, &mut asked, true, &mut shown)
        .unwrap();
    assert!(asked.is_empty());
    assert_eq!(value["already_submitted"], true);
    assert_eq!(value["job_state"], "FAILED");
    assert_eq!(fake.count("POST", "/execute"), 1);
}

pub(super) fn ended() -> World {
    let mut world = World::new();
    world.job_states = vec![("FAILED", "Failed")];
    world
}

pub(super) fn quiet(confirm: &mut dyn FnMut(&str) -> Result<bool, Error>) -> Hooks<'_> {
    Hooks {
        confirm,
        progress: Box::leak(Box::new(|_: &str| {})),
        poll: Duration::from_millis(1),
        deadline: Duration::from_secs(5),
        follow: false,
        silence: Duration::from_millis(30),
        follow_poll: Duration::from_millis(1),
    }
}

pub(super) fn submitted_train(files: &Files, fake: &Fake) {
    let mut spec = files.spec();
    spec.run_id = Some("train".into());
    submit::run(
        &fake.client(),
        &spec,
        &files.root.path().join("states"),
        Hooks {
            confirm: &mut |_| Ok(true),
            progress: &mut |_| {},
            poll: Duration::from_millis(1),
            deadline: Duration::from_secs(5),
            follow: false,
            silence: Duration::from_millis(30),
            follow_poll: Duration::from_millis(1),
        },
    )
    .unwrap();
}

#[test]
fn cancel_says_what_it_will_stop_and_declining_sends_nothing() {
    let files = Files::new();
    let fake = Fake::start(World::new());
    submitted_train(&files, &fake);
    let states = files.root.path().join("states");
    let mut asked = Vec::new();
    let declined = submit::cancel(
        &fake.client(),
        &states,
        Hooks {
            confirm: &mut |question| {
                asked.push(question.to_owned());
                Ok(false)
            },
            progress: &mut |_| {},
            poll: Duration::from_millis(1),
            deadline: Duration::from_secs(5),
            follow: false,
            silence: Duration::from_millis(30),
            follow_poll: Duration::from_millis(1),
        },
    );
    assert!(declined.is_err());
    assert!(
        asked[0].contains("train") && asked[0].contains("attempt-001"),
        "{asked:?}"
    );
    assert_eq!(fake.count("POST", "/cancel"), 0);
    submit::cancel(
        &fake.client(),
        &states,
        Hooks {
            confirm: &mut |_| Ok(true),
            progress: &mut |_| {},
            poll: Duration::from_millis(1),
            deadline: Duration::from_secs(5),
            follow: false,
            silence: Duration::from_millis(30),
            follow_poll: Duration::from_millis(1),
        },
    )
    .unwrap();
    assert_eq!(fake.count("POST", "/cancel"), 1);
}

#[test]
fn retry_creates_the_next_attempt_and_sends_exactly_one_new_job() {
    let files = Files::new();
    let fake = Fake::start(ended());
    submitted_train(&files, &fake);
    let states = files.root.path().join("states");
    assert_eq!(fake.count("POST", "/execute"), 1);
    let mut asked = Vec::new();
    let value = submit::retry(
        &fake.client(),
        &states,
        None,
        Hooks {
            confirm: &mut |question| {
                asked.push(question.to_owned());
                Ok(true)
            },
            progress: &mut |_| {},
            poll: Duration::from_millis(1),
            deadline: Duration::from_secs(5),
            follow: false,
            silence: Duration::from_millis(30),
            follow_poll: Duration::from_millis(1),
        },
    )
    .unwrap();
    assert_eq!(asked.len(), 1);
    assert!(
        asked[0].contains("the start") && asked[0].contains("0.5"),
        "{asked:?}"
    );
    assert_eq!(value["submission_id"], SECOND);
    assert_eq!(fake.count("POST", "/retry"), 1);
    assert_eq!(fake.count("POST", "/submissions"), 1);
    assert_eq!(
        fake.count("POST", "/execute"),
        2,
        "one original and one new job"
    );
    assert_eq!(
        submit::latest(&states).unwrap().submission_id.as_deref(),
        Some(SECOND)
    );
}

#[test]
fn a_running_job_is_stopped_only_when_the_server_would_continue_it() {
    let now = env!("CARGO_PKG_VERSION");
    for (server, status, code, cancels) in [
        (now, 422, "OVERRIDE_NOT_READ", 0),
        (now, 409, "CLOUD_EVIDENCE_UNAVAILABLE", 0),
        (now, 503, "CLOUD_RUN_BUSY", 0),
        (now, 409, "ATTEMPT_NOT_TERMINAL", 1),
        // This server had no name for the job.
        ("0.45.42", 409, "CLOUD_EVIDENCE_UNAVAILABLE", 1),
    ] {
        let files = Files::new();
        let mut world = World::new();
        world.job_states = vec![("RUNNING", "Running")];
        world.server_version = server;
        let fake = Fake::start(world);
        submitted_train(&files, &fake);
        fake.world.lock().unwrap().continuation = Some((status, json!({"code":code})));
        let states = files.root.path().join("states");
        let overrides = submit::RetryOverrides {
            overrides: vec!["lr=2".into()],
            ..Default::default()
        };
        let error = submit::resume_with_overrides(
            &fake.client(),
            &states,
            &states,
            overrides,
            Duration::from_secs(5),
            quiet(&mut |_| Ok(true)),
        )
        .unwrap_err()
        .to_string();
        assert_eq!(fake.count("POST", "/cancel"), cancels, "{code}: {error}");
        let expected = if cancels == 0 {
            code
        } else {
            "AFTER_THE_JOB_STOPPED"
        };
        assert!(error.contains(expected), "{error}");
    }
}
