//! Watching, cancelling and retrying.
use super::*;

#[test]
fn delivery_rejects_stale_and_conflicting_verification_until_the_read_limit() {
    let delivery = ml_exp_core::slurm::delivery::DispatchPhase::DeliveringCode.label();
    // The pending PREPARED response has revision 1.
    for revision in [0, 1] {
        let files = Files::new();
        let mut world = World::new();
        world.cloud = false;
        world.delivers_first = true;
        let mut spec = files.spec();
        spec.run_id = Some(world.run_id.clone());
        let fake = Fake::start(world);
        let route = format!("/api/submissions/{ID}");
        let mut before = None;
        let mut progress = Vec::new();
        let report = submit::run(
            &fake.client(),
            &spec,
            &files.root.path().join("states"),
            Hooks {
                confirm: &mut |_| Ok(true),
                progress: &mut |line| {
                    progress.push(line.to_owned());
                    if line == delivery {
                        before = Some(fake.count("GET", &route));
                        let mut world = fake.world.lock().unwrap();
                        world.status = "VERIFIED";
                        world.next_action = "NONE";
                        world.job_states = vec![("SUCCEEDED", "Succeeded")];
                        let mut reply = world.submission();
                        reply["execution"]["revision"] = json!(revision);
                        world.pages.insert(route.clone(), (200, reply));
                    }
                },
                follow: true,
                poll: Duration::from_millis(1),
                deadline: Duration::from_secs(5),
                silence: Duration::from_secs(1),
                follow_poll: Duration::from_millis(1),
            },
        )
        .unwrap();
        assert_eq!(report["status"], "SUBMITTING");
        assert_eq!(report["watching_stopped"], true);
        assert_eq!(fake.count("GET", &route) - before.unwrap(), 10);
        assert_eq!(fake.count("POST", "/execute"), 1);
        assert!(
            !progress
                .iter()
                .any(|s| s.starts_with("Submission confirmed"))
        );
        assert!(!progress.iter().any(|s| s.starts_with("Ctrl-C")));
    }
}

#[test]
fn declining_a_retry_creates_nothing() {
    let files = Files::new();
    let fake = Fake::start(ended());
    submitted_train(&files, &fake);
    let declined = submit::retry(
        &fake.client(),
        &files.root.path().join("states"),
        None,
        Hooks {
            confirm: &mut |_| Ok(false),
            progress: &mut |_| {},
            poll: Duration::from_millis(1),
            deadline: Duration::from_secs(5),
            follow: false,
            silence: Duration::from_millis(30),
            follow_poll: Duration::from_millis(1),
        },
    );
    assert!(declined.is_err());
    // Asking the provider for the latest state is allowed; creating anything is not.
    assert_eq!(fake.count("POST", "/retry"), 0);
    assert_eq!(fake.count("POST", "/submissions"), 0);
    assert_eq!(fake.count("POST", "/execute"), 1);
}

#[test]
fn a_lost_request_that_sent_nothing_is_not_reported_as_submitted() {
    let files = Files::new();
    let mut world = World::new();
    world.execute_never_arrives = true;
    let fake = Fake::start(world);
    let error = files.run(&fake, true, &mut Vec::new()).unwrap_err();
    assert!(
        error.to_string().contains("no job has been sent"),
        "{error}"
    );
    // Repeating after the network recovers finishes it, with one job.
    fake.world.lock().unwrap().execute_never_arrives = false;
    let value = files.run(&fake, true, &mut Vec::new()).unwrap();
    assert_eq!(value["status"], "VERIFIED");
    assert_eq!(
        fake.count("POST", "/execute"),
        2,
        "one lost and one that arrived"
    );
    assert_eq!(fake.count("POST", "/reconcile"), 0);
}

#[test]
fn following_a_slurm_job_reads_the_view_that_has_the_latest_state_and_ends() {
    let files = Files::new();
    let mut world = World::new();
    world.cloud = false;
    world.job_states = vec![("RUNNING", ""), ("SUCCEEDED", "")];
    let fake = Fake::start(world);
    let mut shown = Vec::new();
    let value = files
        .drive(&fake, true, &mut Vec::new(), true, &mut shown)
        .unwrap();
    assert_eq!(value["job_state"], "SUCCEEDED");
    assert_eq!(fake.count("POST", "/refresh"), 0, "no SSH call per poll");
}

#[test]
fn watching_says_so_when_the_server_reports_nothing_and_does_not_claim_success() {
    let files = Files::new();
    let mut world = World::new();
    world.cloud = false;
    world.polling = false;
    let fake = Fake::start(world);
    let mut shown = Vec::new();
    let value = files
        .drive(&fake, true, &mut Vec::new(), true, &mut shown)
        .unwrap();
    assert_eq!(value["watching_stopped"], true);
    assert_eq!(value["job_over"], false);
    assert!(submit::failure(&value).is_some(), "not read as success");
    assert!(
        shown.iter().any(|line| line.contains("not reporting")),
        "{shown:?}"
    );
}

#[test]
fn a_long_cloud_job_is_watched_for_as_long_as_it_runs() {
    let files = Files::new();
    let mut world = World::new();
    world.job_states = vec![("RUNNING", "Running"); 400];
    world.job_states.push(("SUCCEEDED", "Succeeded"));
    let fake = Fake::start(world);
    let mut shown = Vec::new();
    let value = files
        .drive(&fake, true, &mut Vec::new(), true, &mut shown)
        .unwrap();
    assert_eq!(
        value["job_state"], "SUCCEEDED",
        "well past the 30 ms silence limit"
    );
    assert_eq!(value["watching_stopped"], false);
}

#[test]
fn retry_on_a_server_not_polling_slurm_leaves_the_decision_to_the_server() {
    let files = Files::new();
    let mut world = ended();
    world.cloud = false;
    world.polling = false;
    let fake = Fake::start(world);
    submitted_train(&files, &fake);
    let states = files.root.path().join("states");
    submit::retry(&fake.client(), &states, None, quiet(&mut |_| Ok(true))).unwrap();
    assert_eq!(fake.count("POST", "/retry"), 1);
}

#[test]
fn a_build_left_running_by_a_restart_is_not_called_failed() {
    let files = Files::new();
    let mut world = World::new();
    world.restarted = true;
    let fake = Fake::start(world);
    let value = files.run(&fake, true, &mut Vec::new()).unwrap();
    assert_eq!(value["status"], "VERIFIED");
}

#[test]
fn a_build_that_left_nothing_says_its_outcome_is_unresolved() {
    let files = Files::new();
    let mut world = World::new();
    world.restarted = true;
    world.builder_gone = true;
    world.continues_until_ready = u32::MAX;
    let fake = Fake::start(world);
    let text = files
        .run(&fake, true, &mut Vec::new())
        .unwrap_err()
        .to_string();
    assert!(text.contains("unresolved"), "{text}");
    assert_eq!(fake.count("POST", "/execute"), 0);
}

#[test]
fn a_job_stays_reachable_when_its_executor_has_gone() {
    let files = Files::new();
    let fake = Fake::start(World::new());
    files.run(&fake, true, &mut Vec::new()).unwrap();
    fake.world.lock().unwrap().no_executors = true;
    let mut asked = Vec::new();
    let value = files.run(&fake, true, &mut asked).unwrap();
    assert_eq!(value["already_submitted"], true);
    assert!(asked.is_empty());
}

#[test]
fn a_changed_limit_shows_and_runs_what_was_already_prepared() {
    let files = Files::new();
    let mut world = World::new();
    world.execute_never_arrives = true;
    let fake = Fake::start(world);
    assert!(files.run(&fake, true, &mut Vec::new()).is_err());
    {
        let mut world = fake.world.lock().unwrap();
        world.execute_never_arrives = false;
        world.cpu_limit = 4;
    }
    let mut asked = Vec::new();
    let value = files.run(&fake, true, &mut asked).unwrap();
    assert_eq!(value["status"], "VERIFIED");
    assert_eq!(fake.count("POST", "/experiment-preparations"), 1);
    assert!(asked[0].contains("8 CPU"), "the frozen value: {asked:?}");
}

#[test]
fn a_prepare_that_never_arrived_does_not_stop_the_next_one() {
    let files = Files::new();
    let mut world = World::new();
    world.prepare_never_arrives = true;
    let fake = Fake::start(world);
    assert!(files.run(&fake, true, &mut Vec::new()).is_err());
    // The local record holds the old request; the server has none, so it cannot matter.
    {
        let mut world = fake.world.lock().unwrap();
        world.prepare_never_arrives = false;
        world.cpu_limit = 4;
    }
    let value = files.run(&fake, true, &mut Vec::new()).unwrap();
    assert_eq!(value["status"], "VERIFIED");
}

#[test]
fn watching_stops_when_the_provider_can_no_longer_be_read() {
    let files = Files::new();
    let mut world = World::new();
    world.job_states = vec![("RUNNING", "Running")];
    world.provider_read_failing = true;
    let fake = Fake::start(world);
    let mut shown = Vec::new();
    let value = files
        .drive(&fake, true, &mut Vec::new(), true, &mut shown)
        .unwrap();
    assert_eq!(value["watching_stopped"], true);
    assert!(
        shown.iter().any(|line| line.contains("cannot be read")),
        "{shown:?}"
    );
}

#[test]
fn another_server_does_not_inherit_this_servers_state_file() {
    let files = Files::new();
    let first = Fake::start(World::new());
    files.run(&first, true, &mut Vec::new()).unwrap();
    let second = Fake::start(World::new());
    let value = files.run(&second, true, &mut Vec::new()).unwrap();
    assert_eq!(value["status"], "VERIFIED");
    assert_eq!(second.count("POST", "/execute"), 1);
}

#[test]
fn an_unresolved_send_stays_unsettled_and_retry_reconciles_it() {
    let files = Files::new();
    let fake = Fake::start(ended());
    submitted_train(&files, &fake);
    {
        let mut world = fake.world.lock().unwrap();
        world.status = "RECONCILE_REQUIRED";
        world.next_action = "RECONCILE";
    }
    let states = files.root.path().join("states");
    let value = submit::retry(&fake.client(), &states, None, quiet(&mut |_| Ok(true))).unwrap();
    assert_eq!(fake.count("POST", "/reconcile"), 1);
    // The fake's reconcile confirms it, so this was a real request for a new Attempt.
    assert_eq!(value["status"], "VERIFIED");
}

#[test]
fn a_checkpoint_is_not_silently_ignored_for_an_attempt_already_prepared() {
    let files = Files::new();
    let fake = Fake::start(ended());
    submitted_train(&files, &fake);
    fake.world.lock().unwrap().status = "PREPARED";
    let states = files.root.path().join("states");
    let text = submit::retry(
        &fake.client(),
        &states,
        Some(format!("checkpoint.{}", "a".repeat(64))),
        quiet(&mut |_| Ok(true)),
    )
    .unwrap_err()
    .to_string();
    assert!(text.contains("--checkpoint"), "{text}");
    assert_eq!(fake.count("POST", "/execute"), 1);
}

#[test]
fn cancel_works_on_a_cloud_job_which_keeps_no_cancellation_record() {
    let files = Files::new();
    let fake = Fake::start(World::new());
    submitted_train(&files, &fake);
    let states = files.root.path().join("states");
    submit::cancel(&fake.client(), &states, quiet(&mut |_| Ok(true))).unwrap();
    assert_eq!(fake.count("POST", "/cancel"), 1);
}

#[test]
fn cancel_checks_a_slurm_job_cancellation_record() {
    let files = Files::new();
    let mut world = World::new();
    world.cloud = false;
    let fake = Fake::start(world);
    submitted_train(&files, &fake);
    let states = files.root.path().join("states");
    submit::cancel(&fake.client(), &states, quiet(&mut |_| Ok(true))).unwrap();
    assert_eq!(fake.count("POST", "/cancel"), 1);
}

#[test]
fn nothing_can_act_on_a_submission_that_is_still_being_prepared() {
    let files = Files::new();
    let mut world = World::new();
    world.build_failed = true;
    let fake = Fake::start(world);
    assert!(files.run(&fake, true, &mut Vec::new()).is_err());
    let states = files.root.path().join("states");
    assert!(submit::latest(&states).unwrap().submission_id.is_none());
    let mutations = fake.mutations();
    let text = submit::cancel(&fake.client(), &states, quiet(&mut |_| Ok(true)))
        .unwrap_err()
        .to_string();
    assert!(text.contains("has not sent a job"), "{text}");
    assert!(submit::retry(&fake.client(), &states, None, quiet(&mut |_| Ok(true))).is_err());
    assert_eq!(fake.mutations(), mutations);
}

pub(super) fn unsettle(files: &Files) {
    let path = files.root.path().join("states/latest.json");
    let mut latest = serde_json::from_slice::<Value>(&std::fs::read(&path).unwrap()).unwrap();
    latest["unsettled"] = json!(true);
    ml_exp_io::write_atomic(&path, latest.to_string().as_bytes(), false).unwrap();
}

#[test]
fn repeating_retry_after_an_unknown_outcome_only_finds_out_what_happened() {
    let files = Files::new();
    let fake = Fake::start(ended());
    submitted_train(&files, &fake);
    unsettle(&files);
    let states = files.root.path().join("states");
    let mut asked = 0;
    let value = submit::retry(
        &fake.client(),
        &states,
        None,
        quiet(&mut |_| {
            asked += 1;
            Ok(true)
        }),
    )
    .unwrap();
    assert_eq!(asked, 0);
    assert_eq!(value["already_submitted"], true);
    assert_eq!(fake.count("POST", "/retry"), 0, "no new Attempt");
    assert_eq!(fake.count("POST", "/execute"), 1, "no new job");
    assert!(!submit::latest(&states).unwrap().unsettled);
    // Now that it is known, asking again is a real request for another Attempt.
    submit::retry(&fake.client(), &states, None, quiet(&mut |_| Ok(true))).unwrap();
    assert_eq!(fake.count("POST", "/retry"), 1);
    assert_eq!(fake.count("POST", "/execute"), 2);
}

#[test]
fn retry_is_refused_while_a_cloud_job_has_not_ended() {
    let files = Files::new();
    let mut world = World::new();
    world.job_states = vec![("RUNNING", "Running")];
    let fake = Fake::start(world);
    submitted_train(&files, &fake);
    let states = files.root.path().join("states");
    let text = submit::retry(&fake.client(), &states, None, quiet(&mut |_| Ok(true)))
        .unwrap_err()
        .to_string();
    assert!(text.contains("has not ended"), "{text}");
    assert_eq!(fake.count("POST", "/retry"), 0);
}

#[test]
fn retry_finishes_a_prepared_attempt_rather_than_starting_another() {
    let files = Files::new();
    let fake = Fake::start(ended());
    submitted_train(&files, &fake);
    {
        let mut world = fake.world.lock().unwrap();
        world.status = "PREPARED";
        world.next_action = "EXECUTE";
    }
    let states = files.root.path().join("states");
    let value = submit::retry(&fake.client(), &states, None, quiet(&mut |_| Ok(true))).unwrap();
    assert_eq!(value["status"], "VERIFIED");
    assert_eq!(fake.count("POST", "/retry"), 0);
    assert_eq!(fake.count("POST", "/execute"), 2);
}

#[test]
fn repeating_submit_keeps_a_retry_even_after_another_run_became_the_latest() {
    let files = Files::new();
    let fake = Fake::start(ended());
    submitted_train(&files, &fake);
    let states = files.root.path().join("states");
    submit::retry(&fake.client(), &states, None, quiet(&mut |_| Ok(true))).unwrap();
    let retried = submit::latest(&states).unwrap();
    assert!(retried.submission_id.is_some());
    // Another Run is submitted from this machine.
    std::fs::write(
        states.join("latest.json"),
        r#"{"project":"demo","run_id":"other","submission_id":"action-other","unsettled":false}"#,
    )
    .unwrap();
    fake.world.lock().unwrap().preparation_submission = Some(ID);
    submitted_train(&files, &fake);
    assert_eq!(
        submit::latest(&states).unwrap(),
        retried,
        "the newer attempt is kept"
    );
    let named = submit::run_directory(&states, None, &retried.run_id).unwrap();
    assert_eq!(submit::latest(&named).unwrap(), retried);
}

#[test]
fn finding_a_run_does_not_forget_that_the_outcome_of_a_send_is_unknown() {
    let files = Files::new();
    let fake = Fake::start(ended());
    submitted_train(&files, &fake);
    let states = files.root.path().join("states");
    let lookup = |newest: &str| {
        let path = "/api/experiments/demo/train/submissions".to_owned();
        let page =
            json!({"project":"demo","run_id":"train","submissions":[{"submission_id":newest}]});
        fake.world.lock().unwrap().pages.insert(path, (200, page));
        submit::sync_run_directory(&fake.client(), &states, None, Some("demo"), "train").unwrap()
    };
    let forget_outcome = || {
        unsettle(&files);
        let own = states.join("runs/demo/train/latest.json");
        std::fs::copy(states.join("latest.json"), own).unwrap();
    };
    forget_outcome();
    let retry = || {
        let found = lookup(ID);
        submit::retry(&fake.client(), &found, None, quiet(&mut |_| Ok(true))).unwrap()
    };
    assert_eq!(retry()["already_submitted"], true);
    assert_eq!(fake.count("POST", "/retry"), 0);
    assert_eq!(retry()["submission_id"], SECOND);
    assert_eq!(fake.count("POST", "/execute"), 2);
    // A newer Submission is not the one whose outcome was unknown.
    forget_outcome();
    let newer = submit::latest(&lookup("action-00000000000000aa")).unwrap();
    assert!(!newer.unsettled);
}

#[test]
fn a_dispatch_that_the_server_accepted_leaves_nothing_to_find_out() {
    let files = Files::new();
    let mut world = ended();
    world.cloud = false;
    world.delivers_first = true;
    let fake = Fake::start(world);
    submitted_train(&files, &fake);
    let states = files.root.path().join("states");
    assert!(!submit::latest(&states).unwrap().unsettled);
    {
        let mut world = fake.world.lock().unwrap();
        world.delivers_first = false;
        world.status = "VERIFIED";
        world.next_action = "NONE";
    }
    submit::retry(&fake.client(), &states, None, quiet(&mut |_| Ok(true))).unwrap();
    assert_eq!(fake.count("POST", "/retry"), 1);
}
