//! Resources, spend and build or job states.
use super::*;

#[test]
fn resources_follow_the_gpus_and_stay_within_the_executor() {
    let mut one = spec();
    assert_eq!(resources(&one, "pai", &json!({})).unwrap(), (1, 8, 32));
    assert_eq!(
        resources(&one, "pai", &json!({"cpus":4,"memory_gb":8})).unwrap(),
        (1, 4, 8)
    );
    one.gpus = 0;
    assert_eq!(resources(&one, "pai", &json!({})).unwrap(), (0, 2, 4));
    one.gpus = 2;
    assert!(resources(&one, "pai", &json!({"gpus":1})).is_err());
    one.gpus = 1;
    one.cpus = Some(9);
    assert!(resources(&one, "pai", &json!({"cpus":8})).is_err());
    one.cpus = None;
    one.memory_gb = Some(9);
    assert!(resources(&one, "pai", &json!({"memory_gb":8})).is_err());
    one.memory_gb = None;
    assert!(resources(&one, "pai", &json!({"walltime_seconds":599})).is_err());
}

pub(super) fn shape(id: &str, gpus: u32, cpus: u32, memory_gb: u32) -> Value {
    json!({"executor_id":id,"enabled":true,"run_creation":true,
            "limits":{"gpus":gpus,"cpus":cpus,"memory_gb":memory_gb,"fixed_resources":true}})
}

#[test]
fn a_fixed_shape_runs_whole_and_the_request_only_has_to_fit() {
    let limits = shape("x", 2, 28, 396)["limits"].clone();
    let mut one = spec();
    assert_eq!(resources(&one, "x", &limits).unwrap(), (2, 28, 396));
    one.cpus = Some(20);
    one.memory_gb = Some(300);
    assert_eq!(resources(&one, "x", &limits).unwrap(), (2, 28, 396));
    one.cpus = Some(29);
    assert!(resources(&one, "x", &limits).is_err());
    one.cpus = None;
    one.memory_gb = Some(397);
    assert!(resources(&one, "x", &limits).is_err());
    one.memory_gb = None;
    one.gpus = 3;
    assert!(resources(&one, "x", &limits).is_err());
    one.gpus = 0;
    assert!(resources(&one, "x", &limits).is_err());
    let mut planned_shape = spec();
    planned_shape.executor = "x".into();
    let plan = plan(
        &planned_shape,
        &"a".repeat(64),
        &format!("FROM {PINNED}\n"),
        &shape("x", 2, 28, 396),
        "source",
    )
    .unwrap();
    assert_eq!((plan.gpus, plan.cpus, plan.memory_gb), (2, 28, 396));
    assert_eq!(plan.max_gpu_hours, 0.34, "the spend covers the whole shape");
}

#[test]
fn a_family_takes_the_smallest_shape_that_holds_the_request() {
    let rows = [
        shape("sc-8gpu-a", 8, 64, 1024),
        shape("sc-2gpu-a", 2, 44, 460),
        shape("sc-2gpu-b", 2, 28, 396),
        shape("sc-1gpu-a", 1, 22, 230),
        shape("sc-1gpu-b", 1, 14, 198),
    ];
    let chosen = |gpus, cpus, memory_gb| {
        let mut request = spec();
        request.executor = "sc".into();
        request.gpus = gpus;
        request.cpus = cpus;
        request.memory_gb = memory_gb;
        choose(&request, &rows)
            .ok()
            .map(|row| row["executor_id"].as_str().unwrap().to_owned())
    };
    assert_eq!(chosen(1, None, None).as_deref(), Some("sc-1gpu-b"));
    assert_eq!(chosen(1, Some(20), None).as_deref(), Some("sc-1gpu-a"));
    assert_eq!(chosen(1, None, Some(300)).as_deref(), Some("sc-2gpu-b"));
    assert_eq!(chosen(3, None, None).as_deref(), Some("sc-8gpu-a"));
    assert_eq!(chosen(9, None, None), None);
    assert_eq!(chosen(1, Some(65), None), None);
}

#[test]
fn a_family_is_only_fixed_shapes_that_accept_runs_and_an_exact_name_wins() {
    let mut closed = shape("sc-a", 1, 8, 32);
    closed["run_creation"] = json!(false);
    let plain =
        json!({"executor_id":"sc-b","enabled":true,"run_creation":true,"limits":{"gpus":1}});
    let mut request = spec();
    request.executor = "sc".into();
    assert!(choose(&request, &[closed, plain]).is_err());
    let rows = [shape("sc-a", 1, 8, 32), shape("sc", 8, 8, 8)];
    assert_eq!(choose(&request, &rows).unwrap()["executor_id"], "sc");
}

#[test]
fn the_question_counts_the_gpu_hours_itself() {
    let mut noted = spec();
    noted.max_gpu_hours = Some(0.01);
    let plan = planned(&noted);
    assert_eq!(plan.max_gpu_hours, 0.01);
    assert!(summary(&noted, &plan, 1, "built").contains("up to 0.17 GPU hours"));
}

#[test]
fn spend_is_rounded_up_so_the_budget_covers_the_time() {
    assert_eq!(planned(&spec()).max_gpu_hours, 0.17);
    let mut zero = spec();
    zero.gpus = 0;
    assert_eq!(planned(&zero).max_gpu_hours, 0.0);
    let mut slug_only = spec();
    slug_only.run_id = Some("bad name".into());
    assert!(
        plan(
            &slug_only,
            &"a".repeat(64),
            &format!("FROM {PINNED}\n"),
            &json!({"executor_id":"pai-h200","limits":{}}),
            "source"
        )
        .is_err()
    );
    assert_eq!(slug("--My project!"), "Myproject");
    assert_eq!(slug("..."), "run");
}

#[test]
fn only_failures_that_waiting_cannot_fix_stop_the_wait() {
    assert!(stopped_now(&json!({"runtime":{"status":"EXECUTING"}})).is_none());
    assert!(stopped_now(&json!({"runtime":{"status":"PREPARED"}})).is_none());
    assert!(
        stopped_now(
            &json!({"runtime":{"status":"EXECUTING","build_error":{"code":"BUILD_EXECUTING"}}})
        )
        .is_none()
    );
    for view in [
        json!({"runtime":{"status":"PREPARED","build_error":{"code":"BAD"}}}),
        json!({"runtime":{"status":"RECONCILE_REQUIRED","build_error":{"code":"BAD"}}}),
        json!({"error_code":"SCRIPT_FAILED"}),
        json!({"data":{"new_request_allowed":true}}),
    ] {
        assert!(stopped_now(&view).is_some(), "{view}");
    }
}

#[test]
fn what_the_server_may_still_do_after_this_command_is_said() {
    let copy = |armed: bool| {
        stopped_now(&json!({"run_id":"training","auto_submit":armed,
            "data":{"new_request_allowed":true}}))
        .unwrap()
    };
    let delivery = |reason: &str| {
        failure(
            &json!({"status":"PREPARED","run_id":"training","preparation_id":"setup.x",
            "delivery_failure":reason}),
        )
        .unwrap()
    };
    let stop = "`ml-exp cancel training` stops that";
    assert!(copy(true).contains(stop));
    assert!(!copy(false).contains(stop));
    assert!(delivery("CONNECTION_FAILED").contains(stop));
    assert!(!delivery("AUTHENTICATION_FAILED").contains(stop));
}

#[test]
fn only_new_log_lines_are_shown() {
    let lines = |text: &[&str]| -> Vec<String> { text.iter().map(|s| s.to_string()).collect() };
    let shown = lines(&["a", "b", "c"]);
    assert!(new_lines(&shown, &lines(&["a", "b", "c"])).is_empty());
    assert_eq!(new_lines(&shown, &lines(&["b", "c", "d"])), lines(&["d"]));
    assert_eq!(new_lines(&shown, &lines(&["x", "y"])), lines(&["x", "y"]));
    assert_eq!(new_lines(&[], &lines(&["a"])), lines(&["a"]));
    assert!(new_lines(&shown, &[]).is_empty());
    let repeated = lines(&["a", "a"]);
    assert_eq!(
        new_lines(&repeated, &lines(&["a", "a", "a"])),
        lines(&["a"])
    );
}

#[test]
fn the_job_line_uses_the_backends_own_words() {
    let job = |state: &str, own: &str, queue: Value| {
        json!({"cloud_observation":{"observation":
                {"state":state,"provider_state":own,"queue":queue}}})
    };
    assert_eq!(
        describe(&job("QUEUED", "EnvPreparing", Value::Null)).unwrap(),
        "[job] QUEUED (EnvPreparing)"
    );
    assert_eq!(
        describe(&job("RUNNING", "Running", Value::Null)).unwrap(),
        "[job] RUNNING"
    );
    assert_eq!(
        describe(&job("QUEUED", "Queuing", json!({"reason":"no quota"}))).unwrap(),
        "[job] QUEUED (Queuing): no quota"
    );
    let slurm = json!({"execution":{"result":{"observation":{"status":{"state":"RUNNING"}}}}});
    assert_eq!(job_state(&slurm), Some("RUNNING"));
    assert_eq!(describe(&slurm).unwrap(), "[job] RUNNING");
    assert!(describe(&json!({})).is_none());
}

#[test]
fn only_a_prepared_submission_can_be_sent_and_only_a_sent_one_may_have_a_job() {
    assert!(unsent(&json!("PREPARED")));
    assert!(!may_exist(&json!("PREPARED")));
    assert!(!unsent(&json!("BLOCKED")));
    assert!(!may_exist(&json!("BLOCKED")));
    for status in ["EXECUTING", "RECONCILE_REQUIRED", "VERIFIED"] {
        assert!(!unsent(&json!(status)));
        assert!(may_exist(&json!(status)));
    }
    assert!(may_exist(&Value::Null), "unknown is treated as maybe sent");
}

#[test]
fn only_a_finished_job_is_over() {
    let job = |state: &str, own: &str| json!({"cloud_observation":{"observation":{"state":state,"provider_state":own}}});
    assert!(over(&job("FAILED", "Failed")));
    assert!(over(&job("CANCELLED", "STOPPED")));
    assert!(!over(&job("RUNNING", "Running")));
}

#[test]
fn what_the_builder_refuses_is_refused_before_anything_is_confirmed() {
    for text in [
        format!("# syntax=docker/dockerfile:1\nFROM {PINNED}\n"),
        format!("# escape = `\nFROM {PINNED}\n"),
        format!("FROM --platform=linux/arm64 {PINNED}\n"),
        format!("FROM {PINNED} foo\n"),
        format!("FROM {PINNED} AS\n"),
    ] {
        assert!(base_image(&text).is_err(), "{text}");
    }
    for text in [
        format!("# a comment\nFROM \"{PINNED}\"\n"),
        format!("FROM \\\n  # note\n  {PINNED}\n"),
    ] {
        assert_eq!(base_image(&text).unwrap(), PINNED, "{text}");
    }
}

#[test]
fn an_unconfirmed_send_says_so_and_a_failed_job_is_named() {
    let reported = report(&json!({"status":"RECONCILE_REQUIRED","run_id":"r","next":[]}));
    assert!(reported.contains("not confirmed"), "{reported}");
    let reported = report(&json!({"status":"VERIFIED","run_id":"r","next":[]}));
    assert!(reported.starts_with("Submitted"), "{reported}");
    assert_eq!(
        failure(&json!({"status":"VERIFIED","job_state":"FAILED","job_over":true})).as_deref(),
        Some("the job ended FAILED")
    );
    assert!(
        failure(&json!({"status":"VERIFIED","job_state":"SUCCEEDED","job_over":true})).is_none()
    );
    assert!(failure(&json!({"status":"VERIFIED","job_state":"RUNNING"})).is_none());
    assert!(
        failure(&json!({"status":"VERIFIED","job_state":"CANCELLED"})).is_none(),
        "may still run"
    );
    assert!(failure(&json!({"status":"RECONCILE_REQUIRED"})).is_some());
    assert!(failure(&json!({"status":"VERIFIED","watching_stopped":true})).is_some());
}

pub(super) fn stopped_now(view: &Value) -> Option<String> {
    stopped(view, false)
}

#[test]
fn an_earlier_run_can_still_be_named() {
    let root = tempfile::tempdir().unwrap();
    let record = |project: &str, run: &str| Latest {
        project: project.into(),
        run_id: run.into(),
        submission_id: Some(format!("action-{run}")),
        unsettled: false,
    };
    remember(root.path(), &record("demo", "first"));
    remember(root.path(), &record("demo", "second"));
    remember(root.path(), &record("other", "second"));
    assert_eq!(latest(root.path()).unwrap().project, "other");
    assert_eq!(
        crate::submit::remembered_project(root.path(), "first")
            .unwrap()
            .as_deref(),
        Some("demo")
    );
    assert!(crate::submit::remembered_project(root.path(), "second").is_err());
    assert_eq!(
        crate::submit::remembered_project(root.path(), "absent").unwrap(),
        None
    );
    let first = run_directory(root.path(), None, "first").unwrap();
    assert_eq!(latest(&first).unwrap().run_id, "first");
    assert!(
        run_directory(root.path(), None, "second").is_err(),
        "ambiguous"
    );
    let second = run_directory(root.path(), Some("demo"), "second").unwrap();
    assert_eq!(latest(&second).unwrap().project, "demo");
    assert!(run_directory(root.path(), Some("demo"), "absent").is_err());
    assert!(run_directory(root.path(), Some(".."), "first").is_err());
    // Acting on a named Run makes it the latest, without another copy beneath it.
    let mut newer = record("demo", "first");
    newer.submission_id = Some("action-retry".into());
    remember(&first, &newer);
    assert!(!first.join(RUNS).exists());
    assert_eq!(latest(root.path()).unwrap(), newer);
    assert_eq!(latest(&first).unwrap(), newer);
}

#[test]
fn proof_that_nothing_was_left_ends_the_wait_within_one_command() {
    let view = json!({"project":"demo","runtime":{"status":"PREPARED","retry_safe":true,
            "runtime_id":"runtime.x","build_error":{"code":"BUILD_RECEIPT_MISSING"}}});
    assert!(
        stopped(&view, false).is_some(),
        "the next continue would build again"
    );
}

#[test]
fn only_a_proven_failure_may_build_again() {
    let view = |safe| json!({"runtime":{"retry_safe":safe,"build_error":{"code":"X"}}});
    assert!(may_build_again(&view(true)));
    assert!(!may_build_again(&view(false)));
    assert!(
        !may_build_again(&json!({"runtime":{"retry_safe":true,"build_error":null}})),
        "a fresh Runtime has nothing to recover from"
    );
}

#[test]
fn a_failure_with_no_reason_shows_its_error_class() {
    let view = json!({"runtime":{"status":"RECONCILE_REQUIRED","runtime_id":"runtime.x",
            "build_error":{"code":"BUILD_REQUEST_FAILED","details":{"error_class":"KeyError"}}}});
    let text = stopped_now(&view).unwrap();
    assert!(text.contains("BUILD_REQUEST_FAILED (KeyError)"), "{text}");
}

#[test]
fn a_missing_receipt_waits_until_the_builder_says_it_is_idle() {
    for code in ["BUILD_RECEIPT_MISSING", "NATIVE_BUILD_RPC_UNCERTAIN"] {
        let view = json!({"project":"demo","runtime":{"status":"RECONCILE_REQUIRED",
                "runtime_id":"runtime.x","build_error":{"code":code}}});
        assert!(
            stopped(&view, false).is_none(),
            "the build may still be running"
        );
        let text = stopped(&view, true).unwrap();
        assert!(
            text.contains("unresolved") && !text.contains("failed"),
            "{text}"
        );
        assert!(text.contains("--project demo"), "{text}");
    }
}

#[test]
fn an_uncertain_cause_waits_too_even_beside_a_later_missing_receipt() {
    let view = json!({"runtime":{"status":"RECONCILE_REQUIRED","runtime_id":"runtime.x",
            "build_error":{"code":"BUILD_RECEIPT_MISSING",
                "build_failure":{"code":"NATIVE_BUILD_RPC_UNCERTAIN"}}}});
    assert!(
        stopped(&view, false).is_none(),
        "the build may still be running"
    );
    assert!(stopped(&view, true).unwrap().contains("unresolved"));
}

#[test]
fn a_saved_preparation_shows_what_was_frozen_not_what_today_would_choose() {
    let identity = identify(
        &spec(),
        &"a".repeat(64),
        &format!("FROM {PINNED}\n"),
        "source",
    )
    .unwrap();
    let view = json!({"frozen":{"executor":"sc-2gpu","gpus":2,"cpus":28,"memory_gb":396,"max_gpu_hours":0.34}});
    let plan = frozen(identity, &view).unwrap();
    assert_eq!(plan.executor, "sc-2gpu");
    assert_eq!((plan.gpus, plan.cpus, plan.memory_gb), (2, 28, 396));
    assert_eq!(plan.max_gpu_hours, 0.34);
    let identity = identify(
        &spec(),
        &"a".repeat(64),
        &format!("FROM {PINNED}\n"),
        "source",
    )
    .unwrap();
    assert!(
        frozen(identity, &json!({})).is_err(),
        "unknown is refused, not guessed"
    );
}

#[test]
fn a_build_that_failed_stops_the_wait_with_its_original_cause() {
    let view = json!({"runtime":{"status":"RECONCILE_REQUIRED","runtime_id":"runtime.x",
            "build_error":{"code":"BUILD_RECEIPT_MISSING",
                "build_failure":{"code":"BAD_DOCKERFILE","details":{"reason":"no_digest"}}}}});
    let text = stopped_now(&view).unwrap();
    assert!(
        text.contains("BAD_DOCKERFILE") && text.contains("no_digest"),
        "{text}"
    );
}
