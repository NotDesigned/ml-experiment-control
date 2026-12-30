use super::*;

mod choices;
mod environment;
mod settings;
mod states;
use states::shape;

const PINNED: &str = "docker.io/library/python@sha256:0000000000000000000000000000000000000000000000000000000000000000";
#[test]
fn evaluator_alias_resolves_once_and_rejects_over_budget_resources() {
    let id = format!("runtime.{}", "a".repeat(64));
    let catalog = json!({"executors":[{"executor_id":"pai-h200","kind":"pai"},{"executor_id":"polaris","kind":"slurm","limits":{"gpus":1},"capabilities":{"prebuilt_runtimes":[{"name":"host","runtime_id":id,"image":"host"}]}}]});
    let mut config = json!({"label":"quick","command":["eval"],"executor":"polaris","runtime":"host","every_steps":2000,"max_jobs":3,"walltime_seconds":900,"gpus":1,"cpus":4,"memory_gb":16});
    let make = |cfg: &Value| periodic_plan(&spec(), cfg.as_object().unwrap(), &catalog);
    assert_eq!(make(&config).unwrap().runtime_id, Some(id));
    config["gpus"] = json!(2);
    assert!(make(&config).is_err());
    config["gpus"] = json!(0);
    assert!(make(&config).is_err());
}

fn spec() -> Spec {
    Spec {
        project: "demo".into(),
        executor: "pai-h200".into(),
        directory: "source".into(),
        dockerfile: "Dockerfile".into(),
        command: vec!["python3".into(), "train.py".into()],
        gpus: 1,
        cpus: None,
        memory_gb: None,
        walltime_seconds: 600,
        seed: 0,
        ..Spec::default()
    }
}
fn planned(spec: &Spec) -> Plan {
    plan(
        spec,
        &"a".repeat(64),
        &format!("FROM {PINNED}\n"),
        &json!({"executor_id":spec.executor,"limits":{}}),
        "source",
    )
    .unwrap()
}
fn row(executor: &str, kind: &str) -> Value {
    json!({"executor_id":executor,"kind":kind,"limits":{}})
}
fn on(spec: &Spec, executor: &Value) -> Result<Plan, Error> {
    plan(
        spec,
        &"a".repeat(64),
        &format!("FROM {PINNED}\n"),
        executor,
        "source",
    )
}
fn frozen_run(spec: &Spec, plan: &Plan) -> Map<String, Value> {
    let source = format!("source.{}", "b".repeat(64));
    request(spec, plan, &source, None).unwrap().run
}
fn choosing(allocation: &str) -> Spec {
    let mut chosen = spec();
    chosen
        .extra
        .insert("scheduling".into(), json!({"allocation": allocation}));
    chosen
}
/// Computed separately from the array `identify` hashes, as it stood before this
/// option existed. A repeat of an old command must still find its old job.
#[test]
fn with_no_choice_the_identity_is_the_one_saved_jobs_have() {
    let plan = on(&spec(), &row("pai-h200", "pai-dlc")).unwrap();
    assert_eq!(plan.request_id, "d15e3a7b64b5196d01b80a6cb8d74587");
    assert_eq!(plan.run_id, "source-d15e3a7b");
}
#[test]
fn the_preemption_note_appears_only_where_a_preemption_is_possible() {
    let note = |allocation, provider: Value| idle_note(allocation, &provider);
    let failed = |used: Value| json!({"provider_state":"Failed","used_idle":used});
    assert!(
        note(None, failed(json!(true)))
            .unwrap()
            .contains("ran on idle")
    );
    assert_eq!(note(Some("allow_idle"), failed(json!(false))), None);
    assert!(
        note(Some("allow_idle"), failed(Value::Null))
            .unwrap()
            .contains("could use")
    );
    assert_eq!(note(Some("guaranteed"), failed(Value::Null)), None);
    assert_eq!(note(None, failed(Value::Null)), None);
    let stopped = json!({"provider_state":"Stopped","used_idle":true});
    assert_eq!(note(Some("allow_idle"), stopped), None);
}

#[test]
fn a_new_pai_job_with_gpus_freezes_the_default_and_the_question_says_it_may_be_preempted() {
    let spec = spec();
    let plan = on(&spec, &row("pai-h200", "pai-dlc")).unwrap();
    assert_eq!(plan.allocation.as_deref(), Some("allow_idle"));
    assert_eq!(
        frozen_run(&spec, &plan)["scheduling"],
        json!({"allocation":"allow_idle"})
    );
    let question = summary(&spec, &plan, 1, "built");
    assert!(question.contains("allocation allow_idle"), "{question}");
    assert!(question.contains("MAY BE PREEMPTED"), "{question}");
}
#[test]
fn each_allocation_is_its_own_identity_and_the_flag_is_the_file_spelling() {
    let from_flag = |allocation: &str| {
        spec_of(
            Options {
                project: Some("demo".into()),
                executor: Some("pai-h200".into()),
                directory: "source".into(),
                command: vec!["python3".into(), "train.py".into()],
                gpus: Some(1),
                walltime_seconds: Some(600),
                allocation: Some(allocation.into()),
                ..Options::default()
            },
            None,
        )
        .unwrap()
    };
    let pai = row("pai-h200", "pai-dlc");
    let none = on(&spec(), &pai).unwrap();
    let mut ids = vec![none.request_id];
    for name in ["guaranteed", "allow_idle", "idle_only"] {
        let plan = on(&from_flag(name), &pai).unwrap();
        assert_eq!(plan.allocation.as_deref(), Some(name));
        assert_ne!(plan.run_id, none.run_id, "{name}");
        let file = on(&choosing(name), &pai).unwrap();
        assert_eq!(file.request_id, plan.request_id, "{name}");
        ids.push(plan.request_id);
    }
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 4);
    // The flag wins over the file, and keeps what else the file said.
    let file = br#"{"run":{"scheduling":{"allocation":"idle_only","priority":7}}}"#;
    let merged = spec_of(
        Options {
            project: Some("demo".into()),
            executor: Some("pai-h200".into()),
            command: vec!["x".into()],
            gpus: Some(1),
            walltime_seconds: Some(600),
            allocation: Some("guaranteed".into()),
            ..Options::default()
        },
        Some(file),
    )
    .unwrap();
    assert_eq!(
        merged.extra["scheduling"],
        json!({"allocation":"guaranteed","priority":7})
    );
}
#[test]
fn a_guaranteed_choice_says_so_and_a_priority_alone_gets_the_default() {
    let chosen = choosing("guaranteed");
    let plan = on(&chosen, &row("pai-h200", "pai-dlc")).unwrap();
    let question = summary(&chosen, &plan, 1, "built");
    assert!(question.contains("allocation guaranteed"), "{question}");
    assert!(!question.contains("PREEMPTED"), "{question}");
    assert_eq!(
        frozen_run(&chosen, &plan)["scheduling"]["allocation"],
        "guaranteed"
    );

    let mut priority = spec();
    priority
        .extra
        .insert("scheduling".into(), json!({"priority":7}));
    let plan = on(&priority, &row("pai-h200", "pai-dlc")).unwrap();
    assert_eq!(
        frozen_run(&priority, &plan)["scheduling"],
        json!({"allocation":"allow_idle","priority":7})
    );
}
#[test]
fn a_pai_job_with_no_gpus_stays_as_it_was() {
    let mut cpu = spec();
    cpu.gpus = 0;
    let plan = on(&cpu, &row("pai-native-cpu", "pai-dlc")).unwrap();
    assert_eq!(plan.allocation.as_deref(), Some("guaranteed"));
    assert!(!frozen_run(&cpu, &plan).contains_key("scheduling"));
}
#[test]
fn slurm_is_asked_nothing_new() {
    let spec = spec();
    let plan = on(&spec, &row("slurm-h100", "slurm")).unwrap();
    assert_eq!(plan.allocation, None);
    assert!(!frozen_run(&spec, &plan).contains_key("scheduling"));
    assert!(!summary(&spec, &plan, 1, "built").contains("allocation"));
    // Both CLI `--allocation` and `ml-exp.toml` `allocation` are gracefully ignored on Slurm.
    let cli_alloc = choosing("guaranteed");
    let plan_cli = on(&cli_alloc, &row("slurm-h100", "slurm")).unwrap();
    assert_eq!(plan_cli.allocation, None);
    assert!(!frozen_run(&cli_alloc, &plan_cli).contains_key("scheduling"));

    let mut from_cfg = choosing("auto");
    from_cfg.allocation_from_config = true;
    let plan_cfg = on(&from_cfg, &row("slurm-h100", "slurm")).unwrap();
    assert_eq!(plan_cfg.allocation, None);
    assert!(!frozen_run(&from_cfg, &plan_cfg).contains_key("scheduling"));

    // Non-allocation PAI scheduling fields (e.g. priority) are still refused on Slurm.
    let mut with_prio = spec;
    with_prio
        .extra
        .insert("scheduling".into(), json!({"priority": 7}));
    assert!(matches!(
        on(&with_prio, &row("slurm-h100", "slurm")),
        Err(Error::Submit(_))
    ));
}
#[test]
fn preparation_cancel_is_bound_to_one_unsubmitted_run() {
    let id = format!("preparation-{}", "1".repeat(32));
    let view = json!({"project":"demo","run_id":"training","preparation_id":id,"status":"PREPARING",
            "submission":null,"scheduler_submitted":false,"attempt_id":null});
    assert_eq!(
        cancellable_preparation(&view, "demo", "training").unwrap(),
        id
    );
    for (key, value) in [
        ("project", json!("other")),
        ("run_id", json!("other")),
        ("preparation_id", json!("../other")),
        ("submission", json!({})),
        ("attempt_id", json!("attempt-001")),
        ("scheduler_submitted", json!(true)),
        ("status", json!("ABANDONED")),
    ] {
        let mut changed = view.clone();
        changed[key] = value;
        assert!(cancellable_preparation(&changed, "demo", "training").is_err());
    }
}

#[test]
fn a_saved_preparation_is_shown_as_it_was_frozen() {
    let identity = identify(
        &spec(),
        &"a".repeat(64),
        &format!("FROM {PINNED}\n"),
        "source",
    )
    .unwrap();
    let view = json!({"frozen":{"executor":"pai-h200","gpus":1,"cpus":8,"memory_gb":32,
            "max_gpu_hours":1.0,"allocation":"guaranteed"}});
    let plan = frozen(identity, &view).unwrap();
    assert_eq!(plan.allocation.as_deref(), Some("guaranteed"));
    // An older server does not say.
    let identity = identify(
        &spec(),
        &"a".repeat(64),
        &format!("FROM {PINNED}\n"),
        "source",
    )
    .unwrap();
    let view = json!({"frozen":{"executor":"pai-h200","gpus":1,"cpus":8,"memory_gb":32,
            "max_gpu_hours":1.0}});
    assert_eq!(frozen(identity, &view).unwrap().allocation, None);
}
#[test]
fn backfill_guidance_requires_a_positive_scheduler_probe() {
    let mut executor = json!({"kind":"slurm","limits":{"walltime_seconds":259200}});
    assert!(backfill_hint(12000, &executor).is_none());
    executor["capabilities"] = json!({"backfill":{"scheduler_type":"sched/backfill"}});
    let hint = backfill_hint(12000, &executor).unwrap();
    assert!(hint.contains("03:20:00") && hint.contains("--time") && !hint.contains("maximum"));
    assert!(
        backfill_hint(259200, &executor)
            .unwrap()
            .contains("72:00:00 (executor maximum)")
    );
    executor["kind"] = json!("pai");
    assert!(backfill_hint(12000, &executor).is_none());
}

#[test]
fn interrupted_submission_progress_identifies_the_pending_run() {
    let mut spec = spec();
    spec.project = "sample-project".into();
    let pending = latest_for(&spec, "trial-07", Some("synthetic-submission"), true);
    let line = archived::submission_progress(&pending);
    assert!(line.starts_with("Requesting submission. Awaiting confirmation."));
    assert!(line.contains("check `ml-exp status sample-project/trial-07` before resubmitting"));
    assert!(!line.contains("synthetic-submission"));
}

#[test]
fn pai_progress_records_confirmation_even_without_the_stdout_report() {
    for allocation in ["guaranteed", "allow_idle"] {
        let mut spec = choosing(allocation);
        spec.project = "sample-project".into();
        spec.gpus = 2;
        let pending = latest_for(&spec, "trial-07", Some("synthetic-submission"), true);
        let mut lines = Vec::new();
        let reply = json!({
            "project": "sample-project", "run_id": "trial-07",
            "submission_id": "synthetic-submission", "attempt_id": "attempt-002",
            "status": "VERIFIED", "execution": {"status": "VERIFIED", "revision": 4}
        });
        let result = archived::send_with_progress(
            &pending,
            Duration::from_secs(60),
            &mut |line| lines.push(line.to_owned()),
            || Ok(reply.clone()),
        )
        .unwrap();
        assert_eq!(result, reply);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with("Requesting submission."));
        assert_eq!(
            lines[1],
            "Submission confirmed for sample-project/trial-07 (attempt-002)."
        );

        for (key, invalid) in [
            ("project", Value::Null),
            ("run_id", Value::Null),
            ("submission_id", Value::Null),
            ("attempt_id", Value::Null),
            ("status", Value::Null),
            ("project", json!("other-project")),
            ("run_id", json!("other-run")),
        ] {
            let mut other = reply.clone();
            other[key] = invalid;
            lines.clear();
            let result = archived::send_with_progress(
                &pending,
                Duration::from_secs(60),
                &mut |line| lines.push(line.to_owned()),
                || Ok(other),
            );
            assert!(matches!(result, Err(Error::SubmissionUnconfirmed { .. })));
            assert!(lines[1].starts_with("Submission not confirmed."));
        }
        lines.clear();
        let result = archived::send_with_progress(
            &pending,
            Duration::from_secs(60),
            &mut |line| lines.push(line.to_owned()),
            || Err(Error::Transport),
        );
        assert!(matches!(result, Err(Error::Transport)));
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("ml-exp status sample-project/trial-07"));
        assert!(lines[1].starts_with("Submission not confirmed."));
        assert!(lines[1].contains("ml-exp status sample-project/trial-07"));
    }
}

#[test]
fn waiting_for_a_reply_preserves_the_transport_error() {
    let mut spec = spec();
    spec.project = "sample-project".into();
    let pending = latest_for(&spec, "trial-07", Some("synthetic-submission"), true);
    let (release, gate) = std::sync::mpsc::channel();
    let mut lines = Vec::new();
    let result = archived::send_with_progress(
        &pending,
        Duration::from_millis(100),
        &mut |line| {
            lines.push(line.to_owned());
            if line.starts_with("Still waiting for submission confirmation") {
                let _ = release.send(());
            }
        },
        move || {
            gate.recv_timeout(Duration::from_secs(5)).unwrap();
            Err(Error::Transport)
        },
    );
    assert!(matches!(result, Err(Error::Transport)));
    assert!(lines[0].starts_with("Requesting submission."));
    assert!(lines[1].starts_with("Still waiting for submission confirmation"));
    assert!(
        lines
            .last()
            .unwrap()
            .starts_with("Submission not confirmed.")
    );
    assert!(
        lines
            .iter()
            .all(|line| line.contains("ml-exp status sample-project/trial-07"))
    );
    assert!(
        !lines
            .iter()
            .any(|line| line.starts_with("Submission confirmed"))
    );
}

#[test]
fn accepted_delivery_is_not_a_scheduler_confirmation() {
    let current = json!({"status":"PREPARED","execution":{"status":"PREPARED"},"ready":false,"next_action":"WAIT","dispatch_phase":"DELIVERING_CODE"});
    let mut result = json!({"status":"PREPARED","project":"demo","run_id":"first"});
    assert!(failure(&result).is_some());
    describe_dispatch(&current, &mut result);
    assert_eq!(result["status"], "SUBMITTING");
    assert_eq!(failure(&result), None);
    assert!(report(&result).contains("ml-exp status demo/first"));
    result["watching_stopped"] = json!(true);
    assert!(failure(&result).is_some());
}

#[test]
fn times_read_as_a_person_writes_them() {
    for (text, seconds) in [
        ("90", 90),
        ("90s", 90),
        ("10m", 600),
        ("2h", 7200),
        ("1d", 86400),
        ("3h30m", 12600),
        ("1d2h3m4s", 93784),
    ] {
        assert_eq!(parse_time(text), Ok(seconds), "{text}");
    }
    for text in [
        "",
        "0",
        "0h0m",
        "m",
        "10x",
        "10µ",
        "-5m",
        "1.5h",
        "3h30",
        "30m3h",
        "1h1h",
        "99999999999999999999d",
        "213503982334601d1d",
    ] {
        assert!(parse_time(text).is_err(), "{text}");
    }
}
#[test]
fn the_command_line_wins_over_the_file_and_the_file_over_the_saved_settings() {
    let file = br#"{"runtime":{"dockerfile":"docker/Dockerfile"},
            "run":{"executor":"from-file","command":["from-file"],
                "resources":{"gpus":2,"cpus":3,"memory_gb":4},"walltime_seconds":60,"seed":7,
                "run_id":"file-run","env":{"A":"file","B":"file"},
                "data":[{"name":"x","asset_id":"asset.x"}],
                "metrics_schema":{"definitions":{}}},
            "approval":{"max_gpu_hours":9.0,"reason":"because"}}"#;
    let merged = spec_of(
        Options {
            project: Some("p".into()),
            gpus: Some(1),
            env: vec![("A".into(), "line".into())],
            ..Options::default()
        },
        Some(file),
    )
    .unwrap();
    assert_eq!(merged.gpus, 1);
    assert_eq!(merged.cpus, Some(3));
    assert_eq!(merged.executor, "from-file");
    assert_eq!(merged.command, ["from-file"]);
    assert_eq!(merged.dockerfile, "docker/Dockerfile");
    assert_eq!(merged.walltime_seconds, 60);
    assert_eq!(merged.seed, 7);
    assert_eq!(merged.run_id.as_deref(), Some("file-run"));
    assert_eq!(merged.env["A"], "line");
    assert_eq!(merged.env["B"], "file");
    assert_eq!(merged.data, [("x".to_owned(), "asset.x".to_owned())]);
    assert!(merged.extra.contains_key("metrics_schema"));
    assert_eq!(merged.max_gpu_hours, Some(9.0));
    assert_eq!(merged.reason.as_deref(), Some("because"));
}
fn spec_of(options: Options, file: Option<&[u8]>) -> Result<Spec, Error> {
    super::spec(options, file, Some("saved-project"), Some("saved-executor"))
}
