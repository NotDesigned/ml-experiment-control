//! Terminal evidence of an owned job.
use super::*;

#[test]
fn immediate_cancel_success_requires_terminal_observation_and_stores_it() {
    let body = format!(
        "{CANCEL}; printf '12345|train--attempt-001|ml-exp-{}|h100|CANCELLED|0:02|0:15\\n' > \"$EVIDENCE\"",
        "a".repeat(32)
    );
    let (root, helper) = job_fixture(&body);
    evidence(root.path(), "RUNNING", &"a".repeat(32));
    let cancel = job_request(true);
    let result = handle(&helper, &cancel);
    assert!(
        matches!(&result.outcome,ReplyOutcome::JobObserved {observation} if observation.status.state==ml_exp_core::state::RunState::Cancelled)
    );
    assert_eq!(handle(&helper, &cancel).outcome, result.outcome);
    assert_eq!(
        fs::read_to_string(root.path().join("cancel-calls")).unwrap(),
        "call\n"
    );
}

#[test]
fn terminal_submit_line_requires_one_exact_owned_row_and_never_authorizes_cancel() {
    let (root, helper) = job_fixture_configured(CANCEL, |root, cfg| {
        fs::write(
            root.join("sacct"),
            r#"#!/bin/sh
case "$7" in
  *,SubmitLine%4096) cat "$EXTENDED" ;;
  *) cat "$EVIDENCE" ;;
esac
"#,
        )
        .unwrap();
        cfg.environment.insert(
            "EXTENDED".into(),
            root.join("extended").display().to_string(),
        );
    });
    let base = "12345|train--attempt-001||h100|TIMEOUT|08:00:10|0:0";
    fs::write(root.path().join("evidence"), base).unwrap();
    fs::write(root.path().join("queue"), "").unwrap();
    let extended = root.path().join("extended");
    let marker = format!("ml-exp-{}", "a".repeat(32));
    let line = format!(
        "{base}|{} --parsable --job-name=train--attempt-001 --comment={marker}",
        root.path().join("sbatch").display()
    );
    for bad in [
        line.replace("12345|", "12346|"),
        line.replace("train--", "other--"),
        line.replace("h100", "h200"),
        line.replace("TIMEOUT", "RUNNING"),
        line.replace("||", "|foreign|"),
        line.replace(&marker, "ml-exp-other"),
        format!("{line} --wrap=x"),
        format!("{line}\n{line}"),
    ] {
        fs::write(&extended, bad).unwrap();
        assert!(matches!(
            handle(&helper, &job_request(false)).outcome,
            ReplyOutcome::Unknown { .. }
        ));
    }
    fs::write(&extended, &line).unwrap();
    assert!(matches!(
        handle(&helper, &job_request(true)).outcome,
        ReplyOutcome::Unknown { .. }
    ));
    let reply = handle(&helper, &job_request(false));
    assert!(!serde_json::to_string(&reply).unwrap().contains(&marker));
    assert!(
        matches!(reply.outcome, ReplyOutcome::JobObserved {observation}
        if observation.status.state == ml_exp_core::state::RunState::Failed && observation.status.raw_state == "TIMEOUT"
        && observation.status.observation_source == Some(ml_exp_core::slurm::StatusSource::Sacct))
    );
    assert!(!root.path().join("cancel-calls").exists());
    assert_eq!(calls(root.path()), 1);
}

#[test]
fn commentless_accounting_uses_owned_queue_then_controller_for_cancel_confirmation() {
    let controller = |state| {
        format!(
            "JobId=12345 JobName=train--attempt-001 Comment=ml-exp-{} Partition=h100 JobState={state} RunTime=00:00:01 ExitCode=0:15 Reason=None",
            "a".repeat(32)
        )
    };
    let cancel = format!(
        "{CANCEL}; printf '%s' '{}' > \"$CONTROL\"",
        controller("CANCELLED")
    );
    let (root, helper) = job_fixture_configured(&cancel, |root, cfg| {
        let program = root.join("scontrol");
        fs::write(&program, "#!/bin/sh\n[ \"$#\" -eq 4 ] && [ \"$1\" = show ] && [ \"$2\" = job ] && [ \"$3\" = 12345 ] && [ \"$4\" = --oneliner ] || exit 99\ncat \"$CONTROL\"\n").unwrap();
        fs::set_permissions(&program, fs::Permissions::from_mode(0o700)).unwrap();
        cfg.scheduler.as_mut().unwrap().scontrol_program = Some(program);
        cfg.environment.insert(
            "CONTROL".into(),
            root.join("controller").display().to_string(),
        );
    });
    fs::write(
        root.path().join("evidence"),
        "12345|train--attempt-001||h100|PENDING|00:00|0:0\n",
    )
    .unwrap();
    fs::write(
        root.path().join("queue"),
        format!(
            "12345|train--attempt-001|ml-exp-{}|h100|PENDING|0:00|0:0|Priority\n",
            "a".repeat(32)
        ),
    )
    .unwrap();
    let ReplyOutcome::JobObserved { observation } = handle(&helper, &job_request(false)).outcome
    else {
        panic!("missing exact queue proof");
    };
    assert_eq!(observation.status.reason.as_deref(), Some("Priority"));
    assert_eq!(
        observation.status.observation_source,
        Some(ml_exp_core::slurm::StatusSource::Squeue)
    );
    fs::write(root.path().join("queue"), "").unwrap();
    for bad in [
        controller("RUNNING").replace(&"a".repeat(32), &"b".repeat(32)),
        controller("RUNNING").replace("12345", "54321"),
        "".into(),
    ] {
        fs::write(root.path().join("controller"), bad).unwrap();
        assert!(matches!(
            handle(&helper, &job_request(true)).outcome,
            ReplyOutcome::Unknown { .. }
        ));
        assert!(!root.path().join("cancel-calls").exists());
    }
    fs::write(root.path().join("controller"), controller("RUNNING")).unwrap();
    let result = handle(&helper, &job_request(true));
    assert!(
        matches!(&result.outcome, ReplyOutcome::JobObserved { observation } if observation.status.state==ml_exp_core::state::RunState::Cancelled && observation.status.observation_source==Some(ml_exp_core::slurm::StatusSource::Scontrol))
    );
    assert_eq!(handle(&helper, &job_request(true)).outcome, result.outcome);
    assert_eq!(
        fs::read_to_string(root.path().join("cancel-calls")).unwrap(),
        "call\n"
    );
}
