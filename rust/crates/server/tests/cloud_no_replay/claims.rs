//! Interrupted claims, retries and renewals.
use super::*;

#[test]
fn absence_after_started_stays_reconcile_only() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        f.provider.world().lose_create_reply = true;
        let service = f.open();
        let (action, _) = f.ready(&service, "train");
        assert_eq!(
            f.execute(&service, &action).unwrap()["status"],
            "RECONCILE_REQUIRED"
        );
        drop(service);
        // Complete, repeated, provider-confirmed absence after a restart grants
        // nothing: the in-flight create cannot be fenced by a list.
        for _ in 0..3 {
            let service = f.open();
            let view = f.reconcile(&service, &action);
            assert_eq!(view["status"], "RECONCILE_REQUIRED");
            assert_eq!(view["next_action"], "RECONCILE");
            assert_eq!(view["cloud_observation"]["retry_safe"], false);
            assert!(view["cloud_observation"]["handle"].is_null());
            assert_eq!(
                f.execute(&service, &action).unwrap_err().code,
                "CLOUD_ACTION_UNAVAILABLE"
            );
            // Preparing again opens no way back to create either.
            let prepared = f.prepare(&service, "train");
            assert_eq!(prepared["reused"], true);
            assert_eq!(prepared["submission_id"], action.as_str());
            assert_eq!(prepared["status"], "RECONCILE_REQUIRED");
            assert_eq!(f.provider.creates(), 1);
        }
    }
}

#[test]
fn a_claim_that_died_before_its_durable_start_never_creates() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let service = f.open();
        let (action, execution) = f.ready(&service, "train");
        drop(service);
        f.die_after_claim(&action, &execution);
        let service = f.open();
        assert_eq!(
            service.get(&action, T_RECONCILE).unwrap()["status"],
            "EXECUTING"
        );
        let view = f.reconcile(&service, &action);
        assert_eq!(view["status"], "RECONCILE_REQUIRED");
        assert_eq!(view["cloud_observation"]["phase"], "PREPARED");
        // The claim is the authority here, even though the outbox never started.
        assert_eq!(
            f.execute(&service, &action).unwrap_err().code,
            "CLOUD_ACTION_UNAVAILABLE"
        );
        assert_eq!(
            f.reconcile(&service, &action)["status"],
            "RECONCILE_REQUIRED"
        );
        assert!(f.provider.calls().is_empty());
    }
}

#[test]
fn a_claim_that_died_after_its_create_recovers_with_one_create() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        f.provider.world().lose_create_reply = true;
        let service = f.open();
        let (action, execution) = f.ready(&service, "train");
        drop(service);
        let outbox = f.die_after_claim(&action, &execution);
        let adapter = Adapter::new(f.provider.profile.clone(), &*f.provider).unwrap();
        let sent = outbox
            .execute(
                &adapter,
                &execution.job,
                execution.allocation,
                &|| Ok(()),
                &AtomicBool::new(false),
            )
            .unwrap();
        assert_eq!(sent["phase"], "RECONCILE_REQUIRED");
        assert_eq!(f.provider.creates(), 1);
        let service = f.open();
        assert_eq!(
            service.get(&action, T_RECONCILE).unwrap()["status"],
            "EXECUTING"
        );
        assert_eq!(
            f.reconcile(&service, &action)["status"],
            "RECONCILE_REQUIRED"
        );
        assert_eq!(
            f.execute(&service, &action).unwrap_err().code,
            "CLOUD_ACTION_UNAVAILABLE"
        );
        f.provider.world().exists = true;
        assert_eq!(f.reconcile(&service, &action)["status"], "VERIFIED");
        assert_eq!(f.execute(&service, &action).unwrap()["status"], "VERIFIED");
        assert_eq!(f.provider.creates(), 1);
    }
}

#[test]
fn retry_is_refused_on_absent_or_non_terminal_evidence() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let service = f.open();
        let flag = AtomicBool::new(false);
        // Never spent: there is no effect record, and no provider request is made.
        let (never, _) = f.ready(&service, "never");
        assert_eq!(
            service
                .retry(&never, retry_request("never"), T_RECONCILE, &flag)
                .unwrap_err()
                .code,
            "CLOUD_EVIDENCE_INVALID"
        );
        assert!(f.provider.calls().is_empty());

        f.provider.world().lose_create_reply = true;
        let (action, _) = f.ready(&service, "train");
        assert_eq!(
            f.execute(&service, &action).unwrap()["status"],
            "RECONCILE_REQUIRED"
        );
        let next = f.run_directory("train").join("attempts/attempt-002");
        // Absent after started.
        assert_eq!(
            service
                .retry(&action, retry_request("train"), T_RECONCILE, &flag)
                .unwrap_err()
                .code,
            "CLOUD_EVIDENCE_INVALID"
        );
        assert!(!next.exists());
        // Present and still running.
        f.provider.world().exists = true;
        assert_eq!(
            service
                .retry(&action, retry_request("train"), T_RECONCILE, &flag)
                .unwrap_err()
                .code,
            "CLOUD_EVIDENCE_INVALID"
        );
        assert!(!next.exists());
        // A provider failure is not evidence of termination.
        f.provider.world().down = true;
        assert!(
            service
                .retry(&action, retry_request("train"), T_RECONCILE, &flag)
                .is_err()
        );
        assert!(!next.exists());
        assert_eq!(f.provider.creates(), 1);
        // Exact terminal evidence is the only way through, and it only publishes
        // a new Attempt: the provider still sees one create.
        {
            let mut world = f.provider.world();
            world.down = false;
            world.terminal = true;
        }
        let retried = service
            .retry(&action, retry_request("train"), T_RECONCILE, &flag)
            .unwrap();
        assert_eq!(retried["retry_state"], "CREATED");
        assert_eq!(retried["attempt_id"], "attempt-002");
        assert_eq!(retried["scheduler_mutation_performed"], false);
        assert!(next.exists());
        assert_eq!(
            service
                .retry(&action, retry_request("train"), T_RECONCILE, &flag)
                .unwrap()["reused"],
            true
        );
        assert_eq!(f.provider.creates(), 1);
    }
}

#[test]
fn renew_is_refused_once_started() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let service = f.open();
        // The control: an expired gate that never started does renew.
        let (control, _) = f.ready(&service, "control");
        let renewed = service
            .renew(&control, renewal(&control), expired_gate(&f.transition()))
            .unwrap();
        assert_eq!(renewed["status"], "PREPARED");
        assert_eq!(renewed["renewed_from"], control.as_str());
        assert_ne!(renewed["submission_id"], control.as_str());
        assert!(f.provider.calls().is_empty());

        f.provider.world().lose_create_reply = true;
        let (uncertain, _) = f.ready(&service, "uncertain");
        assert_eq!(
            f.execute(&service, &uncertain).unwrap()["status"],
            "RECONCILE_REQUIRED"
        );
        f.provider.world().lose_create_reply = false;
        let (verified, _) = f.ready(&service, "verified");
        assert_eq!(
            f.execute(&service, &verified).unwrap()["status"],
            "VERIFIED"
        );
        assert_eq!(f.provider.creates(), 2);
        for (run, action) in [("uncertain", &uncertain), ("verified", &verified)] {
            assert_eq!(
                service
                    .renew(action, renewal(action), expired_gate(&f.transition()))
                    .unwrap_err()
                    .code,
                "CLOUD_EVIDENCE_INVALID"
            );
            assert_eq!(
                service.for_run("demo", run, T_GATE_EXPIRED).unwrap()["submission_id"],
                action.as_str()
            );
        }
        assert_eq!(f.provider.creates(), 2);
    }
}

/// The cloud Runner writes its outbox entry before its claim, and renew refuses once an
/// entry exists. An expired execute has to stop ahead of the Runner, or it would make
/// the very command that replaces its gate refuse.
#[test]
fn an_expired_execute_makes_no_provider_call_and_leaves_renew_working() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let service = f.open();
        let (action, execution) = f.ready(&service, "train");
        let refused = service
            .execute(
                &action,
                &format!("EXECUTE {action}"),
                "too late",
                T_GATE_EXPIRED,
                &f.transition(),
                &AtomicBool::new(false),
            )
            .unwrap_err();
        assert_eq!(refused.code, "CLOUD_ACTION_UNAVAILABLE");
        assert!(!refused.uncertain);
        assert!(f.provider.calls().is_empty());
        assert_eq!(f.provider.creates(), 0);
        let view = service.get(&action, T_GATE_EXPIRED).unwrap();
        assert_eq!(view["status"], "PREPARED");
        assert_eq!(view["next_action"], "REPREPARE");
        assert!(view["execution"]["started_at"].is_null());
        assert!(view.get("cloud_observation").is_none(), "no outbox entry");
        let outbox =
            Outbox::open(&f.settings.registry_root.join("cloud-submissions/effects")).unwrap();
        assert!(outbox.optional_status(&execution.job).unwrap().is_none());

        let renewed = service
            .renew(&action, renewal(&action), expired_gate(&f.transition()))
            .unwrap();
        assert_eq!(renewed["status"], "PREPARED");
        assert_eq!(renewed["renewed_from"], action.as_str());
        assert_eq!(renewed["next_action"], "EXECUTE");
        assert!(f.provider.calls().is_empty());
    }
}

/// A request the claim would refuse leaves no outbox entry either, whichever part of it
/// is wrong. These cannot arrive over HTTP, which refuses them first.
#[test]
fn a_bad_confirmation_or_reason_leaves_no_outbox_entry() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let service = f.open();
        let (action, execution) = f.ready(&service, "train");
        let good = format!("EXECUTE {action}");
        for (confirmation, reason) in [("wrong", ""), (good.as_str(), "bad\nreason")] {
            assert!(
                service
                    .execute(
                        &action,
                        confirmation,
                        reason,
                        T_EXECUTE,
                        &f.transition(),
                        &AtomicBool::new(false),
                    )
                    .is_err()
            );
        }
        let outbox =
            Outbox::open(&f.settings.registry_root.join("cloud-submissions/effects")).unwrap();
        assert!(outbox.optional_status(&execution.job).unwrap().is_none());
        assert!(f.provider.calls().is_empty());
    }
}

/// Execute stays safe to repeat once its gate has passed: a verified Action answers from
/// its record, and an uncertain one is still sent to reconcile. Neither creates again.
#[test]
fn repeating_execute_after_the_gate_passes_never_creates_again() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let service = f.open();
        let again = |action: &str| {
            service.execute(
                action,
                &format!("EXECUTE {action}"),
                "a different reason",
                T_GATE_EXPIRED,
                &f.transition(),
                &AtomicBool::new(false),
            )
        };
        f.provider.world().lose_create_reply = true;
        let (uncertain, _) = f.ready(&service, "uncertain");
        assert_eq!(
            f.execute(&service, &uncertain).unwrap()["status"],
            "RECONCILE_REQUIRED"
        );
        assert_eq!(
            again(&uncertain).unwrap_err().code,
            "CLOUD_ACTION_UNAVAILABLE"
        );
        assert_eq!(f.provider.creates(), 1);

        f.provider.world().lose_create_reply = false;
        let (verified, _) = f.ready(&service, "verified");
        let first = f.execute(&service, &verified).unwrap();
        assert_eq!(first["status"], "VERIFIED");
        assert_eq!(first["execution"]["execution_reason"], "owned fixture");
        let repeated = again(&verified).unwrap();
        assert_eq!(repeated["status"], "VERIFIED");
        assert_eq!(repeated["execution"]["execution_reason"], "owned fixture");
        assert_eq!(f.provider.creates(), 2);
    }
}
