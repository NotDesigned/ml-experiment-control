use super::*;
const NOW: &str = "2026-10-27T00:00:00Z";
const CONFIRMATION: &str = "EXECUTE action-0123456789abcdef";
fn hash(c: char) -> String {
    format!("sha256:{}", c.to_string().repeat(64))
}
fn plan(operation: &str) -> Value {
    json!({"action_id":"action-0123456789abcdef","ready":true,"operation":operation,"gate_expires_at":"2026-10-27T00:30:00Z",
            "intent_digest":hash('a'),"gate_bundle_digest":hash('b'),"execution_campaign_sha256":hash('c'),"execution_manifest_sha256":hash('d'),
            "run_id":"train","attempt_id":"attempt-001",
            "frozen_unknown":{"resume_from":"checkpoint.immutable","budget":2,"submission_token":"frozen"}})
}
fn files() -> FrozenFiles {
    FrozenFiles {
        execution_campaign_sha256: Some(hash('c')),
        execution_manifest_sha256: Some(hash('d')),
    }
}
#[test]
fn claim_is_immutable_and_requires_exact_frozen_inputs() {
    let plan = plan("SUBMIT_RUN");
    let initial = initial_execution(&plan);
    let original = initial.clone();
    assert!(matches!(
        claim(&plan, &initial, "wrong", &files(), "", NOW),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        claim(
            &plan,
            &initial,
            CONFIRMATION,
            &FrozenFiles::default(),
            "",
            NOW
        ),
        Err(Error::Identity(_))
    ));
    let Claim::Execute { transition } =
        claim(&plan, &initial, CONFIRMATION, &files(), "approved", NOW).unwrap()
    else {
        panic!()
    };
    assert_eq!(initial, original);
    assert_eq!(transition.expected_status.as_deref(), Some("PREPARED"));
    assert_eq!(transition.execution["status"], "EXECUTING");
    assert_eq!(transition.execution["safe_to_retry"], false);
    assert_eq!(transition.execution["execution_reason"], "approved");
    assert_eq!(transition.event["payload"]["reason"], "approved");
    assert_eq!(
        plan["frozen_unknown"]["resume_from"],
        "checkpoint.immutable"
    );
    assert!(matches!(
        claim(
            &plan,
            &transition.execution,
            CONFIRMATION,
            &files(),
            "",
            NOW
        ),
        Err(Error::State(_))
    ));
    // Either digest must still be a well formed digest in the frozen plan.
    for key in ["intent_digest", "gate_bundle_digest"] {
        let mut changed = plan.clone();
        changed[key] = json!("not-a-digest");
        assert_eq!(
            claim(&changed, &initial, CONFIRMATION, &files(), "", NOW).unwrap_err(),
            Error::Invalid(key)
        );
    }
}
#[test]
fn claim_refuses_an_expired_gate_and_a_bad_clock_or_reason() {
    let plan = plan("SUBMIT_RUN");
    let initial = initial_execution(&plan);
    for expired in ["2026-10-27T00:30:00Z", "2026-10-27T01:00:00Z"] {
        assert_eq!(
            claim(&plan, &initial, CONFIRMATION, &files(), "", expired).unwrap_err(),
            Error::Expired
        );
        assert_eq!(
            check_request(&plan, CONFIRMATION, "", expired),
            Err(Error::Expired)
        );
    }
    assert!(matches!(
        claim(&plan, &initial, CONFIRMATION, &files(), "", "invalid"),
        Err(Error::Invalid(_))
    ));
    for reason in ["bad\nreason".to_owned(), "r".repeat(4001)] {
        assert!(matches!(
            claim(&plan, &initial, CONFIRMATION, &files(), &reason, NOW),
            Err(Error::Invalid("execution reason"))
        ));
    }
    assert!(
        claim(
            &plan,
            &initial,
            CONFIRMATION,
            &files(),
            &"r".repeat(4000),
            NOW
        )
        .is_ok()
    );
    assert_eq!(check_request(&plan, CONFIRMATION, "", NOW), Ok(()));
    assert_eq!(
        check_request(&plan, "wrong", "", NOW),
        Err(Error::Invalid("execution confirmation"))
    );
}
#[test]
fn only_a_ready_prepared_action_can_be_claimed() {
    let plan = plan("SUBMIT_RUN");
    let initial = initial_execution(&plan);
    let mut blocked = plan.clone();
    blocked["ready"] = json!(false);
    let refused = Error::State("only a ready PREPARED action can be executed");
    // A plan that is not ready, whichever status its execution row claims.
    assert_eq!(
        claim(&blocked, &initial, CONFIRMATION, &files(), "", NOW).unwrap_err(),
        refused
    );
    assert_eq!(initial_execution(&blocked)["status"], "BLOCKED");
    assert_eq!(
        claim(
            &blocked,
            &initial_execution(&blocked),
            CONFIRMATION,
            &files(),
            "",
            NOW
        )
        .unwrap_err(),
        refused
    );
    // A status this version never writes is not treated as PREPARED.
    for status in ["AUTHORIZED", "FAILED", "UNKNOWN"] {
        let mut other = initial.clone();
        other["status"] = json!(status);
        assert_eq!(
            claim(&plan, &other, CONFIRMATION, &files(), "", NOW).unwrap_err(),
            refused
        );
    }
}
#[test]
fn commit_is_cas_and_restart_preserves_identity_without_replaying() {
    let current = json!({"revision":4,"status":"PREPARED","unknown_field":{"keep":true}});
    let mut proposed = current.clone();
    proposed["status"] = json!("EXECUTING");
    let (committed, event) = commit_transition(
        &current,
        &proposed,
        &json!({"event":"execution_started"}),
        Some("PREPARED"),
        "0123456789abcdef0123456789abcdef",
    )
    .unwrap();
    assert_eq!(committed["revision"], 5);
    assert_eq!(event["revision"], 5);
    assert_eq!(committed["unknown_field"], current["unknown_field"]);
    assert!(matches!(
        commit_transition(
            &committed,
            &proposed,
            &json!({}),
            None,
            "0123456789abcdef0123456789abcdef"
        ),
        Err(Error::RevisionConflict)
    ));
    assert!(matches!(
        commit_transition(
            &current,
            &proposed,
            &json!({}),
            Some("EXECUTING"),
            "0123456789abcdef0123456789abcdef"
        ),
        Err(Error::StatusConflict)
    ));
    let restarted = interrupted(&committed, NOW).unwrap().unwrap();
    assert_eq!(restarted.execution["status"], "RECONCILE_REQUIRED");
    assert_eq!(restarted.execution["safe_to_retry"], false);
    assert_eq!(restarted.execution["next_action"], "RECONCILE");
    assert_eq!(
        restarted.execution["unknown_field"],
        current["unknown_field"]
    );
    assert!(interrupted(&restarted.execution, NOW).unwrap().is_none());
}
#[test]
fn an_action_id_is_exactly_what_the_generator_produces() {
    let scope = Scope {
        project: "demo".into(),
        scope_type: ScopeType::Run,
        object_id: "train".into(),
    };
    assert!(validate_action_id(&action_id(&scope, "submit")).is_ok());
    assert!(validate_action_id("action-0123456789abcdef").is_ok());
    for refused in [
        "",
        "action-",
        "action-a",
        "action-0123456789abcde",
        "action-0123456789abcdef0",
        "action-0123456789ABCDEF",
        "action-0123456789abcdeg",
        "action-é",
        "action-0123456789abcdé",
        "action-../../../etc",
        "0123456789abcdef",
    ] {
        assert_eq!(
            validate_action_id(refused),
            Err(Error::Invalid("action_id")),
            "{refused}"
        );
    }
}
#[test]
fn only_a_submission_can_be_claimed() {
    let mut other = plan("SUBMIT_RUN");
    other["operation"] = json!("CANCEL_RUN");
    assert_eq!(
        claim(
            &other,
            &initial_execution(&other),
            CONFIRMATION,
            &files(),
            "",
            NOW
        )
        .unwrap_err(),
        Error::State("operation cannot be dispatched")
    );
}
