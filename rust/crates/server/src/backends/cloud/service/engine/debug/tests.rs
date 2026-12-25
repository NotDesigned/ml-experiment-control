use super::*;
fn stopped_receipt() -> Saved {
    serde_json::from_value(json!({
            "recipe":{"contract":"native-debug-machine.v4","identity":format!("debug.{}","0".repeat(64)),"name":"owned","profile_sha256":"0".repeat(64),
                "request":{"profile":"cpu-debug","request_id":"0".repeat(32),"ssh_public_key":"unused public fixture","lease_seconds":60,"gpus":0,"cpus":2,"memory_gb":4},"created_at":"2026-10-30T00:00:00Z","expires_at":1793318460},
            "provider_id":"dsw-owned","claims":["create"],"stop_requested":false,"delete_requested":false,"terminal":true,"network_clean":true,"deleted":false,
            "connection":null,"diagnostic":null,"observed_at":null
        })).unwrap()
}
#[test]
fn provider_failure_is_not_a_normal_stop_and_queued_connections_are_not_advertised() {
    let mut saved = stopped_receipt();
    // Old receipts without a native-state observation cannot prove a normal stop.
    assert_eq!(Service::debug_view(&saved)["state"], "TERMINAL");
    saved.provider_state = Some("Failed".into());
    saved.provider_message = Some("mountPath must be unique".into());
    let view = Service::debug_view(&saved);
    assert_eq!(view["state"], "FAILED");
    assert_eq!(view["provider_message"], "mountPath must be unique");
    saved.provider_state = Some("Stopped".into());
    assert_eq!(Service::debug_view(&saved)["state"], "STOPPED");
    saved.terminal = false;
    saved.connection = Some(json!({"host":"example.test","port":22}));
    saved.provider_state = Some("Queuing".into());
    let view = Service::debug_view(&saved);
    assert_eq!(view["state"], "QUEUED");
    assert!(view["connection"].is_null());
    saved.provider_state = Some("Running".into());
    assert_eq!(Service::debug_view(&saved)["state"], "RUNNING");
}
#[test]
fn asynchronous_delete_stays_visible_and_observed_until_absence_is_confirmed() {
    let mut saved = stopped_receipt();
    let now = saved.recipe.expires_at - 1;
    saved.provider_state = Some("Stopped".into());
    assert_eq!(Service::debug_view(&saved)["state"], "STOPPED");
    assert!(!saved.needs_refresh(now));
    saved.stop_requested = true;
    saved.delete_requested = true;
    saved.claims.insert("delete".into());
    // A successful DeleteInstance reply may precede actual disappearance.
    // Read-only show must report the pending work while the observer polls.
    assert_eq!(Service::debug_view(&saved)["state"], "DELETING");
    assert!(saved.needs_refresh(now));
    saved.diagnostic = Some("CLOUD_EVIDENCE_INVALID".into());
    assert_eq!(Service::debug_view(&saved)["state"], "DELETING");
    assert!(saved.needs_refresh(now));
    saved.deleted = true;
    assert_eq!(Service::debug_view(&saved)["state"], "DELETED");
    assert!(!saved.needs_refresh(now));
}
#[test]
fn a_refused_deletion_is_not_sent_again_until_somebody_asks() {
    let mut saved = stopped_receipt();
    let now = saved.recipe.expires_at + 1;
    saved.stop_requested = true;
    saved.delete_requested = true;
    for (operation, http_status, again) in [
        ("DeleteInstance", 400, false),
        ("DeleteInstance", 403, false),
        ("DeleteInstance", 429, true),
        ("DeleteInstance", 503, true),
        ("StopInstance", 400, true),
    ] {
        saved.last_error = Some(OperationError {
            operation: operation.into(),
            response: cloud::FailureEvidence {
                code: "BadRequestErrorProblem".into(),
                http_status,
                message: None,
                request_id: None,
            },
        });
        assert_eq!(saved.needs_refresh(now), again, "{operation} {http_status}");
        assert_eq!(Service::debug_view(&saved)["state"], "DELETING");
    }
}
/// A machine that DSW does not know may still appear while its create is on its way. After
/// that it holds one of the few places for nothing.
#[test]
fn a_create_without_a_machine_can_be_deleted_only_long_after_its_lease() {
    let mut saved = stopped_receipt();
    saved.terminal = false;
    saved.provider_id = None;
    let lease_ends = saved.recipe.expires_at;
    assert!(!saved.never_created(lease_ends));
    assert!(!saved.never_created(lease_ends + 4 * 3600 - 1));
    assert!(saved.never_created(lease_ends + 4 * 3600));
    // A known machine that cannot be found is another matter, and so is one that was never
    // asked for.
    saved.provider_id = Some("dsw-owned".into());
    assert!(!saved.never_created(lease_ends + 4 * 3600));
    saved.provider_id = None;
    saved.claims.clear();
    assert!(!saved.never_created(lease_ends + 4 * 3600));
}
#[test]
fn only_positive_dsw_validation_rejection_is_terminal_without_a_provider_handle() {
    for (status, code, expected) in [
        (Some(400), "ValidationError", true),
        (None, "ValidationError", false),
        (Some(503), "ValidationError", false),
        (Some(400), "CLOUD_RESPONSE_INVALID", false),
        (Some(409), "AlreadyExists", false),
        (Some(429), "Throttling", false),
    ] {
        let error = cloud::Error {
            http_status: status,
            code: code.into(),
            uncertain: true,
        };
        assert_eq!(CreateRejection::from_error(&error).is_some(), expected);
    }
}
