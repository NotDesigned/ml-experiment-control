use super::*;

#[test]
fn code_receipt_must_be_unique_and_final() {
    use delivery::{CODE_ABSENT, CODE_READY, CODE_REFUSED, CODE_REUSED};
    for reply in [CODE_ABSENT, CODE_READY, CODE_REFUSED, CODE_REUSED] {
        assert_eq!(code_answer(reply), Some(reply));
        assert_eq!(code_answer(&format!("Notice\r\n{reply}\r\n")), Some(reply));
        assert_eq!(code_answer(&format!("{reply}\n{CODE_READY}")), None);
    }
    assert_eq!(code_answer("Notice only"), None);
    assert_eq!(code_answer(&format!("Notice {CODE_READY}")), None);
    assert_eq!(code_answer(&format!("{CODE_READY}\nextra")), None);
    assert_eq!(
        code_answer(&format!("ML_EXPD_CODE=UNKNOWN\n{CODE_READY}")),
        None
    );
}

#[test]
fn offline_gateway_is_rejected_before_any_delivery_effect() {
    let mut offline = health::GatewayHealth::default();
    offline.record_failure("2026-12-23T00:00:00Z", "synthetic offline".into(), true);
    let error = gateway_preflight(&offline).unwrap_err();
    let response = crate::error::Error::from(error);
    assert_eq!(response.status, 503);
    assert_eq!(response.code, "SLURM_DELIVERY_UNCONFIRMED");

    assert!(gateway_preflight(&health::GatewayHealth::default()).is_ok());
    let mut online = health::GatewayHealth::default();
    online.record_success("2026-12-23T00:01:00Z");
    assert!(gateway_preflight(&online).is_ok());
}

#[test]
fn incomplete_delivery_keeps_fixed_reasons_in_http_and_attempt_records() {
    let mut outcome = process::Outcome {
        spawned: true,
        ..Default::default()
    };
    outcome.stderr.bytes = b"synthetic-sensitive-text".to_vec();
    for (timed_out, expected, detail) in [
        (
            false,
            DeliveryFailure::InputIncomplete,
            "send all delivery input",
        ),
        (true, DeliveryFailure::GatewayTimedOut, "deadline expired"),
    ] {
        outcome.timed_out = timed_out;
        let error = incomplete_delivery(&outcome);
        let bytes = serde_json::to_vec(&("slot", "action", failure_of(&error))).unwrap();
        assert_eq!(decode_failure(&bytes, "slot", "action"), Some(expected));
        assert_eq!(decode_failure(&bytes, "slot", "other"), None);
        let response = crate::error::Error::from(error);
        assert_eq!(response.status, 503);
        assert_eq!(response.code, "SLURM_DELIVERY_UNCONFIRMED");
        assert!(response.detail.contains(detail));
        assert!(!response.detail.contains("synthetic-sensitive-text"));
    }
    outcome.cancelled = true;
    assert!(matches!(
        incomplete_delivery(&outcome),
        Error::DeliveryUnavailable
    ));
    assert!(matches!(
        incomplete_delivery(&process::Outcome::default()),
        Error::DeliveryUnavailable
    ));
}

#[test]
fn gateway_failures_preserve_the_http_contract_and_only_fixed_reasons() {
    let error = gateway_failure(b"Connection refused: synthetic-sensitive-text");
    let reason = failure_of(&error);
    assert_eq!(reason, Some(DeliveryFailure::ConnectionFailed));
    let response = crate::error::Error::from(error);
    assert_eq!(response.status, 503);
    assert_eq!(response.code, "SLURM_DELIVERY_UNCONFIRMED");
    assert!(response.detail.contains("SSH connection"));
    assert!(!response.detail.contains("synthetic-sensitive-text"));
    let bytes = serde_json::to_vec(&("slot", "first", reason)).unwrap();
    assert_eq!(decode_failure(&bytes, "slot", "first"), reason);
    assert_eq!(decode_failure(&bytes, "other", "first"), None);
    assert_eq!(decode_failure(&bytes, "slot", "renewed"), None);
    assert_eq!(
        decode_failure(br#"["slot","first","unknown"]"#, "slot", "first"),
        None
    );
    assert_eq!(
        failure_of(&Error::DeliveryUnavailable),
        Some(DeliveryFailure::Unconfirmed)
    );
    assert_eq!(
        failure_of(&gateway_failure(b"unrecognized")),
        Some(DeliveryFailure::Unconfirmed)
    );
}
