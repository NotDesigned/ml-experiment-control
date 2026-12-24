use super::*;
use ml_exp_core::first_submission::native;
#[tokio::test]
async fn a_timed_out_collect_or_acknowledge_is_uncertain_and_a_local_refresh_is_not() {
    let acknowledge = Acknowledge {
        proof: ml_exp_core::artifacts::DownloadProof {
            archive_sha256: String::new(),
            archive_bytes: 0,
            files: Default::default(),
        },
        release: true,
    };
    for (operation, status, code) in [
        (Operation::Collect, 500, "SUBMISSION_OPERATION_UNCERTAIN"),
        (
            Operation::Acknowledge(acknowledge),
            500,
            "SUBMISSION_OPERATION_UNCERTAIN",
        ),
        (Operation::Reconcile, 500, "SUBMISSION_OPERATION_UNCERTAIN"),
        (Operation::History, 504, "READ_TIMEOUT"),
        (Operation::Refresh, 504, "READ_TIMEOUT"),
        (Operation::Checkpoint, 504, "READ_TIMEOUT"),
        (Operation::DownloadTicket(0), 504, "READ_TIMEOUT"),
    ] {
        let (_temp, state) = crate::http_effect::tests::state();
        let (release, wait) = std::sync::mpsc::channel::<()>();
        let response = http_effect::execute_timeout(
            state,
            on_timeout(&operation),
            std::time::Duration::from_millis(10),
            move |_, _| {
                let _ = wait.recv();
                Ok(Value::Null)
            },
        )
        .await;
        assert_eq!(response.status().as_u16(), status);
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["code"], code);
        if status == 500 {
            let detail = body["detail"].as_str().unwrap();
            assert!(detail.contains("do not repeat execution"));
            assert!(!detail.contains("no provider action"));
        }
        drop(release);
    }
}
#[test]
fn run_creation_conflicts_explain_immutable_evidence_vs_authority_changes() {
    let immutable_conflict = creation_failure(slurm::Error::Conflict);
    assert_eq!(immutable_conflict.status, 409);
    assert_eq!(immutable_conflict.code, "RUN_CREATION_CONFLICT");
    assert!(
        immutable_conflict
            .detail
            .contains("immutable Run creation evidence conflicts")
    );
    assert!(immutable_conflict.detail.contains("shared data"));
    assert!(immutable_conflict.detail.contains("concurrent ownership"));
    assert!(immutable_conflict.detail.contains("same Project/Run"));

    let authority_conflict = creation_failure(slurm::Error::Authority);
    assert_eq!(authority_conflict.status, 409);
    assert_eq!(authority_conflict.code, "RUN_CREATION_CONFLICT");
    assert!(authority_conflict.detail.contains("authority changed"));
    assert!(authority_conflict.detail.contains("before retrying"));
}

#[test]
fn dataset_manifests_over_their_budget_keep_their_code_through_run_creation() {
    let too_large = || {
        slurm::Error::Admission(native::Error(
            ml_exp_core::datasets::ManifestsTooLarge::CAUSE,
        ))
    };
    let public = Error::from(too_large());
    assert_eq!(
        (public.status, public.code),
        (422, "DATASET_MANIFESTS_TOO_LARGE")
    );
    let created = creation_failure(too_large());
    assert_eq!(
        (created.status, created.code),
        (422, "DATASET_MANIFESTS_TOO_LARGE")
    );
    let other = creation_failure(slurm::Error::Admission(native::Error(
        "Run runtime or executor",
    )));
    assert_eq!((other.status, other.code), (422, "RUN_CREATION_REJECTED"));
    assert_eq!(other.detail, "Run runtime or executor");
}

#[test]
fn preparation_state_source_errors_keep_submission_codes() {
    let admission = crate::preparation_http::state_source_failure(slurm::Error::Admission(
        native::Error("state source is unavailable"),
    ));
    assert_eq!(
        (admission.status, admission.code, admission.detail),
        (
            422,
            "SUBMISSION_ADMISSION_REJECTED",
            "state source is unavailable"
        )
    );

    let missing = crate::preparation_http::state_source_failure(slurm::Error::Missing);
    assert_eq!(
        (missing.status, missing.code),
        (404, "SUBMISSION_NOT_FOUND")
    );
}
