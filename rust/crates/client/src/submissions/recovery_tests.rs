use super::*;

#[test]
fn final_archive_requires_explicit_attempt_and_is_never_a_read() {
    let inventory = |attempt| {
        plan(Command::Checkpoints {
            project: "demo",
            run: "train",
            attempt,
            checkpoint: None,
        })
        .unwrap()
    };
    assert!(inventory(None).archive_final().is_err());
    let query = inventory(Some("attempt-001"));
    assert!(!query.is_mutation());
    let write = query.archive_final().unwrap();
    assert!(write.is_mutation());
    assert_eq!(
        write.path(),
        "/api/runs/demo/train/attempts/attempt-001/archive-final"
    );
    assert_eq!(
        serde_json::from_slice::<Value>(write.body().unwrap()).unwrap()["confirmation"],
        "ARCHIVE FINAL demo/train/attempt-001"
    );
}

const ID: &str = "action-0123456789abcdef";

fn snapshot(status: &str, revision: i64) -> Value {
    json!({
        "submission_id": ID, "project": "demo", "run_id": "train",
        "attempt_id": "attempt-001", "operation": "SUBMIT_RUN",
        "confirmation": format!("EXECUTE {ID}"), "status": status,
        "execution": {"status": status, "revision": revision}
    })
}

fn uncertain() -> Error {
    Error::Http(Box::new(
        ml_exp_core::diagnostic::HttpFailure::from_response(
            500,
            Some("SUBMISSION_OPERATION_UNCERTAIN"),
            None,
            b"{}",
            "",
            0,
        ),
    ))
}

#[test]
fn lost_execute_reply_checks_one_read_against_the_original_attempt() {
    let recover = |read: Result<Value, Error>| {
        let mut read = Some(read);
        let mut calls = Vec::new();
        let result = observe_polling(
            Command::Execute {
                submission: ID,
                confirmation: &format!("EXECUTE {ID}"),
                reason: "test",
            },
            &snapshot("PREPARED", 2),
            |request| {
                calls.push(request.is_mutation());
                if request.is_mutation() {
                    return Err(Error::SubmissionOutcomeUnknown(Box::new(Error::Transport)));
                }
                response(request, read.take().unwrap()?)
            },
            |_| panic!("unexpected polling"),
        );
        assert_eq!(calls, [true, false]);
        result
    };
    let verified = snapshot("VERIFIED", 3);
    assert_eq!(recover(Ok(verified.clone())).unwrap(), verified);
    let mut other = verified;
    other["attempt_id"] = json!("attempt-002");
    for read in [Ok(other), Ok(snapshot("VERIFIED", 1)), Err(Error::Response)] {
        let failed_read = read.is_err();
        let error = recover(read).unwrap_err();
        if failed_read {
            assert!(error.to_string().contains(&Error::Response.to_string()));
        }
        let document = crate::error_document(&error);
        assert_eq!(document["error"]["submission_id"], ID);
        assert_eq!(document["error"]["status"], "UNCONFIRMED");
        assert!(error.to_string().contains(&Error::Transport.to_string()));
    }
}

#[test]
fn uncertain_execute_accepts_only_the_original_verified_attempt() {
    let execute = |read: Result<Value, Error>| {
        let again = read.as_ref().ok().cloned();
        let mut read = Some(read);
        let mut calls = Vec::new();
        let result = observe_polling(
            Command::Execute {
                submission: ID,
                confirmation: &format!("EXECUTE {ID}"),
                reason: "test",
            },
            &snapshot("PREPARED", 1),
            |request| {
                calls.push(request.is_mutation());
                if request.is_mutation() {
                    return Err(uncertain());
                }
                response(
                    request,
                    read.take().unwrap_or_else(|| Ok(again.clone().unwrap()))?,
                )
            },
            |_| {},
        );
        assert!(matches!(
            calls.as_slice(),
            [true, false] | [true, false, false, false, false]
        ));
        result
    };
    let verified = snapshot("VERIFIED", 4);
    assert_eq!(execute(Ok(verified.clone())).unwrap(), verified);
    for state in ["EXECUTING", "RECONCILE_REQUIRED"] {
        let pending = snapshot(state, 2);
        assert_eq!(execute(Ok(pending.clone())).unwrap(), pending);
    }
    for key in ["submission_id", "project", "run_id", "attempt_id"] {
        for state in ["EXECUTING", "VERIFIED"] {
            let mut other = snapshot(state, 4);
            other[key] = json!(if key == "attempt_id" {
                "attempt-002"
            } else {
                "other"
            });
            assert!(matches!(
                execute(Ok(other)),
                Err(Error::SubmissionUnconfirmed { .. })
            ));
        }
    }
    for read in [
        Ok(snapshot("PREPARED", 1)),
        Ok(snapshot("BLOCKED", 2)),
        Err(Error::Transport),
    ] {
        let error = execute(read).unwrap_err();
        assert!(matches!(error, Error::SubmissionUnconfirmed { .. }));
        assert_eq!(error.http().unwrap().status, 500);
        assert_eq!(error.code(), "SUBMISSION_OPERATION_UNCERTAIN");
    }
}

#[test]
fn uncertain_execution_polls_only_the_original_ledger_with_bounded_delays() {
    let poll = |reads: Vec<Value>, expected: &[u64]| {
        let mut reads = reads.into_iter();
        let mut delays = Vec::new();
        let mut writes = 0;
        let outcome = observe_polling(
            Command::Execute {
                submission: ID,
                confirmation: &format!("EXECUTE {ID}"),
                reason: "test",
            },
            &snapshot("PREPARED", 1),
            |request| {
                if request.is_mutation() {
                    writes += 1;
                    return Err(uncertain());
                }
                assert!(request.path().ends_with(ID));
                response(request, reads.next().unwrap())
            },
            |delay| delays.push(delay.as_secs()),
        );
        assert_eq!(writes, 1);
        assert_eq!(delays, expected);
        assert!(reads.next().is_none());
        outcome
    };
    let verified = snapshot("VERIFIED", 4);
    assert_eq!(
        poll(
            vec![
                snapshot("PREPARED", 1),
                snapshot("EXECUTING", 2),
                verified.clone()
            ],
            &[3, 6]
        )
        .unwrap(),
        verified
    );
    let pending = snapshot("EXECUTING", 3);
    assert_eq!(poll(vec![pending.clone(); 4], &[3, 6, 9]).unwrap(), pending);
    let error = poll(vec![snapshot("PREPARED", 1); 4], &[3, 6, 9]).unwrap_err();
    assert_eq!(error.code(), "SUBMISSION_OPERATION_UNCERTAIN");
    let mut other = verified;
    other["attempt_id"] = json!("attempt-002");
    for stale in [other, snapshot("VERIFIED", 2), snapshot("PREPARED", 4)] {
        assert!(matches!(
            poll(vec![pending.clone(), stale], &[3]),
            Err(Error::SubmissionUnconfirmed { .. })
        ));
    }
}

#[test]
fn slurm_delivery_waits_for_the_same_submission_without_replaying_execute() {
    let poll = |reads: Vec<Value>, seconds: u64| {
        let mut reads = reads.into_iter();
        let mut elapsed = 0;
        let mut writes = 0;
        let result = observe_polling(
            Command::Execute {
                submission: ID,
                confirmation: &format!("EXECUTE {ID}"),
                reason: "test",
            },
            &snapshot("PREPARED", 1),
            |request| {
                if request.is_mutation() {
                    writes += 1;
                    return Err(Error::Http(Box::new(
                        ml_exp_core::diagnostic::HttpFailure::from_response(
                            503,
                            Some("SLURM_DELIVERY_UNCONFIRMED"),
                            None,
                            b"{}",
                            "",
                            0,
                        ),
                    )));
                }
                assert_eq!(
                    request.path(),
                    plan(Command::Show { submission: ID }).unwrap().path()
                );
                response(request, reads.next().unwrap())
            },
            |delay| elapsed += delay.as_secs(),
        );
        assert_eq!(writes, 1);
        assert_eq!(elapsed, seconds);
        assert!(reads.next().is_none());
        result
    };
    let mut prepared = snapshot("PREPARED", 1);
    prepared["delivery_failure"] = json!("UNCONFIRMED");
    let mut running = snapshot("VERIFIED", 3);
    running["execution"]["result"] = json!({
        "submission": {"backend_job_id": "123"},
        "observation": {"status": {"state": "RUNNING"}}
    });
    let mut reads = vec![prepared.clone(); 4];
    reads.push(snapshot("EXECUTING", 2));
    reads.push(running.clone());
    assert_eq!(poll(reads, 40).unwrap(), running);

    for state in [prepared.clone(), snapshot("EXECUTING", 2)] {
        let error = poll(vec![state; 6], 40).unwrap_err();
        assert!(matches!(error, Error::SubmissionUnconfirmed { .. }));
        assert_eq!(error.code(), "SLURM_DELIVERY_UNCONFIRMED");
    }
    for key in ["project", "run_id", "attempt_id"] {
        let mut other = running.clone();
        other[key] = json!(if key == "attempt_id" {
            "attempt-002"
        } else {
            "other"
        });
        assert!(matches!(
            poll(vec![prepared.clone(), other], 3),
            Err(Error::SubmissionUnconfirmed { .. })
        ));
    }
}

#[test]
fn uncertain_reconciliation_of_an_executing_claim_waits_for_commit() {
    let poll = |reads: Vec<Value>, expected: &[u64]| {
        let mut reads = reads.into_iter();
        let mut delays = Vec::new();
        let mut writes = 0;
        let result = observe_polling(
            Command::Reconcile { submission: ID },
            &snapshot("EXECUTING", 2),
            |request| {
                if request.is_mutation() {
                    assert!(request.path().ends_with("/reconcile"));
                    writes += 1;
                    return Err(uncertain());
                }
                assert!(request.path().ends_with(ID));
                response(request, reads.next().unwrap())
            },
            |delay| delays.push(delay.as_secs()),
        );
        assert_eq!(writes, 1);
        assert_eq!(delays, expected);
        assert!(reads.next().is_none());
        result
    };
    let executing = snapshot("EXECUTING", 2);
    let pending = snapshot("RECONCILE_REQUIRED", 3);
    let verified = snapshot("VERIFIED", 4);
    assert_eq!(
        poll(
            vec![executing.clone(), pending.clone(), verified.clone()],
            &[3, 6]
        )
        .unwrap(),
        verified
    );
    let error = poll(vec![executing; 4], &[3, 6, 9]).unwrap_err();
    assert!(matches!(error, Error::SubmissionUnconfirmed { .. }));
    assert_eq!(error.code(), "SUBMISSION_OPERATION_UNCERTAIN");
    let mut other = verified;
    other["attempt_id"] = json!("attempt-002");
    for invalid in [other, snapshot("VERIFIED", 3), snapshot("EXECUTING", 4)] {
        assert!(matches!(
            poll(vec![pending.clone(), invalid], &[3]),
            Err(Error::SubmissionUnconfirmed { .. })
        ));
    }
}

#[test]
fn other_execute_failures_do_not_trigger_recovery() {
    for (status, code) in [
        (409, "SUBMISSION_STATE_CONFLICT"),
        (500, "OTHER_ERROR"),
        (500, "SLURM_DELIVERY_UNCONFIRMED"),
        (503, "SUBMISSION_BUSY"),
    ] {
        let mut calls = 0;
        let result = observe_with(
            Command::Execute {
                submission: ID,
                confirmation: &format!("EXECUTE {ID}"),
                reason: "test",
            },
            &snapshot("PREPARED", 1),
            |request| {
                calls += 1;
                assert!(request.is_mutation());
                Err(Error::Http(Box::new(
                    ml_exp_core::diagnostic::HttpFailure::from_response(
                        status,
                        Some(code),
                        None,
                        b"{}",
                        "",
                        0,
                    ),
                )))
            },
        );
        assert_eq!(calls, 1);
        assert_eq!(result.unwrap_err().code(), code);
    }
}

#[test]
fn uncertain_execute_and_reconcile_stop_the_batch_on_untrusted_ledger_reads() {
    for (field, replacement, revision, reason) in [
        ("project", "other", 4, "identity mismatch"),
        ("run_id", "other", 4, "identity mismatch"),
        ("attempt_id", "attempt-002", 4, "identity mismatch"),
        ("", "", 4, "ledger read failed"),
        ("revision", "", 2, "revision conflict"),
        ("revision", "", 3, "revision conflict"),
        ("status", "RECONCILE_REQUIRED", 3, "RECONCILE_REQUIRED"),
    ] {
        let mut requests = Vec::new();
        let outcomes: Vec<_> = crate::submit::batch_outcomes(&[1, 2], |_| {
            let mut send = |request: &Plan| {
                requests.push(request.path().rsplit('/').next().unwrap().to_owned());
                if request.is_mutation() {
                    return Err(uncertain());
                }
                if requests.len() == 2 || field == "status" {
                    return response(request, snapshot("RECONCILE_REQUIRED", 3));
                }
                if field.is_empty() {
                    return Err(Error::Transport);
                }
                let mut observed = snapshot("VERIFIED", revision);
                if field != "revision" {
                    observed[field] = json!(replacement);
                }
                response(request, observed)
            };
            let pending = observe_with(
                Command::Execute {
                    submission: ID,
                    confirmation: &format!("EXECUTE {ID}"),
                    reason: "test",
                },
                &snapshot("PREPARED", 1),
                &mut send,
            )?;
            observe_with(Command::Reconcile { submission: ID }, &pending, send)
        })
        .collect();
        assert_eq!(requests, ["execute", ID, "reconcile", ID]);
        assert_eq!(outcomes.len(), 1);
        let error = outcomes[0].1.as_ref().unwrap_err();
        let document = crate::error_document(error);
        assert_eq!(document["error"]["submission_id"], ID);
        assert_eq!(document["error"]["status"], "UNCONFIRMED");
        assert!(error.to_string().contains(reason));
    }
}

#[test]
fn pending_reconciliation_preserves_http_diagnostics_and_stops_dispatch() {
    for (pending, status, code, retry, read_back) in [
        ("EXECUTING", 403, "FORBIDDEN", None, false),
        (
            "RECONCILE_REQUIRED",
            503,
            "SERVICE_BUSY",
            Some(17_u32),
            false,
        ),
        ("RECONCILE_REQUIRED", 429, "RATE_LIMITED", Some(9), false),
        ("RECONCILE_REQUIRED", 503, "LEDGER_BUSY", Some(23), true),
    ] {
        let mut requests = Vec::new();
        let outcomes: Vec<_> = crate::submit::batch_outcomes(&[1, 2], |_| {
            observe_with(
                Command::Reconcile { submission: ID },
                &snapshot(pending, 3),
                |request| {
                    requests.push(request.is_mutation());
                    if read_back && request.is_mutation() {
                        return Err(uncertain());
                    }
                    let header = retry.map(|seconds| seconds.to_string());
                    Err(Error::Http(Box::new(
                        ml_exp_core::diagnostic::HttpFailure::from_response(
                            status,
                            Some(code),
                            header.as_deref(),
                            b"{}",
                            "",
                            0,
                        ),
                    )))
                },
            )
        })
        .collect();
        assert_eq!(outcomes.len(), 1);
        if read_back {
            assert_eq!(requests, [true, false]);
        } else {
            assert_eq!(requests, [true]);
        }
        let error = outcomes[0].1.as_ref().unwrap_err();
        let failure = error.http().unwrap();
        assert_eq!(failure.status, status);
        assert_eq!(failure.error_code, code);
        assert_eq!(failure.retry_after, retry);
        let document = crate::error_document(error);
        let diagnostic = &document["error"];
        assert_eq!(diagnostic["submission_id"], ID);
        assert_eq!(diagnostic["status"], "UNCONFIRMED");
        assert_eq!(diagnostic["code"], code);
        assert_eq!(diagnostic["http_code"], code);
        assert_eq!(diagnostic["http_status"], status);
        assert_eq!(diagnostic["retry_after_seconds"], json!(retry));
    }
}

#[test]
fn uncertain_reconciliation_accepts_a_verified_original_attempt() {
    let mut writes = 0;
    let result = observe_with(
        Command::Reconcile { submission: ID },
        &snapshot("RECONCILE_REQUIRED", 3),
        |request| {
            if request.is_mutation() {
                writes += 1;
                Err(uncertain())
            } else {
                response(request, snapshot("VERIFIED", 4))
            }
        },
    )
    .unwrap();
    assert_eq!(writes, 1);
    assert_eq!(result, snapshot("VERIFIED", 4));
}
