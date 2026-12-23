//! Remote history, late rows and the publication model.
use super::*;

// Move the two persisted deadlines forward without sleeping in CI.
pub(super) fn change_saved(f: &Fixture, scope: &str, edit: impl FnOnce(&mut Value)) {
    let mut state = f.state(scope);
    edit(&mut state);
    let guard = f.store.guard("demo", "train").unwrap();
    f.store
        .save_publication_state(
            &guard,
            scope,
            &state,
            "PENDING",
            None,
            "2026-12-20T00:00:00Z",
        )
        .unwrap();
}

pub(super) fn expire_window(f: &mut Fixture, scope: &str) {
    change_saved(f, scope, |s| s["pending"]["issued"] = json!(0));
    let logs = f.cloud()["logs"].clone();
    assert_eq!(f.visit(scope).unwrap(), Next::Verify);
    assert!(f.state(scope)["pending"]["drained"].is_number());
    assert_eq!(logs, f.cloud()["logs"]);
    change_saved(f, scope, |s| s["pending"]["drained"] = json!(0));
}

#[test]
fn archive_metrics_after_provider_finish_resume_only_the_same_run_and_finish_again() {
    let mut f = Fixture::new(json!({}));
    let scope = f.scope("train");
    f.append(&scope, 1..=2);
    until_synced(&mut f, &scope);
    assert_eq!(f.visit_ended(&scope, "PREEMPTED").unwrap(), Next::Idle);
    let id = f.status(&scope)["wandb_id"].as_str().unwrap().to_owned();
    assert_eq!(f.cloud()["runs"][&id]["state"], "failed");
    assert!(!candidate_scopes(&f.store).unwrap().contains(&scope));
    f.append(&scope, 1..=2);
    assert!(!candidate_scopes(&f.store).unwrap().contains(&scope));
    f.append(&scope, 3..=5);
    f.succeed(&scope);
    f.restart();
    assert!(candidate_scopes(&f.store).unwrap().contains(&scope));
    until_finished(&mut f, &scope);
    assert_eq!(f.cloud()["runs"].as_object().unwrap().len(), 1);
    assert_eq!(f.cloud()["runs"][&id]["state"], "finished");
    assert_eq!(f.status(&scope)["confirmed"], 6);
    assert_eq!(f.state(&scope)["finished_through"], 6);
    assert!(!candidate_scopes(&f.store).unwrap().contains(&scope));
    f.assert_each_record_once(&scope, 5);
}

#[test]
fn only_new_appends_arm_pre_upgrade_closed_scopes() {
    let mut f = Fixture::new(json!({}));
    let scope = f.scope("train");
    f.append(&scope, 1..=2);
    f.succeed(&scope);
    until_finished(&mut f, &scope);
    change_saved(&f, &scope, |s| {
        s.as_object_mut().unwrap().remove("finished_through");
    });
    f.append(&scope, 3..=3);
    assert!(candidate_scopes(&f.store).unwrap().contains(&scope));
    until_finished(&mut f, &scope);
    assert_eq!(f.status(&scope)["confirmed"], 4);
    // Simulate a pre-upgrade unresolved tail. Discovery must not silently
    // opt historical, manually held data into publication at startup.
    f.append(&scope, 4..=4);
    change_saved(&f, &scope, |s| {
        s.as_object_mut().unwrap().remove("finished_through");
    });
    f.restart();
    assert!(!candidate_scopes(&f.store).unwrap().contains(&scope));
    assert_eq!(f.visit(&scope).unwrap(), Next::Idle);
    assert_eq!(f.cloud()["logs"], 4);
}

#[test]
fn lagging_or_sampled_history_neither_advances_nor_repeats_the_window() {
    let mut f = Fixture::new(json!({"index_lag":1}));
    let scope = f.scope("train");
    f.append(&scope, 1..=4);
    assert_eq!(f.visit(&scope).unwrap(), Next::Verify);
    assert_eq!(f.cloud()["logs"], 4);
    assert_eq!(f.status(&scope)["confirmed"], 0);
    assert_eq!(f.status(&scope)["display_confirmed"], 0);
    f.restart();
    f.append(&scope, 5..=6);
    f.succeed(&scope);
    f.edit_cloud(|data| {
        data["index_lag"] = json!(0);
        data["short_page"] = json!(true);
    });
    assert_eq!(f.visit(&scope).unwrap(), Next::Verify);
    change_saved(&f, &scope, |s| s["pending"]["issued"] = json!(0));
    let error = f.visit(&scope).unwrap_err();
    assert!(matches!(
        error,
        Error::Publication("WANDB_HISTORY_NOT_READY")
    ));
    record_failure(&f.store, &scope, &mut f.session, &error);
    assert_eq!(f.status(&scope)["error"], "WANDB_HISTORY_NOT_READY");
    assert_eq!(f.status(&scope)["confirmed"], 0);
    assert_eq!(f.cloud()["logs"], 4);
    assert_eq!(f.cloud()["finishes"], 0);
    f.edit_cloud(|data| data["short_page"] = json!(false));
    assert_eq!(f.visit(&scope).unwrap(), Next::More);
    assert_eq!(f.status(&scope)["confirmed"], 4);
    until_finished(&mut f, &scope);
    assert_eq!(f.cloud()["logs"], 7);
    f.assert_each_record_once(&scope, 6);
}

#[test]
fn accepted_batch_with_internal_loss_repairs_the_hole_and_keeps_the_suffix() {
    for compact_steps in [true, false] {
        let mut f = Fixture::new(json!({"index_lag":1}));
        let scope = f.scope("train");
        f.append(&scope, 1..=5);
        assert_eq!(f.visit(&scope).unwrap(), Next::Verify);
        f.restart();
        let id = f.status(&scope)["wandb_id"].as_str().unwrap().to_owned();
        f.edit_cloud(|data| {
            data["index_lag"] = json!(0);
            let history = data["runs"][&id]["history"].as_array_mut().unwrap();
            history.remove(2);
            if compact_steps {
                for (i, row) in history.iter_mut().enumerate() {
                    row["_step"] = json!(i);
                }
            }
        });
        expire_window(&mut f, &scope);
        f.restart();
        settle(&mut f, &scope);
        assert_eq!(f.cloud()["logs"], 6);
        assert_eq!(f.status(&scope)["confirmed"], 5);
        assert_eq!(f.rows(&scope).last().unwrap()["ml_expd/sequence"], 3);
        f.assert_each_record_once(&scope, 5);
        // The next window after a restart must use the real physical step,
        // including when the previous tail had a hole.
        f.restart();
        f.append(&scope, 6..=6);
        settle(&mut f, &scope);
        f.assert_each_record_once(&scope, 6);
    }
}

#[test]
fn another_scope_sharing_the_run_cannot_confirm_an_identical_event() {
    let mut f = Fixture::new(json!({"index_lag":1}));
    let scope = f.scope("train");
    f.append(&scope, 1..=2);
    assert_eq!(f.visit(&scope).unwrap(), Next::Verify);
    let id = f.status(&scope)["wandb_id"].as_str().unwrap().to_owned();
    f.edit_cloud(|data| {
        data["index_lag"] = json!(0);
        data["runs"][&id]["history"][0]["ml_expd/scope"] = json!("sibling");
    });
    assert_eq!(f.visit(&scope).unwrap(), Next::Verify);
    assert_eq!(f.status(&scope)["confirmed"], 0);
    assert_eq!(f.state(&scope)["pending"]["seen"], json!([2]));
    expire_window(&mut f, &scope);
    settle(&mut f, &scope);
    assert_eq!(f.status(&scope)["confirmed"], 2);
    assert_eq!(f.cloud()["logs"], 3);
    let rows = f.rows(&scope);
    assert_eq!(rows[2]["ml_expd/scope"], scope);
    assert_eq!(rows[2]["ml_expd/sequence"], 1);
}

#[test]
fn an_unavailable_read_or_a_conflicting_identity_never_authorizes_replay() {
    let mut f = Fixture::new(json!({"read_failure":true}));
    let scope = f.scope("train");
    f.append(&scope, 1..=3);
    assert!(matches!(
        f.visit(&scope),
        Err(Error::SdkRequest("WANDB_REMOTE_READ_FAILED"))
    ));
    let id = f.status(&scope)["wandb_id"].as_str().unwrap().to_owned();
    f.restart();
    f.edit_cloud(|data| {
        data["read_failure"] = json!(false);
        data["runs"][&id]["history"][1]["ml_expd/event_id"] = json!("other");
    });
    assert!(matches!(
        f.visit(&scope),
        Err(Error::Publication("WANDB_HISTORY_CONFLICT"))
    ));
    assert_eq!(f.status(&scope)["confirmed"], 0);
    assert_eq!(f.cloud()["logs"], 3);
    f.edit_cloud(|data| data["runs"][&id]["history"][1]["ml_expd/event_id"] = json!("m2"));
    settle(&mut f, &scope);
    assert_eq!(f.cloud()["logs"], 3);
    f.assert_each_record_once(&scope, 3);
}

#[test]
fn summary_failure_after_the_last_row_recovers_without_repeating_history() {
    let mut f = Fixture::new(json!({"fail_summary":true}));
    let scope = f.scope("train");
    f.append(&scope, 1..=3);
    f.succeed(&scope);
    assert!(matches!(
        f.visit(&scope),
        Err(Error::SdkRequest("WANDB_WRITE_FAILED"))
    ));
    assert_eq!(f.status(&scope)["confirmed"], 0);
    f.restart();
    assert_eq!(f.visit(&scope).unwrap(), Next::More);
    assert_eq!(f.status(&scope)["confirmed"], 4);
    assert_eq!(f.status(&scope)["display_confirmed"], 0);
    until_finished(&mut f, &scope);
    assert_eq!(f.status(&scope)["display_confirmed"], 4);
    assert_eq!(f.cloud()["logs"], 4);
    let id = f.status(&scope)["wandb_id"].as_str().unwrap().to_owned();
    assert_eq!(f.cloud()["runs"][&id]["summary"]["loss"], 0.75);
    f.assert_each_record_once(&scope, 3);
}

#[test]
fn model_publish_decisions() {
    let graph = crate::model::graph("Publish");
    for case in graph.iter().filter(|c| c.state["state"] == "Idle") {
        let next = publication::next(&Progress {
            cursor: case.state["wb"].as_i64().unwrap(),
            total: case.state["last"].as_i64().unwrap(),
            display_current: true,
            terminal: true,
            finished: true,
        });
        assert_eq!(next == Step::Send, case.allows("Reserve"), "{case:?}");
        assert_eq!(next == Step::Idle, case.allows("Stay"), "{case:?}");
    }
}

#[test]
fn model_publish_replays() {
    let graph = crate::model::graph("Publish");
    for idle in graph.iter().filter(|c| c.allows("Reserve")) {
        let cursor = idle.state["wb"].as_u64().unwrap();
        let total = idle.state["last"].as_u64().unwrap();
        let pending = idle.step(&graph, "Reserve");
        let sent = pending.step(&graph, "Send");
        // Deliver one row, lose visibility, then restart. Exercise failures
        // both before and after closing the writer and waiting for indexing.
        for flush in [false, true] {
            let mut f = Fixture::new(json!({}));
            let scope = f.scope("train");
            if cursor > 0 {
                f.append(&scope, 1..=cursor);
                settle(&mut f, &scope);
            }
            f.session.batch = 1;
            f.edit_cloud(|data| data["index_lag"] = json!(1));
            f.append(&scope, cursor + 1..=total);
            assert_eq!(f.visit(&scope).unwrap(), Next::Verify);
            assert_eq!(f.status(&scope)["confirmed"], sent.state["wb"]);
            assert_eq!(f.state(&scope)["pending"]["through"], cursor + 1);
            assert_eq!(f.cloud()["logs"], cursor + 1);
            let id = f.status(&scope)["wandb_id"].as_str().unwrap().to_owned();
            let row = f.rows(&scope).last().unwrap().clone();
            f.restart();
            f.edit_cloud(|data| data["index_lag"] = json!(0));
            let check = if flush {
                f.edit_cloud(|data| {
                    data["runs"][&id]["history"].as_array_mut().unwrap().pop();
                });
                expire_window(&mut f, &scope);
                f.restart();
                sent.step(&graph, "Flush")
            } else {
                sent
            };

            f.edit_cloud(|data| data["read_failure"] = json!(true));
            assert!(matches!(
                f.visit(&scope),
                Err(Error::SdkRequest("WANDB_REMOTE_READ_FAILED"))
            ));
            let unreadable = check.step(&graph, "Unreadable");
            assert_eq!(f.status(&scope)["confirmed"], unreadable.state["wb"]);
            assert_eq!(f.cloud()["logs"], cursor + 1);
            f.edit_cloud(|data| data["read_failure"] = json!(false));

            if flush {
                // Only a stable absence after a flush permits a second log.
                let retry = unreadable.step(&graph, "StableMissing");
                assert_eq!(f.visit(&scope).unwrap(), Next::More);
                assert_eq!(f.cloud()["logs"], cursor + 2);
                let matched = retry.step(&graph, "Send").step(&graph, "ReadMatching");
                assert_eq!(
                    f.status(&scope)["confirmed"],
                    matched.step(&graph, "Advance").state["wb"]
                );
            } else {
                f.edit_cloud(|data| {
                    data["runs"][&id]["history"][cursor as usize]["ml_expd/event_id"] =
                        json!("foreign");
                });
                assert!(matches!(
                    f.visit(&scope),
                    Err(Error::Publication("WANDB_HISTORY_CONFLICT"))
                ));
                let blocked = unreadable.step(&graph, "Conflict");
                assert_eq!(blocked.state["state"], "Blocked");
                assert_eq!(f.status(&scope)["confirmed"], blocked.state["wb"]);
                assert_eq!(f.cloud()["logs"], cursor + 1);
                // Restart against corrected remote evidence for the original window.
                f.restart();
                f.edit_cloud(|data| data["runs"][&id]["history"][cursor as usize] = row);
                let matched = sent.step(&graph, "ReadMatching");
                assert_eq!(f.visit(&scope).unwrap(), Next::More);
                assert_eq!(
                    f.status(&scope)["confirmed"],
                    matched.step(&graph, "Advance").state["wb"]
                );
                assert_eq!(f.cloud()["logs"], cursor + 1);
            }
            settle(&mut f, &scope);
            f.assert_each_record_once(&scope, total);
            assert_eq!(f.cloud()["logs"], total + u64::from(flush));
            let caught_up = graph
                .iter()
                .find(|c| {
                    c.state["state"] == "Idle" && c.state["last"] == total && c.state["wb"] == total
                })
                .unwrap();
            assert_eq!(f.status(&scope)["confirmed"], caught_up.state["wb"]);
            if caught_up.allows("LateEval") {
                let late = caught_up.step(&graph, "LateEval");
                let last = late.state["last"].as_u64().unwrap();
                f.append(&scope, total + 1..=last);
                assert_eq!(f.status(&scope)["confirmed"], late.state["wb"]);
                assert!(late.allows("Reserve"));
                settle(&mut f, &scope);
                f.assert_each_record_once(&scope, last);
                assert_eq!(f.cloud()["logs"], last + u64::from(flush));
            }
        }
    }
}
