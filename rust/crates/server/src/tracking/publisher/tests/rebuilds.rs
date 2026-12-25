//! Deleted and rebuilt W&B Runs.
use super::history::change_saved;
use super::*;

/// A preempted or killed job never writes METRICS_DRAINED. Once the provider proves it
/// ended, its W&B Run is finished as failed, with no new row and no invented event.
#[test]
fn a_job_the_provider_ended_finishes_its_wandb_run_as_failed_without_new_rows() {
    let mut fixture = Fixture::new(json!({}));
    let scope = fixture.scope("train");
    fixture.append(&scope, 1..=3);
    {
        let guard = fixture.store.guard("demo", "train").unwrap();
        let running = json!({"kind":"lifecycle","data":{"phase":"TRAINING","state":"RUNNING"}});
        fixture
            .store
            .append(
                &guard,
                &scope,
                &[Event {
                    event_id: "running".into(),
                    payload: running,
                }],
            )
            .unwrap();
    }
    until_synced(&mut fixture, &scope);
    let total = fixture.status(&scope)["total"].clone();
    let id = fixture.status(&scope)["wandb_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let before = fixture.cloud();
    assert_eq!(before["runs"][&id]["state"], "running");
    assert_eq!(before["finishes"], 0);
    // Still running as far as the provider knows: nothing finishes.
    assert_eq!(fixture.visit(&scope).unwrap(), Next::Idle);
    assert_eq!(fixture.cloud()["finishes"], 0);

    let mut finished = false;
    for _ in 0..12 {
        if fixture.status(&scope)["status"] == "FINISHED"
            && fixture.visit_ended(&scope, "PREEMPTED").unwrap() == Next::Idle
        {
            finished = true;
            break;
        }
        fixture.visit_ended(&scope, "PREEMPTED").unwrap();
    }
    assert!(finished, "{}", fixture.status(&scope));
    let after = fixture.cloud();
    assert_eq!(after["runs"][&id]["state"], "failed");
    assert_eq!(after["finishes"], 1);
    assert_eq!(after["logs"], before["logs"], "no row is sent again");
    let status = fixture.status(&scope);
    assert_eq!(status["total"], total, "no event is invented");
    assert_eq!(status["confirmed"], total);
    assert!(!candidate_scopes(&fixture.store).unwrap().contains(&scope));
    // Finished: later visits cost nothing.
    assert_eq!(
        fixture.visit_ended(&scope, "PREEMPTED").unwrap(),
        Next::Idle
    );
    assert_eq!(fixture.cloud()["finishes"], 1);
    fixture.assert_each_record_once(&scope, 3);
}

/// A person deleted the W&B Run. The publisher never recreates it: once W&B has said so
/// for a day the scope stops, and later visits make no W&B request.
#[test]
fn a_deleted_wandb_run_is_never_recreated_and_its_scope_stops() {
    let mut fixture = Fixture::new(json!({}));
    let scope = fixture.scope("train");
    fixture.append(&scope, 1..=2);
    until_synced(&mut fixture, &scope);
    let id = fixture.status(&scope)["wandb_id"]
        .as_str()
        .unwrap()
        .to_owned();
    fixture.append(&scope, 3..=3);
    fixture.restart();
    fixture.edit_cloud(|data| {
        data["runs"].as_object_mut().unwrap().remove(&id);
    });
    let before = fixture.cloud();
    let error = fixture.visit(&scope).unwrap_err();
    assert!(matches!(
        error,
        Error::SdkRequest("WANDB_REMOTE_RUN_MISSING")
    ));
    record_failure(&fixture.store, &scope, &mut fixture.session, &error);
    let status = fixture.status(&scope);
    assert_eq!(status["status"], "RETRY_PENDING");
    assert_eq!(status["error"], "WANDB_REMOTE_RUN_MISSING");
    assert!(candidate_scopes(&fixture.store).unwrap().contains(&scope));
    change_saved(&fixture, &scope, |state| {
        let since = state["missing_since"].as_u64().unwrap();
        state["missing_since"] = json!(since - ended::MISSING_FOR);
    });
    assert_eq!(fixture.visit(&scope).unwrap(), Next::Idle);
    let status = fixture.status(&scope);
    assert_eq!(status["status"], "REMOTE_RUN_MISSING");
    assert_eq!(status["error"], "WANDB_REMOTE_RUN_MISSING");
    assert_eq!(status["confirmed"], 2);
    assert!(!candidate_scopes(&fixture.store).unwrap().contains(&scope));
    for _ in 0..3 {
        assert_eq!(fixture.visit(&scope).unwrap(), Next::Idle);
        assert_eq!(
            fixture.visit_ended(&scope, "PREEMPTED").unwrap(),
            Next::Idle
        );
    }
    fixture.restart();
    assert_eq!(fixture.visit(&scope).unwrap(), Next::Idle);
    let after = fixture.cloud();
    assert!(after["runs"].get(&id).is_none(), "never recreated");
    assert_eq!(after["inits"], before["inits"]);
    assert_eq!(after["logs"], before["logs"]);
    assert_eq!(after["finishes"], before["finishes"]);
    assert_eq!(fixture.status(&scope)["status"], "REMOTE_RUN_MISSING");
}

/// The SDK gives the same answer while the key cannot see the project. Once it can, the
/// scope goes on where it was.
#[test]
fn a_wandb_run_that_is_visible_again_continues_from_its_cursor() {
    let mut fixture = Fixture::new(json!({}));
    let scope = fixture.scope("train");
    fixture.append(&scope, 1..=2);
    until_synced(&mut fixture, &scope);
    let id = fixture.status(&scope)["wandb_id"]
        .as_str()
        .unwrap()
        .to_owned();
    fixture.append(&scope, 3..=3);
    fixture.restart();
    let hidden = fixture.cloud()["runs"][&id].clone();
    fixture.edit_cloud(|data| {
        data["runs"].as_object_mut().unwrap().remove(&id);
    });
    for _ in 0..2 {
        assert!(fixture.visit(&scope).is_err());
    }
    assert!(fixture.state(&scope)["missing_since"].is_u64());
    fixture.edit_cloud(|data| data["runs"][&id] = hidden);
    settle(&mut fixture, &scope);
    assert!(fixture.state(&scope).get("missing_since").is_none());
    assert_eq!(fixture.status(&scope)["confirmed"], 3);
    fixture.assert_each_record_once(&scope, 3);
}

pub(super) const EXCLUDED: &str = "loss/old\neval/old\n\nnever/seen\n";

/// Each step writes `loss` and, in a row of its own, the name the client wants gone.
pub(super) fn append_named(fixture: &Fixture, scope: &str, steps: std::ops::RangeInclusive<u64>) {
    let guard = fixture.store.guard("demo", "train").unwrap();
    let mut events = Vec::new();
    for step in steps {
        for (id, name) in [("m", "loss"), ("o", "loss/old")] {
            events.push(Event {
                event_id: format!("{id}{step}"),
                payload: normalized_metric(
                    &json!({"name":name,"unit":"nats/token","step":step,"value":step as f64 / 4.0}),
                    &json!({}),
                )
                .unwrap(),
            });
        }
    }
    fixture.store.append(&guard, scope, &events).unwrap();
}

pub(super) fn append_derived_text(fixture: &Fixture, scope: &str, text: &str) {
    use sha2::{Digest, Sha256};
    let guard = fixture.store.guard("demo", "train").unwrap();
    let observations =
        ml_exp_core::records::derived_observations(text.as_bytes(), &json!({})).unwrap();
    let sha256 = format!("{:x}", Sha256::digest(text.as_bytes()));
    fixture
        .store
        .append_derived(
            &guard,
            scope,
            &sha256,
            "2026-11-07T00:00:00Z",
            &observations,
        )
        .unwrap();
}

/// What the HTTP route stores for one exclusion list.
pub(super) fn rebuild_with(
    fixture: &Fixture,
    scope: &str,
    names: &str,
    provider_ended: bool,
) -> crate::records::Result<(crate::records::WandbRebuild, bool)> {
    use sha2::{Digest, Sha256};
    let guard = fixture.store.guard("demo", "train").unwrap();
    let sha256 = format!("{:x}", Sha256::digest(names.as_bytes()));
    fixture.store.rebuild_wandb(
        &guard,
        scope,
        &sha256,
        names,
        "2026-11-07T12:00:00Z",
        provider_ended,
    )
}

pub(super) fn end(fixture: &Fixture, scope: &str, state: &str) {
    let guard = fixture.store.guard("demo", "train").unwrap();
    let end = json!({"kind":"lifecycle","data":{"phase":"METRICS_DRAINED","state":state}});
    fixture
        .store
        .append(
            &guard,
            scope,
            &[Event {
                event_id: "terminal".into(),
                payload: end,
            }],
        )
        .unwrap();
}

/// A finished Attempt whose old W&B Run holds `loss/old` and `eval/old`.
pub(super) fn finished_with_old_names(state: &str, flags: Value) -> (Fixture, String, String) {
    let mut fixture = Fixture::new(flags);
    let scope = fixture.scope("train");
    append_named(&fixture, &scope, 1..=4);
    end(&fixture, &scope, state);
    until_finished(&mut fixture, &scope);
    append_derived_text(
        &fixture,
        &scope,
        "{\"name\":\"eval/fid\",\"value\":3.0,\"unit\":\"fid\",\"step\":1}\n\
         {\"name\":\"eval/old\",\"value\":9.0,\"unit\":\"fid\",\"step\":1}\n\
         {\"name\":\"eval/fid\",\"value\":2.5,\"unit\":\"fid\",\"step\":2}\n",
    );
    until_finished(&mut fixture, &scope);
    let old = fixture.status(&scope)["wandb_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let cloud = fixture.cloud();
    assert!(cloud["runs"][&old]["summary"].get("loss/old").is_some());
    (fixture, scope, old)
}

/// Every sequence once on `rows`, and no trace of an excluded name.
pub(super) fn assert_rebuilt_rows(rows: &[Value], total: i64) {
    let mut sequences: Vec<_> = rows
        .iter()
        .map(|row| row["ml_expd/sequence"].as_i64().unwrap())
        .collect();
    sequences.sort();
    assert_eq!(sequences, (1..=total).collect::<Vec<_>>());
    for row in rows {
        for name in ["loss/old", "eval/old"] {
            assert!(row.get(name).is_none(), "{row}");
            assert!(!row.to_string().contains(name), "{row}");
        }
    }
    let count = |name: &str| rows.iter().filter(|row| row.get(name).is_some()).count();
    assert_eq!(count("loss"), 4);
    assert_eq!(count("eval/fid"), 2);
    // A row whose only metric was excluded keeps its sequence and identity.
    let empty = rows
        .iter()
        .find(|row| row["ml_expd/event_id"] == "o1")
        .unwrap();
    assert_eq!(empty["ml_expd/kind"], "metrics");
    assert_eq!(
        empty
            .as_object()
            .unwrap()
            .keys()
            .filter(|key| !key.starts_with("ml_expd/") && *key != "_step")
            .count(),
        0
    );
}

pub(super) fn exercise_rebuild(state: &str, remote_state: &str) {
    let (mut fixture, scope, old) = finished_with_old_names(state, json!({}));
    let before = fixture.cloud();
    let total = fixture.status(&scope)["total"].as_i64().unwrap();
    assert_eq!(total, 12);
    let training = {
        let guard = fixture.store.guard("demo", "train").unwrap();
        fixture
            .store
            .metric_records_bounded(&guard, "attempt-001", usize::MAX, usize::MAX)
            .unwrap()
    };

    let (rebuild, created) = rebuild_with(&fixture, &scope, EXCLUDED, false).unwrap();
    assert!(created);
    assert_eq!(rebuild.previous_wandb_id, old);
    assert_ne!(rebuild.wandb_id, old);
    let document = rebuild.document();
    assert_eq!(document["status"], "PUBLISHING");
    assert_eq!(document["names"], 3);
    assert_eq!(document["excluded"], json!({"eval/old":1,"loss/old":4}));
    assert_eq!(document["excluded_observations"], 5);
    assert_eq!(document["unmatched_names"], json!(["never/seen"]));
    assert_eq!(document["emptied_rows"], 5);
    assert_eq!(document["previous_wandb_run_deleted"], false);
    let status = fixture.status(&scope);
    assert_eq!(status["wandb_id"], rebuild.wandb_id.as_str());
    assert_eq!(status["confirmed"], 0);
    assert!(candidate_scopes(&fixture.store).unwrap().contains(&scope));
    // The scope is still the same scope to every writer.
    {
        let guard = fixture.store.guard("demo", "train").unwrap();
        assert_eq!(fixture.store.scope(&guard, "attempt-001").unwrap(), scope);
    }

    until_finished(&mut fixture, &scope);
    let after = fixture.cloud();
    let new = &after["runs"][&rebuild.wandb_id];
    assert_eq!(new["state"], remote_state);
    assert_eq!(new["name"], "train");
    assert_eq!(after["runs"][&old]["name"], "train");
    assert_eq!(after["runs"].as_object().unwrap().len(), 2);
    // The old W&B Run was not opened, written or finished again.
    assert_eq!(after["runs"][&old], before["runs"][&old]);
    assert_eq!(after["finishes"], before["finishes"].as_i64().unwrap() + 1);
    let rows = fixture.rows(&scope);
    assert_eq!(rows.len() as i64, total);
    assert_eq!(
        after["logs"],
        before["logs"].as_i64().unwrap() + total,
        "each row is sent once"
    );
    assert_rebuilt_rows(&rows, total);
    for name in ["loss/old", "eval/old"] {
        assert!(new["summary"].get(name).is_none());
        assert!(new["definitions"].get(name).is_none());
    }
    assert_eq!(new["summary"]["loss"], 1.0);
    assert_eq!(new["summary"]["eval/fid"], 2.5);
    let finished = fixture.status(&scope);
    assert_eq!(finished["status"], "FINISHED");
    assert_eq!(finished["confirmed"], total);
    assert!(!candidate_scopes(&fixture.store).unwrap().contains(&scope));
    {
        let guard = fixture.store.guard("demo", "train").unwrap();
        let rebuilds = fixture.store.wandb_rebuilds(&guard, &scope).unwrap();
        assert_eq!(rebuilds.len(), 1);
        assert_eq!(rebuilds[0].document()["status"], "FINISHED");
        // The journal still holds every excluded record.
        assert_eq!(
            fixture
                .store
                .metric_records_bounded(&guard, "attempt-001", usize::MAX, usize::MAX)
                .unwrap(),
            training
        );
    }

    // The same list again is the same rebuild: nothing is sent or opened.
    let (again, created) = rebuild_with(&fixture, &scope, EXCLUDED, false).unwrap();
    assert!(!created);
    assert_eq!(again.wandb_id, rebuild.wandb_id);
    assert_eq!(fixture.visit(&scope).unwrap(), Next::Idle);
    let repeated = fixture.cloud();
    assert_eq!(repeated["logs"], after["logs"]);
    assert_eq!(repeated["inits"], after["inits"]);

    // A later derived batch goes to the new W&B Run only.
    append_derived_text(
        &fixture,
        &scope,
        "{\"name\":\"eval/late\",\"value\":1.5,\"unit\":\"fid\",\"step\":4}\n\
         {\"name\":\"eval/old\",\"value\":8.0,\"unit\":\"fid\",\"step\":4}\n",
    );
    until_finished(&mut fixture, &scope);
    let late = fixture.cloud();
    assert_eq!(late["runs"][&old], before["runs"][&old]);
    assert_eq!(late["runs"][&rebuild.wandb_id]["state"], remote_state);
    let rows = fixture.rows(&scope);
    assert_eq!(rows.len() as i64, total + 2);
    assert_eq!(
        rows.iter()
            .filter(|row| row.get("eval/late").is_some())
            .count(),
        1
    );
    assert!(rows.iter().all(|row| !row.to_string().contains("eval/old")));

    // Another list starts from the current id, never from the old one.
    let (second, created) = rebuild_with(&fixture, &scope, "eval/late\n", false).unwrap();
    assert!(created);
    assert_eq!(second.ordinal, 2);
    assert_eq!(second.previous_wandb_id, rebuild.wandb_id);
    assert!(![old.as_str(), rebuild.wandb_id.as_str()].contains(&second.wandb_id.as_str()));
    // A third list waits until that publication has finished.
    assert!(matches!(
        rebuild_with(&fixture, &scope, "loss\n", false),
        Err(crate::records::Error::RebuildNotFinished)
    ));
    // The list in progress repeats as itself.
    assert!(
        !rebuild_with(&fixture, &scope, "eval/late\n", false)
            .unwrap()
            .1
    );
}

#[test]
fn a_rebuild_publishes_a_new_finished_wandb_run_without_the_excluded_names() {
    exercise_rebuild("SUCCEEDED", "finished");
}

#[test]
fn a_rebuild_of_a_failed_run_ends_its_new_wandb_run_failed() {
    exercise_rebuild("FAILED", "failed");
}
