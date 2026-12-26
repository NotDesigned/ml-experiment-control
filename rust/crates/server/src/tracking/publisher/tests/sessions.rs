//! Sessions, earlier states and derived batches.
use super::*;

#[test]
fn a_synced_scope_costs_no_cloud_request_until_its_journal_grows() {
    let mut fixture = Fixture::new(json!({}));
    let scope = fixture.scope("train");
    fixture.append(&scope, 1..=2);
    settle(&mut fixture, &scope);
    let before = fixture.cloud();
    assert_eq!(fixture.visit(&scope).unwrap(), Next::Idle);
    assert_eq!(fixture.cloud(), before);
    fixture.append(&scope, 3..=3);
    assert_eq!(fixture.visit(&scope).unwrap(), Next::More);
    assert_eq!(fixture.cloud()["logs"], 3);
}

#[test]
fn uploads_are_compressed_by_every_sdk_that_can() {
    for old in [false, true] {
        let mut fixture = Fixture::new(json!({"old_sdk":old}));
        let scope = fixture.scope("train");
        fixture.append(&scope, 1..=2);
        settle(&mut fixture, &scope);
        let cloud = fixture.cloud();
        assert_eq!((&cloud["logs"], &cloud["gzip"]), (&json!(2), &json!(!old)));
    }
}

#[test]
fn a_missing_remote_run_is_never_created_by_a_resuming_request() {
    let fixture = Fixture::new(json!({}));
    let mut sdk = Sdk::open(&fixture.runtime.config.python).unwrap();
    let error = sdk
        .call(
            &json!({"operation":"apply","api_key":"never-print",
        "route":{"entity":"fixture","project":"science"},"wandb_id":"missing",
        "scope":{"project":"demo","run":"train","attempt":"attempt-001"},
        "config":{},"resume":"must","definitions":[],"history":[{"loss":1.0}],"display":null}),
            &AtomicBool::new(false),
        )
        .unwrap_err();
    assert!(matches!(
        error,
        Error::SdkRequest("WANDB_REMOTE_RUN_MISSING")
    ));
    assert!(!error.to_string().contains("sensitive"));
    let state = fixture.cloud();
    assert_eq!(state["inits"], 0);
    assert_eq!(state["logs"], 0);
}

#[test]
fn a_name_collision_in_one_history_row_reports_its_own_code() {
    assert!(matches!(
        history_error(tracking::Error::Display("DISPLAY_NAME_CONFLICT")),
        Error::Publication("DISPLAY_NAME_CONFLICT")
    ));
    assert!(matches!(
        history_error(tracking::Error::Display("event payload")),
        Error::Publication("JOURNAL_HISTORY_PROJECTION_INVALID")
    ));
}

#[test]
fn frames_keep_order_never_exceed_the_pipe_bound_and_end_with_the_display() {
    let job = json!({"operation":"apply"});
    let history: Vec<_> = (0..40)
        .map(|index| json!({"index":index,"record":"x".repeat(1024 * 1024)}))
        .collect();
    let display = json!({"set":{"loss":1.0},"delete":[]});
    let frames = Sdk::frames(&job, history, display.clone()).unwrap();
    assert!(frames.len() > 4);
    let mut next = 0;
    for (index, frame) in frames.iter().enumerate() {
        assert!(Sdk::validate_request(frame).is_ok());
        let last = index == frames.len() - 1;
        assert_eq!(
            frame["display"],
            if last { display.clone() } else { Value::Null }
        );
        for record in frame["history"].as_array().unwrap() {
            assert_eq!(record["index"], next);
            next += 1;
        }
    }
    assert_eq!(next, 40);
    let only = Sdk::frames(&job, Vec::new(), display.clone()).unwrap();
    assert_eq!(only.len(), 1);
    assert_eq!(only[0]["history"], json!([]));
    assert_eq!(only[0]["display"], display);
}

/// Exactly what an earlier release saved while it waited to read rows back from
/// W&B history, and while it repaired them.
pub(super) fn legacy_state(sent: Value) -> Value {
    json!({"state":{"confirmed":2,"sent":sent,"display_version":4,"display_through":2,"finished":false},
        "finish_requested":true,"remote_finished":false,"ever_opened":true,
        "history_repair":{"events":{"3":"m3"},"attempted":true,"remote_confirmed":false,
            "attempts":2,"source":"automatic","at":"2026-11-01T00:00:00Z"},
        "repairs":[{"first":1,"last":1,"count":1,"attempts":1,"source":null,"at":null}],
        "duplicate_rows":1})
}

#[test]
fn an_earlier_releases_reserved_and_repairing_states_load_and_move_on() {
    for (phase, error) in [
        ("ACK_PENDING", "REMOTE_ACK_PENDING"),
        ("REPAIR_ACK_PENDING", "REMOTE_REPAIR_ACK_PENDING"),
        ("RECOVERY_SETTLING", "REMOTE_ACK_PENDING"),
    ] {
        let mut fixture = Fixture::new(json!({}));
        let scope = fixture.scope("train");
        fixture.append(&scope, 1..=6);
        fixture.session.batch = 2;
        fixture.visit(&scope).unwrap();
        assert_eq!(fixture.status(&scope)["confirmed"], 2);
        // Rows 3 and 5 were handed to the SDK by the earlier release; 4 was not.
        {
            let guard = fixture.store.guard("demo", "train").unwrap();
            fixture
                .store
                .save_publication_state(
                    &guard,
                    &scope,
                    &legacy_state(json!({"3":"m3","5":"m5"})),
                    phase,
                    Some(error),
                    "2026-11-01T00:00:00Z",
                )
                .unwrap();
        }
        fixture.restart();
        fixture.succeed(&scope);
        until_finished(&mut fixture, &scope);
        let status = fixture.status(&scope);
        assert_eq!(status["status"], "FINISHED");
        assert_eq!(status["confirmed"], 7);
        assert_eq!(status["error"], Value::Null);
        // Row 3 counts as sent; reservations after the gap at 4 do not.
        assert_eq!(fixture.cloud()["logs"], 2 + 4, "{phase}");
        let saved = fixture.state(&scope);
        for gone in [
            "history_repair",
            "repairs",
            "duplicate_rows",
            "finish_requested",
        ] {
            assert!(saved.get(gone).is_none(), "{phase}: {gone}");
        }
        assert!(saved["state"].get("sent").is_none());
        assert_eq!(fixture.cloud()["runs"].as_object().unwrap().len(), 1);
    }
}

#[test]
fn an_earlier_releases_state_with_every_row_reserved_moves_to_synced() {
    let mut fixture = Fixture::new(json!({}));
    let scope = fixture.scope("train");
    fixture.append(&scope, 1..=4);
    fixture.session.batch = 2;
    fixture.visit(&scope).unwrap();
    {
        let guard = fixture.store.guard("demo", "train").unwrap();
        fixture
            .store
            .save_publication_state(
                &guard,
                &scope,
                &legacy_state(json!({"3":"m3","4":"m4"})),
                "ACK_PENDING",
                Some("REMOTE_ACK_PENDING"),
                "2026-11-01T00:00:00Z",
            )
            .unwrap();
    }
    fixture.restart();
    settle(&mut fixture, &scope);
    let status = fixture.status(&scope);
    assert_eq!(status["status"], "SYNCED");
    assert_eq!(status["confirmed"], 4);
    assert_eq!(status["display_confirmed"], 4);
    assert_eq!(fixture.cloud()["logs"], 2, "nothing is sent twice");
}

#[test]
fn a_failed_finish_leaves_no_dead_session_and_the_run_still_ends_finished() {
    let mut fixture = Fixture::new(json!({"finish_failures":1}));
    let scope = fixture.scope("train");
    fixture.append(&scope, 1..=2);
    fixture.succeed(&scope);
    let mut failed = false;
    for _ in 0..10 {
        failed |= fixture.visit(&scope).is_err();
    }
    assert!(failed);
    assert_eq!(fixture.status(&scope)["status"], "FINISHED");
    let id = fixture.status(&scope)["wandb_id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(fixture.cloud()["runs"][&id]["state"], "finished");
    assert_eq!(fixture.cloud()["logs"], 3, "a failed finish resends no row");
    fixture.assert_each_record_once(&scope, 2);
}

#[test]
fn an_incremental_display_is_the_same_document_as_a_full_replay() {
    let fixture = Fixture::new(json!({}));
    let scope = fixture.scope("train");
    fixture.append(&scope, 1..=300);
    let guard = fixture.store.guard("demo", "train").unwrap();
    let mut session = Session::default();
    for through in [10, 11, 280, 300] {
        assert_eq!(
            session
                .display(&fixture.store, &guard, &scope, through)
                .unwrap(),
            fixture.store.display(&guard, &scope, through).unwrap()
        );
    }
    // A smaller window after a larger one rebuilds rather than overstating.
    assert_eq!(
        session.display(&fixture.store, &guard, &scope, 50).unwrap(),
        fixture.store.display(&guard, &scope, 50).unwrap()
    );
}

/// Visit until the publication is finished on W&B, as the publisher thread would.
pub(super) fn until_finished(fixture: &mut Fixture, scope: &str) {
    for _ in 0..12 {
        if fixture.status(scope)["status"] == "FINISHED"
            && fixture.visit(scope).unwrap() == Next::Idle
        {
            return;
        }
        fixture.visit(scope).unwrap();
    }
    panic!("publication did not finish: {}", fixture.status(scope));
}

pub(super) fn exercise_derived_batch(state: &str, remote_state: &str) {
    let mut fixture = Fixture::new(json!({}));
    let scope = fixture.scope("train");
    fixture.append(&scope, 1..=2);
    {
        let guard = fixture.store.guard("demo", "train").unwrap();
        let end = json!({"kind":"lifecycle","data":{"phase":"METRICS_DRAINED","state":state}});
        fixture
            .store
            .append(
                &guard,
                &scope,
                &[Event {
                    event_id: "terminal".into(),
                    payload: end,
                }],
            )
            .unwrap();
    }
    until_finished(&mut fixture, &scope);
    let id = fixture.status(&scope)["wandb_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let before = fixture.cloud();
    assert_eq!(before["runs"][&id]["state"], remote_state);
    assert_eq!(before["finishes"], 1);
    assert!(!candidate_scopes(&fixture.store).unwrap().contains(&scope));

    // Evaluated after the Run ended, at steps before its last training step.
    let text = "{\"name\":\"eval/fid\",\"value\":3.0,\"unit\":\"fid\",\"step\":1}\n\
                {\"name\":\"eval/fid\",\"value\":2.5,\"unit\":\"fid\",\"step\":2}\n";
    let observations =
        ml_exp_core::records::derived_observations(text.as_bytes(), &json!({})).unwrap();
    let sha256 = "a".repeat(64);
    let append = |fixture: &Fixture, at: &str| {
        let guard = fixture.store.guard("demo", "train").unwrap();
        fixture
            .store
            .append_derived(&guard, &scope, &sha256, at, &observations)
            .unwrap()
    };
    let batch = append(&fixture, "2026-11-07T00:00:00Z");
    assert_eq!((batch.first, batch.last, batch.records), (4, 5, 2));
    assert!(candidate_scopes(&fixture.store).unwrap().contains(&scope));
    until_finished(&mut fixture, &scope);

    let status = fixture.status(&scope);
    assert_eq!(status["confirmed"], 5);
    let after = fixture.cloud();
    assert_eq!(
        after["runs"].as_object().unwrap().len(),
        1,
        "the same W&B Run"
    );
    assert_eq!(after["runs"][&id]["state"], remote_state);
    assert_eq!(after["finishes"], 2);
    assert_eq!(after["inits"], before["inits"].as_i64().unwrap() + 2);
    assert_eq!(after["logs"], before["logs"].as_i64().unwrap() + 2);
    let rows = fixture.rows(&scope);
    assert_eq!(rows.len(), 5);
    let derived: Vec<_> = rows
        .iter()
        .filter(|row| row["ml_expd/source"] == "derived")
        .collect();
    assert_eq!(derived.len(), 2);
    for (row, (step, value)) in derived.iter().zip([(1, 3.0), (2, 2.5)]) {
        assert_eq!(row["eval/fid"], value);
        assert_eq!(row["global_step"], step);
        assert_eq!(row["ml_expd/kind"], "derived_metrics");
        assert_eq!(row["ml_expd/derived_sha256"], sha256.as_str());
    }
    assert_eq!(
        rows.iter()
            .filter(|row| row.get("ml_expd/source").is_some())
            .count(),
        2,
        "training rows are not marked"
    );
    assert_eq!(after["runs"][&id]["summary"]["eval/fid"], 2.5);
    assert_eq!(after["runs"][&id]["summary"]["loss"], 0.5);
    fixture.assert_each_record_once(&scope, 2);

    // The same file again publishes nothing and returns the same batch.
    assert_eq!(append(&fixture, "2026-11-08T00:00:00Z"), batch);
    assert_eq!(fixture.visit(&scope).unwrap(), Next::Idle);
    assert!(!candidate_scopes(&fixture.store).unwrap().contains(&scope));
    let repeated = fixture.cloud();
    assert_eq!(repeated["logs"], after["logs"]);
    assert_eq!(repeated["inits"], after["inits"]);
    assert_eq!(repeated["finishes"], 2);
}

#[test]
fn a_derived_batch_reaches_the_same_finished_wandb_run_which_ends_finished_again() {
    exercise_derived_batch("SUCCEEDED", "finished");
}

#[test]
fn a_derived_batch_for_a_failed_run_leaves_its_wandb_run_failed_again() {
    exercise_derived_batch("FAILED", "failed");
}

/// Visit until the scope is synced and idle, with no terminal evidence.
pub(super) fn until_synced(fixture: &mut Fixture, scope: &str) {
    for _ in 0..12 {
        if fixture.status(scope)["status"] == "SYNCED"
            && fixture.visit(scope).unwrap() == Next::Idle
        {
            return;
        }
        fixture.visit(scope).unwrap();
    }
    panic!("publication did not sync: {}", fixture.status(scope));
}
