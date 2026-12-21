use super::*;
use ml_exp_core::records::{Event, normalized_metric};
use std::{fs, os::unix::fs::PermissionsExt};

/// A journal, a fake W&B and a publisher session, as one restartable test Run.
struct Fixture {
    root: tempfile::TempDir,
    cloud: std::path::PathBuf,
    runtime: Runtime,
    store: Store,
    session: Session,
    flag: AtomicBool,
}
impl Fixture {
    fn new(cloud_flags: Value) -> Self {
        let root = tempfile::tempdir().unwrap();
        let cloud = root.path().join("cloud.json");
        let mut data = json!({"runs":{},"inits":0,"logs":0,"finishes":0});
        data.as_object_mut()
            .unwrap()
            .extend(cloud_flags.as_object().unwrap().clone());
        fs::write(&cloud, data.to_string()).unwrap();
        fs::write(root.path().join("fake_sdk.py"), include_str!("fake_sdk.py")).unwrap();
        let wrapper = root.path().join("python");
        fs::write(&wrapper,format!("#!/usr/bin/python3\nimport sys,os\nsys.path.insert(0,{root:?})\nos.environ['TEST_CLOUD']={cloud:?}\nimport fake_sdk\nsys.modules['wandb']=fake_sdk\nexec(compile(sys.argv[4],'<sdk>','exec'),{{'__name__':'__main__'}})\n",root=root.path().to_str().unwrap(),cloud=cloud.to_str().unwrap())).unwrap();
        fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o700)).unwrap();
        let runtime = Runtime {
            config: super::super::Config {
                schema_version: 1,
                python: wrapper,
                api_key_file: root.path().join("unused"),
                entity: Some("fixture".into()),
                project: None,
                enabled: true,
            },
            key: "never-print".into(),
            routing: Default::default(),
            diagnostic: None,
        };
        let store = Store::open(root.path(), "0123456789abcdef0123456789abcdef").unwrap();
        Self {
            root,
            cloud,
            runtime,
            store,
            session: Session::default(),
            flag: AtomicBool::new(false),
        }
    }
    fn scope(&self, run: &str) -> String {
        let guard = self.store.guard("demo", run).unwrap();
        self.store
            .bind(
                &guard,
                &json!({"enabled":true,"entity":"fixture","project":"science"}),
                &json!({"ml_expd":{"run_id":run}}),
            )
            .unwrap();
        self.store.scope(&guard, "attempt-001").unwrap()
    }
    fn append(&self, scope: &str, steps: std::ops::RangeInclusive<u64>) {
        let parsed = Scope::parse(scope).unwrap();
        let guard = self.store.guard("demo", &parsed.run).unwrap();
        let events: Vec<_> = steps
            .map(|step| Event {
                event_id: format!("m{step}"),
                payload: normalized_metric(
                    &json!({"name":"loss","unit":"nats/token","step":step,"value":step as f64 / 4.0}),
                    &json!({}),
                )
                .unwrap(),
            })
            .collect();
        self.store.append(&guard, scope, &events).unwrap();
    }
    fn succeed(&self, scope: &str) {
        let parsed = Scope::parse(scope).unwrap();
        let guard = self.store.guard("demo", &parsed.run).unwrap();
        self.store.append(&guard,scope,&[Event{event_id:"terminal".into(),payload:json!({"kind":"lifecycle","data":{"phase":"METRICS_DRAINED","state":"SUCCEEDED"}})}]).unwrap();
    }
    /// The server restarts: the SDK child dies and nothing in memory survives.
    fn restart(&mut self) {
        self.session = Session::default();
    }
    fn visit(&mut self, scope: &str) -> Result<Next> {
        publish_bound(
            &self.store,
            &self.runtime,
            &mut self.session,
            scope,
            &self.flag,
        )
    }
    /// A visit once the provider has proven the Attempt ended in `state`.
    fn visit_ended(&mut self, scope: &str, state: &str) -> Result<Next> {
        publish_ended(
            &self.store,
            &self.runtime,
            &mut self.session,
            scope,
            Some(state),
            &self.flag,
        )
    }
    fn status(&self, scope: &str) -> Value {
        let parsed = Scope::parse(scope).unwrap();
        let guard = self.store.guard("demo", &parsed.run).unwrap();
        self.store.scope_status(&guard, scope).unwrap().unwrap()
    }
    fn state(&self, scope: &str) -> Value {
        let parsed = Scope::parse(scope).unwrap();
        let guard = self.store.guard("demo", &parsed.run).unwrap();
        self.store
            .publication_state(&guard, scope)
            .unwrap()
            .unwrap()
    }
    fn cloud(&self) -> Value {
        serde_json::from_slice(&fs::read(&self.cloud).unwrap()).unwrap()
    }
    fn edit_cloud(&self, edit: impl FnOnce(&mut Value)) {
        let mut data = self.cloud();
        edit(&mut data);
        fs::write(&self.cloud, data.to_string()).unwrap();
    }
    fn rows(&self, scope: &str) -> Vec<Value> {
        let id = self.status(scope)["wandb_id"].as_str().unwrap().to_owned();
        self.cloud()["runs"][&id]["history"]
            .as_array()
            .unwrap()
            .clone()
    }
    /// Each journal record must be on W&B once, exact, on a rising physical step.
    fn assert_each_record_once(&self, scope: &str, steps: u64) {
        let rows = self.rows(scope);
        let physical: Vec<_> = rows.iter().map(|r| r["_step"].as_i64().unwrap()).collect();
        assert!(physical.windows(2).all(|pair| pair[0] < pair[1]));
        for step in 1..=steps {
            let row: Vec<_> = rows
                .iter()
                .filter(|r| r["ml_expd/event_id"] == format!("m{step}"))
                .collect();
            assert_eq!(row.len(), 1, "record {step} must appear exactly once");
            assert_eq!(row[0]["ml_expd/sequence"], step);
            assert_eq!(row[0]["loss"], step as f64 / 4.0);
            assert_eq!(row[0]["global_step"], step);
            assert!(
                row[0]["ml_expd/record"]
                    .as_str()
                    .unwrap()
                    .contains("nats/token")
            );
        }
        assert_eq!(self.cloud().get("dropped"), None);
    }
}

/// Visit until the scope has nothing left to do now.
fn settle(fixture: &mut Fixture, scope: &str) {
    for _ in 0..32 {
        if fixture.visit(scope).unwrap() == Next::Idle {
            return;
        }
    }
    panic!("publication did not settle: {}", fixture.status(scope));
}

#[test]
fn filtered_observations_stay_in_the_journal_only() {
    let mut fixture = Fixture::new(json!({}));
    let scope = {
        let guard = fixture.store.guard("demo", "private").unwrap();
        fixture
            .store
            .bind(
                &guard,
                &json!({"enabled":true,"entity":"fixture","project":"science"}),
                &json!({"ml_expd":{"run_id":"private","display":{"loss":{"publish":false}}}}),
            )
            .unwrap();
        fixture.store.scope(&guard, "attempt-001").unwrap()
    };
    fixture.append(&scope, 1..=2);
    fixture.visit(&scope).unwrap();
    let status = fixture.status(&scope);
    assert_eq!(status["confirmed"], 2);
    let id = status["wandb_id"].as_str().unwrap();
    assert!(fixture.cloud()["runs"][id]["summary"].get("loss").is_none());
    let rows = fixture.rows(&scope);
    assert_eq!(rows.len(), 2);
    assert!(!rows[0].to_string().contains("loss"));
    let guard = fixture.store.guard("demo", "private").unwrap();
    assert_eq!(
        fixture.store.events(&guard, &scope, 0, 2).unwrap()[0].payload["observations"][0]["name"],
        "loss"
    );
}

#[test]
fn rows_are_sent_once_in_order_and_the_run_finishes() {
    let mut fixture = Fixture::new(json!({}));
    let scope = fixture.scope("train");
    fixture.append(&scope, 1..=4);
    // The fake cloud exposes the whole batch immediately.
    assert_eq!(fixture.visit(&scope).unwrap(), Next::More);
    assert_eq!(fixture.cloud()["logs"], 4);
    let status = fixture.status(&scope);
    assert_eq!(status["confirmed"], 4);
    assert_eq!(status["status"], "SYNCED");
    assert_eq!(status["display_version"], tracking::DISPLAY_VERSION);
    settle(&mut fixture, &scope);
    assert_eq!(fixture.cloud()["finishes"], 0, "a running Run stays open");
    let id = fixture.status(&scope)["wandb_id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(fixture.cloud()["runs"][&id]["summary"]["loss"], 1.0);
    // A summary key that no observation in this journal names belongs to the
    // caller, so publication leaves it alone.
    fixture.edit_cloud(|data| data["runs"][&id]["summary"]["curves/client-owned"] = json!(123.0));
    fixture.append(&scope, 5..=6);
    fixture.succeed(&scope);
    until_finished(&mut fixture, &scope);
    let status = fixture.status(&scope);
    assert_eq!(status["confirmed"], 7);
    assert_eq!(status["status"], "FINISHED");
    let cloud = fixture.cloud();
    assert_eq!(cloud["logs"], 7);
    assert_eq!(cloud["finishes"], 1);
    assert_eq!(cloud["inits"], 1, "one session for the whole Run");
    assert_eq!(cloud["runs"][&id]["state"], "finished");
    assert_eq!(cloud["runs"][&id]["summary"]["loss"], 1.5);
    assert_eq!(cloud["runs"][&id]["summary"]["curves/client-owned"], 123.0);
    fixture.assert_each_record_once(&scope, 6);
    let sequences: Vec<_> = fixture
        .rows(&scope)
        .iter()
        .map(|row| row["ml_expd/sequence"].as_i64().unwrap())
        .collect();
    assert_eq!(sequences, (1..=7).collect::<Vec<_>>());
    let saved = fixture.state(&scope);
    assert_eq!(saved["remote_finished"], true);
    assert!(
        !fs::read(fixture.store.path())
            .unwrap()
            .windows(b"never-print".len())
            .any(|w| w == b"never-print")
    );
    assert!(
        !fs::read_to_string(&fixture.cloud)
            .unwrap()
            .contains("never-print")
    );
}

#[test]
fn a_send_error_retries_only_the_rows_absent_from_the_cloud() {
    // The first row of the batch fails: nothing was logged, so nothing repeats.
    let mut fixture = Fixture::new(json!({"fail_logs":[1]}));
    let scope = fixture.scope("train");
    fixture.append(&scope, 1..=3);
    let error = fixture.visit(&scope).unwrap_err();
    assert!(matches!(error, Error::SdkRequest("WANDB_WRITE_FAILED")));
    record_failure(&fixture.store, &scope, &mut fixture.session, &error);
    let status = fixture.status(&scope);
    assert_eq!(status["confirmed"], 0);
    assert_eq!(status["status"], "RETRY_PENDING");
    assert_eq!(status["error"], "WANDB_WRITE_FAILED");
    assert!(
        fixture.session.sdk.is_some(),
        "an error frame keeps the SDK"
    );
    expire_window(&mut fixture, &scope);
    settle(&mut fixture, &scope);
    let status = fixture.status(&scope);
    assert_eq!(status["confirmed"], 3);
    assert_eq!(status["status"], "SYNCED");
    assert_eq!(status["error"], Value::Null);
    assert_eq!(status["failures"], 0);
    assert_eq!(fixture.cloud()["logs"], 4);
    fixture.assert_each_record_once(&scope, 3);

    // The fourth row landed before the fifth failed. Even a restart between
    // the failure and the read must not log the fourth row twice.
    fixture.append(&scope, 4..=6);
    fixture.edit_cloud(|data| data["fail_logs"] = json!([6]));
    assert!(fixture.visit(&scope).is_err());
    assert_eq!(fixture.status(&scope)["confirmed"], 3);
    fixture.restart();
    expire_window(&mut fixture, &scope);
    settle(&mut fixture, &scope);
    assert_eq!(fixture.status(&scope)["confirmed"], 6);
    let count = |id: &str| {
        fixture
            .rows(&scope)
            .iter()
            .filter(|row| row["ml_expd/event_id"] == id)
            .count()
    };
    assert_eq!((count("m4"), count("m5"), count("m6")), (1, 1, 1));
    assert_eq!(fixture.cloud()["logs"], 4 + 2 + 2);
    fixture.assert_each_record_once(&scope, 6);
}

#[test]
fn independent_attempts_have_short_names_and_distinct_wandb_ids() {
    let mut f = Fixture::new(json!({}));
    let first = f.scope("train");
    let second = {
        let guard = f.store.guard("demo", "train").unwrap();
        f.store.scope(&guard, "attempt-002").unwrap()
    };
    for scope in [&first, &second] {
        f.append(scope, 1..=1);
        settle(&mut f, scope);
    }
    let first_id = f.status(&first)["wandb_id"].as_str().unwrap().to_owned();
    let second_id = f.status(&second)["wandb_id"].as_str().unwrap().to_owned();
    assert_ne!(first_id, second_id);
    let cloud = f.cloud();
    assert_eq!(cloud["runs"][&first_id]["name"], "train");
    assert_eq!(cloud["runs"][&second_id]["name"], "train/a2");
}

#[test]
fn a_lineage_continuation_preserves_the_existing_wandb_name() {
    let mut f = Fixture::new(json!({}));
    let first = f.scope("train");
    f.append(&first, 1..=1);
    settle(&mut f, &first);
    let id = f.status(&first)["wandb_id"].as_str().unwrap().to_owned();
    f.restart();
    let next = {
        let guard = f.store.guard("demo", "continued").unwrap();
        f.store
            .bind(
                &guard,
                &json!({"enabled":true,"entity":"fixture","project":"science",
                    "resume_wandb_id":id,"resume_from_run":"train"}),
                &json!({"ml_expd":{"run_id":"continued"}}),
            )
            .unwrap();
        f.store.scope(&guard, "attempt-001").unwrap()
    };
    f.append(&next, 2..=2);
    settle(&mut f, &next);
    assert_eq!(f.status(&next)["wandb_id"], id);
    assert_eq!(f.cloud()["runs"][&id]["name"], "train");
}

#[test]
fn a_restart_continues_from_the_cursor_without_resending_accepted_rows() {
    let mut fixture = Fixture::new(json!({}));
    let scope = fixture.scope("train");
    fixture.append(&scope, 1..=10);
    fixture.session.batch = 4;
    assert_eq!(fixture.visit(&scope).unwrap(), Next::More);
    assert_eq!(fixture.status(&scope)["confirmed"], 4);
    assert_eq!(fixture.status(&scope)["status"], "PENDING");
    let id = fixture.status(&scope)["wandb_id"].clone();
    fixture.edit_cloud(|data| data["runs"][id.as_str().unwrap()]["name"] = json!("custom"));
    // The server restarts: the SDK child dies and nothing in memory survives.
    fixture.restart();
    fixture.succeed(&scope);
    until_finished(&mut fixture, &scope);
    let cloud = fixture.cloud();
    assert_eq!(cloud["logs"], 11, "no accepted row is sent again");
    assert_eq!(cloud["inits"], 2, "the same W&B Run, resumed");
    assert_eq!(cloud["runs"][id.as_str().unwrap()]["name"], "custom");
    assert_eq!(cloud["runs"].as_object().unwrap().len(), 1);
    assert_eq!(fixture.status(&scope)["status"], "FINISHED");
    fixture.assert_each_record_once(&scope, 10);
}

#[test]
fn one_visit_sends_a_whole_batch() {
    let mut fixture = Fixture::new(json!({}));
    let scope = fixture.scope("train");
    fixture.append(&scope, 1..=300);
    fixture.session.batch = 128;
    assert_eq!(fixture.visit(&scope).unwrap(), Next::More);
    assert_eq!(fixture.cloud()["logs"], 128);
    assert_eq!(fixture.status(&scope)["confirmed"], 128);
    settle(&mut fixture, &scope);
    assert_eq!(fixture.status(&scope)["confirmed"], 300);
    assert_eq!(fixture.cloud()["logs"], 300);
    fixture.assert_each_record_once(&scope, 300);
}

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
fn legacy_state(sent: Value) -> Value {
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
fn until_finished(fixture: &mut Fixture, scope: &str) {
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

fn exercise_derived_batch(state: &str, remote_state: &str) {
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
    assert_eq!(after["inits"], before["inits"].as_i64().unwrap() + 1);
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
fn until_synced(fixture: &mut Fixture, scope: &str) {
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

/// A person deleted the W&B Run. The publisher never recreates it: the scope says so
/// and stops, and later visits make no W&B request.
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

const EXCLUDED: &str = "loss/old\neval/old\n\nnever/seen\n";

/// Each step writes `loss` and, in a row of its own, the name the client wants gone.
fn append_named(fixture: &Fixture, scope: &str, steps: std::ops::RangeInclusive<u64>) {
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

fn append_derived_text(fixture: &Fixture, scope: &str, text: &str) {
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
fn rebuild_with(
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

fn end(fixture: &Fixture, scope: &str, state: &str) {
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
fn finished_with_old_names(state: &str, flags: Value) -> (Fixture, String, String) {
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
fn assert_rebuilt_rows(rows: &[Value], total: i64) {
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

fn exercise_rebuild(state: &str, remote_state: &str) {
    let (mut fixture, scope, old) = finished_with_old_names(state, json!({}));
    let before = fixture.cloud();
    let total = fixture.status(&scope)["total"].as_i64().unwrap();
    assert_eq!(total, 12);
    let training = {
        let guard = fixture.store.guard("demo", "train").unwrap();
        fixture.store.metric_records(&guard, "attempt-001").unwrap()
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
            fixture.store.metric_records(&guard, "attempt-001").unwrap(),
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

#[test]
fn a_rebuild_needs_a_finished_publication_and_an_ended_run() {
    let mut fixture = Fixture::new(json!({}));
    let scope = fixture.scope("train");
    append_named(&fixture, &scope, 1..=2);
    // Running, published but not finished.
    until_synced(&mut fixture, &scope);
    assert!(matches!(
        rebuild_with(&fixture, &scope, EXCLUDED, false),
        Err(crate::records::Error::RebuildNotFinished)
    ));
    // Ended, but its last rows are not yet on W&B.
    end(&fixture, &scope, "SUCCEEDED");
    assert!(matches!(
        rebuild_with(&fixture, &scope, EXCLUDED, false),
        Err(crate::records::Error::RebuildNotFinished)
    ));
    until_finished(&mut fixture, &scope);
    // A derived batch not yet published.
    append_derived_text(
        &fixture,
        &scope,
        "{\"name\":\"eval/fid\",\"value\":3.0,\"unit\":\"fid\",\"step\":1}\n",
    );
    assert!(matches!(
        rebuild_with(&fixture, &scope, EXCLUDED, false),
        Err(crate::records::Error::RebuildNotFinished)
    ));
    let guard = fixture.store.guard("demo", "train").unwrap();
    assert!(
        fixture
            .store
            .wandb_rebuilds(&guard, &scope)
            .unwrap()
            .is_empty()
    );
    assert_eq!(fixture.cloud()["runs"].as_object().unwrap().len(), 1);
}

#[test]
fn a_run_the_provider_ended_is_rebuilt_only_with_that_proof() {
    let mut fixture = Fixture::new(json!({}));
    let scope = fixture.scope("train");
    append_named(&fixture, &scope, 1..=2);
    for _ in 0..12 {
        fixture.visit_ended(&scope, "PREEMPTED").unwrap();
    }
    assert_eq!(fixture.status(&scope)["status"], "FINISHED");
    // The journal never recorded the end of this Run.
    assert!(matches!(
        rebuild_with(&fixture, &scope, "loss/old\n", false),
        Err(crate::records::Error::NotEnded)
    ));
    let (rebuild, _) = rebuild_with(&fixture, &scope, "loss/old\n", true).unwrap();
    for _ in 0..12 {
        fixture.visit_ended(&scope, "PREEMPTED").unwrap();
    }
    assert_eq!(fixture.status(&scope)["status"], "FINISHED");
    let cloud = fixture.cloud();
    assert_eq!(cloud["runs"][&rebuild.wandb_id]["state"], "failed");
    let rows = fixture.rows(&scope);
    assert_eq!(rows.len(), 4);
    assert!(rows.iter().all(|row| row.get("loss/old").is_none()));
}

#[test]
fn a_rebuild_interrupted_by_a_restart_resumes_the_same_new_run_without_duplicates() {
    let (mut fixture, scope, old) = finished_with_old_names("SUCCEEDED", json!({}));
    let total = fixture.status(&scope)["total"].as_i64().unwrap();
    let before = fixture.cloud();
    let (rebuild, _) = rebuild_with(&fixture, &scope, EXCLUDED, false).unwrap();
    // The new Run is created and part of it sent before the server stops.
    fixture.session.batch = 5;
    assert_eq!(fixture.visit(&scope).unwrap(), Next::More);
    assert_eq!(fixture.status(&scope)["confirmed"], 5);
    assert!(fixture.cloud()["runs"].get(&rebuild.wandb_id).is_some());
    fixture.restart();
    // After a restart the rebuild is the same: same list, same new id.
    let (again, created) = rebuild_with(&fixture, &scope, EXCLUDED, false).unwrap();
    assert!(!created);
    assert_eq!(again.wandb_id, rebuild.wandb_id);
    assert_eq!(
        fixture.status(&scope)["wandb_id"],
        rebuild.wandb_id.as_str()
    );
    until_finished(&mut fixture, &scope);
    let after = fixture.cloud();
    assert_eq!(after["runs"].as_object().unwrap().len(), 2, "no third Run");
    assert_eq!(after["runs"][&old], before["runs"][&old]);
    assert_eq!(after["runs"][&rebuild.wandb_id]["state"], "finished");
    assert_eq!(
        after["logs"],
        before["logs"].as_i64().unwrap() + total,
        "each row once"
    );
    let rows = fixture.rows(&scope);
    assert_eq!(rows.len() as i64, total);
    assert_rebuilt_rows(&rows, total);
}

/// One journal, two destinations: W&B and MLflow keep their own cursors and
/// diagnostics, and one failing never holds back the other.
#[test]
fn wandb_and_mlflow_publish_one_journal_with_independent_cursors() {
    use crate::tracking::mlflow::{self, fake};
    let mut fixture = Fixture::new(json!({}));
    let route = json!({"enabled":true,"entity":"fixture","project":"science",
        "mlflow":{"enabled":true,"reason":null,"experiment":"demo"}});
    let bind = |run: &str| {
        let guard = fixture.store.guard("demo", run).unwrap();
        fixture
            .store
            .bind(&guard, &route, &json!({"ml_expd":{"run_id":run}}))
            .unwrap();
        fixture.store.scope(&guard, "attempt-001").unwrap()
    };
    let (train, eval) = (bind("train"), bind("eval"));
    for scope in [&train, &eval] {
        fixture.append(scope, 1..=3);
        fixture.succeed(scope);
    }
    let mlflow_state = |fixture: &Fixture, scope: &str| {
        let parsed = Scope::parse(scope).unwrap();
        let guard = fixture.store.guard("demo", &parsed.run).unwrap();
        fixture
            .store
            .mlflow_state(&guard, scope)
            .unwrap()
            .unwrap_or(json!({}))
    };
    let flag = AtomicBool::new(false);
    let mut session = mlflow::Session::default();

    // MLflow is down: W&B publishes and finishes `train` all the same.
    let down = fake::runtime(&fake::closed_url(), fixture.root.path(), "secret");
    let error = mlflow::publish_ended(&fixture.store, &down, &mut session, &train, None, &flag)
        .unwrap_err();
    mlflow::record_failure(&fixture.store, &train, error);
    until_finished(&mut fixture, &train);
    assert_eq!(fixture.status(&train)["confirmed"], 4);
    assert_eq!(fixture.status(&train)["status"], "FINISHED");
    let state = mlflow_state(&fixture, &train);
    assert_eq!(state["error"], "MLFLOW_UNREACHABLE");
    assert_eq!(state["confirmed"], 0);

    // W&B is broken: MLflow publishes and finishes `eval` all the same.
    fixture.runtime.config.python = fixture.root.path().join("missing-python");
    fixture.restart();
    assert!(fixture.visit(&eval).is_err());
    let server = fake::Server::start("admin", "secret");
    let up = fake::runtime(&server.url, fixture.root.path(), "secret");
    for _ in 0..8 {
        mlflow::publish_ended(&fixture.store, &up, &mut session, &eval, None, &flag).unwrap();
    }
    let state = mlflow_state(&fixture, &eval);
    assert_eq!(state["status"], "MLFLOW_FINISHED");
    assert_eq!(state["confirmed"], 4);
    assert_eq!(fixture.status(&eval)["confirmed"], 0);
    assert_eq!(server.runs().len(), 1);
    assert_eq!(server.runs()[0].name, "eval/attempt-001");
    assert_eq!(server.runs()[0].points.len(), 3);

    // MLflow comes back for `train`; its W&B publication is untouched.
    for _ in 0..8 {
        mlflow::publish_ended(&fixture.store, &up, &mut session, &train, None, &flag).unwrap();
    }
    assert_eq!(mlflow_state(&fixture, &train)["status"], "MLFLOW_FINISHED");
    assert_eq!(server.runs().len(), 2);
    assert_eq!(fixture.status(&train)["status"], "FINISHED");
    assert_eq!(fixture.status(&train)["confirmed"], 4);
}

#[test]
fn a_resumed_run_whose_sdk_step_trails_its_history_keeps_publishing() {
    // After a resume the real SDK can report a `step` behind the Run's history.
    // Rows logged below it are dropped, so publication stalled with
    // WANDB_WRITE_FAILED on every retry.
    let mut fixture = Fixture::new(json!({}));
    let scope = fixture.scope("train");
    fixture.append(&scope, 1..=10);
    fixture.session.batch = 4;
    assert_eq!(fixture.visit(&scope).unwrap(), Next::More);
    assert_eq!(fixture.status(&scope)["confirmed"], 4);
    fixture.edit_cloud(|data| data["resume_step_lag"] = json!(3));
    fixture.restart();
    fixture.succeed(&scope);
    until_finished(&mut fixture, &scope);
    assert_eq!(fixture.status(&scope)["status"], "FINISHED");
    assert_eq!(
        fixture.cloud().get("dropped"),
        None,
        "no row is logged below the history"
    );
    fixture.assert_each_record_once(&scope, 10);
}

#[test]
fn idle_journals_sleep_but_a_new_record_wakes_only_its_scope() {
    let mut fixture = Fixture::new(json!({}));
    let a = fixture.scope("quiet");
    let b = fixture.scope("active");
    for scope in [&a, &b] {
        fixture.append(scope, 1..=1);
        settle(&mut fixture, scope);
    }
    let mut queue = crate::tracking::queue::Queue::default();
    let mut visits = Vec::new();
    for now in (0..=92).step_by(2) {
        while let Some(id) = queue.next(&fixture.store, &|| now, || {
            Some(candidate_scopes(&fixture.store).unwrap())
        }) {
            visits.push(now);
            queue.idle(&id, now);
        }
    }
    assert_eq!(visits, [0, 0, 2, 2, 6, 6, 14, 14, 30, 30, 60, 60, 90, 90]);
    fixture.append(&b, 2..=2);
    assert_eq!(
        queue.next(&fixture.store, &|| 94, || unreachable!()),
        Some(b.clone())
    );
    settle(&mut fixture, &b);
    fixture.assert_each_record_once(&b, 2);
    fixture.assert_each_record_once(&a, 1);
    queue.idle(&b, 94);
    assert!(
        queue
            .next(&fixture.store, &|| 94, || unreachable!())
            .is_none()
    );
    assert_eq!(
        queue.next(&fixture.store, &|| 96, || unreachable!()),
        Some(b)
    );
}

#[test]
fn journal_growth_never_bypasses_failure_backoff_or_starves_backlog() {
    let fixture = Fixture::new(json!({}));
    let a = fixture.scope("a");
    let b = fixture.scope("b");
    let mut queue = crate::tracking::queue::Queue::default();
    let next = |queue: &mut crate::tracking::queue::Queue, now| {
        queue.next(&fixture.store, &|| now, || {
            Some(candidate_scopes(&fixture.store).unwrap())
        })
    };
    assert_eq!(next(&mut queue, 0), Some(a.clone()));
    queue.backlog(&a, 0);
    assert_eq!(next(&mut queue, 0), Some(b.clone()));
    queue.idle(&b, 0);
    assert_eq!(next(&mut queue, 0), Some(a.clone()));
    queue.failed(&a, 0);
    fixture.append(&a, 1..=1);
    for now in 1..20 {
        if let Some(id) = next(&mut queue, now) {
            assert_eq!(id, b);
            queue.idle(&id, now);
        }
    }
    assert_eq!(next(&mut queue, 20), Some(a));
}

#[test]
fn slow_discovery_is_paced_from_completion_and_failure_keeps_known_scopes() {
    use std::cell::Cell;
    let fixture = Fixture::new(json!({}));
    let scope = fixture.scope("work");
    let mut queue = crate::tracking::queue::Queue::default();
    let clock = Cell::new(0);
    let found = queue.next(&fixture.store, &|| clock.get(), || {
        clock.set(45);
        Some(candidate_scopes(&fixture.store).unwrap())
    });
    assert_eq!(found, Some(scope.clone()));
    queue.backlog(&scope, 45);
    assert_eq!(
        queue.next(&fixture.store, &|| 46, || unreachable!()),
        Some(scope.clone())
    );
    queue.idle(&scope, 46);
    assert_eq!(queue.next(&fixture.store, &|| 75, || None), Some(scope));
}

#[test]
fn drained_on_metric_journals_close_without_opening_and_keep_late_first_metrics() {
    for derived in [false, true] {
        let mut fixture = Fixture::new(json!({}));
        let scope = {
            let guard = fixture.store.guard("demo", "train").unwrap();
            fixture.store.bind(&guard,
                &json!({"enabled":true,"mirror":"on_metric","entity":"fixture","project":"science"}),
                &json!({"ml_expd":{"run_id":"train"}})).unwrap();
            fixture.store.scope(&guard, "attempt-001").unwrap()
        };
        settle(&mut fixture, &scope);
        assert!(candidate_scopes(&fixture.store).unwrap().contains(&scope));
        fixture.succeed(&scope);
        settle(&mut fixture, &scope);
        assert_eq!(fixture.status(&scope)["status"], "SKIPPED_NO_METRICS");
        assert_eq!(fixture.status(&scope)["confirmed"], 0);
        assert_eq!(fixture.state(&scope)["skipped_through"], 1);
        assert_eq!(fixture.cloud()["inits"], 0);
        fixture.restart();
        assert!(!candidate_scopes(&fixture.store).unwrap().contains(&scope));
        if derived {
            append_derived_text(
                &fixture,
                &scope,
                r#"{"name":"eval/fid","value":3.0,"unit":"fid","step":1}
"#,
            );
        } else {
            fixture.append(&scope, 1..=1);
        }
        assert!(candidate_scopes(&fixture.store).unwrap().contains(&scope));
        until_finished(&mut fixture, &scope);
        assert_eq!(fixture.status(&scope)["confirmed"], 2);
        assert!(fixture.state(&scope).get("skipped_through").is_none());
        assert_eq!(fixture.cloud()["inits"], 1);
        assert!(!candidate_scopes(&fixture.store).unwrap().contains(&scope));
    }
}

#[test]
fn idle_only_skips_an_unchanged_journal_with_no_provider_transition() {
    struct Provider(Option<&'static str>);
    impl Source for Provider {
        fn publisher_leader(&self) -> Result<ml_exp_io::directory::FileLock> {
            unreachable!()
        }
        fn publisher_store(&self) -> Result<Store> {
            unreachable!()
        }
        fn tracking_journal(&self, _: &str, _: &str) -> Result<Store> {
            unreachable!()
        }
        fn provider_terminal(
            &self,
            project: &str,
            run: &str,
            attempt: &str,
        ) -> Result<Option<String>> {
            assert_eq!((project, run, attempt), ("demo", "work", "attempt-001"));
            if self.0 == Some("error") {
                Err(Error::Storage)
            } else {
                Ok(self.0.map(String::from))
            }
        }
    }
    let fixture = Fixture::new(json!({}));
    let scope = fixture.scope("work");
    let mut queue = crate::tracking::queue::Queue::default();
    let turn = |queue: &mut crate::tracking::queue::Queue, now| {
        assert_eq!(
            queue.next(&fixture.store, &|| now, || Some(
                candidate_scopes(&fixture.store).unwrap()
            )),
            Some(scope.clone())
        );
    };
    turn(&mut queue, 0);
    assert!(!queue.can_defer(&scope, &Provider(None)));
    // Appended during the first visit, before any periodic probe.
    fixture.append(&scope, 1..=1);
    queue.idle(&scope, 0);
    turn(&mut queue, 2);
    assert!(!queue.can_defer(&scope, &Provider(None)));
    queue.idle(&scope, 2);
    turn(&mut queue, 4);
    assert!(queue.can_defer(&scope, &Provider(None)));
    assert!(!queue.can_defer(&scope, &Provider(Some("FAILED"))));
    assert!(!queue.can_defer(&scope, &Provider(Some("error"))));
    queue.idle(&scope, 4);
    fixture.append(&scope, 2..=2);
    turn(&mut queue, 6);
    assert!(!queue.can_defer(&scope, &Provider(None)));
}

// Move the two persisted deadlines forward without sleeping in CI.
fn change_saved(f: &Fixture, scope: &str, edit: impl FnOnce(&mut Value)) {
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

fn expire_window(f: &mut Fixture, scope: &str) {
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
