use super::*;
use ml_exp_core::records::{Event, normalized_metric};
use std::{fs, os::unix::fs::PermissionsExt};

mod history;
mod journals;
mod rebuilds;
mod sessions;
mod shared;
use history::expire_window;
use rebuilds::{
    EXCLUDED, append_derived_text, append_named, assert_rebuilt_rows, end, finished_with_old_names,
    rebuild_with,
};
use sessions::{until_finished, until_synced};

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
    assert_eq!(
        cloud["inits"], 2,
        "one session for the rows, one for the end"
    );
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

/// A restart, or a Run that others push out of the few open sessions, says nothing about
/// the job. Only its own end may change what W&B shows.
#[test]
fn closing_a_session_leaves_a_running_run_running() {
    let mut fixture = Fixture::new(json!({}));
    let state = |fixture: &Fixture, scope: &str| {
        let id = fixture.status(scope)["wandb_id"].clone();
        fixture.cloud()["runs"][id.as_str().unwrap()]["state"].clone()
    };
    let first = fixture.scope("train");
    fixture.append(&first, 1..=2);
    settle(&mut fixture, &first);
    // One more than the sessions that stay open, so the first one is closed.
    for index in 0..16 {
        let other = fixture.scope(&format!("other-{index}"));
        fixture.append(&other, 1..=1);
        settle(&mut fixture, &other);
    }
    assert_eq!(state(&fixture, &first), "running");
    fixture.session.shutdown();
    fixture.restart();
    assert_eq!(state(&fixture, &first), "running");
    assert_eq!(fixture.cloud()["finishes"], 0);

    fixture.append(&first, 3..=3);
    fixture.succeed(&first);
    until_finished(&mut fixture, &first);
    assert_eq!(state(&fixture, &first), "finished");
    assert_eq!(fixture.cloud()["finishes"], 1);
    fixture.assert_each_record_once(&first, 3);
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
    assert_eq!(
        cloud["inits"], 3,
        "the same W&B Run, resumed and then ended"
    );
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
