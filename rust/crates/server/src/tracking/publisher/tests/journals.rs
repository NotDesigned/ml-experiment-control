//! Restarts, idle journals and failure backoff.
use super::history::change_saved;
use super::*;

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
        assert_eq!(fixture.cloud()["inits"], 2);
        assert!(!candidate_scopes(&fixture.store).unwrap().contains(&scope));
    }
}

#[test]
fn rows_delivered_again_leave_a_skipped_run_skipped() {
    let mut fixture = Fixture::new(json!({}));
    let scope = {
        let guard = fixture.store.guard("demo", "train").unwrap();
        let route =
            json!({"enabled":true,"mirror":"on_metric","entity":"fixture","project":"science"});
        fixture
            .store
            .bind(&guard, &route, &json!({"ml_expd":{"run_id":"train"}}))
            .unwrap();
        fixture.store.scope(&guard, "attempt-001").unwrap()
    };
    fixture.succeed(&scope);
    settle(&mut fixture, &scope);
    fixture.succeed(&scope);
    assert_eq!(fixture.status(&scope)["status"], "SKIPPED_NO_METRICS");
    // An earlier release put such a Run back to PENDING. The oldest have no watermark.
    for watermark in [true, false] {
        change_saved(&fixture, &scope, |state| {
            if !watermark {
                state.as_object_mut().unwrap().remove("skipped_through");
            }
        });
        assert_eq!(fixture.status(&scope)["status"], "PENDING");
        if !watermark {
            let error = Error::Publication("JOURNAL_AUTHORITY_UNAVAILABLE");
            record_failure(&fixture.store, &scope, &mut fixture.session, &error);
        }
        fixture.restart();
        assert!(candidate_scopes(&fixture.store).unwrap().contains(&scope));
        assert_eq!(fixture.visit(&scope).unwrap(), Next::Idle);
        assert_eq!(fixture.status(&scope)["status"], "SKIPPED_NO_METRICS");
        assert!(!candidate_scopes(&fixture.store).unwrap().contains(&scope));
    }
    assert_eq!(fixture.cloud()["inits"], 0);
    fixture.append(&scope, 1..=1);
    until_finished(&mut fixture, &scope);
    assert_eq!(fixture.status(&scope)["confirmed"], 2);
}

#[test]
fn idle_only_skips_an_unchanged_journal_with_no_provider_transition() {
    struct Provider(Option<&'static str>);
    impl Source for Provider {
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
