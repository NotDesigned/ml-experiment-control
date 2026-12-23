//! Tables and deleted Runs.
use super::*;

#[test]
fn checkpoint_tables_go_to_managed_storage_once_without_a_metric_point() {
    let mut f = Fixture::new();
    let scope = f.scope("tables");
    f.append(&scope, 1..=1);
    f.events(&scope,vec![Event{event_id:"t2".into(),payload:json!({"kind":"metric_table","table":{"name":"eval/short/lengths","columns":["length","accuracy"],"rows":[[512,0.7]],"step":2000}})}]);
    f.until_idle(&scope);
    f.until_idle(&scope);
    let state = f.state(&scope);
    let path = format!(
        "/api/2.0/mlflow-artifacts/artifacts/{}/{}/artifacts/tables/eval/short/lengths/step-2000-2.json",
        state["experiment_id"].as_str().unwrap(),
        state["run_id"].as_str().unwrap()
    );
    assert_eq!(f.server.calls(&path), 1);
    assert_eq!(state["confirmed"], 2);
    assert!(state["skipped_tables"].is_null());
}

#[test]
fn discovery_and_idle_checks_respect_deleted_runs_and_companion_parents() {
    let fixture = Fixture::new();
    let store = &fixture.store;
    let active = fixture.scope("active");
    let companion = {
        let guard = store.guard("demo", "parent--backfill").unwrap();
        store
            .bind(
                &guard,
                &mlflow_route(),
                &json!({"ml_expd":{"record_type":"backfill","run_id":"parent"}}),
            )
            .unwrap();
        store.scope(&guard, "attempt-001").unwrap()
    };
    let candidates = candidate_scopes(store).unwrap();
    assert_eq!(
        candidates,
        BTreeSet::from([active.clone(), companion.clone()])
    );
    assert!(store.wandb_candidates().unwrap().is_empty());
    let before = store.publication_heads(candidates.iter()).unwrap();
    assert_eq!(before[&active].1, 0);
    fixture.append(&active, 1..=2);
    let fence = crate::deletion::RunFence::new(fixture.root.path());
    fence
        .mark("demo", "parent", &serde_json::Map::new(), "t1")
        .unwrap();
    let after = store.publication_heads(candidates.iter()).unwrap();
    assert_eq!(after[&active].1, 2);
    assert!(!after.contains_key(&companion));
    assert_eq!(candidate_scopes(store).unwrap(), BTreeSet::from([active]));
    fence
        .mark("demo", "active", &serde_json::Map::new(), "t2")
        .unwrap();
    assert!(candidate_scopes(store).unwrap().is_empty());
    assert!(
        store
            .publication_heads(candidates.iter())
            .unwrap()
            .is_empty()
    );
}
