//! A worker names a checkpoint step a second time. Its packet carries the end of the Run
//! too, so the server takes it whatever the checkpoint says.
use super::*;

/// The marker of step 4: its weights, and the metrics file that training goes on writing.
pub(super) fn named(g: &MetricGap, weights: &str, metrics: &str) -> Option<Value> {
    let context = g.package.checkpoint_context.as_ref().unwrap();
    let ready = json!({"step":4,"files":[
        {"path":"work/step-4.pt","bytes":17,"sha256":weights.repeat(64)},
        {"path":"work/metrics.jsonl","bytes":5,"sha256":metrics.repeat(64)}]});
    Some(ml_exp_core::checkpoints::document(context, &ready).unwrap())
}
fn problem(g: &MetricGap) -> Value {
    let slot = native::attempt_slot("demo", "train", "attempt-001").unwrap();
    let path =
        g.f.settings
            .registry_root
            .join("cloud-submissions/slots")
            .join(format!("{slot}.json.exchange.json"));
    let saved: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    saved["checkpoint_error"].clone()
}

#[test]
fn a_second_registration_of_a_step_never_holds_back_the_end_of_the_run() {
    for (weights, expected) in [("a", Value::Null), ("b", json!("CHECKPOINT_STEP_REPLACED"))] {
        let g = MetricGap::with_archive(true);
        let total = g.metrics.len();
        let mut first = g.packet(1, None, (0, PAGE, PAGE + 9000), false);
        first.checkpoint = named(&g, "a", "1");
        g.receive(&first);
        assert_eq!(problem(&g), Value::Null);

        let sha = Some(first.sha256().unwrap());
        let mut second = g.packet(2, sha, (PAGE, 2 * PAGE, 2 * PAGE + 500), false);
        second.checkpoint = named(&g, weights, "2");
        g.receive(&second);
        assert_eq!(problem(&g), expected);

        // Without a problem of its own, the last packet does not clear the first one's.
        let sha = Some(second.sha256().unwrap());
        g.receive(&g.packet(3, sha, (2 * PAGE, 3 * PAGE, total), true));
        assert_eq!(problem(&g), expected);
        let ended = |event: &&Value| event["data"]["phase"] == "TRAINING_COMPLETED";
        assert_eq!(g.journal().iter().filter(ended).count(), 1);

        let context = g.package.checkpoint_context.as_ref().unwrap();
        let store =
            ml_exp_server::checkpoints::Store::open_existing(&g.f.settings.registry_root).unwrap();
        let kept = store.list(context).unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0]["files"], named(&g, "a", "1").unwrap()["files"]);
    }
}

#[test]
fn checkpoints_are_listed_by_step_so_the_last_one_is_the_latest() {
    let g = MetricGap::with_archive(true);
    let context = g.package.checkpoint_context.as_ref().unwrap();
    let store =
        ml_exp_server::checkpoints::Store::open_existing(&g.f.settings.registry_root).unwrap();
    for step in [1000, 9537, 20, 3, 5000, 400] {
        let ready = json!({"step":step,"files":[{"path":format!("work/step-{step}.pt"),
            "bytes":17,"sha256":format!("{step:064}")}]});
        store
            .register(context, &ready, "2026-12-25T00:00:00Z")
            .unwrap();
    }
    let steps: Vec<_> = store
        .list(context)
        .unwrap()
        .iter()
        .map(|row| row["step"].as_u64().unwrap())
        .collect();
    assert_eq!(steps, [3, 20, 400, 1000, 5000, 9537]);
}
