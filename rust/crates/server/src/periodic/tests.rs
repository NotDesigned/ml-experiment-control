use super::*;
fn request() -> Request {
    serde_json::from_value(json!({"run_id":"train","command":["python","train.py"],"executor":"pai",
          "runtime_id":format!("runtime.{}","1".repeat(64)),"resources":{"gpus":2,"memory_gb":32},"seed":0,
          "checkpoint_glob":"state/*.pt","checkpoint_archive":"all","walltime_seconds":4000,"env":{"TRAIN_ONLY":"private"},
          "periodic_eval":{"label":"short","every_steps":2000,"max_jobs":1,"executor":"polaris","runtime_id":format!("runtime.{}","2".repeat(64)),
          "command":["bash","evaluate.sh"],"gpus":1,"cpus":4,"memory_gb":16,"walltime_seconds":900}})).unwrap()
}
#[test]
fn reservation_is_idempotent_capped_and_protects_the_exact_archive() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let req = request();
    req.validate("demo").unwrap();
    let ctx = Context {
        project: "demo".into(),
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        source_id: format!("source.{}", "1".repeat(64)),
        image_id: "image".into(),
        storage_scope: "scope".into(),
        state_root: "state".into(),
    };
    let id = format!("checkpoint.{}", "3".repeat(64));
    let document = |step: u64| json!({"step":step,"checkpoint_id":id});
    for step in [0, 500, 2000, 2000, 4000] {
        enqueue(root, &req, &ctx, "parent", &document(step)).unwrap();
    }
    let jobs = pending(&db(root)).unwrap();
    assert_eq!(jobs.len(), 1);
    let job = &jobs[0].job;
    job.request.validate("demo").unwrap();
    assert_eq!(job.step, 2000);
    assert_eq!(job.request.executor, "polaris");
    assert_eq!(
        job.request.code_source_id.as_deref(),
        Some(ctx.source_id.as_str())
    );
    assert!(
        job.request.env.is_empty()
            && job.request.periodic_eval.is_none()
            && job.request.no_checkpoints
    );
    assert!(pinned(root, &ctx, &id).unwrap());
    update(
        &db(root),
        job.id(),
        "PREPARED",
        Some("action"),
        false,
        false,
    )
    .unwrap();
    assert_eq!(
        pending(&db(root)).unwrap()[0].action.as_deref(),
        Some("action")
    );
    update(&db(root), job.id(), "PUBLISHED", None, true, false).unwrap();
    assert!(!pinned(root, &ctx, &id).unwrap());
    assert_eq!(
        report(root, "demo", "train", "attempt-001").unwrap()[0]["state"],
        "PUBLISHED"
    );
    assert!(pending(&db(root)).unwrap().is_empty());
}
#[test]
fn late_evaluations_cannot_write_the_current_step_or_overwrite_training_keys() {
    let plan = request().periodic_eval.unwrap();
    let table = json!({"name":"eval/lengths","columns":["x"],"rows":[[1]],"step":2000});
    assert!(plan.table(table.clone(), 3500, "ckpt").is_err());
    assert_eq!(
        plan.table(table, 2000, "ckpt").unwrap()["table"]["name"],
        "eval/short/lengths"
    );
    let score = json!({"name":"eval/recall","step":2000,"status":"VALID","value":0.3,"unit":"1"});
    let rows = [score.clone(), json!({"name":"train/loss"})];
    let result = plan.results(&rows, 2000, "ckpt").unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(result[0]["name"], "eval/short/recall");
    let mut scored = result[0].clone();
    scored["protocol_id"] = json!("parent");
    crate::read_model::validate_journal_observations(&[scored], &json!({"protocol_id":"parent"}))
        .unwrap();
    assert!(plan.results(&rows, 3500, "ckpt").is_err());
    assert!(plan.results(&[score.clone(), score], 2000, "ckpt").is_err());
}
