use super::*;

#[test]
fn normalizes_nested_eval_results_and_avoids_training_name_conflicts() {
    let raw = vec![
        json!({
            "passkey_acc_mean": 0.9375,
            "ruler": {
                "acc_mean": 0.712,
                "niah_single": 0.98
            },
            "val/loss": 3.412,
            "train/loss": 3.500
        }),
        json!({
            "name": "eval/hellaswag_acc",
            "value": 0.541,
            "unit": "accuracy",
            "step": 9537
        }),
    ];
    let mut training_names = BTreeSet::new();
    training_names.insert("val/loss".into());
    training_names.insert("train/loss".into());

    let (jsonl, summary) =
        normalize_eval_objects_to_derived_jsonl(&raw, "eval", Some(9537), &training_names).unwrap();
    let map: BTreeMap<String, (f64, Option<i64>)> =
        summary.into_iter().map(|(k, v, s)| (k, (v, s))).collect();
    assert_eq!(
        map.get("eval/passkey_acc_mean"),
        Some(&(0.9375, Some(9537)))
    );
    assert_eq!(map.get("eval/ruler/acc_mean"), Some(&(0.712, Some(9537))));
    assert_eq!(map.get("eval/ruler/niah_single"), Some(&(0.98, Some(9537))));
    // `val/loss` collided with training_names and was cleanly remapped to `eval/val/loss`!
    assert_eq!(map.get("eval/val/loss"), Some(&(3.412, Some(9537))));
    assert_eq!(map.get("eval/hellaswag_acc"), Some(&(0.541, Some(9537))));
    // `train/loss` was skipped.
    assert!(!map.contains_key("train/loss"));

    // Verify the emitted JSONL passes `ml_exp_core::records::derived_observations`!
    let parsed = ml_exp_core::records::derived_observations(jsonl.as_bytes(), &json!({})).unwrap();
    assert_eq!(parsed.len(), 5);
}
