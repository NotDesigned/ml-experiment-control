use super::matches_any_result_glob;

#[test]
fn matches_basename_and_relative_path_globs() {
    let globs = vec!["*eval_results.json".to_owned()];
    assert!(matches_any_result_glob("eval_results.json", &globs));
    assert!(matches_any_result_glob(
        "bench/ruler_eval_results.json",
        &globs
    ));
    assert!(!matches_any_result_glob("metrics.jsonl", &globs));
    assert!(!matches_any_result_glob("config.yaml", &globs));

    let path_glob = vec!["bench/*.json".to_owned()];
    assert!(matches_any_result_glob("bench/scores.json", &path_glob));
    assert!(!matches_any_result_glob("scores.json", &path_glob));
}
