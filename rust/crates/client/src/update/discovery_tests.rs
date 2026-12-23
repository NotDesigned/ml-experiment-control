use super::*;
#[test]
fn website_fallback_requires_exact_repository_and_stable_native_tag() {
    assert_eq!(
        web_version(
            "https://github.com/NotDesigned/ml-experiment-control/releases/tag/native-v0.1.24"
        )
        .unwrap(),
        "0.1.24"
    );
    for url in [
        "https://github.com/NotDesigned/ml-experiment-control/releases/tag/native-v0.1.24-rc1",
        "https://github.com/NotDesigned/ml-experiment-control/releases/tag/v1.5.1",
        "https://github.com/other/repository/releases/tag/native-v0.1.24",
        "https://github.com/NotDesigned/ml-experiment-control/releases/tag/native-v0.1.24?unexpected=1",
    ] {
        assert!(web_version(url).is_err());
    }
}

#[test]
fn server_hint_supersedes_session_cache_only_until_installed() {
    let dir = tempfile::tempdir().unwrap();
    write_update_cache(dir.path(), "0.41.0");
    assert_eq!(
        known_update(dir.path(), "0.40.0").as_deref(),
        Some("0.41.0")
    );
    assert_eq!(known_update(dir.path(), "0.41.0"), None);
}
#[test]
fn semver_comparison_detects_strictly_newer_versions() {
    assert!(is_newer("0.16.1", "0.16.0"));
    assert!(is_newer("0.17.0", "0.16.9"));
    assert!(is_newer("1.0.0", "0.99.99"));
    assert!(!is_newer("0.16.0", "0.16.0"));
    assert!(!is_newer("0.15.9", "0.16.0"));
    assert!(!is_newer("invalid", "0.16.0"));
}
