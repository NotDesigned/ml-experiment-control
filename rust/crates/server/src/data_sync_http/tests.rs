//! Which destinations a sync may replace.
use super::*;

/// Runs the start of the download script, which decides before it fetches anything.
fn check(dst: &std::path::Path, replace: bool) -> std::process::Output {
    let config = json!({"dst_path": dst, "replace": replace, "get_urls": {}, "check_only": true});
    std::process::Command::new("python3")
        .args(["-c", DOWNLOAD_TAR_CHUNKS_PY, &config.to_string()])
        .output()
        .unwrap()
}

#[test]
fn a_directory_with_files_is_replaced_only_when_it_is_the_datasets_own() {
    let temp = tempfile::tempdir().unwrap();
    let other = temp.path().join("other");
    assert!(check(&other, false).status.success());
    std::fs::create_dir(&other).unwrap();
    assert!(check(&other, false).status.success());
    std::fs::write(other.join("mine.txt"), "x").unwrap();
    let refused = check(&other, false);
    assert!(!refused.status.success());
    let text = String::from_utf8_lossy(&refused.stderr);
    assert!(text.contains("already holds files"), "{text}");
    assert!(check(&other, true).status.success());
    assert!(other.join("mine.txt").is_file());
}

#[test]
fn a_destination_is_absolute_and_never_climbs() {
    for (path, good) in [
        ("/mnt/data/set", true),
        ("/", false),
        ("data/set", false),
        ("/mnt/../etc", false),
        ("", false),
    ] {
        assert_eq!(plain_absolute(path), good, "{path}");
    }
}
