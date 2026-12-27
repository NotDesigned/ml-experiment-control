//! Where compilers inside a job keep their cache when the user names no place.
use std::{
    collections::BTreeMap,
    fs,
    os::unix::fs::{DirBuilderExt, MetadataExt},
    path::Path,
};

pub(super) const VARIABLES: [&str; 2] = ["TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"];

/// The directory for each of these variables. An operator who names a cache directory for a
/// cluster wants the cache there, for example because a node allows little in /tmp. All jobs
/// share it, and the compilers name an entry by its content. Elsewhere each Attempt has its
/// own on the local disk, so that thousands of tiny files never fill a shared file system.
pub(super) fn defaults(
    operator: &BTreeMap<String, String>,
    of: &ml_exp_core::launch::Identity,
) -> BTreeMap<&'static str, String> {
    let [triton, inductor] = VARIABLES;
    if let Some(root) = operator.get("XDG_CACHE_HOME").filter(|d| !d.is_empty()) {
        return BTreeMap::from([
            (triton, format!("{root}/triton")),
            (inductor, format!("{root}/torchinductor")),
        ]);
    }
    let uid = ml_exp_io::directory::effective_uid();
    let Some(root) = directory(Path::new("/tmp"), uid) else {
        return BTreeMap::new();
    };
    let root = format!("{root}/{}-{}-{}", of.project, of.run_id, of.attempt_id);
    BTreeMap::from([
        (triton, format!("{root}/triton")),
        (inductor, format!("{root}/inductor")),
    ])
}

/// A directory below `parent` that only this account can write to. Every account of a node
/// can write to `/tmp`, and a compiler runs the code that it finds in its cache. So a
/// directory that somebody else made there, or could change, is not used.
fn directory(parent: &Path, uid: u32) -> Option<String> {
    let path = parent.join(format!("ml-exp-cache-{uid}"));
    // It is there from the second job on. What counts is what is found.
    let _ = fs::DirBuilder::new().mode(0o700).create(&path);
    let found = fs::symlink_metadata(&path).ok()?;
    let own = found.is_dir() && found.uid() == uid && found.mode() & 0o022 == 0;
    path.to_str().filter(|_| own).map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{PermissionsExt, symlink};

    #[test]
    fn the_cache_of_an_operator_is_shared_and_the_local_one_belongs_to_an_attempt() {
        let of = ml_exp_core::launch::Identity {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
        };
        let named = BTreeMap::from([("XDG_CACHE_HOME".to_owned(), "/fast/me/cache".to_owned())]);
        assert_eq!(
            defaults(&named, &of).into_values().collect::<Vec<_>>(),
            ["/fast/me/cache/torchinductor", "/fast/me/cache/triton"]
        );
        for directory in defaults(&BTreeMap::new(), &of).into_values() {
            assert!(
                directory.contains("/demo-train-attempt-001/"),
                "{directory}"
            );
        }
    }

    #[test]
    fn only_a_directory_of_this_account_is_used() {
        let tmp = tempfile::tempdir().unwrap();
        let uid = ml_exp_io::directory::effective_uid();
        let path = tmp.path().join(format!("ml-exp-cache-{uid}"));
        let expected = Some(path.to_str().unwrap().to_owned());
        for _ in 0..2 {
            assert_eq!(directory(tmp.path(), uid), expected);
        }
        let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&path), 0o700);

        // Another account could put code there.
        fs::set_permissions(&path, fs::Permissions::from_mode(0o777)).unwrap();
        assert_eq!(directory(tmp.path(), uid), None);
        // Another account made it.
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        let theirs = tmp.path().join(format!("ml-exp-cache-{}", uid + 1));
        fs::create_dir(&theirs).unwrap();
        assert_eq!(directory(tmp.path(), uid + 1), None);
        // It leads to a place that somebody else chose.
        fs::remove_dir(&path).unwrap();
        symlink(&theirs, &path).unwrap();
        assert_eq!(directory(tmp.path(), uid), None);
    }
}
