//! Where compilers inside a job keep their cache when the user names no place.
use std::{
    collections::BTreeMap,
    fs,
    os::unix::fs::{DirBuilderExt, MetadataExt},
    path::{Path, PathBuf},
    time::Duration,
};

pub(super) const VARIABLES: [&str; 2] = ["TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"];

/// No job may run this long, so the owner of an older directory has ended.
const LEFT_BEHIND: Duration = Duration::from_secs(1000 * 3600);

/// The caches of one Attempt. What it keeps on the local disk goes when this does.
pub(super) struct Caches {
    /// The directory for each of the variables that has one.
    pub(super) directories: BTreeMap<&'static str, String>,
    local: Option<PathBuf>,
}
impl Drop for Caches {
    fn drop(&mut self) {
        if let Some(local) = &self.local {
            let _ = fs::remove_dir_all(local);
        }
    }
}

/// Triton writes about nine tiny files for every kernel, and a day of jobs used up 70,000
/// files of a shared file system. So its cache is on the local disk, and each Attempt has
/// its own. TorchInductor writes few, and all jobs share them where the operator names a
/// cache directory.
pub(super) fn prepare(
    operator: &BTreeMap<String, String>,
    of: &ml_exp_core::launch::Identity,
) -> Caches {
    prepare_in(Path::new("/tmp"), operator, of)
}

fn prepare_in(
    parent: &Path,
    operator: &BTreeMap<String, String>,
    of: &ml_exp_core::launch::Identity,
) -> Caches {
    let [triton, inductor] = VARIABLES;
    let local = directory(parent, ml_exp_io::directory::effective_uid()).map(|root| {
        remove_left_behind(Path::new(&root));
        format!("{root}/{}-{}-{}", of.project, of.run_id, of.attempt_id)
    });
    let shared = operator.get("XDG_CACHE_HOME").filter(|d| !d.is_empty());
    let own = |name: &str| local.as_ref().map(|root| format!("{root}/{name}"));
    let common = |name: &str| shared.map(|root| format!("{root}/{name}"));
    let places = [
        (triton, own("triton").or_else(|| common("triton"))),
        (
            inductor,
            common("torchinductor").or_else(|| own("inductor")),
        ),
    ];
    Caches {
        directories: places
            .into_iter()
            .filter_map(|(variable, place)| Some((variable, place?)))
            .collect(),
        local: local.map(PathBuf::from),
    }
}

/// A worker that was killed could not remove the cache of its Attempt, and a node can keep
/// its `/tmp` for months.
fn remove_left_behind(root: &Path) {
    for entry in fs::read_dir(root).into_iter().flatten().flatten() {
        let age = entry
            .metadata()
            .and_then(|found| found.modified())
            .ok()
            .and_then(|changed| changed.elapsed().ok());
        if age.is_some_and(|age| age > LEFT_BEHIND) {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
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

    fn attempt(run: &str) -> ml_exp_core::launch::Identity {
        ml_exp_core::launch::Identity {
            project: "demo".into(),
            run_id: run.into(),
            attempt_id: "attempt-001".into(),
        }
    }

    #[test]
    fn triton_stays_on_the_local_disk_and_goes_with_its_attempt() {
        let tmp = tempfile::tempdir().unwrap();
        let named = BTreeMap::from([("XDG_CACHE_HOME".to_owned(), "/fast/me/cache".to_owned())]);
        let caches = prepare_in(tmp.path(), &named, &attempt("train"));
        let other = prepare_in(tmp.path(), &BTreeMap::new(), &attempt("other"));
        assert_eq!(
            caches.directories["TORCHINDUCTOR_CACHE_DIR"],
            "/fast/me/cache/torchinductor"
        );
        let triton = PathBuf::from(&caches.directories["TRITON_CACHE_DIR"]);
        assert!(triton.starts_with(tmp.path()));
        assert!(triton.ends_with("demo-train-attempt-001/triton"));
        let theirs = PathBuf::from(&other.directories["TORCHINDUCTOR_CACHE_DIR"]);
        assert!(theirs.ends_with("demo-other-attempt-001/inductor"));
        for directory in [&triton, &theirs] {
            fs::create_dir_all(directory.join("kernel")).unwrap();
        }
        drop(caches);
        assert!(!triton.parent().unwrap().exists());
        assert!(theirs.join("kernel").exists());
    }

    #[test]
    fn triton_is_shared_only_without_a_safe_local_directory() {
        let named = BTreeMap::from([("XDG_CACHE_HOME".to_owned(), "/fast/me/cache".to_owned())]);
        let nowhere = Path::new("/nonexistent-ml-exp");
        let caches = prepare_in(nowhere, &named, &attempt("train"));
        assert_eq!(
            caches.directories["TRITON_CACHE_DIR"],
            "/fast/me/cache/triton"
        );
        let caches = prepare_in(nowhere, &BTreeMap::new(), &attempt("train"));
        assert!(caches.directories.is_empty());
    }

    #[test]
    fn what_a_killed_worker_left_goes_once_its_job_must_have_ended() {
        let tmp = tempfile::tempdir().unwrap();
        let uid = ml_exp_io::directory::effective_uid();
        let root = PathBuf::from(directory(tmp.path(), uid).unwrap());
        let (old, recent) = (root.join("old"), root.join("recent"));
        for (path, age) in [
            (&old, LEFT_BEHIND + Duration::from_secs(60)),
            (&recent, LEFT_BEHIND / 2),
        ] {
            fs::create_dir_all(path.join("triton")).unwrap();
            let changed = std::time::SystemTime::now() - age;
            fs::File::open(path).unwrap().set_modified(changed).unwrap();
        }
        let _caches = prepare_in(tmp.path(), &BTreeMap::new(), &attempt("train"));
        assert!(!old.exists() && recent.exists());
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
