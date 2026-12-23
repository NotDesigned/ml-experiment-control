//! Private delivery and its shared cache.
use super::*;

pub(super) fn deliver_from(
    url: &str,
    token: &str,
    attempt_root: &Path,
    source: &str,
    cancelled: &AtomicBool,
) -> Result<()> {
    let attempt =
        Directory::open(attempt_root, false).map_err(crate::managed::storage_failure!())?;
    let name = OsStr::new(MANIFEST);
    let code = OsStr::new(CODE);
    if attempt
        .entry_exists(name)
        .map_err(crate::managed::storage_failure!())?
    {
        // A repeat of this Attempt uses what it proved before, or refuses. It never
        // fetches again over a tree that was proven once.
        let bytes = attempt
            .read_regular(name, MANIFEST_BYTES)
            .map_err(crate::managed::storage_failure!())?;
        let manifest = parse(&bytes, source)?;
        let tree = attempt.child(code, false).map_err(|error| {
            refused!("the code of this Attempt is gone: {error}; {NOT_STARTED}")
        })?;
        verify(&tree, &manifest, source)?;
        eprintln!("ML_EXPD_CODE=REUSED files={}", manifest.files.len());
        return Ok(());
    }
    if attempt
        .entry_exists(code)
        .map_err(crate::managed::storage_failure!())?
    {
        // Without a listing it was never proven, and the phase ledger says no process
        // has used it: an earlier download of this Attempt stopped part of the way.
        eprintln!("ML_EXPD_CODE=RESTART an unfinished download is removed");
        let unfinished = attempt
            .child(code, false)
            .map_err(crate::managed::storage_failure!())?;
        ml_exp_io::datasets::remove_staging(&attempt, &unfinished)
            .map_err(crate::managed::storage_failure!())?;
    }
    // Content-addressed CPFS hardlink cache (`<run_root>/.code-cache/<source_id>/`):
    // identical code hashes reuse 0 extra CPFS data blocks and skip HTTP download.
    if let Some(cache_dir) = shared_code_cache_dir(attempt_root, source) {
        if try_hardlink_from_cache(&cache_dir, &attempt, attempt_root, source) {
            return Ok(());
        }
    }
    eprintln!("ML_EXPD_CODE=START {source}");
    let mut builder = reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(15 * 60));
    if std::env::var_os("ML_EXP_USE_PROXY").is_none() {
        builder = builder.no_proxy();
    }
    let client = builder.build().map_err(|_| Error::Configuration)?;
    let (bytes, manifest) = repeated("the code listing", cancelled, || {
        listing(&client, &format!("{url}/code"), token, source)
    })?;
    let tree = repeated("the code content", cancelled, || {
        extract(
            &client,
            &format!("{url}/code-content"),
            token,
            &attempt,
            &manifest,
        )
    })?;
    verify(&tree, &manifest, source)?;
    attempt
        .publish_new(name, &bytes)
        .map_err(crate::managed::storage_failure!())?;
    // Best-effort populate the content-addressed hardlink cache for future Runs sharing this code hash.
    if let Some(cache_dir) = shared_code_cache_dir(attempt_root, source) {
        populate_code_cache(&cache_dir, attempt_root, &manifest, &bytes);
    }
    eprintln!(
        "ML_EXPD_CODE=READY files={} bytes={}",
        manifest.files.len(),
        manifest.total_bytes()
    );
    Ok(())
}

/// Deliver and verify a frozen code tree for an ephemeral `ml-exp exec --with-code` task,
/// reusing `<work_root>/runs/.code-cache/<source_id>` via hardlinks when present.
pub fn deliver_ephemeral_code(
    url: &str,
    token: &str,
    attempt_root: &Path,
    source: &str,
    cancelled: &AtomicBool,
) -> std::result::Result<std::path::PathBuf, String> {
    deliver_from(url, token, attempt_root, source, cancelled)
        .map(|()| attempt_root.join(CODE))
        .map_err(|e| format!("code delivery failed for {source}: {e:?}"))
}

/// Read a single file (e.g. `requirements-agent.txt`) from the package's code source
/// before `attempt_root` is initialized, preferring `.code-cache` and verifying exact SHA-256.
pub fn read_package_code_file(
    package: &Package,
    rel_path: &str,
    max_bytes: u64,
    cancelled: &AtomicBool,
) -> Result<Option<Vec<u8>>> {
    let Some(source) = package.code_source_id.as_deref() else {
        return Ok(None);
    };
    let clean = rel_path.trim().trim_start_matches("./");
    // Fast path: check already-verified content-addressed code cache on local disk.
    if let Some(cache_dir) = shared_code_cache_dir(&package.config.attempt_root, source) {
        if cache_dir.join(MANIFEST).is_file() {
            let cached = cache_dir.join(CODE).join(clean);
            if let Ok(meta) = std::fs::symlink_metadata(&cached) {
                if meta.file_type().is_file() && meta.len() <= max_bytes {
                    if let Ok(bytes) = std::fs::read(&cached) {
                        return Ok(Some(bytes));
                    }
                }
            }
            // Cache exists for this exact source_id and file is absent -> skip HTTP round-trip.
            return Ok(None);
        }
    }
    let mut builder = reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(60));
    if std::env::var_os("ML_EXP_USE_PROXY").is_none() {
        builder = builder.no_proxy();
    }
    let client = builder.build().map_err(|_| Error::Configuration)?;
    let url = &package.channel.url;
    let token = &package.channel.token;
    let (_, manifest) = repeated("the code listing", cancelled, || {
        listing(&client, &format!("{url}/code"), token, source)
    })?;
    let mut offset = 0u64;
    let mut target: Option<&CodeFile> = None;
    for f in &manifest.files {
        if f.path == clean {
            target = Some(f);
            break;
        }
        offset = offset.saturating_add(f.bytes);
    }
    let Some(file) = target else {
        return Ok(None);
    };
    if file.bytes > max_bytes {
        return Err(Error::Bootstrap(format!(
            "code file '{clean}' exceeds {max_bytes} byte limit"
        )));
    }
    let target_size = file.bytes;
    let expected_sha = file.sha256.clone();
    let bytes = repeated("requirements file", cancelled, || {
        let mut resp = get(&client, &format!("{url}/code-content"), token)?;
        if offset > 0 {
            let skipped = std::io::copy(&mut resp.by_ref().take(offset), &mut std::io::sink())
                .map_err(|e| Failure::Again(format!("skip code prefix: {e}")))?;
            if skipped != offset {
                return Err(Failure::Again("truncated code stream before target".into()));
            }
        }
        let mut buf = Vec::with_capacity(target_size as usize);
        resp.take(target_size)
            .read_to_end(&mut buf)
            .map_err(|e| Failure::Again(format!("read target code file: {e}")))?;
        if buf.len() as u64 != target_size {
            return Err(Failure::Again("truncated target code file".into()));
        }
        use sha2::{Digest, Sha256};
        let actual = format!("sha256:{:x}", Sha256::digest(&buf));
        if actual != expected_sha {
            return Err(Failure::Final(Error::Bootstrap(format!(
                "SHA-256 mismatch reading '{clean}' from code source"
            ))));
        }
        Ok(buf)
    })?;
    Ok(Some(bytes))
}

/// Derive `<run_root>/.code-cache/<source_id>` from `<run_root>/<project>/<run>/<attempt>`.
/// Refuses system roots (`/`, `/tmp`) and non-`attempt-*` paths so isolated tempdirs never share cache.
pub(super) fn shared_code_cache_dir(
    attempt_root: &Path,
    source: &str,
) -> Option<std::path::PathBuf> {
    let leaf = attempt_root.file_name()?.to_str()?;
    if !leaf.starts_with("attempt-") {
        return None;
    }
    let run_root = attempt_root.parent()?.parent()?.parent()?;
    if run_root == Path::new("/")
        || run_root == Path::new("/tmp")
        || run_root == std::env::temp_dir()
    {
        return None;
    }
    Some(run_root.join(".code-cache").join(source))
}

/// Attempt to materialize `<attempt>/code` by hardlinking every file from a previously
/// verified content-addressed cache entry, then running the full cryptographic `verify`.
/// On any failure (missing/corrupt cache, EXDEV/EMLINK), cleans up partial `<attempt>/code`
/// and returns `false` so the caller transparently falls back to HTTP download.
pub(super) fn try_hardlink_from_cache(
    cache_dir: &Path,
    attempt: &Directory,
    attempt_root: &Path,
    source: &str,
) -> bool {
    let manifest_bytes = match std::fs::read(cache_dir.join(MANIFEST)) {
        Ok(b) if (b.len() as u64) <= MANIFEST_BYTES => b,
        _ => return false,
    };
    let Ok(manifest) = parse(&manifest_bytes, source) else {
        return false;
    };
    let cache_tree = cache_dir.join(CODE);
    let dst_tree = attempt_root.join(CODE);
    if !cache_tree.is_dir() {
        return false;
    }
    let cleanup = || {
        if let Ok(unfinished) = attempt.child(OsStr::new(CODE), false) {
            let _ = ml_exp_io::datasets::remove_staging(attempt, &unfinished);
        }
    };
    let Ok(tree_dir) = attempt.create_new_child(OsStr::new(CODE)) else {
        return false;
    };
    for rel_dir in &manifest.directories {
        let p = dst_tree.join(rel_dir);
        if std::fs::create_dir_all(&p).is_err()
            || std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o700)).is_err()
        {
            cleanup();
            return false;
        }
    }
    for file in &manifest.files {
        let src_file = cache_tree.join(&file.path);
        let dst_file = dst_tree.join(&file.path);
        if std::fs::hard_link(&src_file, &dst_file).is_err() {
            cleanup();
            return false;
        }
    }
    if ml_exp_io::datasets::seal(&tree_dir).is_err() {
        cleanup();
        return false;
    }
    if verify(&tree_dir, &manifest, source).is_err() {
        cleanup();
        return false;
    }
    if attempt
        .publish_new(OsStr::new(MANIFEST), &manifest_bytes)
        .is_err()
    {
        cleanup();
        return false;
    }
    eprintln!(
        "ML_EXPD_CODE=CACHE_HIT files={} bytes=0",
        manifest.files.len()
    );
    true
}

/// Best-effort populate `<run_root>/.code-cache/<source_id>` via hardlinks from the freshly
/// verified `<attempt>/code`. Never fails the job if another pod won the race or FS refuses.
pub(super) fn populate_code_cache(
    cache_dir: &Path,
    attempt_root: &Path,
    manifest: &CodeManifest,
    manifest_bytes: &[u8],
) {
    if cache_dir.join(MANIFEST).exists() {
        return;
    }
    let Some(cache_root) = cache_dir.parent() else {
        return;
    };
    if std::fs::create_dir_all(cache_root).is_err() {
        return;
    }
    let tmp_dir = cache_root.join(format!(
        ".tmp-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let tmp_code = tmp_dir.join(CODE);
    let src_code = attempt_root.join(CODE);
    let ok = (|| -> std::io::Result<()> {
        std::fs::create_dir_all(&tmp_code)?;
        for rel_dir in &manifest.directories {
            std::fs::create_dir_all(tmp_code.join(rel_dir))?;
        }
        for file in &manifest.files {
            std::fs::hard_link(src_code.join(&file.path), tmp_code.join(&file.path))?;
        }
        std::fs::write(tmp_dir.join(MANIFEST), manifest_bytes)?;
        std::fs::rename(&tmp_dir, cache_dir)?;
        Ok(())
    })();
    if ok.is_err() {
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}

/// The tree the published listing describes, without reading its content again: the
/// delivery has just done that, and this only has to catch a tree changed since.
pub(crate) fn require_published(
    attempt: &Directory,
    attempt_root: &Path,
    workdir: &Path,
) -> Result<()> {
    if workdir != attempt_root.join(CODE) {
        return Err(Error::Configuration);
    }
    published_sizes(attempt).map(|_| ())
}

/// The listing's names and sizes against the tree beside it, and the source it names.
pub(super) fn published_sizes(attempt: &Directory) -> Result<String> {
    let bytes = attempt
        .read_regular(OsStr::new(MANIFEST), MANIFEST_BYTES)
        .map_err(|error| refused!("the code has no published listing: {error}; {NOT_STARTED}"))?;
    let Some(source) = serde_json::from_slice::<CodeManifest>(&bytes)
        .ok()
        .map(|manifest| manifest.source_id)
    else {
        return Err(refused!("the code listing cannot be read; {NOT_STARTED}"));
    };
    let manifest = parse(&bytes, &source)?;
    let tree = attempt
        .child(OsStr::new(CODE), false)
        .map_err(|error| refused!("the code of this Attempt is gone: {error}; {NOT_STARTED}"))?;
    check_shape(
        &tree,
        "",
        &manifest.directories.iter().map(String::as_str).collect(),
        &manifest.files.iter().map(|f| f.path.as_str()).collect(),
    )?;
    for file in &manifest.files {
        let path = &file.path;
        let opened = open(&tree, path)
            .map_err(|error| refused!("code file {path}: {error}; {NOT_STARTED}"))?;
        let size = opened
            .metadata()
            .map_err(|error| refused!("code file {path}: {error}; {NOT_STARTED}"))?
            .len();
        if size != file.bytes {
            return Err(refused!(
                "code file {path}: its size differs from the frozen source; {NOT_STARTED}"
            ));
        }
    }
    Ok(source)
}
