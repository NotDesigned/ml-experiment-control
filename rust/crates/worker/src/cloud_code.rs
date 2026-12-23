//! Fetch the code source frozen in a package into its own Attempt, and prove it before
//! anything runs. Every Attempt has its own copy, so there is no shared cache to race
//! for and no lock to hold across nodes.
//!
//! The listing is published only after the tree is proven, and that is what says a tree
//! is complete. A directory rename would say it atomically, but the worker must not
//! need `renameat2` from the shared filesystem.
use crate::managed::{Error, Result};
use ml_exp_core::{
    cloud::launch::{CODE, Package},
    sources::{self, CodeFile, CodeManifest},
};
use ml_exp_io::directory::{Directory, EntryType, require_sealed, seal_regular};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsStr,
    io::{Read, Seek, SeekFrom, Write},
    os::unix::fs::PermissionsExt,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

const MANIFEST: &str = ".code-manifest.json";
const MANIFEST_BYTES: u64 = sources::MAX_CODE_LISTING_BYTES as u64;
const NOT_STARTED: &str = "training was not started";

/// `status` and `logs` show this, so it names the file and what it means for the job.
macro_rules! refused {
    ($($why:tt)*) => {
        Error::storage(concat!(file!(), ":", line!()), &format_args!($($why)*))
    };
}

mod cache;
mod shared;
pub(crate) use cache::require_published;
pub use cache::{deliver_ephemeral_code, read_package_code_file};
use cache::{deliver_from, published_sizes};
pub use shared::{check_shared, deliver, receive_shared, require_shared};

fn storage(error: std::io::Error) -> Failure {
    Failure::Final(Error::storage(concat!(file!(), ":", line!()), &error))
}
enum Failure {
    /// May pass by itself, and repeating the read has no effect on the server.
    Again(String),
    Final(Error),
}
fn repeated<T>(
    what: &str,
    cancelled: &AtomicBool,
    mut attempt: impl FnMut() -> std::result::Result<T, Failure>,
) -> Result<T> {
    let mut count = 0;
    loop {
        if cancelled.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        count += 1;
        match attempt() {
            Ok(value) => return Ok(value),
            Err(Failure::Final(error)) => return Err(error),
            Err(Failure::Again(why)) => {
                if count >= crate::retry::ATTEMPTS {
                    return Err(refused!(
                        "the code download gave up on {what}: {why}; {NOT_STARTED}"
                    ));
                }
                eprintln!("ML_EXPD_CODE=RETRY {count} of {what}: {why}");
                std::thread::sleep(crate::retry::delay(count));
            }
        }
    }
}
fn get(
    client: &reqwest::blocking::Client,
    url: &str,
    token: &str,
) -> std::result::Result<reqwest::blocking::Response, Failure> {
    let response = client.get(url).bearer_auth(token).send().map_err(|error| {
        Failure::Again(experiment_redact::redact_line(
            &error.without_url().to_string(),
        ))
    })?;
    let status = response.status().as_u16();
    if status == 200 {
        Ok(response)
    } else if crate::retry::may_pass(status) {
        Err(Failure::Again(format!("HTTP {status}")))
    } else {
        Err(Failure::Final(refused!(
            "the server refused the code download with HTTP {status}; {NOT_STARTED}"
        )))
    }
}
fn parse(bytes: &[u8], source: &str) -> Result<CodeManifest> {
    let manifest: Option<CodeManifest> = ml_exp_core::json::mapping(bytes)
        .ok()
        .and_then(|value| serde_json::from_value(serde_json::Value::Object(value)).ok());
    let manifest =
        manifest.ok_or_else(|| refused!("the code listing cannot be read; {NOT_STARTED}"))?;
    manifest
        .validate(source)
        .map_err(|_| refused!("the code listing is not one of {source}; {NOT_STARTED}"))?;
    Ok(manifest)
}
fn listing(
    client: &reqwest::blocking::Client,
    url: &str,
    token: &str,
    source: &str,
) -> std::result::Result<(Vec<u8>, CodeManifest), Failure> {
    let mut bytes = Vec::new();
    get(client, url, token)?
        .take(MANIFEST_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| Failure::Again(format!("the code listing: {error}")))?;
    if bytes.len() as u64 > MANIFEST_BYTES {
        return Err(Failure::Final(refused!(
            "the code listing is too large; {NOT_STARTED}"
        )));
    }
    let manifest = parse(&bytes, source).map_err(Failure::Final)?;
    Ok((bytes, manifest))
}
fn split(path: &str) -> (&str, &str) {
    path.rsplit_once('/').unwrap_or(("", path))
}
fn receive(
    response: &mut impl Read,
    file: &CodeFile,
    parent: &Directory,
) -> std::result::Result<(), Failure> {
    let path = &file.path;
    let (_, name) = split(path);
    let mut output = parent
        .create_new_regular(OsStr::new(name))
        .map_err(|error| {
            Failure::Final(refused!(
                "code file {path}: cannot be created: {error}; {NOT_STARTED}"
            ))
        })?;
    let mut remaining = file.bytes;
    let mut buffer = [0u8; 65536];
    while remaining > 0 {
        let limit = remaining.min(buffer.len() as u64) as usize;
        let count = response
            .read(&mut buffer[..limit])
            .map_err(|error| Failure::Again(format!("code file {path}: {error}")))?;
        if count == 0 {
            return Err(Failure::Again(format!(
                "code file {path}: the response ended early"
            )));
        }
        output.write_all(&buffer[..count]).map_err(|error| {
            Failure::Final(refused!(
                "code file {path}: cannot be written: {error}; {NOT_STARTED}"
            ))
        })?;
        remaining -= count as u64;
    }
    seal_regular(&output, file.executable).map_err(|error| {
        Failure::Final(refused!(
            "code file {path}: cannot be sealed: {error}; {NOT_STARTED}"
        ))
    })
}
fn fill(
    client: &reqwest::blocking::Client,
    url: &str,
    token: &str,
    tree: &Directory,
    manifest: &CodeManifest,
) -> std::result::Result<(), Failure> {
    let mut response = get(client, url, token)?;
    if response
        .content_length()
        .is_some_and(|bytes| bytes != manifest.total_bytes())
    {
        return Err(Failure::Again(
            "the code content is not the size of its listing".into(),
        ));
    }
    fill_from(&mut response, tree, manifest)
}
/// The files of the listing, one after another in its order, and nothing after them.
fn fill_from(
    response: &mut impl Read,
    tree: &Directory,
    manifest: &CodeManifest,
) -> std::result::Result<(), Failure> {
    let mut opened = BTreeMap::from([(String::new(), tree.clone())]);
    // Sorted, so a parent comes before everything inside it.
    for path in &manifest.directories {
        let (parent, name) = split(path);
        let parent = opened.get(parent).ok_or(Failure::Final(Error::Binding))?;
        let child = parent.create_new_child(OsStr::new(name)).map_err(storage)?;
        opened.insert(path.clone(), child);
    }
    for file in &manifest.files {
        let parent = opened
            .get(split(&file.path).0)
            .ok_or(Failure::Final(Error::Binding))?;
        receive(&mut *response, file, parent)?;
    }
    match response.read(&mut [0u8; 1]) {
        Ok(0) => {}
        Ok(_) => {
            return Err(Failure::Final(refused!(
                "the code content is longer than its listing; {NOT_STARTED}"
            )));
        }
        Err(error) => {
            return Err(Failure::Again(format!(
                "the end of the code content: {error}"
            )));
        }
    }
    ml_exp_io::datasets::seal(tree).map_err(storage)
}
fn extract(
    client: &reqwest::blocking::Client,
    url: &str,
    token: &str,
    attempt: &Directory,
    manifest: &CodeManifest,
) -> std::result::Result<Directory, Failure> {
    let tree = attempt
        .create_new_child(OsStr::new(CODE))
        .map_err(storage)?;
    if let Err(failure) = fill(client, url, token, &tree, manifest) {
        // Never verified and never used, so this is a staging tree and not code.
        ml_exp_io::datasets::remove_staging(attempt, &tree).map_err(storage)?;
        return Err(failure);
    }
    Ok(tree)
}
fn open(tree: &Directory, path: &str) -> std::io::Result<std::fs::File> {
    let (parents, name) = split(path);
    let mut directory = tree.clone();
    if !parents.is_empty() {
        for part in parents.split('/') {
            directory = directory.child(OsStr::new(part), false)?;
        }
    }
    directory.open_regular_read(OsStr::new(name))
}
/// Nothing more than the listing, and nothing that can be written to.
fn check_shape(
    directory: &Directory,
    prefix: &str,
    directories: &BTreeSet<&str>,
    files: &BTreeSet<&str>,
) -> Result<()> {
    if directory
        .mode()
        .map_err(crate::managed::storage_failure!())?
        & 0o222
        != 0
    {
        let shown = if prefix.is_empty() { CODE } else { prefix };
        return Err(refused!(
            "code directory {shown}: is writable; {NOT_STARTED}"
        ));
    }
    let names = directory
        .entry_names_limited(ml_exp_core::artifacts::MAX_FILES)
        .map_err(crate::managed::storage_failure!())?;
    for name in names {
        let text = name.to_string_lossy();
        let path = if prefix.is_empty() {
            text.into_owned()
        } else {
            format!("{prefix}/{text}")
        };
        let kind = directory
            .entry_type(&name)
            .map_err(crate::managed::storage_failure!())?;
        if kind == Some(EntryType::Directory) && directories.contains(path.as_str()) {
            let child = directory
                .child(&name, false)
                .map_err(crate::managed::storage_failure!())?;
            check_shape(&child, &path, directories, files)?;
        } else if !(kind == Some(EntryType::Regular) && files.contains(path.as_str())) {
            return Err(refused!(
                "code file {path}: is not part of the frozen source; {NOT_STARTED}"
            ));
        }
    }
    Ok(())
}
/// Each file against the listing, which names one that differs, and then the whole tree
/// against the source's identity, which is what proves the listing itself.
fn verify(tree: &Directory, manifest: &CodeManifest, source: &str) -> Result<()> {
    let plan = manifest
        .validate(source)
        .map_err(|_| refused!("the code listing is not one of {source}; {NOT_STARTED}"))?;
    check_shape(
        tree,
        "",
        &manifest.directories.iter().map(String::as_str).collect(),
        &manifest.files.iter().map(|f| f.path.as_str()).collect(),
    )?;
    for file in &manifest.files {
        let path = &file.path;
        let mut opened = open(tree, path)
            .map_err(|error| refused!("code file {path}: {error}; {NOT_STARTED}"))?;
        require_sealed(&opened)
            .map_err(|_| refused!("code file {path}: is writable; {NOT_STARTED}"))?;
        let mode = opened
            .metadata()
            .map_err(|error| refused!("code file {path}: {error}; {NOT_STARTED}"))?
            .permissions()
            .mode();
        if (mode & 0o111 != 0) != file.executable {
            return Err(refused!(
                "code file {path}: its executable bit differs from the frozen source; {NOT_STARTED}"
            ));
        }
        let (sha256, bytes) = ml_exp_io::artifacts::hash(&mut opened)
            .map_err(|error| refused!("code file {path}: {error}; {NOT_STARTED}"))?;
        if bytes != file.bytes || sha256 != file.sha256 {
            return Err(refused!(
                "code file {path}: its content differs from the frozen source; {NOT_STARTED}"
            ));
        }
    }
    let found = sources::tree_source_id(plan, |path, offset, len| {
        let mut file = open(tree, path)?;
        file.seek(SeekFrom::Start(offset))?;
        let mut bytes = vec![0; len];
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    })
    .map_err(crate::managed::storage_failure!())?;
    if found != source {
        return Err(refused!(
            "the code is {found}, not the frozen {source}; {NOT_STARTED}"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
