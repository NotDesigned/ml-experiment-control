//! Exact result requests plus a streaming local verification shell. Complete
//! files are durable before ACK; GET/download never authorizes deletion alone.
use crate::{Client, Error, session};
use ml_exp_core::{
    artifacts::{self, publication::State},
    multipart,
    operations::validate_action_id,
};
use ml_exp_io::directory::Directory;
use serde_json::{Value, json};
use std::{
    fs::File,
    path::{Path, PathBuf},
};
mod files;
pub use files::{cat as cat_file, download as download_file, list as files, logs as verified_logs};
#[derive(Clone)]
pub struct Plan {
    path: String,
    body: Option<Vec<u8>>,
    action: String,
}
impl Plan {
    pub(crate) fn path(&self) -> &str {
        &self.path
    }
    pub(crate) fn body(&self) -> Option<&[u8]> {
        self.body.as_deref()
    }
}
fn invalid() -> Error {
    Error::Observation("invalid exact artifact identity or archive proof; no acknowledgement sent")
}
fn enabled(health: &Value) -> Result<(), Error> {
    session::validate_health(health)?;
    if !health["capabilities"]
        .as_array()
        .is_some_and(|a| a.iter().any(|v| v == "native-artifacts.v1"))
    {
        return Err(Error::Observation(
            "server has not enabled native-artifacts.v1",
        ));
    }
    Ok(())
}
pub fn plan(action: &str, operation: &str, body: Option<Value>) -> Result<Plan, Error> {
    validate_action_id(action).map_err(|_| invalid())?;
    if !matches!(
        (operation, body.is_some()),
        ("artifacts", false)
            | ("collect", true)
            | ("acknowledge", true)
            | ("download-ticket", true)
    ) {
        return Err(invalid());
    }
    let body = body
        .map(|v| serde_json::to_vec(&v).map_err(|_| invalid()))
        .transpose()?;
    if body.as_ref().is_some_and(|b| b.len() > 8 * 1024 * 1024) {
        return Err(invalid());
    }
    Ok(Plan {
        path: format!("/api/submissions/{action}/{operation}"),
        body,
        action: action.into(),
    })
}
pub fn validate(plan: &Plan, value: Value) -> Result<(Value, State), Error> {
    if value["submission_id"] != plan.action || value["scheduler_mutation_performed"] != false {
        return Err(Error::Response);
    }
    let state: State =
        serde_json::from_value(value["state"].clone()).map_err(|_| Error::Response)?;
    state.validate().map_err(|_| Error::Response)?;
    if value["download_available"] != state.available().map_err(|_| Error::Response)? {
        return Err(Error::Response);
    }
    Ok((value, state))
}
pub fn observe(
    client: &Client,
    action: &str,
    collect: bool,
    health: &Value,
) -> Result<Value, Error> {
    enabled(health)?;
    let plan = plan(
        action,
        if collect { "collect" } else { "artifacts" },
        if collect { Some(json!({})) } else { None },
    )?;
    let result = client.send_artifact(&plan)?;
    if collect
        && result["submission_id"] == action
        && result["status"] == "COLLECTING"
        && result["download_available"] == false
        && result["training_replayed"] == false
        && result["synchronization"]["resources"]["gpus"] == 0
    {
        let digest = ml_exp_core::canonical::digest(&json!(["native-cloud-collect.v1", action]))
            .map_err(|_| Error::Response)?;
        if result["synchronization"]["request_id"] != digest[..32]
            || result["synchronization"]["training_replayed"] != false
        {
            return Err(Error::Response);
        }
        let mut result = result;
        result["collector"] = collector_summary(&result["synchronization"]);
        return Ok(result);
    }
    Ok(validate(&plan, result)?.0)
}
fn collector_state(sync: &Value) -> ml_exp_core::state::RunState {
    use ml_exp_core::state::RunState;
    let job = if sync["retry"].is_object() {
        &sync["retry"]["job"]
    } else {
        &sync["job"]
    };
    let observation = &job["observation"];
    if !job["diagnostic"].is_null()
        || observation["job_id"].as_str().is_none_or(str::is_empty)
        || job["handle"]["job_id"] != observation["job_id"]
    {
        return RunState::Unknown;
    }
    serde_json::from_value(observation["state"].clone()).unwrap_or(RunState::Unknown)
}

fn collector_summary(sync: &Value) -> Value {
    json!({"request_id":sync["request_id"], "state":collector_state(sync), "source":"retained-sync-evidence"})
}

pub fn collector_message(summary: &Value) -> String {
    format!(
        "{}collector state={} request={}",
        if summary["status_read_failed"] == true {
            "status read failed, "
        } else {
            "last recorded "
        },
        summary["state"].as_str().unwrap_or("UNKNOWN"),
        summary["request_id"].as_str().unwrap_or("unknown")
    )
}

fn published_files(client: &Client, action: &str, health: &Value) -> Result<Option<Value>, Error> {
    match files(client, action, health) {
        Ok(list) => Ok(Some(list)),
        Err(e)
            if matches!(
                e.code().as_str(),
                "ARTIFACT_NOT_PUBLISHED" | "ARTIFACTS_NOT_READY"
            ) =>
        {
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

pub enum Collection {
    Published(Value),
    Pending(Value),
}

impl Collection {
    pub fn require_archive(self) -> Result<Value, Error> {
        match self {
            Self::Published(list) => Ok(list),
            Self::Pending(summary) => Err(Error::Submit(format!(
                "timed out waiting for verified result publication ({})",
                collector_message(&summary)
            ))),
        }
    }
}

pub fn collect_files(
    client: &Client,
    action: &str,
    health: &Value,
    force: bool,
    wait: Option<u64>,
    quiet: bool,
) -> Result<Collection, Error> {
    if !force {
        if let Some(list) = published_files(client, action, health)? {
            return Ok(Collection::Published(list));
        }
    }
    let response = observe(client, action, true, health)?;
    if response["status"] != "COLLECTING" {
        return files(client, action, health).map(Collection::Published);
    }
    let sync = &response["synchronization"];
    let Some(seconds) = wait else {
        return Ok(Collection::Pending(collector_summary(sync)));
    };
    if !quiet {
        eprintln!(
            "waiting for 0-GPU result/state collector (up to {seconds}s, {})",
            collector_message(&collector_summary(sync))
        );
    }
    wait_for_publication(
        sync,
        seconds,
        || published_files(client, action, health),
        |request_id| {
            let plan = crate::submissions::plan(crate::submissions::Command::SyncStatus {
                submission: action,
                request_id,
            })?;
            crate::submissions::execute(client, &plan, health)
        },
    )
}

fn wait_for_publication(
    sync: &Value,
    seconds: u64,
    mut read_archive: impl FnMut() -> Result<Option<Value>, Error>,
    read_status: impl FnOnce(&str) -> Result<Value, Error>,
) -> Result<Collection, Error> {
    use std::time::{Duration, Instant};
    let start = Instant::now();
    loop {
        if let Some(list) = read_archive()? {
            return Ok(Collection::Published(list));
        }
        let remaining = Duration::from_secs(seconds).saturating_sub(start.elapsed());
        if remaining.is_zero() {
            break;
        }
        std::thread::sleep(remaining.min(Duration::from_secs(5)));
    }
    let request_id = sync["request_id"].as_str().ok_or(Error::Response)?;
    let status = read_status(request_id);
    // Publication can race the status read, even when that read fails.
    if let Some(list) = read_archive()? {
        return Ok(Collection::Published(list));
    }
    Ok(Collection::Pending(match status {
        Ok(value) => collector_summary(&value["synchronization"]),
        Err(_) => json!({"request_id":request_id,"state":"UNKNOWN","status_read_failed":true}),
    }))
}

#[test]
fn timeout_rechecks_publication_even_when_status_is_unreadable() {
    let sync = json!({"request_id":"b".repeat(32),"job":{
        "handle":{"job_id":"sample"},"observation":{"job_id":"sample","state":"RUNNING"}}});
    assert_eq!(collector_summary(&sync)["state"], "RUNNING");
    let archive = json!({"source":"verified_result_archive","files":[{"path":"diagnostics.json"}]});
    for available in [false, true] {
        let reads = std::cell::Cell::new(0);
        let result = wait_for_publication(
            &sync,
            0,
            || {
                reads.set(reads.get() + 1);
                Ok((available && reads.get() == 3).then(|| archive.clone()))
            },
            |id| {
                assert_eq!(sync["request_id"], id);
                assert_eq!(reads.replace(2), 1);
                Err(Error::Observation("sensitive diagnostic"))
            },
        )
        .unwrap();
        assert_eq!(reads.get(), 3);
        if available {
            assert_eq!(result.require_archive().unwrap(), archive);
        } else {
            let message = result.require_archive().unwrap_err().to_string();
            assert!(message.contains("status read failed"));
            assert!(message.contains("UNKNOWN"));
            assert!(!message.contains("RUNNING"));
            assert!(!message.contains("sensitive"));
        }
    }
}

#[test]
fn collector_success_without_publication_is_not_a_verified_download() {
    let mut sync = json!({"request_id":"a".repeat(32),"job":{
        "handle":{"job_id":"synthetic"}, "observation":{"job_id":"synthetic","state":"SUCCEEDED"}}});
    let summary = collector_summary(&sync);
    let rendered = crate::presentation::results(
        "demo",
        "sample",
        &json!({
            "status":"COLLECTING", "collector":summary, "synchronization":sync
        }),
    );
    assert!(rendered.contains("collector state=SUCCEEDED"));
    assert!(!rendered.contains("synthetic"));
    let err = Collection::Pending(summary)
        .require_archive()
        .unwrap_err()
        .to_string();
    assert!(err.contains("SUCCEEDED"));
    assert!(!err.contains("synthetic"));
    sync["job"]["observation"]["state"] = json!("FAILED");
    assert_eq!(collector_summary(&sync)["state"], "FAILED");
    sync["job"]["diagnostic"] = json!("private detail");
    assert_eq!(collector_summary(&sync)["state"], "UNKNOWN");
    sync["job"]["diagnostic"] = Value::Null;
    sync["job"]["handle"]["job_id"] = json!("different");
    assert_eq!(collector_summary(&sync)["state"], "UNKNOWN");
    sync["retry"] = json!({"job":null});
    assert_eq!(collector_summary(&sync)["state"], "UNKNOWN");
}

pub struct DownloadPlan {
    path: String,
    bytes: u64,
}
impl DownloadPlan {
    pub(crate) fn path(&self) -> &str {
        &self.path
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}
fn destination(path: &Path) -> Result<PathBuf, Error> {
    let path = if path.is_absolute() {
        path.to_owned()
    } else {
        std::env::current_dir().map_err(|_| invalid())?.join(path)
    };
    if path.file_name().is_none()
        || path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(invalid());
    }
    let parent = resolved(path.parent().ok_or_else(invalid)?).map_err(|_| invalid())?;
    Directory::open(&parent, false).map_err(|_| invalid())?;
    Ok(parent.join(path.file_name().ok_or_else(invalid)?))
}
/// The user chose this directory, so links leading to it are theirs. Resolve them once;
/// everything below the result is still opened without following links. Windows keeps the
/// given path, where canonical paths take the verbatim form.
fn resolved(dir: &Path) -> std::io::Result<PathBuf> {
    if cfg!(unix) {
        dir.canonicalize()
    } else {
        Ok(dir.to_owned())
    }
}
fn output_directory(dir: &Path) -> Result<(PathBuf, Directory), Error> {
    if cfg!(unix) {
        std::fs::create_dir_all(dir).map_err(local_output)?;
    }
    let dir = resolved(dir).map_err(local_output)?;
    let root = Directory::open(&dir, true).map_err(local_output)?;
    Ok((dir, root))
}
/// A repeated command verifies the existing complete local tar and sends only
/// the same proof. It never overwrites a file or redownloads after release.
pub fn download(
    client: &Client,
    action: &str,
    output: &Path,
    release: bool,
    health: &Value,
) -> Result<Value, Error> {
    download_verified(client, action, output, release, health, None)
}

fn verify_existing_archive(
    output: &Path,
    receipt: &artifacts::ArchiveReceipt,
) -> Result<artifacts::DownloadProof, Error> {
    let name = output.file_name().ok_or_else(invalid)?;
    let mut file = Directory::open(output.parent().ok_or_else(invalid)?, false)
        .and_then(|parent| parent.open_regular_read(name))
        .map_err(|_| invalid())?;
    ml_exp_io::artifacts::verify(&mut file, receipt).map_err(|_| {
        Error::Observation(
            "existing local archive differs; it was not overwritten and no ACK was sent",
        )
    })
}

type Extraction<'a> = &'a mut dyn FnMut(&mut File) -> Result<(), Error>;

trait ArchiveTransport {
    fn send_artifact(&self, plan: &Plan) -> Result<Value, Error>;
    fn download_artifact(&self, plan: &DownloadPlan, file: &mut File) -> Result<(), Error>;
    fn download_object(&self, url: &str, bytes: u64, file: &mut File) -> Result<u64, Error>;
}

impl ArchiveTransport for Client {
    fn send_artifact(&self, plan: &Plan) -> Result<Value, Error> {
        Client::send_artifact(self, plan)
    }

    fn download_artifact(&self, plan: &DownloadPlan, file: &mut File) -> Result<(), Error> {
        Client::download_artifact(self, plan, file)
    }

    fn download_object(&self, url: &str, bytes: u64, file: &mut File) -> Result<u64, Error> {
        Client::download_object(self, url, bytes, file)
    }
}

fn download_verified(
    client: &impl ArchiveTransport,
    action: &str,
    output: &Path,
    release: bool,
    health: &Value,
    extract: Option<Extraction<'_>>,
) -> Result<Value, Error> {
    enabled(health)?;
    let output = destination(output)?;
    let metadata_plan = plan(action, "artifacts", None)?;
    let (metadata, state) = validate(&metadata_plan, client.send_artifact(&metadata_plan)?)?;
    let direct = metadata["download"]["kind"] == "oss-parts";
    let receipt = &state.bundle.archive;
    let reused = match std::fs::symlink_metadata(&output) {
        Ok(m) => {
            if !m.is_file() || m.file_type().is_symlink() {
                return Err(Error::Observation(
                    "--output must name a file to write the archive to, not a directory or link",
                ));
            }
            true
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(_) => return Err(invalid()),
    };
    let proof = if reused {
        if extract.is_some() {
            return Err(Error::Observation(
                "temporary archive destination changed before download",
            ));
        }
        verify_existing_archive(&output, receipt)?
    } else {
        if !state.available().map_err(|_| invalid())? {
            return Err(Error::Observation(
                "archive was released; no remote checkpoint or original output is deleted",
            ));
        }
        let mut temporary = tempfile::NamedTempFile::new_in(output.parent().ok_or_else(invalid)?)
            .map_err(|_| invalid())?;
        let plan = DownloadPlan {
            path: format!("/api/submissions/{action}/artifacts/{}", receipt.sha256),
            bytes: receipt.bytes,
        };
        if direct {
            let part_bytes = multipart::PART_BYTES;
            let count = receipt.bytes.div_ceil(part_bytes);
            if metadata["download"]["part_bytes"] != part_bytes
                || metadata["download"]["part_count"] != count
                || count > multipart::MAX_PARTS
            {
                return Err(Error::Response);
            }
            for part in 0..count {
                let request = self::plan(action, "download-ticket", Some(json!({"part":part})))?;
                let ticket = client.send_artifact(&request)?;
                let bytes = (receipt.bytes - part * part_bytes).min(part_bytes);
                if ticket["part"] != part
                    || ticket["bytes"] != bytes
                    || ticket["headers"] != json!({})
                {
                    return Err(Error::Response);
                }
                let crc64 = client.download_object(
                    ticket["url"].as_str().ok_or(Error::Response)?,
                    bytes,
                    temporary.as_file_mut(),
                )?;
                if !crate::transport::crc64_matches(&ticket, crc64) {
                    return Err(Error::Observation(
                        "a downloaded part differs from what the worker uploaded (CRC-64); no ACK was sent",
                    ));
                }
            }
        } else {
            client.download_artifact(&plan, temporary.as_file_mut())?;
        }
        temporary.as_file().sync_all().map_err(|_| invalid())?;
        let proof =
            ml_exp_io::artifacts::verify(temporary.as_file_mut(), receipt).map_err(|_| {
                Error::Observation("download hash or file manifest differs; no ACK was sent")
            })?;
        let mut saved = temporary.persist_noclobber(&output).map_err(|_| {
            Error::Observation("destination changed; no existing file was overwritten or ACK sent")
        })?;
        ml_exp_io::sync_directory(output.parent().ok_or_else(invalid)?).map_err(|_| invalid())?;
        if let Some(unpack) = extract {
            if let Err(error) = unpack(&mut saved) {
                drop(saved);
                let _ = std::fs::remove_file(&output);
                return Err(error);
            }
        }
        proof
    };
    artifacts::proof_matches(receipt, &proof).map_err(|_| invalid())?;
    let ack = plan(
        action,
        "acknowledge",
        Some(json!({"proof":proof,"release":release})),
    )?;
    let acknowledge = || -> Result<State, Error> {
        use artifacts::RetentionStatus;
        let advance = |previous: &State| -> Result<State, Error> {
            let (_, next) = validate(&ack, client.send_artifact(&ack)?)?;
            previous
                .validate_successor(&next)
                .map_err(|_| Error::Response)?;
            if next.acknowledgement.as_ref().map(|a| &a.proof) != Some(&proof)
                || (release && next.retention.status == RetentionStatus::Keep)
                || (!release
                    && previous.retention.status == RetentionStatus::Keep
                    && next.retention.status != RetentionStatus::Keep)
            {
                return Err(Error::Response);
            }
            Ok(next)
        };
        let mut after = advance(&state)?;
        if direct && release {
            for _ in 0..1024 {
                if after.retention.status == RetentionStatus::Released {
                    break;
                }
                after = advance(&after)?;
            }
            if after.retention.status != RetentionStatus::Released {
                return Err(Error::Observation(
                    "archive verified locally; release remains pending",
                ));
            }
        }
        Ok(after)
    };
    let after = acknowledge()
        .map_err(|error| Error::ArtifactAcknowledgementUnconfirmed(Box::new(error)))?;
    Ok(
        json!({"submission_id":action,"local_archive":output,"local_archive_verified":true,"reused_existing_archive":reused,"skipped":after.bundle.skipped,"release_requested":release,"retention":after.retention,"scheduler_mutation_performed":false}),
    )
}

fn matches_any_result_glob(rel_str: &str, globs: &[String]) -> bool {
    if globs.is_empty() {
        return true;
    }
    let clean = rel_str.trim_start_matches("./");
    let base = clean.rsplit('/').next().unwrap_or(clean);
    globs.iter().any(|raw_pat| {
        let pat = raw_pat.trim().trim_start_matches("./");
        if pat.is_empty() {
            return false;
        }
        if crate::presentation::glob_match(pat, clean) {
            return true;
        }
        // When pattern has no `/` (e.g. `*eval_results.json` or `eval_results.json`),
        // also match against the file's basename in any subdirectory.
        if !pat.contains('/') && crate::presentation::glob_match(pat, base) {
            return true;
        }
        false
    })
}

/// Selective file download (`ml-exp results <RUN> --glob '*eval_results.json'`).
/// Inspects the verified archive manifest first; when <= 4 files match, streams
/// only those exact verified files via `download_file` without unpacking the rest
/// of the archive. Never sends a server-release acknowledgement.
pub fn download_and_extract_filtered(
    client: &Client,
    action: &str,
    output_dir: &Path,
    globs: &[String],
    health: &Value,
) -> Result<Value, Error> {
    if globs.is_empty() {
        return download_and_extract(client, action, output_dir, false, health);
    }
    let dir = if output_dir.is_absolute() {
        output_dir.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|_| invalid())?
            .join(output_dir)
    };
    if dir
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(invalid());
    }

    let listed = files(client, action, health)?;
    let empty_arr = Vec::new();
    let all_files = listed["files"].as_array().unwrap_or(&empty_arr);
    let total_files = all_files.len();

    let mut matched_paths: Vec<(String, String, u64)> = Vec::new();
    for entry in all_files {
        let Some(raw_p) = entry.get("path").and_then(Value::as_str) else {
            continue;
        };
        let rel = raw_p.strip_prefix("outputs/").unwrap_or(raw_p);
        if matches_any_result_glob(rel, globs) {
            let bytes = entry.get("bytes").and_then(Value::as_u64).unwrap_or(0);
            matched_paths.push((raw_p.to_owned(), rel.to_owned(), bytes));
        }
    }

    output_directory(&dir)?;
    if matched_paths.is_empty() {
        return Ok(json!({
            "submission_id": action,
            "extracted_dir": dir,
            "files_extracted": 0,
            "total_archive_files": total_files,
            "glob_patterns": globs,
            "matched_files": [],
            "scheduler_mutation_performed": false,
        }));
    }

    let matched_rel_names: Vec<String> = matched_paths.iter().map(|(_, r, _)| r.clone()).collect();
    if matched_paths.len() <= 4 {
        for (archive_path, rel_path, _) in &matched_paths {
            let dst = dir.join(rel_path);
            if let Some(parent) = dst.parent() {
                std::fs::create_dir_all(parent).map_err(|_| invalid())?;
            }
            // If an identical or older file already exists locally, remove before Noclobber persist
            // so repeated `ml-exp results <RUN> --glob ...` works idempotently like full unpack.
            if dst.is_file() {
                let _ = std::fs::remove_file(&dst);
            }
            download_file(client, action, archive_path, &dst, health)?;
        }
        return Ok(json!({
            "submission_id": action,
            "extracted_dir": dir,
            "files_extracted": matched_paths.len(),
            "total_archive_files": total_files,
            "glob_patterns": globs,
            "matched_files": matched_rel_names,
            "scheduler_mutation_performed": false,
        }));
    }

    let (mut result, extracted_count) =
        unpack_download(client, action, &dir, false, health, globs)?;

    if let Some(obj) = result.as_object_mut() {
        obj.remove("local_archive");
        obj.insert("extracted_dir".into(), json!(dir));
        obj.insert("files_extracted".into(), json!(extracted_count));
        obj.insert("total_archive_files".into(), json!(total_files));
        obj.insert("glob_patterns".into(), json!(globs));
        obj.insert("matched_files".into(), json!(matched_rel_names));
    }
    Ok(result)
}

/// Extract verified members before sending the archive acknowledgement.
pub fn download_and_extract(
    client: &Client,
    action: &str,
    output_dir: &Path,
    release: bool,
    health: &Value,
) -> Result<Value, Error> {
    let dir = if output_dir.is_absolute() {
        output_dir.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|_| invalid())?
            .join(output_dir)
    };
    if dir
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(invalid());
    }
    let (mut result, extracted_count) =
        unpack_download(client, action, &dir, release, health, &[])?;

    if let Some(obj) = result.as_object_mut() {
        obj.remove("local_archive");
        obj.insert("extracted_dir".into(), json!(dir));
        obj.insert("files_extracted".into(), json!(extracted_count));
    }
    Ok(result)
}

fn local_output(_: std::io::Error) -> Error {
    Error::Observation(
        "cannot unpack verified results locally; check directory permissions, file conflicts and free space; no acknowledgement sent",
    )
}

fn unpack_download(
    client: &impl ArchiveTransport,
    action: &str,
    dir: &Path,
    release: bool,
    health: &Value,
    globs: &[String],
) -> Result<(Value, usize), Error> {
    let (dir, root) = output_directory(dir)?;
    let temporary = tempfile::Builder::new()
        .suffix(".tar")
        .tempfile_in(&dir)
        .map_err(local_output)?;
    let path = temporary.path().to_owned();
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(invalid)?;
    temporary.close().map_err(local_output)?;
    let mut count = 0;
    let mut extract = |file: &mut File| {
        count = unpack_tar_into_filtered(file, &root, globs, name)?;
        Ok(())
    };
    let result = download_verified(client, action, &path, release, health, Some(&mut extract))
        .map_err(|error| extraction_error(error, name))?;
    let _ = std::fs::remove_file(path);
    Ok((result, count))
}

fn extraction_error(error: Error, name: &str) -> Error {
    match error {
        Error::ArtifactAcknowledgementUnconfirmed(source) => Error::ExtractedArchiveUnconfirmed {
            archive: name.to_owned(),
            source,
        },
        other => other,
    }
}

fn unpack_tar_into_filtered(
    file: &mut File,
    root: &Directory,
    globs: &[String],
    reserved: &str,
) -> Result<usize, Error> {
    use std::io::Seek;
    file.rewind().map_err(local_output)?;
    let mut archive = tar::Archive::new(file);
    let mut count = 0;
    for entry in archive.entries().map_err(|_| Error::Response)? {
        let mut entry = entry.map_err(|_| Error::Response)?;
        let path = entry.path_bytes().into_owned();
        let rel = std::str::from_utf8(&path)
            .ok()
            .and_then(|p| p.strip_prefix("outputs/"))
            .filter(|p| artifacts::publication::export_path(p))
            .ok_or_else(invalid)?;
        if !entry.header().entry_type().is_file()
            || rel
                .split('/')
                .next()
                .is_some_and(|n| n.eq_ignore_ascii_case(reserved))
        {
            return Err(invalid());
        }
        if !matches_any_result_glob(rel, globs) {
            continue;
        }
        let mut parts = rel.split('/');
        let name = parts.next_back().ok_or_else(invalid)?;
        let mut parent = root.clone();
        for part in parts {
            parent = parent.child(part.as_ref(), true).map_err(local_output)?;
        }
        write_member(&parent, name.as_ref(), &mut entry).map_err(local_output)?;
        count += 1;
    }
    Ok(count)
}

#[cfg(unix)]
fn write_member(
    parent: &Directory,
    name: &std::ffi::OsStr,
    entry: &mut impl std::io::Read,
) -> std::io::Result<()> {
    use ml_exp_io::directory::LockOptions;
    use std::os::unix::fs::MetadataExt;
    let mut output = parent.lock(
        name,
        LockOptions {
            create: true,
            write: true,
            ..Default::default()
        },
    )?;
    if output.metadata()?.nlink() != 1 {
        return Err(std::io::Error::other("shared output file"));
    }
    output.set_len(0)?;
    std::io::copy(entry, &mut *output)?;
    output.sync_all()
}

#[cfg(windows)]
fn write_member(
    parent: &Directory,
    name: &std::ffi::OsStr,
    entry: &mut impl std::io::Read,
) -> std::io::Result<()> {
    use ml_exp_io::directory::EntryType;
    let existing = match parent.entry_type(name)? {
        Some(EntryType::Regular) => true,
        None => false,
        _ => return Err(std::io::Error::other("invalid result file")),
    };
    // Replace the directory entry without truncating any other hard link.
    let mut temporary = tempfile::NamedTempFile::new_in(parent.path())?;
    std::io::copy(entry, temporary.as_file_mut())?;
    temporary.as_file().sync_all()?;
    let path = parent.path().join(name);
    if existing {
        temporary.persist(path).map_err(|e| e.error)?;
    } else {
        temporary.persist_noclobber(path).map_err(|e| e.error)?;
    }
    Ok(())
}

#[cfg(test)]
mod extraction_tests {
    use super::*;

    fn archive(dir: &Directory, relative: &str) -> (File, artifacts::ArchiveReceipt) {
        let source = tempfile::tempdir().unwrap();
        let root = Directory::open(source.path(), false).unwrap();
        let mut parent = root.clone();
        let mut parts = relative.split('/');
        let leaf = parts.next_back().unwrap();
        for part in parts {
            parent = parent.child(part.as_ref(), true).unwrap();
        }
        parent.publish_new(leaf.as_ref(), b"verified").unwrap();
        let mut file = File::create_new(dir.path().join("saved.tar")).unwrap();
        let (sha256, bytes, files, _) =
            ml_exp_io::artifacts::pack(&root, &mut file, &Default::default()).unwrap();
        let receipt = artifacts::ArchiveReceipt {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
            object_key: format!("demo/train/attempt-001/{sha256}.tar"),
            sha256,
            bytes,
            files,
        };
        ml_exp_io::artifacts::verify(&mut file, &receipt).unwrap();
        (file, receipt)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn unpack_verified_member_beyond_absolute_path_limit_twice() {
        let temp = tempfile::tempdir().unwrap();
        let root = Directory::open(temp.path(), false).unwrap();
        let prefix = format!("{}/", "a".repeat(239)).repeat(17);
        let relative = format!("{prefix}metrics.json");
        assert!(relative.len() <= artifacts::MAX_PATH);
        assert!(temp.path().join(&relative).as_os_str().len() > 4096);
        let (mut file, _) = archive(&root, &relative);
        for _ in 0..2 {
            assert_eq!(
                unpack_tar_into_filtered(&mut file, &root, &[], "saved.tar").unwrap(),
                1
            );
            let mut parent = root.clone();
            for part in prefix.split_terminator('/') {
                parent = parent.child(part.as_ref(), false).unwrap();
            }
            assert_eq!(
                parent.read_regular("metrics.json".as_ref(), 16).unwrap(),
                b"verified"
            );
        }
    }

    #[test]
    fn unpack_never_truncates_a_shared_output() {
        let temp = tempfile::tempdir().unwrap();
        let root = Directory::open(temp.path(), false).unwrap();
        let (mut file, _) = archive(&root, "result");
        let other = temp.path().join("other");
        std::fs::write(&other, b"unchanged").unwrap();
        std::fs::hard_link(&other, temp.path().join("result")).unwrap();
        let result = unpack_tar_into_filtered(&mut file, &root, &[], "saved.tar");
        #[cfg(unix)]
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("no acknowledgement sent")
        );
        #[cfg(windows)]
        assert_eq!(result.unwrap(), 1);
        assert_eq!(std::fs::read(other).unwrap(), b"unchanged");
    }

    const ACTION: &str = "action-0123456789abcdef";

    struct Stream {
        state: State,
        bytes: Vec<u8>,
        downloads: std::cell::Cell<usize>,
        acknowledgements: std::cell::Cell<usize>,
        fault: &'static str,
    }

    impl ArchiveTransport for Stream {
        fn send_artifact(&self, plan: &Plan) -> Result<Value, Error> {
            let mut state = self.state.clone();
            if let Some(body) = plan.body() {
                assert_eq!(
                    plan.path(),
                    format!("/api/submissions/{ACTION}/acknowledge")
                );
                let count = self.acknowledgements.get() + 1;
                self.acknowledgements.set(count);
                let request: Value = serde_json::from_slice(body).unwrap();
                assert_eq!(request["release"], false);
                let proof = serde_json::from_value(request["proof"].clone()).unwrap();
                state = state
                    .acknowledge(
                        proof,
                        "2026-01-01T00:00:00Z",
                        count == 1 && self.fault == "release",
                    )
                    .unwrap();
                if count == 1 {
                    match self.fault {
                        "invalid" => return Ok(Value::Null),
                        "missing proof" => state = self.state.clone(),
                        "wrong proof" => {
                            state.acknowledgement.as_mut().unwrap().proof.archive_bytes += 1;
                            return Ok(json!({"submission_id":ACTION,"download_available":true,
                                "scheduler_mutation_performed":false,"state":state}));
                        }
                        "wrong bundle" => {
                            state.bundle.config_sha256 = format!("sha256:{}", "3".repeat(64))
                        }
                        "release" => {}
                        _ => panic!("unexpected acknowledgement"),
                    }
                }
            } else {
                assert_eq!(plan.path(), format!("/api/submissions/{ACTION}/artifacts"));
            }
            Ok(
                json!({"submission_id":ACTION,"download_available":state.available().unwrap(),
                "scheduler_mutation_performed":false,"state":state}),
            )
        }

        fn download_artifact(&self, plan: &DownloadPlan, file: &mut File) -> Result<(), Error> {
            use std::io::Write;
            assert!(plan.path().ends_with(&self.state.bundle.archive.sha256));
            assert_eq!(plan.bytes(), self.bytes.len() as u64);
            self.downloads.set(self.downloads.get() + 1);
            file.write_all(&self.bytes).unwrap();
            Ok(())
        }

        fn download_object(&self, _: &str, _: u64, _: &mut File) -> Result<u64, Error> {
            panic!("unexpected direct download")
        }
    }

    #[test]
    fn streamed_extraction_gates_ack_and_recovers_after_invalid_replies() {
        use artifacts::publication::{Bundle, CONTRACT};
        let source = tempfile::tempdir().unwrap();
        let root = Directory::open(source.path(), false).unwrap();
        let (file, receipt) = archive(&root, "result");
        drop(file);
        let state = State::new(Bundle {
            contract: CONTRACT.into(),
            intent_sha256: format!("sha256:{}", "1".repeat(64)),
            config_sha256: format!("sha256:{}", "2".repeat(64)),
            archive: receipt,
            skipped: Default::default(),
        })
        .unwrap();
        let health = json!({"capabilities":["native-artifacts.v1"]});
        for fault in [
            "conflict",
            "invalid",
            "missing proof",
            "wrong proof",
            "wrong bundle",
            "release",
        ] {
            let stream = Stream {
                state: state.clone(),
                bytes: std::fs::read(source.path().join("saved.tar")).unwrap(),
                downloads: Default::default(),
                acknowledgements: Default::default(),
                fault,
            };
            let output = tempfile::tempdir().unwrap();
            let member = output.path().join("result");
            if fault == "conflict" {
                std::fs::create_dir(&member).unwrap();
            }
            #[cfg(unix)]
            let links = tempfile::tempdir().unwrap();
            #[cfg(unix)]
            let chosen = {
                let link = links.path().join("outputs");
                std::os::unix::fs::symlink(output.path(), &link).unwrap();
                link
            };
            #[cfg(not(unix))]
            let chosen = output.path().to_owned();
            let error = unpack_download(&stream, ACTION, &chosen, false, &health, &[]).unwrap_err();
            assert_eq!(stream.downloads.get(), 1);
            if fault == "conflict" {
                assert!(error.to_string().contains("no acknowledgement sent"));
                assert_eq!(stream.acknowledgements.get(), 0);
                continue;
            }
            assert_eq!(std::fs::read(member).unwrap(), b"verified");
            assert_eq!(stream.acknowledgements.get(), 1);
            assert_eq!(error.code(), "ARTIFACT_ACKNOWLEDGEMENT_UNCONFIRMED");
            let Error::ExtractedArchiveUnconfirmed {
                ref archive,
                ref source,
            } = error
            else {
                panic!("missing recovery information");
            };
            assert!(matches!(**source, Error::Response));
            assert!(error.to_string().contains(&Error::Response.to_string()));
            assert!(error.to_string().contains(archive));
            assert!(error.to_string().contains("--output"));
            assert!(archive.ends_with(".tar"));
            let saved = output.path().join(archive);
            assert_eq!(std::fs::read(&saved).unwrap(), stream.bytes);
            let retry = || download_verified(&stream, ACTION, &saved, false, &health, None);
            std::fs::write(&saved, b"changed").unwrap();
            assert!(retry().unwrap_err().to_string().contains("no ACK was sent"));
            assert_eq!(stream.acknowledgements.get(), 1);
            assert_eq!(std::fs::read(&saved).unwrap(), b"changed");
            std::fs::write(&saved, &stream.bytes).unwrap();
            assert_eq!(retry().unwrap()["reused_existing_archive"], true);
            assert_eq!(stream.acknowledgements.get(), 2);
            assert_eq!(stream.downloads.get(), 1);
        }
    }

    #[test]
    fn lost_ack_identifies_reusable_tar_and_rejects_changed_bytes() {
        let temp = tempfile::tempdir().unwrap();
        let root = Directory::open(temp.path(), false).unwrap();
        let (mut file, receipt) = archive(&root, "result");
        unpack_tar_into_filtered(&mut file, &root, &[], "saved.tar").unwrap();
        drop(file);
        let err = extraction_error(
            Error::ArtifactAcknowledgementUnconfirmed(Box::new(Error::Transport)),
            "saved.tar",
        );
        assert_eq!(err.code(), "ARTIFACT_ACKNOWLEDGEMENT_UNCONFIRMED");
        assert!(err.to_string().contains("saved.tar"));
        let path = temp.path().join("saved.tar");
        verify_existing_archive(&path, &receipt).unwrap();
        std::fs::write(&path, b"changed").unwrap();
        assert!(verify_existing_archive(&path, &receipt).is_err());
    }
}

#[cfg(test)]
mod glob_filter_tests {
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
}
