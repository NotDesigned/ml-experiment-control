//! Exact result requests plus a streaming local verification shell. Complete
//! files are durable before ACK; GET/download never authorizes deletion alone.
use crate::{Client, Error, session};
use ml_exp_core::{
    artifacts::{self, publication::State},
    multipart,
    operations::validate_action_id,
};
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
        return Ok(result);
    }
    Ok(validate(&plan, result)?.0)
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
    let parent = path.parent().ok_or_else(invalid)?;
    ml_exp_io::directory::Directory::open(parent, false).map_err(|_| invalid())?;
    Ok(path)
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
    enabled(health)?;
    let output = destination(output)?;
    let metadata = observe(client, action, false, health)?;
    let metadata_plan = plan(action, "artifacts", None)?;
    let direct = metadata["download"]["kind"] == "oss-parts";
    let (_, state) = validate(&metadata_plan, metadata.clone())?;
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
        let mut file = File::open(&output).map_err(|_| invalid())?;
        ml_exp_io::artifacts::verify(&mut file, receipt).map_err(|_| {
            Error::Observation(
                "existing local archive differs; it was not overwritten and no ACK was sent",
            )
        })?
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
        temporary.persist_noclobber(&output).map_err(|_| {
            Error::Observation("destination changed; no existing file was overwritten or ACK sent")
        })?;
        ml_exp_io::sync_directory(output.parent().ok_or_else(invalid)?).map_err(|_| invalid())?;
        proof
    };
    artifacts::proof_matches(receipt, &proof).map_err(|_| invalid())?;
    let ack = plan(
        action,
        "acknowledge",
        Some(json!({"proof":proof,"release":release})),
    )?;
    let reply = client
        .send_artifact(&ack)
        .map_err(|error| Error::ArtifactAcknowledgementUnconfirmed(Box::new(error)))?;
    let (_, mut after) = validate(&ack, reply)?;
    if after.bundle != state.bundle
        || after.acknowledgement.as_ref().map(|a| &a.proof) != Some(&proof)
    {
        return Err(Error::Response);
    }
    if direct && release {
        for _ in 0..1024 {
            if after.retention.status == artifacts::RetentionStatus::Released {
                break;
            }
            let reply = client
                .send_artifact(&ack)
                .map_err(|error| Error::ArtifactAcknowledgementUnconfirmed(Box::new(error)))?;
            let (_, next) = validate(&ack, reply)?;
            after
                .validate_successor(&next)
                .map_err(|_| Error::Response)?;
            after = next;
        }
        if after.retention.status != artifacts::RetentionStatus::Released {
            return Err(Error::Observation(
                "archive verified locally; release remains pending",
            ));
        }
    }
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

    std::fs::create_dir_all(&dir).map_err(|_| invalid())?;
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

    let temp_tar = tempfile::NamedTempFile::new_in(&dir).map_err(|_| invalid())?;
    let tar_path = temp_tar.path().to_path_buf();
    drop(temp_tar);

    let mut result = download(client, action, &tar_path, false, health)?;
    let extract_res = unpack_tar_into_filtered(&tar_path, &dir, globs);
    let _ = std::fs::remove_file(&tar_path);
    let extracted_count = extract_res?;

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

/// Download, SHA256-verify, acknowledge (read-only unless `release`), and unpack
/// regular files directly into `output_dir` (stripping the archive's `outputs/` prefix).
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
    std::fs::create_dir_all(&dir).map_err(|_| invalid())?;
    let temp_tar = tempfile::NamedTempFile::new_in(&dir).map_err(|_| invalid())?;
    let tar_path = temp_tar.path().to_path_buf();
    drop(temp_tar);

    let mut result = download(client, action, &tar_path, release, health)?;
    let extract_res = unpack_tar_into_filtered(&tar_path, &dir, &[]);
    let _ = std::fs::remove_file(&tar_path);
    let extracted_count = extract_res?;

    if let Some(obj) = result.as_object_mut() {
        obj.remove("local_archive");
        obj.insert("extracted_dir".into(), json!(dir));
        obj.insert("files_extracted".into(), json!(extracted_count));
    }
    Ok(result)
}

fn unpack_tar_into_filtered(
    tar_path: &Path,
    dest_dir: &Path,
    globs: &[String],
) -> Result<usize, Error> {
    let file = File::open(tar_path).map_err(|_| invalid())?;
    let mut archive = tar::Archive::new(file);
    let mut count = 0usize;
    for entry in archive.entries().map_err(|_| Error::Response)? {
        let mut entry = entry.map_err(|_| Error::Response)?;
        let entry_type = entry.header().entry_type();
        if !entry_type.is_file() && !entry_type.is_dir() {
            continue;
        }
        let raw_path = entry.path().map_err(|_| Error::Response)?.into_owned();
        if raw_path.is_absolute()
            || raw_path.components().any(|c| {
                matches!(
                    c,
                    std::path::Component::ParentDir | std::path::Component::Prefix(_)
                )
            })
        {
            return Err(invalid());
        }
        let rel = raw_path
            .strip_prefix("outputs")
            .unwrap_or(raw_path.as_path());
        if rel.as_os_str().is_empty() || rel == Path::new(".") {
            continue;
        }
        if entry_type.is_dir() {
            if globs.is_empty() {
                std::fs::create_dir_all(dest_dir.join(rel)).map_err(|_| invalid())?;
            }
            continue;
        }
        if entry_type.is_file() {
            let rel_str = rel.to_string_lossy();
            if !matches_any_result_glob(&rel_str, globs) {
                continue;
            }
            let dst = dest_dir.join(rel);
            if let Some(parent) = dst.parent() {
                std::fs::create_dir_all(parent).map_err(|_| invalid())?;
            }
            let mut out = File::create(&dst).map_err(|_| invalid())?;
            std::io::copy(&mut entry, &mut out).map_err(|_| Error::Response)?;
            count += 1;
        }
    }
    Ok(count)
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
