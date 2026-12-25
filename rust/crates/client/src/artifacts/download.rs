//! Verified archive download and filtered extraction.
use super::*;
use crate::transport::{fetch_part, rewind_to};

pub(super) fn verify_existing_archive(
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

pub(super) type Extraction<'a> = &'a mut dyn FnMut(&mut File) -> Result<(), Error>;

pub(super) trait ArchiveTransport {
    fn send_artifact(&self, plan: &Plan) -> Result<Value, Error>;
    fn download_artifact(&self, plan: &DownloadPlan, file: &mut File) -> Result<(), Error>;
    fn download_object(&self, url: &str, bytes: u64, file: &mut File) -> Result<u64, Error>;
    fn wait(&self, delay: std::time::Duration) {
        std::thread::sleep(delay);
    }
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

pub(super) fn download_verified(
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
                let request = super::plan(action, "download-ticket", Some(json!({"part":part})))?;
                let start = part * part_bytes;
                let bytes = (receipt.bytes - start).min(part_bytes);
                let (ticket, crc64) = fetch_part(part, &mut |delay| client.wait(delay), || {
                    let ticket = client.send_artifact(&request)?;
                    if ticket["part"] != part
                        || ticket["bytes"] != bytes
                        || ticket["headers"] != json!({})
                    {
                        return Err(Error::Response);
                    }
                    rewind_to(temporary.as_file_mut(), start)?;
                    let crc64 = client.download_object(
                        ticket["url"].as_str().ok_or(Error::Response)?,
                        bytes,
                        temporary.as_file_mut(),
                    )?;
                    Ok((ticket, crc64))
                })?;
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

pub(super) fn matches_any_result_glob(rel_str: &str, globs: &[String]) -> bool {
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
            // An older copy gives way like in a full unpack, but only to a verified one: after a
            // release the local copy may be the last.
            download_replacing(client, action, archive_path, &dst, health)?;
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

pub(super) fn local_output(_: std::io::Error) -> Error {
    Error::Observation(
        "cannot unpack verified results locally; check directory permissions, file conflicts and free space; no acknowledgement sent",
    )
}

pub(super) fn unpack_download(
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

pub(super) fn extraction_error(error: Error, name: &str) -> Error {
    match error {
        Error::ArtifactAcknowledgementUnconfirmed(source) => Error::ExtractedArchiveUnconfirmed {
            archive: name.to_owned(),
            source,
        },
        other => other,
    }
}
