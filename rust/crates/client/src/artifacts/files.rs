//! File selection from verified result archives. This path makes no release
//! request: a partial local result is never a complete archive receipt.
use super::*;
use std::io::{self, Read};

pub fn list(client: &Client, action: &str, health: &Value) -> Result<Value, Error> {
    let value = observe(client, action, false, health)?;
    let (_, state) = validate(&plan(action, "artifacts", None)?, value)?;
    Ok(
        json!({"submission_id":action,"source":"verified_result_archive", "files":state.bundle.archive.files,"skipped":state.bundle.skipped,
        "archive_sha256":state.bundle.archive.sha256,"download_available":state.available().map_err(|_| invalid())?,
        "acknowledgement_required":false,"scheduler_mutation_performed":false}),
    )
}

/// Holds one complete part at a time, so that a connection that breaks costs one part.
struct Parts<'a> {
    client: &'a Client,
    action: &'a str,
    bytes: u64,
    count: u64,
    number: u64,
    current: io::Cursor<Vec<u8>>,
}
impl Parts<'_> {
    fn fetch(&self, number: u64) -> Result<Vec<u8>, Error> {
        let request = plan(self.action, "download-ticket", Some(json!({"part":number})))?;
        let expected = (self.bytes - number * multipart::PART_BYTES).min(multipart::PART_BYTES);
        crate::transport::fetch_part(number, &mut std::thread::sleep, || {
            let ticket = self.client.send_artifact(&request)?;
            if ticket["part"] != number
                || ticket["bytes"] != expected
                || ticket["headers"] != json!({})
            {
                return Err(Error::Response);
            }
            let mut part = Vec::with_capacity(expected as usize);
            self.client.download_object(
                ticket["url"].as_str().ok_or(Error::Response)?,
                expected,
                &mut part,
            )?;
            Ok(part)
        })
    }
}
impl Read for Parts<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if buffer.is_empty() {
            return Ok(0);
        }
        loop {
            let n = self.current.read(buffer)?;
            if n > 0 || self.number >= self.count {
                return Ok(n);
            }
            let part = self
                .fetch(self.number)
                .map_err(|_| io::Error::other("result archive part is unavailable or changed"))?;
            self.current = io::Cursor::new(part);
            self.number += 1;
        }
    }
}
pub fn download(
    client: &Client,
    action: &str,
    path: &str,
    output: &Path,
    health: &Value,
) -> Result<Value, Error> {
    save(
        client,
        action,
        Selection::Exact(path),
        output,
        false,
        health,
    )
}

pub fn download_cat_file(
    client: &Client,
    action: &str,
    path: &str,
    output: &Path,
    health: &Value,
) -> Result<Value, Error> {
    save(client, action, Selection::Cat(path), output, false, health)
}

/// Another file at `output` stays until the new one is complete and verified.
pub(super) fn download_replacing(
    client: &Client,
    action: &str,
    path: &str,
    output: &Path,
    health: &Value,
) -> Result<Value, Error> {
    save(client, action, Selection::Exact(path), output, true, health)
}
fn save(
    client: &Client,
    action: &str,
    selection: Selection<'_>,
    output: &Path,
    replace: bool,
    health: &Value,
) -> Result<Value, Error> {
    validate_action_id(action).map_err(|_| invalid())?;
    selection.validate()?;
    let output = destination(output)?;
    let value = observe(client, action, false, health)?;
    let (_, state) = validate(&plan(action, "artifacts", None)?, value.clone())?;
    let receipt = &state.bundle.archive;
    let (record, reused) = save_verified(
        selection,
        receipt,
        &output,
        replace,
        state.available().map_err(|_| invalid())?,
        || archive_reader(client, action, &value, receipt),
    )?;
    Ok(
        json!({"submission_id":action,"source":"verified_result_archive","file":record,"local_file":output,
        "local_file_verified":true,"reused_existing_file":reused,"archive_skipped":state.bundle.skipped,"acknowledgement_sent":false,"scheduler_mutation_performed":false}),
    )
}

fn save_verified<'a, R: Read>(
    selection: Selection<'_>,
    receipt: &'a artifacts::ArchiveReceipt,
    output: &Path,
    replace: bool,
    available: bool,
    open: impl FnOnce() -> Result<R, Error>,
) -> Result<(&'a artifacts::FileReceipt, bool), Error> {
    let record = selection.find(&receipt.files).ok_or(Error::Observation(
        "requested file is absent from the verified archive inventory",
    ))?;
    let reused = match std::fs::symlink_metadata(output) {
        // The link is replaced, not the file behind it.
        Ok(meta) if replace && meta.file_type().is_symlink() && output.is_file() => false,
        Ok(meta) => {
            if !meta.is_file() || meta.file_type().is_symlink() {
                return Err(invalid());
            }
            let (sha, size) =
                ml_exp_io::artifacts::hash(&mut File::open(output).map_err(|_| invalid())?)
                    .map_err(|_| invalid())?;
            let same = sha == record.sha256 && size == record.bytes;
            if !same && !replace {
                return Err(Error::Observation(
                    "existing local file differs; it was not overwritten",
                ));
            }
            same
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => false,
        Err(_) => return Err(invalid()),
    };
    if !reused {
        if !available {
            return Err(Error::Observation(
                "result archive is unavailable; original backend-file recovery is a separate operation",
            ));
        }
        let mut temporary = tempfile::NamedTempFile::new_in(output.parent().ok_or_else(invalid)?)
            .map_err(|_| invalid())?;
        let mut source = open()?;
        ml_exp_io::artifacts::copy_result_file(
            &mut source,
            receipt,
            &record.path,
            temporary.as_file_mut(),
        )
        .map_err(|_| invalid())?;
        temporary.as_file().sync_all().map_err(|_| invalid())?;
        let saved = if replace {
            temporary.persist(output)
        } else {
            temporary.persist_noclobber(output)
        };
        saved.map_err(|_| Error::Observation("destination changed; no file was overwritten"))?;
        ml_exp_io::sync_directory(output.parent().ok_or_else(invalid)?).map_err(|_| invalid())?;
    }
    Ok((record, reused))
}

/// Read a single file from a verified result archive into memory (bounded by `max_bytes`).
/// Never writes local files and never sends a release/delete acknowledgement.
pub fn cat(
    client: &Client,
    action: &str,
    requested_path: &str,
    max_bytes: usize,
    health: &Value,
) -> Result<Value, Error> {
    use std::io::{Seek, SeekFrom};
    validate_action_id(action).map_err(|_| invalid())?;
    let selection = Selection::Cat(requested_path);
    selection.validate()?;
    let value = observe(client, action, false, health)?;
    let (_, state) = validate(&plan(action, "artifacts", None)?, value.clone())?;
    if !state.available().map_err(|_| invalid())? {
        return Err(Error::Submit(
            "results are not archived on the server yet; wait for completion or run \
             `ml-exp results <RUN> --collect` first (live PAI CPFS is not mounted on the API host)"
                .into(),
        ));
    }
    let receipt = &state.bundle.archive;
    let record = selection.find(&receipt.files).ok_or_else(|| {
        let is_cache = |p: &str| {
            let t = p.trim_start_matches("./").trim_start_matches('/');
            t.starts_with("cache/")
                || t.starts_with(".cache/")
                || t.starts_with("triton/")
                || t.starts_with(".triton/")
                || t.starts_with("__pycache__/")
                || t.starts_with("wandb/")
                || t.contains("/triton/")
                || t.contains("/__pycache__/")
        };
        let mut candidates: Vec<&str> = receipt.files.iter().map(|f| f.path.as_str()).collect();
        candidates.sort_by_key(|p| {
            let depth = p.bytes().filter(|&b| b == b'/').count();
            (is_cache(p), depth, *p)
        });
        let non_cache_count = candidates.iter().filter(|p| !is_cache(p)).count();
        let sample: Vec<&str> = if non_cache_count > 0 {
            candidates
                .iter()
                .copied()
                .filter(|p| !is_cache(p))
                .take(12)
                .collect()
        } else {
            candidates.iter().copied().take(12).collect()
        };
        let suffix = if receipt.files.len() > sample.len() {
            format!(" (+{} more)", receipt.files.len() - sample.len())
        } else {
            String::new()
        };
        Error::Submit(format!(
            "file '{requested_path}' not found in verified archive. Available: {}{suffix}",
            if sample.is_empty() {
                "(empty archive)".into()
            } else {
                sample.join(", ")
            }
        ))
    })?;
    let mut temp = tempfile::tempfile().map_err(|_| invalid())?;
    let mut reader = archive_reader(client, action, &value, receipt)?;
    ml_exp_io::artifacts::copy_result_file(&mut reader, receipt, &record.path, &mut temp)
        .map_err(|_| invalid())?;
    temp.seek(SeekFrom::Start(0)).map_err(|_| invalid())?;
    let buf = if max_bytes == 0 {
        let mut all = Vec::with_capacity(record.bytes as usize);
        temp.read_to_end(&mut all).map_err(|_| invalid())?;
        all
    } else {
        let mut bounded = Vec::with_capacity((record.bytes as usize).min(max_bytes));
        temp.take(max_bytes as u64)
            .read_to_end(&mut bounded)
            .map_err(|_| invalid())?;
        bounded
    };
    let truncated = record.bytes > buf.len() as u64;
    let returned_bytes = buf.len();
    let content = String::from_utf8_lossy(&buf).into_owned();
    Ok(json!({
        "submission_id": action,
        "source": "verified_result_archive",
        "path": record.path,
        "bytes": record.bytes,
        "returned_bytes": returned_bytes,
        "truncated": truncated,
        "content": content,
    }))
}

fn archive_reader<'a>(
    client: &'a Client,
    action: &'a str,
    value: &Value,
    receipt: &artifacts::ArchiveReceipt,
) -> Result<Box<dyn Read + 'a>, Error> {
    if value["download"]["kind"] == "oss-parts" {
        let count = receipt.bytes.div_ceil(multipart::PART_BYTES);
        if count == 0
            || count > multipart::MAX_PARTS
            || value["download"]["part_bytes"] != multipart::PART_BYTES
            || value["download"]["part_count"] != count
        {
            return Err(Error::Response);
        }
        let parts = Parts {
            client,
            action,
            bytes: receipt.bytes,
            count,
            number: 0,
            current: Default::default(),
        };

        Ok(Box::new(parts))
    } else {
        Ok(Box::new(client.artifact_reader(&DownloadPlan {
            path: format!("/api/submissions/{action}/artifacts/{}", receipt.sha256),
            bytes: receipt.bytes,
        })?))
    }
}
pub fn logs(
    client: &Client,
    action: &str,
    names: &[&str],
    health: &Value,
) -> Result<std::collections::BTreeMap<String, Vec<u8>>, Error> {
    let value = observe(client, action, false, health)?;
    let (_, state) = validate(&plan(action, "artifacts", None)?, value.clone())?;
    if !state.available().map_err(|_| invalid())? {
        return Err(invalid());
    }
    let receipt = &state.bundle.archive;
    if !receipt
        .files
        .iter()
        .any(|f| names.contains(&f.path.strip_prefix("outputs/").unwrap_or(&f.path)))
    {
        return Ok(Default::default());
    }
    let mut reader = archive_reader(client, action, &value, receipt)?;
    ml_exp_io::artifacts::verified_logs(&mut reader, receipt, names).map_err(|_| invalid())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cat_save_preserves_spaces_before_trying_trimmed_names() {
        use std::io::Seek;

        use ml_exp_io::artifacts::{hash, result_member_header};

        // A remote tar member can end in a space even when a local Windows leaf cannot.
        let mut builder = tar::Builder::new(tempfile::tempfile().unwrap());
        let mut files = Vec::new();
        for (name, data) in [
            (" score", "leading"),
            ("score", "plain"),
            ("score ", "trailing"),
        ] {
            let (sha256, bytes) = hash(&mut data.as_bytes()).unwrap();
            let mut header = tar::Header::new_gnu();
            header
                .as_mut_bytes()
                .copy_from_slice(&result_member_header(name, bytes).unwrap());
            builder.append(&header, data.as_bytes()).unwrap();
            files.push(artifacts::FileReceipt {
                path: name.into(),
                bytes,
                sha256,
            });
        }
        let mut archive = builder.into_inner().unwrap();
        archive.rewind().unwrap();
        let (sha256, bytes) = hash(&mut archive).unwrap();
        archive.rewind().unwrap();
        let receipt = artifacts::ArchiveReceipt {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
            object_key: format!("demo/train/attempt-001/{sha256}.tar"),
            sha256,
            bytes,
            files,
        };
        // The tar member is outputs/score, but the receipt lists score.
        let member = "outputs/score";
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("saved");
        for miss in [Selection::Exact(member), Selection::Cat("outputs/missing")] {
            let error =
                save_verified(miss, &receipt, &target, false, true, || Ok(&archive)).unwrap_err();
            let missing = "requested file is absent from the verified archive inventory";
            assert!(matches!(error, Error::Observation(reason) if reason == missing));
            assert!(!target.exists());
        }
        for (request, expected) in [
            (member, "plain"),
            ("outputs/score ", "trailing"),
            ("./outputs/ score", "leading"),
            ("./ score ", "leading"),
            ("score ", "trailing"),
            ("score", "plain"),
            (" outputs/score  ", "plain"),
        ] {
            let selection = Selection::Cat(request);
            selection.validate().unwrap();
            let dir = tempfile::tempdir().unwrap();
            let output = dir.path().join("saved");
            archive.rewind().unwrap();
            let (_, reused) =
                save_verified(selection, &receipt, &output, false, true, || Ok(&archive)).unwrap();
            assert!(!reused);
            assert_eq!(std::fs::read_to_string(output).unwrap(), expected);
        }

        let prefixed =
            ["score", "outputs/ score", "outputs/score "].map(|path| artifacts::FileReceipt {
                path: path.into(),
                bytes: 1,
                sha256: "a".repeat(64),
            });
        assert_eq!(Selection::Cat(" score").find(&prefixed), Some(&prefixed[1]));
        assert_eq!(Selection::Cat("score ").find(&prefixed), Some(&prefixed[2]));
    }
}
