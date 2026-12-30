//! File selection from verified result archives. This path makes no release
//! request: a partial local result is never a complete archive receipt.
use super::*;
use std::io::{self, Read};

const PUBLICATION_RETRIES: u32 = 2;

fn read_metadata(
    action: &str,
    retries: u32,
    mut send: impl FnMut(&Plan) -> Result<Value, Error>,
    mut wait: impl FnMut(std::time::Duration),
) -> Result<(Value, State), Error> {
    let request = plan(action, "artifacts", None)?;
    let mut attempt = 0;
    loop {
        match send(&request) {
            Err(Error::Http(failure))
                if attempt < retries
                    && failure.status == 409
                    && matches!(
                        failure.error_code.as_str(),
                        "ARTIFACTS_NOT_READY" | "ARTIFACT_NOT_PUBLISHED"
                    ) =>
            {
                wait(ml_exp_core::retry::delay(attempt));
                attempt += 1;
            }
            result => return validate(&request, result?),
        }
    }
}

fn metadata(
    client: &Client,
    action: &str,
    health: &Value,
    retries: u32,
) -> Result<(Value, State), Error> {
    enabled(health)?;
    read_metadata(
        action,
        retries,
        |request| client.send_artifact(request),
        std::thread::sleep,
    )
}

pub fn list(client: &Client, action: &str, health: &Value) -> Result<Value, Error> {
    let (_, state) = metadata(client, action, health, PUBLICATION_RETRIES)?;
    inventory(action, state)
}

// The collector already controls its polling interval and deadline.
pub(super) fn list_once(client: &Client, action: &str, health: &Value) -> Result<Value, Error> {
    let (_, state) = metadata(client, action, health, 0)?;
    inventory(action, state)
}

fn inventory(action: &str, state: State) -> Result<Value, Error> {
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
    save(client, action, path, output, false, health)
}
/// Another file at `output` stays until the new one is complete and verified.
pub(super) fn download_replacing(
    client: &Client,
    action: &str,
    path: &str,
    output: &Path,
    health: &Value,
) -> Result<Value, Error> {
    save(client, action, path, output, true, health)
}
fn save(
    client: &Client,
    action: &str,
    path: &str,
    output: &Path,
    replace: bool,
    health: &Value,
) -> Result<Value, Error> {
    validate_action_id(action).map_err(|_| invalid())?;
    if !artifacts::publication::export_path(path) {
        return Err(invalid());
    }
    let output = destination(output)?;
    let (value, state) = metadata(client, action, health, PUBLICATION_RETRIES)?;
    let receipt = &state.bundle.archive;
    let record = receipt
        .files
        .iter()
        .find(|f| f.path == path)
        .ok_or(Error::Observation(
            "requested file is absent from the verified archive inventory",
        ))?;
    let reused = match std::fs::symlink_metadata(&output) {
        // The link is replaced, not the file behind it.
        Ok(meta) if replace && meta.file_type().is_symlink() && output.is_file() => false,
        Ok(meta) => {
            if !meta.is_file() || meta.file_type().is_symlink() {
                return Err(invalid());
            }
            let (sha, size) =
                ml_exp_io::artifacts::hash(&mut File::open(&output).map_err(|_| invalid())?)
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
        if !state.available().map_err(|_| invalid())? {
            return Err(Error::Observation(
                "result archive is unavailable; original backend-file recovery is a separate operation",
            ));
        }
        let mut temporary = tempfile::NamedTempFile::new_in(output.parent().ok_or_else(invalid)?)
            .map_err(|_| invalid())?;
        let mut source = archive_reader(client, action, &value, receipt)?;
        ml_exp_io::artifacts::copy_result_file(&mut source, receipt, path, temporary.as_file_mut())
            .map_err(|_| invalid())?;
        temporary.as_file().sync_all().map_err(|_| invalid())?;
        let saved = if replace {
            temporary.persist(&output)
        } else {
            temporary.persist_noclobber(&output)
        };
        saved.map_err(|_| Error::Observation("destination changed; no file was overwritten"))?;
        ml_exp_io::sync_directory(output.parent().ok_or_else(invalid)?).map_err(|_| invalid())?;
    }
    Ok(
        json!({"submission_id":action,"source":"verified_result_archive","file":record,"local_file":output,
        "local_file_verified":true,"reused_existing_file":reused,"archive_skipped":state.bundle.skipped,"acknowledgement_sent":false,"scheduler_mutation_performed":false}),
    )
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
    let trimmed = requested_path.trim().trim_start_matches("./");
    if trimmed.is_empty()
        || trimmed.starts_with('/')
        || trimmed.contains('\0')
        || trimmed.split('/').any(|seg| seg == "..")
    {
        return Err(Error::Submit(format!(
            "invalid relative path for cat: {requested_path}"
        )));
    }
    let (value, state) = metadata(client, action, health, PUBLICATION_RETRIES)?;
    if !state.available().map_err(|_| invalid())? {
        return Err(Error::Submit(
            "results are not archived on the server yet; wait for completion or run \
             `ml-exp results <RUN> --collect` first (live PAI CPFS is not mounted on the API host)"
                .into(),
        ));
    }
    let receipt = &state.bundle.archive;
    let candidate_without_outputs = trimmed.strip_prefix("outputs/").unwrap_or(trimmed);
    let candidate_with_outputs = format!("outputs/{candidate_without_outputs}");
    let record = receipt
        .files
        .iter()
        .find(|f| f.path == trimmed)
        .or_else(|| {
            receipt
                .files
                .iter()
                .find(|f| f.path == candidate_without_outputs || f.path == candidate_with_outputs)
        })
        .ok_or_else(|| {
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
    use ml_exp_core::diagnostic::HttpFailure;

    const ACTION: &str = "action-0123456789abcdef";

    fn failure(status: u16, code: &str) -> Error {
        Error::Http(Box::new(HttpFailure::from_response(
            status,
            Some(code),
            None,
            br#"{"detail":"pending"}"#,
            "",
            0,
        )))
    }

    #[test]
    fn cat_reads_the_same_submission_after_publication() {
        use artifacts::publication::{Bundle, CONTRACT};
        let state = State::new(Bundle {
            contract: CONTRACT.into(),
            intent_sha256: format!("sha256:{}", "1".repeat(64)),
            config_sha256: format!("sha256:{}", "2".repeat(64)),
            skipped: Default::default(),
            archive: artifacts::ArchiveReceipt {
                project: "demo".into(),
                run_id: "trial".into(),
                attempt_id: "attempt-002".into(),
                object_key: format!("demo/trial/attempt-002/{}.tar", "a".repeat(64)),
                sha256: "a".repeat(64),
                bytes: 2048,
                files: vec![artifacts::FileReceipt {
                    path: "score.txt".into(),
                    sha256: "b".repeat(64),
                    bytes: 3,
                }],
            },
        })
        .unwrap();
        for code in ["ARTIFACTS_NOT_READY", "ARTIFACT_NOT_PUBLISHED"] {
            let mut calls = 0;
            let mut waits = Vec::new();
            let (_, published) = read_metadata(
                ACTION,
                PUBLICATION_RETRIES,
                |request| {
                    assert_eq!(
                        request.path(),
                        format!("/api/submissions/{ACTION}/artifacts")
                    );
                    assert!(request.body().is_none());
                    calls += 1;
                    if calls == 1 {
                        return Err(failure(409, code));
                    }
                    Ok(json!({"submission_id": ACTION, "state": state,
                        "download_available": true, "scheduler_mutation_performed": false}))
                },
                |delay| waits.push(delay.as_secs()),
            )
            .unwrap();
            assert_eq!(calls, 2);
            assert_eq!(waits, [1]);
            assert_eq!(published.bundle.archive, state.bundle.archive);
            assert_eq!(
                inventory(ACTION, published).unwrap()["files"][0]["path"],
                "score.txt"
            );
        }
    }

    #[test]
    fn persistent_pending_preserves_the_http_failure() {
        let mut calls = 0;
        let mut waits = Vec::new();
        let result = read_metadata(
            ACTION,
            PUBLICATION_RETRIES,
            |_| {
                calls += 1;
                Err(failure(409, "ARTIFACTS_NOT_READY"))
            },
            |delay| waits.push(delay.as_secs()),
        );
        assert_eq!(calls, 3);
        assert_eq!(waits, [1, 2]);
        let Err(Error::Http(error)) = result else {
            panic!("expected the server failure");
        };
        assert_eq!(error.status, 409);
        assert_eq!(error.error_code, "ARTIFACTS_NOT_READY");
        assert_eq!(error.details, Some(json!("pending")));
    }

    #[test]
    fn other_failures_and_collector_probes_do_not_wait() {
        for (status, code, retries) in [
            (409, "RECONCILE_REQUIRED", PUBLICATION_RETRIES),
            (403, "ARTIFACTS_NOT_READY", PUBLICATION_RETRIES),
            (404, "SUBMISSION_NOT_FOUND", PUBLICATION_RETRIES),
            (409, "ARTIFACT_NOT_PUBLISHED", 0),
        ] {
            let result = read_metadata(
                ACTION,
                retries,
                |_| Err(failure(status, code)),
                |_| panic!("unexpected retry"),
            );
            assert!(
                matches!(result, Err(Error::Http(e)) if e.status == status && e.error_code == code)
            );
        }
    }
}
