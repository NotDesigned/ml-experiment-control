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
// Only unpublished scratch files can be rewound. Repeat the immutable GET once
// after a body failure, using the original receipt and a fresh verifier.
fn copy_to_temporary(
    client: &Client,
    action: &str,
    value: &Value,
    receipt: &artifacts::ArchiveReceipt,
    path: &str,
    output: &mut File,
) -> Result<(), Error> {
    let reader = archive_reader(client, action, value, receipt)?;
    let direct = matches!(reader, ArchiveReader::Direct(_));
    match copy_selected(reader, receipt, path, output) {
        Err(Error::Transport) if direct => {
            crate::transport::rewind_to(output, 0).map_err(|_| local_file_error())?;
            let retry = archive_reader(client, action, value, receipt)?;
            copy_selected(retry, receipt, path, output)
        }
        result => result,
    }
}

fn file_destination(output: &Path, available: bool, replace: bool) -> Result<PathBuf, Error> {
    // A released archive can still be matched against a previously saved file.
    if !available || replace {
        return destination(output).map_err(|_| local_file_error());
    }
    let (parent, _) = output_directory(output.parent().ok_or_else(local_file_error)?)
        .map_err(|_| local_file_error())?;
    Ok(parent.join(output.file_name().ok_or_else(local_file_error)?))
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
    let output = checked_output(output).map_err(|_| local_file_error())?;
    let value = observe(client, action, false, health)?;
    let (_, state) = validate(&plan(action, "artifacts", None)?, value.clone())?;
    let receipt = &state.bundle.archive;
    let record = receipt
        .files
        .iter()
        .find(|f| f.path == path)
        .ok_or(Error::Observation(
            "requested file is absent from the verified archive inventory",
        ))?;
    let available = state.available().map_err(|_| invalid())?;
    let output = file_destination(&output, available, replace)?;
    let reused = match std::fs::symlink_metadata(&output) {
        // The link is replaced, not the file behind it.
        Ok(meta) if replace && meta.file_type().is_symlink() && output.is_file() => false,
        Ok(meta) => {
            if !meta.is_file() || meta.file_type().is_symlink() {
                return Err(local_file_error());
            }
            let (sha, size) = ml_exp_io::artifacts::hash(
                &mut File::open(&output).map_err(|_| local_file_error())?,
            )
            .map_err(|_| local_file_error())?;
            let same = sha == record.sha256 && size == record.bytes;
            if !same && !replace {
                return Err(Error::Observation(
                    "existing local file differs; it was not overwritten",
                ));
            }
            same
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => false,
        Err(_) => return Err(local_file_error()),
    };
    if !reused {
        if !available {
            return Err(Error::Observation(
                "result archive is unavailable; original backend-file recovery is a separate operation",
            ));
        }
        let mut temporary =
            tempfile::NamedTempFile::new_in(output.parent().ok_or_else(local_file_error)?)
                .map_err(|_| local_file_error())?;
        copy_to_temporary(
            client,
            action,
            &value,
            receipt,
            path,
            temporary.as_file_mut(),
        )?;
        temporary
            .as_file()
            .sync_all()
            .map_err(|_| local_file_error())?;
        let saved = if replace {
            temporary.persist(&output)
        } else {
            temporary.persist_noclobber(&output)
        };
        saved.map_err(|_| Error::Observation("destination changed; no file was overwritten"))?;
        ml_exp_io::sync_directory(output.parent().ok_or_else(local_file_error)?).map_err(|_| {
            Error::Observation(
                "result file saved but its directory could not be synced; no acknowledgement sent",
            )
        })?;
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
    let mut temp = tempfile::tempfile().map_err(|_| local_file_error())?;
    copy_to_temporary(client, action, &value, receipt, &record.path, &mut temp)?;
    temp.seek(SeekFrom::Start(0))
        .map_err(|_| local_file_error())?;
    let buf = if max_bytes == 0 {
        let mut all = Vec::with_capacity(record.bytes as usize);
        temp.read_to_end(&mut all).map_err(|_| local_file_error())?;
        all
    } else {
        let mut bounded = Vec::with_capacity((record.bytes as usize).min(max_bytes));
        temp.take(max_bytes as u64)
            .read_to_end(&mut bounded)
            .map_err(|_| local_file_error())?;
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
    archive_reader(client, action, &value, receipt)?
        .verify(|mut reader| ml_exp_io::artifacts::verified_logs(&mut reader, receipt, names))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn part_failures_survive_the_archive_reader_without_relaxing_verification() {
        let bytes = b"synthetic";
        let crc = ml_exp_core::checkpoints::archive::crc64(bytes);
        for ticket in [json!({}), json!({"crc64":crc})] {
            assert_eq!(checked_part(&ticket, crc, bytes.to_vec()).unwrap(), bytes);
        }
        let mismatch = checked_part(&json!({"crc64":crc ^ 1}), crc, bytes.to_vec()).unwrap_err();
        let error = archive_error(io::Error::other(mismatch));
        assert!(matches!(error, Error::Observation(message) if message.contains("CRC-64")));
        assert!(matches!(
            archive_error(io::Error::other(Error::Response)),
            Error::Response
        ));
        assert_eq!(
            archive_error(io::Error::other("synthetic archive error")).to_string(),
            invalid().to_string()
        );
    }

    fn result_pair() -> (Vec<u8>, artifacts::ArchiveReceipt) {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("nested")).unwrap();
        std::fs::write(root.path().join("score.json"), b"[12345]").unwrap();
        std::fs::write(root.path().join("nested/score.json"), b"[1]").unwrap();
        let dir = Directory::open(root.path(), false).unwrap();
        let mut file = tempfile::tempfile().unwrap();
        let (sha256, bytes, files, _) =
            ml_exp_io::artifacts::pack(&dir, &mut file, &Default::default()).unwrap();
        let receipt = artifacts::ArchiveReceipt {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
            object_key: format!("demo/train/attempt-001/{sha256}.tar"),
            sha256,
            bytes,
            files,
        };
        io::Seek::rewind(&mut file).unwrap();
        let mut body = Vec::new();
        file.read_to_end(&mut body).unwrap();
        (body, receipt)
    }

    #[test]
    fn interrupted_nested_read_resumes_for_either_selection() {
        struct InterruptOnce(bool);
        impl Read for InterruptOnce {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                if std::mem::take(&mut self.0) {
                    return Err(io::ErrorKind::Interrupted.into());
                }
                Ok(0)
            }
        }

        let (body, receipt) = result_pair();
        let mid = body.windows(3).position(|w| w == b"[1]").unwrap() + 1;
        let (prefix, rest) = body.split_at(mid);
        for (path, expected) in [("nested/score.json", "[1]"), ("score.json", "[12345]")] {
            let stream = prefix.chain(InterruptOnce(true)).chain(rest);
            let reader = ArchiveReader::direct(stream, receipt.bytes);
            let mut output = Vec::new();
            copy_selected(reader, &receipt, path, &mut output).unwrap();
            assert_eq!(output, expected.as_bytes());
        }
    }

    #[test]
    fn local_capacity_limits_only_the_selected_member() {
        let (body, receipt) = result_pair();
        let mut space = [0; 3];
        let error = copy_selected(
            ArchiveReader::direct(&body[..], receipt.bytes),
            &receipt,
            "score.json",
            &mut &mut space[..],
        )
        .unwrap_err();
        assert_eq!(error.to_string(), local_file_error().to_string());
        assert_eq!(&space, b"[12");
        copy_selected(
            ArchiveReader::direct(&body[..], receipt.bytes),
            &receipt,
            "nested/score.json",
            &mut &mut space[..],
        )
        .unwrap();
        assert_eq!(&space, b"[1]");
    }

    #[test]
    fn direct_body_failure_is_distinct_from_a_complete_corrupt_archive() {
        struct Reset;
        impl Read for Reset {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                Err(io::ErrorKind::ConnectionReset.into())
            }
        }

        let (mut body, receipt) = result_pair();
        let mid = body.windows(7).position(|w| w == b"[12345]").unwrap() + 2;
        for offset in [0, mid, 1024, body.len() - 1] {
            let prefix = &body[..offset];
            for reader in [
                ArchiveReader::direct(prefix.chain(Reset), receipt.bytes),
                ArchiveReader::direct(prefix, receipt.bytes),
            ] {
                let mut output = Vec::new();
                let result = copy_selected(reader, &receipt, "score.json", &mut output);
                assert!(matches!(result, Err(Error::Transport)));
                if offset == mid {
                    assert_eq!(output, b"[1");
                }
            }
        }

        // A changed sibling invalidates even a correctly received selected file.
        let sibling = body.windows(3).position(|w| w == b"[1]").unwrap();
        body[sibling + 1] = b'2';
        let reader = ArchiveReader::direct(&body[..], receipt.bytes);
        let error = copy_selected(reader, &receipt, "score.json", &mut Vec::new()).unwrap_err();
        assert_eq!(error.to_string(), invalid().to_string());
    }

    fn interrupted_archive(prefix: &[u8]) -> ArchiveReader<'_> {
        ArchiveReader::Multipart(Parts {
            fetch: Box::new(move |number| match number {
                0 if prefix.is_empty() => Err(Error::Observation("synthetic ticket failure")),
                0 => Ok(prefix.to_vec()),
                1 => Err(Error::Response),
                _ => unreachable!(),
            }),
            failure: None,
            count: 2,
            number: 0,
            current: Default::default(),
        })
    }

    #[test]
    fn first_ticket_failure_survives_initial_tar_header_read() {
        let (_, receipt) = result_pair();
        let mut output = Vec::new();
        let reader = interrupted_archive(&[]);
        let result = copy_selected(reader, &receipt, "score.json", &mut output);
        assert!(matches!(
            result,
            Err(Error::Observation("synthetic ticket failure"))
        ));
        assert!(output.is_empty());
    }

    #[test]
    fn part_failure_between_members_survives_next_tar_header_read() {
        let (body, receipt) = result_pair();
        // Each short member occupies a 512-byte header and one padded data block.
        let (prefix, next) = body.split_at(1024);
        assert!(next.starts_with(b"outputs/"));
        let (path, expected) = if prefix.starts_with(b"outputs/score.json") {
            ("score.json", "[12345]")
        } else {
            ("nested/score.json", "[1]")
        };
        let mut output = Vec::new();
        let result = copy_selected(interrupted_archive(prefix), &receipt, path, &mut output);
        assert!(matches!(result, Err(Error::Response)));
        assert_eq!(output, expected.as_bytes());
    }

    #[test]
    fn part_failure_mid_member_survives_tar_verification() {
        let (body, receipt) = result_pair();
        let offset = body.windows(7).position(|w| w == b"[12345]").unwrap() + 2;
        let parts = interrupted_archive(&body[..offset]);
        let mut output = Vec::new();
        let result = copy_selected(parts, &receipt, "score.json", &mut output);
        assert!(matches!(result, Err(Error::Response)));
        assert_eq!(output, b"[1");
    }

    #[test]
    fn only_available_non_replacing_pulls_create_missing_parents() {
        let root = tempfile::tempdir().unwrap();
        let target = checked_output(&root.path().join("new/subdir/result.json")).unwrap();
        assert!(file_destination(&target, false, false).is_err());
        assert!(file_destination(&target, true, true).is_err());
        assert!(!root.path().join("new").exists());
        let ready = file_destination(&target, true, false).unwrap();
        assert!(ready.parent().unwrap().is_dir());
        assert!(!ready.exists());
        assert_eq!(ready, destination(&target).unwrap());
    }
}
