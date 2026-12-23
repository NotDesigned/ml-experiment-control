//! Verify archives and extract selected results.
use super::*;

/// Validate the complete local archive and every regular member without
/// extracting untrusted paths. Missing values never turn into empty files.
pub fn verify(
    file: &mut File,
    receipt: &artifacts::ArchiveReceipt,
) -> io::Result<artifacts::DownloadProof> {
    artifacts::validate_receipt(receipt).map_err(|_| invalid())?;
    file.seek(SeekFrom::Start(0))?;
    let (digest, size) = hash(file)?;
    if digest != receipt.sha256 || size != receipt.bytes {
        return Err(invalid());
    }
    file.seek(SeekFrom::Start(0))?;
    let mut archive = tar::Archive::new(&mut *file);
    let mut seen = BTreeSet::new();
    let mut proofs = std::collections::BTreeMap::new();
    for row in archive.entries()? {
        let mut row = row?;
        if !row.header().entry_type().is_file() {
            return Err(invalid());
        }
        let path = row.path()?.to_str().ok_or_else(invalid)?.to_owned();
        let local = path.strip_prefix("outputs/").ok_or_else(invalid)?;
        let expected = receipt
            .files
            .iter()
            .find(|r| r.path == local)
            .ok_or_else(invalid)?;
        if !seen.insert(local.to_owned()) || row.size() != expected.bytes {
            return Err(invalid());
        }
        let (digest, size) = hash(&mut row)?;
        if digest != expected.sha256 || size != expected.bytes {
            return Err(invalid());
        }
        proofs.insert(path, expected.clone());
    }
    let proof = artifacts::DownloadProof {
        archive_sha256: receipt.sha256.clone(),
        archive_bytes: receipt.bytes,
        files: proofs,
    };
    artifacts::proof_matches(receipt, &proof).map_err(|_| invalid())?;
    Ok(proof)
}

/// Verify a remote archive without spooling it to the API disk. The reader is
/// bounded by the frozen byte count, including tar padding and trailing bytes.
pub fn verify_stream(
    reader: &mut impl Read,
    receipt: &artifacts::ArchiveReceipt,
) -> io::Result<artifacts::DownloadProof> {
    artifacts::validate_receipt(receipt).map_err(|_| invalid())?;
    let proofs = verify_members(
        reader,
        &receipt.sha256,
        receipt.bytes,
        &receipt.files,
        "outputs/",
        &mut [],
    )?;
    let proof = artifacts::DownloadProof {
        archive_sha256: receipt.sha256.clone(),
        archive_bytes: receipt.bytes,
        files: proofs,
    };
    artifacts::proof_matches(receipt, &proof).map_err(|_| invalid())?;
    Ok(proof)
}

pub fn verify_data_stream(
    reader: &mut impl Read,
    definition: &ml_exp_core::datasets::Definition,
) -> io::Result<()> {
    definition.validate().map_err(|_| invalid())?;
    verify_members(
        reader,
        &definition.sha256,
        definition.archive_bytes,
        &definition.files,
        "",
        &mut [],
    )?;
    Ok(())
}

pub(super) fn verify_members(
    reader: &mut impl Read,
    sha256: &str,
    bytes: u64,
    files: &[FileReceipt],
    prefix: &str,
    selected: &mut [(&str, &mut dyn Write)],
) -> io::Result<std::collections::BTreeMap<String, FileReceipt>> {
    let mut reader = HashReader {
        inner: reader.take(bytes.checked_add(1).ok_or_else(invalid)?),
        hash: Sha256::new(),
        bytes: 0,
    };
    let mut proofs = std::collections::BTreeMap::new();
    {
        let mut archive = tar::Archive::new(&mut reader);
        for row in archive.entries()? {
            let mut row = row?;
            if !row.header().entry_type().is_file() {
                return Err(invalid());
            }
            let path = row.path()?.to_str().ok_or_else(invalid)?.to_owned();
            let local = path.strip_prefix(prefix).ok_or_else(invalid)?;
            let expected = files.iter().find(|f| f.path == local).ok_or_else(invalid)?;
            if proofs.contains_key(&path) || row.size() != expected.bytes {
                return Err(invalid());
            }
            let (digest, bytes) =
                if let Some((_, writer)) = selected.iter_mut().find(|(path, _)| *path == local) {
                    let mut reader = HashReader {
                        inner: &mut row,
                        hash: Sha256::new(),
                        bytes: 0,
                    };
                    io::copy(&mut reader, writer)?;
                    (format!("{:x}", reader.hash.finalize()), reader.bytes)
                } else {
                    hash(&mut row)?
                };
            if digest != expected.sha256 || bytes != expected.bytes {
                return Err(invalid());
            }
            proofs.insert(path, expected.clone());
        }
    }
    io::copy(&mut reader, &mut io::sink())?;
    let digest = format!("{:x}", reader.hash.finalize());
    if digest != sha256 || reader.bytes != bytes || proofs.len() != files.len() {
        return Err(invalid());
    }
    Ok(proofs)
}

/// Return log bytes only after checking every member and the full archive.
pub fn verified_logs(
    reader: &mut impl Read,
    receipt: &artifacts::ArchiveReceipt,
    names: &[&str],
) -> io::Result<std::collections::BTreeMap<String, Vec<u8>>> {
    artifacts::validate_receipt(receipt).map_err(|_| invalid())?;
    let mut buffers = std::collections::BTreeMap::new();
    for name in names {
        if !matches!(*name, "stdout.log" | "stderr.log") {
            return Err(invalid());
        }
        if let Some(row) = receipt.files.iter().find(|f| f.path == *name).or_else(|| {
            receipt
                .files
                .iter()
                .find(|f| f.path.strip_prefix("outputs/") == Some(*name))
        }) {
            buffers.insert(row.path.clone(), Vec::new());
        }
    }
    if buffers.is_empty() {
        return Ok(buffers);
    }
    let mut selected: Vec<(&str, &mut dyn Write)> = buffers
        .iter_mut()
        .map(|(k, v)| (k.as_str(), v as &mut dyn Write))
        .collect();
    verify_members(
        reader,
        &receipt.sha256,
        receipt.bytes,
        &receipt.files,
        "outputs/",
        &mut selected,
    )?;
    Ok(buffers
        .into_iter()
        .map(|(k, v)| (k.trim_start_matches("outputs/").to_owned(), v))
        .collect())
}

/// Retain just one file locally, but verify all archive bytes and member hashes
/// before the caller publishes that file. Partial download grants no ACK.
pub fn copy_result_file(
    reader: &mut impl Read,
    receipt: &artifacts::ArchiveReceipt,
    path: &str,
    output: &mut impl Write,
) -> io::Result<FileReceipt> {
    artifacts::validate_receipt(receipt).map_err(|_| invalid())?;
    let record = receipt
        .files
        .iter()
        .find(|f| f.path == path)
        .ok_or_else(invalid)?;
    if !export_path(path) {
        return Err(invalid());
    }
    verify_members(
        reader,
        &receipt.sha256,
        receipt.bytes,
        &receipt.files,
        "outputs/",
        &mut [(path, output)],
    )?;
    Ok(record.clone())
}

pub fn estimate(root: &Directory, policy: &Policy) -> io::Result<u64> {
    policy.validate().map_err(|_| invalid())?;
    let (paths, _) = selected_results(root, policy)?;
    let mut bytes = 16u64 * 1024 * 1024;
    for path in paths {
        let file = open(root, &path, Kind::Results)?;
        bytes = bytes
            .checked_add(file.metadata()?.len())
            .and_then(|v| v.checked_add(8192))
            .ok_or_else(invalid)?;
    }
    Ok(bytes)
}

/// Discover a bounded regular-file dataset inventory while verifying the entire
/// tar object. No extraction or local payload file is needed. Compressed input
/// is deliberately refused: native dataset definitions describe plain tar.
pub fn inspect_data_stream(
    reader: &mut impl Read,
    sha256: &str,
    bytes: u64,
) -> io::Result<ml_exp_core::datasets::Definition> {
    ml_exp_core::sources::validate_archive_digest(sha256).map_err(|_| invalid())?;
    ml_exp_core::multipart::part_count(bytes).map_err(|_| invalid())?;
    let mut reader = HashReader {
        inner: reader.take(bytes.checked_add(1).ok_or_else(invalid)?),
        hash: Sha256::new(),
        bytes: 0,
    };
    let mut files = std::collections::BTreeMap::new();
    let mut members = 0usize;
    let mut expanded = 0u64;
    {
        let mut archive = tar::Archive::new(&mut reader);
        for entry in archive.entries()? {
            members += 1;
            if members > artifacts::MAX_FILES * 2 {
                return Err(invalid());
            }
            let mut entry = entry?;
            let path = entry.path()?.to_str().ok_or_else(invalid)?.to_owned();
            if !ml_exp_core::datasets::path(&path) {
                return Err(invalid());
            }
            if !entry.header().entry_type().is_file()
                || files.len() >= artifacts::MAX_FILES
                || files.contains_key(&path)
            {
                return Err(invalid());
            }
            expanded = expanded.checked_add(entry.size()).ok_or_else(invalid)?;
            if expanded > bytes {
                return Err(invalid());
            }
            let (sha256, size) = hash(&mut entry)?;
            if size != entry.size() {
                return Err(invalid());
            }
            files.insert(
                path.clone(),
                FileReceipt {
                    path,
                    bytes: size,
                    sha256,
                },
            );
        }
    }
    io::copy(&mut reader, &mut io::sink())?;
    if reader.bytes != bytes || format!("{:x}", reader.hash.finalize()) != sha256 {
        return Err(invalid());
    }
    let definition = ml_exp_core::datasets::Definition {
        sha256: sha256.into(),
        archive_bytes: bytes,
        files: files.into_values().collect(),
    };
    definition.validate().map_err(|_| invalid())?;
    Ok(definition)
}
