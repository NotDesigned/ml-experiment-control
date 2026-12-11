//! Pack on persistent backend storage and send immutable 16MiB objects directly
//! to OSS. Only metadata and short-lived scoped tickets pass through the API.
use crate::{
    cloud,
    managed::{self, Error, Result},
};
use ml_exp_core::multipart::{
    MAX_PARTS, ObjectTicketKind, PART_BYTES, classify_presigned_object_url,
};
use ml_exp_core::{
    artifacts::{self, publication::Bundle},
    cloud::{
        exchange::{ArtifactOperation, ArtifactRequest},
        launch::Package,
    },
    slurm::helper,
};
use ml_exp_io::directory::{Directory, LockOptions};
use serde_json::Value;
use std::{
    ffi::OsStr,
    io::{Read, Seek, SeekFrom},
    time::Duration,
};
fn client() -> Result<reqwest::blocking::Client> {
    let mut builder = reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(3600));
    if std::env::var_os("ML_EXP_USE_PROXY").is_none() {
        builder = builder.no_proxy();
    }
    builder.build().map_err(|_| Error::Configuration)
}
/// Repeats `attempt` while it fails with something that may pass. On the server Prepare
/// and Complete answer again from the saved record, and a Ticket can be issued again.
fn repeated<T>(
    what: &str,
    mut attempt: impl FnMut() -> std::result::Result<T, Option<String>>,
) -> Result<T> {
    let mut count = 0;
    loop {
        count += 1;
        match attempt() {
            Ok(value) => return Ok(value),
            Err(None) => return Err(Error::Uncertain),
            Err(Some(failure)) => {
                let failure = experiment_redact::redact_line(&failure);
                if count >= crate::retry::ATTEMPTS {
                    eprintln!("result upload gave up on {what}: {failure}");
                    return Err(Error::Uncertain);
                }
                eprintln!(
                    "result upload attempt {count} of {what} failed: {failure}; trying again"
                );
                std::thread::sleep(crate::retry::delay(count));
            }
        }
    }
}
/// `None` means trying again cannot help.
fn status_failure(status: u16) -> Option<String> {
    let text = format!("HTTP {status}");
    if crate::retry::may_pass(status) {
        Some(text)
    } else {
        eprintln!("result upload refused: {text}");
        None
    }
}
fn send(
    http: &reqwest::blocking::Client,
    package: &Package,
    operation: ArtifactOperation,
) -> Result<Value> {
    let channel = &package.channel;
    let request = ArtifactRequest {
        package_sha256: cloud::package_sha(package)?,
        operation,
    };
    let body = serde_json::to_vec(&request).map_err(|_| Error::Configuration)?;
    if body.len() > 8 * 1024 * 1024 {
        return Err(Error::Binding);
    }
    let bytes = repeated("a request", || {
        let response = http
            .post(format!("{}/artifacts", channel.url))
            .bearer_auth(&channel.token)
            .header("content-type", "application/json")
            .body(body.clone())
            .send()
            .map_err(|error| Some(error.without_url().to_string()))?;
        let status = response.status().as_u16();
        if status != 200 {
            return Err(status_failure(status));
        }
        let mut bytes = Vec::new();
        response
            .take(65537)
            .read_to_end(&mut bytes)
            .map_err(|error| Some(error.to_string()))?;
        Ok(bytes)
    })?;
    if bytes.len() > 65536 {
        return Err(Error::Binding);
    }
    Ok(Value::Object(
        ml_exp_core::json::mapping(&bytes).map_err(|_| Error::Binding)?,
    ))
}
pub fn publish(package: &Package) -> Result<()> {
    publish_inner(package, false)
}

/// Publish outputs and lightweight `state/` summaries from a zero-GPU `--sync`
/// collector even when training was `CANCELLED` or preempted before writing a finish receipt.
pub fn publish_for_sync(package: &Package) -> Result<()> {
    publish_inner(package, true)
}

fn publish_inner(package: &Package, allow_unfinished: bool) -> Result<()> {
    if !package.result_upload {
        return Ok(());
    }
    package.validate().map_err(|_| Error::Configuration)?;
    let observed = managed::sample(&package.config)?;
    let finished_ok = observed.phase == ml_exp_core::managed::evidence::Phase::Finished
        && observed.receipt.is_some();
    let started_ok =
        allow_unfinished && observed.phase == ml_exp_core::managed::evidence::Phase::Started;
    if !finished_ok && !started_ok {
        return Err(Error::Binding);
    }
    let attempt = Directory::open(&package.config.attempt_root, false)
        .map_err(crate::managed::storage_failure!())?;
    let dir = if attempt
        .entry_exists(OsStr::new(".cloud-artifacts"))
        .map_err(crate::managed::storage_failure!())?
    {
        attempt.child(OsStr::new(".cloud-artifacts"), false)
    } else {
        attempt.create_new_child(OsStr::new(".cloud-artifacts"))
    }
    .map_err(crate::managed::storage_failure!())?;
    let package_sha = cloud::package_sha(package)?;
    if dir
        .entry_exists(OsStr::new("owner"))
        .map_err(crate::managed::storage_failure!())?
    {
        if dir
            .read_regular(OsStr::new("owner"), 128)
            .map_err(crate::managed::storage_failure!())?
            != package_sha.as_bytes()
        {
            return Err(Error::Binding);
        }
    } else {
        if !dir
            .entry_names_limited(1)
            .map_err(crate::managed::storage_failure!())?
            .is_empty()
        {
            return Err(Error::Binding);
        }
        dir.publish_new(OsStr::new("owner"), package_sha.as_bytes())
            .map_err(crate::managed::storage_failure!())?;
    }
    let _lock = dir
        .lock(
            OsStr::new(".lock"),
            LockOptions {
                create: true,
                ..Default::default()
            },
        )
        .map_err(|error| {
            if error.kind() == std::io::ErrorKind::WouldBlock {
                Error::Uncertain
            } else {
                Error::storage(concat!(file!(), ":", line!()), &error)
            }
        })?;
    let bundle: Bundle = if dir
        .entry_exists(OsStr::new("bundle.json"))
        .map_err(crate::managed::storage_failure!())?
    {
        serde_json::from_slice(
            &dir.read_regular(OsStr::new("bundle.json"), 8 * 1024 * 1024)
                .map_err(crate::managed::storage_failure!())?,
        )
        .map_err(|_| Error::Binding)?
    } else {
        // A previous interrupted unpublished pack may be removed under the
        // exact package owner and exclusive lock. Published archives never are.
        if dir
            .entry_exists(OsStr::new("archive.tar"))
            .map_err(crate::managed::storage_failure!())?
        {
            dir.remove_staged_regular(OsStr::new("archive.tar"))
                .map_err(crate::managed::storage_failure!())?;
        }
        let outputs = Directory::open(&package.config.output_path(), false)
            .map_err(crate::managed::storage_failure!())?;
        let policy = package.artifacts.clone().unwrap_or_default();
        if dir
            .capacity()
            .map_err(crate::managed::storage_failure!())?
            .available_bytes
            < ml_exp_io::artifacts::estimate(&outputs, &policy)
                .map_err(crate::managed::storage_failure!())?
        {
            return Err(crate::managed::storage_refused!(
                "not enough free space for the result archive"
            ));
        }
        let mut file = dir
            .create_new_regular(OsStr::new("archive.tar"))
            .map_err(crate::managed::storage_failure!())?;
        let (sha256, bytes, files, skipped) =
            ml_exp_io::artifacts::pack(&outputs, &mut file, &policy)
                .map_err(crate::managed::storage_failure!())?;
        file.sync_all()
            .map_err(crate::managed::storage_failure!())?;
        ml_exp_io::directory::seal_regular(&file, false)
            .map_err(crate::managed::storage_failure!())?;
        let id = &package.manifest.identity;
        let bundle = Bundle {
            contract: artifacts::publication::CONTRACT.into(),
            intent_sha256: package_sha.clone(),
            config_sha256: helper::sha256_bytes(
                &serde_json::to_vec(&package.config).map_err(|_| Error::Binding)?,
            ),
            archive: artifacts::ArchiveReceipt {
                project: id.project.clone(),
                run_id: id.run_id.clone(),
                attempt_id: id.attempt_id.clone(),
                object_key: format!(
                    "{}/{}/{}/{}.tar",
                    id.project, id.run_id, id.attempt_id, sha256
                ),
                sha256,
                bytes,
                files,
            },
            skipped,
        };
        bundle.validate().map_err(|_| Error::Binding)?;
        dir.publish_new(
            OsStr::new("bundle.json"),
            &serde_json::to_vec(&bundle).map_err(|_| Error::Binding)?,
        )
        .map_err(crate::managed::storage_failure!())?;
        bundle
    };
    bundle.validate().map_err(|_| Error::Binding)?;
    if bundle.intent_sha256 != package_sha {
        return Err(Error::Binding);
    }
    let http = client()?;
    let prepared = send(
        &http,
        package,
        ArtifactOperation::Prepare {
            bundle: Box::new(bundle.clone()),
        },
    )?;
    let count = bundle.archive.bytes.div_ceil(PART_BYTES);
    if prepared["part_count"] != count || prepared["part_bytes"] != PART_BYTES || count > MAX_PARTS
    {
        return Err(Error::Binding);
    }
    if prepared["published"] != true {
        let mut file = dir
            .open_regular_read(OsStr::new("archive.tar"))
            .map_err(crate::managed::storage_failure!())?;
        ml_exp_io::artifacts::verify(&mut file, &bundle.archive).map_err(|_| Error::Binding)?;
        let mut buffer = vec![0u8; PART_BYTES as usize];
        // The server checks the object store's CRC-64 of each part against these, and
        // reads no byte back. The archive and files were just verified from this file.
        let mut part_crc64 = Vec::with_capacity(count as usize);
        for part in 0..count {
            let ticket = send(&http, package, ArtifactOperation::Ticket { part })?;
            let bytes = (bundle.archive.bytes - part * PART_BYTES).min(PART_BYTES);
            if ticket["part"] != part || ticket["bytes"] != bytes {
                return Err(Error::Binding);
            }
            let url = ticket["url"].as_str().ok_or(Error::Binding)?;
            let uri = reqwest::Url::parse(url).map_err(|_| Error::Binding)?;
            let kind = classify_presigned_object_url(
                uri.scheme(),
                uri.port_or_known_default(),
                !uri.username().is_empty() || uri.password().is_some(),
                uri.fragment().is_some(),
                uri.host_str(),
                uri.query(),
                Some(&ticket["headers"]),
            )
            .ok_or(Error::Binding)?;
            file.seek(SeekFrom::Start(part * PART_BYTES))
                .map_err(crate::managed::storage_failure!())?;
            file.read_exact(&mut buffer[..bytes as usize])
                .map_err(crate::managed::storage_failure!())?;
            let crc = ml_exp_core::checkpoints::archive::crc64(&buffer[..bytes as usize]);
            part_crc64.push(crc);
            // A duplicate immutable part is never overwritten on retry. Its stored CRC
            // must still be this one before the server publishes.
            repeated("a part", || {
                let mut req = http.put(uri.clone());
                match kind {
                    ObjectTicketKind::AlibabaOss => {
                        req = req.header("x-oss-forbid-overwrite", "true");
                    }
                    ObjectTicketKind::S3SigV4 => {
                        req = req.header("x-amz-meta-crc64ecma", crc.to_string());
                    }
                }
                let response = req
                    .body(buffer[..bytes as usize].to_vec())
                    .send()
                    .map_err(|error| Some(error.without_url().to_string()))?;
                let status = response.status().as_u16();
                if matches!(status, 200 | 409 | 412) {
                    Ok(())
                } else {
                    Err(status_failure(status))
                }
            })?;
        }
        let complete = send(&http, package, ArtifactOperation::Complete { part_crc64 })?;
        if complete["published"] != true
            || complete["sha256"] != bundle.archive.sha256
            || complete["bytes"] != bundle.archive.bytes
        {
            return Err(Error::Binding);
        }
    }
    // Remote durable receipt is now known. Keep original outputs/checkpoints;
    // remove only this owned generated archive, with metadata for lost replies.
    if dir
        .entry_exists(OsStr::new("archive.tar"))
        .map_err(crate::managed::storage_failure!())?
    {
        dir.remove_staged_regular(OsStr::new("archive.tar"))
            .map_err(crate::managed::storage_failure!())?;
    }
    Ok(())
}
