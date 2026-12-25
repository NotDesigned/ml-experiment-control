//! List, upload and download datasets.
use super::*;
use crate::transport::{fetch_part, rewind_to};

pub fn list(
    client: &Client,
    project: &str,
    executor: &str,
    health: &Value,
) -> Result<Value, Error> {
    validate(project, executor, None)?;
    capability(health)?;
    let value = client.get(&format!("/api/projects/{project}/datasets/{executor}"))?;
    if value["project"] != project || value["executor"] != executor {
        return Err(Error::Response);
    }
    let rows: Vec<datasets::Summary> =
        serde_json::from_value(value["datasets"].clone()).map_err(|_| Error::Response)?;
    let mut previous: Option<&str> = None;
    for row in &rows {
        row.validate().map_err(|_| Error::Response)?;
        if previous.is_some_and(|s| s >= row.asset_id.as_str()) {
            return Err(Error::Response);
        }
        previous = Some(&row.asset_id);
    }
    Ok(value)
}

pub fn upload(
    client: &Client,
    project: &str,
    executor: &str,
    path: &Path,
    health: &Value,
    via_server: bool,
) -> Result<Value, Error> {
    upload_with(
        client,
        project,
        executor,
        path,
        health,
        via_server,
        &mut Real(client),
    )
}

/// [`upload`], with what it does to the object store supplied.
#[doc(hidden)]
pub fn upload_with(
    client: &Client,
    project: &str,
    executor: &str,
    path: &Path,
    health: &Value,
    via_server: bool,
    store: &mut dyn ObjectStore,
) -> Result<Value, Error> {
    validate(project, executor, None)?;
    capability(health)?;
    let path = std::fs::canonicalize(path)
        .map_err(|_| Error::Observation("cannot open dataset directory"))?;
    let directory = ml_exp_io::directory::Directory::open(&path, false)
        .map_err(|_| Error::Observation("cannot open safe dataset directory"))?;
    let mut archive = tempfile::tempfile()
        .map_err(|_| Error::Observation("cannot create local dataset packing file"))?;
    let (sha256, archive_bytes, files) = ml_exp_io::artifacts::pack_data(&directory, &mut archive)
        .map_err(|_| Error::Observation("cannot pack safe regular dataset files"))?;
    let definition = Definition {
        sha256,
        archive_bytes,
        files,
    };
    definition
        .validate()
        .map_err(|_| Error::Observation("dataset exceeds metadata or multipart bounds"))?;
    definition.manifest_budget().map_err(|_| {
        Error::Observation(
            "dataset file list exceeds the 256 KiB a Run can mount, about 2,000 files; package many small files into fewer",
        )
    })?;
    let asset = definition.asset_id();
    eprintln!(
        "Dataset {asset}: {archive_bytes} bytes; resume by repeating this upload with the same directory."
    );
    let base = format!("/api/projects/{project}/datasets/{executor}");
    let transfer = (|| {
        let value = send(
            client,
            base.clone(),
            reqwest::Method::POST,
            serde_json::to_vec(&definition).map_err(|_| Error::Response)?,
            datasets::CONTROL_REQUEST_SECONDS,
        )?;
        let mut current = state(value, project, executor, &asset)?;
        if current.definition != definition {
            return Err(Error::Response);
        }
        let direct = Direct {
            client,
            base: format!("{base}/{asset}"),
            tail: format!("/datasets/{project}/{executor}/{}/parts", definition.sha256),
        };
        let offered = crate::session::offers(health, DIRECT_UPLOAD);
        let mut use_direct = !via_server && offered;
        let mut sent_directly = false;
        if !via_server && !offered {
            eprintln!("This server does not offer direct upload; sending through it.");
        }
        if current.ready.is_none() {
            for number in 0..definition.part_count().map_err(|_| Error::Response)? {
                let count = definition.part_size(number).map_err(|_| Error::Response)?;
                archive
                    .seek(SeekFrom::Start(number * ml_exp_core::multipart::PART_BYTES))
                    .map_err(|_| Error::Response)?;
                let mut part = vec![0u8; count as usize];
                archive.read_exact(&mut part).map_err(|_| Error::Response)?;
                let sha256 = format!("{:x}", Sha256::digest(&part));
                let crc64 = ml_exp_core::checkpoints::archive::crc64(&part);
                let record = PartRecord {
                    sha256: sha256.clone(),
                    bytes: count,
                };
                if let Some(old) = current.parts.get(&number) {
                    if old != &record {
                        return Err(Error::Response);
                    }
                    continue;
                }
                eprintln!(
                    "Uploading part {}/{} ({} bytes)",
                    number + 1,
                    definition.part_count().map_err(|_| Error::Response)?,
                    count
                );
                let part = Part::new(part);
                let mut stored = None;
                if use_direct {
                    stored = direct.send(store, number, &sha256, crc64, &part, !sent_directly)?;
                    sent_directly = stored.is_some();
                    if stored.is_none() {
                        eprintln!("This executor has no object store; sending through the server.");
                        use_direct = false;
                    }
                }
                let value = match stored {
                    Some(value) => value,
                    None => send(
                        client,
                        format!("{base}/{asset}/parts/{number}/{sha256}"),
                        reqwest::Method::PUT,
                        part.into_vec(),
                        datasets::part_request_seconds(count),
                    )?,
                };
                let next = state(value, project, executor, &asset)?;
                current
                    .validate_successor(&next)
                    .map_err(|_| Error::Response)?;
                if next.parts.get(&number) != Some(&record) {
                    return Err(Error::Response);
                }
                current = next;
            }
        }
        // The server asks the object store for each part's size and CRC-64; no byte
        // passes through it again.
        let value = send(
            client,
            format!("{base}/{asset}/complete"),
            reqwest::Method::POST,
            Vec::new(),
            datasets::CONTROL_REQUEST_SECONDS,
        )?;
        let archived = value["archive_verified"] == true;
        let ready = state(value.clone(), project, executor, &asset)?;
        current
            .validate_successor(&ready)
            .map_err(|_| Error::Response)?;
        if ready.ready.is_none() && !archived {
            return Err(Error::Response);
        }
        Ok(value)
    })();
    transfer.map_err(|source| match &source {
        Error::Http(f) if f.status == 422 && f.error_code == "DATASET_UPLOAD_UNSUPPORTED" => source,
        _ => Error::DatasetOutcomeUnknown {
            asset,
            source: Box::new(source),
        },
    })
}

/// Immutable object parts go directly to the client. Verify the archive and
/// each member before no-clobber publication. Downloading datasets sends no ACK.
pub fn download(
    client: &Client,
    project: &str,
    executor: &str,
    asset: &str,
    output: &Path,
    health: &Value,
) -> Result<Value, Error> {
    let value = show(client, project, executor, asset, health)?;
    if value["archive_verified"] != true {
        return Err(Error::Observation(
            "dataset object download is unavailable for this backend",
        ));
    }
    let metadata = state(value, project, executor, asset)?;
    let output = if output.is_absolute() {
        output.to_owned()
    } else {
        std::env::current_dir()
            .map_err(|_| Error::Response)?
            .join(output)
    };
    let parent = output.parent().ok_or(Error::Path)?;
    ml_exp_io::directory::Directory::open(parent, false).map_err(|_| Error::Path)?;
    if output.exists() {
        return Err(Error::Observation(
            "dataset output already exists; choose a new output path",
        ));
    }
    let mut temporary = tempfile::NamedTempFile::new_in(parent).map_err(|_| Error::Response)?;
    for part in 0..metadata
        .definition
        .part_count()
        .map_err(|_| Error::Response)?
    {
        let expected = metadata
            .definition
            .part_size(part)
            .map_err(|_| Error::Response)?;
        let start = part * ml_exp_core::multipart::PART_BYTES;
        let (ticket, crc64) = fetch_part(part, &mut std::thread::sleep, || {
            let ticket = client.post(
                &format!("/api/projects/{project}/datasets/{executor}/{asset}/download-ticket"),
                &serde_json::json!({"part":part}),
            )?;
            if ticket["part"] != part || ticket["bytes"] != expected {
                return Err(Error::Response);
            }
            rewind_to(temporary.as_file_mut(), start)?;
            let crc64 = client.download_object(
                ticket["url"].as_str().ok_or(Error::Response)?,
                expected,
                temporary.as_file_mut(),
            )?;
            Ok((ticket, crc64))
        })?;
        if !crate::transport::crc64_matches(&ticket, crc64) {
            return Err(Error::Observation(
                "a dataset part differs from what was uploaded (CRC-64); output was not published",
            ));
        }
    }
    temporary
        .as_file_mut()
        .seek(SeekFrom::Start(0))
        .map_err(|_| Error::Response)?;
    ml_exp_io::artifacts::verify_data_stream(temporary.as_file_mut(), &metadata.definition)
        .map_err(|_| {
            Error::Observation("dataset archive or member hash differs; output was not published")
        })?;
    temporary
        .as_file()
        .sync_all()
        .map_err(|_| Error::Response)?;
    temporary.persist_noclobber(&output).map_err(|_| {
        Error::Observation("verified dataset could not be published without replacing a file")
    })?;
    ml_exp_io::sync_directory(parent)
        .map_err(|_| Error::Observation("dataset saved; directory sync could not be confirmed"))?;
    Ok(
        serde_json::json!({"asset_id":asset,"sha256":metadata.definition.sha256,"bytes":metadata.definition.archive_bytes,"output":output,"verified":true,"acknowledged":false}),
    )
}
