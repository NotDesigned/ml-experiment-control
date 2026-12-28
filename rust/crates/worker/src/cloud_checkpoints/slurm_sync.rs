//! Short-lived SSH gateway operation. No scheduler credentials or cloud keys.
//! Only a verified document supplies paths, part ranges and expected hashes.
mod reclaim;
mod state_files;
use super::*;
use ml_exp_core::slurm::staging::{CheckpointSync, SyncResult, TRANSFER_LIMIT};

pub fn sync_slurm(reader: impl Read, writer: impl Write) -> Result<()> {
    sync_slurm_guarded(reader, writer, || Ok(()))
}

pub fn sync_slurm_guarded<G>(
    reader: impl Read,
    writer: impl Write,
    watch_upload: impl FnOnce() -> std::io::Result<G>,
) -> Result<()> {
    let mut bytes = Vec::new();
    reader
        .take(TRANSFER_LIMIT + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| Error::Binding)?;
    if bytes.len() as u64 > TRANSFER_LIMIT {
        return Err(Error::Binding);
    }
    let request: CheckpointSync = serde_json::from_slice(&bytes).map_err(|_| Error::Binding)?;
    let reply = match request {
        CheckpointSync::Reclaim(request) => {
            reclaim::execute(&request).map_err(crate::managed::storage_failure!())?
        }
        CheckpointSync::Scan {
            state_root,
            pattern,
            registered,
            next_step,
        } => {
            checkpoints::validate_glob(&pattern).map_err(|_| Error::Binding)?;
            let root = Directory::open(Path::new(&state_root), false)
                .map_err(crate::managed::storage_failure!())?;
            crate::checkpoint_scanner::scan_slurm(&root, &pattern, &registered, next_step)
                .map_err(crate::managed::storage_failure!())?
                .map_or(SyncResult::Idle, SyncResult::Ready)
        }
        CheckpointSync::Upload {
            document,
            urls,
            headers,
        } => {
            let _guard = watch_upload().map_err(|_| Error::Uncertain)?;
            upload_slurm(&document, &urls, &headers)?
        }
        CheckpointSync::StateFiles(request) => {
            state_files::list(&request).map_err(crate::managed::storage_failure!())?
        }
    };
    serde_json::to_writer(writer, &reply).map_err(|_| Error::Binding)
}

/// A gateway can be an ocean away from the store. One connection then carries about 5 MB/s,
/// and eight carried 25 in a test. It has a whole login node's memory for them.
const GATEWAY_PARTS: usize = 8;

/// Send what is ready. A part that the store refused ends this upload.
fn flush(http: &reqwest::blocking::Client, batch: &mut Vec<upload::Outgoing<()>>) -> Result<()> {
    for accepted in upload::put_all(http, batch) {
        if !accepted? {
            return Err(Error::Uncertain);
        }
    }
    batch.clear();
    Ok(())
}

fn upload_slurm(document: &Value, urls: &[String], headers: &Value) -> Result<SyncResult> {
    let (context, manifest) =
        checkpoints::validate_document(document, None, None).map_err(|_| Error::Binding)?;
    let parts = archive::parts(&manifest.files).map_err(|_| Error::Binding)?;
    if document["status"] != "REGISTERED" || parts.len() != urls.len() {
        return Err(Error::Binding);
    }
    let root = Directory::open(Path::new(&context.state_root), false)
        .map_err(crate::managed::storage_failure!())?;
    // Training may delete older weights before their turn to upload.
    for record in &manifest.files {
        if open_for_upload(&root, &manifest, &record.path)?.is_none() {
            return Ok(SyncResult::Vanished);
        }
    }
    // The gateway only sends individual 16 MiB parts. Do not use the
    // four-hour completion timeout inside a twenty-minute SSH operation.
    // put() retries the same immutable object. Existing bytes must still
    // pass the server's size and CRC checks before an archive is recorded.
    let http = client_with_timeout(Duration::from_secs(45))?;
    let mut part_crc64 = Vec::with_capacity(parts.len());
    let mut file_sha256 = Vec::with_capacity(manifest.files.len());
    let mut parts = parts.into_iter().peekable();
    let mut batch = Vec::with_capacity(GATEWAY_PARTS);
    for (index, record) in manifest.files.iter().enumerate() {
        let mut file = open_for_upload(&root, &manifest, &record.path)?.ok_or(Error::Binding)?;
        let before = file
            .metadata()
            .map_err(crate::managed::storage_failure!())?;
        if before.len() != record.bytes {
            return Err(Error::Binding);
        }
        let mut digest = Sha256::new();
        while let Some(part) = parts.next_if(|p| p.file == index) {
            let (uri, kind) = object_url(
                &serde_json::json!({"url":urls[part.index as usize],"headers":headers}),
                true,
            )?;
            let mut bytes = vec![0; part.bytes as usize];
            file.read_exact(&mut bytes)
                .map_err(crate::managed::storage_failure!())?;
            digest.update(&bytes);
            let crc = archive::crc64(&bytes);
            part_crc64.push(crc);
            batch.push(((), uri, kind, bytes, crc));
            if batch.len() == GATEWAY_PARTS {
                flush(&http, &mut batch)?;
            }
        }
        let sha = format!("{:x}", digest.finalize());
        let after = file
            .metadata()
            .map_err(crate::managed::storage_failure!())?;
        if sha != record.sha256
            || after.len() != record.bytes
            || before.modified().ok() != after.modified().ok()
        {
            return Err(Error::Binding);
        }
        file_sha256.push(sha);
    }
    flush(&http, &mut batch)?;
    Ok(SyncResult::Uploaded {
        part_crc64,
        file_sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    #[test]
    fn interrupted_put_retries_the_same_write_once_object() {
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let uri = reqwest::Url::parse(&format!("http://{}/part", listener.local_addr().unwrap()))
            .unwrap();
        let server = std::thread::spawn(move || {
            for first in [true, false] {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut data = Vec::new();
                while !data.ends_with(b"\r\n\r\nabc") {
                    let mut buf = [0u8; 512];
                    let n = stream.read(&mut buf).unwrap();
                    assert!(n > 0 && data.len() < 8192);
                    data.extend_from_slice(&buf[..n]);
                }
                let request = String::from_utf8(data).unwrap().to_ascii_lowercase();
                assert!(request.starts_with("put /part "));
                assert!(request.contains("x-oss-forbid-overwrite: true"));
                if first {
                    std::thread::sleep(Duration::from_millis(600));
                } else {
                    stream
                        .write_all(b"HTTP/1.1 409 Conflict\r\nContent-Length: 0\r\n\r\n")
                        .unwrap();
                }
            }
        });
        let http = client_with_timeout(Duration::from_millis(300)).unwrap();
        assert!(
            put(
                &http,
                &uri,
                ObjectTicketKind::AlibabaOss,
                b"abc",
                archive::crc64(b"abc")
            )
            .unwrap()
        );
        server.join().unwrap();
    }
    #[test]
    fn parts_go_out_side_by_side_and_one_refusal_is_seen() {
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        // Answers nobody before every part has arrived, so parts in turn would never end.
        let server = std::thread::spawn(move || {
            let mut waiting = Vec::new();
            while waiting.len() < 3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut data = Vec::new();
                while !data.ends_with(b"\r\n\r\nabc") {
                    let mut buf = [0u8; 512];
                    let n = stream.read(&mut buf).unwrap();
                    assert!(n > 0 && data.len() < 8192);
                    data.extend_from_slice(&buf[..n]);
                }
                waiting.push((stream, data.starts_with(b"PUT /1 ")));
            }
            for (mut stream, refused) in waiting {
                let status = if refused { "403 Forbidden" } else { "200 OK" };
                let answer = format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\n\r\n");
                stream.write_all(answer.as_bytes()).unwrap();
            }
        });
        let http = client_with_timeout(Duration::from_secs(20)).unwrap();
        let parts: Vec<_> = (0..3)
            .map(|index| {
                let uri = reqwest::Url::parse(&format!("http://{address}/{index}")).unwrap();
                let bytes = b"abc".to_vec();
                let crc = archive::crc64(&bytes);
                ((), uri, ObjectTicketKind::AlibabaOss, bytes, crc)
            })
            .collect();
        let outcomes = upload::put_all(&http, &parts);
        server.join().unwrap();
        assert!(matches!(outcomes[0], Ok(true)) && matches!(outcomes[2], Ok(true)));
        assert!(!matches!(outcomes[1], Ok(true)));
    }
    #[test]
    fn missing_registered_weights_are_reported_before_any_upload() {
        let dir = tempfile::tempdir().unwrap();
        let context = checkpoints::Context {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
            source_id: format!("source.{}", "a".repeat(64)),
            image_id: format!("sha256:{}", "b".repeat(64)),
            storage_scope: format!("storage.{}", "c".repeat(64)),
            state_root: dir.path().to_str().unwrap().into(),
        };
        let mut document = checkpoints::document(
            &context,
            &serde_json::json!({"step":10,"files":[
                {"path":"work/latest.txt","bytes":2,"sha256":"a".repeat(64)},
                {"path":"work/step_10.pt","bytes":2,"sha256":"b".repeat(64)}
            ]}),
        )
        .unwrap();
        document["status"] = "REGISTERED".into();
        fs::create_dir(dir.path().join("work")).unwrap();
        fs::write(dir.path().join("work/latest.txt"), b"10").unwrap();
        // The companion is still there. An attempted PUT would fail on this URL.
        let urls = vec!["invalid".to_owned(); 2];
        let reply = upload_slurm(&document, &urls, &serde_json::json!({})).unwrap();
        assert!(matches!(reply, SyncResult::Vanished));
        fs::write(dir.path().join("work/step_10.pt"), b"10").unwrap();
        assert!(upload_slurm(&document, &urls, &serde_json::json!({})).is_err());
    }
    #[test]
    fn disconnected_upload_fails_before_accessing_the_checkpoint() {
        let input = serde_json::to_vec(&CheckpointSync::Upload {
            document: Value::Null,
            urls: Vec::new(),
            headers: serde_json::json!({}),
        })
        .unwrap();
        let mut reply = Vec::new();
        let result = sync_slurm_guarded(input.as_slice(), &mut reply, || {
            Err::<(), _>(std::io::ErrorKind::BrokenPipe.into())
        });
        assert!(matches!(result, Err(Error::Uncertain)));
        assert!(reply.is_empty());
    }

    #[test]
    fn a_directory_with_a_hidden_file_does_not_hold_back_the_others() {
        let dir = tempfile::tempdir().unwrap();
        for step in ["work/step_1", "work/step_2"] {
            fs::create_dir_all(dir.path().join(step)).unwrap();
            fs::write(dir.path().join(step).join("__0_0.distcp"), b"weights").unwrap();
        }
        fs::write(dir.path().join("work/step_2/.metadata"), b"index").unwrap();
        let root = Directory::open(dir.path(), false).unwrap();
        let scan = |registered: &BTreeSet<String>| {
            crate::checkpoint_scanner::scan_slurm(&root, "work/step_*", registered, 1)
        };
        let ready = scan(&BTreeSet::new()).unwrap().unwrap();
        assert_eq!(ready["step"], 1);
        // Only a scan that ends without an error lets the server copy what is registered.
        let registered = BTreeSet::from(["work/step_1/__0_0.distcp".to_owned()]);
        assert_eq!(scan(&registered).unwrap(), None);
    }

    #[test]
    fn a_second_file_of_one_step_does_not_hold_back_the_others() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir(dir.path().join("work")).unwrap();
        for name in ["step_20_model.pt", "step_20_optim.pt", "step_10_model.pt"] {
            fs::write(dir.path().join("work").join(name), b"weights").unwrap();
        }
        let root = Directory::open(dir.path(), false).unwrap();
        let mut registered = BTreeSet::new();
        let mut steps = Vec::new();
        while let Some(ready) =
            crate::checkpoint_scanner::scan_slurm(&root, "work/*.pt", &registered, 1).unwrap()
        {
            let manifest = checkpoints::manifest(&ready).unwrap();
            steps.push(manifest.step);
            assert!(steps.len() < 4, "{steps:?}");
            registered.extend(manifest.files.into_iter().map(|file| file.path));
        }
        assert_eq!(steps, [20, 10]);
    }

    #[test]
    fn gateway_scans_each_stable_file_once_without_overwriting_an_explicit_marker() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir(root.join("weights")).unwrap();
        fs::write(root.join("checkpoint.ready.json"), b"manual").unwrap();
        for name in ["step_10.pt", "step_20.pt", "step_30.pt.tmp", ".step_40.pt"] {
            fs::write(root.join("weights").join(name), b"weights").unwrap();
        }
        std::os::unix::fs::symlink(
            root.join("weights/step_10.pt"),
            root.join("weights/step_99.pt"),
        )
        .unwrap();
        let mut registered = BTreeSet::new();
        for expected in [Some(20), Some(10), None] {
            let input = serde_json::to_vec(&CheckpointSync::Scan {
                state_root: root.to_str().unwrap().into(),
                pattern: "weights/step_*.pt".into(),
                registered: registered.clone(),
                next_step: 1,
            })
            .unwrap();
            let mut reply = Vec::new();
            sync_slurm(input.as_slice(), &mut reply).unwrap();
            match serde_json::from_slice(&reply).unwrap() {
                SyncResult::Ready(value) => {
                    let manifest = checkpoints::manifest(&value).unwrap();
                    assert_eq!(Some(manifest.step), expected);
                    registered.extend(manifest.files.into_iter().map(|f| f.path));
                }
                SyncResult::Idle => assert!(expected.is_none()),
                _ => panic!(),
            }
        }
        assert_eq!(
            fs::read(root.join("checkpoint.ready.json")).unwrap(),
            b"manual"
        );
    }
}
