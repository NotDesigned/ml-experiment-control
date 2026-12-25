//! Checkpoint copies and S3 signatures.
use super::*;

#[test]
fn a_checkpoint_copy_verifies_only_with_every_registered_byte() {
    let oss = Arc::new(Oss::default());
    let (_temp, store) = store(&oss);
    let context = ml_exp_core::checkpoints::Context {
        project: "demo".into(),
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        source_id: format!("source.{}", "a".repeat(64)),
        image_id: format!("sha256:{}", "b".repeat(64)),
        storage_scope: format!("storage.{}", "c".repeat(64)),
        state_root: "/data/demo/train/attempt-001/state".into(),
    };
    let model = b"weights".to_vec();
    let sha = |b: &[u8]| format!("{:x}", Sha256::digest(b));
    let ready = serde_json::json!({"step":3,"files":[
        {"path":"checkpoints/s3/empty","bytes":0,"sha256":sha(b"")},
        {"path":"checkpoints/s3/model.pt","bytes":model.len(),"sha256":sha(&model)}
    ]});
    let document = ml_exp_core::checkpoints::document(&context, &ready).unwrap();
    let tickets = store
        .checkpoint_tickets(&document, 0, 8, true, None, 1_000_000)
        .unwrap();
    assert_eq!(tickets["parts"], 1);
    let ticket = &tickets["tickets"][0];
    assert_eq!(ticket["file"], "checkpoints/s3/model.pt");
    assert_eq!(ticket["headers"]["x-oss-forbid-overwrite"], "true");
    let url = url::Url::parse(ticket["url"].as_str().unwrap()).unwrap();
    let hex = &document["checkpoint_id"].as_str().unwrap()["checkpoint.".len()..];
    let key = format!(
        "/users/alice/ml-expd/checkpoints/demo/train/attempt-001/{hex}/{}/00000",
        sha(&model)
    );
    assert_eq!(url.path(), key);
    let crc = ml_exp_core::checkpoints::archive::crc64(&model);
    let receipt = ml_exp_core::checkpoints::archive::Receipt::new(
        &document,
        "2026-12-18T00:00:00Z",
        vec![crc],
    )
    .unwrap();
    assert!(store.slurm_checkpoint_upload(&document).is_err());
    let registered = ml_exp_core::checkpoints::register(&document, "2026-12-18T00:00:00Z").unwrap();
    let ml_exp_core::slurm::staging::CheckpointSync::Upload { urls, headers, .. } =
        store.slurm_checkpoint_upload(&registered).unwrap()
    else {
        panic!()
    };
    assert_eq!(urls.len(), 1);
    assert_eq!(url::Url::parse(&urls[0]).unwrap().path(), key);
    assert_eq!(headers["x-oss-forbid-overwrite"], "true");
    let urls = store.slurm_checkpoint_urls(&document, &receipt).unwrap();
    assert_eq!(urls.len(), 1);
    assert_eq!(url::Url::parse(&urls[0]).unwrap().path(), key);
    let mut bad = receipt;
    bad.bytes += 1;
    assert!(store.slurm_checkpoint_urls(&document, &bad).is_err());
    // Missing: the object store has nothing under the key.
    assert!(!store.verify_checkpoint_parts(&document, &[crc]).unwrap());
    // The right size with other bytes: OSS's CRC differs from the worker's.
    let mut wrong = model.clone();
    wrong[0] ^= 1;
    oss.objects.lock().unwrap().insert(key.clone(), wrong);
    assert!(!store.verify_checkpoint_parts(&document, &[crc]).unwrap());
    oss.objects.lock().unwrap().insert(key.clone(), model);
    assert!(store.verify_checkpoint_parts(&document, &[crc]).unwrap());
    // A worker that reports another CRC, or the wrong number of parts, is refused.
    assert!(
        !store
            .verify_checkpoint_parts(&document, &[crc ^ 1])
            .unwrap()
    );
    assert!(!store.verify_checkpoint_parts(&document, &[]).unwrap());
    // Verification sends HEADs only: no object body is read through this host.
    assert!(
        !oss.requests
            .lock()
            .unwrap()
            .iter()
            .any(|r| r.starts_with("GET ") && r.contains("/checkpoints/"))
    );
    let download = store
        .checkpoint_tickets(&document, 0, 8, false, Some(&[crc]), 1_000_000)
        .unwrap();
    assert_eq!(download["tickets"][0]["crc64"], crc);
    assert!(
        store
            .checkpoint_tickets(&document, 2, 8, false, None, 1_000_000)
            .is_err()
    );
}

#[test]
fn an_unreachable_store_says_nothing_about_the_bytes() {
    let oss = Arc::new(Oss::default());
    let (_temp, mut store) = store(&oss);
    let (_, state) = asset();
    let closed = TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", closed.local_addr().unwrap());
    drop(closed);
    store.redirect_for_tests(origin);
    let crcs = Map::from([(0u64, 1u64)]);
    assert!(
        store
            .wrong_data_parts("demo", "pai", &state.definition, &crcs)
            .is_err()
    );
    assert!(
        store
            .data_part_head("demo", "pai", &state.definition, 0)
            .is_err()
    );
}

#[test]
fn an_unrecorded_wrong_object_is_reported_as_different_bytes_not_a_failed_store() {
    let oss = Arc::new(Oss::default());
    let (_temp, store) = store(&oss);
    let (archive, state) = asset();
    let mut wrong = archive.clone();
    wrong[0] ^= 1;
    oss.objects.lock().unwrap().insert(key(&state), wrong);
    let sha = format!("{:x}", Sha256::digest(&archive));
    let error = store
        .put_data("demo", "pai", &state.definition, 0, &sha, &archive)
        .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    // Once the wrong object is gone the same bytes are stored and checked by HEAD.
    store
        .delete_data("demo", "pai", &state.definition, 0)
        .unwrap();
    let crc = store
        .put_data("demo", "pai", &state.definition, 0, &sha, &archive)
        .unwrap();
    assert_eq!(crc, ml_exp_core::checkpoints::archive::crc64(&archive));
    // A repeat is answered 409 and still checks out.
    assert_eq!(
        store
            .put_data("demo", "pai", &state.definition, 0, &sha, &archive)
            .unwrap(),
        crc
    );
    assert!(no_get(&oss));
}

#[test]
fn a_staging_address_of_an_s3_store_is_valid_from_now_for_its_whole_time() {
    let temp = tempfile::tempdir().unwrap();
    let credentials = temp.path().join("credentials");
    ml_exp_io::write_atomic(
        &credentials,
        br#"{"access_key_id":"id","access_key_secret":"secret"}"#,
        true,
    )
    .unwrap();
    let store = Store::open(Settings {
        provider: ObjectProvider::S3,
        endpoint: "acc123.r2.cloudflarestorage.com".into(),
        bucket: "mybucket".into(),
        prefix: "ml-expd/".into(),
        credentials_file: credentials,
        region: None,
        path_style: true,
    })
    .unwrap();
    let now = time::OffsetDateTime::now_utc().unix_timestamp();
    let address = store
        .presign_transfer("PUT", "ml-expd-data-sync/sync/part_000", now + 4 * 3600)
        .unwrap();
    let query: Map<_, _> = url::Url::parse(&address)
        .unwrap()
        .query_pairs()
        .into_owned()
        .collect();
    let seconds: i64 = query["X-Amz-Expires"].parse().unwrap();
    assert!((4 * 3600 - 60..=4 * 3600).contains(&seconds), "{seconds}");
    let stamp = |unix: i64| {
        let at = time::OffsetDateTime::from_unix_timestamp(unix).unwrap();
        let (day, hour) = (at.date(), at.time());
        format!(
            "{day}T{:02}{:02}{:02}Z",
            hour.hour(),
            hour.minute(),
            hour.second()
        )
        .replace('-', "")
    };
    assert!((stamp(now)..=stamp(now + 60)).contains(&query["X-Amz-Date"]));
}

#[test]
fn s3_compatible_sigv4_presigns_and_verifies_parts_on_r2_and_path_style_minio() {
    struct FakeS3Object {
        bytes: Vec<u8>,
        crc64: Option<String>,
    }
    #[derive(Default)]
    struct FakeS3 {
        objects: Mutex<Map<String, FakeS3Object>>,
    }
    let s3 = Arc::new(FakeS3::default());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}/mybucket", listener.local_addr().unwrap());
    let s3_bg = s3.clone();
    std::thread::spawn(move || {
        for socket in listener.incoming().flatten() {
            let mut socket = socket;
            let mut reader = BufReader::new(socket.try_clone().unwrap());
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                continue;
            }
            let mut words = line.split_whitespace();
            let method = words.next().unwrap_or_default().to_owned();
            let target = words.next().unwrap_or_default().to_owned();
            let mut length = 0usize;
            let mut meta_crc: Option<String> = None;
            loop {
                let mut header = String::new();
                reader.read_line(&mut header).unwrap();
                let trimmed = header.trim();
                if trimmed.is_empty() {
                    break;
                }
                let lower = trimmed.to_ascii_lowercase();
                if let Some(v) = lower.strip_prefix("content-length:") {
                    length = v.trim().parse().unwrap();
                } else if let Some(v) = lower.strip_prefix("x-amz-meta-crc64ecma:") {
                    meta_crc = Some(v.trim().to_owned());
                }
            }
            let mut body = vec![0u8; length];
            reader.read_exact(&mut body).unwrap();
            let key = target.split('?').next().unwrap().to_owned();
            let mut objs = s3_bg.objects.lock().unwrap();
            let (status, reply, size, crc_hdr) = match method.as_str() {
                "PUT" => {
                    objs.insert(
                        key,
                        FakeS3Object {
                            bytes: body,
                            crc64: meta_crc,
                        },
                    );
                    ("200 OK", Vec::new(), 0usize, String::new())
                }
                "DELETE" => {
                    objs.remove(&key);
                    ("204 No Content", Vec::new(), 0usize, String::new())
                }
                "HEAD" | "GET" => match objs.get(&key) {
                    None => ("404 Not Found", Vec::new(), 0usize, String::new()),
                    Some(obj) => {
                        let hdr = obj
                            .crc64
                            .as_ref()
                            .map(|c| format!("x-amz-meta-crc64ecma: {c}\r\n"))
                            .unwrap_or_default();
                        let payload = if method == "HEAD" {
                            Vec::new()
                        } else {
                            obj.bytes.clone()
                        };
                        ("200 OK", payload, obj.bytes.len(), hdr)
                    }
                },
                _ => ("400 Bad Request", Vec::new(), 0usize, String::new()),
            };
            let _ = write!(
                socket,
                "HTTP/1.1 {status}\r\nContent-Length: {size}\r\n{crc_hdr}Connection: close\r\n\r\n"
            );
            let _ = socket.write_all(&reply);
        }
    });

    let temp = tempfile::tempdir().unwrap();
    let credentials = temp.path().join("s3-creds.json");
    ml_exp_io::write_atomic(
            &credentials,
            br#"{"access_key_id":"AKIAEXAMPLE","access_key_secret":"wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY"}"#,
            true,
        )
        .unwrap();
    let mut store = Store::open(Settings {
        provider: ObjectProvider::S3,
        endpoint: "acc123.r2.cloudflarestorage.com".into(),
        bucket: "mybucket".into(),
        prefix: "ml-expd/".into(),
        credentials_file: credentials,
        region: Some("auto".into()),
        path_style: true,
    })
    .unwrap();

    // Check HTTPS presigned ticket before redirecting to localhost socket.
    let (archive, state) = asset();
    let https_ticket = store
        .data_upload_ticket("demo", "pai", &state.definition, 0)
        .unwrap();
    assert_eq!(https_ticket["headers"], serde_json::json!({}));
    let parsed = url::Url::parse(https_ticket["url"].as_str().unwrap()).unwrap();
    assert_eq!(
        ml_exp_core::multipart::classify_presigned_object_url(
            parsed.scheme(),
            parsed.port_or_known_default(),
            !parsed.username().is_empty() || parsed.password().is_some(),
            parsed.fragment().is_some(),
            parsed.host_str(),
            parsed.query(),
            Some(&https_ticket["headers"]),
        ),
        Some(ml_exp_core::multipart::ObjectTicketKind::S3SigV4)
    );

    // Redirect to local TCP fake S3 and verify put_data + HEAD CRC64 check + DELETE.
    store.redirect_for_tests(origin);
    let sha = format!("{:x}", Sha256::digest(&archive));
    let crc = store
        .put_data("demo", "pai", &state.definition, 0, &sha, &archive)
        .unwrap();
    assert_eq!(crc, ml_exp_core::checkpoints::archive::crc64(&archive));
    assert!(
        store
            .wrong_data_parts("demo", "pai", &state.definition, &Map::from([(0, crc)]))
            .unwrap()
            .is_empty()
    );
    store
        .delete_data("demo", "pai", &state.definition, 0)
        .unwrap();
    assert_eq!(
        store
            .data_part_head("demo", "pai", &state.definition, 0)
            .unwrap(),
        None
    );
}
