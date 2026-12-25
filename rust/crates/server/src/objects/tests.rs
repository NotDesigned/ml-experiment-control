use super::*;
use ml_exp_core::datasets::{Definition, State};
use ml_exp_core::{artifacts::FileReceipt, multipart::PartRecord};
use std::{
    collections::BTreeMap as Map,
    io::{BufRead, BufReader, Write},
    net::TcpListener,
    sync::{Arc, Mutex},
};

mod objects;

/// The object-store behaviour these requests rely on, over a real socket, so that
/// real reqwest parses each response. Real OSS checks signatures; this does not.
#[derive(Default)]
struct Oss {
    objects: Mutex<Map<String, Vec<u8>>>,
    requests: Mutex<Vec<String>>,
    /// What the next connections get instead of an answer: this status, or nothing.
    faults: Mutex<std::collections::VecDeque<Option<&'static str>>>,
}
fn serve(oss: Arc<Oss>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for socket in listener.incoming() {
            let mut socket = socket.unwrap();
            let fault = oss.faults.lock().unwrap().pop_front();
            if let Some(status) = fault {
                if let Some(status) = status {
                    let mut lines = BufReader::new(socket.try_clone().unwrap()).lines();
                    while lines.next().is_some_and(|line| !line.unwrap().is_empty()) {}
                    write!(
                        socket,
                        "HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    )
                    .unwrap();
                }
                continue;
            }
            let mut reader = BufReader::new(socket.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let mut words = line.split_whitespace();
            let method = words.next().unwrap_or_default().to_owned();
            let target = words.next().unwrap_or_default().to_owned();
            let mut length = 0;
            let mut forbid = false;
            loop {
                let mut header = String::new();
                reader.read_line(&mut header).unwrap();
                let lower = header.trim().to_lowercase();
                if lower.is_empty() {
                    break;
                }
                if let Some(value) = lower.strip_prefix("content-length: ") {
                    length = value.parse().unwrap();
                }
                forbid |= lower == "x-oss-forbid-overwrite: true";
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            let key = target.split('?').next().unwrap().to_owned();
            oss.requests.lock().unwrap().push(format!("{method} {key}"));
            let mut objects = oss.objects.lock().unwrap();
            // OSS reports its own CRC-64 of every stored object.
            let crc = match objects.get(&key) {
                Some(found) if matches!(method.as_str(), "HEAD" | "GET") => format!(
                    "x-oss-hash-crc64ecma: {}\r\n",
                    ml_exp_core::checkpoints::archive::crc64(found)
                ),
                _ => String::new(),
            };
            let (status, reply, size): (&str, Vec<u8>, usize) = match method.as_str() {
                "PUT" if forbid && objects.contains_key(&key) => ("409 Conflict", vec![], 0),
                "PUT" => {
                    objects.insert(key, body);
                    ("200 OK", vec![], 0)
                }
                "DELETE" => {
                    objects.remove(&key);
                    ("204 No Content", vec![], 0)
                }
                "HEAD" | "GET" => match objects.get(&key) {
                    None => ("404 Not Found", vec![], 0),
                    Some(found) if method == "HEAD" => ("200 OK", vec![], found.len()),
                    Some(found) => ("200 OK", found.clone(), found.len()),
                },
                _ => ("400 Bad Request", vec![], 0),
            };
            let _ = write!(
                socket,
                "HTTP/1.1 {status}\r\nContent-Length: {size}\r\n{crc}Connection: close\r\n\r\n"
            );
            let _ = socket.write_all(&reply);
        }
    });
    origin
}
fn store(oss: &Arc<Oss>) -> (tempfile::TempDir, Store) {
    let temp = tempfile::tempdir().unwrap();
    let credentials = temp.path().join("credentials");
    ml_exp_io::write_atomic(
        &credentials,
        br#"{"access_key_id":"id","access_key_secret":"secret"}"#,
        true,
    )
    .unwrap();
    let mut store = Store::open(Settings {
        provider: ObjectProvider::Oss,
        endpoint: "oss-cn-example.aliyuncs.com".into(),
        bucket: "bucket".into(),
        prefix: "users/alice/ml-expd/".into(),
        credentials_file: credentials,
        region: None,
        path_style: false,
    })
    .unwrap();
    store.redirect_for_tests(serve(oss.clone()));
    (temp, store)
}
/// A tar of one file, with its parts recorded as the client would report them.
fn asset() -> (Vec<u8>, State) {
    let mut tar = tar::Builder::new(Vec::new());
    let content = vec![7u8; 1024];
    let mut header = tar::Header::new_gnu();
    header.set_size(content.len() as u64);
    header.set_mode(0o600);
    header.set_cksum();
    tar.append_data(&mut header, "train.bin", content.as_slice())
        .unwrap();
    let archive = tar.into_inner().unwrap();
    let definition = Definition {
        sha256: format!("{:x}", Sha256::digest(&archive)),
        archive_bytes: archive.len() as u64,
        files: vec![FileReceipt {
            path: "train.bin".into(),
            sha256: format!("{:x}", Sha256::digest(&content)),
            bytes: content.len() as u64,
        }],
    };
    let target = ml_exp_core::slurm::helper::Target {
        backend_id: "pai".into(),
        profile_sha256: format!("sha256:{}", "3".repeat(64)),
        storage_scope: format!("sha256:{}", "4".repeat(64)),
    };
    let mut state = State::new("demo".into(), target, definition).unwrap();
    state.parts.insert(
        0,
        PartRecord {
            sha256: format!("{:x}", Sha256::digest(&archive)),
            bytes: archive.len() as u64,
        },
    );
    (archive, state)
}
fn key(state: &State) -> String {
    format!(
        "/users/alice/ml-expd/datasets/demo/pai/{}/parts/00000",
        state.definition.sha256
    )
}
#[test]
fn a_ticket_names_one_part_of_one_asset_for_a_short_time_and_cannot_overwrite() {
    let oss = Arc::new(Oss::default());
    let (_temp, store) = store(&oss);
    let (_, state) = asset();
    let ticket = store
        .data_upload_ticket("demo", "pai", &state.definition, 0)
        .unwrap();
    let url = url::Url::parse(ticket["url"].as_str().unwrap()).unwrap();
    assert_eq!(url.path(), key(&state));
    assert_eq!(ticket["bytes"], state.definition.archive_bytes);
    assert_eq!(ticket["headers"]["x-oss-forbid-overwrite"], "true");
    assert_eq!(ticket["expires_in_seconds"], 300);
    let query: Map<_, _> = url.query_pairs().into_owned().collect();
    let expires: i64 = query["Expires"].parse().unwrap();
    let now = time::OffsetDateTime::now_utc().unix_timestamp();
    assert!((now..=now + 300).contains(&expires));
    // The method, the key and the overwrite header are all inside the signature.
    let signature = |method: &str, name: &str, headers: &str| {
        let canonical =
            format!("{method}\n\n\n{expires}\n{headers}/bucket/users/alice/ml-expd/{name}");
        let mut mac = Hmac::<Sha1>::new_from_slice(b"secret").unwrap();
        mac.update(canonical.as_bytes());
        STANDARD.encode(mac.finalize().into_bytes())
    };
    let name = format!("datasets/demo/pai/{}/parts/00000", state.definition.sha256);
    let forbid = "x-oss-forbid-overwrite:true\n";
    assert_eq!(query["Signature"], signature("PUT", &name, forbid));
    assert_ne!(query["Signature"], signature("PUT", &name, ""));
    assert_ne!(query["Signature"], signature("GET", &name, ""));
    let other = format!("datasets/other/pai/{}/parts/00000", state.definition.sha256);
    assert_ne!(query["Signature"], signature("PUT", &other, forbid));
    // A part this asset does not have gets no ticket.
    assert!(
        store
            .data_upload_ticket("demo", "pai", &state.definition, 1)
            .is_err()
    );
}
#[test]
fn the_size_and_crc_of_a_part_are_read_from_a_real_head_without_its_bytes() {
    let oss = Arc::new(Oss::default());
    let (_temp, store) = store(&oss);
    let (archive, state) = asset();
    let head = || store.data_part_head("demo", "pai", &state.definition, 0);
    assert_eq!(head().unwrap(), None);
    oss.objects
        .lock()
        .unwrap()
        .insert(key(&state), archive.clone());
    let crc = ml_exp_core::checkpoints::archive::crc64(&archive);
    assert_eq!(head().unwrap(), Some((archive.len() as u64, crc)));
    store
        .delete_data("demo", "pai", &state.definition, 0)
        .unwrap();
    assert_eq!(head().unwrap(), None);
    assert!(no_get(&oss));
}
#[test]
fn a_head_that_fails_in_passing_is_sent_again_and_a_refusal_is_not() {
    let oss = Arc::new(Oss::default());
    let (_temp, store) = store(&oss);
    let (archive, state) = asset();
    let crc = ml_exp_core::checkpoints::archive::crc64(&archive);
    let bytes = archive.len() as u64;
    oss.objects.lock().unwrap().insert(key(&state), archive);
    let head = |faults: &[Option<&'static str>]| {
        *oss.faults.lock().unwrap() = faults.iter().copied().collect();
        let answer = store.data_part_head("demo", "pai", &state.definition, 0);
        (answer, oss.faults.lock().unwrap().len())
    };
    let (answer, left) = head(&[None, Some("503 Service Unavailable")]);
    assert_eq!((answer.unwrap(), left), (Some((bytes, crc)), 0));
    let (answer, left) = head(&[None; 4]);
    assert!(may_pass(&answer.unwrap_err()));
    assert_eq!(left, 1);
    let (answer, left) = head(&[Some("403 Forbidden"); 2]);
    assert!(!may_pass(&answer.unwrap_err()));
    assert_eq!(left, 1);
}
/// No object body was ever read through this host.
fn no_get(oss: &Oss) -> bool {
    !oss.requests
        .lock()
        .unwrap()
        .iter()
        .any(|r| r.starts_with("GET "))
}
#[test]
fn only_the_recorded_crc_verifies_a_part_and_a_wrong_part_is_named() {
    let oss = Arc::new(Oss::default());
    let (_temp, store) = store(&oss);
    let (archive, state) = asset();
    let crc = ml_exp_core::checkpoints::archive::crc64(&archive);
    let recorded = Map::from([(0u64, crc)]);
    let wrong = |crcs: &Map<u64, u64>| {
        store
            .wrong_data_parts("demo", "pai", &state.definition, crcs)
            .unwrap()
    };
    // Missing.
    assert_eq!(wrong(&recorded), [0]);
    // The right size with other bytes: the object store's CRC differs.
    let mut other = archive.clone();
    *other.last_mut().unwrap() ^= 1;
    oss.objects.lock().unwrap().insert(key(&state), other);
    assert_eq!(wrong(&recorded), [0]);
    // The exact bytes.
    oss.objects
        .lock()
        .unwrap()
        .insert(key(&state), archive.clone());
    assert!(wrong(&recorded).is_empty());
    // The exact bytes under another CRC, or no CRC at all: nothing binds them.
    assert_eq!(wrong(&Map::from([(0u64, crc ^ 1)])), [0]);
    assert_eq!(wrong(&Map::new()), [0]);
    assert!(no_get(&oss));
}
#[test]
fn a_result_archive_verifies_by_head_only() {
    let oss = Arc::new(Oss::default());
    let (_temp, store) = store(&oss);
    let (bytes, _) = asset();
    let receipt = ArchiveReceipt {
        project: "demo".into(),
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        object_key: format!("demo/train/attempt-001/{:x}.tar", Sha256::digest(&bytes)),
        sha256: format!("{:x}", Sha256::digest(&bytes)),
        bytes: bytes.len() as u64,
        files: vec![FileReceipt {
            path: "train.bin".into(),
            sha256: format!("{:x}", Sha256::digest(vec![7u8; 1024])),
            bytes: 1024,
        }],
    };
    let key = format!(
        "/users/alice/ml-expd/results/demo/train/attempt-001/{}/parts/00000",
        receipt.sha256
    );
    let crc = ml_exp_core::checkpoints::archive::crc64(&bytes);
    assert_eq!(store.wrong_archive_parts(&receipt, &[crc]).unwrap(), [0]);
    let mut other = bytes.clone();
    other[0] ^= 1;
    oss.objects.lock().unwrap().insert(key.clone(), other);
    assert_eq!(store.wrong_archive_parts(&receipt, &[crc]).unwrap(), [0]);
    oss.objects.lock().unwrap().insert(key.clone(), bytes);
    assert!(
        store
            .wrong_archive_parts(&receipt, &[crc])
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        store.wrong_archive_parts(&receipt, &[crc ^ 1]).unwrap(),
        [0]
    );
    // The wrong number of CRCs names every part.
    assert_eq!(store.wrong_archive_parts(&receipt, &[]).unwrap(), [0]);
    assert!(no_get(&oss));
    // The legacy read, for a worker that reports no CRC, reads the bytes.
    let _ = store.verify(&receipt);
    assert!(!no_get(&oss));
    // One member's bytes, read from where it lies, and nothing past the archive.
    let mut member = Vec::new();
    store
        .read_archive_range(&receipt, 512, 1024)
        .unwrap()
        .read_to_end(&mut member)
        .unwrap();
    assert_eq!(member, vec![7u8; 1024]);
    assert!(
        store
            .read_archive_range(&receipt, 512, receipt.bytes)
            .is_err()
    );
}
