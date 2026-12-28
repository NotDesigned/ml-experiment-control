//! Real HTTP transfer failures retain the local archive and never imply an ACK.
use ml_exp_client::{Client, artifacts};
use ml_exp_core::artifacts::{
    ArchiveReceipt,
    publication::{Bundle, CONTRACT, SkipReason, Skipped, State},
};
use serde_json::{Value, json};
use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    time::Duration,
};
const ACTION: &str = "action-0123456789abcdef";
#[test]
fn acknowledgement_failure_keeps_verified_bytes_and_exposes_sanitized_server_diagnostic() {
    let (body, state) = fixture();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let worker = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        assert!(read(&mut socket).0.starts_with("get "));
        reply(&mut socket, &state);
        let (mut socket, _) = listener.accept().unwrap();
        assert!(
            read(&mut socket)
                .0
                .starts_with(&format!("post /api/submissions/{ACTION}/acknowledge "))
        );
        let body = br#"{"code":"CLOUD_RUN_BUSY","detail":"operation lock is held"}"#;
        write!(socket,"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nX-ML-Expd-Error-Code: CLOUD_RUN_BUSY\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",body.len()).unwrap();
        socket.write_all(body).unwrap();
        drop(socket);
        listener.set_nonblocking(true).unwrap();
        assert!(
            listener.accept().is_err(),
            "no automatic acknowledgement retry"
        );
    });
    let client = Client::new(&format!("http://{addr}"), "synthetic-token".into()).unwrap();
    let output = tempfile::tempdir().unwrap();
    let target = output.path().join("results.tar");
    std::fs::write(&target, &body).unwrap();
    let error = artifacts::download(&client, ACTION, &target, true, &health()).unwrap_err();
    assert!(error.to_string().contains("CLOUD_RUN_BUSY"));
    assert!(
        matches!(error, ml_exp_client::Error::ArtifactAcknowledgementUnconfirmed(cause)
        if matches!(*cause, ml_exp_client::Error::Http(ref value) if value.status == 503))
    );
    assert_eq!(std::fs::read(&target).unwrap(), body);
    worker.join().unwrap();
}
fn health() -> Value {
    json!({"capabilities":["native-artifacts.v1"]})
}
fn read(socket: &mut TcpStream) -> (String, Value) {
    socket.set_nonblocking(false).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut h = Vec::new();
    while !h.ends_with(b"\r\n\r\n") {
        let mut b = [0];
        socket.read_exact(&mut b).unwrap();
        h.push(b[0]);
        assert!(h.len() < 16384);
    }
    let h = String::from_utf8(h).unwrap().to_lowercase();
    assert!(h.contains("authorization: bearer synthetic-token"));
    let n = h
        .lines()
        .find_map(|l| l.strip_prefix("content-length: "))
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let mut b = vec![0; n];
    socket.read_exact(&mut b).unwrap();
    (
        h,
        if n > 0 {
            serde_json::from_slice(&b).unwrap()
        } else {
            Value::Null
        },
    )
}
fn reply(socket: &mut TcpStream, state: &State) {
    let b=serde_json::to_vec(&json!({"submission_id":ACTION,"state":state,"download_available":state.available().unwrap(),"scheduler_mutation_performed":false})).unwrap();
    write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",b.len()).unwrap();
    socket.write_all(&b).unwrap();
}
fn fixture() -> (Vec<u8>, State) {
    selected_fixture(false)
}
fn selected_fixture(with_sibling: bool) -> (Vec<u8>, State) {
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("weights.bin"), b"weights").unwrap();
    if with_sibling {
        std::fs::create_dir(root.path().join("nested")).unwrap();
        std::fs::write(root.path().join("nested/weights.bin"), b"other").unwrap();
    }
    let directory = ml_exp_io::directory::Directory::open(root.path(), false).unwrap();
    let mut file = tempfile::tempfile().unwrap();
    let (sha256, bytes, files, mut skipped) =
        ml_exp_io::artifacts::pack(&directory, &mut file, &Default::default()).unwrap();
    assert_eq!(skipped, Skipped::default());
    skipped.add(".venv/bin/python", SkipReason::SymbolicLink);
    skipped.unlisted = 2;
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(0)).unwrap();
    let mut body = Vec::new();
    file.read_to_end(&mut body).unwrap();
    let archive = ArchiveReceipt {
        project: "demo".into(),
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        object_key: format!("demo/train/attempt-001/{sha256}.tar"),
        sha256,
        bytes,
        files,
    };
    let state = State::new(Bundle {
        contract: CONTRACT.into(),
        intent_sha256: format!("sha256:{}", "1".repeat(64)),
        config_sha256: format!("sha256:{}", "2".repeat(64)),
        archive,
        skipped,
    })
    .unwrap();
    (body, state)
}
fn assert_skip_list(skipped: &Value) {
    assert_eq!(
        *skipped,
        json!({"paths":[{"path":".venv/bin/python","reason":"symbolic_link"}],"unlisted":2})
    );
}
#[test]
fn the_file_listing_shows_what_the_archive_left_out() {
    let (_, state) = fixture();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let expected = state.clone();
    let worker = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        read(&mut socket);
        reply(&mut socket, &expected);
    });
    let client = Client::new(&format!("http://{addr}"), "synthetic-token".into()).unwrap();
    let listed = artifacts::files(&client, ACTION, &health()).unwrap();
    assert_skip_list(&listed["skipped"]);
    worker.join().unwrap();
}
#[test]
fn selected_file_is_durable_only_after_whole_archive_verification_and_never_acks() {
    for ((corrupt, listing, missing_parent, member, contents), cuts) in [
        (false, None, false, "weights.bin", "weights"),
        (true, None, false, "weights.bin", "weights"),
        (false, Some(false), true, "weights.bin", "weights"),
        (false, Some(true), true, "weights.bin", "weights"),
        (false, Some(false), true, "nested/weights.bin", "other"),
        (false, Some(true), true, "nested/weights.bin", "other"),
        (false, Some(false), false, "weights.bin", "weights"),
        (false, Some(true), false, "weights.bin", "weights"),
        (false, Some(false), false, "nested/weights.bin", "other"),
        (false, Some(true), false, "nested/weights.bin", "other"),
    ]
    .into_iter()
    .map(|case| (case, 0))
    .chain([
        ((false, Some(false), false, "weights.bin", "weights"), 1),
        ((false, Some(true), false, "weights.bin", "weights"), 1),
        ((false, Some(false), false, "weights.bin", "weights"), 2),
    ]) {
        let (mut body, state) = selected_fixture(listing.is_some());
        if corrupt {
            *body.last_mut().unwrap() = 42;
        }
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let expected = state.clone();
        let worker = std::thread::spawn(move || {
            if let Some(force) = listing {
                if force {
                    let (mut socket, _) = listener.accept().unwrap();
                    let (headers, request) = read(&mut socket);
                    assert!(
                        headers.starts_with(&format!("post /api/submissions/{ACTION}/collect "))
                    );
                    assert_eq!(request, json!({}));
                    reply(&mut socket, &expected);
                }
                let (mut socket, _) = listener.accept().unwrap();
                assert!(
                    read(&mut socket)
                        .0
                        .starts_with(&format!("get /api/submissions/{ACTION}/artifacts "))
                );
                reply(&mut socket, &expected);
            }
            let (mut socket, _) = listener.accept().unwrap();
            assert!(
                read(&mut socket)
                    .0
                    .starts_with(&format!("get /api/submissions/{ACTION}/artifacts "))
            );
            reply(&mut socket, &expected);
            let archive = format!(
                "get /api/submissions/{ACTION}/artifacts/{} ",
                expected.bundle.archive.sha256
            );
            let send = |mut socket: TcpStream, bytes: &[u8]| {
                write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: application/x-tar\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",body.len()).unwrap();
                socket.write_all(bytes).unwrap();
            };
            let mut attempts = 0;
            if cuts > 0 {
                // End the first stream inside the top-level member. A following
                // metadata GET starts the independent nested pull, even on a
                // client that gave up immediately after the broken response.
                let mid = ml_exp_io::artifacts::result_member_offset(
                    &expected.bundle.archive.files,
                    "weights.bin",
                )
                .unwrap() as usize
                    + 512
                    + 3;
                assert_eq!(&body[mid - 3..mid], b"wei");
                loop {
                    let (mut socket, _) = listener.accept().unwrap();
                    let headers = read(&mut socket).0;
                    if headers.starts_with(&format!("get /api/submissions/{ACTION}/artifacts ")) {
                        reply(&mut socket, &expected);
                        break;
                    }
                    assert!(headers.starts_with(&archive));
                    attempts += 1;
                    assert!(attempts <= 2);
                    send(
                        socket,
                        if attempts <= cuts {
                            &body[..mid]
                        } else {
                            &body
                        },
                    );
                }
            }
            let (mut socket, _) = listener.accept().unwrap();
            assert!(read(&mut socket).0.starts_with(&archive));
            send(socket, &body);
            if cuts > 0 {
                assert_eq!(attempts, 2, "one retry of the same archive GET");
            }
            if !corrupt && cuts != 2 {
                let (mut socket, _) = listener.accept().unwrap();
                assert!(read(&mut socket).0.starts_with("get "));
                reply(&mut socket, &expected);
            }
            listener.set_nonblocking(true).unwrap();
            assert!(
                listener.accept().is_err(),
                "partial file download must never ACK or release"
            );
        });
        let client = Client::new(&format!("http://{addr}"), "synthetic-token".into()).unwrap();
        let root = tempfile::tempdir().unwrap();
        if let Some(force) = listing {
            let listed = artifacts::collect_files(&client, ACTION, &health(), force, None, true)
                .unwrap()
                .require_archive()
                .unwrap();
            assert_eq!(listed["files"], json!(state.bundle.archive.files));
            assert_eq!(listed["files"].as_array().unwrap().len(), 2);
        }
        let target = if missing_parent {
            let target = root.path().join("new/subdir/model.bin");
            assert!(!target.parent().unwrap().exists());
            target
        } else {
            root.path().join("model.bin")
        };
        let result = artifacts::download_file(&client, ACTION, member, &target, &health());
        if cuts > 0 {
            let sibling = root.path().join("sibling.bin");
            let nested = artifacts::download_file(
                &client,
                ACTION,
                "nested/weights.bin",
                &sibling,
                &health(),
            )
            .unwrap();
            assert_eq!(nested["acknowledgement_sent"], false);
            assert_eq!(std::fs::read(&sibling).unwrap(), b"other");
            if cuts == 2 {
                assert!(matches!(result, Err(ml_exp_client::Error::Transport)));
                assert!(!target.exists());
                assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
                worker.join().unwrap();
                continue;
            }
        }
        if corrupt {
            assert!(result.is_err());
            assert!(matches!(
                result,
                Err(ml_exp_client::Error::Observation(message))
                    if message.contains("archive proof") && message.contains("no acknowledgement")
            ));
            assert!(!target.exists());
            assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
        } else {
            let result = result.unwrap();
            assert_eq!(result["acknowledgement_sent"], false);
            assert_skip_list(&result["archive_skipped"]);
            let record = state
                .bundle
                .archive
                .files
                .iter()
                .find(|f| f.path == member)
                .unwrap();
            assert_eq!(result["file"], json!(record));
            assert_eq!(result["local_file_verified"], true);
            assert_eq!(result["reused_existing_file"], false);
            assert_eq!(result["scheduler_mutation_performed"], false);
            assert_eq!(std::fs::read(&target).unwrap(), contents.as_bytes());
            let repeated =
                artifacts::download_file(&client, ACTION, member, &target, &health()).unwrap();
            assert_eq!(repeated["reused_existing_file"], true);
            assert_eq!(repeated["acknowledgement_sent"], false);
        }
        worker.join().unwrap();
    }
}
#[test]
fn a_selected_file_replaces_the_local_one_only_once_it_is_complete() {
    let (body, published) = fixture();
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(&body).unwrap();
    let proof = ml_exp_io::artifacts::verify(&mut file, &published.bundle.archive).unwrap();
    let released = published
        .acknowledge(proof, "2026-10-29T00:00:00Z", true)
        .unwrap();
    for (state, local, requests, saved) in [
        // After a release the local copy may be the last one.
        (&released, "weights", 2, Some("weights")),
        (&released, "older", 2, None),
        (&published, "older", 3, Some("weights")),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (served, body) = (state.clone(), body.clone());
        let worker = std::thread::spawn(move || {
            for _ in 0..requests {
                let (mut socket, _) = listener.accept().unwrap();
                let archive = format!("get /api/submissions/{ACTION}/artifacts/");
                if read(&mut socket).0.starts_with(&archive) {
                    write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: application/x-tar\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",body.len()).unwrap();
                    socket.write_all(&body).unwrap();
                } else {
                    reply(&mut socket, &served);
                }
            }
        });
        let client = Client::new(&format!("http://{addr}"), "synthetic-token".into()).unwrap();
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("weights.bin");
        std::fs::write(&target, local).unwrap();
        let globs = ["weights.bin".to_owned()];
        let result = artifacts::download_and_extract_filtered(
            &client,
            ACTION,
            root.path(),
            &globs,
            &health(),
        );
        assert_eq!(result.is_ok(), saved.is_some(), "{result:?}");
        let left = std::fs::read_to_string(&target).unwrap();
        assert_eq!(left, saved.unwrap_or(local));
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
        worker.join().unwrap();
    }
}
#[test]
fn streamed_download_verifies_then_acknowledges_once_and_reuses_saved_bytes_after_lost_ack() {
    let (body, state) = fixture();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let expected = state.clone();
    let worker = std::thread::spawn(move || {
        for pass in 0..2 {
            let (mut socket, _) = listener.accept().unwrap();
            let (h, _) = read(&mut socket);
            assert!(h.starts_with(&format!("get /api/submissions/{ACTION}/artifacts ")));
            reply(&mut socket, &expected);
            if pass == 0 {
                let (mut socket, _) = listener.accept().unwrap();
                let (h, _) = read(&mut socket);
                assert!(h.starts_with(&format!(
                    "get /api/submissions/{ACTION}/artifacts/{} ",
                    expected.bundle.archive.sha256
                )));
                write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: application/x-tar\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",body.len()).unwrap();
                socket.write_all(&body).unwrap();
            }
            let (mut socket, _) = listener.accept().unwrap();
            let (h, b) = read(&mut socket);
            assert!(h.starts_with(&format!("post /api/submissions/{ACTION}/acknowledge ")));
            let proof = serde_json::from_value(b["proof"].clone()).unwrap();
            assert_eq!(b["release"], true);
            let after = expected
                .acknowledge(proof, "2026-10-29T00:00:00Z", true)
                .unwrap();
            if pass == 1 {
                reply(&mut socket, &after);
            }
        }
    });
    let client = Client::new(&format!("http://{addr}"), "synthetic-token".into()).unwrap();
    let output = tempfile::tempdir().unwrap();
    let target = output.path().join("results.tar");
    assert!(artifacts::download(&client, ACTION, &target, true, &health()).is_err());
    assert!(target.is_file());
    let result = artifacts::download(&client, ACTION, &target, true, &health()).unwrap();
    assert_eq!(result["reused_existing_archive"], true);
    assert_eq!(result["local_archive_verified"], true);
    assert_skip_list(&result["skipped"]);
    worker.join().unwrap();
}
#[test]
fn corrupt_or_truncated_downloads_send_no_ack_and_leave_no_final_file() {
    for mode in ["corrupt", "truncated"] {
        let (mut body, state) = fixture();
        if mode == "corrupt" {
            body[600] ^= 42;
        }
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let worker = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            read(&mut socket);
            reply(&mut socket, &state);
            let (mut socket, _) = listener.accept().unwrap();
            read(&mut socket);
            write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: application/x-tar\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",body.len()).unwrap();
            socket
                .write_all(if mode == "truncated" {
                    &body[..body.len() / 2]
                } else {
                    &body
                })
                .unwrap();
            drop(socket);
            listener.set_nonblocking(true).unwrap();
            std::thread::sleep(Duration::from_millis(50));
            assert!(listener.accept().is_err());
        });
        let client = Client::new(&format!("http://{addr}"), "synthetic-token".into()).unwrap();
        let output = tempfile::tempdir().unwrap();
        let target = output.path().join("results.tar");
        assert!(artifacts::download(&client, ACTION, &target, true, &health()).is_err());
        assert!(!target.exists());
        worker.join().unwrap();
    }
}
