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
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("weights.bin"), b"weights").unwrap();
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
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Case {
        Fresh,
        Corrupt,
        Matching,
        Different,
        #[cfg(unix)]
        Symlink,
    }
    for case in [
        Case::Fresh,
        Case::Corrupt,
        Case::Matching,
        Case::Different,
        #[cfg(unix)]
        Case::Symlink,
    ] {
        let corrupt = case == Case::Corrupt;
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("model.bin");
        let arriving = target.clone();
        let (mut body, state) = fixture();
        if corrupt {
            *body.last_mut().unwrap() = 42;
        }
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let expected = state.clone();
        let worker = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            assert!(
                read(&mut socket)
                    .0
                    .starts_with(&format!("get /api/submissions/{ACTION}/artifacts "))
            );
            reply(&mut socket, &expected);
            let (mut socket, _) = listener.accept().unwrap();
            assert!(read(&mut socket).0.starts_with(&format!(
                "get /api/submissions/{ACTION}/artifacts/{} ",
                expected.bundle.archive.sha256
            )));
            // The archive GET starts after the initial destination check.
            match case {
                Case::Fresh | Case::Corrupt => {}
                Case::Matching => std::fs::write(&arriving, b"weights").unwrap(),
                Case::Different => std::fs::write(&arriving, b"changed").unwrap(),
                #[cfg(unix)]
                Case::Symlink => {
                    let other = arriving.with_file_name("other.bin");
                    std::fs::write(&other, b"weights").unwrap();
                    std::os::unix::fs::symlink(other, &arriving).unwrap();
                }
            }
            write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: application/x-tar\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",body.len()).unwrap();
            socket.write_all(&body).unwrap();
            drop(socket);
            if case == Case::Fresh {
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
        let result = artifacts::download_file(&client, ACTION, "weights.bin", &target, &health());
        if corrupt {
            assert!(result.is_err());
            assert!(!target.exists());
            assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
        } else if case == Case::Fresh || case == Case::Matching {
            let result = result.unwrap();
            assert_eq!(result["local_file_verified"], true);
            assert_eq!(result["reused_existing_file"], case == Case::Matching);
            assert_eq!(result["acknowledgement_sent"], false);
            assert_skip_list(&result["archive_skipped"]);
            assert_eq!(std::fs::read(&target).unwrap(), b"weights");
            assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
            if case == Case::Fresh {
                assert_eq!(
                    artifacts::download_file(&client, ACTION, "weights.bin", &target, &health())
                        .unwrap()["reused_existing_file"],
                    true
                );
            }
        } else {
            assert!(matches!(
                result,
                Err(ml_exp_client::Error::Observation(
                    "destination changed; no file was overwritten"
                ))
            ));
            if case == Case::Different {
                assert_eq!(std::fs::read(&target).unwrap(), b"changed");
                assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
            }
            #[cfg(unix)]
            if case == Case::Symlink {
                assert_eq!(
                    std::fs::read_link(&target).unwrap(),
                    root.path().join("other.bin")
                );
                assert_eq!(std::fs::read(&target).unwrap(), b"weights");
                assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 2);
            }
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
