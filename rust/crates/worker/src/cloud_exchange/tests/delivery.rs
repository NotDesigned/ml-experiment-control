//! What reaches the server when files change, cannot be registered or wait at the end.
use super::*;
use crate::{
    checkpoint_scanner::{RegisterRequest, Scanner, UNREGISTERED, enqueue_async, scan_final},
    cloud_checkpoints::register_rest_over,
};
use ml_exp_core::checkpoints::{FileRecord, REGISTER_QUEUE_DIRECTORY};

/// A finished Attempt whose training ran this shell command, and its frozen context.
fn finished(temp: &Path, glob: Option<&str>, command: &str) -> Package {
    let package = watched(temp, glob, command);
    crate::cloud::prepare(&package, &BTreeMap::new()).unwrap();
    let ended = managed::run(&package.config, &AtomicBool::new(false)).unwrap();
    assert!(ended.succeeded());
    package
}
fn watched(temp: &Path, glob: Option<&str>, command: &str) -> Package {
    let root = temp.join("runs");
    let work = temp.join("code");
    std::fs::create_dir(&root).unwrap();
    std::fs::create_dir(&work).unwrap();
    let mut package = launch::compile(Input {
        root: root.to_str().unwrap(),
        project: "demo",
        run: "train",
        attempt: "attempt-001",
        workdir: work.to_str().unwrap(),
        argv: &["/bin/sh".into(), "-c".into(), command.into()],
        timeout_seconds: 10,
        worker_sha256: &format!("sha256:{}", "a".repeat(64)),
        storage: storage(temp, &root),
        channel: channel(),
    })
    .unwrap();
    package.checkpoint_glob = glob.map(Into::into);
    package.checkpoint_context = Some(ml_exp_core::checkpoints::Context {
        project: "demo".into(),
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        source_id: format!("source.{}", "c".repeat(64)),
        image_id: format!("sha256:{}", "d".repeat(64)),
        storage_scope: format!("sha256:{}", "e".repeat(64)),
        state_root: state_dir(&package).to_str().unwrap().into(),
    });
    package
}
fn state_dir(package: &Package) -> std::path::PathBuf {
    package.config.attempt_root.join("state")
}
/// A file as an earlier process registered it.
fn registered(path: &str, text: &str) -> FileRecord {
    FileRecord {
        path: path.into(),
        bytes: text.len() as u64,
        sha256: ml_exp_core::slurm::helper::sha256_bytes(text.as_bytes())[7..].to_owned(),
    }
}
/// A server that takes every packet.
#[derive(Default)]
struct Kept(Mutex<Vec<Packet>>);
impl Kept {
    fn last(&self) -> Packet {
        self.0.lock().unwrap().last().unwrap().clone()
    }
    fn steps(&self) -> Vec<u64> {
        let sent = self.0.lock().unwrap();
        sent.iter()
            .filter_map(|packet| packet.checkpoint.as_ref()?["step"].as_u64())
            .collect()
    }
}
impl Transport for Kept {
    fn send(&self, _: &exchange::Channel, packet: &Packet) -> Result<Ack> {
        self.0.lock().unwrap().push(packet.clone());
        Ack::for_packet(packet).map_err(|_| Error::Binding)
    }
}
#[test]
fn a_rewritten_metrics_file_does_not_hold_back_the_end_of_the_run() {
    let temp = tempfile::tempdir().unwrap();
    // More than one page, so the first packet stops in the middle of the file.
    let package = finished(
        temp.path(),
        None,
        r#"head -c 200000 /dev/zero | tr '\0' '\n' > "$ML_EXP_METRICS_FILE""#,
    );
    let server = Kept::default();
    assert!(!once(&package, &server).unwrap());
    let first = server.last();
    std::fs::write(package.config.output_path().join("metrics.jsonl"), b"{}\n").unwrap();
    assert!(once(&package, &server).unwrap());
    let last = server.last();
    assert_eq!(last.evidence.worker.phase, Phase::Finished);
    assert!(last.evidence.worker.receipt.is_some());
    assert_eq!(last.evidence.metrics.problem, Some(Problem::Changed));
    // The server takes it after the first one: what it has of the metrics stays.
    assert!(last.history.is_none());
    last.evidence.follows(&first.evidence).unwrap();
    let sha256 = first.sha256().unwrap();
    let cursor = first.history.as_ref().map(|page| &page.next);
    last.follows(1, Some(sha256.as_str()), cursor, false)
        .unwrap();
}
#[test]
fn a_file_that_grows_meanwhile_does_not_hold_back_a_packet() {
    let temp = tempfile::tempdir().unwrap();
    let package = finished(temp.path(), None, "true");
    let mut state = State {
        package_sha256: crate::cloud::package_sha(&package).unwrap(),
        ..State::default()
    };
    let stop = AtomicBool::new(false);
    let built: Vec<bool> = std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut file = std::fs::File::create(state_dir(&package).join("cache.bin")).unwrap();
            while !stop.load(Ordering::Relaxed) {
                std::io::Write::write_all(&mut file, b"x").unwrap();
            }
        });
        let built = (0..5)
            .map(|_| packet(&package, &mut state).is_ok())
            .collect();
        stop.store(true, Ordering::Relaxed);
        built
    });
    assert_eq!(built, [true; 5]);
}
/// The server then keeps `state/`, which holds the only copy.
#[test]
fn weights_that_cannot_be_registered_are_reported_while_they_are_there() {
    for (glob, directory, files) in [
        ("checkpoints/step_*.pt", "checkpoints", "step_7.pt"),
        ("work/step_*", "work/step_7", ".metadata __0_0.distcp"),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let command = format!(
            r#"mkdir -p "$STATE_DIR/{directory}" && cd "$STATE_DIR/{directory}" && for file in {files}; do printf weights > "$file"; done"#
        );
        let package = finished(temp.path(), Some(glob), &command);
        let mut scanner = Scanner::new(Duration::ZERO);
        assert!(!scan_final(&package, &mut scanner), "{glob}");
        let server = Kept::default();
        assert!(once(&package, &server).unwrap());
        let sent = server.last();
        assert_eq!(sent.checkpoint, None, "{glob}");
        assert_eq!(
            sent.checkpoint_error.as_deref(),
            Some("CHECKPOINT_VERIFICATION_FAILED"),
            "{glob}"
        );
        std::fs::remove_dir_all(state_dir(&package).join(directory)).unwrap();
        assert!(!scan_final(&package, &mut scanner), "{glob}");
        assert!(once(&package, &server).unwrap());
        assert_eq!(server.last().checkpoint_error, None, "{glob}");
    }
}
/// An upload beside training can outlast the time between two saves.
#[test]
fn every_checkpoint_that_waits_at_the_end_is_registered() {
    let temp = tempfile::tempdir().unwrap();
    let package = watched(
        temp.path(),
        Some("work/step_*.pt"),
        r#"for n in 10 20 30; do printf "weights $n" > "$STATE_DIR/work/step_$n.pt"; done"#,
    );
    crate::cloud::prepare(&package, &BTreeMap::new()).unwrap();
    // The state of an earlier Attempt, which registered this file itself.
    let work = state_dir(&package).join("work");
    std::fs::create_dir(&work).unwrap();
    let inherited = std::fs::File::create(work.join("step_5.pt")).unwrap();
    std::io::Write::write_all(&mut &inherited, b"weights 5").unwrap();
    inherited
        .set_modified(std::time::SystemTime::now() - Duration::from_secs(3600))
        .unwrap();
    managed::run(&package.config, &AtomicBool::new(false)).unwrap();

    let never = AtomicBool::new(false);
    let server = Kept::default();
    let mut scanner = Scanner::new(Duration::ZERO);
    assert!(scan_final(&package, &mut scanner));
    assert!(once(&package, &server).unwrap());
    // The end of the Run says that weights are left, so nothing purges them yet.
    assert!(server.last().checkpoint_error.is_some());
    assert!(
        register_rest_over(
            &package,
            &mut scanner,
            &server,
            || Err(Error::Uncertain),
            &never
        )
        .unwrap()
    );
    assert_eq!(server.steps(), [30, 20, 10]);
    assert_eq!(server.last().checkpoint_error, None);

    // A sync did not see the training. It asks what is registered.
    let server = Kept::default();
    let mut scanner = Scanner::after_restart(false);
    assert!(scan_final(&package, &mut scanner));
    let known = || {
        let files = [20, 30].map(|n| registered(&format!("work/step_{n}.pt"), "weights"));
        Ok((Vec::from(files), 30))
    };
    assert!(register_rest_over(&package, &mut scanner, &server, known, &never).unwrap());
    assert_eq!(server.steps(), [30, 10]);
    assert_eq!(server.last().checkpoint_error, None);
}
/// Its path says nothing about which save it is.
#[test]
fn a_sync_registers_a_file_without_a_step_that_was_written_again() {
    let temp = tempfile::tempdir().unwrap();
    let package = finished(
        temp.path(),
        Some("work/last.pt"),
        r#"mkdir "$STATE_DIR/work" && printf 'save 3' > "$STATE_DIR/work/last.pt""#,
    );
    let never = AtomicBool::new(false);
    let saves = |count: usize| {
        let names = ["save 1", "save 2", "save 3"];
        let files = names[..count].iter().map(|n| registered("work/last.pt", n));
        (files.collect::<Vec<_>>(), count as u64)
    };
    for (known, steps) in [(3, vec![]), (2, vec![3_u64])] {
        let server = Kept::default();
        let mut scanner = Scanner::after_restart(false);
        // Nobody can tell yet, so the server keeps the state meanwhile.
        assert!(!scan_final(&package, &mut scanner));
        assert!(state_dir(&package).join(UNREGISTERED).exists());
        let listed = || Ok(saves(known));
        assert!(register_rest_over(&package, &mut scanner, &server, listed, &never).unwrap());
        assert_eq!(server.steps(), steps);
        assert_eq!(server.last().checkpoint_error, None);
        assert!(!state_dir(&package).join(UNREGISTERED).exists());
    }
}
/// The job ended before the scan beside training reached them.
#[test]
fn every_queued_request_is_registered_after_training_and_by_a_sync() {
    let temp = tempfile::tempdir().unwrap();
    let package = finished(
        temp.path(),
        None,
        r#"mkdir "$STATE_DIR/work" && cd "$STATE_DIR/work" && echo 200 > step_200.pt && echo 300 > step_300.pt"#,
    );
    let state = state_dir(&package);
    let never = AtomicBool::new(false);
    for mut scanner in [
        Scanner::new(Duration::ZERO),
        Scanner::after_restart(false),
        Scanner::after_restart(true),
    ] {
        for step in [200, 300] {
            let request = RegisterRequest {
                step,
                paths: vec![format!("work/step_{step}.pt")],
                include_companions: false,
            };
            enqueue_async(&state, &request).unwrap();
        }
        let server = Kept::default();
        assert!(scan_final(&package, &mut scanner));
        assert!(state.join(UNREGISTERED).exists());
        let listed = || Ok((vec![registered("work/step_100.pt", "weights")], 100));
        assert!(register_rest_over(&package, &mut scanner, &server, listed, &never).unwrap());
        assert_eq!(server.steps(), [200, 300]);
        assert!(!state.join(UNREGISTERED).exists());
        let queue = std::fs::read_dir(state.join(REGISTER_QUEUE_DIRECTORY)).unwrap();
        assert_eq!(queue.count(), 0);
    }
}
/// The scan beside training may write another marker only then.
#[test]
fn a_ready_marker_is_sent_once_the_server_took_a_packet_with_it() {
    let temp = tempfile::tempdir().unwrap();
    let package = finished(
        temp.path(),
        Some("work/step_*.pt"),
        r#"mkdir "$STATE_DIR/work" && printf weights > "$STATE_DIR/work/step_1.pt""#,
    );
    let server = Kept::default();
    assert!(once(&package, &server).unwrap());
    assert_eq!(marker(&package), Marker::Sent);
    assert!(scan_final(&package, &mut Scanner::new(Duration::ZERO)));
    assert_eq!(marker(&package), Marker::Unsent);
    std::fs::write(state_dir(&package).join("work/step_1.pt"), b"others!").unwrap();
    assert!(once(&package, &server).unwrap());
    assert_eq!(marker(&package), Marker::Failed);
}
/// After a rollback the worker of 0.45.41 goes on with this file, and it refuses a field
/// that it does not know.
#[test]
fn the_exchange_state_keeps_the_fields_of_the_last_release() {
    let temp = tempfile::tempdir().unwrap();
    let package = finished(
        temp.path(),
        Some("work/step_*.pt"),
        r#"mkdir "$STATE_DIR/work" && printf weights > "$STATE_DIR/work/step_1.pt""#,
    );
    assert!(scan_final(&package, &mut Scanner::new(Duration::ZERO)));
    assert!(once(&package, &Kept::default()).unwrap());
    assert_eq!(marker(&package), Marker::Sent);
    let saved = std::fs::read(package.config.attempt_root.join(STATE)).unwrap();
    let saved: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&saved).unwrap();
    assert_eq!(
        saved.keys().collect::<Vec<_>>(),
        [
            "package_sha256",
            "sequence",
            "packet_sha256",
            "cursor",
            "complete",
            "pending",
            "verified_ready_sha256"
        ]
    );
}
/// Answers one request per entry and returns what each one carried. An answer is its status
/// and whether the server says that it takes gzip.
fn answers(
    listener: std::net::TcpListener,
    ack: Vec<u8>,
    answers: &[(&str, bool)],
) -> Vec<(bool, Vec<u8>)> {
    use std::io::{BufRead, BufReader};
    let mut seen = Vec::new();
    for (status, gzip) in answers {
        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream);
        let (mut length, mut packed) = (0, false);
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let line = line.trim().to_ascii_lowercase();
            if line.is_empty() {
                break;
            }
            if let Some(value) = line.strip_prefix("content-length: ") {
                length = value.parse().unwrap();
            }
            packed |= line == "content-encoding: gzip";
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).unwrap();
        seen.push((packed, body));
        let coding = if *gzip {
            "accept-encoding: gzip\r\n"
        } else {
            ""
        };
        let head = format!(
            "HTTP/1.1 {status}\r\n{coding}connection: close\r\ncontent-length: {}\r\n\r\n",
            ack.len()
        );
        let mut stream = reader.into_inner();
        stream.write_all(head.as_bytes()).unwrap();
        stream.write_all(&ack).unwrap();
    }
    seen
}
#[test]
fn a_packet_is_compressed_only_for_a_server_that_said_it_takes_that() {
    let temp = tempfile::tempdir().unwrap();
    let package = finished(temp.path(), None, "seq 1 20000");
    let mut state = State {
        package_sha256: crate::cloud::package_sha(&package).unwrap(),
        ..State::default()
    };
    let packet = packet(&package, &mut state).unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let channel = exchange::Channel {
        url: format!("http://{}/", listener.local_addr().unwrap()),
        token: "b".repeat(64),
    };
    let ack = serde_json::to_vec(&Ack::for_packet(&packet).unwrap()).unwrap();
    // The third answer is the one of an older server after a rollback.
    let script = [
        ("200 OK", true),
        ("200 OK", true),
        ("422 Unprocessable", false),
        ("200 OK", false),
        ("200 OK", false),
    ];
    let server = std::thread::spawn(move || answers(listener, ack, &script));
    let transport = Https::new().unwrap();
    let sent: Vec<_> = (0..script.len())
        .map(|_| transport.send(&channel, &packet).is_ok())
        .collect();
    assert_eq!(sent, [true, true, false, true, true]);
    let plain = serde_json::to_vec(&packet).unwrap();
    let seen = server.join().unwrap();
    let packed: Vec<_> = seen.iter().map(|(packed, _)| *packed).collect();
    assert_eq!(packed, [false, true, true, false, false]);
    for (packed, body) in seen {
        if packed {
            assert!(
                body.len() < plain.len() / 2,
                "{} {}",
                body.len(),
                plain.len()
            );
            let mut text = Vec::new();
            flate2::read::GzDecoder::new(&body[..])
                .read_to_end(&mut text)
                .unwrap();
            assert_eq!(text, plain);
        } else {
            assert_eq!(body, plain);
        }
    }
}
