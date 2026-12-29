use super::*;

fn archive(dir: &Directory, relative: &str) -> (File, artifacts::ArchiveReceipt) {
    let source = tempfile::tempdir().unwrap();
    let root = Directory::open(source.path(), false).unwrap();
    let mut parent = root.clone();
    let mut parts = relative.split('/');
    let leaf = parts.next_back().unwrap();
    for part in parts {
        parent = parent.child(part.as_ref(), true).unwrap();
    }
    parent.publish_new(leaf.as_ref(), b"verified").unwrap();
    let mut file = File::create_new(dir.path().join("saved.tar")).unwrap();
    let (sha256, bytes, files, _) =
        ml_exp_io::artifacts::pack(&root, &mut file, &Default::default()).unwrap();
    let receipt = artifacts::ArchiveReceipt {
        project: "demo".into(),
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        object_key: format!("demo/train/attempt-001/{sha256}.tar"),
        sha256,
        bytes,
        files,
    };
    ml_exp_io::artifacts::verify(&mut file, &receipt).unwrap();
    (file, receipt)
}

#[cfg(target_os = "linux")]
#[test]
fn unpack_verified_member_beyond_absolute_path_limit_twice() {
    let temp = tempfile::tempdir().unwrap();
    let root = Directory::open(temp.path(), false).unwrap();
    let prefix = format!("{}/", "a".repeat(239)).repeat(17);
    let relative = format!("{prefix}metrics.json");
    assert!(relative.len() <= artifacts::MAX_PATH);
    assert!(temp.path().join(&relative).as_os_str().len() > 4096);
    let (mut file, _) = archive(&root, &relative);
    for _ in 0..2 {
        assert_eq!(
            unpack_tar_into_filtered(&mut file, &root, &[], "saved.tar").unwrap(),
            1
        );
        let mut parent = root.clone();
        for part in prefix.split_terminator('/') {
            parent = parent.child(part.as_ref(), false).unwrap();
        }
        assert_eq!(
            parent.read_regular("metrics.json".as_ref(), 16).unwrap(),
            b"verified"
        );
    }
}

#[test]
fn unpack_never_truncates_a_shared_output() {
    let temp = tempfile::tempdir().unwrap();
    let root = Directory::open(temp.path(), false).unwrap();
    let (mut file, _) = archive(&root, "result");
    let other = temp.path().join("other");
    std::fs::write(&other, b"unchanged").unwrap();
    std::fs::hard_link(&other, temp.path().join("result")).unwrap();
    let result = unpack_tar_into_filtered(&mut file, &root, &[], "saved.tar");
    #[cfg(unix)]
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("no acknowledgement sent")
    );
    #[cfg(windows)]
    assert_eq!(result.unwrap(), 1);
    assert_eq!(std::fs::read(other).unwrap(), b"unchanged");
}

const ACTION: &str = "action-0123456789abcdef";

fn published(receipt: artifacts::ArchiveReceipt) -> State {
    use artifacts::publication::{Bundle, CONTRACT};
    State::new(Bundle {
        contract: CONTRACT.into(),
        intent_sha256: format!("sha256:{}", "1".repeat(64)),
        config_sha256: format!("sha256:{}", "2".repeat(64)),
        archive: receipt,
        skipped: Default::default(),
    })
    .unwrap()
}

/// An object store whose connection breaks in the middle of its first answer.
struct Breaking {
    state: State,
    bytes: Vec<u8>,
    attempts: std::cell::Cell<usize>,
}

impl ArchiveTransport for Breaking {
    fn send_artifact(&self, plan: &Plan) -> Result<Value, Error> {
        if plan.path().ends_with("/download-ticket") {
            return Ok(json!({"part":0,"bytes":self.bytes.len(),"url":"ticket","headers":{}}));
        }
        let mut state = self.state.clone();
        if let Some(body) = plan.body() {
            let request: Value = serde_json::from_slice(body).unwrap();
            let proof = serde_json::from_value(request["proof"].clone()).unwrap();
            state = state
                .acknowledge(proof, "2026-01-01T00:00:00Z", false)
                .unwrap();
        }
        Ok(
            json!({"submission_id":ACTION,"download_available":true,"scheduler_mutation_performed":false,
            "state":state,"download":{"kind":"oss-parts","part_bytes":multipart::PART_BYTES,"part_count":1}}),
        )
    }

    fn download_artifact(&self, _: &DownloadPlan, _: &mut File) -> Result<(), Error> {
        panic!("unexpected download through the server")
    }

    fn download_object(&self, _: &str, _: u64, file: &mut File) -> Result<u64, Error> {
        use std::io::Write;
        self.attempts.set(self.attempts.get() + 1);
        if self.attempts.get() == 1 {
            file.write_all(&self.bytes[..self.bytes.len() / 2]).unwrap();
            return Err(Error::Transport);
        }
        file.write_all(&self.bytes).unwrap();
        Ok(0)
    }

    fn wait(&self, _: std::time::Duration) {}
}

#[test]
fn a_part_whose_connection_breaks_is_read_again_from_its_start() {
    let source = tempfile::tempdir().unwrap();
    let root = Directory::open(source.path(), false).unwrap();
    let (_, receipt) = archive(&root, "result");
    let store = Breaking {
        state: published(receipt),
        bytes: std::fs::read(source.path().join("saved.tar")).unwrap(),
        attempts: Default::default(),
    };
    let saved = source.path().join("again.tar");
    let health = json!({"capabilities":["native-artifacts.v1"]});
    download_verified(&store, ACTION, &saved, false, &health, None).unwrap();
    assert_eq!(std::fs::read(saved).unwrap(), store.bytes);
    assert_eq!(store.attempts.get(), 2);
}

struct Stream {
    state: State,
    bytes: Vec<u8>,
    downloads: std::cell::Cell<usize>,
    acknowledgements: std::cell::Cell<usize>,
    fault: &'static str,
}

impl ArchiveTransport for Stream {
    fn send_artifact(&self, plan: &Plan) -> Result<Value, Error> {
        let mut state = self.state.clone();
        if let Some(body) = plan.body() {
            assert_eq!(
                plan.path(),
                format!("/api/submissions/{ACTION}/acknowledge")
            );
            let count = self.acknowledgements.get() + 1;
            self.acknowledgements.set(count);
            let request: Value = serde_json::from_slice(body).unwrap();
            assert_eq!(request["release"], false);
            let proof = serde_json::from_value(request["proof"].clone()).unwrap();
            state = state
                .acknowledge(
                    proof,
                    "2026-01-01T00:00:00Z",
                    count == 1 && self.fault == "release",
                )
                .unwrap();
            if count == 1 {
                match self.fault {
                    "invalid" => return Ok(Value::Null),
                    "missing proof" => state = self.state.clone(),
                    "wrong proof" => {
                        state.acknowledgement.as_mut().unwrap().proof.archive_bytes += 1;
                        return Ok(json!({"submission_id":ACTION,"download_available":true,
                                "scheduler_mutation_performed":false,"state":state}));
                    }
                    "wrong bundle" => {
                        state.bundle.config_sha256 = format!("sha256:{}", "3".repeat(64))
                    }
                    "release" => {}
                    _ => panic!("unexpected acknowledgement"),
                }
            }
        } else {
            assert_eq!(plan.path(), format!("/api/submissions/{ACTION}/artifacts"));
        }
        Ok(
            json!({"submission_id":ACTION,"download_available":state.available().unwrap(),
                "scheduler_mutation_performed":false,"state":state}),
        )
    }

    fn download_artifact(&self, plan: &DownloadPlan, file: &mut File) -> Result<(), Error> {
        use std::io::Write;
        assert!(plan.path().ends_with(&self.state.bundle.archive.sha256));
        assert_eq!(plan.bytes(), self.bytes.len() as u64);
        self.downloads.set(self.downloads.get() + 1);
        if self.fault == "control timeout" {
            return Err(Error::Http(Box::new(
                ml_exp_core::diagnostic::HttpFailure::from_response(
                    503,
                    Some("ARTIFACT_CONTROL_TIMEOUT"),
                    None,
                    b"{}",
                    "",
                    0,
                ),
            )));
        }
        file.write_all(&self.bytes).unwrap();
        Ok(())
    }

    fn download_object(&self, _: &str, _: u64, _: &mut File) -> Result<u64, Error> {
        panic!("unexpected direct download")
    }
}

#[test]
fn control_timeout_never_acknowledges_or_publishes_the_archive() {
    let source = tempfile::tempdir().unwrap();
    let root = Directory::open(source.path(), false).unwrap();
    let (_file, receipt) = archive(&root, "result");
    let stream = Stream {
        state: published(receipt),
        bytes: std::fs::read(source.path().join("saved.tar")).unwrap(),
        downloads: Default::default(),
        acknowledgements: Default::default(),
        fault: "control timeout",
    };
    let output = tempfile::tempdir().unwrap();
    let target = output.path().join("results.tar");
    let health = json!({"capabilities":["native-artifacts.v1"]});
    let error = download_verified(&stream, ACTION, &target, true, &health, None).unwrap_err();
    assert!(matches!(error, Error::Http(failure)
        if failure.status == 503 && failure.error_code == "ARTIFACT_CONTROL_TIMEOUT"));
    assert_eq!(stream.downloads.get(), 1);
    assert_eq!(stream.acknowledgements.get(), 0);
    assert!(!target.exists());
}

#[test]
fn streamed_extraction_gates_ack_and_recovers_after_invalid_replies() {
    let source = tempfile::tempdir().unwrap();
    let root = Directory::open(source.path(), false).unwrap();
    let (file, receipt) = archive(&root, "result");
    drop(file);
    let state = published(receipt);
    let health = json!({"capabilities":["native-artifacts.v1"]});
    for fault in [
        "conflict",
        "invalid",
        "missing proof",
        "wrong proof",
        "wrong bundle",
        "release",
    ] {
        let stream = Stream {
            state: state.clone(),
            bytes: std::fs::read(source.path().join("saved.tar")).unwrap(),
            downloads: Default::default(),
            acknowledgements: Default::default(),
            fault,
        };
        let output = tempfile::tempdir().unwrap();
        let member = output.path().join("result");
        if fault == "conflict" {
            std::fs::create_dir(&member).unwrap();
        }
        #[cfg(unix)]
        let links = tempfile::tempdir().unwrap();
        #[cfg(unix)]
        let chosen = {
            let link = links.path().join("outputs");
            std::os::unix::fs::symlink(output.path(), &link).unwrap();
            link
        };
        #[cfg(not(unix))]
        let chosen = output.path().to_owned();
        let error = unpack_download(&stream, ACTION, &chosen, false, &health, &[]).unwrap_err();
        assert_eq!(stream.downloads.get(), 1);
        if fault == "conflict" {
            assert!(error.to_string().contains("no acknowledgement sent"));
            assert_eq!(stream.acknowledgements.get(), 0);
            continue;
        }
        assert_eq!(std::fs::read(member).unwrap(), b"verified");
        assert_eq!(stream.acknowledgements.get(), 1);
        assert_eq!(error.code(), "ARTIFACT_ACKNOWLEDGEMENT_UNCONFIRMED");
        let Error::ExtractedArchiveUnconfirmed {
            ref archive,
            ref source,
        } = error
        else {
            panic!("missing recovery information");
        };
        assert!(matches!(**source, Error::Response));
        assert!(error.to_string().contains(&Error::Response.to_string()));
        assert!(error.to_string().contains(archive));
        assert!(error.to_string().contains("--output"));
        assert!(archive.ends_with(".tar"));
        let saved = output.path().join(archive);
        assert_eq!(std::fs::read(&saved).unwrap(), stream.bytes);
        let retry = || download_verified(&stream, ACTION, &saved, false, &health, None);
        std::fs::write(&saved, b"changed").unwrap();
        assert!(retry().unwrap_err().to_string().contains("no ACK was sent"));
        assert_eq!(stream.acknowledgements.get(), 1);
        assert_eq!(std::fs::read(&saved).unwrap(), b"changed");
        std::fs::write(&saved, &stream.bytes).unwrap();
        assert_eq!(retry().unwrap()["reused_existing_archive"], true);
        assert_eq!(stream.acknowledgements.get(), 2);
        assert_eq!(stream.downloads.get(), 1);
    }
}

#[test]
fn lost_ack_identifies_reusable_tar_and_rejects_changed_bytes() {
    let temp = tempfile::tempdir().unwrap();
    let root = Directory::open(temp.path(), false).unwrap();
    let (mut file, receipt) = archive(&root, "result");
    unpack_tar_into_filtered(&mut file, &root, &[], "saved.tar").unwrap();
    drop(file);
    let err = extraction_error(
        Error::ArtifactAcknowledgementUnconfirmed(Box::new(Error::Transport)),
        "saved.tar",
    );
    assert_eq!(err.code(), "ARTIFACT_ACKNOWLEDGEMENT_UNCONFIRMED");
    assert!(err.to_string().contains("saved.tar"));
    let path = temp.path().join("saved.tar");
    verify_existing_archive(&path, &receipt).unwrap();
    std::fs::write(&path, b"changed").unwrap();
    assert!(verify_existing_archive(&path, &receipt).is_err());
}
