use super::*;
use crate::backends::slurm::tests::ModelAttempt;

const ONE: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

/// An object store that keeps a part only with the checksum 7.
struct Objects;
impl RuntimeBuilder for Objects {
    fn checkpoint_upload(&self, document: &Value) -> Result<CheckpointSync> {
        Ok(CheckpointSync::Upload {
            document: document.clone(),
            urls: vec!["https://objects.example/put".into()],
            headers: json!({}),
        })
    }
    fn verify_upload(&self, _: &Value, parts: &[u64]) -> Result<bool> {
        Ok(parts == [7])
    }
    fn checkpoint_urls(&self, document: &Value, receipt: &Receipt) -> Result<Vec<String>> {
        receipt.validate(document).unwrap();
        Ok(vec!["https://objects.example/get".into()])
    }
    fn slurm_runtime(&self, _: &str, _: &str, _: &str) -> Result<Runtime> {
        Err(Error::Missing)
    }
}

struct Fixture {
    attempt: ModelAttempt,
    archives: Vec<(Value, Receipt)>,
    context: Context,
}
impl Fixture {
    fn new() -> Self {
        let attempt = ModelAttempt::with_options(
            "exit 0",
            &json!({"checkpoint_glob":"work/*.pt","checkpoint_archive":"all",
                "state_retention":{"keep_latest":KEEP,"delay_seconds":DAY}}),
        );
        let service = attempt.reopen();
        let context = service.checkpoint_context(&attempt.prepared).unwrap();
        let ready = json!({"step":10,"files":[{"path":"work/step_10.pt","bytes":1,"sha256":ONE}]});
        let now = "2026-12-27T00:00:00Z";
        let document = Store::open(&service.settings.registry_root)
            .unwrap()
            .register(&context, &ready, now)
            .unwrap();
        let receipt = Receipt::new(&document, now, vec![1]).unwrap();
        Self {
            attempt,
            archives: vec![(document, receipt)],
            context,
        }
    }
    fn open(&self) -> Service {
        let mut service = self.attempt.reopen();
        service.runtime_builder = Some(std::sync::Arc::new(Objects));
        service
    }
    /// What `cover_state` says when the gateway finds `answer`, and how often it uploaded.
    fn look(&self, service: &Service, answer: &str, crc64: u64) -> (Result<Cover>, usize) {
        let mut uploads = 0;
        let look = service.cover_state(
            &self.attempt.prepared,
            &self.context,
            "work/*.pt",
            &self.archives,
            &mut |request| {
                Ok(match request {
                    CheckpointSync::StateFiles(question) => {
                        assert_eq!(question.archives, self.archives);
                        assert_eq!(question.state_root, self.context.state_root);
                        serde_json::from_str(answer).unwrap()
                    }
                    CheckpointSync::Upload { document, .. } => {
                        assert_eq!(document["status"], "REGISTERED");
                        uploads += 1;
                        SyncResult::Uploaded {
                            part_crc64: vec![crc64],
                            file_sha256: vec![ONE.into()],
                        }
                    }
                    _ => panic!("no removal before every file has a copy"),
                })
            },
        );
        (look, uploads)
    }
}
fn leftover() -> String {
    json!({"Ready":{"step":11,"files":[
        {"path":"work/eval/result.json","bytes":2,"sha256":ONE}]}})
    .to_string()
}

#[test]
fn a_leftover_is_copied_once_and_can_be_downloaded() {
    let f = Fixture::new();
    let service = f.open();
    let p = &f.attempt.prepared;
    // A copy that the store does not confirm is no copy.
    assert!(matches!(f.look(&service, &leftover(), 8), (Err(_), 1)));
    assert!(service.copied(p).unwrap().copy.is_none());

    let (look, uploads) = f.look(&service, &leftover(), 7);
    let (document, receipt) = look.unwrap().unwrap().pop().unwrap();
    assert_eq!((uploads, &document["step"]), (1, &json!(11)));
    receipt.validate(&document).unwrap();

    // After a restart the same file is not sent again.
    let service = f.open();
    let (look, uploads) = f.look(&service, &leftover(), 7);
    assert_eq!(look.unwrap().unwrap()[0].0, document);
    assert_eq!(uploads, 0);

    let view = service.retention_view(p, 1, 1).unwrap().unwrap();
    let id = view["state_files"]["checkpoint_id"].as_str().unwrap();
    assert_eq!(view["state_files"]["files"], document["files"]);
    let b = &p.binding;
    let read = |id: &str| service.run_checkpoints(&b.project, &b.run_id, Some(id));
    let found = read(id).unwrap();
    assert_eq!(found["downloads"][0]["path"], "work/eval/result.json");
    assert_eq!(
        found["downloads"][0]["urls"],
        json!(["https://objects.example/get"])
    );
    // The checkpoint list stays a list of checkpoints.
    let list = service
        .run_checkpoints(&b.project, &b.run_id, None)
        .unwrap();
    assert_eq!(list["checkpoints"].as_array().unwrap().len(), 1);
    let other = format!("checkpoint.{}", "0".repeat(64));
    assert!(matches!(read(&other), Err(Error::CheckpointMissing)));
}

#[test]
fn a_file_without_a_possible_copy_holds_the_state_until_it_is_gone() {
    let f = Fixture::new();
    let service = f.open();
    let p = &f.attempt.prepared;
    let held = |service: &Service| service.copied(p).unwrap().held;
    assert!(!held(&service));
    // Another worker may know a way, so what this one found holds only for this one.
    let looked = Copied {
        held: true,
        held_by: Some("sha256:old".into()),
        ..Copied::default()
    };
    assert!(looked.held_for(Some("sha256:old")));
    assert!(!looked.held_for(Some("sha256:new")) && !looked.held_for(None));
    let (look, uploads) = f.look(&service, "\"Protected\"", 7);
    assert_eq!(look.unwrap(), None);
    assert_eq!(uploads, 0);
    let service = f.open();
    assert!(held(&service));
    let view = service.retention_view(p, 1, 1).unwrap().unwrap();
    assert_eq!(view["state_files"], json!({"held":true}));
    let (look, _) = f.look(&service, "\"Idle\"", 7);
    assert_eq!(look.unwrap(), Some(Vec::new()));
    assert!(!held(&service));
}
