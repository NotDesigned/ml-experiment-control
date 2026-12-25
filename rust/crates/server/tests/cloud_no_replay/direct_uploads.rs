//! Direct uploads verified by the object store.
use super::*;

impl DirectUpload {
    pub(super) fn new(kind: Kind) -> Self {
        use sha2::Digest;
        let f = Fixture::new(kind);
        let credentials = f.temp.path().join("oss-credentials");
        private(
            &credentials,
            &json!({"access_key_id":"id","access_key_secret":"secret"}),
        );
        let mut config: Value = serde_json::from_slice(&f.config).unwrap();
        config["artifacts"] = json!({"endpoint":"oss-cn-example.aliyuncs.com","bucket":"bucket",
            "prefix":"users/alice/ml-expd/","credentials_file":credentials});
        let oss = Arc::new(FakeOss::default());
        let mut service = Service::open_with_transport(
            f.settings.clone(),
            Settings::from_slice(&serde_json::to_vec(&config).unwrap()).unwrap(),
            f.sources.clone(),
            None,
            Default::default(),
            f.provider.clone(),
        )
        .unwrap();
        service.redirect_objects_for_tests(oss.start());
        let content = vec![7u8; 1024];
        let mut tar = tar::Builder::new(Vec::new());
        let mut header = tar::Header::new_gnu();
        header.set_size(content.len() as u64);
        header.set_mode(0o600);
        header.set_cksum();
        tar.append_data(&mut header, "train.bin", content.as_slice())
            .unwrap();
        let archive = tar.into_inner().unwrap();
        let sha = format!("{:x}", sha2::Sha256::digest(&archive));
        let definition = Definition {
            sha256: sha.clone(),
            archive_bytes: archive.len() as u64,
            files: vec![FileReceipt {
                path: "train.bin".into(),
                sha256: format!("{:x}", sha2::Sha256::digest(&content)),
                bytes: content.len() as u64,
            }],
        };
        let crc = ml_exp_core::checkpoints::archive::crc64(&archive);
        let upload = Self {
            f,
            oss,
            service,
            archive,
            definition: definition.clone(),
            sha,
            crc,
        };
        upload
            .transfer(ml_exp_core::datasets::Command::Begin { definition })
            .unwrap();
        upload
    }
    /// Point the service at an address where nothing listens.
    fn disconnect(&mut self) {
        let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", closed.local_addr().unwrap());
        drop(closed);
        self.service.redirect_objects_for_tests(origin);
    }
    pub(super) fn asset(&self) -> String {
        self.definition.asset_id()
    }
    pub(super) fn transfer(&self, command: ml_exp_core::datasets::Command) -> cloud::Result<Value> {
        self.service
            .dataset_transfer("demo", self.f.executor, command, &[])
    }
    pub(super) fn ticket(&self) -> Value {
        self.service
            .dataset_upload_ticket("demo", self.f.executor, &self.asset(), 0, &self.sha)
            .unwrap()
    }
    /// The way the client sends a part: the ticket's URL and header, no credential.
    pub(super) fn put(&self, bytes: &[u8]) -> u16 {
        let ticket = self.ticket();
        reqwest::blocking::Client::new()
            .put(ticket["url"].as_str().unwrap())
            .header("x-oss-forbid-overwrite", "true")
            .body(bytes.to_vec())
            .send()
            .unwrap()
            .status()
            .as_u16()
    }
    pub(super) fn uploaded(&self) -> cloud::Result<Value> {
        self.uploaded_with(self.crc)
    }
    /// What the client says about the part: its SHA256 and CRC-64.
    pub(super) fn uploaded_with(&self, crc: u64) -> cloud::Result<Value> {
        self.service.dataset_part_uploaded(
            "demo",
            self.f.executor,
            &self.asset(),
            0,
            &self.sha,
            crc,
        )
    }
    pub(super) fn complete(&self) -> cloud::Result<Value> {
        self.transfer(ml_exp_core::datasets::Command::Complete {
            asset_id: self.asset(),
        })
    }
    pub(super) fn view(&self) -> Value {
        self.service
            .dataset_state("demo", self.f.executor, &self.asset())
            .unwrap()
    }
    pub(super) fn slot(&self) -> std::path::PathBuf {
        let digest = canonical::digest(&json!(["demo", self.f.executor, self.asset()])).unwrap();
        self.f
            .settings
            .registry_root
            .join("cloud-submissions/slots")
            .join(format!("dataset-{digest}.json"))
    }
    pub(super) fn saved(&self) -> Value {
        serde_json::from_slice(&fs::read(self.slot()).unwrap()).unwrap()
    }
    pub(super) fn save(&self, value: &Value) {
        // Replaced, as the service replaces a slot; mode 0600 as it keeps one.
        ml_exp_io::write_atomic(&self.slot(), &serde_json::to_vec(value).unwrap(), false).unwrap();
    }
    pub(super) fn saved_crcs(&self) -> Value {
        self.saved()["part_crc64"].clone()
    }
}

#[test]
fn a_ticket_needs_the_exact_project_asset_and_part() {
    for kind in KINDS {
        let c = DirectUpload::new(kind);
        let executor = c.f.executor;
        let asset = c.asset();
        let ticket = c.ticket();
        let url = ticket["url"].as_str().unwrap();
        assert!(url.contains(&format!("/datasets/demo/{executor}/{}/parts/00000?", c.sha)));
        assert_eq!(ticket["bytes"], c.archive.len() as u64);
        let ask = |project: &str, executor: &str, asset: &str, part: u64, sha: &str| {
            c.service
                .dataset_upload_ticket(project, executor, asset, part, sha)
                .is_err()
        };
        assert!(ask("other", executor, &asset, 0, &c.sha), "another Project");
        assert!(ask("demo", "other", &asset, 0, &c.sha), "another executor");
        let never_begun = format!("asset.{}", "9".repeat(64));
        assert!(ask("demo", executor, &never_begun, 0, &c.sha), "no Begin");
        assert!(ask("demo", executor, &asset, 1, &c.sha), "beyond the asset");
        assert!(ask("demo", executor, &asset, 0, "not-a-hash"), "no hash");
        assert_eq!(c.put(&c.archive), 200);
        c.uploaded().unwrap();
        let other = "8".repeat(64);
        assert!(ask("demo", executor, &asset, 0, &other), "another claim");
        let record = c
            .service
            .dataset_part_uploaded("demo", executor, &asset, 0, &other, c.crc);
        assert!(record.is_err(), "a record cannot change");
        assert!(c.uploaded_with(c.crc ^ 1).is_err(), "nor its CRC");
    }
}

#[test]
fn an_upload_completes_by_head_alone_and_a_reader_gets_each_parts_crc() {
    for kind in KINDS {
        let c = DirectUpload::new(kind);
        assert_eq!(c.put(&c.archive), 200);
        c.uploaded().unwrap();
        let view = c.complete().unwrap();
        assert_eq!(view["archive_verified"], true);
        assert!(
            view.get("part_crc64").is_none(),
            "the client's view is unchanged"
        );
        assert_eq!(
            c.oss.gets(),
            0,
            "no byte of the archive passed through the server"
        );
        assert_eq!(c.saved_crcs(), json!({"0": c.crc}));
        let ticket = c
            .service
            .dataset_download("demo", c.f.executor, &c.asset(), 0)
            .unwrap();
        assert_eq!(ticket["crc64"], c.crc);
        // A repeat changes nothing and asks nothing.
        let heads = c.oss.methods.lock().unwrap().len();
        assert_eq!(c.complete().unwrap()["archive_verified"], true);
        assert_eq!(c.oss.methods.lock().unwrap().len(), heads);
    }
}

#[test]
fn a_part_whose_crc_differs_is_refused_when_recorded_and_the_repeat_can_replace_it() {
    for kind in KINDS {
        let c = DirectUpload::new(kind);
        let mut wrong = c.archive.clone();
        *wrong.last_mut().unwrap() ^= 1;
        assert_eq!(c.put(&wrong), 200);
        // The right size, other bytes: the object store's CRC is not the client's.
        assert_eq!(c.uploaded().unwrap_err().code, "DATASET_PART_REJECTED");
        assert_eq!(c.view()["parts"].as_object().unwrap().len(), 0);
        assert!(c.oss.objects.lock().unwrap().is_empty());
        // The right bytes, with a client that reports another CRC for them.
        assert_eq!(c.put(&c.archive), 200);
        assert_eq!(
            c.uploaded_with(c.crc ^ 1).unwrap_err().code,
            "DATASET_PART_REJECTED"
        );
        assert!(c.oss.objects.lock().unwrap().is_empty());
        assert_eq!(c.put(&c.archive), 200);
        c.uploaded().unwrap();
        assert_eq!(c.complete().unwrap()["archive_verified"], true);
        assert_eq!(c.oss.gets(), 0);
    }
}

#[test]
fn complete_heads_every_part_again_and_refuses_one_missing_or_changed() {
    for kind in KINDS {
        for missing in [false, true] {
            let c = DirectUpload::new(kind);
            assert_eq!(c.put(&c.archive), 200);
            let recorded = c.uploaded().unwrap();
            assert_eq!(recorded["parts"].as_object().unwrap().len(), 1);
            assert_eq!(recorded["archive_verified"], false);
            if missing {
                c.oss.objects.lock().unwrap().clear();
            } else {
                c.oss.tamper();
            }
            let refused = c.complete().unwrap_err();
            assert_eq!(refused.code, "DATASET_PART_REJECTED");
            assert_eq!(
                error::Error::from(refused).code,
                "DATASET_PART_REJECTED",
                "the code reaches the client"
            );
            let view = c.view();
            assert_eq!(view["archive_verified"], false);
            assert!(view["ready"].is_null());
            assert_eq!(view["parts"].as_object().unwrap().len(), 0);
            assert!(c.saved_crcs().is_null(), "its CRC went with its record");
            assert!(c.oss.objects.lock().unwrap().is_empty());
            // Nothing that reads an asset can get a ticket for it.
            assert!(
                c.service
                    .dataset_download("demo", c.f.executor, &c.asset(), 0)
                    .is_err()
            );
            // The same upload again.
            assert_eq!(c.put(&c.archive), 200);
            c.uploaded().unwrap();
            assert_eq!(c.complete().unwrap()["archive_verified"], true);
            // Accepted now: no more tickets, and no later observation can remove the part.
            assert!(
                c.service
                    .dataset_upload_ticket("demo", c.f.executor, &c.asset(), 0, &c.sha)
                    .is_err()
            );
            assert_eq!(c.uploaded().unwrap()["archive_verified"], true);
            assert_eq!(c.oss.objects.lock().unwrap().len(), 1);
            assert_eq!(c.oss.gets(), 0);
        }
    }
}

/// A part recorded before CRCs were kept has nothing that binds its stored bytes to
/// its record, so `complete` sends it round again rather than read it.
#[test]
fn a_part_recorded_without_a_crc_is_sent_again_and_a_verified_asset_stays_verified() {
    for kind in KINDS {
        let c = DirectUpload::new(kind);
        assert_eq!(c.put(&c.archive), 200);
        c.uploaded().unwrap();
        let mut saved = c.saved();
        saved.as_object_mut().unwrap().remove("part_crc64");
        c.save(&saved);
        assert_eq!(c.complete().unwrap_err().code, "DATASET_PART_REJECTED");
        assert_eq!(c.view()["parts"].as_object().unwrap().len(), 0);
        assert_eq!(c.put(&c.archive), 200);
        c.uploaded().unwrap();
        assert_eq!(c.complete().unwrap()["archive_verified"], true);
        // An asset verified by an older server, with no CRCs, is still verified and
        // readable; its tickets name no CRC.
        let mut saved = c.saved();
        saved.as_object_mut().unwrap().remove("part_crc64");
        c.save(&saved);
        assert_eq!(c.view()["archive_verified"], true);
        let ticket = c
            .service
            .dataset_download("demo", c.f.executor, &c.asset(), 0)
            .unwrap();
        assert!(ticket.get("crc64").is_none());
        // A CRC for a part with no record is a contradiction.
        let mut saved = c.saved();
        saved["part_crc64"] = json!({"0": c.crc, "1": 1});
        c.save(&saved);
        assert!(
            c.service
                .dataset_state("demo", c.f.executor, &c.asset())
                .is_err()
        );
        assert_eq!(c.oss.gets(), 0);
    }
}

/// A check that began before a part was removed may have seen the right object, and
/// the part may have been replaced since. The record is the same either way, so only
/// the count of removals tells them apart.
#[test]
fn a_check_from_before_a_removal_accepts_nothing() {
    for kind in KINDS {
        let c = DirectUpload::new(kind);
        assert_eq!(c.put(&c.archive), 200);
        let recorded = c.uploaded().unwrap();
        let mut state = recorded.clone();
        for field in [
            "archive_verified",
            "materialization",
            "data_image",
            "copy_job",
            "new_request_allowed",
            "diagnostic",
            "import_source",
            "runtime_id",
        ] {
            state.as_object_mut().unwrap().remove(field);
        }
        let state: State = serde_json::from_value(state).unwrap();
        c.oss.tamper();
        assert_eq!(c.complete().unwrap_err().code, "DATASET_PART_REJECTED");
        assert_eq!(c.put(&c.archive), 200);
        assert_eq!(c.uploaded().unwrap()["parts"], recorded["parts"]);
        assert!(
            c.service
                .dataset_archive_verified("demo", c.f.executor, &c.asset(), &state, 0)
                .is_err()
        );
        assert_eq!(c.view()["archive_verified"], false);
        assert_eq!(c.complete().unwrap()["archive_verified"], true);
    }
}

#[test]
fn a_part_is_not_recorded_unless_it_exists_at_its_exact_size() {
    for kind in KINDS {
        let c = DirectUpload::new(kind);
        assert_eq!(c.uploaded().unwrap_err().code, "DATASET_PART_NOT_STORED");
        assert_eq!(c.view()["parts"].as_object().unwrap().len(), 0);
        assert_eq!(c.put(&c.archive[..10]), 200);
        assert_eq!(c.uploaded().unwrap_err().code, "DATASET_PART_REJECTED");
        assert_eq!(c.view()["parts"].as_object().unwrap().len(), 0);
        assert!(c.oss.objects.lock().unwrap().is_empty());
        // A lost reply: the object is there, and the repeat is told so and still records.
        assert_eq!(c.put(&c.archive), 200);
        assert_eq!(c.put(&c.archive), 409);
        c.uploaded().unwrap();
        c.uploaded().unwrap();
        assert_eq!(c.complete().unwrap()["archive_verified"], true);
    }
}

#[test]
fn through_the_server_recovers_from_a_wrong_object_no_record_accepted() {
    for kind in KINDS {
        let c = DirectUpload::new(kind);
        let mut wrong = c.archive.clone();
        wrong[0] ^= 1;
        assert_eq!(c.put(&wrong), 200);
        let value = c
            .service
            .dataset_transfer(
                "demo",
                c.f.executor,
                ml_exp_core::datasets::Command::Part {
                    asset_id: c.asset(),
                    number: 0,
                    sha256: c.sha.clone(),
                    bytes: c.archive.len() as u64,
                },
                &c.archive,
            )
            .unwrap();
        assert_eq!(value["parts"].as_object().unwrap().len(), 1);
        assert_eq!(c.saved_crcs(), json!({"0": c.crc}));
        assert_eq!(c.complete().unwrap()["archive_verified"], true);
        // The server had the bytes: it checked the stored copy by HEAD, not by a read.
        assert_eq!(c.oss.gets(), 0);
    }
}

#[test]
fn a_store_that_does_not_answer_refuses_nothing() {
    let mut c = DirectUpload::new(Kind::Pai);
    let origin = c.oss.start();
    let unanswered = |result: cloud::Result<Value>| {
        let shown = error::Error::from(result.unwrap_err());
        assert_eq!(
            (shown.status, shown.code),
            (503, "OBJECT_STORE_UNAVAILABLE")
        );
    };
    assert_eq!(c.put(&c.archive), 200);
    c.disconnect();
    unanswered(c.uploaded());
    c.service.redirect_objects_for_tests(origin.clone());
    c.uploaded().unwrap();
    c.disconnect();
    unanswered(c.complete());
    c.service.redirect_objects_for_tests(origin);
    assert_eq!(c.complete().unwrap()["archive_verified"], true);
}
