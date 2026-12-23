//! Synchronization and maintenance jobs.
use super::*;

impl CopyFixture {
    pub(super) fn new(kind: Kind, files: usize) -> Self {
        let f = Fixture::new(kind);
        let mut config: Value = serde_json::from_slice(&f.config).unwrap();
        match &f.provider.profile {
            Profile::Pai(_) => {
                config["backends"][0]["collector"] = json!(f.provider.profile);
            }
            Profile::Agent(_) => unreachable!("PAI fixture only"),
        }
        let config = serde_json::to_vec(&config).unwrap();
        let settings = Settings::from_slice(&config).unwrap();
        let definition = Definition {
            sha256: "e".repeat(64),
            archive_bytes: 1024 * 1024,
            files: (0..files)
                .map(|n| FileReceipt {
                    path: format!("dataset/tasks/sample-{n:05}.bin"),
                    bytes: 128,
                    sha256: "f".repeat(64),
                })
                .collect(),
        };
        let mut state = State::new(
            "demo".into(),
            settings.backends[0].target().unwrap(),
            definition.clone(),
        )
        .unwrap();
        state.parts.insert(
            0,
            PartRecord {
                bytes: definition.archive_bytes,
                sha256: "d".repeat(64),
            },
        );
        let asset = state.asset_id.clone();
        let saved = match kind {
            Kind::Pai => {
                json!({"state":state,"archive_verified":true,"image_recipe":null,"image_started":false,
                    "image":null,"copy_request_id":null,"copy_status":null,"diagnostic":null})
            }
        };
        let name = format!(
            "dataset-{}.json",
            canonical::digest(&json!(["demo", f.executor, asset])).unwrap()
        );
        private(
            &f.settings
                .registry_root
                .join("cloud-submissions/slots")
                .join(name),
            &saved,
        );
        Self {
            f,
            config,
            provider: Arc::new(CopyProvider {
                kind,
                world: Mutex::default(),
            }),
            kind,
            asset,
        }
    }
    pub(super) fn open(&self) -> Arc<Service> {
        Arc::new(
            Service::open_with_transport(
                self.f.settings.clone(),
                Settings::from_slice(&self.config).unwrap(),
                self.f.sources.clone(),
                None,
                Default::default(),
                self.provider.clone(),
            )
            .unwrap(),
        )
    }
    pub(super) fn sync_effects(&self) -> std::path::PathBuf {
        self.f
            .settings
            .registry_root
            .join("cloud-submissions/sync-effects")
    }
    pub(super) fn sync_entry_paths(&self) -> Vec<std::path::PathBuf> {
        fs::read_dir(self.sync_effects())
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| !path.file_name().unwrap().to_str().unwrap().starts_with('.'))
            .collect()
    }
    /// Every entry in the synchronous outbox, exactly as it is on disk.
    pub(super) fn sync_entries(&self) -> Vec<Value> {
        self.sync_entry_paths()
            .into_iter()
            .map(|path| serde_json::from_slice(&fs::read(path).unwrap()).unwrap())
            .collect()
    }
    /// While this is held the outbox refuses `prepare`, which leaves the state a crash
    /// leaves between the durable copy request and `Outbox::prepare`.
    pub(super) fn hold_sync_outbox(&self) -> FileLock {
        Directory::open(&self.sync_effects(), false)
            .unwrap()
            .lock(
                std::ffi::OsStr::new(".cloud-effects.lock"),
                LockOptions::default(),
            )
            .unwrap()
    }
    /// Put the one entry back to prepared, as if the service stopped before `started`.
    pub(super) fn rewind_sync_entry_to_prepared(&self) {
        let paths = self.sync_entry_paths();
        let [path] = paths.as_slice() else {
            panic!("expected one entry");
        };
        let mut entry: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        entry["started"] = json!(false);
        entry["handle"] = Value::Null;
        entry["observation"] = Value::Null;
        fs::write(path, serde_json::to_vec(&entry).unwrap()).unwrap();
        let mut world = self.provider.world();
        world.rows.clear();
        world.calls.clear();
    }
    /// The dataset record, exactly as it is on disk.
    pub(super) fn saved_dataset(&self) -> Value {
        let digest = canonical::digest(&json!(["demo", self.f.executor, self.asset])).unwrap();
        let path = self
            .f
            .settings
            .registry_root
            .join("cloud-submissions/slots")
            .join(format!("dataset-{digest}.json"));
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
    }
    pub(super) fn superseded_copy(&self, request: &str) -> Option<Value> {
        let digest =
            canonical::digest(&json!(["demo", self.f.executor, self.asset, request])).unwrap();
        fs::read(
            self.f
                .settings
                .registry_root
                .join("cloud-submissions/slots")
                .join(format!("superseded-copy-{digest}.json")),
        )
        .ok()
        .map(|bytes| serde_json::from_slice(&bytes).unwrap())
    }
    pub(super) fn assert_new_request_refused(&self, service: &Arc<Service>) {
        let creates = self.provider.creates();
        let entries = self.sync_entries().len();
        let error = self.publish(service, REQUEST_B).unwrap_err();
        assert_eq!(error.code, "DATA_COPY_IDENTITY_CONFLICT");
        assert_eq!(self.provider.creates(), creates);
        assert_eq!(self.sync_entries().len(), entries);
        assert!(self.superseded_copy(REQUEST_A).is_none());
    }
    pub(super) fn publish(&self, service: &Arc<Service>, request: &str) -> cloud::Result<Value> {
        let runtime = match self.kind {
            Kind::Pai => Some(self.f.runtime.runtime_id.as_str()),
        };
        service.publish_dataset("demo", self.f.executor, &self.asset, request, runtime)
    }
}

#[test]
fn a_sync_job_driven_twice_creates_once() {
    for kind in KINDS {
        let c = CopyFixture::new(kind, 3);
        let service = c.open();
        let first = c.publish(&service, REQUEST_A).unwrap();
        assert_eq!(first["copy_job"]["phase"], "OWNED");
        assert_eq!(c.provider.creates(), 1);
        assert_eq!(
            c.publish(&service, REQUEST_A).unwrap()["copy_job"]["slot"],
            first["copy_job"]["slot"]
        );
        drop(service);
        let service = c.open();
        c.publish(&service, REQUEST_A).unwrap();
        assert_eq!(c.provider.creates(), 1);
    }
}

pub(super) fn with_result_job(config: &[u8], limits: Value) -> Vec<u8> {
    let mut config: Value = serde_json::from_slice(config).unwrap();
    config["backends"][0]["result_job"] = limits;
    serde_json::to_vec(&config).unwrap()
}

#[test]
fn a_changed_result_job_limit_keeps_each_recorded_job_and_reaches_only_new_ones() {
    let mut c = CopyFixture::new(Kind::Pai, 1);
    c.config = with_result_job(&c.config, json!({"max_time_seconds":3600}));
    let service = c.open();
    let (action, _) = c.f.ready(&service, "train");
    assert_eq!(
        c.f.execute(&service, &action).unwrap()["status"],
        "VERIFIED"
    );
    assert_eq!(c.provider.creates(), 1);
    let sync = |service: &Service, request: &str| {
        service
            .synchronize(
                &action,
                &ml_exp_core::cloud::exchange::Sync {
                    request_id: request.into(),
                    confirmation: format!("SYNC {action}"),
                },
                T_RECONCILE,
                &AtomicBool::new(false),
            )
            .unwrap()["synchronization"]
            .clone()
    };
    let first = sync(&service, REQUEST_A);
    assert_eq!(first["max_time_seconds"], 3600);
    assert_eq!(first["resources"], json!({"gpus":0,"cpus":2,"memory_gb":4}));
    assert_eq!(c.provider.creates(), 2);

    // A daemon restarted with a higher limit still drives the job it recorded.
    c.config = with_result_job(
        &c.config,
        json!({"cpus":4,"memory_gb":8,"max_time_seconds":7200}),
    );
    drop(service);
    let service = c.open();
    assert_eq!(sync(&service, REQUEST_A)["max_time_seconds"], 3600);
    assert_eq!(
        service
            .sync_status(&action, REQUEST_A, T_RECONCILE)
            .unwrap()["synchronization"]["max_time_seconds"],
        3600
    );
    assert_eq!(c.provider.creates(), 2);

    // A new request and an explicit retry are new jobs, so they take the new limit.
    let second = sync(&service, REQUEST_B);
    assert_eq!(second["max_time_seconds"], 7200);
    assert_eq!(
        second["resources"],
        json!({"gpus":0,"cpus":4,"memory_gb":8})
    );
    assert_eq!(c.provider.creates(), 3);
    let job_id = |row: usize| c.provider.world().rows[row]["JobId"].clone();
    let failed = job_id(1).as_str().unwrap().to_owned();
    for row in [0, 1] {
        c.provider.world().rows[row]["Status"] = json!("Failed");
    }
    let retry = ml_exp_core::cloud::exchange::SyncRetry {
        expected_failed_job_id: failed.clone(),
        confirmation: format!("RETRY SYNC {action} {REQUEST_A} {failed}"),
    };
    let retried = |service: &Service| {
        service
            .retry_sync(
                &action,
                REQUEST_A,
                &retry,
                T_RECONCILE,
                &AtomicBool::new(false),
            )
            .unwrap()["synchronization"]
            .clone()
    };
    let child = retried(&service);
    assert_eq!(child["max_time_seconds"], 7200);
    assert_eq!(c.provider.creates(), 4);

    // Neither the failed original nor the retried child is orphaned by a later change.
    c.config = with_result_job(&c.config, json!({"max_time_seconds":10800}));
    drop(service);
    let service = c.open();
    assert_eq!(retried(&service)["max_time_seconds"], 7200);
    assert_eq!(sync(&service, REQUEST_A)["max_time_seconds"], 7200);
    assert_eq!(c.provider.creates(), 4);
    let recorded: Vec<u64> = c
        .sync_entries()
        .iter()
        .map(|entry| entry["job"]["max_time_seconds"].as_u64().unwrap())
        .collect();
    assert_eq!(
        recorded
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>(),
        std::collections::BTreeSet::from([3600, 7200])
    );
    assert_eq!(recorded.len(), 3);
}

#[test]
fn a_maintenance_job_takes_the_configured_limit_and_keeps_it_once_recorded() {
    let mut c = CopyFixture::new(Kind::Pai, 1);
    c.config = with_result_job(&c.config, json!({"max_time_seconds":3600}));
    let service = c.open();
    let (action, _) = c.f.ready(&service, "train");
    c.f.execute(&service, &action).unwrap();
    c.provider.world().rows[0]["Status"] = json!("Failed");
    let plan = service
        .maintenance_plan(
            &action,
            ml_exp_core::maintenance::Selection::Outputs,
            REQUEST_A.into(),
            T_RECONCILE,
        )
        .unwrap();
    service.maintenance_execute(&action, &plan).unwrap();
    assert_eq!(c.provider.creates(), 2);
    c.config = with_result_job(&c.config, json!({"max_time_seconds":7200}));
    drop(service);
    let service = c.open();
    service.maintenance_execute(&action, &plan).unwrap();
    assert_eq!(c.provider.creates(), 2);
    let entries = c.sync_entries();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0]["job"]["max_time_seconds"], 3600);
    assert_eq!(entries[0]["job"]["gpus"], 0);
}

/// Each plan is one job of its own, so removing outputs leaves state and a generation
/// removable. Driving a plan again observes its job and creates nothing.
#[test]
fn every_maintenance_plan_of_an_attempt_runs_as_its_own_job_once() {
    for kind in KINDS {
        let c = CopyFixture::new(kind, 1);
        let service = c.open();
        let (action, _) = c.f.ready(&service, "train");
        c.f.execute(&service, &action).unwrap();
        c.provider.set_state("FAILED");
        let plan = |selection, request: &str| {
            service
                .maintenance_plan(&action, selection, request.into(), T_RECONCILE)
                .unwrap()
        };
        let outputs = plan(ml_exp_core::maintenance::Selection::Outputs, REQUEST_A);
        let state = plan(ml_exp_core::maintenance::Selection::State, REQUEST_B);
        service.maintenance_execute(&action, &outputs).unwrap();
        assert_eq!(c.provider.creates(), 2);
        service.maintenance_execute(&action, &state).unwrap();
        assert_eq!(c.provider.creates(), 3);
        for repeated in [&outputs, &state] {
            service.maintenance_execute(&action, repeated).unwrap();
        }
        assert_eq!(c.provider.creates(), 3);
        let entries = c.sync_entries();
        assert_eq!(entries.len(), 2);
        assert_ne!(
            entries[0]["job"]["submission_token"],
            entries[1]["job"]["submission_token"]
        );
        for entry in &entries {
            assert_eq!(entry["job"]["project"], "demo");
            assert_eq!(entry["job"]["attempt_id"], "attempt-001");
            assert_eq!(entry["job"]["gpus"], 0);
            assert_ne!(entry["job"]["run_id"], "train");
        }
    }
}

#[test]
fn result_job_limits_default_and_refuse_what_the_collector_cannot_run() {
    let c = CopyFixture::new(Kind::Pai, 1);
    let load = |limits: Value| Settings::from_slice(&with_result_job(&c.config, limits));
    let default = Settings::from_slice(&c.config).unwrap();
    let limits = default.backends[0].result_job;
    assert_eq!(
        (limits.cpus, limits.memory_gb, limits.max_time_seconds),
        (2, 4, 21600)
    );
    let chosen = load(json!({"max_time_seconds":86400})).ok().unwrap();
    assert_eq!(chosen.backends[0].result_job.max_time_seconds, 86400);
    assert_eq!(chosen.backends[0].result_job.cpus, 2);
    for refused in [
        json!({"max_time_seconds":0}),
        json!({"max_time_seconds":86401}),
        json!({"cpus":0}),
        json!({"cpus":201}),
        json!({"memory_gb":1601}),
        json!({"unknown":1}),
    ] {
        assert!(load(refused.clone()).is_err(), "{refused}");
    }
}
