//! The observer reads and never creates.
use super::*;

/// The pointer is the last write of a renewal. Rewinding it and refusing new files
/// in the slot directory stops a repeat exactly there, because every earlier record
/// already matches and writes nothing. CI runs this as an ordinary user: root ignores
/// the directory mode, so under root the first `unwrap_err` panics instead of passing.
#[test]
fn a_renewal_whose_pointer_write_fails_is_uncertain_and_a_repeat_finishes_it() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let service = f.open();
        let (old, _) = f.ready(&service, "train");
        let slots = f.settings.registry_root.join("cloud-submissions/slots");
        let pointer = slots.join(format!(
            "{}.json",
            native::attempt_slot("demo", "train", "attempt-001").unwrap()
        ));
        let before = fs::read(&pointer).unwrap();
        let transition = f.transition();
        let renewed = service
            .renew(&old, renewal(&old), expired_gate(&transition))
            .unwrap();
        let new = renewed["submission_id"].as_str().unwrap().to_owned();
        assert_ne!(new, old);

        fs::write(&pointer, &before).unwrap();
        let writable = fs::metadata(&slots).unwrap().permissions();
        fs::set_permissions(&slots, fs::Permissions::from_mode(0o500)).unwrap();
        let failed = service
            .renew(&old, renewal(&old), expired_gate(&transition))
            .unwrap_err();
        fs::set_permissions(&slots, writable).unwrap();
        assert!(failed.uncertain);
        assert_eq!(failed.code, "CLOUD_RENEWAL_UNCERTAIN");
        let public = error::Error::from(failed);
        assert_eq!(public.status, 500);
        assert_eq!(public.code, "CLOUD_OPERATION_UNCERTAIN");
        assert_eq!(fs::read(&pointer).unwrap(), before);
        assert_eq!(
            service.for_run("demo", "train", T_GATE_EXPIRED).unwrap()["submission_id"],
            old.as_str()
        );

        let repeated = service
            .renew(&old, renewal(&old), expired_gate(&transition))
            .unwrap();
        assert_eq!(repeated["submission_id"], new.as_str());
        assert_eq!(repeated["status"], "PREPARED");
        assert_eq!(
            service.for_run("demo", "train", T_GATE_EXPIRED).unwrap()["submission_id"],
            new.as_str()
        );
        assert!(f.provider.calls().is_empty());
    }
}

/// The real cloud observer, one second per step, with the default 10 s interval.
pub(super) struct Observer<P: Polled> {
    pub(super) polled: P,
    pub(super) cycle: Cycle,
}

impl<P: Polled> Observer<P> {
    pub(super) fn walk(&mut self, seconds: Range<u64>) {
        let clock = Cell::new(0);
        for second in seconds {
            clock.set(second);
            self.cycle
                .step(&self.polled, &|| clock.get(), &AtomicBool::new(false));
        }
    }
}

pub(super) fn observer(service: Arc<Service>) -> Observer<impl Polled> {
    Observer {
        polled: service.observer_polling(),
        cycle: Cycle::new(ml_exp_core::polling::Policy {
            enabled: true,
            ..Default::default()
        }),
    }
}

#[test]
fn an_observed_job_costs_one_provider_read_per_cycle() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let service = Arc::new(f.open());
        let (action, _) = f.ready(&service, "train");
        assert_eq!(f.execute(&service, &action).unwrap()["status"], "VERIFIED");
        let (calls, reads) = (f.provider.calls().len(), f.provider.reads());
        let mut observer = observer(service.clone());
        // Scheduler at 0, then Worker at 1 and History at 2 with no provider call.
        observer.walk(0..3);
        assert_eq!(f.provider.reads(), reads + 1);
        observer.walk(3..12);
        assert_eq!(f.provider.reads(), reads + 1);
        observer.walk(12..15);
        assert_eq!(f.provider.reads(), reads + 2);
        observer.walk(15..24);
        assert_eq!(f.provider.reads(), reads + 2);
        observer.walk(24..27);
        assert_eq!(f.provider.reads(), reads + 3);
        assert_eq!(f.provider.calls().len(), calls + 3);
        assert_eq!(f.provider.creates(), 1);
    }
}

#[test]
fn a_provider_outage_is_read_at_the_same_rate_and_never_creates() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let service = Arc::new(f.open());
        let (action, _) = f.ready(&service, "train");
        f.execute(&service, &action).unwrap();
        let reads = f.provider.reads();
        f.provider.world().down = true;
        let mut observer = observer(service.clone());
        // The outbox keeps a failed read as a diagnostic, so it counts as a sample.
        observer.walk(0..27);
        assert_eq!(f.provider.reads(), reads + 3);
        let view = f.get(&service, &action);
        assert_eq!(
            view["cloud_observation"]["diagnostic"]["code"],
            "PROVIDER_DOWN"
        );
        assert_eq!(f.provider.creates(), 1);
    }
}

/// The outbox refuses this read after the provider call, so each one costs a GET. The
/// phases with no work must not reset the failure count between them.
#[test]
fn a_read_refused_after_the_provider_call_backs_off_to_the_cap() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let service = Arc::new(f.open());
        let (action, _) = f.ready(&service, "train");
        f.execute(&service, &action).unwrap();
        service
            .refresh(&action, T_RECONCILE, &AtomicBool::new(false))
            .unwrap();
        // RUNNING does not allow STARTING.
        match kind {
            Kind::Pai => f.provider.world().row["Status"] = json!("EnvPreparing"),
        }
        assert!(
            service
                .refresh(&action, T_RECONCILE, &AtomicBool::new(false))
                .is_err()
        );
        let reads = f.provider.reads();
        // Reads at 0, 22, 64, 146, 308, 610, 912 and 1214, then 300 s apart.
        observer(service.clone()).walk(0..1300);
        assert_eq!(f.provider.reads(), reads + 8);
        assert_eq!(f.provider.creates(), 1);
    }
}

#[test]
fn a_job_that_vanishes_under_the_observer_is_never_created_again() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let service = Arc::new(f.open());
        let (action, _) = f.ready(&service, "train");
        f.execute(&service, &action).unwrap();
        let reads = f.provider.reads();
        f.provider.world().exists = false;
        observer(service.clone()).walk(0..120);
        assert!(f.provider.reads() > reads);
        assert_eq!(f.provider.creates(), 1);
    }
}

#[test]
fn an_action_awaiting_reconcile_is_not_sampled_at_all() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        f.provider.world().lose_create_reply = true;
        let service = Arc::new(f.open());
        let (action, _) = f.ready(&service, "train");
        let view = f.execute(&service, &action).unwrap();
        assert_eq!(view["status"], "RECONCILE_REQUIRED");
        let calls = f.provider.calls().len();
        observer(service.clone()).walk(0..120);
        assert_eq!(f.provider.calls().len(), calls);
        assert_eq!(f.provider.creates(), 1);
    }
}

/// A crash leaves a slot without its Action, and a newer release may have written one that
/// this release cannot read. That is no reason to leave every other job alone.
#[test]
fn a_broken_slot_leaves_all_other_jobs_watched() {
    for unreadable in [false, true] {
        let f = Fixture::new(Kind::Pai);
        let service = f.open();
        let (broken, _) = f.ready(&service, "broken");
        let (action, _) = f.ready(&service, "train");
        f.execute(&service, &action).unwrap();
        let registry = &f.settings.registry_root;
        if unreadable {
            let slot = native::attempt_slot("demo", "broken", "attempt-001").unwrap();
            let slots = registry.join("cloud-submissions/slots");
            fs::write(slots.join(format!("{slot}.json")), b"{\"later\":1}").unwrap();
        } else {
            fs::remove_dir_all(registry.join("actions").join(broken)).unwrap();
        }
        let reads = f.provider.reads();
        observer(Arc::new(f.open())).walk(0..3);
        assert_eq!(f.provider.reads(), reads + 1, "unreadable: {unreadable}");
    }
}

#[test]
fn a_terminal_job_leaves_the_observer_at_the_next_discovery() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let service = Arc::new(f.open());
        let (action, _) = f.ready(&service, "train");
        f.execute(&service, &action).unwrap();
        let reads = f.provider.reads();
        f.provider.world().terminal = true;
        let mut observer = observer(service.clone());
        observer.walk(0..30);
        assert_eq!(f.provider.reads(), reads + 3);
        observer.walk(30..120);
        assert_eq!(f.provider.reads(), reads + 3);
        assert_eq!(f.provider.creates(), 1);
    }
}

/// A retry's Action is prepared in its own `<slot>.attempt-002.json`. The observer
/// refreshes it like a first Attempt, with one read per cycle and never a create,
/// and drops it once it is terminal.
#[test]
fn a_retried_attempt_is_observed_with_reads_only() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let service = Arc::new(f.open());
        let flag = AtomicBool::new(false);
        let (first, _) = f.ready(&service, "train");
        f.execute(&service, &first).unwrap();
        f.provider.world().terminal = true;
        let retried = service
            .retry(&first, retry_request("train"), T_RECONCILE, &flag)
            .unwrap();
        assert_eq!(retried["next_action"], "PREPARE_NEW_ACTION");
        let prepared = f.prepare(&service, "train");
        let action = prepared["submission_id"].as_str().unwrap().to_owned();
        assert_ne!(action, first);
        let execution = f.saved("train", "attempt-002");
        assert_eq!(execution.job.attempt_id, "attempt-002");
        f.provider.bind(&execution.job);
        f.provider.world().terminal = false;
        assert_eq!(f.execute(&service, &action).unwrap()["status"], "VERIFIED");
        assert_eq!(
            f.get(&service, &action)["cloud_observation"]["observation"]["state"],
            "RUNNING"
        );
        assert_eq!(f.provider.creates(), 2);

        // Only the provider changes; nothing but the observer reads it.
        f.provider.world().terminal = true;
        let reads = f.provider.reads();
        let mut observer = observer(service.clone());
        observer.walk(0..3);
        assert_eq!(f.provider.reads(), reads + 1);
        assert_eq!(
            f.get(&service, &action)["cloud_observation"]["observation"]["state"],
            "FAILED"
        );
        // Terminal now, and the first Attempt was terminal already: after the next
        // discovery nothing is left to read.
        observer.walk(3..30);
        assert_eq!(f.provider.reads(), reads + 3);
        observer.walk(30..120);
        assert_eq!(f.provider.reads(), reads + 3);
        assert_eq!(f.provider.creates(), 2);
    }
}

/// A queued two-GPU job of a Run that may go down to one.
pub(super) fn queued(f: &Fixture, service: &Service) -> String {
    let mut request = f.run_request("train");
    request.resources.gpus = 2;
    request.min_gpus = Some(1);
    service.create_run("demo", request, T_CREATE).unwrap();
    let prepared = f.prepare(service, "train");
    let action = prepared["submission_id"].as_str().unwrap().to_owned();
    f.provider.bind(&f.saved("train", "attempt-001").job);
    f.provider.world().status_override = Some("Queuing".into());
    f.execute(service, &action).unwrap();
    assert_eq!(state(f, service, &action), "QUEUED");
    action
}
pub(super) fn state(f: &Fixture, service: &Service, action: &str) -> Value {
    f.get(service, action)["cloud_observation"]["observation"]["state"].clone()
}

/// The step to fewer GPUs cancels the queued job first. A restart before the next job is
/// sent must not leave the Run cancelled: the new daemon sends the smaller Attempt, once.
#[test]
fn a_restart_after_a_queue_fallback_still_sends_the_smaller_attempt() {
    let f = Fixture::new(Kind::Pai);
    restart_after_fallback(&f, &now(0));
    assert_eq!(f.saved("train", "attempt-002").job.gpus, 1);
    assert_eq!(f.provider.creates(), 2);
}

/// A daemon that finds a step which was cut off long ago leaves the Run cancelled. Its
/// owner has moved on, and a new job would take GPUs that nobody asked for.
#[test]
fn an_old_queue_fallback_is_never_continued() {
    let f = Fixture::new(Kind::Pai);
    restart_after_fallback(&f, &now(25));
    assert_eq!(f.provider.creates(), 1);
}

pub(super) fn now(hours_ago: u64) -> String {
    (time::OffsetDateTime::now_utc() - Duration::from_secs(hours_ago * 3600))
        .format(&time::format_description::well_known::Rfc3339)
        .unwrap()
}
/// Cancel the queued job for a step to fewer GPUs at `at`, then run a new daemon.
fn restart_after_fallback(f: &Fixture, at: &str) {
    let service = f.open();
    let action = queued(f, &service);
    service
        .maybe_fallback_queued_gpus(&action, at, &AtomicBool::new(false))
        .unwrap();
    assert_eq!(state(f, &service, &action), "CANCELLED");
    assert_eq!(f.provider.creates(), 1);
    drop(service);
    let mut observer = observer(Arc::new(f.open()));
    observer.walk(0..120);
}

/// A step to fewer GPUs that could not cancel the job leaves nothing behind. When a user
/// cancels the job later, it stays cancelled.
#[test]
fn a_job_the_user_cancels_after_a_failed_fallback_is_not_sent_again() {
    let f = Fixture::new(Kind::Pai);
    let service = f.open();
    let action = queued(&f, &service);
    service
        .maybe_fallback_queued_gpus(&action, T_GATE_EXPIRED, &AtomicBool::new(true))
        .unwrap();
    assert_eq!(state(&f, &service, &action), "QUEUED");
    let (confirmation, flag) = (format!("CANCEL {action}"), AtomicBool::new(false));
    service
        .cancel(&action, &confirmation, T_GATE_EXPIRED, &flag)
        .unwrap();
    assert_eq!(state(&f, &service, &action), "CANCELLED");
    drop(service);

    let mut observer = observer(Arc::new(f.open()));
    observer.walk(0..120);
    assert_eq!(f.provider.creates(), 1);
}

/// `exec --image` says that it defaults to the mounted Run's image. Another Run prepared
/// later on the same executor must not decide it.
#[test]
fn a_diagnostic_uses_the_image_of_the_run_it_mounts() {
    let mut f = Fixture::new(Kind::Pai);
    let mut newer = f.runtime.clone();
    newer.runtime_id = format!("runtime.{}", "4".repeat(64));
    newer.image = format!("registry.example/team/code@sha256:{}", "5".repeat(64));
    let mut config: Value = serde_json::from_slice(&f.config).unwrap();
    config["backends"][0]["runtimes"][&newer.runtime_id] = serde_json::to_value(&newer).unwrap();
    f.config = serde_json::to_vec(&config).unwrap();
    let service = f.open();
    f.ready(&service, "mounted");
    let mut request = f.run_request("later");
    request.runtime_id = newer.runtime_id.clone();
    service.create_run("demo", request, T_CREATE).unwrap();
    f.prepare(&service, "later");
    let image = |run: &str| {
        let request = serde_json::from_value(json!({"executor":f.executor,"project":"demo",
            "mount_runs":[["", run]],"command":["true"]}))
        .unwrap();
        service
            .start_ephemeral_exec(request, T_EXECUTE, &AtomicBool::new(false))
            .unwrap()["image"]
            .clone()
    };
    assert_eq!(image("mounted"), f.runtime.image);
    assert_eq!(image("later"), newer.image);
}

/// Many newer Runs of another executor must not hide the last image of this one.
#[test]
fn a_diagnostic_finds_the_image_behind_the_runs_of_other_executors() {
    let f = Fixture::new(Kind::Pai);
    let service = f.open();
    let start = || {
        let request = serde_json::from_value(
            json!({"executor":f.executor,"project":"demo","command":["true"]}),
        )
        .unwrap();
        service.start_ephemeral_exec(request, T_EXECUTE, &AtomicBool::new(false))
    };
    assert_eq!(start().unwrap_err().code, "EXEC_IMAGE_REQUIRED");
    f.ready(&service, "train");
    let slots = f.settings.registry_root.join("cloud-submissions/slots");
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(60);
    for number in 0..40 {
        let slot = slots.join(format!("{number:064x}.json"));
        let image = format!("registry.example/team/other@sha256:{}", "6".repeat(64));
        private(
            &slot,
            &json!({"execution":{"backend_id":"other","job":{"image":image}}}),
        );
        let slot = fs::File::options().write(true).open(slot).unwrap();
        slot.set_modified(later).unwrap();
    }
    assert_eq!(start().unwrap()["image"], f.runtime.image);
}

/// One Slurm backend's configuration over the fixture's registry and source.
/// Copied from the fixture in `backends/slurm/tests/submission_tests.rs`, which is
/// private to its crate.
pub(super) fn slurm_parts(f: &Fixture) -> (helper::Target, native::Runtime, native::Profile) {
    let root = f.temp.path();
    slurm_service::Service::initialize(&f.settings).unwrap();
    let source_id = f.runtime.source_id.clone();
    let image = format!("sha256:{}", "1".repeat(64));
    let mount_path = root.join("shared");
    fs::create_dir_all(mount_path.join("runs")).unwrap();
    let mount = mount_path.to_str().unwrap();
    let target = helper::Target {
        backend_id: "slurm-test".into(),
        profile_sha256: helper::sha256_bytes(b"profile"),
        storage_scope: helper::sha256_bytes(b"storage"),
    };
    let runtime = native::Runtime {
        worker: ml_exp_core::slurm::managed::Runtime {
            program: "/opt/ml-expd/bin/ml-exp-worker-rs".into(),
            base_environment: BTreeMap::from([("PATH".into(), "/usr/bin:/bin".into())]),
            runtime_environment: Vec::new(),
        },
        source_dir: "/workspace".into(),
        runtime_id: format!("runtime.{}", "2".repeat(64)),
        source_id: source_id.clone(),
        image_id: image.clone(),
        sif_path: format!("{mount}/images/train.sif"),
        sif_sha256: helper::sha256_bytes(b"synthetic materialized SIF"),
        oci_image: format!("registry.invalid/demo@{image}"),
        prebuilt: false,
        name: None,
    };
    let profile = native::Profile {
        kind: native::BackendKind::Slurm,
        target: target.clone(),
        ssh_alias: "fake-gateway".into(),
        partition: "h100".into(),
        account: "science".into(),
        qos: "normal".into(),
        launcher: Default::default(),
        gpu_request: Default::default(),
        gpu_type: "h100".into(),
        mount_root: mount.into(),
        run_root: format!("{mount}/runs"),
        data_root: format!("{mount}/data"),
        max_gpus: 8,
        max_cpus: 64,
        max_memory_gb: 512,
        max_walltime_seconds: 86400,
    };
    (target, runtime, profile)
}
