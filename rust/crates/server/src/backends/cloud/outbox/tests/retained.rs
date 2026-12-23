//! Concurrent readers and entries of earlier releases.
use super::*;

#[test]
fn cloud_runner_uses_the_action_claim_private_request_and_restart_reconciliation() {
    use crate::{
        backends::cloud::action::Runner,
        operations::{ClaimContext, Execute, Store},
    };
    use ml_exp_core::{
        cloud::action,
        first_submission::native::{Approval, Binding},
        operations::FrozenFiles,
    };
    let temp = tempfile::tempdir().unwrap();
    let effects = temp.path().join("effects");
    std::fs::create_dir(&effects).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&effects, std::fs::Permissions::from_mode(0o700)).unwrap();
    Outbox::initialize(&effects).unwrap();
    let outbox = Outbox::open(&effects).unwrap();
    let actions = Store::open(temp.path().join("actions")).unwrap();
    let (mut job, profile, row) = setup();
    let digest = format!("sha256:{}", "d".repeat(64));
    let package = ml_exp_core::cloud::launch::compile(ml_exp_core::cloud::launch::Input {
        root: "/mnt/workspace/runs",
        project: "demo",
        run: "train",
        attempt: "attempt-001",
        workdir: "/workspace",
        argv: &["train".into()],
        timeout_seconds: 300,
        worker_sha256: &format!("sha256:{}", "e".repeat(64)),
        storage: ml_exp_core::cloud::launch::StorageLayout {
            mount: "/mnt/workspace".into(),
            runs: "/mnt/workspace/runs".into(),
            datasets: "/mnt/workspace/datasets".into(),
        },
        channel: ml_exp_core::cloud::exchange::Channel {
            url: "https://api.example/api/worker-exchange/demo/train/attempt-001".into(),
            token: "f".repeat(64),
        },
    })
    .unwrap();
    job.command = package.download_command("/worker").unwrap();
    let request = action::Execution {
        backend_id: "pai".into(),
        profile_sha256: profile.digest().unwrap(),
        allocation: Allocation::Guaranteed,
        binding: Binding {
            project: job.project.clone(),
            run_id: job.run_id.clone(),
            attempt_id: job.attempt_id.clone(),
            project_sha256: digest.clone(),
            run_sha256: digest.clone(),
            attempt_sha256: digest.clone(),
            source_receipt_sha256: digest.clone(),
            backend_config_sha256: profile.digest().unwrap(),
        },
        job: job.clone(),
        launch_package: Box::new(package),
    };
    let now = "2026-10-29T00:00:00Z";
    let expiry = "2026-10-29T01:00:00Z";
    let plan = action::prepare(
        &request,
        &Approval {
            max_gpu_hours: 1.,
            reason: "native adapter integration".into(),
        },
        now,
        expiry,
    )
    .unwrap();
    let id = plan["action_id"].as_str().unwrap();
    actions.save_plan(&plan, now, &"1".repeat(32)).unwrap();
    actions.bind_cloud_request(id, &request).unwrap();
    assert!(actions.cloud_request(id).unwrap() == request);
    let state = Arc::new(Mutex::new(State::default()));
    let adapter = Adapter::new(
        profile,
        Fake {
            state: state.clone(),
            row,
        },
    )
    .unwrap();
    let flag = AtomicBool::new(false);
    let files = FrozenFiles {
        execution_campaign_sha256: Some(digest.clone()),
        execution_manifest_sha256: Some(digest),
    };
    let confirmation = format!("EXECUTE {id}");
    let guard = || Ok(());
    let run = |runner: &Runner<'_, Fake>| {
        runner.execute(
            &request,
            Execute {
                action_id: id,
                confirmation: &confirmation,
                files: &files,
                claim: ClaimContext {
                    now,
                    transition_id: "22222222222222222222222222222222",
                    pid: std::process::id(),
                    reason: "operator approved",
                },
            },
            &guard,
            &flag,
        )
    };
    let runner = Runner {
        actions: &actions,
        adapter: &adapter,
        outbox: &outbox,
    };
    let refused = runner.execute(
        &request,
        Execute {
            action_id: id,
            confirmation: "EXECUTE action-0000000000000000",
            files: &files,
            claim: ClaimContext {
                now,
                transition_id: "33333333333333333333333333333333",
                pid: std::process::id(),
                reason: "",
            },
        },
        &guard,
        &flag,
    );
    assert!(refused.is_err());
    assert_eq!(state.lock().unwrap().creates, 0);
    let unknown = run(&runner).unwrap();
    assert_eq!(unknown["execution"]["status"], "RECONCILE_REQUIRED");
    assert_eq!(
        unknown["execution"]["execution_reason"],
        "operator approved"
    );
    assert_eq!(state.lock().unwrap().creates, 1);
    assert!(run(&runner).is_err());
    assert_eq!(state.lock().unwrap().creates, 1);
    state.lock().unwrap().visible = true;
    let verified = runner.reconcile(id, &guard, &flag).unwrap();
    assert_eq!(verified["execution"]["status"], "VERIFIED");
    assert_eq!(
        verified["execution"]["result"]["submission"]["backend_job_id"],
        "dlc1"
    );
    let repeat = run(&runner).unwrap();
    assert_eq!(repeat["execution"]["status"], "VERIFIED");
    assert_eq!(state.lock().unwrap().creates, 1);
    let private = actions.cloud_request(id).unwrap();
    assert!(private == request);
    let public = serde_json::to_string(&verified).unwrap();
    assert!(!public.contains(&job.submission_token));
}

/// Calls `hook` once, on the first GetJob after it is armed, then answers as `Fake`.
pub(super) struct Hooked<F: Fn() + Send + Sync> {
    pub(super) inner: Fake,
    pub(super) armed: Arc<AtomicBool>,
    pub(super) hook: F,
}

impl<F: Fn() + Send + Sync> Transport for Hooked<F> {
    fn request(&self, request: &Request, cancelled: &AtomicBool) -> Result<Value> {
        if request.action == "GetJob" && self.armed.swap(false, Ordering::SeqCst) {
            (self.hook)();
        }
        self.inner.request(request, cancelled)
    }
}

/// A job whose reply was lost and was then found: the entry holds a handle.
pub(super) fn owned(
    outbox: &Outbox,
    adapter: &Adapter<impl Transport>,
    state: &Mutex<State>,
) -> Job {
    let (job, profile, _) = setup();
    let allocation = Allocation::Guaranteed;
    let flag = AtomicBool::new(false);
    outbox
        .prepare(&profile, &job, allocation, &|| Ok(()))
        .unwrap();
    outbox
        .execute(adapter, &job, allocation, &|| Ok(()), &flag)
        .unwrap();
    state.lock().unwrap().visible = true;
    let found = outbox
        .reconcile(adapter, &job, allocation, &|| Ok(()), &flag)
        .unwrap();
    assert_eq!(found["phase"], "OWNED");
    job
}

#[test]
fn a_status_read_waits_for_a_brief_holder() {
    let temp = tempfile::tempdir().unwrap();
    Outbox::initialize(temp.path()).unwrap();
    let outbox = Outbox::open(temp.path()).unwrap();
    let (job, profile, _) = setup();
    outbox
        .prepare(&profile, &job, Allocation::Guaranteed, &|| Ok(()))
        .unwrap();
    let (held, wait) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let other = Outbox::open(temp.path()).unwrap();
            let _lock = other.lock("test.holder").unwrap();
            held.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(500));
        });
        wait.recv().unwrap();
        let start = Instant::now();
        assert_eq!(outbox.status(&job).unwrap()["phase"], "PREPARED");
        assert!(outbox.optional_status(&job).unwrap().is_some());
        assert!(start.elapsed() >= Duration::from_millis(200));
    });
}

#[test]
fn an_observation_is_read_unlocked_and_discarded_when_the_entry_changed() {
    let temp = tempfile::tempdir().unwrap();
    Outbox::initialize(temp.path()).unwrap();
    let outbox = Outbox::open(temp.path()).unwrap();
    let (_, profile, row) = setup();
    let state = Arc::new(Mutex::new(State::default()));
    let path = temp.path().to_owned();
    let armed = Arc::new(AtomicBool::new(false));
    let adapter = Adapter::new(
        profile,
        Hooked {
            inner: Fake {
                state: state.clone(),
                row,
            },
            armed: armed.clone(),
            // Another writer, in the middle of the provider GET. Taking the lock at
            // all shows the reconcile does not hold it across that call.
            hook: move || {
                let other = Outbox::open(&path).unwrap();
                let lock = other.lock("test.writer").unwrap();
                let (job, _, _) = setup();
                let slot = Outbox::slot(&job).unwrap();
                let mut entry = other.load(&slot).unwrap();
                entry.observation = None;
                entry.diagnostic = Some(ErrorDocument {
                    code: "CONCURRENT_WRITER".into(),
                    http_status: None,
                    uncertain: false,
                });
                other.save(&entry, &lock).unwrap();
            },
        },
    )
    .unwrap();
    let job = owned(&outbox, &adapter, &state);
    let flag = AtomicBool::new(false);
    armed.store(true, Ordering::SeqCst);
    let raced = outbox
        .reconcile(&adapter, &job, Allocation::Guaranteed, &|| Ok(()), &flag)
        .unwrap();
    assert!(!armed.load(Ordering::SeqCst));
    // The concurrent record stands; the stale RUNNING reply was not written.
    assert_eq!(raced["diagnostic"]["code"], "CONCURRENT_WRITER");
    assert!(raced["observation"].is_null());
    assert_eq!(
        outbox.status(&job).unwrap()["diagnostic"]["code"],
        "CONCURRENT_WRITER"
    );
    // Unchanged entry: the next observation is committed as before.
    let observed = outbox
        .reconcile(&adapter, &job, Allocation::Guaranteed, &|| Ok(()), &flag)
        .unwrap();
    assert!(observed["diagnostic"].is_null());
    assert_eq!(observed["observation"]["state"], "RUNNING");
    assert_eq!(state.lock().unwrap().creates, 1);
}

/// Entries exactly as production wrote them before Profile matching was removed.
/// The fixtures keep a real entry's field names, order and null-ness; every value
/// is a placeholder. The digests below come from the canonical form that the
/// previous release used, checked against every retained production entry.
pub(super) const V1_PAI_ENTRY: &str = include_str!("../fixtures/v1_pai_entry.json");

pub(super) const V1_SENSECORE_ENTRY: &str = include_str!("../fixtures/v1_sensecore_entry.json");

pub(super) const V1_PAI_PROFILE: &str = include_str!("../fixtures/v1_pai_profile.json");

pub(super) const V1_PROFILE_SHA256: &str =
    "sha256:aa29111ab9fe880ce7aaa28bb70f2c4210234e3f4480eeecfd957c558c1a1bd4";

pub(super) const V1_REQUEST_SHA256: &str =
    "sha256:4b52902136b8813af5e11c0f01d7297ec0ea36d5ba59b0742cdd53750e3f4329";

pub(super) const V1_SLOT: &str =
    "6c1966e173c2719c3f95486e46f45c9e489a5db805ef0eaf42a2141c3871704d.json";

pub(super) fn v1_outbox(entry: &str) -> (tempfile::TempDir, Outbox, Job) {
    let temp = tempfile::tempdir().unwrap();
    Outbox::initialize(temp.path()).unwrap();
    let outbox = Outbox::open(temp.path()).unwrap();
    let value: Value = serde_json::from_str(entry).unwrap();
    let job: Job = serde_json::from_value(value["job"].clone()).unwrap();
    assert_eq!(Outbox::slot(&job).unwrap(), V1_SLOT);
    outbox
        .directory
        .publish_new(OsStr::new(V1_SLOT), entry.as_bytes())
        .unwrap();
    (temp, outbox, job)
}

pub(super) fn inert_adapter(profile: Profile) -> Adapter<Fake> {
    Adapter::new(
        profile,
        Fake {
            state: Arc::new(Mutex::new(State::default())),
            row: Value::Null,
        },
    )
    .unwrap()
}

#[test]
fn v1_entries_written_before_this_release_still_load_validate_and_rewrite_identically() {
    // The configured profile keeps the derived `{"provider":"pai",...}` form, and
    // its digest is the one every recorded entry and handle carries.
    let profile: Profile = serde_json::from_str(V1_PAI_PROFILE).unwrap();
    let mut written: Value = serde_json::from_str(V1_PAI_PROFILE).unwrap();
    written["gpu_type"] = Value::Null;
    written["vpc"] = Value::Null;
    assert_eq!(serde_json::to_value(&profile).unwrap(), written);
    assert_eq!(profile.digest().unwrap(), V1_PROFILE_SHA256);

    let (_temp, outbox, job) = v1_outbox(V1_PAI_ENTRY);
    assert_eq!(job_digest(&job).unwrap(), V1_REQUEST_SHA256);
    let status = outbox.status(&job).unwrap();
    assert_eq!(status["phase"], "OWNED");
    assert_eq!(status["handle"]["job_id"], "dlcfixture0001");
    assert!(status["handle"]["provider_uid"].is_null());
    assert_eq!(status["observation"]["state"], "SUCCEEDED");
    let entry = outbox.load(V1_SLOT).unwrap();
    let adapter = inert_adapter(profile);
    outbox
        .check(&entry, &adapter, &job, Allocation::Guaranteed)
        .unwrap();
    entry
        .handle
        .as_ref()
        .unwrap()
        .validate(&adapter.profile, &job)
        .unwrap();
    // A rewrite, as the next observation makes, keeps the bytes and the null uid.
    assert_eq!(serde_json::to_vec(&entry).unwrap(), V1_PAI_ENTRY.as_bytes());
    let lock = outbox.lock("test").unwrap();
    outbox.save(&entry, &lock).unwrap();
    drop(lock);
    assert_eq!(
        outbox
            .directory
            .read_regular(OsStr::new(V1_SLOT), 2 * 1024 * 1024)
            .unwrap(),
        V1_PAI_ENTRY.as_bytes()
    );
}

#[test]
fn a_retained_sensecore_entry_still_reads_and_no_pai_profile_accepts_it() {
    let (_temp, outbox, job) = v1_outbox(V1_SENSECORE_ENTRY);
    let status = outbox.optional_status(&job).unwrap().unwrap();
    assert_eq!(status["phase"], "OWNED");
    assert!(status["handle"]["provider_uid"].is_string());
    let entry = outbox.load(V1_SLOT).unwrap();
    assert_eq!(
        serde_json::to_vec(&entry).unwrap(),
        V1_SENSECORE_ENTRY.as_bytes()
    );
    let adapter = inert_adapter(serde_json::from_str(V1_PAI_PROFILE).unwrap());
    assert!(
        outbox
            .check(&entry, &adapter, &job, Allocation::Guaranteed)
            .is_err()
    );
    // Even under a PAI profile digest, a handle with a uid is not a PAI handle.
    let mut handle = entry.handle.clone().unwrap();
    handle.profile_sha256 = adapter.profile.digest().unwrap();
    assert!(handle.validate(&adapter.profile, &job).is_err());
}
