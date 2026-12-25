//! Dataset syncs that a restart of the server interrupted.
use super::{oss_mounts::service, *};
use ml_exp_server::settle_interrupted_syncs;
use time::format_description::well_known::Rfc3339;

const SYNC: &str = "0123456789abcdef0123456789abcdef";
const STAGED: &str =
    "/users/alice/ml-expd/ml-expd-data-sync/0123456789abcdef0123456789abcdef/part_000";

/// The upload job as an earlier process recorded and sent it.
fn upload(f: &Fixture) {
    let digest = canonical::digest(&json!(["data-sync-job.v1", SYNC, "up"])).unwrap();
    let job = Job {
        project: "ephemeral".into(),
        run_id: format!("datasync-up-{}", &digest[..20]),
        attempt_id: "attempt-001".into(),
        submission_token: digest[..32].into(),
        source_id: format!("source.{}", "0".repeat(64)),
        image: f.runtime.image.clone(),
        command: vec!["python3".into(), "-c".into(), "upload".into()],
        gpus: 0,
        cpus: 4,
        memory_gb: 8,
        max_time_seconds: 7200,
        priority: 5,
        read_only_storage: true,
        oss_mounts: BTreeMap::new(),
    };
    f.provider.bind(&job);
    let effects = f
        .settings
        .registry_root
        .join("cloud-submissions/sync-effects");
    let outbox = Outbox::open(&effects).unwrap();
    let adapter = Adapter::new(f.provider.profile.clone(), &*f.provider).unwrap();
    let guard = || -> cloud::Result<()> { Ok(()) };
    let allocation = pai::Allocation::Guaranteed;
    outbox
        .prepare(&adapter.profile, &job, allocation, &guard)
        .unwrap();
    let never = AtomicBool::new(false);
    outbox
        .execute(&adapter, &job, allocation, &guard, &never)
        .unwrap();
}

#[test]
fn a_restart_ends_the_sync_it_interrupted_and_leaves_old_jobs_alone() {
    for (hours, acted) in [(1, true), (25, false)] {
        let f = Fixture::new(Kind::Pai);
        let (oss, service) = service(&f, "oss-us-southeast-1.aliyuncs.com");
        let service = Arc::new(service);
        upload(&f);
        oss.objects
            .lock()
            .unwrap()
            .insert(STAGED.into(), b"part".to_vec());
        let slots = f.settings.registry_root.join("cloud-submissions/slots");
        let at = time::OffsetDateTime::now_utc() - time::Duration::hours(hours);
        let record = |id: &str, state: &str| {
            let path = slots.join(format!("data-sync-{id}.json"));
            let status = json!({"sync_id":id,"name":"corpus","from_executor":f.executor,
                "to_executor":"slurm-test","mode":"oss_relay","state":state,
                "phase":"STAGING_TO_OSS","src_path":"/mnt/a","dst_path":"/mnt/b",
                "updated_at":at.format(&Rfc3339).unwrap()});
            private(&path, &status);
            path
        };
        let interrupted = record(SYNC, "RUNNING");
        let finished = record(&"f".repeat(32), "SUCCEEDED");
        let before = fs::read(&finished).unwrap();

        settle_interrupted_syncs(service.clone())
            .unwrap()
            .join()
            .unwrap();
        let calls = f.provider.calls();
        let stops = calls.iter().filter(|call| *call == "StopJob").count();
        assert_eq!(stops, usize::from(acted));
        assert_eq!(f.provider.creates(), 1);
        let staged = oss.objects.lock().unwrap().contains_key(STAGED);
        assert_eq!(staged, !acted);
        let status: Value = serde_json::from_slice(&fs::read(interrupted).unwrap()).unwrap();
        assert_eq!(status["state"], "FAILED");
        let detail = status["detail"].as_str().unwrap();
        assert!(detail.contains("run the same command again"), "{detail}");
        assert_eq!(fs::read(finished).unwrap(), before);
        // Nothing is left for the next start.
        assert!(settle_interrupted_syncs(service).is_none());
    }
}
