//! Work that shares one service lock, one gateway or one delivery directory.
use super::*;
use crate::backends::slurm::service::SlurmExecRequest;

/// Change the fake gateway before it answers.
pub(super) fn slow_gateway(root: &Path, before: &str, wait: &str) {
    let script = root.join("fake-ssh");
    let original = fs::read_to_string(&script).unwrap();
    assert_eq!(original.matches(before).count(), 1);
    fs::write(
        &script,
        original.replacen(before, &format!("{wait}{before}"), 1),
    )
    .unwrap();
}

#[test]
fn two_partitions_with_one_delivery_root_send_the_same_code_once() {
    let d = Delivering::new();
    let mut other = d.backend();
    other.profile.target.backend_id = "other-partition".into();
    other.profile.partition = "l40s".into();
    other.ssh.target = other.profile.target.clone();
    let service = Arc::new(d.service_with(vec![d.backend(), other]));
    let root = d.f.root.path();
    fs::write(root.join("mode"), "capture-exec").unwrap();
    // An upload takes long enough for the other partition to look for the code.
    slow_gateway(
        root,
        "exec sh -c \"$remote\"",
        "case \"$remote\" in *--check*|*' sh -c '*) ;; *) sleep 0.5 ;; esac; ",
    );
    let jobs: Vec<_> = [d.f.profile.target.backend_id.as_str(), "other-partition"]
        .into_iter()
        .map(|executor| {
            let service = service.clone();
            let request = SlurmExecRequest {
                executor: executor.into(),
                project: Some("demo".into()),
                mount_runs: Vec::new(),
                command: Vec::new(),
                script: Some("pass".into()),
                max_time_seconds: 60,
                env: BTreeMap::new(),
                code_source_id: Some(d.f.runtime.source_id.clone()),
            };
            std::thread::spawn(move || service.run_ephemeral_exec(request, &AtomicBool::new(false)))
        })
        .collect();
    for job in jobs {
        job.join().unwrap().unwrap();
    }
    let sent = d
        .deliveries()
        .iter()
        .filter(|line| line.contains("code-receive") && !line.contains("--check"))
        .count();
    assert_eq!(sent, 1, "{:?}", d.deliveries());
}

#[test]
fn a_data_preparation_script_does_not_hold_up_other_runs() {
    let f = Fixture::new();
    for name in ["manifest.json", "attempts/attempt-001/attempt.json"] {
        let path = f.root.path().join("project/runs/train").join(name);
        let mut value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        value["data_preparation"] = json!({"script":"fetch.py","timeout_seconds":5});
        write(&path, &value);
    }
    let service = Arc::new(f.service("ledger", true).with_run_creation(true).unwrap());
    let prepared = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = prepared["submission_id"].as_str().unwrap().to_owned();
    f.tools(&f.prepared());
    // The first call asks whether the helper is ready. The second one runs the script.
    let (hold, log) = (f.root.path().join("hold"), f.root.path().join("calls"));
    fs::write(&hold, "").unwrap();
    slow_gateway(
        f.root.path(),
        &format!("export {CHILD_ROOT}="),
        &format!(
            "if [ \"$(wc -l < {})\" -ge 2 ]; then while test -f {}; do sleep 0.02; done; fi\n",
            quote(&log),
            quote(&hold)
        ),
    );
    let running = {
        let (service, id) = (service.clone(), id.clone());
        std::thread::spawn(move || {
            service.execute(
                &id,
                &format!("EXECUTE {id}"),
                "",
                context(3),
                &AtomicBool::new(false),
            )
        })
    };
    let deadline = Instant::now() + Duration::from_secs(15);
    while fs::read_to_string(&log).unwrap_or_default().lines().count() < 2 {
        assert!(Instant::now() < deadline, "the script did not start");
        std::thread::sleep(Duration::from_millis(10));
    }
    service
        .create_run("demo", creation_request(&f), NOW)
        .unwrap();
    service
        .prepare("demo", "created", approval(), context(2))
        .unwrap();
    // The script's own Action still counts as running, not as interrupted.
    assert!(matches!(
        service.reconcile(&id, NOW, &AtomicBool::new(false)),
        Err(ServiceError::Busy)
    ));
    assert_eq!(service.get(&id, NOW).unwrap()["status"], "EXECUTING");
    fs::remove_file(hold).unwrap();
    running.join().unwrap().unwrap();
    assert_ne!(service.get(&id, NOW).unwrap()["status"], "EXECUTING");
}

#[test]
fn a_busy_gateway_helper_leaves_the_submission_ready_to_send_again() {
    let f = Fixture::new();
    let service = f.service("ledger", true);
    let prepared = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = prepared["submission_id"].as_str().unwrap();
    f.tools(&f.prepared());
    let execute = || {
        service.execute(
            id,
            &format!("EXECUTE {id}"),
            "",
            context(3),
            &AtomicBool::new(false),
        )
    };
    let helper =
        ml_exp_io::directory::Directory::open(&f.root.path().join("remote-helper"), false).unwrap();
    let busy = helper
        .lock(
            std::ffi::OsStr::new(".slurm-helper.lock"),
            Default::default(),
        )
        .unwrap();
    assert!(matches!(execute(), Err(ServiceError::Busy)));
    assert_eq!(service.get(id, NOW).unwrap()["status"], "PREPARED");
    assert!(!f.root.path().join("sbatch-calls").exists());
    drop(busy);
    assert_eq!(execute().unwrap()["status"], "VERIFIED");
}

#[test]
fn a_helper_update_leaves_another_one_in_progress_alone() {
    let d = Delivering::new();
    let service = d.service();
    let first = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = first["submission_id"].as_str().unwrap();
    d.f.tools(&d.f.prepared());
    // A dataset upload to the same gateway may be copying the helper at this moment.
    let other = d.helper.with_file_name("ml-exp-worker-rs.ml-expd-incoming");
    fs::write(&other, "half a copy").unwrap();
    let sent = service
        .execute(
            id,
            &format!("EXECUTE {id}"),
            "",
            context(3),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(sent["status"], "VERIFIED");
    assert_eq!(fs::read(&d.helper).unwrap(), d.bytes);
    assert_eq!(fs::read_to_string(other).unwrap(), "half a copy");
}
