//! Frozen evidence and project edits.
use super::*;

#[test]
fn generated_native_script_checks_actual_sif_bytes_before_starting_payload() {
    let mut f = Fixture::new();
    let mount = f.root.path().join("job-storage");
    fs::create_dir(&mount).unwrap();
    let mount = mount.to_str().unwrap().to_owned();
    f.profile.mount_root = mount.clone();
    f.profile.run_root = format!("{mount}/runs");
    f.profile.data_root = format!("{mount}/data");
    f.runtime.sif_path = format!("{mount}/image.sif");
    let sif = PathBuf::from(&f.runtime.sif_path);
    for filename in ["manifest.json", "attempts/attempt-001/attempt.json"] {
        let path = f.root.path().join("project/runs/train").join(filename);
        let mut value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        value["backend"]["mount_root"] = json!(mount);
        value["backend"]["source_dir"] = json!(format!("{mount}/source"));
        value["backend"]["sif_path"] = json!(f.runtime.sif_path);
        value["storage"]["run_dir"] = json!(format!("{mount}/runs/demo/train"));
        value["storage"]["project_data_root"] = json!(format!("{mount}/data/demo"));
        write(&path, &value);
    }
    let service = f.service("ledger", true);
    service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let prepared = f.prepared();
    let (manifest, script) = prepared.request.prepared_content().unwrap();
    let attempt_directory = PathBuf::from(format!("{mount}/runs/demo/train/attempts/attempt-001"));
    fs::create_dir_all(&attempt_directory).unwrap();
    fs::write(attempt_directory.join("attempt.json"), manifest).unwrap();
    let script_path = f.root.path().join("job.sh");
    fs::write(&script_path, script).unwrap();
    let bin = f.root.path().join("bin");
    fs::create_dir(&bin).unwrap();
    fs::write(
        bin.join("srun"),
        "#!/bin/sh\nprintf invoked > \"$SYNTHETIC_PAYLOAD_MARKER\"\n",
    )
    .unwrap();
    fs::set_permissions(bin.join("srun"), fs::Permissions::from_mode(0o700)).unwrap();
    let marker = f.root.path().join("payload-started");
    for valid in [false, true] {
        fs::write(
            &sif,
            if valid {
                b"synthetic materialized SIF".as_slice()
            } else {
                b"corrupt".as_slice()
            },
        )
        .unwrap();
        let output = std::process::Command::new("/bin/bash")
            .arg(&script_path)
            .env_clear()
            .env("PATH", format!("{}:/usr/bin:/bin", bin.display()))
            .env("SLURM_JOB_ID", "24827")
            .env("SYNTHETIC_PAYLOAD_MARKER", &marker)
            .output()
            .unwrap();
        if valid {
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(marker.exists());
            assert!(String::from_utf8_lossy(&output.stdout).contains("ML_EXPD_RUNTIME=VERIFIED"));
        } else {
            assert_eq!(output.status.code(), Some(78));
            assert!(!marker.exists());
            assert!(String::from_utf8_lossy(&output.stderr).contains("SIF_VERIFICATION_FAILED"));
            assert!(!String::from_utf8_lossy(&output.stdout).contains("ML_EXPD_RUNTIME=VERIFIED"));
        }
    }
    fs::remove_file(&marker).unwrap();
    fs::write(attempt_directory.join("attempt.json"), b"changed").unwrap();
    let output = std::process::Command::new("/bin/bash")
        .arg(&script_path)
        .env_clear()
        .env("PATH", format!("{}:/usr/bin:/bin", bin.display()))
        .env("SLURM_JOB_ID", "24827")
        .env("SYNTHETIC_PAYLOAD_MARKER", &marker)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(78));
    assert!(!marker.exists());
    assert!(String::from_utf8_lossy(&output.stderr).contains("ATTEMPT_VERIFICATION_FAILED"));
    assert!(!f.root.path().join("calls").exists());
}

#[test]
fn storage_corruption_and_frozen_authority_changes_prevent_dispatch() {
    for change in [
        "run",
        "attempt",
        "project",
        "source",
        "ssh",
        "permissions",
        "symlink",
        "corrupt",
        "deleted",
        "disabled",
        "scheduler",
    ] {
        let f = Fixture::new();
        let service = f.service("ledger", change != "disabled");
        let p = service
            .prepare("demo", "train", approval(), context(1))
            .unwrap();
        let id = p["submission_id"].as_str().unwrap();
        let root = f.root.path();
        match change {
            "run" => {
                let path = root.join("project/runs/train/manifest.json");
                let mut v: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
                v["command"] = json!(["altered"]);
                write(&path, &v);
            }
            "attempt" => {
                let path = root.join("project/runs/train/attempts/attempt-001/attempt.json");
                let mut v: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
                v["parameters"]["changed"] = json!(true);
                write(&path, &v);
            }
            "project" => {
                let path = root.join("project/project.json");
                let mut v: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
                v["title"] = json!("changed");
                write(&path, &v);
            }
            "source" => {
                let path = f
                    .settings
                    .registry_root
                    .join("source-revisions/sources/demo")
                    .join(&f.runtime.source_id)
                    .join("tree/train.py");
                fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
                fs::write(path, "modified source").unwrap();
            }
            "ssh" => fs::write(root.join("ssh-config"), "Host forged\n").unwrap(),
            "permissions" => {
                fs::set_permissions(f.slot(), fs::Permissions::from_mode(0o644)).unwrap()
            }
            "symlink" => {
                let saved = root.join("saved-slot");
                fs::rename(f.slot(), &saved).unwrap();
                std::os::unix::fs::symlink(saved, f.slot()).unwrap();
            }
            "corrupt" => fs::write(f.slot(), b"{").unwrap(),
            "deleted" => {
                crate::deletion::RunFence::new(&f.settings.registry_root)
                    .mark("demo", "train", &serde_json::Map::new(), NOW)
                    .unwrap();
            }
            "disabled" => {}
            "scheduler" => write(
                &root.join("project/runs/train/status.json"),
                &json!({"project":"demo","run_id":"train","attempt_id":"attempt-001","state":"RUNNING"}),
            ),
            _ => unreachable!(),
        }
        assert!(
            service
                .execute(
                    id,
                    &format!("EXECUTE {id}"),
                    "",
                    context(3),
                    &AtomicBool::new(false)
                )
                .is_err(),
            "{change}"
        );
        assert!(!root.join("calls").exists(), "{change}");
    }
}

pub(super) fn edit_project_file(f: &Fixture) {
    let path = f.root.path().join("project/project.json");
    let mut value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    value["title"] = json!("Edited after submission");
    write(&path, &value);
}

#[test]
fn prepared_submission_is_not_reused_or_executed_after_a_project_edit() {
    let f = Fixture::new();
    let service = f.service("ledger", true);
    let prepared = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = prepared["submission_id"].as_str().unwrap();
    edit_project_file(&f);
    assert!(matches!(
        service.prepare("demo", "train", approval(), context(2)),
        Err(ServiceError::Conflict)
    ));
    assert!(matches!(
        service.execute(
            id,
            &format!("EXECUTE {id}"),
            "",
            context(2),
            &AtomicBool::new(false)
        ),
        Err(ServiceError::Authority)
    ));
    assert_eq!(service.get(id, NOW).unwrap()["status"], "PREPARED");
    assert!(!f.root.path().join("calls").exists());
}

#[test]
fn project_edit_leaves_a_running_attempt_observable_and_cancellable() {
    let mut f = Fixture::new();
    let workdir = f.root.path().join("code");
    f.runtime.source_dir = workdir.to_str().unwrap().into();
    for filename in ["manifest.json", "attempts/attempt-001/attempt.json"] {
        let path = f.root.path().join("project/runs/train").join(filename);
        let mut value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        value["execution"]["workdir"] = json!(workdir);
        value["command"] = json!(["/bin/sh", "-c", "printf 'training started\\n'"]);
        write(&path, &value);
    }
    let service = f.service("ledger", true);
    let initial = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = initial["submission_id"].as_str().unwrap();
    let prepared = f.prepared();
    f.tools(&prepared);
    let scancel = f.root.path().join("scancel");
    fs::write(
        &scancel,
        "#!/bin/sh\n[ \"$#\" = 1 ] && [ \"$1\" = 24827 ] || exit 99; printf 'call\\n' >> \"$CANCEL_CALLS\"\n",
    )
    .unwrap();
    fs::set_permissions(&scancel, fs::Permissions::from_mode(0o700)).unwrap();
    let submit = format!("EXECUTE {id}");
    service
        .execute(id, &submit, "", context(3), &AtomicBool::new(false))
        .unwrap();
    let plan = ml_exp_core::slurm::staging::plan(
        prepared.request.intent(),
        prepared.request.prepared_content().unwrap().0.as_bytes(),
    )
    .unwrap()
    .unwrap();
    let config = plan.managed.unwrap().config;
    ml_exp_worker::managed::initialize(&config).unwrap();
    ml_exp_worker::managed::run(&config, &AtomicBool::new(false)).unwrap();

    edit_project_file(&f);
    let flag = AtomicBool::new(false);
    assert_eq!(service.get(id, NOW).unwrap()["status"], "VERIFIED");
    assert_eq!(
        service.for_run("demo", "train", NOW).unwrap()["submission_id"],
        id
    );
    let observed = service.refresh(id, NOW, &flag).unwrap();
    assert_eq!(observed["worker_observation"]["status"], "OBSERVED");
    let scheduled = service.refresh_scheduler(id, NOW, &flag).unwrap();
    assert_eq!(
        scheduled["scheduler_observation"]["status"]["job_id"],
        "24827"
    );
    assert_eq!(
        service.reconcile(id, NOW, &flag).unwrap()["status"],
        "VERIFIED"
    );
    let cancelling = service
        .cancel(id, &format!("CANCEL {id}"), NOW, &flag)
        .unwrap();
    assert_eq!(cancelling["cancellation"]["job_id"], "24827");
    let cancels = f.root.path().join("cancel-calls");
    assert_eq!(fs::read_to_string(&cancels).unwrap(), "call\n");
    let repeated = service
        .cancel(id, &format!("CANCEL {id}"), NOW, &flag)
        .unwrap();
    assert_eq!(repeated["cancellation"]["job_id"], "24827");
    assert_eq!(fs::read_to_string(&cancels).unwrap(), "call\n");

    // A repeated submit is refused by the first-spend gate. Nothing is replayed.
    assert!(matches!(
        service.execute(id, &submit, "", context(3), &flag),
        Err(ServiceError::Conflict)
    ));
    let submissions = f.root.path().join("sbatch-calls");
    assert_eq!(fs::read_to_string(&submissions).unwrap(), "call\n");

    // Deleting the Run still stops service to a running Attempt.
    crate::deletion::RunFence::new(&f.settings.registry_root)
        .mark("demo", "train", &serde_json::Map::new(), NOW)
        .unwrap();
    assert!(service.get(id, NOW).is_err());
    assert!(service.refresh(id, NOW, &flag).is_err());
    assert!(
        service
            .cancel(id, &format!("CANCEL {id}"), NOW, &flag)
            .is_err()
    );
    assert!(
        service
            .checkpoints("demo", "train", "attempt-001", None)
            .is_err()
    );
    assert_eq!(fs::read_to_string(&cancels).unwrap(), "call\n");
}
