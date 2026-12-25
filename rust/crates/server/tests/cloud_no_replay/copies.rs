//! Dataset copies and their replacement.
use super::*;

#[test]
fn a_started_sync_job_makes_no_create() {
    for kind in KINDS {
        let c = CopyFixture::new(kind, 3);
        c.provider.world().lose_create_reply = true;
        let service = c.open();
        let first = c.publish(&service, REQUEST_A).unwrap();
        assert_eq!(first["copy_job"]["phase"], "RECONCILE_REQUIRED");
        assert_eq!(first["copy_job"]["retry_safe"], false);
        assert_eq!(c.provider.creates(), 1);
        c.provider.world().calls.clear();
        // The provider would now accept a create, and still nothing is sent.
        c.provider.world().lose_create_reply = false;
        drop(service);
        let service = c.open();
        let again = c.publish(&service, REQUEST_A).unwrap();
        assert_eq!(again["copy_job"]["phase"], "RECONCILE_REQUIRED");
        assert_eq!(c.provider.creates(), 0);
    }
}

#[test]
fn a_long_file_inventory_reaches_the_provider_in_bounded_arguments() {
    for kind in KINDS {
        for files in [1_900, 5_000] {
            let c = CopyFixture::new(kind, files);
            let service = c.open();
            let view = c.publish(&service, REQUEST_A).unwrap();
            assert_eq!(view["copy_job"]["phase"], "OWNED");
            c.publish(&service, REQUEST_A).unwrap();
            assert_eq!(c.provider.creates(), 1);
            let entries = c.sync_entries();
            assert_eq!(entries.len(), 1);
            let command = entries[0]["job"]["command"].as_array().unwrap();
            let lengths = command.iter().map(|s| s.as_str().unwrap().len());
            assert!(lengths.clone().all(|length| length <= 64 * 1024));
            assert!(lengths.sum::<usize>() > 128 * 1024);
        }
    }
}

#[test]
fn an_unprepared_copy_refuses_a_new_request_and_can_still_be_driven() {
    for kind in KINDS {
        let c = CopyFixture::new(kind, 3);
        let service = c.open();
        {
            let _effects = c.hold_sync_outbox();
            let error = c.publish(&service, REQUEST_A).unwrap_err();
            assert_eq!(error.code, "CLOUD_EFFECT_BUSY");
        }
        assert!(c.sync_entries().is_empty());
        c.assert_new_request_refused(&service);
        assert_eq!(c.provider.creates(), 0);
        assert_eq!(
            c.publish(&service, REQUEST_A).unwrap()["copy_job"]["phase"],
            "OWNED"
        );
        assert_eq!(c.provider.creates(), 1);
    }
}

#[test]
fn a_prepared_copy_that_never_started_refuses_a_new_request() {
    for kind in KINDS {
        let c = CopyFixture::new(kind, 3);
        let service = c.open();
        c.publish(&service, REQUEST_A).unwrap();
        c.rewind_sync_entry_to_prepared();
        c.assert_new_request_refused(&service);
        assert_eq!(c.provider.creates(), 0);
        assert_eq!(c.sync_entries()[0]["started"], false);
    }
}

#[test]
fn a_started_copy_with_no_handle_refuses_a_new_request() {
    for kind in KINDS {
        let c = CopyFixture::new(kind, 3);
        c.provider.world().lose_create_reply = true;
        let service = c.open();
        let first = c.publish(&service, REQUEST_A).unwrap();
        assert_eq!(first["copy_job"]["phase"], "RECONCILE_REQUIRED");
        assert_eq!(first["new_request_allowed"], false);
        c.provider.world().lose_create_reply = false;
        c.provider.world().reads_down = true;
        c.assert_new_request_refused(&service);
        c.provider.world().reads_down = false;
        // The provider has no record of the job. That cannot fence a create in flight.
        c.assert_new_request_refused(&service);
        assert_eq!(c.provider.creates(), 1);
        assert!(c.sync_entries()[0]["handle"].is_null());
    }
}

#[test]
fn a_running_or_succeeded_copy_refuses_a_new_request() {
    for kind in KINDS {
        let c = CopyFixture::new(kind, 3);
        let service = c.open();
        c.publish(&service, REQUEST_A).unwrap();
        c.assert_new_request_refused(&service);
        // SUCCEEDED without READY contradicts the worker's exit rule.
        c.provider.set_state("SUCCEEDED");
        let view = c.publish(&service, REQUEST_A).unwrap();
        assert_eq!(view["new_request_allowed"], false);
        c.assert_new_request_refused(&service);
        assert_eq!(c.provider.creates(), 1);
    }
}

/// A Complete verifies with the lock released. It used to write back the record it
/// started from, which erased a copy job started meanwhile, and the next request then
/// reached a create with no proof that the first job had ended.
#[test]
fn a_late_archive_verification_keeps_the_copy_that_started_meanwhile() {
    for kind in KINDS {
        let c = CopyFixture::new(kind, 3);
        let service = c.open();
        let verifying: State = serde_json::from_value(c.saved_dataset()["state"].clone()).unwrap();
        let first = c.publish(&service, REQUEST_A).unwrap();
        assert_eq!(c.provider.creates(), 1);
        let before = c.saved_dataset();
        assert_eq!(before["copy_request_id"], REQUEST_A);

        let view = service
            .dataset_archive_verified("demo", c.f.executor, &c.asset, &verifying, 0)
            .unwrap();
        assert_eq!(view["archive_verified"], true);
        assert_eq!(c.saved_dataset(), before);
        assert_eq!(view["copy_job"]["slot"], first["copy_job"]["slot"]);

        c.assert_new_request_refused(&service);
        assert_eq!(
            c.publish(&service, REQUEST_A).unwrap()["copy_job"]["slot"],
            first["copy_job"]["slot"]
        );
        assert_eq!(c.provider.creates(), 1);
    }
}

#[test]
fn a_late_archive_verification_of_another_state_changes_nothing() {
    for kind in KINDS {
        let c = CopyFixture::new(kind, 3);
        let service = c.open();
        let mut stale = c.saved_dataset()["state"].clone();
        stale["parts"] = json!({});
        let stale: State = serde_json::from_value(stale).unwrap();
        let before = c.saved_dataset();
        assert!(
            service
                .dataset_archive_verified("demo", c.f.executor, &c.asset, &stale, 0)
                .is_err()
        );
        assert_eq!(c.saved_dataset(), before);
    }
}

#[test]
fn a_failure_seen_earlier_needs_a_fresh_read_before_a_new_request() {
    for kind in KINDS {
        let c = CopyFixture::new(kind, 3);
        let service = c.open();
        c.publish(&service, REQUEST_A).unwrap();
        c.provider.set_state("FAILED");
        c.publish(&service, REQUEST_A).unwrap();
        c.provider.world().reads_down = true;
        c.assert_new_request_refused(&service);
        c.provider.world().reads_down = false;
        c.publish(&service, REQUEST_B).unwrap();
        assert_eq!(c.provider.creates(), 2);
    }
}

#[test]
fn a_proven_failure_permits_one_new_job_and_retires_the_old_request() {
    for kind in KINDS {
        for ended in ["FAILED", "CANCELLED"] {
            let c = CopyFixture::new(kind, 3);
            let service = c.open();
            c.publish(&service, REQUEST_A).unwrap();
            c.provider.set_state(ended);
            let failed = c.publish(&service, REQUEST_A).unwrap();
            assert_eq!(failed["new_request_allowed"], true);
            assert_eq!(c.provider.creates(), 1);
            let old_job = c.sync_entries()[0]["job"].clone();

            let replaced = c.publish(&service, REQUEST_B).unwrap();
            assert_eq!(c.provider.creates(), 2);
            assert_eq!(replaced["copy_job"]["phase"], "OWNED");
            assert_eq!(replaced["new_request_allowed"], false);
            assert_ne!(replaced["copy_job"]["slot"], failed["copy_job"]["slot"]);
            assert_eq!(c.sync_entries().len(), 2);
            assert_eq!(c.superseded_copy(REQUEST_A).unwrap()["job"], old_job);

            // Repeating either id creates nothing, also after a restart.
            c.publish(&service, REQUEST_B).unwrap();
            drop(service);
            let service = c.open();
            c.publish(&service, REQUEST_B).unwrap();
            let error = c.publish(&service, REQUEST_A).unwrap_err();
            assert_eq!(error.code, "DATA_COPY_REQUEST_SUPERSEDED");
            assert_eq!(c.provider.creates(), 2);

            // The new job is the current one, so it decides the next request.
            let error = c.publish(&service, REQUEST_C).unwrap_err();
            assert_eq!(error.code, "DATA_COPY_IDENTITY_CONFLICT");
            assert_eq!(c.provider.creates(), 2);
        }
    }
}

/// A preparation whose Run reads the fixture's dataset.
pub(super) fn dataset_setup(c: &CopyFixture) -> ml_exp_core::preparation::Request {
    serde_json::from_value(
        json!({"request_id":"a".repeat(32),"run":{"run_id":"large-input",
        "runtime_id":c.f.runtime.runtime_id,"executor":c.f.executor,"command":["python","train.py"],
        "resources":{"gpus":1,"cpus":8,"memory_gb":64},"walltime_seconds":300,"seed":42,
        "data":[{"name":"train","asset_id":c.asset}]},"approval":{"max_gpu_hours":1.0}}),
    )
    .unwrap()
}

#[test]
fn dataset_manifests_over_their_budget_are_refused_before_any_copy() {
    for kind in KINDS {
        let small = CopyFixture::new(kind, 3);
        let view = small
            .open()
            .experiment_prepare("demo", dataset_setup(&small), None)
            .unwrap();
        assert_eq!(view["status"], "PREPARED");

        let c = CopyFixture::new(kind, 5000);
        let service = c.open();
        let setup = dataset_setup(&c);
        let id = setup.id("demo").unwrap();
        let refused = service
            .experiment_prepare("demo", setup.clone(), None)
            .unwrap_err();
        assert_eq!(refused.code, "DATASET_MANIFESTS_TOO_LARGE");
        assert_eq!(refused.http_status, Some(422));
        assert!(service.experiment_status("demo", &id).is_err());

        // Continuing checks again, because the dataset copy comes straight after.
        private(
            &c.f.settings
                .registry_root
                .join("cloud-submissions/slots")
                .join(format!("{id}.setup.json")),
            &json!({"project":"demo","request":setup,"worker_sha256":format!("sha256:{}", "0".repeat(64)),
                "started":false,"submission":null}),
        );
        let refused = service
            .experiment_continue(
                "demo",
                &id,
                &format!("PREPARE {id}"),
                None,
                open_gate(&c.f.transition()),
            )
            .err()
            .unwrap();
        assert_eq!(refused.code, "DATASET_MANIFESTS_TOO_LARGE");
        assert_eq!(c.provider.creates(), 0);
        assert!(!c.f.run_directory("large-input").exists());
    }
}

#[test]
fn a_dataset_no_run_could_mount_is_refused_at_begin_on_every_backend() {
    let begin = |files: usize| ml_exp_core::datasets::Command::Begin {
        definition: Definition {
            sha256: "9".repeat(64),
            archive_bytes: 1024 * 1024,
            files: (0..files)
                .map(|n| FileReceipt {
                    path: format!("dataset/tasks/sample-{n:05}.bin"),
                    bytes: 128,
                    sha256: "f".repeat(64),
                })
                .collect(),
        },
    };
    for kind in KINDS {
        let c = CopyFixture::new(kind, 3);
        let service = c.open();
        let refused = service
            .dataset_transfer("demo", c.f.executor, begin(5000), &[])
            .unwrap_err();
        assert_eq!(refused.code, "DATASET_MANIFESTS_TOO_LARGE");
        assert_eq!(refused.http_status, Some(422));
        assert!(!refused.uncertain);
        // A definition that fits goes on to this fixture's refusal: it has no dataset
        // storage configured.
        let other = service
            .dataset_transfer("demo", c.f.executor, begin(3), &[])
            .unwrap_err();
        assert_eq!(other.code, cloud::Error::configuration().code);
        assert_eq!(c.provider.creates(), 0);
    }
    // This Slurm fixture has no data helper, so the refusal cannot have used SSH.
    let f = Fixture::new(Kind::Pai);
    let (slurm, _, _) = slurm_side(&f);
    let transfer =
        |files| slurm.dataset_transfer("demo", "slurm", begin(files), &[], &AtomicBool::new(false));
    match transfer(5000) {
        Err(slurm_service::Error::Admission(cause)) => {
            assert_eq!(cause.0, ml_exp_core::datasets::ManifestsTooLarge::CAUSE);
        }
        other => panic!("expected the manifest refusal, got {other:?}"),
    }
    assert!(matches!(
        transfer(3),
        Err(slurm_service::Error::DatasetUnsupported)
    ));
}

#[test]
fn a_pai_run_over_the_manifest_budget_is_refused_before_it_exists() {
    let c = CopyFixture::new(Kind::Pai, 5000);
    let request = dataset_setup(&c)
        .resolve("demo", &format!("sha256:{}", "0".repeat(64)))
        .unwrap();
    let refused = c.open().create_run("demo", request, T_CREATE).unwrap_err();
    assert_eq!(refused.code, "DATASET_MANIFESTS_TOO_LARGE");
    assert_eq!(refused.http_status, Some(422));
    assert_eq!(c.provider.creates(), 0);
    assert!(!c.f.run_directory("large-input").exists());
}

#[test]
fn a_superseded_pai_request_stays_readable() {
    let c = CopyFixture::new(Kind::Pai, 3);
    let service = c.open();
    c.publish(&service, REQUEST_A).unwrap();
    c.provider.set_state("FAILED");
    c.publish(&service, REQUEST_B).unwrap();
    let diagnostic = |request| {
        service
            .data_diagnostic("demo", c.f.executor, &c.asset, request, false, T_RECONCILE)
            .unwrap_err()
            .code
    };
    assert_eq!(diagnostic(REQUEST_A), "CLOUD_SUBMISSION_NOT_FOUND");
    assert_eq!(diagnostic(REQUEST_C), "DATA_COPY_IDENTITY_CONFLICT");
}

#[test]
fn a_pai_copy_with_no_recorded_job_says_so_without_reading_the_provider() {
    let c = CopyFixture::new(Kind::Pai, 3);
    let service = c.open();
    c.provider.world().lose_create_reply = true;
    c.publish(&service, REQUEST_A).unwrap();
    c.provider.world().lose_create_reply = false;
    let calls = c.provider.world().calls.len();
    let view = service
        .data_provider_diagnostics("demo", c.f.executor, &c.asset, REQUEST_A, 50)
        .unwrap();
    assert_eq!(view["copy"]["diagnostic"], "NO_PROVIDER_JOB_RECORDED");
    assert_eq!(view["provider_read"], true);
    assert!(view.get("read_only_diagnostic").is_none());
    assert_eq!(c.provider.world().calls.len(), calls);
}

/// Another Run drives the delivery of the same dataset. This one waits for a moment, and
/// then gets the answer that a client repeats.
#[test]
fn a_neighbour_that_drives_the_same_dataset_is_waited_for() {
    let c = CopyFixture::new(Kind::Pai, 3);
    let service = c.open();
    let digest = canonical::digest(&json!(["demo", c.f.executor, c.asset])).unwrap();
    let name = format!("dataset-{digest}.json.delivery.lock");
    let hold = || {
        let slots = c.f.settings.registry_root.join("cloud-submissions/slots");
        Directory::open(&slots, false)
            .unwrap()
            .lock(
                std::ffi::OsStr::new(&name),
                LockOptions {
                    create: true,
                    ..Default::default()
                },
            )
            .unwrap()
    };
    let neighbour = hold();
    let published = std::thread::scope(|scope| {
        let waiting = scope.spawn(|| c.publish(&service, REQUEST_A));
        std::thread::sleep(Duration::from_millis(300));
        assert!(!waiting.is_finished());
        drop(neighbour);
        waiting.join().unwrap()
    });
    assert_eq!(published.unwrap()["copy_job"]["phase"], "OWNED");
    let _neighbour = hold();
    let busy = c.publish(&service, REQUEST_A).unwrap_err();
    assert_eq!(
        (busy.code.as_str(), busy.http_status),
        ("CLOUD_RUN_BUSY", Some(503))
    );
    assert_eq!(c.provider.creates(), 1);
}
