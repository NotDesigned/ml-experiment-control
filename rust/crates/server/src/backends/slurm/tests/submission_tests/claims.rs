//! First preparation, claims and lost responses.
use super::*;

#[test]
fn first_preparation_reuses_original_private_intent_across_service_restart() {
    let f = Fixture::new();
    let service = f.service("ledger", true);
    let prepared = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    assert_eq!(prepared["status"], "PREPARED");
    assert_eq!(prepared["attempt_id"], "attempt-001");
    let private = f.prepared();
    for attempt in [None, Some("attempt-001")] {
        let rows = service
            .submissions_for_attempt("demo", "train", attempt)
            .unwrap();
        assert_eq!(rows[0]["submission_id"], private.plan["action_id"]);
        assert_eq!(rows[0]["attempt_id"], "attempt-001");
    }
    assert!(
        service
            .submissions_for_attempt("demo", "train", Some("attempt-002"))
            .unwrap()
            .is_empty()
    );
    let (_, script) = private.request.prepared_content().unwrap();
    assert!(script.contains("sha256sum --check --status"));
    assert!(script.contains(&f.runtime.sif_sha256[7..]));
    let bytes = fs::read(f.slot()).unwrap();
    assert!(
        !prepared
            .to_string()
            .contains(&private.request.intent().submission_token)
    );
    assert_eq!(
        fs::metadata(f.slot()).unwrap().permissions().mode() & 0o777,
        0o600
    );
    drop(service);
    let reopened = f.service("ledger", true);
    assert_eq!(
        reopened
            .prepare("demo", "train", approval(), context(2))
            .unwrap()["submission_id"],
        prepared["submission_id"]
    );
    assert_eq!(fs::read(f.slot()).unwrap(), bytes);
    assert!(
        reopened
            .prepare(
                "demo",
                "train",
                Approval {
                    max_gpu_hours: 2.,
                    ..approval()
                },
                context(3)
            )
            .is_err()
    );
    assert!(!f.root.path().join("calls").exists());
}

#[test]
fn service_claims_only_reviewed_frozen_run_and_native_helper_submits_once() {
    let f = Fixture::new();
    let service = f.service("ledger", true);
    let p = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = p["submission_id"].as_str().unwrap();
    f.tools(&f.prepared());
    assert!(
        service
            .execute(id, "wrong", "", context(3), &AtomicBool::new(false))
            .is_err()
    );
    let done = service
        .execute(
            id,
            &format!("EXECUTE {id}"),
            "reviewed",
            context(3),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(done["status"], "VERIFIED");
    assert_eq!(done["execution"]["execution_reason"], "reviewed");
    service
        .execute(
            id,
            &format!("EXECUTE {id}"),
            "",
            context(3),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(
        fs::read_to_string(f.root.path().join("sbatch-calls")).unwrap(),
        "call\n"
    );
    assert_eq!(
        service
            .prepare("demo", "train", approval(), context(3))
            .unwrap()["status"],
        "VERIFIED"
    );
}

#[test]
fn lost_response_reopens_same_slot_and_reconciles_without_second_sbatch() {
    let f = Fixture::new();
    let service = Arc::new(f.service("ledger-lost-submit", true));
    let p = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = p["submission_id"].as_str().unwrap();
    f.tools(&f.prepared());
    let result = service
        .execute(
            id,
            &format!("EXECUTE {id}"),
            "",
            context(3),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(result["status"], "RECONCILE_REQUIRED");
    assert_eq!(result["execution"]["safe_to_retry"], false);
    let api = crate::read_api::Api::open(f.settings.clone())
        .unwrap()
        .with_sources(f.source.clone())
        .unwrap()
        .with_submissions(service.clone())
        .unwrap();
    let exact = api.experiment_submissions("demo", "train", None).unwrap();
    assert_eq!(exact["submissions"][0]["submission_id"], id);
    assert_eq!(exact["submissions"][0]["attempt_id"], "attempt-001");
    let query =
        crate::read_api::project_runs_query(Some("state=unconfirmed&active_first=true")).unwrap();
    let start = time::OffsetDateTime::parse(NOW, &time::format_description::well_known::Rfc3339)
        .unwrap()
        .unix_timestamp() as f64;
    for seconds in [60, 960, 86401] {
        let page = api
            .project_runs("demo", &query, start + f64::from(seconds))
            .unwrap();
        let row = &page["runs"][0];
        assert_eq!(row["run_id"], "train");
        assert_eq!(row["attempt_id"], "attempt-001");
        assert_eq!(row["state"], "UNCONFIRMED");
        assert_eq!(row["elapsed_seconds"], seconds);
    }
    for raw in [
        None,
        Some("active_first=true"),
        Some("state=running,unconfirmed&include_expired=false"),
    ] {
        let view = crate::read_api::project_runs_query(raw).unwrap();
        let recent = api.project_runs("demo", &view, start + 86_399.0).unwrap();
        assert_eq!(recent["runs"][0]["state"], "UNCONFIRMED");
        let expired = api.project_runs("demo", &view, start + 86_400.0).unwrap();
        assert_eq!(expired["total_matched"], 0);
        assert_eq!(expired["runs"], json!([]));
    }
    for raw in ["state=unconfirmed", "include_expired=true"] {
        let view = crate::read_api::project_runs_query(Some(raw)).unwrap();
        let page = api.project_runs("demo", &view, start + 86_400.0).unwrap();
        assert_eq!(page["runs"][0]["unconfirmed_expired"], true);
    }
    for (raw, count) in [
        (None, 0),
        (Some("state=unconfirmed"), 1),
        (Some("state=all"), 1),
        (Some("state=all&include_expired=false"), 0),
    ] {
        let view = crate::read_api::active_runs_query(raw).unwrap();
        let page = api.active_runs(&view, start + 86_400.0).unwrap();
        assert_eq!(page["total_matched"], count, "{raw:?}");
        assert_eq!(page["summary"]["total_gpus"], 0);
    }
    drop(api);
    let frozen_slot = fs::read(f.slot()).unwrap();
    let original_argv = fs::read_to_string(f.root.path().join("argv")).unwrap();
    assert!(original_argv.contains("/opt/ml-expd/bin/ml-exp-worker-rs"));
    drop(service);
    let reopened = f.service("ledger", true);
    assert_eq!(
        reopened
            .prepare("demo", "train", approval(), context(3))
            .unwrap()["submission_id"],
        id
    );
    let done = reopened
        .reconcile(id, NOW, &AtomicBool::new(false))
        .unwrap();
    assert_eq!(done["status"], "VERIFIED");
    let meta = reopened
        .run_list_meta("demo", "train", Some("attempt-001"))
        .unwrap()
        .unwrap();
    assert_eq!(meta["run_state"], "RUNNING");
    assert_eq!(fs::read(f.slot()).unwrap(), frozen_slot);
    assert_eq!(
        fs::read_to_string(f.root.path().join("sbatch-calls")).unwrap(),
        "call\n"
    );
}

#[test]
fn missing_slot_after_an_action_exists_never_generates_a_replacement_intent() {
    for remove_action_directory in [false, true] {
        let f = Fixture::new();
        let service = f.service("ledger", true);
        let prepared = service
            .prepare("demo", "train", approval(), context(1))
            .unwrap();
        fs::remove_file(f.slot()).unwrap();
        if remove_action_directory {
            fs::remove_dir_all(
                f.settings
                    .registry_root
                    .join("actions")
                    .join(prepared["submission_id"].as_str().unwrap()),
            )
            .unwrap();
        }
        drop(service);
        let reopened = f.service("ledger", true);
        assert!(
            reopened
                .prepare("demo", "train", approval(), context(2))
                .is_err()
        );
        assert!(!f.slot().exists());
        assert!(!f.root.path().join("calls").exists());
    }
}

#[test]
fn unapproved_resources_runtime_inputs_and_attempt_mismatches_fail_before_preparation() {
    for change in [
        "nan",
        "cpus",
        "gpus",
        "memory",
        "walltime",
        "account",
        "runtime",
        "image",
        "source",
        "input",
        "resume",
        "run_directory",
        "cache_directory",
        "attempt_resources",
        "attempt_running",
        "authored",
        "foreign_format",
    ] {
        let f = Fixture::new();
        let service = f.service("ledger", true);
        let mut request = approval();
        if change == "budget" {
            request.max_gpu_hours = 0.001;
        }
        if change == "nan" {
            request.max_gpu_hours = f64::NAN;
        }
        for filename in ["manifest.json", "attempts/attempt-001/attempt.json"] {
            let path = f.root.path().join("project/runs/train").join(filename);
            let mut value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            match change {
                "cpus" => value["resources"]["cpus"] = json!(65),
                "gpus" => {
                    value["resources"]["gpus"] = json!(9);
                    value["backend"]["gres"] = json!("gpu:h100:9");
                }
                "memory" => value["resources"]["memory_gb"] = json!(513),
                "walltime" => value["backend"]["time"] = json!("25:00:00"),
                "account" => value["backend"]["account"] = json!("other-account"),
                "runtime" => {
                    value["container"]["runtime_id"] = json!(format!("runtime.{}", "3".repeat(64)))
                }
                "image" => value["image_id"] = json!(format!("sha256:{}", "4".repeat(64))),
                "source" => value["source_id"] = json!(format!("source.{}", "5".repeat(64))),
                "input" => value["inputs"] = json!([{"asset_id":"unmaterialized"}]),
                "resume" => value["resume_from"] = json!({"checkpoint_id":"unverified"}),
                "run_directory" => {
                    value["storage"]["run_dir"] =
                        json!("/datapool/ml-expd-synthetic/runs/demo/another-run")
                }
                "cache_directory" => {
                    value["backend"]["apptainer_cache_dir"] = json!("/tmp/foreign-cache")
                }
                "attempt_resources" if filename.starts_with("attempts/") => {
                    value["resources"]["cpus"] = json!(16)
                }
                "authored" => {
                    value.as_object_mut().unwrap().remove("native_creation");
                }
                "foreign_format" => {
                    value["native_creation"]["format"] = json!("native-cloud-run.v1")
                }
                _ => {}
            }
            write(&path, &value);
        }
        if change == "attempt_running" {
            write(
                &f.root
                    .path()
                    .join("project/runs/train/attempts/attempt-001/status.json"),
                &json!({"project":"demo","run_id":"train","attempt_id":"attempt-001","state":"RUNNING"}),
            );
        }
        assert!(
            service
                .prepare("demo", "train", request, context(1))
                .is_err(),
            "{change}"
        );
        assert!(!f.slot().exists(), "{change}");
        assert!(!f.root.path().join("calls").exists(), "{change}");
    }
}

#[test]
fn concurrent_preparation_keeps_a_single_slot_and_submission_identity() {
    let f = Fixture::new();
    let service = Arc::new(f.service("ledger", true));
    let barrier = Arc::new(std::sync::Barrier::new(8));
    let threads: Vec<_> = (0..8)
        .map(|_| {
            let service = service.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                service.prepare("demo", "train", approval(), context(1))
            })
        })
        .collect();
    let mut ids = std::collections::BTreeSet::new();
    for thread in threads {
        match thread.join().unwrap() {
            Ok(view) => {
                ids.insert(view["submission_id"].as_str().unwrap().to_owned());
            }
            Err(crate::submissions::Error::Busy) => {}
            Err(error) => panic!("unexpected prepare failure: {error}"),
        }
    }
    assert_eq!(ids.len(), 1);
    let repeated = service
        .prepare("demo", "train", approval(), context(2))
        .unwrap();
    assert_eq!(repeated["reused"], true);
    assert!(ids.contains(repeated["submission_id"].as_str().unwrap()));
    assert_eq!(
        fs::read_dir(f.settings.registry_root.join("submissions/slots"))
            .unwrap()
            .count(),
        1
    );
    assert!(!f.root.path().join("calls").exists());
}
