//! Public OSS directories: what a client may list, and what a job mounts.
use super::*;

const LISTED: &[u8] = b"<ListBucketResult><IsTruncated>false</IsTruncated><Contents><Key>public%2Fdatasets%2Fcorpus-v2.1%2Fpart-0.parquet</Key><LastModified>2026-10-23T01:07:53.000Z</LastModified><Size>1024</Size></Contents></ListBucketResult>";
const NOTHING: &[u8] = b"<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>";

/// The service with a bucket in the region of its PAI executor.
pub(super) fn service(f: &Fixture, endpoint: &str) -> (Arc<FakeOss>, Service) {
    let credentials = f.temp.path().join("oss-credentials");
    private(
        &credentials,
        &json!({"access_key_id":"id","access_key_secret":"secret"}),
    );
    let mut config: Value = serde_json::from_slice(&f.config).unwrap();
    config["artifacts"] = json!({"endpoint":endpoint,"bucket":"bucket",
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
    (oss, service)
}
/// What the bucket answers to every listing from now on.
fn holds(oss: &FakeOss, listing: &[u8]) {
    oss.objects
        .lock()
        .unwrap()
        .insert("/".into(), listing.to_vec());
}
fn exec(f: &Fixture, service: &Service, name: &str) -> cloud::Result<Value> {
    let request = json!({"executor":f.executor,"image":f.runtime.image,"command":["ls"],"shared_data":[name]});
    service.start_ephemeral_exec(
        serde_json::from_value(request).unwrap(),
        T_EXECUTE,
        &AtomicBool::new(false),
    )
}

#[test]
fn an_exec_mounts_a_public_directory_read_only_with_the_role_of_the_job() {
    let f = Fixture::new(Kind::Pai);
    let (oss, service) = service(&f, "oss-us-southeast-1.aliyuncs.com");
    holds(&oss, LISTED);
    let started = exec(&f, &service, "corpus-v2.1").unwrap();
    assert_eq!(
        started["shared_datasets"],
        json!({"corpus-v2.1":"/mnt/oss/corpus-v2.1"})
    );
    assert_eq!(f.provider.creates(), 1);
    let body = f.provider.world().created.clone().unwrap();
    let mounts = body["DataSources"].as_array().unwrap();
    assert_eq!(mounts.len(), 4);
    assert_eq!(
        mounts[3]["Uri"],
        "oss://bucket.oss-us-southeast-1-internal.aliyuncs.com/public/datasets/corpus-v2.1/"
    );
    assert_eq!(mounts[3]["MountPath"], "/mnt/oss/corpus-v2.1");
    assert_eq!(
        mounts[3]["RoleArn"],
        "acs:ram::12345:role/pai-data-researcher"
    );
    assert!(mounts.iter().all(|mount| mount["MountAccess"] == "RO"));
    let command = body["UserCommand"].as_str().unwrap();
    assert!(command.contains("ML_EXP_SHARED_CORPUS_V2_1"));
    assert!(command.contains("DATASETS_JSON"));

    let two = json!({"executor":f.executor,"image":f.runtime.image,"command":["ls"],
        "shared_data":["corpus-v2.1","corpus_v2_1"]});
    let refused = service
        .start_ephemeral_exec(
            serde_json::from_value(two).unwrap(),
            T_EXECUTE,
            &AtomicBool::new(false),
        )
        .unwrap_err();
    assert_eq!(refused.code, "SHARED_DATASET_NAMES_COLLIDE");
    assert_eq!(f.provider.creates(), 1);
}

fn mounted(f: &Fixture, run: &str) -> CreateRun {
    let mut request = f.run_request(run);
    request.shared_data = vec!["corpus-v2.1".into()];
    request
}

/// Every way to create a Run asks whether the directory exists, and only then. The Run
/// freezes the mount, and neither the bucket nor the configuration is asked again.
#[test]
fn a_run_freezes_its_mount_and_keeps_it_without_the_bucket() {
    let f = Fixture::new(Kind::Pai);
    let (oss, service) = service(&f, "oss-us-southeast-1.aliyuncs.com");
    let asked = || oss.methods.lock().unwrap().len();
    holds(&oss, NOTHING);
    let refused = service
        .create_run("demo", mounted(&f, "train"), T_CREATE)
        .unwrap_err();
    assert_eq!(refused.code, "SHARED_DATASET_NOT_FOUND");
    assert!(!f.run_directory("train").exists());
    holds(&oss, LISTED);
    let created = service
        .create_run("demo", mounted(&f, "train"), T_CREATE)
        .unwrap();
    assert_eq!(asked(), 2);
    holds(&oss, NOTHING);
    service
        .create_run("demo", mounted(&f, "train"), T_CREATE)
        .unwrap();
    assert_eq!(asked(), 2);
    let uri = "oss://bucket.oss-us-southeast-1-internal.aliyuncs.com/public/datasets/corpus-v2.1/";
    for name in ["manifest.json", "attempts/attempt-001/attempt.json"] {
        let path = f.run_directory("train").join(name);
        let document: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        let options = &document["native_cloud"];
        assert_eq!(options["oss_mounts"], json!({ "corpus-v2.1": uri }));
        assert_eq!(
            options["shared_datasets"],
            json!({"corpus-v2.1":"/mnt/oss/corpus-v2.1"})
        );
    }
    drop(service);

    // This server has no bucket at all.
    let service = f.open();
    let again = service
        .create_run("demo", mounted(&f, "train"), T_CREATE)
        .unwrap();
    assert_eq!(again["run_sha256"], created["run_sha256"]);
    let prepared = f.prepare(&service, "train");
    let action = prepared["submission_id"].as_str().unwrap();
    let execution = f.saved("train", "attempt-001");
    assert_eq!(execution.job.oss_mounts["corpus-v2.1"], uri);
    f.provider.bind(&execution.job);
    f.execute(&service, action).unwrap();
    let body = f.provider.world().created.clone().unwrap();
    assert_eq!(body["DataSources"][3]["Uri"], uri);
    assert_eq!(body["DataSources"][3]["MountAccess"], "RO");
    // Only the dataset is read-only. The Run still writes its own state.
    assert_eq!(body["DataSources"][0]["MountAccess"], "RW");
    let refused = service
        .create_run("demo", mounted(&f, "other"), T_CREATE)
        .unwrap_err();
    assert_eq!(refused.code, "SHARED_DATASET_NOT_FOUND");
}

#[test]
fn a_run_without_a_mount_freezes_no_word_about_mounts() {
    let f = Fixture::new(Kind::Pai);
    let (_oss, service) = service(&f, "oss-us-southeast-1.aliyuncs.com");
    f.ready(&service, "train");
    for name in ["manifest.json", "attempts/attempt-001/attempt.json"] {
        let text = fs::read_to_string(f.run_directory("train").join(name)).unwrap();
        assert!(!text.contains("oss_mounts") && !text.contains("shared_datasets"));
    }
}

/// `ml-exp data ls --shared` and the checks before a submission read this row.
#[test]
fn an_executor_offers_the_public_directories_and_asks_once_a_minute() {
    let capabilities = |service: &Service| {
        service.refresh_public_directories();
        service.catalogue().unwrap().remove(0)["capabilities"].clone()
    };
    let offered = |service: &Service| capabilities(service)["shared_datasets"].clone();
    let root = b"<ListBucketResult><IsTruncated>false</IsTruncated><CommonPrefixes><Prefix>public%2Fdatasets%2Fcorpus-v2.1%2F</Prefix></CommonPrefixes><CommonPrefixes><Prefix>public%2Fdatasets%2Ftwo%20words%2F</Prefix></CommonPrefixes></ListBucketResult>";
    let f = Fixture::new(Kind::Pai);
    let (oss, service) = service(&f, "oss-us-southeast-1.aliyuncs.com");
    holds(&oss, root);
    // Health reads the same row and asks nobody.
    service.catalogue().unwrap();
    assert!(oss.methods.lock().unwrap().is_empty());
    let first = offered(&service);
    assert_eq!(first.as_array().unwrap().len(), 1);
    assert_eq!(first[0]["name"], "corpus-v2.1");
    assert_eq!(first[0]["path"], "/mnt/oss/corpus-v2.1");
    oss.objects.lock().unwrap().clear();
    assert_eq!(offered(&service), first);
    assert_eq!(oss.methods.lock().unwrap().len(), 1);

    // Another region cannot be mounted, and a bucket that is down offers nothing.
    for (endpoint, listing, incomplete) in [
        ("oss-cn-example.aliyuncs.com", Some(&root[..]), Value::Null),
        ("oss-us-southeast-1.aliyuncs.com", None, json!(true)),
    ] {
        let f = Fixture::new(Kind::Pai);
        let (oss, service) = self::service(&f, endpoint);
        if let Some(listing) = listing {
            holds(&oss, listing);
        }
        let row = capabilities(&service);
        assert_eq!(row["shared_datasets"], Value::Null);
        assert_eq!(row["shared_datasets_incomplete"], incomplete);
    }
}

#[test]
fn a_directory_that_cannot_be_mounted_starts_no_job() {
    let refused = |endpoint: &str, listing: Option<&[u8]>, name: &str| {
        let f = Fixture::new(Kind::Pai);
        let (oss, service) = service(&f, endpoint);
        if let Some(listing) = listing {
            holds(&oss, listing);
        }
        let code = exec(&f, &service, name).unwrap_err().code;
        assert_eq!(f.provider.creates(), 0);
        code
    };
    let here = "oss-us-southeast-1.aliyuncs.com";
    let missing = "SHARED_DATASET_NOT_FOUND";
    assert_eq!(refused(here, Some(NOTHING), "corpus-v2.1"), missing);
    assert_eq!(refused(here, Some(LISTED), "../models"), missing);
    assert_eq!(
        refused("oss-cn-example.aliyuncs.com", Some(LISTED), "corpus-v2.1"),
        missing
    );
    // No answer is not an empty directory.
    assert_eq!(
        refused(here, None, "corpus-v2.1"),
        "OSS_LISTING_UNAVAILABLE"
    );
}

#[test]
fn a_client_lists_only_the_approved_directories() {
    let f = Fixture::new(Kind::Pai);
    let (oss, service) = service(&f, "oss-us-southeast-1.aliyuncs.com");
    holds(&oss, LISTED);
    assert!(service.lists_oss());
    let view = service
        .oss_listing(Some("public/datasets/corpus-v2.1/"), None)
        .unwrap();
    assert_eq!(view["bucket"], "bucket");
    assert_eq!(
        view["roots"],
        json!(["public/datasets/", "users/alice/datasets/"])
    );
    assert_eq!(view["files"][0]["name"], "part-0.parquet");
    assert_eq!(view["files"][0]["bytes"], 1024);
    assert_eq!(view["next"], Value::Null);
    holds(&oss, NOTHING);
    let wrong = service.oss_listing(Some("public/datasets/typo/"), None);
    assert_eq!(wrong.unwrap_err().code, "OSS_DIRECTORY_NOT_FOUND");
    let root = service.oss_listing(None, None).unwrap();
    assert_eq!(root["directories"], json!([]));
    for prefix in ["public/", "users/bob/datasets/", "public/datasets/../"] {
        let refused = service.oss_listing(Some(prefix), None).unwrap_err();
        assert_eq!(refused.code, "OSS_DATASET_SCOPE_DENIED");
    }
    let plain = f.open();
    assert!(!plain.lists_oss());
    assert_eq!(
        plain.oss_listing(None, None).unwrap_err().code,
        "OSS_LISTING_UNSUPPORTED"
    );
    assert!(f.provider.calls().is_empty());
}
