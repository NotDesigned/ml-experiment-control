//! Public OSS directories: what a client may list, and what a job mounts.
use super::*;

const LISTED: &[u8] = b"<ListBucketResult><IsTruncated>false</IsTruncated><Contents><Key>public%2Fdatasets%2Fcorpus-v2.1%2Fpart-0.parquet</Key><LastModified>2026-10-23T01:07:53.000Z</LastModified><Size>1024</Size></Contents></ListBucketResult>";
const NOTHING: &[u8] = b"<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>";

/// The service with a bucket in the region of its PAI executor.
fn service(f: &Fixture, endpoint: &str) -> (Arc<FakeOss>, Service) {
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
