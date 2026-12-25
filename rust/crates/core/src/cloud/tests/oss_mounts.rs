//! Directories of the object store that a job mounts.
use super::*;
use crate::datasets::oss;

fn mounted() -> Job {
    let mut job = job();
    let uri = oss::mount_uri("bucket", "us-southeast-1", "corpus-v2.1").unwrap();
    job.oss_mounts.insert("corpus-v2.1".into(), uri);
    job
}

#[test]
fn a_mount_adds_one_read_only_source_with_the_personal_role() {
    let plain = pai()
        .create_request(&job(), pai::Allocation::Guaranteed)
        .unwrap()
        .body
        .unwrap();
    let mut body = pai()
        .create_request(&mounted(), pai::Allocation::Guaranteed)
        .unwrap()
        .body
        .unwrap();
    let source = body["DataSources"].as_array_mut().unwrap().pop().unwrap();
    assert_eq!(body, plain);
    assert_eq!(
        source["Uri"],
        "oss://bucket.oss-us-southeast-1-internal.aliyuncs.com/public/datasets/corpus-v2.1/"
    );
    assert_eq!(source["MountPath"], "/mnt/oss/corpus-v2.1");
    assert_eq!(source["MountAccess"], "RO");
    assert_eq!(source["RoleArn"], pai().storage.unwrap().role_arn);
    let options: Value = serde_json::from_str(source["Options"].as_str().unwrap()).unwrap();
    assert!(
        options["fs.jindo.args"]
            .as_str()
            .unwrap()
            .starts_with("-oro ")
    );
}

#[test]
fn only_a_public_directory_of_the_same_region_is_mounted() {
    let refused = |name: &str, uri: &str| {
        let mut job = job();
        job.oss_mounts.insert(name.into(), uri.into());
        pai()
            .create_request(&job, pai::Allocation::Guaranteed)
            .is_err()
    };
    let here = "oss://bucket.oss-us-southeast-1-internal.aliyuncs.com/";
    assert!(!refused("a", &format!("{here}public/datasets/a/")));
    for (name, uri) in [
        ("b", format!("{here}public/datasets/a/")),
        ("a", format!("{here}public/datasets/")),
        ("a", format!("{here}users/bob/datasets/a/")),
        ("a", format!("{here}public/datasets/a")),
        (
            "a",
            "oss://bucket.oss-cn-hangzhou-internal.aliyuncs.com/public/datasets/a/".into(),
        ),
        ("../a", format!("{here}public/datasets/../a/")),
    ] {
        assert!(refused(name, &uri), "{name} {uri}");
    }
    let mut unmounted = pai();
    unmounted.storage = None;
    assert!(
        unmounted
            .create_request(&mounted(), pai::Allocation::Guaranteed)
            .is_err()
    );
}

/// Result sync reads no dataset, so a broken mount must not stop it.
#[test]
fn a_result_sync_of_a_mounted_job_mounts_nothing_and_keeps_its_name() {
    let request_id = "0123456789abcdef0123456789abcdef";
    let sync = exchange::Sync {
        request_id: request_id.into(),
        confirmation: "SYNC action-0123456789abcdef".into(),
    };
    assert_eq!(
        serde_json::to_value(sync.job(&mounted()).unwrap()).unwrap(),
        serde_json::to_value(sync.job(&job()).unwrap()).unwrap()
    );
}
