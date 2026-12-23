use super::*;

#[test]
fn slurm_worker_unwind_preserves_claim_only_until_expiry() {
    let receipts = SharedReceipts::default();
    let key = "a".repeat(32);
    let failure = std::panic::catch_unwind(|| {
        let _claim = ExecClaim::acquire(&receipts, &key).unwrap();
        panic!("synthetic worker failure");
    });
    assert!(failure.is_err());
    let mut cache = locked(&receipts).unwrap();
    assert_eq!(
        cache.lookup(&key).unwrap_err().code,
        "EXEC_RESULT_UNAVAILABLE"
    );
    assert_eq!(cache.claim(&key).unwrap_err().code, "EXEC_ALREADY_STARTED");
    let Some(Receipt::Finished(at, None)) = cache.0.get_mut(&key) else {
        panic!("missing failed claim")
    };
    *at -= Duration::from_secs(301);
    cache.claim(&key).unwrap();
}

#[test]
fn completed_worker_releases_the_lock_and_publishes_its_result() {
    let receipts = SharedReceipts::default();
    let key = "c".repeat(32);
    let bytes = Bytes::from_static(br#"{"state":"SUCCEEDED","exit_code":0}"#);
    {
        let mut claim = ExecClaim::acquire(&receipts, &key).unwrap();
        let mut cache = receipts.try_lock().unwrap();
        assert!(cache.lookup(&key).unwrap().is_none());
        assert_eq!(cache.claim(&key).unwrap_err().code, "EXEC_ALREADY_STARTED");
        claim.result = Some(bytes.clone());
    }
    let mut cache = locked(&receipts).unwrap();
    assert_eq!(cache.lookup(&key).unwrap(), Some(bytes));
    assert_eq!(cache.claim(&key).unwrap_err().code, "EXEC_ALREADY_STARTED");
}

#[test]
fn slurm_receipts_are_single_claim_scoped_and_expire() {
    let mut cache = Receipts::default();
    let key = "a".repeat(32);
    cache.claim(&key).unwrap();
    assert!(cache.lookup(&key).unwrap().is_none());
    assert_eq!(cache.claim(&key).unwrap_err().code, "EXEC_ALREADY_STARTED");
    let bytes = Bytes::from_static(br#"{"state":"FAILED","exit_code":7}"#);
    cache.finish(&key, Some(bytes.clone()));
    assert!(cache.lookup(&"b".repeat(32)).is_err());
    assert_eq!(cache.lookup(&key).unwrap(), Some(bytes));
    assert!(cache.claim(&key).is_err());
    let Some(Receipt::Finished(at, _)) = cache.0.get_mut(&key) else {
        panic!("missing receipt")
    };
    *at -= Duration::from_secs(301);
    assert!(cache.lookup(&key).is_err());
    cache.claim(&key).unwrap();
    cache.finish(&key, None);
    assert!(cache.lookup(&key).is_err());
    assert!(cache.claim(&key).is_err());
}
