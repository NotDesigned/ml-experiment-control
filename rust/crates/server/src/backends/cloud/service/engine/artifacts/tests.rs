use super::*;

/// A frozen worker from before part CRCs still completes; a current one names them.
#[test]
fn complete_from_an_old_worker_carries_no_crc_and_a_new_one_does() {
    let old: ArtifactOperation = serde_json::from_value(json!({"kind":"complete"})).unwrap();
    assert!(matches!(old, ArtifactOperation::Complete { part_crc64 } if part_crc64.is_empty()));
    let new: ArtifactOperation =
        serde_json::from_value(json!({"kind":"complete","part_crc64":[1,2]})).unwrap();
    assert!(matches!(new, ArtifactOperation::Complete { part_crc64 } if part_crc64 == [1, 2]));
    assert!(
        serde_json::from_value::<ArtifactOperation>(json!({"kind":"complete","other":1})).is_err()
    );
    // What an old server would be sent by a worker with no CRCs is unchanged.
    assert_eq!(
        serde_json::to_value(ArtifactOperation::Complete { part_crc64: vec![] }).unwrap(),
        json!({"kind":"complete"})
    );
}
