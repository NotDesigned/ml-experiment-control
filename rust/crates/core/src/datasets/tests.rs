use super::*;
#[test]
fn a_slow_part_fits_each_layer_including_read_back() {
    let full = 16 * 1024 * 1024;
    assert_eq!(part_input_seconds(1024), 90);
    assert!(part_input_seconds(full) > full / (64 * 1024));
    assert_eq!(part_input_seconds(u64::MAX), part_input_seconds(PART_BYTES));
    for bytes in [1, 1024, PART_BYTES] {
        assert!(part_gateway_seconds(bytes) > part_input_seconds(bytes));
        assert!(part_request_seconds(bytes) > 90 + part_gateway_seconds(bytes) + 15);
        assert!(part_gateway_seconds(bytes) + 15 < TRANSFER_SECONDS);
    }
}
fn definition() -> Definition {
    Definition {
        sha256: "1".repeat(64),
        archive_bytes: 5 * 1024 * 1024 * 1024,
        files: vec![FileReceipt {
            path: "train.bin".into(),
            sha256: "2".repeat(64),
            bytes: 5 * 1024 * 1024 * 1024 - 4096,
        }],
    }
}
fn target() -> Target {
    Target {
        backend_id: "slurm".into(),
        profile_sha256: format!("sha256:{}", "3".repeat(64)),
        storage_scope: format!("sha256:{}", "4".repeat(64)),
    }
}
#[test]
fn the_manifest_budget_is_exact_and_mounts_enforce_it() {
    let receipt = oversized_receipt("demo", &target(), "/data");
    receipt.validate().unwrap();
    let mount = |receipt: Receipt| Mount {
        name: "train".into(),
        receipt,
    };
    let oversized = [mount(receipt.clone())];
    assert_eq!(manifest_budget(&oversized), Err(ManifestsTooLarge));
    assert_eq!(mounts(&oversized), Err(Error));
    // Pad a shorter inventory so the serialized mounts land exactly on the budget.
    let mut exact = receipt;
    exact.definition.files.truncate(1000);
    let size = |receipt: &Receipt| serde_json::to_vec(&[mount(receipt.clone())]).unwrap().len();
    let room = MAX_MANIFEST_BYTES - size(&exact);
    exact.root.push_str(&"x".repeat(room));
    assert_eq!(size(&exact), MAX_MANIFEST_BYTES);
    assert_eq!(manifest_budget(&[mount(exact.clone())]), Ok(()));
    exact.root.push('x');
    assert_eq!(manifest_budget(&[mount(exact)]), Err(ManifestsTooLarge));
}
#[test]
fn a_definition_admitted_at_upload_fits_a_run_alone() {
    let files = |count: usize| Definition {
        sha256: "1".repeat(64),
        archive_bytes: 1024 * 1024,
        files: (0..count)
            .map(|n| FileReceipt {
                path: format!("dataset/tasks/sample-{n:05}.bin"),
                sha256: "2".repeat(64),
                bytes: 128,
            })
            .collect(),
    };
    assert_eq!(files(1900).manifest_budget(), Ok(()));
    assert_eq!(files(2000).manifest_budget(), Err(ManifestsTooLarge));
    // Land exactly on the limit, then wrap it in the largest mount there can be.
    let mut exact = files(1000);
    let size = |d: &Definition| serde_json::to_vec(d).unwrap().len();
    let room = MAX_DEFINITION_BYTES - size(&exact);
    exact.files[0].path.push_str(&"x".repeat(room));
    assert_eq!(size(&exact), MAX_DEFINITION_BYTES);
    assert_eq!(exact.manifest_budget(), Ok(()));
    let mut target = target();
    target.backend_id = "b".repeat(128);
    let mount = Mount {
        name: "n".repeat(128),
        receipt: Receipt {
            contract: CONTRACT.into(),
            project: "p".repeat(128),
            target,
            asset_id: exact.asset_id(),
            root: format!("/{}", "r".repeat(4095)),
            definition: exact.clone(),
        },
    };
    assert_eq!(manifest_budget(&[mount]), Ok(()));
    exact.files[0].path.push('x');
    assert_eq!(exact.manifest_budget(), Err(ManifestsTooLarge));
}
#[test]
fn datasets_above_four_gib_are_chunked_without_truncation() {
    let d = definition();
    d.validate().unwrap();
    assert_eq!(d.part_count().unwrap(), 320);
    assert_eq!(d.part_size(319).unwrap(), PART_BYTES);
    assert!(d.part_size(320).is_err());
}
/// As many nodes per byte as a valid State can hold: the most files, in their
/// shortest unique paths, and the rest of the room in parts.
fn dense(parts: u64) -> (State, Receipt) {
    let definition = Definition {
        sha256: "1".repeat(64),
        archive_bytes: parts * PART_BYTES,
        files: (0..crate::artifacts::MAX_FILES)
            .map(|i| FileReceipt {
                path: format!("{i:04x}"),
                sha256: "2".repeat(64),
                bytes: 0,
            })
            .collect(),
    };
    let asset_id = definition.asset_id();
    let receipt = Receipt {
        contract: CONTRACT.into(),
        project: "demo".into(),
        target: target(),
        asset_id: asset_id.clone(),
        definition: definition.clone(),
        root: format!("/data/demo/{asset_id}/tree"),
    };
    let state = State {
        contract: CONTRACT.into(),
        project: "demo".into(),
        target: target(),
        asset_id,
        definition,
        parts: (0..parts)
            .map(|number| {
                let part = multipart::PartRecord {
                    sha256: "5".repeat(64),
                    bytes: PART_BYTES,
                };
                (number, part)
            })
            .collect(),
        ready: None,
    };
    (state, receipt)
}
fn ready(state: &State, receipt: &Receipt) -> State {
    let mut next = state.clone();
    next.ready = Some(receipt.clone());
    next
}
/// Cleanup deletes the parts once READY is saved, so a State must be refused at
/// admission unless the frame and the parse can still carry it afterwards.
#[test]
fn every_admitted_state_still_reads_back_and_a_larger_one_is_refused_before_publish() {
    let (one, receipt) = dense(1);
    let empty = serde_json::to_vec(&ready(&one, &receipt)).unwrap().len();
    // No part record serializes to more than 103 bytes below 100,000 parts.
    let fits = (MAX_METADATA - 4096 - empty) as u64 / 103;
    let (state, receipt) = dense(fits);
    let admitted = state.publish(receipt).unwrap();
    assert_eq!(
        decode::<State>(&encode(&admitted).unwrap()).unwrap(),
        admitted
    );

    let (state, receipt) = dense(fits + 1000);
    state.validate().unwrap();
    assert!(state.publish(receipt).is_err());
}
#[test]
fn durable_parts_cannot_disappear_or_change_and_incomplete_data_is_not_ready() {
    let s = State::new("demo".into(), target(), definition()).unwrap();
    let part = multipart::PartRecord {
        sha256: "5".repeat(64),
        bytes: PART_BYTES,
    };
    let next = s.record_part(0, part.clone()).unwrap();
    // Several at once are all recorded, or none is.
    let mut several = BTreeMap::from([(0, part.clone()), (1, part.clone())]);
    let both = next.record_parts(several.clone()).unwrap();
    assert_eq!(both, next.record_part(1, part.clone()).unwrap());
    several.get_mut(&0).unwrap().sha256 = "6".repeat(64);
    assert!(next.record_parts(several.clone()).is_err());
    assert!(
        s.record_parts(BTreeMap::from([(320, part.clone())]))
            .is_err()
    );
    assert!(next.validate_successor(&s).is_err());
    assert_eq!(next.record_part(0, part).unwrap(), next);
    assert!(
        next.record_part(
            0,
            multipart::PartRecord {
                sha256: "6".repeat(64),
                bytes: PART_BYTES
            }
        )
        .is_err()
    );
    let receipt = Receipt {
        contract: CONTRACT.into(),
        project: s.project.clone(),
        target: s.target.clone(),
        asset_id: s.asset_id.clone(),
        definition: s.definition.clone(),
        root: format!("/data/demo/{}/tree", s.asset_id),
    };
    assert!(s.publish(receipt).is_err());
}
#[test]
fn unsafe_paths_and_file_directory_collisions_are_rejected() {
    for p in ["hidden/.env", "secrets/token", "token.key"] {
        assert!(path(p));
    }
    for p in ["../x", "/x", "a\nb"] {
        assert!(!path(p));
    }
    let mut d = definition();
    d.files.push(FileReceipt {
        path: "train.bin/x".into(),
        sha256: "2".repeat(64),
        bytes: 0,
    });
    assert!(d.validate().is_err());
    assert!(!root_path("/data:rw"));
}
#[test]
fn summaries_never_promote_an_incomplete_upload_to_a_ready_cache() {
    let state = State::new("demo".into(), target(), definition()).unwrap();
    let summary = Summary::from_state(&state, false).unwrap();
    assert_eq!(summary.status, "UPLOADING");
    assert_eq!(summary.archive_bytes, 5 * 1024 * 1024 * 1024);
    assert!(Summary::from_state(&state, true).is_err());
    let mut complete = state;
    for number in 0..complete.definition.part_count().unwrap() {
        complete.parts.insert(
            number,
            multipart::PartRecord {
                sha256: "3".repeat(64),
                bytes: complete.definition.part_size(number).unwrap(),
            },
        );
    }
    assert_eq!(
        Summary::from_state(&complete, true).unwrap().status,
        "ARCHIVED"
    );
    let receipt = Receipt {
        contract: CONTRACT.into(),
        project: complete.project.clone(),
        target: complete.target.clone(),
        asset_id: complete.asset_id.clone(),
        definition: complete.definition.clone(),
        root: format!("/data/demo/{}/tree", complete.asset_id),
    };
    let ready = complete.publish(receipt).unwrap();
    assert_eq!(Summary::from_state(&ready, true).unwrap().status, "READY");
}
