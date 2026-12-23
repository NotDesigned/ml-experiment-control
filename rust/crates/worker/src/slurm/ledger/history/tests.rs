use super::*;

#[test]
fn validation_only_locks_an_existing_attempt_sdk_lock() {
    let root = tempfile::tempdir().unwrap();
    let attempt = Directory::open(root.path(), false).unwrap();
    let sdk = attempt.create_new_child(OsStr::new("python-sdk")).unwrap();
    let name = OsStr::new("metrics.lock");
    assert!(validation_lock(&attempt).unwrap().is_none());
    assert!(!sdk.entry_exists(name).unwrap());
    sdk.create_lock_file(name).unwrap();
    let writer = || {
        sdk.lock(
            name,
            LockOptions {
                write: true,
                ..Default::default()
            },
        )
    };
    let reader = validation_lock(&attempt).unwrap().unwrap();
    assert_eq!(writer().unwrap_err().kind(), std::io::ErrorKind::WouldBlock);
    drop(reader);
    let _writer = writer().unwrap();
    assert!(validation_lock(&attempt).is_err());
}

#[test]
fn live_history_advances_while_each_prefix_recheck_sees_more_appends() {
    use std::os::unix::fs::FileExt;

    let mut file = tempfile::tempfile().unwrap();
    let config = helper::sha256_bytes(b"config");
    let root = tempfile::tempdir().unwrap();
    let attempt = Directory::open(root.path(), false).unwrap();
    let sdk = attempt.create_new_child(OsStr::new("python-sdk")).unwrap();
    let name = OsStr::new("metrics.lock");
    sdk.create_lock_file(name).unwrap();
    let writer_lock = || {
        sdk.lock(
            name,
            LockOptions {
                write: true,
                ..Default::default()
            },
        )
    };
    let mut expected = Vec::new();
    let mut step = 1;
    let append = |file: &File, bytes: &mut Vec<u8>, step: usize| {
        let line = format!("{{\"global_step\":{step}}}\n");
        file.write_all_at(line.as_bytes(), bytes.len() as u64)
            .unwrap();
        bytes.extend_from_slice(line.as_bytes());
    };
    append(&file, &mut expected, step);
    let initial = file.metadata().unwrap();
    let first =
        read_history_page(&mut file, &initial, None, Phase::Started, config.clone()).unwrap();
    let mut cursor = first.next;
    let mut received = first.bytes;
    let mut backlog = Vec::new();
    while backlog.len() < 2 * history::PAGE_BYTES {
        step += 1;
        backlog.extend_from_slice(format!("{{\"global_step\":{step}}}\n").as_bytes());
    }
    file.write_all_at(&backlog, cursor.offset_bytes).unwrap();
    expected.extend_from_slice(&backlog);

    for _ in 0..2 {
        let snapshot = file.metadata().unwrap();
        step += 1;
        append(&file, &mut expected, step);
        let mut writes = 0;
        let mut blocked = 0;
        let page = read_history_page_with_recheck(
            &mut file,
            &snapshot,
            Some(&cursor),
            Phase::Started,
            config.clone(),
            Some(&attempt),
            |writer| {
                let _lock = match writer_lock() {
                    Ok(lock) => lock,
                    Err(error) => {
                        assert_eq!(error.kind(), std::io::ErrorKind::WouldBlock);
                        blocked += 1;
                        return;
                    }
                };
                step += 1;
                append(writer, &mut expected, step);
                writes += 1;
            },
        )
        .unwrap();
        assert!(writes > 1);
        assert_eq!(blocked, (page.next.offset_bytes as usize).div_ceil(16384));
        // The pending append resumes as soon as final validation ends.
        let _lock = writer_lock().unwrap();
        step += 1;
        append(&file, &mut expected, step);
        assert_eq!(page.total_bytes, snapshot.len());
        assert_eq!(
            page.next.offset_bytes,
            cursor.offset_bytes + history::PAGE_BYTES as u64
        );
        assert!(!page.complete());
        received.extend(page.bytes);
        cursor = page.next;
        assert_eq!(cursor.prefix_sha256, helper::sha256_bytes(&received));
    }
    let final_snapshot = file.metadata().unwrap();
    let last = read_history_page(
        &mut file,
        &final_snapshot,
        Some(&cursor),
        Phase::Finished,
        config,
    )
    .unwrap();
    assert!(last.complete());
    received.extend(last.bytes);
    assert_eq!(received, expected);
}

#[test]
fn live_recheck_rejects_rewrite_of_already_hashed_cursor_bytes_during_growth() {
    reject_rewrite_during_pass(0);
}

#[test]
fn live_recheck_rejects_rewrite_after_first_chunk_of_second_pass() {
    reject_rewrite_during_pass(1);
}

fn reject_rewrite_during_pass(pass: usize) {
    use std::os::unix::fs::FileExt;

    let mut file = tempfile::tempfile().unwrap();
    let config = helper::sha256_bytes(b"config");
    file.write_all_at(b"{\"global_step\":1}\n", 0).unwrap();
    let initial = file.metadata().unwrap();
    let saved = read_history_page(&mut file, &initial, None, Phase::Started, config.clone())
        .unwrap()
        .next;
    file.write_all_at(&vec![b'a'; history::PAGE_BYTES], saved.offset_bytes)
        .unwrap();
    let snapshot = file.metadata().unwrap();
    file.write_all_at(b"tail", snapshot.len()).unwrap();

    let rewrite_at = pass * (snapshot.len() as usize).div_ceil(16384) + 1;
    let mut chunks = 0;
    let result = read_history_page_with_recheck(
        &mut file,
        &snapshot,
        Some(&saved),
        Phase::Started,
        config,
        None,
        |writer| {
            chunks += 1;
            if chunks == rewrite_at {
                writer.write_all_at(b"x", 0).unwrap();
            }
            writer
                .write_all_at(b"more", writer.metadata().unwrap().len())
                .unwrap();
        },
    );
    assert!(chunks > 1);
    assert!(chunks >= rewrite_at);
    assert!(matches!(result, Err(Error::Metadata)));
}

#[test]
fn stable_window_rejects_uncoordinated_growth_behind_read_position() {
    use std::os::unix::fs::FileExt;

    let mut file = tempfile::tempfile().unwrap();
    let bytes = vec![b'a'; history::PAGE_BYTES];
    file.write_all_at(&bytes, 0).unwrap();
    let snapshot = file.metadata().unwrap();
    let mut chunks = 0;
    let result = verify_stable_prefix(
        &mut file,
        &snapshot,
        snapshot.len(),
        &Sha256::digest(&bytes),
        |writer| {
            chunks += 1;
            if chunks == 1 {
                writer.write_all_at(b"x", 0).unwrap();
                writer.write_all_at(b"tail", snapshot.len()).unwrap();
            }
        },
    );
    assert!(chunks > 1);
    assert!(matches!(result, Err(Error::Metadata)));
}

#[test]
fn live_recheck_rejects_prefix_rewrites_and_loss_of_an_observed_tail() {
    use std::os::unix::fs::FileExt;

    let mut file = tempfile::tempfile().unwrap();
    file.write_all_at(&vec![b'a'; history::PAGE_BYTES], 0)
        .unwrap();
    let snapshot = file.metadata().unwrap();
    file.write_all_at(b"tail", snapshot.len()).unwrap();
    let config = helper::sha256_bytes(b"config");
    // Even a truncation outside the returned page loses observed data.
    assert!(
        read_history_page_with_recheck(
            &mut file,
            &snapshot,
            None,
            Phase::Started,
            config.clone(),
            None,
            |writer| writer.set_len(snapshot.len() + 1).unwrap(),
        )
        .is_err()
    );

    // Grow the tail while overwriting a byte still to be rehashed.
    assert!(
        read_history_page_with_recheck(
            &mut file,
            &snapshot,
            None,
            Phase::Started,
            config,
            None,
            |writer| {
                writer.write_all_at(b"x", snapshot.len() - 1).unwrap();
                writer.write_all_at(b"more", snapshot.len() + 1).unwrap();
            },
        )
        .is_err()
    );
}

#[test]
fn live_history_resumes_across_append_without_skipping_or_replaying_bytes() {
    use std::os::unix::fs::FileExt;

    let mut file = tempfile::tempfile().unwrap();
    let config = helper::sha256_bytes(b"config");
    let first = b"{\"step\":1}\n";
    let line = b"{\"step\":2}\n";
    let backlog = line.repeat(history::PAGE_BYTES / line.len() + 2);
    let tail = b"{\"step\":3}\n";
    file.write_all_at(first, 0).unwrap();
    let initial = file.metadata().unwrap();
    let saved = read_history_page(&mut file, &initial, None, Phase::Started, config.clone())
        .unwrap()
        .next;

    file.write_all_at(&backlog, saved.offset_bytes).unwrap();
    let before = file.metadata().unwrap();
    // Deterministically append between snapshot and validation.
    file.write_all_at(tail, before.len()).unwrap();
    let read = |file: &mut File, snapshot: &Metadata, cursor: &Cursor, phase| {
        read_history_page(file, snapshot, Some(cursor), phase, config.clone())
    };
    assert!(read(&mut file, &before, &saved, Phase::Finished).is_err());
    let page = read(&mut file, &before, &saved, Phase::Started).unwrap();
    assert_eq!(page.bytes.len(), history::PAGE_BYTES);
    assert!(!page.complete());
    let current = file.metadata().unwrap();
    let rest = read(&mut file, &current, &page.next, Phase::Finished).unwrap();
    assert!(rest.complete());
    assert_eq!(
        [page.bytes, rest.bytes].concat(),
        [backlog.as_slice(), tail.as_slice()].concat()
    );

    file.write_all_at(b"x", 0).unwrap();
    assert!(read(&mut file, &before, &saved, Phase::Started).is_err());
    file.set_len(saved.offset_bytes - 1).unwrap();
    let truncated = file.metadata().unwrap();
    assert!(read(&mut file, &truncated, &saved, Phase::Started).is_err());
}

#[test]
fn history_tolerates_partial_state_counts_but_requires_same_worker_evidence() {
    let before = Observation {
        contract: ml_exp_core::managed::evidence::CONTRACT.into(),
        identity: ml_exp_core::launch::Identity {
            project: "demo".into(),
            run_id: "eval".into(),
            attempt_id: "attempt-001".into(),
        },
        manifest_sha256: helper::sha256_bytes(b"manifest"),
        phase: Phase::Started,
        safe_to_retry: false,
        receipt: None,
        runtime_environment_sha256: None,
        state_bytes: Some(1739884954),
        state_files: Some(11916),
        fs_avail_bytes: None,
        fs_total_bytes: None,
    };
    let mut after = before.clone();
    after.state_bytes = Some(1746880558);
    after.state_files = Some(12145);
    assert!(stable_worker(&before, &after).is_ok());
    after.phase = Phase::Finished;
    assert!(stable_worker(&before, &after).is_err());
    let finished = after.clone();
    after.state_files = None;
    assert!(stable_worker(&finished, &after).is_ok());
    after.identity.attempt_id = "attempt-002".into();
    assert!(stable_worker(&finished, &after).is_err());
}
