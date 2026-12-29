//! Repeated fills, reconciliation and cancellation.
use super::*;

impl MetricGap {
    fn status_views(&self) -> (Value, Value) {
        let attempt = Some("attempt-001");
        let meta = self
            .service
            .run_list_meta("demo", "train", attempt)
            .unwrap()
            .unwrap();
        let detail = self
            .service
            .project_view(json!({}), "demo", "train", attempt, T_RECONCILE)
            .unwrap();
        (meta, detail)
    }

    fn assert_metric_views(&self, complete: bool, invalid: u64) {
        let (meta, detail) = self.status_views();
        for observation in [&meta, &detail["worker_observation"]] {
            assert_eq!(observation["metrics_complete"], complete);
            assert_eq!(observation["metrics_invalid_lines"], invalid);
        }
    }

    pub(super) fn journal(&self) -> Vec<Value> {
        let registry = &self.f.settings.registry_root;
        let (_, workspace) = read_config::workspace(registry).unwrap();
        let store = ml_exp_server::records::Store::open(registry, &workspace).unwrap();
        let guard = store.guard("demo", "train").unwrap();
        let scope = store.scope(&guard, "attempt-001").unwrap();
        store
            .events(&guard, &scope, 0, 1_000_000)
            .unwrap()
            .into_iter()
            .map(|row| row.payload)
            .collect()
    }

    /// Each metric the journal holds, by name and step, and how often.
    pub(super) fn metric_counts(&self) -> BTreeMap<(String, u64), usize> {
        let mut counts = BTreeMap::new();
        for payload in self.journal() {
            if payload["kind"] != "metrics" {
                continue;
            }
            for observation in payload["observations"].as_array().unwrap() {
                assert_eq!(observation["status"], "VALID", "{observation}");
                let key = (
                    observation["name"].as_str().unwrap().to_owned(),
                    observation["step"].as_u64().unwrap(),
                );
                *counts.entry(key).or_insert(0) += 1;
            }
        }
        counts
    }

    /// Every record the training wrote, by name and step.
    pub(super) fn written(&self) -> BTreeMap<(String, u64), usize> {
        let mut counts = BTreeMap::new();
        let text = String::from_utf8(self.metrics.clone()).unwrap();
        for line in text.lines() {
            let record: Value = serde_json::from_str(line).unwrap();
            let key = (
                record["name"].as_str().unwrap().to_owned(),
                record["step"].as_u64().unwrap(),
            );
            *counts.entry(key).or_insert(0) += 1;
        }
        counts
    }

    pub(super) fn drained(&self) -> Vec<Value> {
        self.journal()
            .into_iter()
            .filter(|p| p["kind"] == "lifecycle" && p["data"]["phase"] == "METRICS_DRAINED")
            .collect()
    }

    pub(super) fn gap_slot(&self) -> std::path::PathBuf {
        self.f
            .settings
            .registry_root
            .join("cloud-submissions/slots")
            .join(format!(
                "{}.json.metric-gap.json",
                native::attempt_slot("demo", "train", "attempt-001").unwrap()
            ))
    }
}

#[test]
fn terminal_log_conflicts_survive_incomplete_exchanges_until_each_stream_matches() {
    use ml_exp_core::managed::remote::{Problem, Window};

    let mut g = MetricGap::new();
    g.f.provider.world().status_override = Some("Succeeded".into());
    g.service
        .refresh(&g.action, T_RECONCILE, &AtomicBool::new(false))
        .unwrap();
    let mut packet = g.packet(1, None, (0, 0, 0), true);
    packet.history = None;
    let stdout = packet.evidence.stdout.clone();
    let stderr = packet.evidence.stderr.clone();
    let mut wrong = stdout.clone();
    wrong.text.replace_range(5..6, "9");
    let mut flagged = wrong.clone();
    flagged.problem = Some(Problem::HashMismatch);
    let missing = Window::unavailable(Problem::Missing);
    let mut send = |g: &MetricGap, out: Window, err: Window, expected: &str| {
        packet.evidence.stdout = out;
        packet.evidence.stderr = err;
        g.receive(&packet);
        g.receive(&packet);
        let (meta, view) = g.status_views();
        let scheduler = &view["evidence"]["scheduler"];
        assert_eq!(view["worker_observation"]["sequence"], packet.sequence);
        assert_eq!(scheduler["state"], "SUCCEEDED");
        assert_eq!(meta["run_state"], expected);
        assert_eq!(view["run_state"], expected);
        assert_eq!(scheduler["detail"]["run_state"], expected);
        let code = &scheduler["detail"]["training_diagnostic"];
        if expected == "UNVERIFIED" {
            assert_eq!(code, "TRAINING_LOG_HASH_MISMATCH");
        } else {
            assert!(code.is_null());
        }
        packet.previous_sha256 = Some(packet.sha256().unwrap());
        packet.sequence += 1;
    };
    send(&g, flagged, stderr.clone(), "UNVERIFIED");
    g.restart();
    for problem in [
        Problem::Missing,
        Problem::Unavailable,
        Problem::Changed,
        Problem::Truncated,
        Problem::InvalidUtf8,
    ] {
        let unavailable = Window::unavailable(problem);
        send(&g, unavailable, stderr.clone(), "UNVERIFIED");
    }
    // The server also detects a complete but incorrect sample without a worker flag.
    send(&g, wrong.clone(), wrong, "UNVERIFIED");
    send(&g, stdout.clone(), missing.clone(), "UNVERIFIED");
    let changed = Window::unavailable(Problem::Changed);
    send(&g, missing, changed, "UNVERIFIED");
    send(&g, stdout, stderr, "SUCCEEDED");
    assert_eq!(g.f.provider.creates(), 1);
}

#[test]
fn unfinished_publication_rechecks_registered_copies_after_sync() {
    use ml_exp_core::checkpoints::archive;
    let g = MetricGap::with_archive(true);
    assert!(g.package.checkpoint_archive);
    let context = g.package.checkpoint_context.as_ref().unwrap();
    let store = ml_exp_server::checkpoints::Store::open(&g.f.settings.registry_root).unwrap();
    g.receive(&g.packet(1, None, (0, PAGE, PAGE + 9000), false));
    let synced = || {
        g.service
            .receive_checkpoint_archive(
                &context.project,
                &context.run_id,
                &context.attempt_id,
                &g.package.channel.token,
                archive::Request {
                    package_sha256: helper::sha256_bytes(&serde_json::to_vec(&g.package).unwrap()),
                    operation: archive::Operation::Synced,
                },
                T_RECONCILE,
            )
            .unwrap()["recorded"]
            .as_bool()
            .unwrap()
    };
    assert!(!synced());
    g.f.provider.world().terminal = true;
    g.service
        .refresh(&g.action, T_RECONCILE, &AtomicBool::new(false))
        .unwrap();
    assert!(g.try_publish(&g.metrics).is_err());
    assert!(synced());

    // A late registration invalidates the previously sufficient set of copies.
    let ready = json!({"step":4,"files":[{
        "path":"checkpoints/step-0004/state.bin","bytes":7,"sha256":"d".repeat(64)
    }]});
    let document = store.register(context, &ready, T_RECONCILE).unwrap();
    assert!(!synced());
    assert!(g.try_publish(&g.metrics).is_err());
    assert_eq!(
        g.service.artifacts(&g.action).unwrap_err().code,
        "ARTIFACT_NOT_PUBLISHED"
    );

    let receipt = archive::Receipt::new(&document, T_RECONCILE, vec![7]).unwrap();
    store.record_archive(context, &receipt).unwrap();
    assert!(synced());
    g.publish(&g.metrics);
    let view = g.service.artifacts(&g.action).unwrap();
    assert_eq!(view["verification"], "SERVER_VERIFIED");
    assert_eq!(view["download_available"], true);
    assert_eq!(g.f.provider.creates(), 1);
}

/// The live stream delivered three pages of a file ten pages long. Once the archive is
/// published, the background pass imports the rest: every record is in the journal
/// exactly once, and the journal says it was completed from the archive.
#[test]
fn a_published_archive_fills_the_metric_history_the_stream_left_short() {
    let mut g = MetricGap::new();
    g.stream();
    g.assert_metric_views(false, 0);
    let written = g.written();
    let streamed = g.metric_counts();
    assert!(streamed.len() < written.len() / 2, "{}", streamed.len());
    assert!(streamed.values().all(|count| *count == 1));
    assert!(g.drained().is_empty());
    let mut done = std::collections::BTreeSet::new();
    // Nothing is filled before the archive is published, and the pass keeps looking.
    g.service.metric_gap_pass(T_RECONCILE, &mut done);
    assert!(done.is_empty());
    assert!(!g.gap_slot().exists());
    assert_eq!(g.metric_counts(), streamed);
    g.publish(&g.metrics);
    let gets = g.oss.gets();
    g.service.metric_gap_pass(T_RECONCILE, &mut done);
    assert_eq!(done.len(), 1);
    assert!(g.oss.gets() > gets, "the archived file was read");
    assert_eq!(g.metric_counts(), written);
    let drained = g.drained();
    assert_eq!(drained.len(), 1);
    assert_eq!(drained[0]["data"]["state"], "SUCCEEDED");
    assert_eq!(drained[0]["data"]["delivery"], "result-archive");
    let history = g.service.history(&g.action).unwrap();
    assert_eq!(history["status"], "COMPLETE", "{history}");
    assert_eq!(history["received_bytes"], g.metrics.len() as u64);
    assert_eq!(history["records"], written.len() as u64);
    assert_eq!(history["invalid_lines"], 0);
    g.assert_metric_views(true, 0);
    let fill = &history["metric_gap_fill"];
    assert_eq!(fill["status"], "FILLED");
    assert_eq!(fill["from_bytes"], 3 * PAGE as u64);
    assert_eq!(fill["to_bytes"], g.metrics.len() as u64);
    let tracking = g.service.tracking_status("demo", "train").unwrap();
    assert_eq!(tracking["metric_gap_fill"]["status"], "FILLED");
    // A later pass skips it, and after a restart the record is the answer.
    let gets = g.oss.gets();
    g.service.metric_gap_pass(T_RECONCILE, &mut done);
    g.restart();
    assert_eq!(g.fill(T_RECONCILE)["status"], "FILLED");
    assert_eq!(g.oss.gets(), gets);
    assert_eq!(g.metric_counts(), written);
    assert_eq!(g.f.provider.creates(), 1);
}

/// How many bytes this thread reads from files meanwhile.
fn bytes_read(work: impl FnOnce()) -> u64 {
    let count = || {
        let io = fs::read_to_string("/proc/thread-self/io").unwrap();
        let line = io.lines().find_map(|line| line.strip_prefix("rchar: "));
        line.unwrap().parse::<u64>().unwrap()
    };
    let before = count();
    work();
    count() - before
}

/// Hundreds of ended Attempts never publish an archive. Each pass looks at their files
/// and reads only the ones that changed, so an archive that does come is still imported.
#[test]
fn a_waiting_attempt_is_read_again_only_when_its_files_changed() {
    let g = MetricGap::new();
    g.stream();
    std::thread::sleep(std::time::Duration::from_millis(150));
    let mut done = std::collections::BTreeSet::new();
    let mut pass = || bytes_read(|| g.service.metric_gap_pass(T_RECONCILE, &mut done));
    let first = pass();
    assert!(first > 100_000, "{first}");
    let second = pass();
    assert!(second < 1_000, "{second}");
    g.publish(&g.metrics);
    pass();
    assert_eq!(g.metric_counts(), g.written());
}

/// A crash after the import, before its record was written: the repeat imports from
/// the same cursor, adds nothing to the journal and writes the record once.
#[test]
fn a_repeated_metric_gap_fill_adds_nothing_and_leaves_one_record() {
    let mut g = MetricGap::new();
    g.stream();
    g.publish(&g.metrics);
    let first = g.fill(T_RECONCILE);
    assert_eq!(first["status"], "FILLED");
    let journal = g.journal();
    let record = fs::read(g.gap_slot()).unwrap();
    // As if the process stopped between the journal and the record.
    fs::remove_file(g.gap_slot()).unwrap();
    g.restart();
    let again = g.fill(T_GATE_EXPIRED);
    assert_eq!(again["status"], "FILLED");
    assert_eq!(again["records"], first["records"]);
    assert_eq!(g.journal(), journal, "nothing was added");
    assert_eq!(g.metric_counts(), g.written());
    assert_eq!(g.drained().len(), 1);
    // Once written, the record is the answer: a further fill keeps it as it is.
    let kept = fs::read(g.gap_slot()).unwrap();
    assert_ne!(kept, record, "the repeat wrote its own time");
    assert_eq!(g.fill(T_RECONCILE)["at"], T_GATE_EXPIRED);
    assert_eq!(fs::read(g.gap_slot()).unwrap(), kept);
    assert_eq!(g.f.provider.creates(), 1);
}

/// A stream that drained, or whose cursor already reached the end of the file, leaves
/// nothing to fill: the archive is not read, the journal gains nothing, and no
/// record is written, though the pass looks at the Attempt only once.
#[test]
fn a_stream_that_delivered_the_whole_file_reads_nothing_from_the_archive() {
    for drained in [true, false] {
        let g = MetricGap::new();
        g.stream_whole(drained);
        assert_eq!(g.metric_counts(), g.written());
        g.publish(&g.metrics);
        let journal = g.journal();
        let gets = g.oss.gets();
        let mut done = std::collections::BTreeSet::new();
        g.service.metric_gap_pass(T_RECONCILE, &mut done);
        assert_eq!(done.len(), 1, "drained: {drained}");
        assert_eq!(g.oss.gets(), gets, "drained: {drained}");
        assert_eq!(g.journal(), journal);
        assert_eq!(g.drained().len(), usize::from(drained));
        assert!(!g.gap_slot().exists());
        assert_eq!(g.fill(T_RECONCILE)["status"], "NOT_NEEDED");
        assert_eq!(g.oss.gets(), gets);
        assert_eq!(g.f.provider.creates(), 1);
    }
}

/// The archived file no longer starts with the bytes the stream delivered: a record in
/// the first page was rewritten after it was sent. Nothing of the file is imported.
#[test]
fn an_archived_metrics_file_with_another_prefix_is_refused_and_imports_nothing() {
    let g = MetricGap::new();
    g.stream();
    let journal = g.journal();
    let mut rewritten = g.metrics.clone();
    let at = rewritten
        .windows(9)
        .position(|w| w == b"\"step\": 5")
        .unwrap();
    assert!(at < PAGE);
    rewritten[at + 8] = b'6';
    g.publish(&rewritten);
    let mut done = std::collections::BTreeSet::new();
    g.service.metric_gap_pass(T_RECONCILE, &mut done);
    assert_eq!(done.len(), 1, "a refusal is an answer");
    let fill = g.fill(T_RECONCILE);
    assert_eq!(fill["status"], "REFUSED");
    g.assert_metric_views(false, 0);
    assert_eq!(fill["diagnostic"], "METRICS_PREFIX_MISMATCH");
    assert_eq!(g.journal(), journal);
    assert!(g.drained().is_empty());
    let history = g.service.history(&g.action).unwrap();
    assert_eq!(history["status"], "PARTIAL");
    assert_eq!(
        history["metric_gap_fill"]["diagnostic"],
        "METRICS_PREFIX_MISMATCH"
    );
    assert_eq!(g.f.provider.creates(), 1);
}

#[test]
fn reconcile_on_verified_submission_syncs_terminal_cancelled_state_without_replay() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let service = f.open();
        let (action, _) = f.ready(&service, "train");
        let view = f.execute(&service, &action).unwrap();
        assert_eq!(view["status"], "VERIFIED");
        assert_eq!(view["cloud_observation"]["observation"]["state"], "RUNNING");

        // Simulate cached observation stuck in UNKNOWN on a VERIFIED submission.
        f.provider.world().status_override = Some("UnrecognizedTransientState".into());
        let stale = service
            .refresh(&action, T_RECONCILE, &AtomicBool::new(false))
            .unwrap();
        assert_eq!(
            stale["cloud_observation"]["observation"]["state"],
            "UNKNOWN"
        );

        // Provider finishes stopping; explicit reconcile must poll GetJob and sync CANCELLED.
        f.provider.world().status_override = Some("Stopped".into());
        let reconciled = f.reconcile(&service, &action);
        assert_eq!(reconciled["status"], "VERIFIED");
        assert_eq!(
            reconciled["cloud_observation"]["observation"]["state"],
            "CANCELLED"
        );
        assert_eq!(
            reconciled["cloud_observation"]["observation"]["provider_state"],
            "Stopped"
        );
        assert_eq!(f.provider.creates(), 1);
    }
}

#[test]
fn cancel_settles_through_stopping_to_cancelled() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let service = f.open();
        let (action, _) = f.ready(&service, "train");
        let view = f.execute(&service, &action).unwrap();
        assert_eq!(view["status"], "VERIFIED");

        {
            let mut world = f.provider.world();
            world.stop_sequence.push_back("Stopping".into());
            world.stop_sequence.push_back("Stopped".into());
        }
        let cancelled = service
            .cancel(
                &action,
                &format!("CANCEL {action}"),
                T_RECONCILE,
                &AtomicBool::new(false),
            )
            .unwrap();
        assert_eq!(cancelled["status"], "VERIFIED");
        assert_eq!(cancelled["cloud_observation"]["cancellation_started"], true);
        assert_eq!(cancelled["cloud_observation"]["termination_verified"], true);
        assert_eq!(
            cancelled["cloud_observation"]["observation"]["state"],
            "CANCELLED"
        );
        assert_eq!(
            cancelled["cloud_observation"]["observation"]["provider_state"],
            "Stopped"
        );
        assert_eq!(f.provider.creates(), 1);
    }
}
