//! What keeps the automatic purge away from the `state/` of an ended Run. It runs without
//! anybody watching, and what it removed is gone.
use super::repeated_checkpoints::named;
use super::*;
use ml_exp_core::checkpoints::archive::Receipt;
use std::collections::BTreeSet;

/// A Run that copies its checkpoints, on a server that purges without a delay.
fn started() -> MetricGap {
    let mut f = Fixture::new(Kind::Pai);
    let mut config: Value = serde_json::from_slice(&f.config).unwrap();
    config["backends"][0]["collector"] = json!(f.provider.profile);
    config["checkpoint_archive"] = json!({"purge_delay_seconds":0});
    f.config = serde_json::to_vec(&config).unwrap();
    let oss = Arc::new(FakeOss::default());
    let origin = oss.start();
    let service = MetricGap::open_with(&f, &origin);
    let (action, execution) = f.ready_with_archive(&service, "train", true);
    f.execute(&service, &action).unwrap();
    MetricGap {
        f,
        oss,
        origin,
        service,
        action,
        package: execution.package().unwrap(),
        metrics: metric_gap::training_metrics(),
    }
}
/// The provider says that the job succeeded.
fn end(g: &MetricGap) {
    g.f.provider.world().status_override = Some("Succeeded".into());
    g.service
        .refresh(&g.action, T_RECONCILE, &AtomicBool::new(false))
        .unwrap();
}
fn store(g: &MetricGap) -> ml_exp_server::checkpoints::Store {
    ml_exp_server::checkpoints::Store::open_existing(&g.f.settings.registry_root).unwrap()
}
fn copied(g: &MetricGap, document: &Value) {
    let context = g.package.checkpoint_context.as_ref().unwrap();
    let receipt = Receipt::new(document, T_RECONCILE, vec![17, 5]).unwrap();
    store(g).record_archive(context, &receipt).unwrap();
}
/// Where a later request to keep the state of this Attempt is saved.
fn pin(g: &MetricGap) -> std::path::PathBuf {
    let slot = native::attempt_slot("demo", "train", "attempt-001").unwrap();
    let slots = g.f.settings.registry_root.join("cloud-submissions/slots");
    slots.join(format!("{slot}.json.keep-state.json"))
}
/// The jobs that three looks of the automatic purge, weeks apart, have asked for.
fn purges(g: &MetricGap, done: &mut BTreeSet<String>) -> usize {
    for now in [
        "2026-10-30T00:00:00Z",
        "2026-11-15T00:00:00Z",
        "2026-12-01T00:00:00Z",
    ] {
        g.service.purge_pass(now, done);
    }
    g.f.provider.creates() - 1
}

#[derive(Clone, Copy, PartialEq)]
enum Obstacle {
    Running,
    NotCopied,
    Pinned,
    NoResults,
}
use Obstacle::{NoResults, NotCopied, Pinned, Running};

/// Everything else holds, so this obstacle alone holds back the purge until it is gone.
fn holds_back(obstacle: Obstacle) {
    let mut g = started();
    g.stream();
    let context = g.package.checkpoint_context.as_ref().unwrap();
    let ready = json!({"files":named(&g, "a", "1").unwrap()["files"],"step":4});
    let document = store(&g).register(context, &ready, T_RECONCILE).unwrap();
    if obstacle == Pinned {
        private(&pin(&g), &json!({"keep_state":true}));
    }
    if obstacle != NotCopied {
        copied(&g, &document);
    }
    if obstacle != NoResults {
        g.publish(&g.metrics);
    }
    if obstacle != Running {
        end(&g);
    }
    let mut done = BTreeSet::new();
    assert_eq!(purges(&g, &mut done), 0);
    match obstacle {
        Running => end(&g),
        NotCopied => copied(&g, &document),
        Pinned => fs::remove_file(pin(&g)).unwrap(),
        NoResults => g.publish(&g.metrics),
    }
    assert_eq!(purges(&g, &mut done), 1);
    // The same job is read from then on, also by a new daemon.
    assert_eq!(purges(&g, &mut done), 1);
    g.restart();
    assert_eq!(purges(&g, &mut BTreeSet::new()), 1);
}

#[test]
fn a_job_that_may_still_write_is_never_purged() {
    holds_back(Running);
}
#[test]
fn a_checkpoint_without_a_verified_copy_is_never_purged() {
    holds_back(NotCopied);
}
#[test]
fn a_run_that_asked_to_keep_its_state_is_never_purged() {
    holds_back(Pinned);
}
#[test]
fn a_run_whose_results_are_not_published_is_never_purged() {
    holds_back(NoResults);
}

/// Other weights lie under a step that was copied before. Only `state/` still has them.
#[test]
fn weights_that_replaced_a_copied_step_are_never_purged() {
    let g = started();
    let total = g.metrics.len();
    let mut first = g.packet(1, None, (0, PAGE, PAGE + 9000), false);
    first.checkpoint = named(&g, "a", "1");
    g.receive(&first);
    let sha = Some(first.sha256().unwrap());
    let mut second = g.packet(2, sha, (PAGE, 2 * PAGE, 2 * PAGE + 500), false);
    second.checkpoint = named(&g, "b", "1");
    g.receive(&second);
    let sha = Some(second.sha256().unwrap());
    g.receive(&g.packet(3, sha, (2 * PAGE, 3 * PAGE, total), true));
    g.publish(&g.metrics);
    copied(&g, &named(&g, "a", "1").unwrap());
    end(&g);
    assert_eq!(purges(&g, &mut BTreeSet::new()), 0);
}
