use super::*;
use crate::{backends::slurm::tests::ModelAttempt, model::Case};
use std::{
    sync::{Mutex, mpsc},
    thread,
};

const AUTOMATIC: &str = "other-automatic-job";
const LIMIT: Duration = Duration::from_secs(15);

fn initial(graph: &[Case]) -> &Case {
    graph
        .iter()
        .find(|c| c.state["auto"] == "Free" && c.state["manual"] == "Absent")
        .unwrap()
}

fn check_queues(q: &Queues, action: &str, case: &Case) {
    let active = matches!(case.state["manual"].as_str(), Some("Working" | "Queued"));
    assert_eq!(q.backfill.contains(action), active, "{case:?}");
    assert_eq!(q.backfill.len(), usize::from(active), "{case:?}");
    assert_eq!(
        q.automatic.contains(AUTOMATIC),
        case.state["auto"] == "Busy",
        "{case:?}"
    );
    assert!(!q.automatic.contains(action), "{case:?}");
}

#[test]
fn model_queue_decisions() {
    let graph = crate::model::graph("Queue");
    for case in &graph {
        let mut queues = Queues::default();
        if case.state["auto"] == "Busy" {
            queues.schedule(AUTOMATIC, None, true);
        }
        let status = (case.state["durable"] == true).then(|| {
            json!({
                "backfill":true, "complete":case.state["manual"] == "Done"
            })
        });
        if case.state["manual"] != "Unseen" {
            queues.schedule("manual", status.as_ref(), false);
        }
        check_queues(&queues, "manual", case);
        assert_eq!(
            queues.actions(Kind::Automatic).contains(AUTOMATIC),
            case.allows("Release"),
            "{case:?}"
        );
        let available =
            queues.actions(Kind::Backfill).contains("manual") && case.state["owned"] == false;
        assert_eq!(available, case.allows("Take"), "{case:?}");
        if case.allows("Discover") {
            let mut recovered = Queues {
                automatic: queues.automatic.clone(),
                ..Queues::default()
            };
            recovered.schedule("manual", status.as_ref(), false);
            check_queues(&recovered, "manual", case.step(&graph, "Discover"));
        }
        let event = if status.is_some() {
            "Repeat"
        } else {
            "Request"
        };
        let pending = json!({"backfill":true,"complete":false});
        queues.schedule("manual", Some(status.as_ref().unwrap_or(&pending)), false);
        // A racing discovery with a stale glob must not acquire a second owner.
        if queues.backfill.contains("manual") {
            queues.schedule("manual", None, true);
        }
        check_queues(&queues, "manual", case.step(&graph, event));
    }
}

fn check_persisted(service: &Service, attempt: &ModelAttempt, case: &Case) {
    let status = service.checkpoint_status(&attempt.prepared).unwrap();
    assert_eq!(case.state["durable"], status.is_some(), "{case:?}");
    if let Some(saved) = status {
        assert_eq!(saved["backfill"], true);
        assert_eq!(
            saved["complete"],
            case.state["manual"] == "Done",
            "{case:?}"
        );
    }
    check_queues(
        &service.checkpoint_queue.lock().unwrap(),
        attempt.action(),
        case,
    );
}

#[test]
fn model_queue_restart() {
    let graph = crate::model::graph("Queue");
    let attempt = ModelAttempt::new("exit 0");
    let open = || {
        let service = attempt.reopen();
        service.checkpoint_polling.store(true, Ordering::Relaxed);
        service
    };
    let mut service = open();
    attempt.complete_job(&service);
    let mut case = initial(&graph);
    check_persisted(&service, &attempt, case);
    service.request_backfill(&attempt.prepared).unwrap();
    case = case.step(&graph, "Request");
    check_persisted(&service, &attempt, case);
    // The fixture has no OSS transport. A real tick must record a retry.
    case = case.step(&graph, "Take");
    assert!(
        service
            .checkpoint_tick(attempt.action(), &AtomicBool::new(false))
            .unwrap()
            .is_some()
    );
    let saved = service
        .checkpoint_status(&attempt.prepared)
        .unwrap()
        .unwrap();
    assert_eq!(saved["status"], "RETRY_PENDING");
    assert_eq!(saved["failures"], 1);
    case = case.step(&graph, "Retry");
    check_persisted(&service, &attempt, case);
    for event in ["Discover", "Repeat"] {
        drop(service);
        service = open();
        case = case.step(&graph, "Restart");
        check_persisted(&service, &attempt, case);
        if event == "Discover" {
            service.background_candidates().unwrap();
        } else {
            service.request_backfill(&attempt.prepared).unwrap();
        }
        case = case.step(&graph, event);
        check_persisted(&service, &attempt, case);
        assert_eq!(
            service
                .checkpoint_status(&attempt.prepared)
                .unwrap()
                .unwrap(),
            saved
        );
    }
}

#[test]
fn model_queue_parallel_backfill() {
    let graph = crate::model::graph("Queue");
    let attempt = ModelAttempt::new("exit 0");
    let service = Arc::new(attempt.reopen());
    attempt.complete_job(&service);
    {
        // The long automatic upload belongs to a running job.
        let mut queues = service.checkpoint_queue.lock().unwrap();
        queues.schedule(AUTOMATIC, None, true);
        queues.mark(AUTOMATIC, true);
    }
    // Hold both I/O calls until the test observes them. No assumed thread order or upload duration.
    let (started, calls) = mpsc::channel();
    let (release_auto, auto) = mpsc::channel();
    let (release_manual, manual) = mpsc::channel();
    let auto = Arc::new(Mutex::new(auto));
    let manual = Arc::new(Mutex::new(manual));
    let workers = service
        .start_checkpoint_workers(move |service, action, stop| {
            started
                .send((
                    action.to_owned(),
                    thread::current().name().unwrap().to_owned(),
                ))
                .unwrap();
            if action == AUTOMATIC {
                auto.lock().unwrap().recv_timeout(LIMIT).unwrap();
                return Ok(None);
            }
            manual.lock().unwrap().recv_timeout(LIMIT).unwrap();
            service.checkpoint_tick(action, stop)
        })
        .unwrap();
    let expect = |action: &str, name: &str| {
        assert_eq!(
            calls.recv_timeout(LIMIT).unwrap(),
            (action.to_owned(), name.to_owned())
        );
    };
    expect(AUTOMATIC, "slurm-checkpoints");
    let mut case = initial(&graph).step(&graph, "AutoBusy");
    service.request_backfill(&attempt.prepared).unwrap();
    case = case.step(&graph, "Request");
    expect(attempt.action(), "slurm-backfill");
    case = case.step(&graph, "Take");
    assert_eq!(case.state["owned"], true);
    service.request_backfill(&attempt.prepared).unwrap();
    case = case.step(&graph, "Repeat");
    check_persisted(&service, &attempt, case);

    // Supply the durable result of the held I/O. The actual tick must now drain.
    let mut status = service
        .checkpoint_status(&attempt.prepared)
        .unwrap()
        .unwrap();
    status["complete"] = json!(true);
    status["status"] = json!("COMPLETE");
    service
        .save_checkpoint_status(&attempt.prepared, &status)
        .unwrap();
    release_manual.send(()).unwrap();
    let until = Instant::now() + LIMIT;
    while !service.checkpoint_queue.lock().unwrap().backfill.is_empty() {
        assert!(Instant::now() < until, "manual queue did not drain");
        thread::sleep(Duration::from_millis(5));
    }
    case = case.step(&graph, "Finish");
    service.request_backfill(&attempt.prepared).unwrap();
    check_persisted(&service, &attempt, case.step(&graph, "Repeat"));
    release_auto.send(()).unwrap();
    drop(workers);
    assert!(calls.try_recv().is_err(), "duplicate worker dispatch");
    check_persisted(&service, &attempt, case.step(&graph, "Release"));
}
