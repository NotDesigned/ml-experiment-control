use super::*;
use crate::{backends::slurm::tests::ModelAttempt, model::Case};

#[test]
fn model_completion_budget_replay() {
    let graph = crate::model::graph("Completion");
    let attempt = ModelAttempt::new("exit 0");
    let mut service = attempt.reopen();
    let check = |service: &Service, case: &Case| {
        let samples = service.polling_samples(&attempt.prepared).unwrap();
        assert_eq!(case.state["misses"], samples.receipt_misses, "{case:?}");
        if case.state["worker"] == "Missing" {
            assert_eq!(
                service
                    .background_candidates()
                    .unwrap()
                    .contains(attempt.action()),
                case.allows("WorkerMiss"),
                "{case:?}"
            );
            assert_eq!(
                service.receipt_exhausted(&attempt.prepared).unwrap(),
                !case.allows("WorkerMiss"),
                "{case:?}"
            );
        }
        attempt.assert_display(service, case);
    };
    let probe = |service: &Service, event: &str| {
        let (phase, error) = match event {
            "Busy" => ("Worker", Error::Busy),
            "HistoryError" => ("History", Error::ObservationUnavailable),
            "WorkerMiss" => ("Worker", Error::ObservationUnavailable),
            _ => panic!("unmapped event {event}"),
        };
        service
            .background_report(Some(attempt.action()), Some(phase), Err(&error))
            .unwrap();
    };
    let mut case = ModelAttempt::initial(&graph);
    for event in ["HistoryError", "WorkerMiss", "Busy"] {
        probe(&service, event);
        case = case.step(&graph, event);
        check(&service, case);
    }
    attempt.complete_job(&service);
    case = case.step(&graph, "JobCompleted");
    check(&service, case);
    for _ in 0..graph.len() {
        if !case.allows("WorkerMiss") {
            break;
        }
        for event in ["Busy", "HistoryError", "WorkerMiss"] {
            probe(&service, event);
            case = case.step(&graph, event);
            check(&service, case);
        }
        // Reopen the durable polling record mid-budget and once exhausted.
        drop(service);
        service = attempt.reopen();
        check(&service, case);
    }
    assert!(case.allows("End"));
    attempt.receive(&service);
    service
        .background_report(Some(attempt.action()), Some("Worker"), Ok(()))
        .unwrap();
    case = ModelAttempt::receipt(&graph, case, "Clean");
    check(&service, case);
    drop(service);
    check(&attempt.reopen(), case);
}
