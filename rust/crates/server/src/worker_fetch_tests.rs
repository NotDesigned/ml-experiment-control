use super::*;

#[test]
fn only_a_job_fetching_its_start_is_named() {
    let path = |tail: &str| format!("/api/worker-exchange/p/r/attempt-001/{tail}");
    assert_eq!(
        worker_fetch(&Method::GET, &path("worker")).as_deref(),
        Some("p/r/attempt-001 worker")
    );
    assert_eq!(worker_fetch(&Method::POST, &path("worker")), None);
    assert_eq!(worker_fetch(&Method::GET, &path("status")), None);
    assert_eq!(worker_fetch(&Method::GET, &path("code-content")), None);
    assert_eq!(
        worker_fetch(&Method::POST, &path("startup-failure")).as_deref(),
        Some("p/r/attempt-001 startup-failure")
    );
    assert_eq!(worker_fetch(&Method::GET, &path("startup-failure")), None);
}
