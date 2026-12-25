//! What the views say about a PAI Run: how long it ran, whether it goes on, and which
//! variables it may set.
use super::*;
use ml_exp_server::api::{Query, View, project_runs_query};

fn unix(at: &str) -> f64 {
    time::OffsetDateTime::parse(at, &time::format_description::well_known::Rfc3339)
        .unwrap()
        .unix_timestamp() as f64
}
fn run_view(api: &Api, now: &str) -> Value {
    let query = Query {
        project: "demo".into(),
        run: "train".into(),
        view: View::Run,
    };
    api.query(query, unix(now)).unwrap()
}
fn elapsed(api: &Api, filter: &str, now: &str) -> Value {
    let query = project_runs_query(Some(filter)).unwrap();
    let page = api.project_runs("demo", &query, unix(now)).unwrap();
    page["runs"][0]["elapsed_seconds"].clone()
}
fn refresh(service: &Service, action: &str) {
    service
        .refresh(action, T_RECONCILE, &AtomicBool::new(false))
        .unwrap();
}

/// The job waits in the queue of PAI for an hour. The time in the queue is no running time,
/// and the end is the one that PAI gives. A new daemon still knows both.
#[test]
fn a_pai_run_counts_from_its_start_to_its_end() {
    let f = Fixture::new(Kind::Pai);
    let service = Arc::new(f.open());
    let (action, _) = f.ready(&service, "train");
    f.provider.world().status_override = Some("Queuing".into());
    f.execute(&service, &action).unwrap();
    {
        let mut world = f.provider.world();
        world.status_override = Some("Running".into());
        world.row["GmtRunningTime"] = json!("2026-10-29T01:03:00Z");
        world.row["GmtFinishTime"] = json!("");
    }
    refresh(&service, &action);
    let api = routing_api(&f, None, Some(service.clone()));
    let now = "2026-10-29T01:05:00Z";
    let timing = run_view(&api, now)["timing"].clone();
    assert_eq!(timing["running_seconds"], 120, "{timing}");
    assert!(timing["queued_seconds"].as_u64().unwrap() >= 3600);
    assert_eq!(timing["walltime_seconds"], 300);
    assert_eq!(timing["remaining_seconds"], 180);
    assert_eq!(elapsed(&api, "state=running", now), 120);

    {
        let mut world = f.provider.world();
        world.status_override = Some("Failed".into());
        world.row["GmtFinishTime"] = json!("2026-10-29T01:07:00Z");
    }
    refresh(&service, &action);
    drop((api, service));
    let api = routing_api(&f, None, Some(Arc::new(f.open())));
    let now = "2026-11-02T00:00:00Z";
    assert_eq!(run_view(&api, now)["timing"]["running_seconds"], 240);
    assert_eq!(elapsed(&api, "state=failed", now), 240);
    assert_eq!(f.provider.creates(), 1);
}

/// A job of an earlier release has no times from PAI, only its submission and its last
/// packet. A sync can send that packet days later, and no job runs longer than its limit.
#[test]
fn a_late_packet_does_not_make_a_run_longer_than_its_limit() {
    for (received, seconds) in [
        ("2026-10-29T00:07:00Z", json!(240)),
        ("2026-10-31T00:07:00Z", Value::Null),
    ] {
        let g = MetricGap::new();
        let packet = g.packet(1, None, (0, PAGE, PAGE + 9000), false);
        let token = &g.package.channel.token;
        g.service
            .receive("demo", "train", "attempt-001", token, &packet, received)
            .unwrap();
        let service = Arc::new(g.service);
        refresh(&service, &g.action);
        let api = routing_api(&g.f, None, Some(service.clone()));
        let now = "2026-11-02T00:00:00Z";
        // Without a start time from PAI, the job may still have been in the queue just now.
        let running = run_view(&api, now)["timing"].clone();
        assert!(running["running_seconds"].is_null(), "{running}");

        g.f.provider.world().terminal = true;
        refresh(&service, &g.action);
        assert_eq!(run_view(&api, now)["timing"]["running_seconds"], seconds);
        // The first list caches the finished row, and a filtered one does not read the start.
        for filter in ["state=failed", "state=failed", "limit=5"] {
            assert_eq!(elapsed(&api, filter, now), seconds, "{filter}");
        }
    }
}

/// A caller that waits for the Run must not take the end of this Attempt for its end.
#[test]
fn a_run_that_the_server_continues_says_so() {
    for (retries, pending) in [(1, json!(true)), (0, Value::Null)] {
        let f = Fixture::new(Kind::Pai);
        let service = Arc::new(f.open());
        let mut request = f.run_request("train");
        request.retry_on_preempt = retries;
        service.create_run("demo", request, T_CREATE).unwrap();
        let prepared = f.prepare(&service, "train");
        let action = prepared["submission_id"].as_str().unwrap().to_owned();
        f.provider.bind(&f.saved("train", "attempt-001").job);
        f.execute(&service, &action).unwrap();
        refresh(&service, &action);
        let api = routing_api(&f, None, Some(service.clone()));
        let mark =
            || run_view(&api, T_RECONCILE)["native_submission"]["continuation_pending"].clone();
        assert_eq!(mark(), Value::Null);
        f.provider.world().status_override = Some("Preempted".into());
        refresh(&service, &action);
        assert_eq!(mark(), pending);
        assert_eq!(f.provider.creates(), 1);
    }
}

/// Such a Run was created before, and then no submission of it was ever accepted.
#[test]
fn a_run_may_set_its_library_path_but_not_its_gpus() {
    let f = Fixture::new(Kind::Pai);
    let service = f.open();
    let mut request = f.run_request("train");
    request
        .env
        .insert("LD_LIBRARY_PATH".into(), "/opt/lib".into());
    service.create_run("demo", request, T_CREATE).unwrap();
    assert_eq!(f.prepare(&service, "train")["status"], "PREPARED");
    let package = f.saved("train", "attempt-001").package().unwrap();
    assert_eq!(package.manifest.environment["LD_LIBRARY_PATH"], "/opt/lib");
    for name in [
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
        "NVIDIA_DRIVER_CAPABILITIES",
    ] {
        let mut request = f.run_request("refused");
        request.env.insert(name.into(), "0".into());
        let refused = service.create_run("demo", request, T_CREATE).unwrap_err();
        assert_eq!(refused.code, "DEVICE_ENVIRONMENT_RESERVED");
        assert!(!f.run_directory("refused").exists());
    }
}
