//! What the service does by itself once a job has ended: send the next Attempt of its Run,
//! or leave the Run alone.
use super::metric_gap::training_metrics;
use super::observers::{now, observer, queued, state};
use super::*;

/// A running two-GPU job of a Run that goes on after a preemption or its time limit, and
/// that may go down to one GPU.
fn running(f: &Fixture, service: &Service, created: &str) -> String {
    running_for(f, service, created, 300)
}
/// The same, with this time limit in seconds.
fn running_for(f: &Fixture, service: &Service, created: &str, limit: u64) -> String {
    running_times(f, service, created, limit, 5)
}
/// The same, when it goes on at most this many times.
fn running_times(f: &Fixture, service: &Service, created: &str, limit: u64, times: u32) -> String {
    let mut request = f.run_request("train");
    request.walltime_seconds = limit;
    request.resources.gpus = 2;
    request.min_gpus = Some(1);
    request.retry_on_preempt = times;
    request.max_continuations = times;
    service.create_run("demo", request, created).unwrap();
    let approval = Approval {
        max_gpu_hours: 100.,
        reason: String::new(),
    };
    let transition = f.transition();
    let prepared = service
        .prepare(
            "demo",
            "train",
            approval,
            T_PREPARE,
            GATE_EXPIRES,
            &transition,
        )
        .unwrap();
    let action = prepared["submission_id"].as_str().unwrap().to_owned();
    f.provider.bind(&f.saved("train", "attempt-001").job);
    assert_eq!(f.execute(service, &action).unwrap()["status"], "VERIFIED");
    action
}
/// The newest job's state, in PAI's own words.
fn set(c: &CopyFixture, status: &str) {
    c.provider.world().rows.last_mut().unwrap()["Status"] = json!(status);
}
fn attempt(f: &Fixture, attempt: &str) -> Value {
    let path = f.run_directory("train").join("attempts").join(attempt);
    serde_json::from_slice(&fs::read(path.join("attempt.json")).unwrap()).unwrap()
}
/// A checkpoint of the first Attempt.
fn registered(f: &Fixture) -> Value {
    let package = f.saved("train", "attempt-001").package().unwrap();
    ml_exp_server::checkpoints::Store::open_existing(&f.settings.registry_root)
        .unwrap()
        .register(
            &package.checkpoint_context.unwrap(),
            &json!({"step":4,"files":[{"path":"checkpoints/step-0004/state.bin","bytes":7,
                "sha256":"a".repeat(64)}]}),
            &now(0),
        )
        .unwrap()
}

/// Nobody waits any more for a job that ended long ago. No record holds its end, so this
/// takes the latest time at which the job was certainly still there. A job that ran for a
/// day is young by that, although its Attempt is not.
#[test]
fn a_run_goes_on_only_within_a_day_of_the_end_of_its_job() {
    for (status, created, reported, synced, watched, creates) in [
        ("Preempted", 0, None, false, false, 2),
        ("Preempted", 25, None, false, false, 1),
        ("Preempted", 30, Some(0), false, false, 2),
        ("Preempted", 30, Some(25), false, false, 1),
        // A sync job repeats the report of a job that ended long before.
        ("Preempted", 30, Some(0), true, false, 1),
        // The user collected files during the training, and the server saw it end.
        ("Preempted", 30, Some(0), true, true, 2),
        // The job ran for the whole day that it was given.
        ("Stopped", 25, None, false, false, 2),
        ("Stopped", 25, Some(0), true, false, 2),
        ("Stopped", 49, Some(0), true, false, 1),
    ] {
        let f = Fixture::new(Kind::Pai);
        let service = f.open();
        let action = running_for(&f, &service, &now(created), 86400);
        {
            let mut world = f.provider.world();
            world.row["GmtRunningTime"] = json!("2026-12-24T08:00:00Z");
            world.row["GmtFinishTime"] = json!("2026-12-25T08:00:00Z");
        }
        let execution = f.saved("train", "attempt-001");
        let g = MetricGap {
            f,
            oss: Arc::default(),
            origin: String::new(),
            service,
            action,
            package: execution.package().unwrap(),
            metrics: training_metrics(),
        };
        if let Some(hours) = reported {
            let packet = g.packet(1, None, (0, PAGE, PAGE + 9000), false);
            let token = &g.package.channel.token;
            g.service
                .receive("demo", "train", "attempt-001", token, &packet, &now(hours))
                .unwrap();
        }
        if synced {
            let slot = native::attempt_slot("demo", "train", "attempt-001").unwrap();
            let slots = g.f.settings.registry_root.join("cloud-submissions/slots");
            private(
                &slots.join(format!("{slot}.json.syncs.json")),
                &json!({"jobs":[execution.job]}),
            );
        }
        let mut observer = observer(Arc::new(g.service));
        if watched {
            observer.walk(0..1);
        }
        g.f.provider.world().status_override = Some(status.into());
        observer.walk(1..60);
        assert_eq!(
            g.f.provider.creates(),
            creates,
            "{status}, created {created} h ago, reported {reported:?}, synced {synced}, watched {watched}"
        );
    }
}

/// The Run is preempted after it went down to fewer GPUs, and goes on at that size.
#[test]
fn a_run_that_went_down_to_fewer_gpus_is_retried_at_that_size() {
    let c = CopyFixture::new(Kind::Pai, 1);
    let service = c.open();
    running(&c.f, &service, &now(0));
    let mut observer = observer(service);
    set(&c, "Queuing");
    observer.walk(0..60);
    assert_eq!(c.provider.creates(), 2);
    set(&c, "Preempted");
    observer.walk(60..120);
    assert_eq!(c.provider.creates(), 3);
    let sizes = ["attempt-001", "attempt-002", "attempt-003"].map(|attempt| {
        let job = c.f.saved("train", attempt).job;
        (job.gpus, job.cpus, job.memory_gb)
    });
    assert_eq!(sizes, [(2, 8, 64), (1, 4, 32), (1, 4, 32)]);
}

/// A preempted Run goes on from its checkpoint, but that job finds no room. The smaller job
/// in its place must not train from the beginning.
#[test]
fn a_smaller_job_restores_what_the_queued_one_was_to_restore() {
    let c = CopyFixture::new(Kind::Pai, 1);
    let service = c.open();
    running(&c.f, &service, &now(0));
    let checkpoint = registered(&c.f);
    set(&c, "Preempted");
    observer(service.clone()).walk(0..1);
    let queued = attempt(&c.f, "attempt-002");
    assert_eq!(
        queued["resume_from"]["checkpoint_id"],
        checkpoint["checkpoint_id"]
    );

    set(&c, "Queuing");
    let flag = AtomicBool::new(false);
    let action = service.for_run("demo", "train", &now(0)).unwrap()["submission_id"].clone();
    let action = action.as_str().unwrap();
    service.refresh(action, &now(0), &flag).unwrap();
    let later = (time::OffsetDateTime::now_utc() + Duration::from_secs(600))
        .format(&time::format_description::well_known::Rfc3339)
        .unwrap();
    // The first call stops the queued job and the second one sends the smaller job.
    for _ in 0..2 {
        service
            .maybe_fallback_queued_gpus(action, &later, &flag)
            .unwrap();
    }
    assert_eq!(c.provider.creates(), 3);
    let smaller = attempt(&c.f, "attempt-003");
    assert_eq!(smaller["resources"]["gpus"], 1);
    assert_eq!(smaller["resume_from"], queued["resume_from"]);
    assert_eq!(smaller["native_checkpoint"], queued["native_checkpoint"]);
    let package = c.f.saved("train", "attempt-003").package().unwrap();
    assert_eq!(package.manifest.environment["RESUME_STEP"], "4");
}

/// PAI says `Stopped` for a job that it ended at its time limit, and for one that somebody
/// stopped in its console. Only the first goes on. A user's cancel ends the Run at any time.
#[test]
fn a_job_that_ran_to_its_time_limit_goes_on_and_a_stopped_one_does_not() {
    for (minutes, by_user, creates) in [(5, false, 2), (2, false, 1), (5, true, 1)] {
        let c = CopyFixture::new(Kind::Pai, 1);
        let service = c.open();
        let action = running(&c.f, &service, &now(0));
        {
            let mut world = c.provider.world();
            let row = world.rows.last_mut().unwrap();
            row["GmtRunningTime"] = json!("2026-12-25T08:00:00Z");
            row["GmtFinishTime"] = json!(format!("2026-12-25T08:0{minutes}:00Z"));
        }
        if by_user {
            let flag = AtomicBool::new(false);
            service
                .cancel(&action, &format!("CANCEL {action}"), T_RECONCILE, &flag)
                .unwrap();
        } else {
            set(&c, "Stopped");
        }
        observer(service.clone()).walk(0..60);
        assert_eq!(state(&c.f, &service, &action), "CANCELLED");
        assert_eq!(
            c.provider.creates(),
            creates,
            "{minutes} minutes, stopped by a user: {by_user}"
        );
    }
}

/// A failed read says nothing about the job, a busy registry nothing about its checkpoints,
/// and an administrative deletion that looks for dependents nothing about this Run. The Run
/// goes on from its checkpoint once all of them answer.
#[test]
fn a_failed_read_or_a_busy_lock_only_delays_the_next_attempt() {
    for lock in [
        None,
        Some(("persistent-checkpoints", ".checkpoints.lock")),
        Some(("administration", ".admission.lock")),
    ] {
        let f = Fixture::new(Kind::Pai);
        administration::Service::initialize(&f.settings).unwrap();
        let service = Arc::new(f.open());
        running(&f, &service, &now(0));
        let checkpoint = registered(&f);
        f.provider.world().status_override = Some("Preempted".into());
        let held = lock.map(|(directory, name)| {
            Directory::open(&f.settings.registry_root.join(directory), false)
                .unwrap()
                .lock(std::ffi::OsStr::new(name), LockOptions::default())
                .unwrap()
        });
        if held.is_none() {
            // The observer sees the preemption, and the next read of the job fails.
            f.provider.world().gets_left = Some(1);
        }
        // Longer than the observer keeps a list of jobs, so it looks for this one again.
        let mut observer = observer(service);
        observer.walk(0..31);
        assert_eq!(f.provider.creates(), 1);

        drop(held);
        f.provider.world().gets_left = None;
        observer.walk(31..200);
        assert_eq!(f.provider.creates(), 2, "{lock:?}");
        assert_eq!(
            attempt(&f, "attempt-002")["resume_from"]["checkpoint_id"],
            checkpoint["checkpoint_id"]
        );
    }
}

/// `--retry-on-preempt 1` asks for one more job. Neither a second preemption nor a new
/// daemon adds another.
#[test]
fn a_run_goes_on_only_as_often_as_it_asked() {
    let c = CopyFixture::new(Kind::Pai, 1);
    let service = c.open();
    running_times(&c.f, &service, &now(0), 300, 1);
    set(&c, "Preempted");
    observer(service).walk(0..60);
    assert_eq!(c.provider.creates(), 2);
    observer(c.open()).walk(0..60);
    assert_eq!(c.provider.creates(), 2, "sent again after a restart");

    set(&c, "Preempted");
    observer(c.open()).walk(0..60);
    assert_eq!(c.provider.creates(), 2, "more than one retry");
}

/// Training ended with exit 0. What became of its job after that asks for nothing more.
#[test]
fn a_run_that_did_its_work_is_not_sent_again() {
    for status in ["Preempted", "Stopped"] {
        let f = Fixture::new(Kind::Pai);
        let service = f.open();
        let action = running(&f, &service, &now(0));
        {
            // PAI ends a job at its time limit also when only its shutdown hangs.
            let mut world = f.provider.world();
            world.row["GmtRunningTime"] = json!("2026-12-25T08:00:00Z");
            world.row["GmtFinishTime"] = json!("2026-12-25T08:05:00Z");
        }
        let package = f.saved("train", "attempt-001").package().unwrap();
        let g = MetricGap {
            f,
            oss: Arc::default(),
            origin: String::new(),
            service,
            action,
            package,
            metrics: training_metrics(),
        };
        g.stream();
        g.f.provider.world().status_override = Some(status.into());
        observer(Arc::new(g.service)).walk(0..60);
        assert_eq!(g.f.provider.creates(), 1, "{status}");
    }
}

/// The step to fewer GPUs has stopped the queued job. A user who gives up on the Run just
/// then is told that it is cancelled, so the smaller job must not follow.
#[test]
fn a_user_cancel_between_two_automatic_steps_ends_the_run() {
    let f = Fixture::new(Kind::Pai);
    let service = f.open();
    let action = queued(&f, &service);
    let flag = AtomicBool::new(false);
    service
        .maybe_fallback_queued_gpus(&action, &now(0), &flag)
        .unwrap();
    assert_eq!(state(&f, &service, &action), "CANCELLED");
    service
        .cancel(&action, &format!("CANCEL {action}"), &now(0), &flag)
        .unwrap();
    observer(Arc::new(service)).walk(0..120);
    assert_eq!(f.provider.creates(), 1);
}

/// The reply to an automatic create is lost. Nobody asked for that job, so the observer
/// itself finds it by its identity. It never sends the job again. Each search holds the
/// lock that workers and users wait for, so they become rarer.
#[test]
fn a_lost_reply_to_an_automatic_create_is_settled_by_reading() {
    let f = Fixture::new(Kind::Pai);
    let service = Arc::new(f.open());
    queued(&f, &service);
    f.provider.world().lose_create_reply = true;
    let mut observer = observer(service.clone());
    let status = || service.for_run("demo", "train", &now(0)).unwrap()["status"].clone();
    observer.walk(0..300);
    assert_eq!(status(), "RECONCILE_REQUIRED");
    assert_eq!(f.provider.creates(), 2);
    let calls = f.provider.calls();
    let searches = calls.iter().filter(|call| *call == "ListJobs").count();
    assert!((2..=6).contains(&searches), "{searches}");

    // The job exists all the same.
    f.provider.bind(&f.saved("train", "attempt-002").job);
    f.provider.world().status_override = None;
    observer.walk(300..600);
    assert_eq!(status(), "VERIFIED");
    assert_eq!(f.provider.creates(), 2);
}
