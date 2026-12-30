//! A job that waits too long goes on with fewer GPUs, unless it started, ended or was
//! cancelled by a person.
use super::*;

const LATER: &str = "2026-10-28T00:02:00Z";

struct Elastic {
    d: Delivering,
    service: Service,
    first: String,
}
impl Elastic {
    /// An 8 GPU job that may step down to 4 after a minute, waiting in the queue.
    fn new() -> Self {
        let d = Delivering::new();
        let service = d.service();
        let mut request = creation_request(&d.f);
        request.run_id = "elastic".into();
        request.resources.gpus = 8;
        request.resources.cpus = 64;
        request.resources.memory_gb = Some(256);
        request.min_gpus = Some(4);
        request.fallback_timeout_seconds = Some(60);
        service.create_run("demo", request, NOW).unwrap();
        service
            .prepare("demo", "elastic", approval(), context(1))
            .unwrap();
        let slot = d.slot("elastic");
        let first = slot.plan["action_id"].as_str().unwrap().to_owned();
        d.f.tools(&slot);
        let it = Self { d, service, first };
        // The scheduler keeps one job: the newest one, queued under the name it was sent with.
        it.tool(
            "sbatch",
            "cat >/dev/null\nfor word in \"$@\"; do case $word in --job-name=*) name=${word#*=} ;; --comment=*) comment=${word#*=} ;; esac; done\nprintf 'call\\n' >> \"$COUNTER\"\njob=$((24900 + $(wc -l < \"$COUNTER\")))\nprintf '%s|%s|%s|h100|PENDING|0:00|0:0' $job \"$name\" \"$comment\" > \"$EVIDENCE\"\nprintf '%s\\n' $job",
        );
        it.tool(
            "scancel",
            "printf 'call\\n' >> \"$CANCEL_CALLS\"\nsed -i 's/|PENDING|/|CANCELLED|/' \"$EVIDENCE\"",
        );
        let id = &it.first;
        let sent = it
            .service
            .execute(
                id,
                &format!("EXECUTE {id}"),
                "",
                context(3),
                &AtomicBool::new(false),
            )
            .unwrap();
        assert_eq!(
            sent["execution"]["result"]["observation"]["status"]["state"],
            "QUEUED"
        );
        it
    }
    fn tool(&self, name: &str, body: &str) {
        let path = self.d.f.root.path().join(name);
        fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
    }
    /// One pass of the observer. Whether it sent a smaller job.
    fn poll(&self, action: &str, now: &str) -> bool {
        let flag = AtomicBool::new(false);
        self.service.refresh_scheduler(action, now, &flag).unwrap();
        self.service
            .maybe_fallback_queued_gpus(action, now, &flag)
            .unwrap()
    }
    fn job_becomes(&self, state: &str) {
        let path = self.d.f.root.path().join("evidence");
        let queued = fs::read_to_string(&path).unwrap();
        fs::write(path, queued.replace("|PENDING|0:00|", state)).unwrap();
    }
    fn cancels(&self) -> usize {
        fs::read_to_string(self.d.f.root.path().join("cancel-calls"))
            .unwrap_or_default()
            .lines()
            .count()
    }
    fn assert_final(&self) {
        assert_eq!(self.d.sbatch_calls(), 1);
        assert!(
            !self
                .d
                .f
                .root
                .path()
                .join("project/runs/elastic/attempts/attempt-002")
                .exists()
        );
    }
}

#[test]
fn a_queued_job_steps_down_to_the_smallest_size_and_then_waits() {
    let it = Elastic::new();
    assert!(!it.poll(&it.first, "2026-10-28T00:00:30Z"));
    assert_eq!(it.cancels(), 0);
    assert!(!it.poll(&it.first, LATER));
    assert_eq!(it.cancels(), 1);
    assert!(it.poll(&it.first, LATER));
    assert_eq!(it.d.sbatch_calls(), 2);
    let second = it.d.attempt_slot("elastic", "attempt-002");
    assert_eq!(
        second.plan["preflight_summary"]["resources"],
        json!({"gpus":4,"cpus":32,"memory_gb":128,"nodes":1})
    );
    let id = second.plan["action_id"].as_str().unwrap();
    for now in ["2026-10-28T00:10:00Z", "2026-10-28T00:20:00Z"] {
        assert!(!it.poll(id, now));
    }
    assert_eq!(it.cancels(), 1);
    assert_eq!(it.d.sbatch_calls(), 2);
}

#[test]
fn a_verified_queued_job_can_be_cancelled_once_while_the_submission_lock_is_busy() {
    let mut it = Elastic::new();
    it.service = it.service.with_lock_wait(std::time::Duration::ZERO);
    let id = &it.first;
    let queued = it.service.get(id, LATER).unwrap();
    assert_eq!(queued["status"], "VERIFIED");
    let result = &queued["execution"]["result"];
    assert_eq!(result["observation"]["status"]["state"], "QUEUED");
    let job = result["submission"]["backend_job_id"].as_str().unwrap();

    let directory = ml_exp_io::directory::Directory::open(
        &it.d.f.settings.registry_root.join("submissions"),
        false,
    )
    .unwrap();
    let _held = directory
        .lock(
            std::ffi::OsStr::new(".submissions.lock"),
            Default::default(),
        )
        .unwrap();
    let cancel = || {
        it.service
            .cancel(id, &format!("CANCEL {id}"), LATER, &AtomicBool::new(false))
            .unwrap()
    };
    let reply = cancel();
    let record = &reply["cancellation"];
    assert_eq!(record["job_id"], job);
    assert_eq!(record["termination_verified"], true);
    assert_eq!(record["observation"]["status"]["state"], "CANCELLED");
    assert_eq!(it.cancels(), 1);

    let saved = it.d.service().get(id, LATER).unwrap();
    assert_eq!(&saved["cancellation"], record);
    assert_eq!(&cancel()["cancellation"], record);
    assert_eq!(it.cancels(), 1);
    it.assert_final();
}

#[test]
fn a_stale_observer_preserves_a_concurrent_step_down() {
    let it = Elastic::new();
    let observer = it.d.service();
    let parent = it.d.slot("elastic");
    let id = &it.first;
    let flag = AtomicBool::new(false);
    let mut published = None;
    let sent = observer
        .observe_gpu_fallback(id, LATER, &flag, || {
            // The first observer saw no cancellation. Finish another poll before
            // the first observer reads the marker for the same Attempt.
            assert!(!it.poll(id, LATER));
            assert_eq!(it.cancels(), 1);
            published = Some(it.service.step_down_marker(&parent).unwrap().unwrap());
        })
        .unwrap();
    assert!(!sent);
    assert_eq!(observer.step_down_marker(&parent).unwrap(), published);
    it.assert_final();

    assert!(it.poll(id, LATER));
    let child = it.d.attempt_slot("elastic", "attempt-002");
    assert_eq!(child.plan["preflight_summary"]["resources"]["gpus"], 4);
    assert_eq!(it.cancels(), 1);
    assert_eq!(it.d.sbatch_calls(), 2);
}

#[test]
fn a_user_cancel_revokes_a_step_down_waiting_for_the_submission_lock() {
    let it = Elastic::new();
    let id = &it.first;
    assert!(!it.poll(id, LATER));
    assert_eq!(it.cancels(), 1);
    let observer = it.d.service().with_lock_wait(std::time::Duration::ZERO);
    let parent = it.d.slot("elastic");
    let marker = observer.step_down_marker(&parent).unwrap().unwrap();
    let flag = AtomicBool::new(false);
    let resume = || observer.send_smaller(id, &parent, (8, 4, &marker), LATER, &flag);
    let directory = ml_exp_io::directory::Directory::open(
        &it.d.f.settings.registry_root.join("submissions"),
        false,
    )
    .unwrap();
    let held = directory
        .lock(
            std::ffi::OsStr::new(".submissions.lock"),
            Default::default(),
        )
        .unwrap();
    // Stop at lock contention and resume with the same snapshot, without timing a thread.
    assert!(matches!(resume(), Err(ServiceError::Busy)));
    let reply = it
        .service
        .cancel(id, &format!("CANCEL {id}"), LATER, &flag)
        .unwrap();
    assert_eq!(reply["cancellation"]["termination_verified"], true);
    assert!(observer.step_down_marker(&parent).unwrap().is_none());
    let status = it.d.f.root.path().join("project/runs/elastic/status.json");
    let cancelled = fs::read(&status).unwrap();
    drop(held);

    assert!(!resume().unwrap());
    assert_eq!(fs::read(status).unwrap(), cancelled);
    assert_eq!(it.cancels(), 1);
    it.assert_final();
}

#[test]
fn cancelling_after_delivery_prevents_the_smaller_attempt_from_claiming() {
    let mut it = Elastic::new();
    assert!(!it.poll(&it.first, LATER));
    let parent = it.d.slot("elastic");
    assert!(it.service.step_down_marker(&parent).unwrap().is_some());

    // Delivery finished and the executor acquired the global lock. Cancel the
    // parent synchronously before the executor can claim the prepared child.
    it.service = it.service.with_lock_wait(std::time::Duration::ZERO);
    it.service.before_fallback_claim = Some(|service, id| {
        let reply = service
            .cancel(id, &format!("CANCEL {id}"), LATER, &AtomicBool::new(false))
            .unwrap();
        assert_eq!(reply["cancellation"]["termination_verified"], true);
    });
    assert!(!it.poll(&it.first, LATER));
    assert!(it.service.step_down_marker(&parent).unwrap().is_none());
    let child = it.d.attempt_slot("elastic", "attempt-002");
    let action = child.plan["action_id"].as_str().unwrap();
    let reopened = it.d.service();
    assert_eq!(reopened.get(action, LATER).unwrap()["status"], "PREPARED");
    assert!(
        !reopened
            .maybe_fallback_queued_gpus(&it.first, LATER, &AtomicBool::new(false))
            .unwrap()
    );
    assert_eq!(it.cancels(), 1);
    assert_eq!(it.d.sbatch_calls(), 1);
}

#[test]
fn a_persons_cancellation_is_final_before_and_during_a_step_down() {
    let cancel = |it: &Elastic| {
        it.service
            .cancel(
                &it.first,
                &format!("CANCEL {}", it.first),
                LATER,
                &AtomicBool::new(false),
            )
            .unwrap()
    };
    let during = Elastic::new();
    assert!(!during.poll(&during.first, LATER));
    assert_eq!(
        cancel(&during)["cancellation"]["termination_verified"],
        true
    );
    assert!(!during.poll(&during.first, LATER));
    during.assert_final();

    // The scheduler takes a while to stop the job.
    let mut before = Elastic::new();
    before.tool("scancel", "exit 0");
    before.service = before.service.with_lock_wait(std::time::Duration::ZERO);
    let directory = ml_exp_io::directory::Directory::open(
        &before.d.f.settings.registry_root.join("submissions"),
        false,
    )
    .unwrap();
    // Contention on this exact Attempt still prevents a second cancellation.
    let slot = before.d.slot("elastic");
    let b = &slot.binding;
    let key =
        ml_exp_core::first_submission::native::attempt_slot(&b.project, &b.run_id, &b.attempt_id)
            .unwrap();
    let slots = directory
        .child(std::ffi::OsStr::new("slots"), false)
        .unwrap();
    let own = slots
        .lock(
            std::ffi::OsStr::new(&format!("{key}.json")),
            Default::default(),
        )
        .unwrap();
    assert!(matches!(
        before.service.cancel(
            &before.first,
            &format!("CANCEL {}", before.first),
            LATER,
            &AtomicBool::new(false),
        ),
        Err(ServiceError::Busy)
    ));
    drop(own);
    // Another gateway holds the service lock while this verified job is QUEUED.
    let held = directory
        .lock(
            std::ffi::OsStr::new(".submissions.lock"),
            Default::default(),
        )
        .unwrap();
    let pending = cancel(&before);
    assert_eq!(pending["cancellation"]["termination_verified"], false);
    drop(held);
    assert!(!before.poll(&before.first, LATER));
    before.job_becomes("|CANCELLED|0:00|");
    assert!(!before.poll(&before.first, LATER));
    before.assert_final();
}

#[test]
fn a_job_that_started_or_ended_before_the_cancellation_arrived_is_left_alone() {
    for state in ["|RUNNING|0:05|", "|COMPLETED|00:00:54|"] {
        let it = Elastic::new();
        let mode = it.d.f.root.path().join("mode");
        let flag = AtomicBool::new(false);
        fs::write(&mode, "ssh255").unwrap();
        it.service
            .maybe_fallback_queued_gpus(&it.first, LATER, &flag)
            .unwrap();
        fs::write(&mode, "ledger").unwrap();
        it.job_becomes(state);
        for _ in 0..2 {
            assert!(!it.poll(&it.first, LATER));
        }
        assert_eq!(it.cancels(), 0, "{state}");
        it.assert_final();
    }
}

#[test]
fn a_step_down_that_waited_for_a_day_is_not_continued() {
    let it = Elastic::new();
    assert!(!it.poll(&it.first, LATER));
    assert_eq!(it.cancels(), 1);
    for now in ["2026-10-29T00:03:00Z", LATER] {
        assert!(!it.poll(&it.first, now));
    }
    it.assert_final();
}
