//! The dispatch queue while the service lock or its own file is not to be had.
use super::*;

/// Runs that are created and prepared, for a queue that has not started yet.
struct Queue {
    d: Delivering,
    service: Arc<Service>,
    now: String,
    expires: String,
}
impl Queue {
    fn new() -> Self {
        let d = Delivering::new();
        let service = d.service().with_lock_wait(Duration::from_millis(50));
        let (now, _) = crate::projects::transition_context().unwrap();
        let expires = crate::renewal::expiry(&now).unwrap();
        Self {
            d,
            service: Arc::new(service),
            now,
            expires,
        }
    }
    fn context<'a>(&'a self, transition_id: &'a str) -> Context<'a> {
        Context {
            now: &self.now,
            expires: &self.expires,
            transition_id,
        }
    }
    fn prepared(&self, run: &str) -> (String, Prepared) {
        let mut request = creation_request(&self.d.f);
        request.run_id = run.into();
        request.code_source_id = Some(self.d.f.runtime.source_id.clone());
        self.service.create_run("demo", request, &self.now).unwrap();
        let (_, id) = crate::projects::transition_context().unwrap();
        let view = self
            .service
            .prepare("demo", run, approval(), self.context(&id))
            .unwrap();
        let action = view["submission_id"].as_str().unwrap().to_owned();
        (action, self.d.slot(run))
    }
    fn send(&self, action: &str) {
        let (_, id) = crate::projects::transition_context().unwrap();
        let view = self
            .service
            .dispatch(
                action,
                &format!("EXECUTE {action}"),
                "",
                self.context(&id),
                &AtomicBool::new(false),
            )
            .unwrap();
        assert_eq!(view["next_action"], "WAIT");
    }
    fn status(&self, action: &str) -> Value {
        self.service.get(action, &self.now).unwrap()["status"].clone()
    }
    fn directory(&self) -> PathBuf {
        self.d.f.settings.registry_root.join("submissions")
    }
}
fn until(what: &str, reached: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !reached() {
        assert!(Instant::now() < deadline, "{what}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The lock belongs to a call for another cluster whose gateway does not answer. The user
/// was told that this submission is accepted.
#[test]
fn an_accepted_submission_waits_as_long_as_another_call_holds_the_lock() {
    let q = Queue::new();
    let (id, prepared) = q.prepared("queued");
    q.d.f.tools(&prepared);
    q.d.observed(&prepared, "24827");
    let held = ml_exp_io::directory::Directory::open(&q.directory(), false)
        .unwrap()
        .lock(
            std::ffi::OsStr::new(".submissions.lock"),
            Default::default(),
        )
        .unwrap();
    q.service.start_dispatchers().unwrap();
    q.send(&id);
    // Each turn asks the gateway helper once before it asks for the lock.
    let turns = || {
        let log = fs::read_to_string(q.d.f.root.path().join("calls"));
        log.unwrap_or_default().lines().count()
    };
    until("the submission was given up", || turns() >= 6);
    assert_eq!(q.status(&id), "PREPARED");
    assert_eq!(q.d.sbatch_calls(), 0);

    drop(held);
    until("it was not sent", || q.status(&id) == "VERIFIED");
    assert_eq!(q.d.sbatch_calls(), 1);
}

/// CI runs this as an ordinary user. Root writes to the directory all the same.
#[test]
fn a_queue_whose_file_cannot_be_written_for_a_moment_goes_on() {
    let q = Queue::new();
    let (first, prepared) = q.prepared("first");
    let (second, next) = q.prepared("second");
    q.d.f.tools(&prepared);
    q.d.observed(&prepared, "24827");
    // Hold every call to the gateway until both wait in the queue.
    let hold = q.d.f.root.path().join("hold");
    fs::write(&hold, "").unwrap();
    let script = q.d.f.root.path().join("fake-ssh");
    let original = fs::read_to_string(&script).unwrap();
    let wait = format!(
        "#!/bin/sh\nwhile test -f {}; do sleep 0.02; done\n",
        quote(&hold)
    );
    fs::write(&script, original.replacen("#!/bin/sh\n", &wait, 1)).unwrap();
    q.service.start_dispatchers().unwrap();
    q.send(&first);
    q.send(&second);
    let slots = q.directory().join("slots");
    fs::set_permissions(&slots, fs::Permissions::from_mode(0o500)).unwrap();
    fs::remove_file(hold).unwrap();
    until("the first one was not sent", || {
        q.status(&first) == "VERIFIED"
    });
    // Its entry is still in the file, which cannot be written.
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(q.status(&second), "PREPARED");
    q.d.observed(&next, "24828");
    fs::set_permissions(&slots, fs::Permissions::from_mode(0o700)).unwrap();
    until("the queue ended", || q.status(&second) == "VERIFIED");
    assert_eq!(q.d.sbatch_calls(), 2);
}

/// A worker can take many minutes to reach a gateway on a slow line.
#[test]
fn a_cancel_takes_back_a_submission_whose_files_are_still_on_their_way() {
    let q = Queue::new();
    let (first, prepared) = q.prepared("first");
    let (second, next) = q.prepared("second");
    q.d.f.tools(&next);
    q.d.observed(&next, "24828");
    // At the start one worker goes up for nobody in particular.
    q.service.start_dispatchers().unwrap();
    until("the worker did not go up", || {
        Path::new(&q.d.worker_path()).exists() && Arc::strong_count(&q.service) == 1
    });
    let hold = q.d.f.root.path().join("hold");
    fs::write(&hold, "").unwrap();
    let wait = format!("while test -f {}; do sleep 0.02; done\n", quote(&hold));
    slow_gateway(q.d.f.root.path(), "set -eu\n", &wait);
    q.send(&first);
    q.send(&second);
    let phase = |action: &str| {
        let view = q.service.get(action, &q.now).unwrap();
        view["dispatch_phase"].clone()
    };
    until("the delivery did not start", || {
        phase(&first) == "DELIVERING_WORKER"
    });
    let cancel = |action: &str| {
        let confirmation = format!("CANCEL {action}");
        let flag = AtomicBool::new(false);
        q.service.cancel(action, &confirmation, &q.now, &flag)
    };
    assert!(matches!(cancel(&first), Err(ServiceError::NotSent)));
    // It is gone from the disk too, so a restart does not send it.
    let slots = q.directory().join("slots");
    let backend = &prepared.request.intent().target.backend_id;
    let saved = fs::read(slots.join(format!("dispatch-{backend}.json"))).unwrap();
    let entries: Value = serde_json::from_slice(&saved).unwrap();
    assert_eq!(entries.as_array().unwrap().len(), 1);
    assert_eq!(entries[0]["action"], second);
    // The transfer ends although the gateway still does not answer, so the next one starts.
    until("the transfer went on", || {
        phase(&second) == "DELIVERING_WORKER"
    });
    fs::remove_file(hold).unwrap();
    until("the second one was not sent", || {
        q.status(&second) == "VERIFIED"
    });
    assert_eq!(q.status(&first), "PREPARED");
    assert_eq!(q.d.sbatch_calls(), 1);

    // Sending it again is a new decision of the user's.
    q.d.observed(&prepared, "24829");
    q.send(&first);
    until("the first one was not sent", || {
        q.status(&first) == "VERIFIED"
    });
    assert_eq!(q.d.sbatch_calls(), 2);
}
