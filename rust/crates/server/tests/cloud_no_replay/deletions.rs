//! Administrative deletion of stored files: what refuses it, and what comes first.
use super::*;
use administration::{Choice, Request as Deletion};
use ml_exp_core::checkpoints::Reference;
use ml_exp_server::checkpoints::Store as Checkpoints;

struct Deleting {
    c: CopyFixture,
    service: Arc<Service>,
    admin: administration::Service,
    action: String,
    context: ml_exp_core::checkpoints::Context,
    checkpoint: String,
}
impl Deleting {
    /// A running job with one checkpoint.
    fn new() -> Self {
        let c = CopyFixture::new(Kind::Pai, 1);
        let service = c.open();
        let (action, execution) = c.f.ready(&service, "train");
        c.f.execute(&service, &action).unwrap();
        administration::Service::initialize(&c.f.settings).unwrap();
        let admin =
            administration::Service::open(c.f.settings.clone(), None, Some(service.clone()))
                .unwrap();
        let context = execution.package().unwrap().checkpoint_context.unwrap();
        let ready = json!({"step":4,"files":[{"path":"checkpoints/step-4/state.pt","bytes":17,
            "sha256":"a".repeat(64)}]});
        let document = Checkpoints::open_existing(&c.f.settings.registry_root)
            .unwrap()
            .register(&context, &ready, T_CREATE)
            .unwrap();
        Self {
            c,
            service,
            admin,
            action,
            context,
            checkpoint: document["checkpoint_id"].as_str().unwrap().into(),
        }
    }
    fn end(&self) {
        self.c.provider.set_state("FAILED");
    }
    fn plan(&self, request: &str, selection: Choice) -> Result<Value, error::Error> {
        let request = Deletion {
            request_id: request.into(),
            selection,
        };
        self.admin.prepare(&self.action, request, T_RECONCILE)
    }
    fn plan_checkpoint(&self, request: &str) -> Result<Value, error::Error> {
        let checkpoint_id = self.checkpoint.clone();
        self.plan(request, Choice::Checkpoint { checkpoint_id })
    }
    fn execute(&self, plan: &Value) -> Result<Value, error::Error> {
        let id = plan["plan_id"].as_str().unwrap();
        self.admin.execute(id, &format!("DELETE {id}"))
    }
    /// The checkpoints that a Run can still start from.
    fn registered(&self) -> usize {
        Checkpoints::open_existing(&self.c.f.settings.registry_root)
            .unwrap()
            .list(&self.context)
            .unwrap()
            .len()
    }
}
fn blocked(result: Result<Value, error::Error>) {
    assert_eq!(result.unwrap_err().code, "ADMINISTRATION_BLOCKED");
}

#[test]
fn nothing_can_be_planned_while_the_job_may_still_write() {
    let d = Deleting::new();
    for choice in [Choice::State, Choice::Outputs] {
        blocked(d.plan(REQUEST_A, choice));
    }
    blocked(d.plan_checkpoint(REQUEST_A));
    let plans = || {
        fs::read_dir(d.c.f.settings.registry_root.join("administration"))
            .unwrap()
            .filter(|entry| {
                let name = entry.as_ref().unwrap().file_name();
                name.to_str().unwrap().ends_with(".json")
            })
            .count()
    };
    assert_eq!(plans(), 0);
    d.end();
    assert_eq!(
        d.plan(REQUEST_A, Choice::State).unwrap()["status"],
        "PREPARED"
    );
    assert_eq!(plans(), 1);
    assert_eq!(d.c.provider.creates(), 1);
}

/// The plan was made while nobody needed the checkpoint. A Run that starts from it since then
/// would find nothing.
#[test]
fn a_checkpoint_that_another_run_starts_from_stays() {
    let d = Deleting::new();
    d.end();
    let plan = d.plan_checkpoint(REQUEST_A).unwrap();
    let mut next = d.c.f.run_request("next");
    next.resume_from = Some(Reference {
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        checkpoint_id: d.checkpoint.clone(),
    });
    d.service.create_run("demo", next, T_RECONCILE).unwrap();

    blocked(d.execute(&plan));
    blocked(d.plan_checkpoint(REQUEST_B));
    blocked(d.plan(REQUEST_C, Choice::State));
    assert_eq!(d.registered(), 1);
    assert_eq!(d.c.provider.creates(), 1);
}

/// A Run that starts between the two must not be given files that a job is about to remove.
#[test]
fn a_checkpoint_is_withdrawn_before_a_job_removes_its_files() {
    let d = Deleting::new();
    d.end();
    let plan = d.plan_checkpoint(REQUEST_A).unwrap();
    let registry = d.c.f.settings.registry_root.join("persistent-checkpoints");
    let held = Directory::open(&registry, false)
        .unwrap()
        .lock(
            std::ffi::OsStr::new(".checkpoints.lock"),
            LockOptions::default(),
        )
        .unwrap();
    blocked(d.execute(&plan));
    assert_eq!(d.c.provider.creates(), 1);

    drop(held);
    for _ in 0..2 {
        d.execute(&plan).unwrap();
        assert_eq!(d.registered(), 0);
        assert_eq!(d.c.provider.creates(), 2);
    }
}
