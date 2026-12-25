//! Submit prepared experiments that were armed.
use super::*;
use crate::backends::cloud::service::{Armed, Service};
use ml_exp_core::{preparation::classify_pending, slurm::delivery::DeliveryFailure};
use std::{collections::BTreeMap, time::Duration};

/// How long an armed preparation may wait. Nobody expects a job from an older one.
const SUBMIT_WITHIN: Duration = Duration::from_secs(24 * 3600);
/// An image build takes two hours at most. A build with no start or no known result is
/// given up after this.
const BUILD_WITHIN: Duration = Duration::from_secs(3 * 3600);
/// The client that armed a preparation starts its build itself, normally at once.
const CLIENT_STARTS_WITHIN: Duration = Duration::from_secs(30);

/// Advances armed preparations whose images finished building/converting and
/// executes their prepared Submission once through the idempotent `runs::apply`
/// path (never bypassing the sealed cloud outbox or Slurm ledger).
#[derive(Default)]
pub struct AutoSubmit {
    /// What kept each preparation waiting when it was last tried.
    refusals: BTreeMap<String, String>,
}

/// One armed preparation during one pass.
struct Pass<'a> {
    api: &'a api::Api,
    cloud: &'a Arc<Service>,
    armed: &'a Armed,
}

/// Run one step under its own clock and audit identity. Preparing and executing are two
/// transitions of one Action, and the second one is refused under the identity of the first.
fn step(run: impl FnOnce(runs::Context<'_>) -> Result<Value, Error>) -> Result<Value, Error> {
    let (now, transition) = crate::projects::transition_context()?;
    let expires = crate::renewal::expiry(&now)?;
    run(runs::Context {
        now: &now,
        expires: &expires,
        transition_id: &transition,
    })
}

impl AutoSubmit {
    pub fn pass(&mut self, api: &api::Api) {
        let Some(cloud) = api.cloud() else {
            return;
        };
        let pending = cloud.pending_auto_submit_preparations();
        self.refusals
            .retain(|id, _| pending.iter().any(|armed| armed.id == *id));
        for armed in &pending {
            let cloud = &cloud;
            Pass { api, cloud, armed }.run(&mut self.refusals);
        }
    }
}

impl Pass<'_> {
    fn run(&self, refusals: &mut BTreeMap<String, String>) {
        let Armed { project, id, .. } = self.armed;
        // Held until the job is sent, so that a cancellation comes before or after that.
        let Ok(guard) = Transition::claim(self.api, id) else {
            return;
        };
        let Ok(view) = self.cloud.experiment_status(project, id) else {
            return;
        };
        // The scan can predate a cancellation or a foreground handoff.
        if view["abandoned"] == true
            || view["auto_submitted"] == true
            || view["submission"]["submission_id"].as_str() != self.armed.submission.as_deref()
        {
            return;
        }
        let saved = self.armed.submission.clone();
        if let Some(submission) = saved.or_else(|| self.prepare(&guard, &view, refusals)) {
            self.send(&submission);
        }
    }

    /// Stop for good, and keep why. A later rebuild of a shared Runtime cannot revive it,
    /// and the client refuses the same request with this reason, so it says what works.
    fn give_up(&self, reason: &str) {
        let Armed { project, id, .. } = self.armed;
        eprintln!("auto-submit gave up {project}/{id}: {reason}");
        let _ = self.cloud.abandon_preparation(project, id, reason);
    }

    /// The submission, once the image, the data and the Run are there.
    fn prepare(
        &self,
        guard: &Transition<'_>,
        view: &Value,
        refusals: &mut BTreeMap<String, String>,
    ) -> Option<String> {
        let Armed {
            project,
            id,
            run_id,
            waited,
            ..
        } = self.armed;
        let classified = classify_pending(view, None);
        if classified.state == "FAILED" {
            self.give_up(&classified.note);
            return None;
        }
        let runtime = &view["runtime"];
        let status = runtime["status"].as_str().unwrap_or_default();
        let existed = self.api.run_exists(project, run_id);
        // A preparation makes its Run only once its image is ready.
        if existed && !matches!(status, "READY" | "EXISTING") {
            self.give_up(
                "RUN_ALREADY_EXISTS: another request made a Run with this name; choose a new Run name",
            );
            return None;
        }
        if *waited >= SUBMIT_WITHIN {
            let last = refusals
                .get(id)
                .map(|last| format!("; the last answer was {last}"))
                .unwrap_or_default();
            self.give_up(&format!(
                "not submitted within 24 hours; submit again under a new Run name{last}"
            ));
            return None;
        }
        let reconcile = || {
            if let Some(runtime_id) = runtime["runtime_id"].as_str() {
                let _ = self.cloud.reconcile_runtime(project, runtime_id);
            }
            None
        };
        match status {
            "READY" | "EXISTING" => {}
            // Asked at least once since the reply was lost or the API restarted. The build
            // may still run, and its image can still be accepted when it is published.
            "RECONCILE_REQUIRED"
                if !runtime["build_error"].is_null() && *waited >= BUILD_WITHIN =>
            {
                self.give_up(
                    "the image build left no result within 3 hours, so its outcome is unknown; submit again under a new Run name to check once more, or change the Dockerfile to start another build",
                );
                return None;
            }
            "RECONCILE_REQUIRED" => return reconcile(),
            // If an OCI->SIF conversion is running on a Slurm gateway across an API
            // restart (not in local active_builds), reconcile checks the gateway receipt.
            "EXECUTING" if runtime["phase"] == "OCI_TO_SIF" => return reconcile(),
            // Never sent to the builder: the client left first, or the builder was down.
            "PREPARED" if *waited >= BUILD_WITHIN => {
                self.give_up(
                    "the image build could not be started within 3 hours; submit again under a new Run name",
                );
                return None;
            }
            "PREPARED" if *waited >= CLIENT_STARTS_WITHIN => {}
            _ => return None,
        }
        match step(|context| guard.advance(project, context)) {
            Ok(advanced) => {
                refusals.remove(id);
                advanced["submission"]["submission_id"]
                    .as_str()
                    .map(str::to_owned)
            }
            Err(err) => {
                let refusal = format!("{}: {}", err.code, err.detail);
                if final_refusal(&err, existed) {
                    self.give_up(&refusal);
                } else if refusals.get(id) != Some(&refusal) {
                    eprintln!(
                        "auto-submit of {project}/{id} waits: HTTP {} {}",
                        err.status, err.code
                    );
                    refusals.insert(id.clone(), refusal);
                }
                None
            }
        }
    }

    fn send(&self, submission: &str) {
        let Armed { project, id, .. } = self.armed;
        let settle = || {
            let _ = self.cloud.mark_auto_submitted(project, id);
        };
        let now_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let Ok(current) = self.api.submission(submission, now_unix) else {
            return;
        };
        match current["status"].as_str() {
            // A later Attempt is a person's own retry.
            Some("PREPARED") if current["attempt_id"] == "attempt-001" => {}
            // In flight on another request; wait for it to settle.
            Some("EXECUTING") | None => return,
            // Already VERIFIED / BLOCKED / settled.
            Some(_) => return settle(),
        }
        match current["next_action"].as_str() {
            // Queued for delivery to a Slurm gateway.
            Some("WAIT") => return,
            // Gate expired or preparation became blocked; stop retrying forever.
            Some("REPREPARE") => return settle(),
            _ => {}
        }
        if serde_json::from_value::<DeliveryFailure>(current["delivery_failure"].clone())
            .is_ok_and(|failure| !failure.may_pass())
        {
            eprintln!(
                "auto-submit stopped for {project}/{id} ({submission}): {}",
                current["delivery_failure"]
            );
            return settle();
        }
        let Ok(owner) = self.api.action_owner(submission) else {
            return;
        };
        let op = runs::Operation::Execute {
            confirmation: format!("EXECUTE {submission}"),
            reason: "auto-submitted by server when image became READY".into(),
        };
        match step(|context| runs::apply(owner, submission, op, context)) {
            // A Slurm gateway's queue took it, and drops it again when the delivery fails.
            // Nothing is claimed or sent before the Action leaves PREPARED, so a later pass
            // repeats this until the gate closes.
            Ok(view) if view["status"] == "PREPARED" => {}
            Ok(_) => settle(),
            Err(err) if (400..500).contains(&err.status) => {
                // Permanent refusal (e.g. 409 SLURM_DELIVERY_REFUSED / expired gate /
                // conflict): never loop forever holding backend locks every 10s.
                eprintln!(
                    "auto-submit stopped for {project}/{id} ({submission}): HTTP {} {}",
                    err.status, err.code
                );
                settle();
            }
            Err(_) => {
                // Transient 5xx (e.g. 503 SUBMISSION_BUSY / gateway timeout): retry later.
            }
        }
    }
}

/// Whether a later pass would only get this answer again. A Run that was there before is
/// repeated from what it froze, so a refusal then says that another request made it.
fn final_refusal(err: &Error, run_existed: bool) -> bool {
    permanent_refusal(err)
        || matches!(err.code, "RUN_ALREADY_EXISTS" | "DATA_COPY_FAILED")
        || run_existed
            && (400..500).contains(&err.status)
            && err.status != 429
            && err.code != "CLOUD_STORAGE_LOW"
}

pub fn start_auto_submit_worker(
    api: Arc<crate::api::Api>,
) -> std::io::Result<crate::background::Worker> {
    crate::background::Worker::spawn("native-auto-submit", move |stop| {
        let mut worker = AutoSubmit::default();
        while !stop.requested() {
            worker.pass(&api);
            for _ in 0..10 {
                if !stop.pause() {
                    return;
                }
            }
        }
    })
}

#[test]
fn only_deterministic_admission_refusals_stop_a_preparation() {
    for status in [404, 409, 429, 500, 503, 504] {
        assert!(!permanent_refusal(&Error {
            status,
            code: "RUN_CREATION_BUSY",
            detail: ""
        }));
    }
    assert!(permanent_refusal(&Error {
        status: 422,
        code: "RUN_CREATION_REJECTED",
        detail: "unsupported checkpoint"
    }));
}

#[test]
fn a_run_that_was_there_first_ends_a_preparation_unless_the_answer_can_change() {
    let refusal = |status, code| Error {
        status,
        code,
        detail: "",
    };
    for (status, code, last, last_with_run) in [
        (409, "RUN_ALREADY_EXISTS", true, true),
        (409, "DATA_COPY_FAILED", true, true),
        (409, "RUN_CREATION_CONFLICT", false, true),
        (409, "CLOUD_EVIDENCE_UNAVAILABLE", false, true),
        (404, "DATASET_NOT_FOUND", false, true),
        (409, "CLOUD_STORAGE_LOW", false, false),
        (429, "LOCAL_OPERATION_BUSY", false, false),
        (503, "CLOUD_RUN_BUSY", false, false),
        (500, "RUN_CREATION_UNCERTAIN", false, false),
    ] {
        let err = refusal(status, code);
        assert_eq!(final_refusal(&err, false), last, "{code}");
        assert_eq!(final_refusal(&err, true), last_with_run, "{code}");
    }
}

#[test]
fn model_dispatch_admission() {
    let graph = crate::model::graph("Dispatch");
    for case in &graph {
        let s = &case.state;
        if s["claim"] == true {
            continue;
        }
        let runtime = if s["ready"] == true {
            "READY"
        } else {
            "EXECUTING"
        };
        let prep = json!({"auto_submit":s["armed"],"abandoned":s["invalid"],
                          "runtime":{"status":runtime}});
        let expected = match s["phase"].as_str().unwrap() {
            "Preparing" => "PREPARING_IMAGE",
            "Awaiting" | "Delayed" => "AWAITING_SUBMISSION",
            "Rejected" => "FAILED",
            other => panic!("unmapped preparation {other}"),
        };
        assert_eq!(classify_pending(&prep, None).state, expected, "{case:?}");
        for (action, status, code) in [
            ("PreflightReject", 422, "RUN_CREATION_REJECTED"),
            ("BadSource", 422, "RUN_CREATION_REJECTED"),
            ("Busy", 503, "RUN_CREATION_BUSY"),
        ] {
            if case.allows(action) {
                let target = case.step(&graph, action);
                let stop = permanent_refusal(&Error {
                    status,
                    code,
                    detail: "",
                });
                assert_eq!(target.state["invalid"], stop, "{case:?} {action}");
                assert_eq!(target.state["armed"], !stop, "{case:?} {action}");
            }
        }
    }
}
