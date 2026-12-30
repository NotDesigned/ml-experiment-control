//! Cancel or retry the latest submission.
use super::*;

/// Stop the latest job, after saying which one.
pub fn cancel(client: &Client, directory: &Path, hooks: Hooks<'_>) -> Result<Value, Error> {
    cancel_record(client, &latest(directory)?, None, hooks)
}

pub(super) fn cancel_record(
    client: &Client,
    latest: &Latest,
    expected_attempt: Option<&str>,
    hooks: Hooks<'_>,
) -> Result<Value, Error> {
    let health = client.health()?;
    let id = sent(latest)?;
    let current = show(client, id, &health)?;
    cancel_checked(latest, &current, expected_attempt, hooks.confirm, || {
        submissions::execute(
            client,
            &submissions::plan(submissions::Command::Cancel {
                submission: id,
                confirmation: &format!("CANCEL {id}"),
            })?,
            &health,
        )
    })
}

fn cancel_checked(
    latest: &Latest,
    current: &Value,
    expected_attempt: Option<&str>,
    confirm: &mut dyn FnMut(&str) -> Result<bool, Error>,
    send: impl FnOnce() -> Result<Value, Error>,
) -> Result<Value, Error> {
    let id = sent(latest)?;
    if current["project"] != latest.project
        || current["run_id"] != latest.run_id
        || current["submission_id"] != id
    {
        return Err(Error::Response);
    }
    let attempt = current["attempt_id"].as_str().ok_or(Error::Response)?;
    if expected_attempt.is_some_and(|expected| expected != attempt) {
        return Err(Error::Response);
    }
    let question = format!(
        "Cancel {} ({}), now {}",
        latest.run_id,
        attempt,
        describe(current).unwrap_or_else(|| current["status"].to_string())
    );
    if !confirm(&question)? {
        return Err(Error::Observation("not cancelled; nothing was sent"));
    }
    // Only the cancel POST confirms withdrawal. PREPARED alone can still be dispatched.
    match send() {
        Err(Error::Http(failure))
            if failure.status == 409
                && failure.error_code == "SUBMISSION_NOT_SENT"
                && attempt == "attempt-001"
                && current["status"] == "PREPARED"
                && current["execution"]["status"] == "PREPARED" =>
        {
            Ok(json!({
                "project": latest.project, "run_id": latest.run_id,
                "submission_id": id, "attempt_id": attempt,
                "status": "NOT_SENT", "scheduler_submitted": false,
                "http_status": failure.status, "code": failure.error_code
            }))
        }
        result => result,
    }
}

#[test]
fn only_a_confirmed_unsent_first_attempt_completes_cancel() {
    let id = format!("action-{}", "a".repeat(16));
    let record = Latest {
        project: "demo".into(),
        run_id: "train".into(),
        submission_id: Some(id.clone()),
        unsettled: false,
    };
    let view = json!({
        "project":"demo", "run_id":"train", "submission_id":id, "attempt_id":"attempt-001",
        "status":"PREPARED", "execution":{"status":"PREPARED"}, "dispatch_phase":"DELIVERING_WORKER"
    });
    let cancel = |current: &Value, status, code: &str| {
        cancel_checked(&record, current, None, &mut |_| Ok(true), || {
            Err(Error::Http(Box::new(
                ml_exp_core::diagnostic::HttpFailure::from_response(
                    status,
                    Some(code),
                    None,
                    b"{}",
                    "",
                    0,
                ),
            )))
        })
    };
    let code = "SUBMISSION_NOT_SENT";
    assert!(matches!(
        cancel_checked(
            &record,
            &view,
            Some("attempt-002"),
            &mut |_| panic!(),
            || panic!()
        ),
        Err(Error::Response)
    ));
    assert!(matches!(
        cancel_checked(
            &record,
            &view,
            Some("attempt-001"),
            &mut |_| Ok(false),
            || panic!()
        ),
        Err(Error::Observation(_))
    ));
    let result = cancel(&view, 409, code).unwrap();
    assert_eq!(
        result,
        json!({
            "project":"demo", "run_id":"train", "submission_id":id, "attempt_id":"attempt-001",
            "status":"NOT_SENT", "scheduler_submitted":false, "http_status":409, "code":code
        })
    );
    for (status, other) in [
        (503, code),
        (503, "SUBMISSION_BUSY"),
        (409, "CLOUD_EVIDENCE_UNAVAILABLE"),
    ] {
        assert_eq!(cancel(&view, status, other).unwrap_err().code(), other);
    }
    for field in ["project", "run_id", "submission_id"] {
        let mut changed = view.clone();
        changed[field] = json!("other");
        assert!(matches!(
            cancel_checked(&record, &changed, None, &mut |_| panic!(), || panic!()),
            Err(Error::Response)
        ));
    }
    for (field, value) in [("attempt_id", "attempt-002"), ("status", "VERIFIED")] {
        let mut changed = view.clone();
        changed[field] = json!(value);
        assert_eq!(cancel(&changed, 409, code).unwrap_err().code(), code);
    }
}

/// Run the latest Run again as a new Attempt, from a checkpoint or the start.
///
/// Repeating this must never start a further job by accident. A prepared Attempt that was
/// not sent is finished rather than replaced. If a send's outcome was never learned, the
/// repeat only finds out what happened. The server decides whether the last job has ended;
/// the client only refuses early where its own view is fresh.
pub fn retry(
    client: &Client,
    directory: &Path,
    checkpoint: Option<String>,
    mut hooks: Hooks<'_>,
) -> Result<Value, Error> {
    use ml_exp_core::{
        checkpoints::Reference,
        first_submission::native::retry::{Request, StartFrom},
    };
    let health = client.health()?;
    let latest = latest(directory)?;
    let parent = sent(&latest)?.to_owned();
    let current = show(client, &parent, &health)?;
    let attempt = current["attempt_id"]
        .as_str()
        .ok_or(Error::Response)?
        .to_owned();
    if current["status"] == "BLOCKED" {
        dispatch(client, &parent, &health)?;
        return Err(Error::Submit(format!(
            "{parent} is blocked; nothing was sent"
        )));
    }
    let existing_attempt = unsent(&current["status"]) || latest.unsettled;
    if checkpoint.is_some() && existing_attempt {
        return Err(Error::Submit(format!(
            "{attempt} of {} already exists and --checkpoint would not apply to it; \
             run `ml-exp retry` to finish it first",
            latest.run_id
        )));
    }
    let settled = |id: &str, unsettled: bool| Latest {
        project: latest.project.clone(),
        run_id: latest.run_id.clone(),
        submission_id: Some(id.to_owned()),
        unsettled,
    };
    let spend_of = |view: &Value| {
        view["preflight_summary"]["max_gpu_hours"]
            .as_f64()
            .unwrap_or(0.0)
    };
    let spend = spend_of(&current);
    let resources = current["preflight_summary"]["resources"].clone();
    if submissions::dispatch_phase(&current).is_some() {
        let current = watch(
            client,
            &latest.project,
            &latest.run_id,
            &parent,
            None,
            current,
            &health,
            &mut hooks,
        );
        return Ok(retried(&latest, &parent, &current, true));
    }
    let id = if unsent(&current["status"]) {
        let question = format!(
            "Send {} {attempt}, prepared but not sent yet\n  resources {resources}\n  spend     up to {spend} more GPU hours",
            latest.run_id,
        );
        if !(hooks.confirm)(&question)? {
            return Err(Error::Observation("not submitted; nothing was sent"));
        }
        parent.clone()
    } else {
        // Anything unresolved is resolved first, and only what is confirmed can be followed.
        let current = observe(client, &parent, current, &health)?;
        if current["status"] != "VERIFIED" {
            remember(directory, &settled(&parent, true));
            return Err(Error::Submit(format!(
                "{attempt} of {} is {}: a job may exist and its outcome is unresolved. \
                 Nothing new was sent; try again later, or see `ml-exp run reconcile --help`",
                latest.run_id,
                current["status"].as_str().unwrap_or("unknown"),
            )));
        }
        if latest.unsettled {
            remember(directory, &settled(&parent, false));
            let current = watch(
                client,
                &latest.project,
                &latest.run_id,
                &parent,
                None,
                current,
                &health,
                &mut hooks,
            );
            return Ok(retried(&latest, &parent, &current, true));
        }
        let current = refreshed(client, &parent, current.clone(), &health).unwrap_or(current);
        if reporting(&current) && current.get("cloud_observation").is_some() && !over(&current) {
            return Err(Error::Submit(format!(
                "{attempt} of {} has not ended ({}); `ml-exp cancel` stops it",
                latest.run_id,
                job_state(&current).unwrap_or("unknown"),
            )));
        }
        let question = format!(
            "Run {} again after {attempt}, from {}\n  resources {resources}\n  spend     up to {spend} more GPU hours",
            latest.run_id,
            checkpoint
                .as_deref()
                .unwrap_or("the start it was frozen with"),
        );
        if !(hooks.confirm)(&question)? {
            return Err(Error::Observation("not submitted; nothing was sent"));
        }
        let start = StartFrom {
            run_id: latest.run_id.clone(),
            attempt_id: attempt.clone(),
        };
        let request = Request {
            confirmation: String::new(),
            restart_from: checkpoint.is_none().then_some(start),
            // A checkpoint names its Attempt, and a server that can say which one
            // refuses a checkpoint of another Attempt by saying so.
            resume_from: checkpoint.map(|checkpoint_id| Reference {
                run_id: latest.run_id.clone(),
                attempt_id: if crate::session::offers(&health, submissions::RUN_CENTRIC) {
                    String::new()
                } else {
                    attempt.clone()
                },
                checkpoint_id,
            }),
            max_gpu_hours: spend,
            reason: REASON.into(),
        };
        submissions::execute(
            client,
            &submissions::plan(submissions::Command::Retry {
                submission: &parent,
                request: &request,
            })?,
            &health,
        )?;
        let prepared = submissions::execute(
            client,
            &submissions::plan(submissions::Command::Prepare {
                project: &latest.project,
                run: &latest.run_id,
                max_gpu_hours: spend,
                reason: REASON,
            })?,
            &health,
        )?;
        prepared["submission_id"]
            .as_str()
            .ok_or(Error::Response)?
            .to_owned()
    };
    remember(directory, &settled(&id, true));
    let current = send(client, &id, &health)?;
    remember(directory, &settled(&id, unlearned(&current)));
    let current = watch(
        client,
        &latest.project,
        &latest.run_id,
        &id,
        None,
        current,
        &health,
        &mut hooks,
    );
    Ok(retried(&latest, &id, &current, false))
}

#[derive(Default)]
pub struct RetryOverrides {
    pub new_run_id: Option<String>,
    pub gpus: Option<u32>,
    pub cpus: Option<u32>,
    pub memory_gb: Option<u32>,
    pub walltime_seconds: Option<u64>,
    pub allocation: Option<String>,
    pub priority: Option<u8>,
    pub retry_on_preempt: Option<u32>,
    pub max_continuations: Option<u32>,
    pub drain_grace_seconds: Option<u64>,
    pub stall_timeout_seconds: Option<u64>,
    pub min_gpus: Option<u32>,
    pub fallback_timeout_seconds: Option<u64>,
    pub target_gpus: Option<u32>,
    pub auto_upscale: bool,
    pub checkpoint: Option<String>,
    /// Optional local directory to pack and upload as a fresh code snapshot (`--update-code` / `--reupload-code`).
    pub reupload_code_dir: Option<PathBuf>,
    /// Extra path/glob exclusions when packing `reupload_code_dir`.
    pub exclude: Vec<String>,
    /// Optional target executor for cross-executor OSS checkpoint resume (e.g. `colab-a100` -> `pai-h200`).
    pub executor: Option<String>,
    /// Optional target runtime ID or prebuilt runtime alias when switching executors.
    pub runtime_id: Option<String>,
    /// Optional complete command replacement (`-- <CMD...>`).
    pub command: Option<Vec<String>>,
    /// Optional `KEY=VALUE` training hyperparameter overrides (`--override train.micro_batch_size=16`).
    pub overrides: Vec<String>,
    /// Optional environment variable overrides (`--env KEY=VALUE`).
    pub env: BTreeMap<String, String>,
    /// Explicitly start a fresh W&B Run instead of continuing the parent Run's W&B curve.
    pub new_wandb_run: bool,
}

impl RetryOverrides {
    pub fn has_shape_changes(&self) -> bool {
        self.new_run_id.is_some()
            || self.gpus.is_some()
            || self.cpus.is_some()
            || self.memory_gb.is_some()
            || self.walltime_seconds.is_some()
            || self.allocation.is_some()
            || self.priority.is_some()
            || self.retry_on_preempt.is_some()
            || self.max_continuations.is_some()
            || self.drain_grace_seconds.is_some()
            || self.stall_timeout_seconds.is_some()
            || self.min_gpus.is_some()
            || self.fallback_timeout_seconds.is_some()
            || self.target_gpus.is_some()
            || self.auto_upscale
            || self.reupload_code_dir.is_some()
            || self.executor.is_some()
            || self.runtime_id.is_some()
            || self.command.is_some()
            || !self.overrides.is_empty()
            || !self.env.is_empty()
            || self.new_wandb_run
    }
}
