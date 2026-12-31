//! Deliver code, reuse environments and arm automatic submission.
use super::*;

pub(super) fn retried(latest: &Latest, id: &str, current: &Value, existing: bool) -> Value {
    let mut result = json!({
        "project": latest.project,
        "run_id": latest.run_id,
        "attempt_id": current["attempt_id"],
        "submission_id": id,
        "status": current["status"],
        "job_state": job_state(current),
        "job_over": over(current),
        "watching_stopped": current["watching_stopped"] == true,
        "already_submitted": existing,
        "next": ["ml-exp status", "ml-exp logs", "ml-exp results"],
    });
    describe_dispatch(current, &mut result);
    result
}

pub(super) fn read_dockerfile(directory: &Path, name: &str) -> Result<String, Error> {
    let path = directory.join(name);
    let missing = || {
        Error::Submit(format!(
            "{} needs a Dockerfile starting with FROM IMAGE@sha256:DIGEST; \
             `docker buildx imagetools inspect IMAGE` prints the digest",
            directory.display()
        ))
    };
    if std::fs::metadata(&path).map_err(|_| missing())?.len() > DOCKERFILE_LIMIT {
        return Err(Error::Submit("the Dockerfile exceeds 256 KiB".into()));
    }
    std::fs::read_to_string(&path).map_err(|_| missing())
}

/// Whether the code leaves the image, and how the question puts it. `environment` is the
/// archive to build from when it does, and the whole directory is the code either way.
pub(super) struct Delivery {
    pub(super) environment: Option<sources::PreparedArchive>,
    pub(super) line: String,
}

/// Decided only by the directory and the executor, so a repeat decides the same.
#[allow(clippy::too_many_arguments)]
pub(super) fn deliver(
    client: &Client,
    spec: &Spec,
    plan: &Plan,
    dockerfile: &str,
    archive: &sources::PreparedArchive,
    executor: &Value,
    project_exists: bool,
) -> Result<Delivery, Error> {
    use dockerfile::Split;
    let files = archive.paths.len();
    let delivery = &executor["capabilities"]["code_delivery"];
    // An earlier server names only the worker, and its Runtimes are named by that.
    let worker = delivery["runtime_identity"]
        .as_str()
        .or(delivery["worker_sha256"].as_str());
    let mib = |bytes: u64| bytes / (1024 * 1024);
    let split = match worker {
        None => Split::Whole("this executor keeps code in the image".into()),
        // Too large to go with a job is no reason to stop one that works from the image.
        Some(_) if archive.expanded_bytes > ml_exp_core::sources::MAX_CODE_BYTES => {
            Split::Whole(format!(
                "the code is {} MiB and only {} MiB can go with a job; move large files to data \
                 with `ml-exp data upload` to stop rebuilding on every change",
                mib(archive.expanded_bytes),
                mib(ml_exp_core::sources::MAX_CODE_BYTES),
            ))
        }
        Some(_) if !sources::listing_fits(&archive.paths) => {
            Split::Whole("the list of files is too long to go with a job".into())
        }
        Some(_) if spec.extra.contains_key("data_preparation") => {
            Split::Whole("data_preparation needs its code in the image".into())
        }
        Some(_) => dockerfile::split(dockerfile, &spec.dockerfile, &archive.paths),
    };
    let built_from = match &split {
        Split::Files(paths) => paths.as_slice(),
        Split::Whole(_) => archive.paths.as_slice(),
    };
    let reused = project_exists
        && worker.is_some_and(|worker| environment_ready(client, spec, plan, built_from, worker));
    Ok(match split {
        Split::Files(paths) => {
            let line = if reused {
                format!("reused; {files} code files go with the job")
            } else {
                format!(
                    "will be built if needed from {} files; {files} code files go with the job",
                    paths.len()
                )
            };
            Delivery {
                environment: Some(sources::pack_subset(
                    archive,
                    &paths,
                    (spec.dockerfile.as_str(), dockerfile),
                )?),
                line,
            }
        }
        Split::Whole(why) => Delivery {
            environment: None,
            line: if reused {
                format!("reused; its {files} files hold the code, because {why}")
            } else if worker.is_none() {
                format!("built with the code, {files} files, because {why}")
            } else {
                format!("will be built if needed with the code, {files} files, because {why}")
            },
        },
    })
}

/// Only for the question, so anything it cannot learn reads as a build to come.
pub(super) fn environment_ready(
    client: &Client,
    spec: &Spec,
    plan: &Plan,
    files: &[String],
    worker: &str,
) -> bool {
    let id = sources::local_source_id(&spec.directory, files)
        .ok()
        .and_then(|source_id| {
            build::Definition {
                source_id,
                executor: plan.executor.clone(),
                base_image: plan.base_image.clone(),
                dockerfile: spec.dockerfile.clone(),
            }
            .offered_id(&spec.project, worker)
            .ok()
        });
    id.is_some_and(|id| {
        client
            .get(&format!("/api/projects/{}/runtimes/{id}", spec.project))
            .is_ok_and(|view| view["status"] == "READY")
    })
}

/// A saved preparation already decided, and the server has what it decided.
pub(super) fn saved_environment(view: &Value, files: usize) -> String {
    let state = if view["runtime"]["status"] == "READY" {
        "reused"
    } else {
        "is being built"
    };
    if view["frozen"]["code_source_id"].is_string() {
        format!("{state}; {files} code files go with the job")
    } else {
        format!("{state}; its {files} files hold the code")
    }
}

pub(super) fn format_upload_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * KIB;
    if (bytes as f64) >= MIB {
        format!("{:.2} MiB", bytes as f64 / MIB)
    } else if (bytes as f64) >= KIB {
        format!("{:.1} KiB", bytes as f64 / KIB)
    } else {
        format!("{bytes} B")
    }
}

pub(super) fn format_archive_publish_progress(
    label: &str,
    source_id: &str,
    files: usize,
    bytes: u64,
    reused: bool,
) -> String {
    let short = &source_id[..source_id.len().min(20)];
    let file_noun = if files == 1 { "file" } else { "files" };
    if reused {
        format!("{label}: reused existing {short} ({files} {file_noun} unchanged, 0 B uploaded)")
    } else {
        let sz = format_upload_bytes(bytes);
        format!("{label}: uploaded new {short} ({files} {file_noun}, {sz} uploaded)")
    }
}

/// Identical bytes have one receipt, so a previous upload is simply reused.
pub(super) fn publish(
    client: &Client,
    spec: &Spec,
    archive: sources::PreparedArchive,
    label: &str,
    what: &str,
    health: &Value,
    progress: &mut dyn FnMut(&str),
) -> Result<String, Error> {
    let files = archive.paths.len();
    let bytes = archive.bytes;
    let receipt = match sources::lookup_archive(client, &spec.project, &archive.sha256, health) {
        Ok(receipt) => {
            if let Some(sid) = receipt["source_id"].as_str() {
                progress(&format_archive_publish_progress(
                    label, sid, files, bytes, true,
                ));
            }
            receipt
        }
        Err(Error::Http(failure)) if failure.status == 404 => {
            progress(what);
            let plan = sources::plan_archive(&spec.project, &archive.sha256, bytes)?;
            let uploaded = sources::upload(client, &plan, archive.file, health)?;
            if let Some(sid) = uploaded["source_id"].as_str() {
                progress(&format_archive_publish_progress(
                    label, sid, files, bytes, false,
                ));
            }
            uploaded
        }
        Err(error) => return Err(error),
    };
    receipt["source_id"]
        .as_str()
        .map(str::to_owned)
        .ok_or(Error::Response)
}

pub(super) fn preparation_progress(project: &str, run: &str) -> String {
    format!(
        "Preparing {project}/{run}. Submission not yet confirmed. If interrupted, check `ml-exp status {project}/{run}` before resubmitting."
    )
}

pub(super) fn preparation_timeout(project: &str, run: &str) -> Error {
    Error::Submit(format!(
        "Timed out waiting for preparation. Submission is unconfirmed. The server may still submit the job. Check `ml-exp status {project}/{run}` before resubmitting."
    ))
}

#[derive(PartialEq, Eq)]
pub(super) enum AutoSubmit {
    Disabled,
    Armed,
    Unknown,
}

pub(super) fn arm_auto_submit(
    client: &Client,
    project: &str,
    preparation_id: &str,
    health: &Value,
) -> AutoSubmit {
    if !crate::session::offers(health, "native-preparation-auto-submit.v1") {
        return AutoSubmit::Disabled;
    }
    let path =
        format!("/api/projects/{project}/experiment-preparations/{preparation_id}/auto-submit");
    let body = json!({"confirmation": format!("AUTO_SUBMIT {preparation_id}")});
    // The server persists the flag before it sends the reply.
    match client.post(&path, &body) {
        Ok(v) if v["abandoned"] == true || v["auto_submit"] == false => AutoSubmit::Disabled,
        Ok(v) if v["auto_submit"] == true => AutoSubmit::Armed,
        _ => AutoSubmit::Unknown,
    }
}

pub(super) enum PreparationResult {
    Ready(String),
    Confirmed(Value),
}

/// A preparation stores the original action, even if the Run has since been retried.
/// Only the current ledger can confirm that action. Never execute it from recovery.
pub(super) fn recover_preparation(
    client: &Client,
    spec: &Spec,
    plan: &Plan,
    health: &Value,
    cause: Error,
) -> Result<PreparationResult, Error> {
    let view = match client.get(&format!(
        "/api/projects/{}/experiment-preparations/{}",
        spec.project, plan.preparation_id
    )) {
        Ok(view) => view,
        Err(error) => {
            let failure = Error::PreparationLookupFailed {
                source: Box::new(cause),
                lookup: Box::new(error),
                run: format!("{}/{}", spec.project, plan.run_id),
            };
            return Err(Error::SubmissionOutcomeUnknown(Box::new(failure)));
        }
    };
    sending::recover_action(client, spec, plan, health, &view, None, cause)
}

pub(super) fn prepared(
    client: &Client,
    spec: &Spec,
    plan: &Plan,
    health: &Value,
    mut auto_submit: AutoSubmit,
    hooks: &mut Hooks<'_>,
) -> Result<PreparationResult, Error> {
    let recover = |error| recover_preparation(client, spec, plan, health, error);
    let id = &plan.preparation_id;
    let confirmation = format!("PREPARE {id}");
    let started = Instant::now();
    let mut lost_replies = 0;
    let mut last = "";
    let mut runtime: Option<String> = None;
    let mut build = BuildView::default();
    let mut builder_idle = false;
    let mut tick = 0;
    let mut first_view = true;
    let mut announced_auto_submit = false;
    loop {
        if tick % ADVANCE_EVERY == 0 {
            let disabled = auto_submit == AutoSubmit::Disabled;
            match preparations::advance(client, &spec.project, id, &confirmation) {
                Ok(view) => {
                    lost_replies = 0;
                    if view["auto_submit"] == true && view["abandoned"] != true {
                        auto_submit = AutoSubmit::Armed;
                    }
                    if first_view && view["runtime"]["image_reused"] == true {
                        (hooks.progress)(
                            "Reused a verified PAI image from an identical build in this workspace.",
                        );
                    }
                    if let Some(submission) = view["submission"]["submission_id"].as_str() {
                        // The automatic worker already owns delivery. Poll its ledger
                        // instead of starting a competing long-running execute request.
                        if auto_submit == AutoSubmit::Armed
                            && view["auto_submit"] == true
                            && view["auto_submitted"] != true
                            && view["submission"]["oss_checkpoint_restore"] == true
                        {
                            (hooks.progress)(
                                "Restoring the verified OSS checkpoint on the Slurm gateway before scheduling",
                            );
                            let recover_checkpoint = |latest: Option<&Value>, cause| {
                                sending::recover_action(
                                    client, spec, plan, health, &view, latest, cause,
                                )
                            };
                            if sending::original_action(spec, plan, &view).is_none() {
                                return Err(Error::SubmissionOutcomeUnknown(Box::new(
                                    Error::Response,
                                )));
                            }
                            let mut latest = None;
                            loop {
                                let current = match show(client, submission, health) {
                                    Ok(current) => current,
                                    Err(error) => {
                                        return recover_checkpoint(latest.as_ref(), error);
                                    }
                                };
                                if current["project"] != spec.project
                                    || current["run_id"] != plan.run_id
                                    || current["attempt_id"] != "attempt-001"
                                {
                                    return recover_checkpoint(latest.as_ref(), Error::Response);
                                }
                                let previous = latest.as_ref().unwrap_or(&view["submission"]);
                                if !sending::ledger_consistent(previous, &current) {
                                    return Err(Error::SubmissionUnconfirmed {
                                        submission: submission.to_owned(),
                                        detail:
                                            "Invalid ledger revision or ledger revision conflict"
                                                .into(),
                                        source: None,
                                    });
                                }
                                if current["status"] == "VERIFIED" {
                                    return Ok(PreparationResult::Confirmed(current));
                                }
                                if !unsent(&current["status"])
                                    || submissions::dispatch_phase(&current).is_some()
                                    || current["next_action"] == "REPREPARE"
                                {
                                    return recover_checkpoint(
                                        Some(&current),
                                        Error::Submit(format!(
                                            "Automatic checkpoint submission has ledger status {}. Check ml-exp status before retrying",
                                            current["status"]
                                        )),
                                    );
                                }
                                if let Ok(reason) = serde_json::from_value::<
                                    ml_exp_core::slurm::delivery::DeliveryFailure,
                                >(
                                    current["delivery_failure"].clone()
                                ) {
                                    let cause = Error::Submit(format!(
                                        "{}: {}. Check ml-exp status before retrying",
                                        reason.code(),
                                        reason.detail()
                                    ));
                                    // The automatic worker can still deliver a transient failure.
                                    if reason.may_pass() {
                                        return recover_checkpoint(Some(&current), cause);
                                    }
                                    return Err(cause);
                                }
                                if started.elapsed() >= hooks.deadline {
                                    return recover_checkpoint(
                                        Some(&current),
                                        Error::Submit(format!(
                                            "Slurm checkpoint delivery still pending for {}/{}. Check ml-exp status before retrying",
                                            spec.project, plan.run_id
                                        )),
                                    );
                                }
                                latest = Some(current);
                                std::thread::sleep(hooks.poll.max(Duration::from_secs(3)));
                            }
                        }
                        return Ok(PreparationResult::Ready(submission.to_owned()));
                    }
                    if std::mem::take(&mut first_view) && may_build_again(&view) {
                        (hooks.progress)("the last build left nothing behind; building again");
                    } else if let Some(reason) = stopped(&view, builder_idle) {
                        return Err(Error::Submit(format!(
                            "{reason}. No training job was submitted"
                        )));
                    }
                    let now = stage(&view);
                    if now != last {
                        (hooks.progress)(now);
                        last = now;
                    }
                    runtime = building(&view).map(str::to_owned);
                    if !announced_auto_submit
                        && runtime.is_some()
                        && auto_submit == AutoSubmit::Armed
                    {
                        announced_auto_submit = true;
                        (hooks.progress)(
                            "server auto-submit armed: job will enter scheduler automatically when image is READY (safe to detach)",
                        );
                    }
                }
                Err(Error::Transport) if disabled && lost_replies < 3 => lost_replies += 1,
                Err(error @ (Error::Transport | Error::Response)) => return recover(error),
                Err(Error::Http(failure))
                    if !disabled
                        && (matches!(failure.status, 429 | 503)
                            || (failure.status == 500
                                && matches!(
                                    failure.error_code.as_str(),
                                    "RUN_CREATION_UNCERTAIN" | "CLOUD_OPERATION_UNCERTAIN"
                                ))) =>
                {
                    return recover(Error::Http(failure));
                }
                Err(error) => return Err(error),
            }
        }
        tick += 1;
        if let Some(runtime) = &runtime {
            if let Some(idle) =
                show_build(client, spec, runtime, health, &mut build, hooks.progress)
            {
                builder_idle = idle;
            }
        }
        if started.elapsed() >= hooks.deadline {
            return recover(preparation_timeout(&spec.project, &plan.run_id));
        }
        std::thread::sleep(hooks.poll);
    }
}

#[test]
fn preparation_progress_and_timeout_keep_the_same_status_lookup() {
    let progress = preparation_progress("demo", "trial-2");
    let Error::Submit(timeout) = preparation_timeout("demo", "trial-2") else {
        panic!("expected a preparation timeout");
    };
    for message in [&progress, &timeout] {
        assert!(message.contains("`ml-exp status demo/trial-2` before resubmitting"));
        assert!(!message.contains("no training job was submitted"));
        assert!(!message.contains("Run this command again"));
    }
    assert!(progress.contains("Submission not yet confirmed"));
    assert!(timeout.contains("server may still submit"));
}
