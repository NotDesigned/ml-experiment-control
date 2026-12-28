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

/// Repeat the same safe continue until a Submission exists. A failure that happens
/// here stops here rather than being retried: continue would start it again. Only what
/// an earlier command left is started over, once, by the next continue.
pub(super) fn arm_auto_submit(
    client: &Client,
    project: &str,
    preparation_id: &str,
    health: &Value,
) -> bool {
    if !crate::session::offers(health, "native-preparation-auto-submit.v1") {
        return false;
    }
    let path =
        format!("/api/projects/{project}/experiment-preparations/{preparation_id}/auto-submit");
    let body = json!({"confirmation": format!("AUTO_SUBMIT {preparation_id}")});
    client
        .post(&path, &body)
        .is_ok_and(|view| view["auto_submit"] == true && view["abandoned"] != true)
}

/// A background worker can finish while continue loses its reply. Only the live
/// ledger proves delivery. Never feed a recovered preparation back into send.
pub(super) fn verified_after_uncertainty(
    error: Error,
    project: &str,
    run: &str,
    preparation: &str,
    read_preparation: impl FnOnce() -> Result<Value, Error>,
    read_submission: impl FnOnce(&str) -> Result<Value, Error>,
) -> Result<(String, Value), Error> {
    if !matches!(&error, Error::Http(f) if f.status == 500 && f.error_code == "RUN_CREATION_UNCERTAIN")
    {
        return Err(error);
    }
    let verified = || {
        let view = read_preparation().ok()?;
        let saved = &view["submission"];
        let id = saved["submission_id"].as_str()?;
        if view["project"] != project
            || view["run_id"] != run
            || view["preparation_id"] != preparation
            || view["status"] != "READY"
            || view["abandoned"] == true
            || view["cancelled"] == true
            || view["attempt_id"] != "attempt-001"
            || saved["project"] != project
            || saved["run_id"] != run
            || saved["attempt_id"] != view["attempt_id"]
        {
            return None;
        }
        let current = read_submission(id).ok()?;
        let revision = saved["execution"]["revision"].as_u64()?;
        let observed = current["execution"]["revision"].as_u64()?;
        if ["submission_id", "project", "run_id", "attempt_id"]
            .iter()
            .any(|key| current[*key] != saved[*key])
            || current["status"] != "VERIFIED"
            || observed < revision
            || (observed == revision && saved["status"] != current["status"])
        {
            return None;
        }
        Some((id.to_owned(), current))
    };
    verified().ok_or(error)
}

#[test]
fn uncertain_creation_requires_a_verified_original_submission() {
    let preparation = "preparation-0123456789abcdef0123456789abcdef";
    let id = "action-0123456789abcdef";
    let saved = json!({
        "submission_id":id, "project":"demo", "run_id":"train",
        "attempt_id":"attempt-001", "status":"PREPARED",
        "execution":{"status":"PREPARED","revision":0}
    });
    let view = json!({
        "project":"demo","run_id":"train","preparation_id":preparation,
        "attempt_id":"attempt-001","status":"READY","submission":saved
    });
    let mut verified = saved.clone();
    verified["status"] = json!("VERIFIED");
    verified["execution"] = json!({"status":"VERIFIED","revision":2});
    let recover = |view: &Value, ledger: Result<Value, Error>| {
        let failure = ml_exp_core::diagnostic::HttpFailure::from_response(
            500,
            Some("RUN_CREATION_UNCERTAIN"),
            None,
            b"{}",
            "",
            0,
        );
        verified_after_uncertainty(
            Error::Http(Box::new(failure)),
            "demo",
            "train",
            preparation,
            || Ok(view.clone()),
            |requested| {
                assert_eq!(requested, id);
                ledger
            },
        )
    };
    assert_eq!(
        recover(&view, Ok(verified.clone())).unwrap(),
        (id.to_owned(), verified.clone())
    );
    let uncertain = |result| {
        assert!(matches!(result, Err(Error::Http(f))
            if f.status == 500 && f.error_code == "RUN_CREATION_UNCERTAIN"));
    };
    uncertain(recover(&view, Err(Error::Transport)));
    uncertain(recover(&view, Ok(saved)));
    for key in ["project", "run_id", "attempt_id", "submission_id"] {
        let mut other = verified.clone();
        other[key] = json!("other");
        uncertain(recover(&view, Ok(other)));
    }
    for key in [
        "project",
        "run_id",
        "attempt_id",
        "preparation_id",
        "status",
    ] {
        let mut other = view.clone();
        other[key] = json!("other");
        uncertain(recover(&other, Ok(verified.clone())));
    }
}

pub(super) fn prepared(
    client: &Client,
    spec: &Spec,
    plan: &Plan,
    health: &Value,
    auto_submit_armed: bool,
    hooks: &mut Hooks<'_>,
) -> Result<String, Error> {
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
            match preparations::advance(client, &spec.project, id, &confirmation) {
                Ok(view) => {
                    lost_replies = 0;
                    if first_view && view["runtime"]["image_reused"] == true {
                        (hooks.progress)(
                            "Reused a verified PAI image from an identical build in this workspace.",
                        );
                    }
                    if let Some(submission) = view["submission"]["submission_id"].as_str() {
                        // The automatic worker already owns delivery. Poll its ledger
                        // instead of starting a competing long-running execute request.
                        if auto_submit_armed
                            && view["auto_submit"] == true
                            && view["auto_submitted"] != true
                            && view["submission"]["oss_checkpoint_restore"] == true
                        {
                            (hooks.progress)(
                                "Restoring the verified OSS checkpoint on the Slurm gateway before scheduling",
                            );
                            loop {
                                let current = show(client, submission, health)?;
                                if current["project"] != spec.project
                                    || current["run_id"] != plan.run_id
                                {
                                    return Err(Error::Response);
                                }
                                if !unsent(&current["status"])
                                    || submissions::dispatch_phase(&current).is_some()
                                    || current["next_action"] == "REPREPARE"
                                {
                                    break;
                                }
                                if let Ok(reason) = serde_json::from_value::<
                                    ml_exp_core::slurm::delivery::DeliveryFailure,
                                >(
                                    current["delivery_failure"].clone()
                                ) {
                                    return Err(Error::Submit(format!(
                                        "{}: {}. Check ml-exp status before retrying",
                                        reason.code(),
                                        reason.detail()
                                    )));
                                }
                                if started.elapsed() >= hooks.deadline {
                                    return Err(Error::Submit(format!(
                                        "Slurm checkpoint delivery still pending for {}/{}. Check ml-exp status before retrying",
                                        spec.project, plan.run_id
                                    )));
                                }
                                std::thread::sleep(hooks.poll.max(Duration::from_secs(3)));
                            }
                        }
                        return Ok(submission.to_owned());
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
                    if auto_submit_armed && !announced_auto_submit && runtime.is_some() {
                        announced_auto_submit = true;
                        (hooks.progress)(
                            "server auto-submit armed: job will enter scheduler automatically when image is READY (safe to detach)",
                        );
                    }
                }
                Err(Error::Transport) if lost_replies < 3 => lost_replies += 1,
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
            return Err(Error::Submit(
                "still preparing, and no training job was submitted. \
                 Run this command again to keep waiting"
                    .into(),
            ));
        }
        std::thread::sleep(hooks.poll);
    }
}
