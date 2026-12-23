//! Runtime requests from the Slurm service.
use super::*;

impl crate::backends::slurm::service::RuntimeBuilder for Service {
    fn checkpoint_upload(
        &self,
        document: &Value,
    ) -> std::result::Result<
        ml_exp_core::slurm::staging::CheckpointSync,
        crate::backends::slurm::service::Error,
    > {
        use crate::backends::slurm::service::Error as E;
        self.objects
            .as_ref()
            .ok_or(E::CheckpointUnavailable)?
            .slurm_checkpoint_upload(document)
            .map_err(|_| E::CheckpointUnavailable)
    }
    fn verify_upload(
        &self,
        document: &Value,
        parts: &[u64],
    ) -> std::result::Result<bool, crate::backends::slurm::service::Error> {
        use crate::backends::slurm::service::Error as E;
        self.objects
            .as_ref()
            .ok_or(E::CheckpointUnavailable)?
            .verify_checkpoint_parts(document, parts)
            .map_err(|_| E::CheckpointUnavailable)
    }
    fn supports_archive_restore(&self) -> bool {
        self.has_artifacts()
    }

    fn archived_checkpoint(
        &self,
        project: &str,
        executor: &str,
        reference: &ml_exp_core::checkpoints::Reference,
    ) -> std::result::Result<
        (Value, ml_exp_core::checkpoints::archive::Receipt),
        crate::backends::slurm::service::Error,
    > {
        use crate::backends::slurm::service::Error as E;
        let (document,scope) = self.restore_reference_with_scope(project, executor, reference)
            .map_err(|e| match e.code.as_str() {
                "CROSS_EXECUTOR_CHECKPOINT_NOT_ARCHIVED" => E::Admission(ml_exp_core::first_submission::native::Error(
                    "cross-executor restore requires a verified OSS archive of the selected checkpoint")),
                _ => E::CheckpointConflict,
            })?;
        if scope.is_none() {
            return Err(E::CheckpointConflict);
        }
        let (context, _) = ml_exp_core::checkpoints::validate_document(
            &document,
            None,
            Some(&reference.checkpoint_id),
        )
        .map_err(|_| E::CheckpointConflict)?;
        crate::checkpoints::Store::open_existing(&self.settings.registry_root)
            .and_then(|store| store.archived(&context, &reference.checkpoint_id))
            .map_err(|_| E::CheckpointConflict)?
            .and_then(|(record, receipt)| {
                receipt.filter(|_| record == document).map(|r| (record, r))
            })
            .ok_or(E::CheckpointUnavailable)
    }

    fn checkpoint_urls(
        &self,
        document: &Value,
        receipt: &ml_exp_core::checkpoints::archive::Receipt,
    ) -> std::result::Result<Vec<String>, crate::backends::slurm::service::Error> {
        self.objects
            .as_ref()
            .ok_or(crate::backends::slurm::service::Error::CheckpointUnavailable)?
            .slurm_checkpoint_urls(document, receipt)
            .map_err(|_| crate::backends::slurm::service::Error::CheckpointUnavailable)
    }

    fn slurm_runtime(
        &self,
        project: &str,
        executor: &str,
        id: &str,
    ) -> std::result::Result<
        ml_exp_core::first_submission::native::Runtime,
        crate::backends::slurm::service::Error,
    > {
        self.materialized_runtime(project, executor, id)
            .map_err(why!(crate::backends::slurm::service::Error::Authority))
    }
    /// Only with a store of every release's worker, which a later Attempt may ask for.
    fn current_worker(&self) -> Option<String> {
        self.builds
            .as_ref()
            .filter(|settings| settings.worker_store.is_some())
            .map(|settings| settings.worker_sha256.clone())
    }
    fn worker_file(
        &self,
        sha256: &str,
    ) -> std::result::Result<(u64, std::fs::File), crate::backends::slurm::service::Error> {
        let content = self.stored_worker(sha256).map_err(why!(
            crate::backends::slurm::service::Error::WorkerUnavailable
        ))?;
        Ok((content.bytes, content.into_file()))
    }
}

impl Service {
    pub(super) fn materialized_runtime(
        &self,
        project: &str,
        executor: &str,
        id: &str,
    ) -> cloud::Result<ml_exp_core::first_submission::native::Runtime> {
        let record = self.build_record(project, id)?;
        if record.definition.executor != executor {
            return Err(cloud::Error::evidence());
        }
        record.slurm_runtime.ok_or_else(cloud::Error::evidence)
    }
    pub fn materialize_runtime(
        &self,
        project: &str,
        id: &str,
        build: bool,
    ) -> cloud::Result<Value> {
        let record = self.build_record(project, id)?;
        if record.slurm_runtime.is_some() {
            return Ok(self.build_view(&record));
        }
        let settings = self
            .builds
            .as_ref()
            .and_then(|s| s.slurm.get(&record.definition.executor))
            .ok_or_else(cloud::Error::configuration)?;
        let mut ssh = settings.connection()?;
        let request = ml_exp_core::cloud::materialize::Request {
            operation: if build { "build" } else { "get" }.into(),
            executor: record.definition.executor.clone(),
            runtime: record.runtime.clone().ok_or_else(cloud::Error::evidence)?,
        };
        request
            .validate()
            .map_err(why!(cloud::Error::configuration()))?;
        if !build {
            ssh.budget.timeout = Duration::from_secs(90);
        }
        let mut argv = ssh.argv();
        let at = argv
            .iter()
            .position(|s| s == "slurm-helper")
            .ok_or_else(cloud::Error::configuration)?;
        argv[at] = "image-materialize".into();
        argv.remove(at + 1);
        let environment = ssh.environment();
        let bytes = encode(&request)?;
        let result = ml_exp_io::process::execute(ml_exp_io::process::Request {
            argv: &argv,
            cwd: &ssh.local_cwd,
            environment: ml_exp_io::process::Environment::Replace(&environment),
            stdin: ml_exp_io::process::Input::Bytes(&bytes),
            stdout: ml_exp_io::process::Capture::Memory { limit: 65536 },
            stderr: ml_exp_io::process::Capture::Memory { limit: 65536 },
            deadline: std::time::Instant::now() + ssh.budget.timeout,
            termination_grace: ssh.budget.termination_grace,
            drain_grace: ssh.budget.drain_grace,
            cancelled: &AtomicBool::new(false),
        })
        .map_err(io)?;
        if result.exit_code != Some(0)
            || result.timed_out
            || result.cancelled
            || result.failure.is_some()
            || !result.stdin_complete
            || !result.stdout.complete
            || result.stdout.truncated
        {
            let raw_stderr = String::from_utf8_lossy(&result.stderr.bytes);
            let redacted_stderr = experiment_redact::redact_line(raw_stderr.trim());
            let stderr_tail: String = if redacted_stderr.chars().count() > 400 {
                redacted_stderr
                    .chars()
                    .rev()
                    .take(400)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect()
            } else {
                redacted_stderr.clone()
            };
            if !build && redacted_stderr.contains("OCI_TO_SIF_IN_PROGRESS") {
                let _lock = self.lock("builds.materialize_runtime#in_progress")?;
                let mut current = self.build_record(project, id)?;
                if current.slurm_runtime.is_none() {
                    let existing_started = current
                        .diagnostic
                        .as_ref()
                        .and_then(|d| d.get("started_at"))
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .unwrap_or_else(now_rfc3339);
                    current.diagnostic = Some(json!({
                        "code": "OCI_TO_SIF_EXECUTING",
                        "phase": "OCI_TO_SIF",
                        "started_at": existing_started,
                        "retry_safe": false,
                        "scheduler_submitted": false,
                    }));
                    self.slots
                        .replace_regular(OsStr::new(&name(id)?), &encode(&current)?)
                        .map_err(io)?;
                    let mut view = self.build_view(&current);
                    view["status"] = json!("EXECUTING");
                    return Ok(view);
                }
                return Ok(self.build_view(&current));
            }
            let _lock = self.lock("builds.materialize_runtime#1")?;
            let mut current = self.build_record(project, id)?;
            if current.slurm_runtime.is_none() {
                let mut diag = json!({
                    "code": "OCI_TO_SIF_UNCONFIRMED",
                    "phase": "OCI_TO_SIF",
                    "scheduler_submitted": false,
                    "process": result.diagnostic(),
                });
                if !stderr_tail.is_empty() {
                    diag["stderr"] = json!(stderr_tail);
                }
                current.diagnostic = Some(diag);
                self.slots
                    .replace_regular(OsStr::new(&name(id)?), &encode(&current)?)
                    .map_err(io)?;
            }
            return Err(cloud::Error {
                code: "OCI_TO_SIF_UNCONFIRMED".into(),
                http_status: Some(503),
                uncertain: false,
            });
        }
        let value = Value::Object(
            ml_exp_core::json::mapping(&result.stdout.bytes)
                .map_err(why!(cloud::Error::evidence()))?,
        );
        let runtime: ml_exp_core::first_submission::native::Runtime =
            serde_json::from_value(value["runtime"].clone())
                .map_err(why!(cloud::Error::evidence()))?;
        let expected = record.runtime.as_ref().ok_or_else(cloud::Error::evidence)?;
        if runtime.runtime_id != id
            || runtime.source_id != expected.source_id
            || runtime.oci_image != expected.image
            || runtime.image_id
                != expected
                    .image
                    .rsplit_once('@')
                    .ok_or_else(cloud::Error::evidence)?
                    .1
            || !helper::valid_digest(&runtime.sif_sha256)
            || !ml_exp_core::slurm::absolute_path(&runtime.sif_path)
            || runtime.worker.program != expected.worker_path
        {
            return Err(cloud::Error::evidence());
        }
        let _lock = self.lock("builds.materialize_runtime#2")?;
        let mut current = self.build_record(project, id)?;
        if current
            .slurm_runtime
            .as_ref()
            .is_some_and(|r| *r != runtime)
        {
            return Err(cloud::Error::evidence());
        }
        current.slurm_runtime = Some(runtime);
        current.diagnostic = None;
        self.slots
            .replace_regular(OsStr::new(&name(id)?), &encode(&current)?)
            .map_err(io)?;
        Ok(self.build_view(&current))
    }
}

pub(super) fn now_rfc3339() -> String {
    time::OffsetDateTime::now_utc()
        .format(&time::format_description::well_known::Rfc3339)
        .unwrap_or_default()
}
