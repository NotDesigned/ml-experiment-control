//! Data sync jobs and the image of a diagnostic.
use super::*;
use std::time::Instant;

/// How long a stopped upload may take to end.
const SYNC_STOP_WAIT: Duration = Duration::from_secs(60);
const SYNC_POLL: Duration = Duration::from_secs(5);

/// Ask again while another provider call holds the effects journal.
fn when_free<T>(
    deadline: Instant,
    pause: Duration,
    mut ask: impl FnMut() -> cloud::Result<T>,
) -> cloud::Result<T> {
    loop {
        match ask() {
            Err(error) if error.code == "CLOUD_EFFECT_BUSY" && Instant::now() < deadline => {
                std::thread::sleep(pause);
            }
            answered => return answered,
        }
    }
}

/// Its names follow from the sync, so a later process finds the same job.
fn sync_job(
    sync_id: &str,
    stage_tag: &str,
    image: String,
    command: Vec<String>,
    read_only_storage: bool,
) -> cloud::Result<Job> {
    let token = canonical::digest(&json!(["data-sync-job.v1", sync_id, stage_tag]))
        .map_err(why!(cloud::Error::evidence()))?[..32]
        .to_owned();
    let job = Job {
        project: "ephemeral".into(),
        run_id: format!("datasync-{stage_tag}-{}", &token[..20]),
        attempt_id: "attempt-001".into(),
        submission_token: token,
        source_id: format!("source.{}", "0".repeat(64)),
        image,
        command,
        gpus: 0,
        cpus: 4,
        memory_gb: 8,
        max_time_seconds: 7200,
        priority: 5,
        read_only_storage,
        oss_mounts: BTreeMap::new(),
    };
    job.validate()
        .map_err(why!(cloud::Error::configuration()))?;
    Ok(job)
}

/// The last line of a failed job, or what the provider says about one that wrote none.
/// A line with an address is left out, because the addresses given to a job are signed.
pub(super) fn last_words(diag: &Value) -> String {
    let plain = |line: &&String| !line.trim().is_empty() && !line.contains("://");
    let (logs, _) = extract_exec_logs_and_exit(diag);
    let said = match logs.iter().rfind(plain) {
        Some(line) => line.trim().to_owned(),
        None => {
            let reason = provider_reason(diag);
            reason
                .iter()
                .filter(plain)
                .cloned()
                .collect::<Vec<_>>()
                .join("; ")
        }
    };
    if said.is_empty() {
        return said;
    }
    format!(": {}", said.chars().take(400).collect::<String>())
}

impl Service {
    /// How long a sync waits for one of its jobs, the time in the queue included.
    pub(crate) const SYNC_JOB_WAIT: Duration = Duration::from_secs(7200);

    pub(crate) fn slots_dir(&self) -> &Directory {
        &self.slots
    }

    pub(in super::super) fn saved_exec_code_source(&self, exec_id: &str) -> Option<String> {
        let slot_name = exec_slot_name(exec_id).ok()?;
        let val = read(&self.slots, &slot_name).ok()?;
        let saved: SavedExec = serde_json::from_value(val).ok()?;
        saved.code_source_id
    }

    /// Use the same adapter as run_data_sync_job. Only non-PAI jobs skip the CPFS check.
    pub(crate) fn data_sync_mounts(&self, executor: &str) -> cloud::Result<Option<Vec<Value>>> {
        let backend = self.backend(executor)?;
        let adapter = backend.collector.as_ref().unwrap_or(&backend.adapter);
        Ok(adapter.profile.try_pai().map(|profile| {
            profile
                .storage
                .as_ref()
                // Match Profile::create_request for the download job (read_only_storage = false).
                .map(|storage| storage.mounts("RW"))
                .unwrap_or_default()
        }))
    }

    /// Submit a 0-GPU PAI DLC job (RO or RW CPFS) for data sync staging/download, and wait
    /// for it. Returns the job, its state, and why it failed as far as anyone says.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_data_sync_job(
        &self,
        executor: &str,
        sync_id: &str,
        stage_tag: &str,
        read_only_storage: bool,
        python_script: &str,
        config_json: &str,
        limit: Duration,
        cancelled: &AtomicBool,
    ) -> cloud::Result<(String, String, String)> {
        let backend = self.backend(executor)?;
        let image = self.resolve_exec_image(executor, None, &[])?;
        let command = ["python3", "-u", "-c", python_script, config_json];
        let job = sync_job(
            sync_id,
            stage_tag,
            image,
            Vec::from(command.map(str::to_owned)),
            read_only_storage,
        )?;
        let adapter = backend.collector.as_ref().unwrap_or(&backend.adapter);
        let status = self.submit_once_or_reconcile(
            adapter,
            &job,
            Allocation::Guaranteed,
            &|| Ok(()),
            cancelled,
        )?;
        let waited = self.await_sync_job(adapter, &job, status, limit, cancelled);
        let ended = waited.as_ref().is_ok_and(has_ended);
        // An upload that goes on would write to a staging copy that was already deleted. A
        // download fails without that copy, and then removes its own partial files.
        let stopped = !ended
            && stage_tag == "up"
            && self
                .stop_sync_job(adapter, &job)
                .is_ok_and(|status| has_ended(&status));
        let status = waited?;
        let job_id = status["handle"]["job_id"].as_str().unwrap_or("").to_owned();
        let state = status["observation"]["state"]
            .as_str()
            .unwrap_or("QUEUED")
            .to_owned();
        if !ended {
            let minutes = limit.as_secs() / 60;
            let end = if stopped { ", so it was stopped" } else { "" };
            let said = format!(" {minutes} minutes after it was submitted{end}");
            return Ok((job_id, state, said));
        }
        let handle = serde_json::from_value(status["handle"].clone()).ok();
        let said = handle
            .filter(|_| state == "FAILED")
            .and_then(|handle| {
                adapter
                    .pai_exec_diagnostics(&job, &handle, 100, cancelled)
                    .ok()
            })
            .map(|diag| last_words(&diag))
            .unwrap_or_default();
        Ok((job_id, state, said))
    }

    /// The last observation of the job: its end, or what was known at the limit.
    fn await_sync_job(
        &self,
        adapter: &Adapter<Shared>,
        job: &Job,
        mut status: Value,
        limit: Duration,
        cancelled: &AtomicBool,
    ) -> cloud::Result<Value> {
        let deadline = Instant::now() + limit;
        while !has_ended(&status) && Instant::now() < deadline {
            if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(cloud::Error::configuration());
            }
            std::thread::sleep(SYNC_POLL);
            status = when_free(deadline, SYNC_POLL, || {
                self.sync_outbox.reconcile(
                    adapter,
                    job,
                    Allocation::Guaranteed,
                    &|| Ok(()),
                    cancelled,
                )
            })?;
        }
        Ok(status)
    }

    fn stop_sync_job(&self, adapter: &Adapter<Shared>, job: &Job) -> cloud::Result<Value> {
        let never = AtomicBool::new(false);
        let guard = || -> cloud::Result<()> { Ok(()) };
        let allocation = Allocation::Guaranteed;
        let deadline = Instant::now() + SYNC_STOP_WAIT;
        // The reply that named the job may have been lost.
        let status = when_free(deadline, SYNC_POLL, || {
            self.sync_outbox
                .reconcile(adapter, job, allocation, &guard, &never)
        })?;
        if has_ended(&status) {
            return Ok(status);
        }
        let status = when_free(deadline, SYNC_POLL, || {
            self.sync_outbox
                .stop(adapter, job, allocation, &guard, &never)
        })?;
        self.await_sync_job(adapter, job, status, SYNC_STOP_WAIT, &never)
    }

    /// Stop the upload of a sync that nobody drives any more, if it had a job.
    pub(crate) fn stop_data_sync_upload(&self, executor: &str, sync_id: &str) -> cloud::Result<()> {
        let backend = self.backend(executor)?;
        let adapter = backend.collector.as_ref().unwrap_or(&backend.adapter);
        // The journal finds a job by its names, and returns it as it was submitted.
        let image = format!("any/image@sha256:{}", "0".repeat(64));
        let named = sync_job(sync_id, "up", image, vec!["python3".into()], true)?;
        if let Some(job) = self.sync_outbox.recorded_job(&named)? {
            self.stop_sync_job(adapter, &job)?;
        }
        Ok(())
    }

    /// Pick a pinned `@sha256:...` container image for an ephemeral 0-GPU job on `executor`:
    /// explicit override -> first mounted run's prepared slot -> most recent prepared slot on executor.
    pub(super) fn resolve_exec_image(
        &self,
        executor: &str,
        explicit: Option<&str>,
        mounted_targets: &[(String, String, String)],
    ) -> cloud::Result<String> {
        if let Some(img) = explicit.filter(|s| !s.trim().is_empty()) {
            return Ok(img.trim().to_owned());
        }
        let pinned = |saved: &Value| {
            let image = saved["execution"]["job"]["image"].as_str()?;
            image.contains("@sha256:").then(|| image.to_owned())
        };
        // Check mounted runs' slots first (highest chance of matching torch/safetensors/etc.)
        for (project, run, attempt) in mounted_targets {
            let saved = Self::attempt_slot(project, run, attempt)
                .and_then(|slot| read(&self.slots, &slot))
                .ok()
                // An agent's image is only a name. No provider can pull it.
                .filter(|v| {
                    v["execution"]["backend_id"]
                        .as_str()
                        .and_then(|id| self.try_backend(id))
                        .is_some_and(|bk| !bk.adapter.profile.is_agent())
                });
            if let Some(image) = saved.as_ref().and_then(pinned) {
                return Ok(image);
            }
        }
        // Fallback: most recently modified prepared slot on this executor, however many
        // Runs of other executors are newer.
        let slots_dir = self.slots.path();
        let mut recent: Vec<(std::time::SystemTime, String)> = self
            .slots
            .entry_names()
            .map_err(io)?
            .into_iter()
            .filter_map(|os| {
                let name = os.to_str()?.to_owned();
                if !super::super::super::observer::preparation_slot(&name) {
                    return None;
                }
                let mtime = std::fs::metadata(slots_dir.join(&name))
                    .ok()?
                    .modified()
                    .ok()?;
                Some((mtime, name))
            })
            .collect();
        recent.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, name) in recent {
            if let Ok(v) = read(&self.slots, &name) {
                if v["execution"]["backend_id"].as_str() == Some(executor) {
                    if let Some(image) = pinned(&v) {
                        return Ok(image);
                    }
                }
            }
        }
        Err(cloud::Error {
            code: "EXEC_IMAGE_REQUIRED".into(),
            http_status: Some(422),
            uncertain: false,
        })
    }
}

#[cfg(test)]
mod tests;
