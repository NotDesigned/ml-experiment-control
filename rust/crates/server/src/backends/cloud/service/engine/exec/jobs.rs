//! Data sync jobs and the image of a diagnostic.
use super::*;

impl Service {
    pub(crate) fn slots_dir(&self) -> &Directory {
        &self.slots
    }

    pub(in super::super) fn saved_exec_code_source(&self, exec_id: &str) -> Option<String> {
        let slot_name = exec_slot_name(exec_id).ok()?;
        let val = read(&self.slots, &slot_name).ok()?;
        let saved: SavedExec = serde_json::from_value(val).ok()?;
        saved.code_source_id
    }

    /// Submit a 0-GPU PAI DLC job (RO or RW CPFS) for data sync staging/download.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_data_sync_job(
        &self,
        executor: &str,
        sync_id: &str,
        stage_tag: &str,
        read_only_storage: bool,
        python_script: &str,
        config_json: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<(String, String)> {
        let backend = self.backend(executor)?;
        let image = self.resolve_exec_image(executor, None, &[])?;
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
            command: vec![
                "python3".into(),
                "-u".into(),
                "-c".into(),
                python_script.into(),
                config_json.into(),
            ],
            gpus: 0,
            cpus: 4,
            memory_gb: 8,
            max_time_seconds: 7200,
            priority: 5,
            read_only_storage,
        };
        job.validate()
            .map_err(why!(cloud::Error::configuration()))?;
        let adapter = backend.collector.as_ref().unwrap_or(&backend.adapter);
        let status = self.submit_once_or_reconcile(
            adapter,
            &job,
            Allocation::Guaranteed,
            &|| Ok(()),
            cancelled,
        )?;
        let job_id = status["handle"]["job_id"].as_str().unwrap_or("").to_owned();
        let mut state = status["observation"]["state"]
            .as_str()
            .unwrap_or("QUEUED")
            .to_owned();
        let deadline = std::time::Instant::now() + Duration::from_secs(7200);
        while !matches!(
            state.as_str(),
            "SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT"
        ) && std::time::Instant::now() < deadline
        {
            if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(cloud::Error::configuration());
            }
            std::thread::sleep(Duration::from_secs(5));
            let s = self.sync_outbox.reconcile(
                adapter,
                &job,
                Allocation::Guaranteed,
                &|| Ok(()),
                cancelled,
            )?;
            state = s["observation"]["state"]
                .as_str()
                .unwrap_or("QUEUED")
                .to_owned();
        }
        Ok((job_id, state))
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
        // Fallback: most recently modified prepared slot on this executor.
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
        for (_, name) in recent.into_iter().take(32) {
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
