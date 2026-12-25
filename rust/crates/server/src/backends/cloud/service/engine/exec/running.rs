//! Start, poll and stop a diagnostic command.
use super::*;

/// A job without a GPU runs in the pool of the collector.
fn exec_adapter(backend: &Backend, gpus: u32) -> &Adapter<Shared> {
    match &backend.collector {
        Some(collector) if gpus == 0 => collector,
        _ => &backend.adapter,
    }
}

/// The Attempt that `attach-eval` names for this Run, because its scores go there.
fn evaluated_attempt<'a>(env: &'a BTreeMap<String, String>, run: &str) -> Option<&'a str> {
    let evaluated = env.contains_key("ML_EXP_ATTACH_EVAL_ARGV_JSON")
        && env
            .get("ML_EXP_ATTACH_EVAL_RUN")
            .is_some_and(|id| id == run);
    let attempt = env.get("ML_EXP_ATTACH_EVAL_ATTEMPT")?;
    evaluated.then_some(attempt.as_str())
}

impl Service {
    /// This Attempt, which must exist and still have its `state/`. The current one is not
    /// checked, as in every other exec.
    fn existing_state(&self, project: &str, run: &str, attempt: &str) -> cloud::Result<String> {
        if attempt != self.current_attempt(project, run)? {
            let prepared = self
                .saved_attempt(project, run, attempt)?
                .ok_or_else(missing)?;
            if matches!(
                self.purge_summary(&prepared)?["status"].as_str(),
                Some("PURGING" | "PURGED")
            ) {
                return Err(cloud::Error {
                    code: "STATE_SOURCE_PURGED".into(),
                    http_status: Some(422),
                    uncertain: false,
                });
            }
        }
        Ok(attempt.into())
    }

    /// Submit a 0-GPU read-only CPFS ephemeral diagnostic job on PAI without touching
    /// the main Run registry.
    pub fn start_ephemeral_exec(
        &self,
        mut req: EphemeralExecRequest,
        now: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<Value> {
        if !self.enabled {
            return Err(cloud::Error::configuration());
        }
        let backend = self.backend(&req.executor)?;
        if req.command.is_empty() && req.script.is_none() {
            return Err(cloud::Error::configuration());
        }
        if req
            .script
            .as_ref()
            .is_some_and(|s| s.len() > MAX_SCRIPT_BYTES)
        {
            return Err(cloud::Error::configuration());
        }
        if req.mount_runs.len() > 16 || req.shared_data.len() > 32 {
            return Err(cloud::Error::configuration());
        }
        let shared = self.shared_inputs(&req.executor, &req.shared_data)?;
        self.confirm_mounts(&shared)?;
        if !shared.paths.is_empty() {
            // The same variables as in a Run.
            ml_exp_core::environment::inject_shared_dataset_env(&mut req.env, &shared.paths)
                .map_err(why!(cloud::Error::configuration()))?;
            let paths = ml_exp_core::datasets::merged_paths_json(&[], &shared.paths)
                .map_err(why!(cloud::Error::configuration()))?;
            req.env.insert("DATASETS_JSON".into(), paths);
        }

        let mut mounted_runs = BTreeMap::new();
        let mut env_aliases = BTreeMap::new();
        let mut mounted_targets = Vec::new();
        let mut inferred_project = req.project.clone();

        for (raw_alias, run_ref) in &req.mount_runs {
            let (proj, run_id) = match run_ref.split_once('/') {
                Some((p, r)) => (p.to_owned(), r.to_owned()),
                None => (
                    req.project
                        .clone()
                        .ok_or_else(cloud::Error::configuration)?,
                    run_ref.clone(),
                ),
            };
            ml_exp_core::identity::validate_id(&proj)
                .map_err(why!(cloud::Error::configuration()))?;
            ml_exp_core::identity::validate_id(&run_id)
                .map_err(why!(cloud::Error::configuration()))?;
            if inferred_project.is_none() {
                inferred_project = Some(proj.clone());
            }
            let attempt_id = match evaluated_attempt(&req.env, &run_id) {
                Some(attempt) => self.existing_state(&proj, &run_id, attempt)?,
                None => self.current_attempt(&proj, &run_id)?,
            };
            let state_path = format!(
                "{}/{proj}/{run_id}/{attempt_id}/state",
                backend.definition.run_root.trim_end_matches('/')
            );
            let alias = if raw_alias.trim().is_empty() {
                run_id.clone()
            } else {
                raw_alias.trim().to_owned()
            };
            env_aliases.insert(alias.clone(), sanitize_env_alias(&alias));
            mounted_runs.insert(alias, state_path);
            mounted_targets.push((proj, run_id, attempt_id));
        }

        let project = inferred_project.unwrap_or_else(|| "ephemeral".to_owned());
        ml_exp_core::identity::validate_id(&project)
            .map_err(why!(cloud::Error::configuration()))?;

        let (_, nonce) =
            projects::transition_context().map_err(why!(cloud::Error::configuration()))?;
        let exec_id = canonical::digest(&json!(["ephemeral-exec.v1", now, nonce, req.executor]))
            .map_err(why!(cloud::Error::evidence()))?[..32]
            .to_owned();

        let code_grant = if let Some(ref code_src) = req.code_source_id {
            ml_exp_core::sources::validate_source_id(code_src)
                .map_err(why!(cloud::Error::configuration()))?;
            self.sources
                .code_manifest(&project, code_src)
                .map_err(why!(cloud::Error {
                    code: "SOURCE_NOT_FOUND".into(),
                    http_status: Some(404),
                    uncertain: false,
                }))?;
            let ch = self
                .exchange
                .as_ref()
                .ok_or_else(cloud::Error::configuration)?
                .exec_code_channel(&self.workspace, &project, &exec_id, code_src)?;
            Some((code_src.clone(), ch.url, ch.token))
        } else {
            None
        };

        if backend.adapter.profile.is_agent() {
            let Some(version) = self.agent_broker.online_version(&req.executor) else {
                return Err(cloud::Error {
                    code: "AGENT_OFFLINE".into(),
                    http_status: Some(503),
                    uncertain: false,
                });
            };
            let needed = if code_grant.is_some() {
                agent::EXEC_WITH_CODE
            } else {
                agent::EXEC
            };
            if version < needed {
                return Err(cloud::Error {
                    code: "AGENT_UPGRADE_REQUIRED".into(),
                    http_status: Some(409),
                    uncertain: false,
                });
            }
            let max_agent_gpus = backend.adapter.profile.max_gpus();
            if req.gpus > max_agent_gpus {
                return Err(cloud::Error::configuration());
            }
            self.agent_broker.enqueue_exec(
                exec_id.clone(),
                req.executor.clone(),
                "host".to_owned(),
                req.gpus,
                req.cpus.clamp(1, 32),
                req.memory_gb.clamp(1, 256),
                req.max_time_seconds.clamp(30, 14_400),
                req.command,
                req.script,
                mounted_runs.clone(),
                req.env,
                code_grant,
            )?;
            return Ok(json!({
                "exec_id": exec_id,
                "executor": req.executor,
                "kind": "agent",
                "state": "QUEUED",
                "gpus": req.gpus,
                "job_id": Value::Null,
                "code_source_id": req.code_source_id,
                "mounted_runs": mounted_runs,
                "shared_datasets": shared.paths,
                "logs": [],
                "exit_code": Value::Null,
            }));
        }

        let image =
            self.resolve_exec_image(&req.executor, req.image.as_deref(), &mounted_targets)?;

        let mut cfg_obj = json!({
            "exec_id": exec_id,
            "mounted_runs": mounted_runs,
            "env_aliases": env_aliases,
            "env": req.env,
            "command": req.command,
            "script": req.script,
        });
        if let Some(ref ex) = self.exchange {
            if let Ok(out_ch) = ex.exec_output_channel(&self.workspace, &project, &exec_id) {
                cfg_obj["output_url"] = json!(out_ch.url);
                cfg_obj["output_token"] = json!(out_ch.token);
            }
        }
        if let Some((ref src_id, ref code_url, ref code_tok)) = code_grant {
            cfg_obj["code_source_id"] = json!(src_id);
            cfg_obj["code_url"] = json!(code_url);
            cfg_obj["code_token"] = json!(code_tok);
            cfg_obj["code_cache_dir"] = json!(format!(
                "{}/.code-cache/{src_id}",
                backend.definition.run_root.trim_end_matches('/')
            ));
        }
        let cfg_json = exec_config_argument(cfg_obj)?;

        let adapter = exec_adapter(&backend, req.gpus);
        if req.gpus > adapter.profile.max_gpus() {
            return Err(cloud::Error::configuration());
        }
        let allocation = if req.gpus > 0 {
            match req
                .allocation
                .as_deref()
                .and_then(Allocation::parse_flexible)
            {
                Some(Allocation::AllowIdle) => Allocation::AllowIdle,
                Some(Allocation::IdleOnly) => Allocation::IdleOnly,
                _ => Allocation::Guaranteed,
            }
        } else {
            Allocation::Guaranteed
        };

        let job = Job {
            project: project.clone(),
            run_id: format!("exec-{exec_id}"),
            attempt_id: "attempt-001".into(),
            submission_token: exec_id.clone(),
            source_id: format!("source.{}", "0".repeat(64)),
            image: image.clone(),
            command: pai_exec_command(cfg_json)?,
            gpus: req.gpus,
            cpus: req.cpus.clamp(1, adapter.profile.max_cpus().min(64)),
            memory_gb: req
                .memory_gb
                .clamp(1, adapter.profile.max_memory_gb().min(512)),
            max_time_seconds: req.max_time_seconds.clamp(30, 14_400),
            priority: 5,
            read_only_storage: true,
            oss_mounts: shared.mounts,
        };
        job.validate()
            .map_err(why!(cloud::Error::configuration()))?;

        let saved = SavedExec {
            exec_id: exec_id.clone(),
            executor: req.executor.clone(),
            project: project.clone(),
            created_at: now.to_owned(),
            job: job.clone(),
            mounted_runs: mounted_runs.clone(),
            code_source_id: req.code_source_id.clone(),
            allocation: (req.gpus > 0).then_some(allocation),
        };
        let slot_name = exec_slot_name(&exec_id)?;
        self.slots
            .replace_regular(OsStr::new(&slot_name), &encode(&saved)?)
            .map_err(io)?;

        let status =
            self.submit_once_or_reconcile(adapter, &job, allocation, &|| Ok(()), cancelled)?;
        let state = status["observation"]["state"]
            .as_str()
            .unwrap_or("QUEUED")
            .to_owned();
        let job_id = status["handle"]["job_id"].as_str().map(str::to_owned);

        Ok(json!({
            "exec_id": exec_id,
            "executor": req.executor,
            "kind": "pai-dlc",
            "state": state,
            "job_id": job_id,
            "image": image,
            "mounted_runs": mounted_runs,
            "shared_datasets": shared.paths,
            "logs": [],
            "exit_code": Value::Null,
        }))
    }

    fn saved_exec(&self, exec_id: &str) -> cloud::Result<(SavedExec, Arc<Backend>)> {
        let slot_name = exec_slot_name(exec_id)?;
        if !self
            .slots
            .entry_exists(OsStr::new(&slot_name))
            .map_err(io)?
        {
            return Err(cloud::Error {
                code: "EXEC_NOT_FOUND".into(),
                http_status: Some(404),
                uncertain: false,
            });
        }
        let saved: SavedExec = serde_json::from_value(read(&self.slots, &slot_name)?)
            .map_err(why!(cloud::Error::evidence()))?;
        let backend = self.backend(&saved.executor)?;
        Ok((saved, backend))
    }

    /// Stop a PAI exec job that nobody waits for any more. One that has ended stays as it is.
    pub fn cancel_ephemeral_exec(
        &self,
        exec_id: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<Value> {
        if self.agent_broker.get_exec(exec_id, 100).is_some() {
            return Err(cloud::Error {
                code: "EXEC_CANCEL_UNSUPPORTED".into(),
                http_status: Some(422),
                uncertain: false,
            });
        }
        let (saved, backend) = self.saved_exec(exec_id)?;
        let adapter = exec_adapter(&backend, saved.job.gpus);
        let allocation = saved.allocation.unwrap_or(Allocation::Guaranteed);
        // The reply that named the job may have been lost.
        self.sync_outbox
            .reconcile(adapter, &saved.job, allocation, &|| Ok(()), cancelled)?;
        let status =
            self.sync_outbox
                .stop(adapter, &saved.job, allocation, &|| Ok(()), cancelled)?;
        Ok(json!({
            "exec_id": saved.exec_id,
            "executor": saved.executor,
            "state": status["observation"]["state"],
            "job_id": status["handle"]["job_id"],
            "diagnostic": status["diagnostic"],
        }))
    }

    /// Poll status + live pod stdout/stderr logs for an ephemeral 0-GPU PAI exec job.
    pub fn poll_ephemeral_exec(
        &self,
        exec_id: &str,
        max_lines: u32,
        cancelled: &AtomicBool,
    ) -> cloud::Result<Value> {
        if let Some(view) = self.agent_broker.get_exec(exec_id, max_lines) {
            return Ok(view);
        }
        let (saved, backend) = self.saved_exec(exec_id)?;
        let adapter = exec_adapter(&backend, saved.job.gpus);
        let allocation = saved.allocation.unwrap_or(Allocation::Guaranteed);
        let status =
            self.sync_outbox
                .reconcile(adapter, &saved.job, allocation, &|| Ok(()), cancelled)?;
        let state = status["observation"]["state"]
            .as_str()
            .unwrap_or("QUEUED")
            .to_owned();
        let job_id = status["handle"]["job_id"].as_str().map(str::to_owned);

        let out_slot = exec_output_slot_name(exec_id)?;
        let pushed: Option<SavedExecOutput> = self
            .slots
            .entry_exists(OsStr::new(&out_slot))
            .ok()
            .filter(|&ok| ok)
            .and_then(|_| read(&self.slots, &out_slot).ok())
            .and_then(|v| serde_json::from_value(v).ok());

        let (mut logs, mut exit_code) = match pushed {
            Some(ref p) if !p.lines.is_empty() || p.finished => {
                let cap = (max_lines.clamp(100, 4000)) as usize;
                let start_idx = p.lines.len().saturating_sub(cap);
                (p.lines[start_idx..].to_vec(), p.exit_code)
            }
            _ => (Vec::new(), None),
        };

        if logs.is_empty() && exit_code.is_none() {
            if let Ok(handle) = serde_json::from_value::<crate::backends::cloud::adapter::Handle>(
                status["handle"].clone(),
            ) {
                if let Ok(diag) = adapter.pai_exec_diagnostics(
                    &saved.job,
                    &handle,
                    max_lines.clamp(100, 4000),
                    cancelled,
                ) {
                    let (d_logs, d_exit) = extract_exec_logs_and_exit(&diag);
                    logs = d_logs;
                    exit_code = d_exit;
                    // A job that failed before its command wrote anything, for example on a
                    // mount, is explained only by the provider.
                    if logs.is_empty() && exit_code.is_none() && state == "FAILED" {
                        logs = provider_reason(&diag);
                    }
                }
            }
        }

        if exit_code.is_none() {
            exit_code = match state.as_str() {
                "SUCCEEDED" => Some(0),
                "FAILED" | "CANCELLED" | "PREEMPTED" => Some(1),
                _ => None,
            };
        }

        Ok(json!({
            "exec_id": saved.exec_id,
            "executor": saved.executor,
            "kind": "pai-dlc",
            "state": state,
            "job_id": job_id,
            "mounted_runs": saved.mounted_runs,
            "logs": logs,
            "exit_code": exit_code,
        }))
    }
}
