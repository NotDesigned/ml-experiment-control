//! Diagnostic commands and job reports.
use super::*;

impl AgentBroker {
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_exec(
        &self,
        exec_id: String,
        executor: String,
        runtime_name: String,
        gpus: u32,
        cpus: u32,
        memory_gb: u32,
        max_time_seconds: u64,
        command: Vec<String>,
        script: Option<String>,
        mounted_runs: BTreeMap<String, String>,
        env: BTreeMap<String, String>,
        code_grant: Option<(String, String, String)>,
    ) -> cloud::Result<()> {
        let (now_unix, _) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        // Prune oldest terminal execs to stay strictly bounded in memory.
        let terminal_count = guard.execs.values().filter(|e| e.is_terminal()).count();
        if terminal_count >= MAX_RETAINED_AGENT_EXECS {
            let mut old: Vec<(i64, String)> = guard
                .execs
                .values()
                .filter(|e| e.is_terminal())
                .map(|e| (e.updated_unix, e.exec_id.clone()))
                .collect();
            old.sort_by_key(|(ts, _)| *ts);
            let drop_n = terminal_count.saturating_sub(MAX_RETAINED_AGENT_EXECS - 1);
            for (_, id) in old.into_iter().take(drop_n) {
                guard.execs.remove(&id);
            }
        }
        let (code_source_id, code_url, code_token) = match code_grant {
            Some((sid, url, tok)) => (Some(sid), Some(url), Some(tok)),
            None => (None, None, None),
        };
        guard.execs.insert(
            exec_id.clone(),
            AgentExecRecord {
                exec_id,
                executor: executor.clone(),
                runtime_name,
                gpus,
                cpus,
                memory_gb,
                max_time_seconds,
                command,
                script,
                mounted_runs,
                env,
                code_source_id,
                code_url,
                code_token,
                state: "QUEUED".into(),
                exit_code: None,
                logs: Vec::new(),
                log_bytes: 0,
                session_id: None,
                lease_id: None,
                created_unix: now_unix,
                updated_unix: now_unix,
            },
        );
        drop(guard);
        self.wake(&executor);
        Ok(())
    }

    pub fn try_claim_exec(
        &self,
        auth: &AuthorizedToken,
        req: &ClaimRequest,
    ) -> cloud::Result<Option<ClaimedExec>> {
        if !req.supports_exec {
            return Ok(None);
        }
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        if guard.stopping {
            return Ok(None);
        }
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);
        let Some(sess) = guard.sessions.get_mut(&req.session_id) else {
            return Err(agent_err(404, "AGENT_SESSION_NOT_FOUND"));
        };
        if sess.token_id != auth.token_id {
            return Err(agent_err(403, "AGENT_SESSION_FORBIDDEN"));
        }
        if sess.force_disconnect {
            return Err(agent_err(409, "AGENT_SESSION_DISCONNECTED"));
        }
        sess.last_heartbeat_unix = now_unix;
        sess.last_heartbeat_at = now_rfc;
        sess.disk_avail_bytes = req.disk_avail_bytes;
        sess.supports_exec = true;
        if sess.draining {
            return Ok(None);
        }
        let executor_id = sess.executor_id.clone();

        let next_id = guard
            .execs
            .values()
            .filter(|e| {
                e.executor == executor_id
                    && e.state == "QUEUED"
                    && (e.gpus == 0 || req.free_gpu_indices.len() >= e.gpus as usize)
            })
            .min_by_key(|e| (e.created_unix, e.exec_id.clone()))
            .map(|e| e.exec_id.clone());
        let Some(exec_id) = next_id else {
            return Ok(None);
        };
        let lease_id = format!("lease_{}", random_hex(16)?);
        let Some(ex) = guard.execs.get_mut(&exec_id) else {
            return Ok(None);
        };
        ex.state = "STARTING".into();
        ex.session_id = Some(req.session_id.clone());
        ex.lease_id = Some(lease_id.clone());
        ex.updated_unix = now_unix;
        let assigned_gpu_indices: Vec<u32> = if ex.gpus > 0 {
            req.free_gpu_indices
                .iter()
                .copied()
                .take(ex.gpus as usize)
                .collect()
        } else {
            Vec::new()
        };
        let mut env = ex.env.clone();
        if !assigned_gpu_indices.is_empty() && !env.contains_key("CUDA_VISIBLE_DEVICES") {
            let cuda_csv = assigned_gpu_indices
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            env.insert("CUDA_VISIBLE_DEVICES".into(), cuda_csv);
        }
        Ok(Some(ClaimedExec {
            exec_id: ex.exec_id.clone(),
            lease_id,
            runtime_name: ex.runtime_name.clone(),
            gpus: ex.gpus,
            assigned_gpu_indices,
            cpus: ex.cpus,
            memory_gb: ex.memory_gb,
            max_time_seconds: ex.max_time_seconds,
            command: ex.command.clone(),
            script: ex.script.clone(),
            mounted_runs: ex.mounted_runs.clone(),
            env,
            code_source_id: ex.code_source_id.clone(),
            code_url: ex.code_url.clone(),
            code_token: ex.code_token.clone(),
        }))
    }

    pub fn report_exec_state(
        &self,
        auth: &AuthorizedToken,
        exec_id: &str,
        req: ExecStateReport,
    ) -> cloud::Result<ExecStateResponse> {
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);
        if let Some(sess) = guard.sessions.get_mut(&req.session_id) {
            if sess.token_id != auth.token_id {
                return Err(agent_err(403, "AGENT_SESSION_FORBIDDEN"));
            }
            sess.last_heartbeat_unix = now_unix;
            sess.last_heartbeat_at = now_rfc;
        }
        let Some(ex) = guard.execs.get_mut(exec_id) else {
            return Err(agent_err(404, "EXEC_NOT_FOUND"));
        };
        if !auth.allows_executor(&ex.executor) {
            return Err(agent_err(403, "AGENT_SCOPE_MISMATCH"));
        }
        if ex.lease_id.as_deref() != Some(req.lease_id.as_str()) {
            return Err(agent_err(409, "STALE_LEASE"));
        }
        let mapped = match req.state {
            AgentJobState::Requeued => "QUEUED",
            AgentJobState::Starting => "STARTING",
            AgentJobState::Running => "RUNNING",
            AgentJobState::Succeeded => "SUCCEEDED",
            AgentJobState::Failed | AgentJobState::Preempted => "FAILED",
            AgentJobState::Cancelled => "CANCELLED",
            AgentJobState::Timeout => "TIMEOUT",
        };
        if req.replace_logs {
            ex.logs.clear();
            ex.log_bytes = 0;
        }
        for line in req.log_lines {
            let line_bytes = line.len() + 1;
            if ex.logs.len() >= MAX_EXEC_LOG_LINES || ex.log_bytes + line_bytes > MAX_EXEC_LOG_BYTES
            {
                if ex.logs.len() >= MAX_EXEC_LOG_LINES && !ex.logs.is_empty() {
                    let removed = ex.logs.remove(0);
                    ex.log_bytes = ex.log_bytes.saturating_sub(removed.len() + 1);
                } else {
                    continue;
                }
            }
            ex.log_bytes += line_bytes;
            ex.logs.push(line);
        }
        if !ex.is_terminal() {
            ex.state = mapped.to_owned();
            if req.exit_code.is_some() {
                ex.exit_code = req.exit_code;
            } else if ex.is_terminal() && ex.exit_code.is_none() {
                ex.exit_code = Some(if ex.state == "SUCCEEDED" { 0 } else { 1 });
            }
        }
        ex.updated_unix = now_unix;
        Ok(ExecStateResponse {
            ok: true,
            exec_id: ex.exec_id.clone(),
            state: ex.state.clone(),
        })
    }

    pub fn get_exec(&self, exec_id: &str, max_lines: u32) -> Option<Value> {
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().ok()?;
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);
        let ex = guard.execs.get(exec_id)?;
        let cap = max_lines.clamp(100, MAX_EXEC_LOG_LINES as u32) as usize;
        let skip = ex.logs.len().saturating_sub(cap);
        let logs: Vec<&String> = ex.logs.iter().skip(skip).collect();
        Some(json!({
            "exec_id": ex.exec_id,
            "executor": ex.executor,
            "kind": "agent",
            "state": ex.state,
            "job_id": ex.lease_id,
            "mounted_runs": ex.mounted_runs,
            "logs": logs,
            "exit_code": ex.exit_code,
        }))
    }

    pub fn report_job_state(
        &self,
        auth: &AuthorizedToken,
        job_id: &str,
        req: JobStateReport,
    ) -> cloud::Result<JobStateResponse> {
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);

        if let Some(sess) = guard.sessions.get_mut(&req.session_id) {
            if sess.token_id != auth.token_id {
                return Err(agent_err(403, "AGENT_SESSION_FORBIDDEN"));
            }
            sess.last_heartbeat_unix = now_unix;
            sess.last_heartbeat_at = now_rfc.clone();
        }

        let Some(job) = guard.jobs.get_mut(job_id) else {
            return Err(agent_err(404, "AGENT_JOB_NOT_FOUND"));
        };
        if !auth.allows_executor(&job.executor) {
            return Err(agent_err(403, "AGENT_SCOPE_MISMATCH"));
        }
        if job.lease_id.as_deref() != Some(req.lease_id.as_str()) {
            return Err(agent_err(409, "STALE_LEASE"));
        }
        let target_state = req.state.provider_state();
        if job.is_terminal() {
            if job.provider_state == target_state {
                return Ok(JobStateResponse {
                    ok: true,
                    job_id: job.job_id.clone(),
                    provider_state: job.provider_state.clone(),
                });
            }
            return Err(agent_err(409, "JOB_ALREADY_TERMINAL"));
        }
        if req.state == AgentJobState::Requeued {
            if job.worker_receipt_delivered {
                return Err(agent_err(409, "JOB_ALREADY_STARTED"));
            }
            if job.cancel_requested {
                job.provider_state = AgentJobState::Cancelled.provider_state().into();
            } else {
                job.provider_state = "QueuedForAgent".into();
                job.claimed_at = None;
                job.session_id = None;
                job.lease_id = None;
                job.assigned_gpu_indices.clear();
            }
            if req.reason.is_some() {
                job.reason = req.reason;
            }
            job.updated_at = now_rfc;
            job.updated_unix = now_unix;
            let executor = job.executor.clone();
            let out = JobStateResponse {
                ok: true,
                job_id: job.job_id.clone(),
                provider_state: job.provider_state.clone(),
            };
            self.save_jobs_locked(&mut guard)?;
            drop(guard);
            self.wake(&executor);
            return Ok(out);
        }
        // If server requested cancellation and agent exits cleanly/non-zero during stop, record Cancelled.
        let effective = if job.cancel_requested && req.state.is_terminal() {
            AgentJobState::Cancelled.provider_state()
        } else {
            target_state
        };
        job.provider_state = effective.to_owned();
        if req.exit_code.is_some() {
            job.exit_code = req.exit_code;
        }
        if req.reason.is_some() {
            job.reason = req.reason;
        }
        job.worker_receipt_delivered = job.worker_receipt_delivered || req.worker_receipt_delivered;
        job.updated_at = now_rfc;
        job.updated_unix = now_unix;
        let executor = job.executor.clone();
        let out = JobStateResponse {
            ok: true,
            job_id: job.job_id.clone(),
            provider_state: job.provider_state.clone(),
        };
        self.save_jobs_locked(&mut guard)?;
        drop(guard);
        if req.state.is_terminal() {
            self.wake(&executor);
        }
        Ok(out)
    }
}
