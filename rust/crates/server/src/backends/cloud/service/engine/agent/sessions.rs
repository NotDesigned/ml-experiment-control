//! Reap, drain, upgrade and authenticate agents.
use super::*;

impl AgentBroker {
    /// Reap sessions whose heartbeat exceeded their executor's `lease_ttl_secs`,
    /// reconciling any non-terminal jobs leased by dead/orphaned sessions against their
    /// sealed worker receipts (or transitioning unfinished ones to `Preempted`).
    pub(super) fn reap_expired_locked(
        &self,
        state: &mut BrokerState,
        now_unix: i64,
        now_rfc: &str,
    ) -> bool {
        // HTTP is offline during publisher/observer shutdown. Missing heartbeats
        // during that period are not evidence of agent failure.
        if state.stopping {
            return false;
        }
        let mut expired_sessions: Vec<(String, u64)> = Vec::new();
        for (sid, sess) in &state.sessions {
            let ttl = state
                .executors
                .get(&sess.executor_id)
                .map(|e| e.profile.lease_ttl_secs)
                .unwrap_or(agent::DEFAULT_LEASE_TTL_SECS);
            if now_unix.saturating_sub(sess.last_heartbeat_unix) > ttl as i64 {
                expired_sessions.push((sid.clone(), ttl));
            }
        }
        state
            .provisioners
            .retain(|_, lease| lease.expires_unix > now_unix);
        let mut sessions_dirty = false;
        let mut jobs_dirty = false;
        for (sid, ttl) in expired_sessions {
            state.sessions.remove(&sid);
            sessions_dirty = true;
            for job in state.jobs.values_mut() {
                if !job.is_terminal() && job.session_id.as_deref() == Some(sid.as_str()) {
                    if let Some((prov_state, code, reason)) = self.worker_terminal_receipt(job) {
                        job.provider_state = prov_state.into();
                        job.exit_code = code;
                        job.reason = reason;
                        job.worker_receipt_delivered = true;
                    } else {
                        job.provider_state = "Preempted".into();
                        job.reason = Some(format!("agent heartbeat expired ({ttl}s TTL)"));
                    }
                    job.updated_at = now_rfc.to_owned();
                    job.updated_unix = now_unix;
                    jobs_dirty = true;
                }
            }
            for ex in state.execs.values_mut() {
                if !ex.is_terminal() && ex.session_id.as_deref() == Some(sid.as_str()) {
                    ex.state = "FAILED".into();
                    ex.exit_code = Some(1);
                    ex.logs.push(format!(
                        "[ml-exp exec] agent session heartbeat expired ({ttl}s TTL)"
                    ));
                    ex.updated_unix = now_unix;
                }
            }
        }

        // Also reconcile any non-terminal leased jobs whose `session_id` is already absent
        // from `state.sessions` (e.g. orphaned across a prior restart without `sessions.json`).
        let active_sids: std::collections::BTreeSet<String> =
            state.sessions.keys().cloned().collect();
        for job in state.jobs.values_mut() {
            if job.is_terminal() || job.provider_state == "QueuedForAgent" {
                continue;
            }
            let orphaned = match job.session_id.as_deref() {
                Some(sid) => !active_sids.contains(sid),
                None => true,
            };
            if !orphaned {
                continue;
            }
            let ttl = state
                .executors
                .get(&job.executor)
                .map(|e| e.profile.lease_ttl_secs)
                .unwrap_or(agent::DEFAULT_LEASE_TTL_SECS);
            if now_unix.saturating_sub(job.updated_unix) <= ttl as i64 {
                continue;
            }
            if let Some((prov_state, code, reason)) = self.worker_terminal_receipt(job) {
                job.provider_state = prov_state.into();
                job.exit_code = code;
                job.reason = reason;
                job.worker_receipt_delivered = true;
            } else {
                job.provider_state = "Preempted".into();
                job.reason = Some(format!("orphaned agent session expired ({ttl}s TTL)"));
            }
            job.updated_at = now_rfc.to_owned();
            job.updated_unix = now_unix;
            jobs_dirty = true;
        }

        if sessions_dirty {
            let _ = self.save_sessions_locked(state, now_unix);
        }
        if jobs_dirty {
            let _ = self.save_jobs_locked(state);
        }
        jobs_dirty
    }

    pub fn begin_shutdown(&self) -> cloud::Result<()> {
        let mut state = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        state.stopping = true;
        self.save_sessions_locked(&mut state, now_utc().0)
    }

    pub fn reap_expired(&self) {
        let (now_unix, now_rfc) = now_utc();
        if let Ok(mut guard) = self.state.lock() {
            self.reap_expired_locked(&mut guard, now_unix, &now_rfc);
        }
    }

    // ---- Admin Token & Executor Management ----

    pub fn create_token(
        &self,
        req: CreateAgentTokenRequest,
        existing_non_agent_executor: impl Fn(&str) -> bool,
    ) -> cloud::Result<(Value, Option<agent::Profile>)> {
        let (executor, executor_prefix) = match (req.executor, req.executor_prefix) {
            (Some(ex), None) => {
                ml_exp_core::identity::validate_id(&ex)
                    .map_err(why!(agent_err(422, "INVALID_AGENT_EXECUTOR")))?;
                if existing_non_agent_executor(&ex) {
                    return Err(agent_err(409, "EXECUTOR_ALREADY_EXISTS"));
                }
                (Some(ex), None)
            }
            (None, Some(prefix)) => {
                if prefix.len() < 2
                    || prefix.len() > 48
                    || !prefix.as_bytes()[0].is_ascii_lowercase()
                    || !prefix
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
                {
                    return Err(agent_err(422, "INVALID_AGENT_PREFIX"));
                }
                (None, Some(prefix))
            }
            _ => return Err(agent_err(422, "AGENT_TOKEN_SCOPE_REQUIRED")),
        };

        let work_root = req.work_root.unwrap_or_else(|| {
            if req.ephemeral {
                "/content/ml-exp".into()
            } else {
                "/var/lib/ml-exp-agent".into()
            }
        });
        let max_sessions = req
            .max_sessions
            .unwrap_or(if req.ephemeral { 4 } else { 1 });
        let template = AgentExecutorTemplate {
            work_root,
            max_gpus: req.max_gpus,
            max_cpus: req.max_cpus,
            max_memory_gb: req.max_memory_gb,
            max_walltime_seconds: req.max_walltime_seconds,
            ephemeral: req.ephemeral,
            require_gpu_model: req.require_gpu_model.filter(|s| !s.trim().is_empty()),
            max_sessions,
            lease_ttl_secs: req.lease_ttl_secs,
        };
        // Validate template against a synthetic/exact executor name up front.
        let sample_name = executor
            .as_deref()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("{}sample", executor_prefix.as_deref().unwrap_or("agent-")));
        let sample_profile = template.to_profile(&sample_name)?;

        let token_id = random_hex(8)?;
        let secret = random_hex(32)?;
        let plaintext = format!("{TOKEN_PREFIX}{token_id}.{secret}");
        let secret_sha256 = sha256_hex(secret.as_bytes());
        let (_, now_rfc) = now_utc();

        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        let mut created_profile = None;
        if let Some(ex) = &executor {
            if let Some(existing) = guard.executors.get(ex) {
                if existing.profile != sample_profile {
                    // Existing executor keeps its immutable profile digest; return it as-is
                    // unless work_root conflicts.
                    if existing.profile.work_root != sample_profile.work_root {
                        return Err(agent_err(409, "AGENT_WORK_ROOT_CONFLICT"));
                    }
                }
            } else {
                guard.executors.insert(
                    ex.clone(),
                    SavedAgentExecutor {
                        profile: sample_profile.clone(),
                        draining: false,
                        known_runtime_names: vec!["host".into()],
                        known_shared_datasets: Vec::new(),
                        created_at: now_rfc.clone(),
                    },
                );
                self.save_executors_locked(&guard)?;
                created_profile = Some(sample_profile);
            }
        }
        guard.tokens.push(SavedToken {
            token_id: token_id.clone(),
            secret_sha256,
            executor: executor.clone(),
            executor_prefix: executor_prefix.clone(),
            template: template.clone(),
            note: req.note.clone(),
            created_at: now_rfc.clone(),
            revoked_at: None,
            last_used_at: None,
            last_used_unix: 0,
        });
        self.save_tokens_locked(&guard)?;

        let view = json!({
            "token_id": token_id,
            "token": plaintext,
            "executor": executor,
            "executor_prefix": executor_prefix,
            "template": template,
            "note": req.note,
            "created_at": now_rfc,
        });
        Ok((view, created_profile))
    }

    pub fn list_tokens(&self) -> cloud::Result<Value> {
        let guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        let items: Vec<Value> = guard
            .tokens
            .iter()
            .map(|t| {
                json!({
                    "token_id": t.token_id,
                    "executor": t.executor,
                    "executor_prefix": t.executor_prefix,
                    "work_root": t.template.work_root,
                    "ephemeral": t.template.ephemeral,
                    "max_gpus": t.template.max_gpus,
                    "max_sessions": t.template.max_sessions,
                    "require_gpu_model": t.template.require_gpu_model,
                    "note": t.note,
                    "created_at": t.created_at,
                    "revoked_at": t.revoked_at,
                    "last_used_at": t.last_used_at,
                    "active": t.revoked_at.is_none(),
                })
            })
            .collect();
        Ok(json!({ "tokens": items }))
    }

    pub fn revoke_token(&self, token_id: &str) -> cloud::Result<Value> {
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        let Some(tok) = guard.tokens.iter_mut().find(|t| t.token_id == token_id) else {
            return Err(agent_err(404, "AGENT_TOKEN_NOT_FOUND"));
        };
        if tok.revoked_at.is_none() {
            tok.revoked_at = Some(now_rfc.clone());
        }
        let revoked_at = tok.revoked_at.clone();
        let mut disconnected_sessions = 0usize;
        for sess in guard.sessions.values_mut() {
            if sess.token_id == token_id {
                sess.force_disconnect = true;
                disconnected_sessions += 1;
            }
        }
        self.save_tokens_locked(&guard)?;
        if disconnected_sessions > 0 {
            let _ = self.save_sessions_locked(&mut guard, now_unix);
        }
        Ok(json!({
            "token_id": token_id,
            "revoked_at": revoked_at,
            "disconnected_sessions": disconnected_sessions,
        }))
    }

    pub fn set_executor_draining(&self, executor: &str, draining: bool) -> cloud::Result<Value> {
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        let Some(saved) = guard.executors.get_mut(executor) else {
            return Err(agent_err(404, "AGENT_EXECUTOR_NOT_FOUND"));
        };
        saved.draining = draining;
        self.save_executors_locked(&guard)?;
        drop(guard);
        self.wake(executor);
        Ok(json!({
            "executor_id": executor,
            "draining": draining,
        }))
    }

    pub fn request_executor_upgrade(
        &self,
        executor: &str,
        target_worker_sha256: Option<String>,
    ) -> cloud::Result<Value> {
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);
        if !guard.executors.contains_key(executor) {
            return Err(agent_err(404, "AGENT_EXECUTOR_NOT_FOUND"));
        }
        let mut upgrading_sessions = Vec::new();
        let mut legacy_draining_sessions = Vec::new();
        let mut already_current_sessions = Vec::new();
        for sess in guard.sessions.values_mut() {
            if sess.executor_id != executor || sess.force_disconnect {
                continue;
            }
            if target_worker_sha256.as_deref().is_some_and(|sha| {
                sha == sess.worker_sha256 && sess.agent_version == env!("CARGO_PKG_VERSION")
            }) {
                already_current_sessions.push(sess.session_id.clone());
                continue;
            }
            if version_supports_remote_upgrade(&sess.agent_version) {
                sess.upgrade_requested = true;
                upgrading_sessions.push(sess.session_id.clone());
            } else {
                sess.draining = true;
                legacy_draining_sessions
                    .push(format!("{} (v{})", sess.session_id, sess.agent_version));
            }
        }
        let active_jobs = guard
            .jobs
            .values()
            .filter(|j| {
                j.executor == executor && !j.is_terminal() && j.provider_state != "QueuedForAgent"
            })
            .count();
        let _ = self.save_sessions_locked(&mut guard, now_unix);
        drop(guard);
        self.wake(executor);
        Ok(json!({
            "executor_id": executor,
            "server_version": env!("CARGO_PKG_VERSION"),
            "target_worker_sha256": target_worker_sha256,
            "upgrading_sessions": upgrading_sessions,
            "legacy_draining_sessions": legacy_draining_sessions,
            "already_current_sessions": already_current_sessions,
            "active_jobs": active_jobs,
        }))
    }

    pub fn authenticate_token(&self, bearer: &str) -> cloud::Result<AuthorizedToken> {
        let denied = || agent_err(401, "AGENT_AUTH_REQUIRED");
        let (tid, secret) = agent::parse_agent_token(bearer).ok_or_else(denied)?;
        let candidate_hash = sha256_hex(secret.as_bytes());
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        let Some(tok) = guard.tokens.iter_mut().find(|t| t.token_id == tid) else {
            return Err(denied());
        };
        if tok.revoked_at.is_some() {
            return Err(denied());
        }
        if !bool::from(
            tok.secret_sha256
                .as_bytes()
                .ct_eq(candidate_hash.as_bytes()),
        ) {
            return Err(denied());
        }
        let auth = AuthorizedToken {
            token_id: tok.token_id.clone(),
            executor: tok.executor.clone(),
            executor_prefix: tok.executor_prefix.clone(),
            template: tok.template.clone(),
        };
        if now_unix.saturating_sub(tok.last_used_unix) >= 60 {
            tok.last_used_unix = now_unix;
            tok.last_used_at = Some(now_rfc);
            let _ = self.save_tokens_locked(&guard);
        }
        Ok(auth)
    }
}
