//! Standby provisioners and the job transport.
use super::*;

impl AgentBroker {
    pub fn provisioner_heartbeat(
        &self,
        req: ProvisionerHeartbeatRequest,
        existing_non_agent_executor: impl Fn(&str) -> bool,
    ) -> cloud::Result<(ProvisionerHeartbeatResponse, Vec<agent::Profile>)> {
        if req.provider.trim().is_empty()
            || req.provider.len() > 64
            || req.executors.is_empty()
            || req.executors.len() > 32
        {
            return Err(agent_err(422, "INVALID_PROVISIONER_HEARTBEAT"));
        }
        let (now_unix, now_rfc) = now_utc();
        let ttl = req.ttl_secs.clamp(15, 300) as i64;
        let expires_unix = now_unix + ttl;
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);

        let mut enrolled_executors = Vec::with_capacity(req.executors.len());
        let mut created_profiles = Vec::new();
        let mut executors_dirty = false;

        for raw_ex in &req.executors {
            let ex = raw_ex.trim();
            ml_exp_core::identity::validate_id(ex)
                .map_err(why!(agent_err(422, "INVALID_AGENT_EXECUTOR")))?;
            if existing_non_agent_executor(ex) {
                return Err(agent_err(409, "EXECUTOR_ALREADY_EXISTS"));
            }
            if !guard.executors.contains_key(ex) {
                // Inherit template from any active matching prefix token (e.g. `colab-*`),
                // or synthesize a standard ephemeral agent profile.
                let matched_tpl = guard
                    .tokens
                    .iter()
                    .find(|t| {
                        t.revoked_at.is_none()
                            && t.executor_prefix
                                .as_deref()
                                .is_some_and(|p| ex.starts_with(p))
                    })
                    .map(|t| t.template.clone())
                    .unwrap_or_else(|| AgentExecutorTemplate {
                        work_root: req
                            .work_root
                            .clone()
                            .unwrap_or_else(|| "/content/ml-exp".into()),
                        max_gpus: 1,
                        max_cpus: 16,
                        max_memory_gb: 128,
                        max_walltime_seconds: agent::DEFAULT_MAX_WALLTIME_SECONDS,
                        ephemeral: true,
                        require_gpu_model: None,
                        max_sessions: 4,
                        lease_ttl_secs: agent::DEFAULT_LEASE_TTL_SECS,
                    });
                let profile = matched_tpl.to_profile(ex)?;
                guard.executors.insert(
                    ex.to_owned(),
                    SavedAgentExecutor {
                        profile: profile.clone(),
                        draining: false,
                        known_runtime_names: vec!["host".into()],
                        known_shared_datasets: Vec::new(),
                        created_at: now_rfc.clone(),
                    },
                );
                created_profiles.push(profile);
                executors_dirty = true;
            }
            guard.provisioners.insert(
                ex.to_owned(),
                ProvisionerLease {
                    provider: req.provider.trim().to_owned(),
                    balance_cu: req.balance_cu,
                    usage_rate_hr: req.usage_rate_hr,
                    balance_usd: req.balance_usd,
                    price_per_hr_usd: req.price_per_hr_usd,
                    active_vms: req.active_vms,
                    max_vms: req.max_vms.max(1),
                    expires_unix,
                    updated_at: now_rfc.clone(),
                },
            );
            enrolled_executors.push(ex.to_owned());
        }
        if executors_dirty {
            self.save_executors_locked(&guard)?;
        }
        Ok((
            ProvisionerHeartbeatResponse {
                ok: true,
                enrolled_executors,
                expires_at_unix: expires_unix,
            },
            created_profiles,
        ))
    }

    pub(in super::super) fn attempt_timing(&self, job: &Job) -> Option<Value> {
        let id = agent::Profile::job_id_for(&job.submission_token).ok()?;
        let guard = self.state.lock().ok()?;
        let stored = guard.jobs.get(&id)?;
        if stored.project != job.project
            || stored.run_id != job.run_id
            || stored.attempt_id != job.attempt_id
            || stored.submission_token != job.submission_token
        {
            return None;
        }
        let reason = stored
            .reason
            .as_deref()
            .filter(|_| stored.is_terminal())
            .map(|r| {
                experiment_redact::redact_lines(r)
                    .chars()
                    .filter(|c| !c.is_control())
                    .take(256)
                    .collect::<String>()
            });
        Some(
            json!({"enqueued_at":stored.enqueued_at,"claimed_at":stored.claimed_at,"reason":reason}),
        )
    }

    pub(super) fn job_row_locked(state: &BrokerState, job: &AgentJobRecord) -> Value {
        let mut row = json!({
            "job_id": job.job_id,
            "executor": job.executor,
            "project": job.project,
            "run_id": job.run_id,
            "attempt_id": job.attempt_id,
            "submission_token": job.submission_token,
            "provider_state": job.provider_state,
            "enqueued_at": job.enqueued_at,
            "updated_at": job.updated_at,
            "exit_code": job.exit_code,
            "reason": job.reason,
        });
        if job.provider_state == "QueuedForAgent" {
            let online = state
                .sessions
                .values()
                .any(|s| s.executor_id == job.executor && !s.force_disconnect);
            let (code, reason) = if !online {
                (
                    "AGENT_OFFLINE",
                    format!(
                        "no active agent session connected for '{}'; waiting for agent to join",
                        job.executor
                    ),
                )
            } else if let Some(blocker) = state.claim_blocker(&job.executor) {
                blocker
            } else {
                (
                    "AGENT_BUSY",
                    format!(
                        "waiting for {} free GPU(s) on agent '{}'",
                        job.gpus, job.executor
                    ),
                )
            };
            let pos = 1 + state
                .jobs
                .values()
                .filter(|other| other.queued_for(&job.executor) && other.queue_order(job).is_lt())
                .count();
            row["queue_code"] = json!(code);
            row["queue_reason"] = json!(reason);
            row["queue_position"] = json!(pos);
        }
        row
    }
}

/// In-process `Transport` implementation bridging `cloud::Adapter` / `Outbox`
/// directly to `AgentBroker`'s durable queue with zero network hops.
impl Transport for AgentBroker {
    fn request(&self, request: &Request, _cancelled: &AtomicBool) -> cloud::Result<Value> {
        let domain::Endpoint::Agent { executor } = &request.endpoint else {
            return Err(cloud::Error::configuration());
        };
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);

        match (request.method, request.action.as_str()) {
            (Method::Post, "CreateAgentJob") => {
                let body = request
                    .body
                    .as_ref()
                    .ok_or_else(cloud::Error::configuration)?;
                let job: Job = serde_json::from_value(body["job"].clone())
                    .map_err(why!(cloud::Error::configuration()))?;
                let job_id = agent::Profile::job_id_for(&job.submission_token)
                    .map_err(why!(cloud::Error::configuration()))?;
                if !guard.jobs.contains_key(&job_id) {
                    guard.jobs.insert(
                        job_id.clone(),
                        AgentJobRecord {
                            job_id: job_id.clone(),
                            executor: executor.clone(),
                            project: job.project,
                            run_id: job.run_id,
                            attempt_id: job.attempt_id,
                            submission_token: job.submission_token,
                            gpus: job.gpus,
                            cpus: job.cpus,
                            memory_gb: job.memory_gb,
                            max_time_seconds: job.max_time_seconds,
                            priority: job.priority,
                            provider_state: "QueuedForAgent".into(),
                            enqueued_at: now_rfc.clone(),
                            claimed_at: None,
                            updated_at: now_rfc,
                            updated_unix: now_unix,
                            session_id: None,
                            lease_id: None,
                            assigned_gpu_indices: Vec::new(),
                            cancel_requested: false,
                            drain_requested: false,
                            exit_code: None,
                            reason: None,
                            worker_receipt_delivered: false,
                        },
                    );
                    self.save_jobs_locked(&mut guard)?;
                    drop(guard);
                    self.wake(executor);
                }
                Ok(json!({ "job_id": job_id }))
            }
            (Method::Get, "GetAgentJob") => {
                let job_id = request
                    .path
                    .strip_prefix("/jobs/")
                    .ok_or_else(cloud::Error::configuration)?;
                let job = guard
                    .jobs
                    .get(job_id)
                    .ok_or_else(|| agent_err(404, "AGENT_JOB_NOT_FOUND"))?;
                if job.executor != *executor {
                    return Err(cloud::Error::evidence());
                }
                Ok(Self::job_row_locked(&guard, job))
            }
            (Method::Get, "ListAgentJobs") => {
                let token = request
                    .query
                    .get("submission_token")
                    .ok_or_else(cloud::Error::configuration)?;
                let rows: Vec<Value> = guard
                    .jobs
                    .values()
                    .filter(|j| j.executor == *executor && j.submission_token == *token)
                    .map(|j| Self::job_row_locked(&guard, j))
                    .collect();
                Ok(json!({ "jobs": rows }))
            }
            (Method::Post, "StopAgentJob") => {
                let job_id = request
                    .path
                    .strip_prefix("/jobs/")
                    .and_then(|s| s.strip_suffix("/stop"))
                    .ok_or_else(cloud::Error::configuration)?;
                let Some(job) = guard.jobs.get_mut(job_id) else {
                    return Err(agent_err(404, "AGENT_JOB_NOT_FOUND"));
                };
                if job.executor != *executor {
                    return Err(cloud::Error::evidence());
                }
                if !job.is_terminal() {
                    job.cancel_requested = true;
                    if job.provider_state == "QueuedForAgent" {
                        job.provider_state = "Cancelled".into();
                        job.reason = Some("cancelled before agent claim".into());
                    }
                    job.updated_at = now_rfc;
                    job.updated_unix = now_unix;
                    self.save_jobs_locked(&mut guard)?;
                }
                let exec_id = executor.clone();
                drop(guard);
                self.wake(&exec_id);
                Ok(json!({ "ok": true }))
            }
            _ => Err(cloud::Error::configuration()),
        }
    }
}

/// Build an immutable `cloud::service::Definition` for an `agent::Profile`.
pub(in super::super) fn definition_for_profile(
    profile: &agent::Profile,
    worker_sha256: Option<&str>,
) -> cloud::Result<Definition> {
    let run_root = format!("{}/runs", profile.work_root);
    let data_root = format!("{}/datasets", profile.work_root);
    let host_rt = agent::prebuilt_runtime(&profile.executor, "host", worker_sha256, true)
        .map_err(why!(cloud::Error::configuration()))?;
    let mut runtimes = BTreeMap::new();
    runtimes.insert(host_rt.runtime_id.clone(), host_rt);
    let def = Definition {
        executor: profile.executor.clone(),
        profile: Profile::Agent(profile.clone()),
        run_root,
        credentials_file: None,
        registry_auth_file: None,
        runtimes,
        data_root: Some(data_root),
        datasets: Vec::new(),
        imports: Vec::new(),
        collector: None,
        oss_import_image: None,
        result_job: Default::default(),
        allocation: Default::default(),
        self_user_id: None,
        self_guaranteed_gpu_cap: None,
        self_cpu_cap: None,
        shared_datasets: Vec::new(),
        timeout_seconds: 30,
    };
    def.validate()?;
    Ok(def)
}
