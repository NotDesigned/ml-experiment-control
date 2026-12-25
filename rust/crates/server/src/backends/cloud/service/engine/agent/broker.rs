//! Open and save the broker state.
use super::*;

#[derive(Default)]
pub(super) struct BrokerState {
    // Process-local only. The next daemon restores sessions with a fresh lease window.
    pub(super) stopping: bool,
    pub(super) tokens: Vec<SavedToken>,
    pub(super) executors: BTreeMap<String, SavedAgentExecutor>,
    pub(super) jobs: BTreeMap<String, AgentJobRecord>,
    pub(super) sessions: BTreeMap<String, LiveSession>,
    pub(super) sessions_saved_unix: i64,
    pub(super) execs: BTreeMap<String, AgentExecRecord>,
    pub(super) provisioners: BTreeMap<String, ProvisionerLease>,
}

/// Extracted attempt package details returned to an Agent claiming a job.
pub struct ClaimPackageInfo {
    pub runtime_name: String,
    pub drain_grace_seconds: Option<u64>,
    pub package_url: String,
    pub package_token: String,
    pub package_sha256: String,
}

impl BrokerState {
    pub(super) fn claim_blocker(&self, executor: &str) -> Option<(&'static str, String)> {
        let mut sessions = self
            .sessions
            .values()
            .filter(|s| s.executor_id == executor && !s.force_disconnect)
            .peekable();
        sessions.peek()?;
        let executor_draining = self.executors.get(executor).is_some_and(|e| e.draining);
        let mut all_draining = true;
        let mut compatible = false;
        for session in sessions {
            all_draining &= session.draining;
            if version(&session.agent_version) >= TRAINING {
                compatible = true;
                if !executor_draining && !session.draining {
                    return None;
                }
            }
        }
        let drain = if executor_draining {
            Some("agent executor is draining")
        } else if all_draining {
            Some("all active agent sessions are draining")
        } else {
            None
        };
        let (major, minor) = TRAINING;
        let requirement = format!("training claims require ml-exp-worker-rs >= {major}.{minor}.0");
        if let Some(reason) = drain {
            return Some((
                "AGENT_DRAINING",
                if compatible {
                    reason.to_owned()
                } else {
                    format!("{reason}; {requirement}")
                },
            ));
        }
        Some((
            "AGENT_VERSION_REQUIRED",
            if compatible {
                format!("compatible sessions are draining; {requirement}")
            } else {
                requirement
            },
        ))
    }
}

pub struct ExecutorSnapshot {
    pub claim_blocker: Option<String>,
    pub online: bool,
    pub draining: bool,
    pub session_count: usize,
    pub total_gpus: u64,
    pub free_gpus: u64,
    pub allocated_gpus: u64,
    pub external_busy_gpus: u64,
    pub total_cpus: u64,
    pub total_memory_gb: u64,
    pub disk_avail_bytes: Option<u64>,
    pub disk_total_bytes: Option<u64>,
    pub last_heartbeat_at: Option<String>,
    pub min_seconds_until_deadline: Option<u64>,
    pub gpu_models: Vec<String>,
    pub runtimes: Vec<AgentRuntimeSpec>,
    pub shared_datasets: Vec<SharedDataset>,
    pub queued_jobs: usize,
    pub running_jobs: usize,
    pub sessions_view: Vec<Value>,
    pub autoscale_ready: bool,
    pub provisioner: Option<Value>,
}

impl ExecutorSnapshot {
    /// A listing preference only. Leave demand and autoscalable pools visible.
    pub(in super::super) fn idle_offline(&self) -> bool {
        !self.online && !self.autoscale_ready && self.queued_jobs == 0 && self.running_jobs == 0
    }
}

pub struct AgentBroker {
    pub(super) dir: Directory,
    pub(super) slots_dir: Option<Directory>,
    pub(super) state: Mutex<BrokerState>,
    pub(super) notifiers: Mutex<BTreeMap<String, Arc<tokio::sync::Notify>>>,
}

impl AgentBroker {
    pub fn open(cloud_dir: &Path) -> cloud::Result<Arc<Self>> {
        let agents_path = cloud_dir.join(AGENTS_DIR);
        if !agents_path.exists() {
            fs::create_dir_all(&agents_path).map_err(io)?;
            let _ = fs::set_permissions(&agents_path, fs::Permissions::from_mode(0o700));
        }
        let dir = Directory::open(&agents_path, false).map_err(io)?;
        let slots_dir = Directory::open(&cloud_dir.join("slots"), false).ok();
        let mut state = BrokerState::default();
        let mut tokens_migrated = false;
        if dir.entry_exists(OsStr::new(TOKENS_FILE)).map_err(io)? {
            let bytes = dir
                .read_regular(OsStr::new(TOKENS_FILE), 4 * 1024 * 1024)
                .map_err(io)?;
            state.tokens =
                serde_json::from_slice(&bytes).map_err(why!(cloud::Error::evidence()))?;
            for token in &mut state.tokens {
                tokens_migrated |=
                    migrate_legacy_lease_ttl_secs(&mut token.template.lease_ttl_secs);
            }
            if tokens_migrated {
                let bytes =
                    serde_json::to_vec(&state.tokens).map_err(why!(cloud::Error::evidence()))?;
                dir.replace_regular(OsStr::new(TOKENS_FILE), &bytes)
                    .map_err(io)?;
            }
        }
        if dir.entry_exists(OsStr::new(EXECUTORS_FILE)).map_err(io)? {
            let bytes = dir
                .read_regular(OsStr::new(EXECUTORS_FILE), 4 * 1024 * 1024)
                .map_err(io)?;
            let mut list: Vec<SavedAgentExecutor> =
                serde_json::from_slice(&bytes).map_err(why!(cloud::Error::evidence()))?;
            for item in &mut list {
                // The file keeps the earlier value, as every frozen Attempt does.
                migrate_legacy_lease_ttl_secs(&mut item.profile.lease_ttl_secs);
                item.profile
                    .validate()
                    .map_err(why!(cloud::Error::evidence()))?;
                state
                    .executors
                    .insert(item.profile.executor.clone(), item.clone());
            }
        }
        if dir.entry_exists(OsStr::new(JOBS_FILE)).map_err(io)? {
            let bytes = dir
                .read_regular(OsStr::new(JOBS_FILE), 16 * 1024 * 1024)
                .map_err(io)?;
            state.jobs = serde_json::from_slice(&bytes).map_err(why!(cloud::Error::evidence()))?;
        }
        if dir.entry_exists(OsStr::new(SESSIONS_FILE)).map_err(io)? {
            if let Ok(bytes) = dir.read_regular(OsStr::new(SESSIONS_FILE), 8 * 1024 * 1024) {
                if let Ok(loaded) = serde_json::from_slice::<BTreeMap<String, LiveSession>>(&bytes)
                {
                    let (now_unix, now_rfc) = now_utc();
                    for (sid, mut sess) in loaded {
                        if sess.force_disconnect {
                            continue;
                        }
                        // Grant a fresh TTL window across daemon restarts so connected
                        // agents continue heartbeating and claiming without session drops.
                        sess.last_heartbeat_unix = now_unix;
                        sess.last_heartbeat_at = now_rfc.clone();
                        state.sessions.insert(sid, sess);
                    }
                    state.sessions_saved_unix = now_unix;
                }
            }
        }
        Ok(Arc::new(Self {
            dir,
            slots_dir,
            state: Mutex::new(state),
            notifiers: Mutex::new(BTreeMap::new()),
        }))
    }

    pub fn saved_executors(&self) -> Vec<SavedAgentExecutor> {
        self.state
            .lock()
            .map(|s| s.executors.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Ensure static `Profile::Agent` definitions from `cloud.json` are tracked in broker state.
    pub fn ensure_static_executor(&self, profile: &agent::Profile) -> cloud::Result<()> {
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        if !guard.executors.contains_key(&profile.executor) {
            let (_, now) = now_utc();
            guard.executors.insert(
                profile.executor.clone(),
                SavedAgentExecutor::new(profile.clone(), now.clone()),
            );
            self.save_executors_locked(&guard)?;
        }
        Ok(())
    }

    pub fn notifier(&self, executor: &str) -> Arc<tokio::sync::Notify> {
        let mut guard = self.notifiers.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .entry(executor.to_owned())
            .or_insert_with(|| Arc::new(tokio::sync::Notify::new()))
            .clone()
    }

    pub(super) fn wake(&self, executor: &str) {
        if let Ok(guard) = self.notifiers.lock() {
            if let Some(n) = guard.get(executor) {
                n.notify_waiters();
            }
        }
    }

    pub(super) fn save_tokens_locked(&self, state: &BrokerState) -> cloud::Result<()> {
        let bytes = serde_json::to_vec(&state.tokens).map_err(why!(cloud::Error::evidence()))?;
        self.dir
            .replace_regular(OsStr::new(TOKENS_FILE), &bytes)
            .map_err(io)
    }

    pub(super) fn save_executors_locked(&self, state: &BrokerState) -> cloud::Result<()> {
        let list: Vec<&SavedAgentExecutor> = state.executors.values().collect();
        let bytes = serde_json::to_vec(&list).map_err(why!(cloud::Error::evidence()))?;
        self.dir
            .replace_regular(OsStr::new(EXECUTORS_FILE), &bytes)
            .map_err(io)
    }

    pub(super) fn save_jobs_locked(&self, state: &mut BrokerState) -> cloud::Result<()> {
        // Bound retained terminal history to keep disk & RAM small under systemd MemoryMax=768M.
        let mut terminal: Vec<(i64, String)> = state
            .jobs
            .values()
            .filter(|j| j.is_terminal())
            .map(|j| (j.updated_unix, j.job_id.clone()))
            .collect();
        if terminal.len() > MAX_RETAINED_TERMINAL_JOBS {
            terminal.sort_by_key(|(ts, _)| *ts);
            let remove_count = terminal.len() - MAX_RETAINED_TERMINAL_JOBS;
            for (_, id) in terminal.into_iter().take(remove_count) {
                state.jobs.remove(&id);
            }
        }
        let bytes = serde_json::to_vec(&state.jobs).map_err(why!(cloud::Error::evidence()))?;
        self.dir
            .replace_regular(OsStr::new(JOBS_FILE), &bytes)
            .map_err(io)
    }

    pub(super) fn save_sessions_locked(
        &self,
        state: &mut BrokerState,
        now_unix: i64,
    ) -> cloud::Result<()> {
        let bytes = serde_json::to_vec(&state.sessions).map_err(why!(cloud::Error::evidence()))?;
        self.dir
            .replace_regular(OsStr::new(SESSIONS_FILE), &bytes)
            .map_err(io)?;
        state.sessions_saved_unix = now_unix;
        Ok(())
    }

    /// End a job whose agent is gone: as its finished worker reported, else as preempted for
    /// `otherwise`. With neither, the job stays as it is. Returns whether it changed.
    pub(super) fn end_lost_job(
        &self,
        job: &mut AgentJobRecord,
        otherwise: Option<String>,
        now: &str,
        now_unix: i64,
    ) -> bool {
        if let Some((state, exit_code, reason)) = self.worker_terminal_receipt(job) {
            job.provider_state = state.into();
            job.exit_code = exit_code;
            job.reason = reason;
            job.worker_receipt_delivered = true;
        } else if otherwise.is_some() {
            job.provider_state = "Preempted".into();
            job.reason = otherwise;
        } else {
            return false;
        }
        job.updated_at = now.into();
        job.updated_unix = now_unix;
        true
    }

    /// Settle a job that its own agent, alive and heard now, does not have. The claim or the
    /// end was lost on the way, and the agent repeats an end longer than this waits. Returns
    /// whether the job changed.
    pub(super) fn settle_missing_job(
        &self,
        job: &mut AgentJobRecord,
        ttl: u64,
        now: &str,
        now_unix: i64,
    ) -> bool {
        let missing = now_unix.saturating_sub(*job.missing_since.get_or_insert(now_unix));
        let overdue = missing > ttl as i64;
        let quiet = now_unix.saturating_sub(job.updated_unix) > 15;
        if (overdue || quiet && job.provider_state != "Claimed")
            && self.end_lost_job(job, None, now, now_unix)
        {
            return true;
        }
        if !overdue {
            return false;
        }
        if job.cancel_requested {
            job.provider_state = "Cancelled".into();
            job.reason = Some("cancelled; its agent does not run it".into());
        } else if job.provider_state == "Claimed" && !self.worker_was_heard(job) {
            job.requeue();
            job.reason = Some("the agent never received this job".into());
        } else {
            let why = "the agent no longer runs this job and did not report its end";
            return self.end_lost_job(job, Some(why.into()), now, now_unix);
        }
        job.updated_at = now.into();
        job.updated_unix = now_unix;
        true
    }

    /// Whether the worker of this Attempt ever reported. If that cannot be read, it counts as
    /// heard: such a job must not run a second time.
    fn worker_was_heard(&self, job: &AgentJobRecord) -> bool {
        let Ok(slot) = native::attempt_slot(&job.project, &job.run_id, &job.attempt_id) else {
            return true;
        };
        let name = format!("{slot}.json.exchange.json");
        self.slots_dir
            .as_ref()
            .is_none_or(|slots| slots.entry_exists(OsStr::new(&name)).unwrap_or(true))
    }

    /// Inspect an Attempt's sealed worker-exchange receipt on disk, if any, so an expired
    /// or orphaned agent session never marks an already-finished Attempt as `Preempted` or
    /// leaves it stuck at `Running`.
    pub(super) fn worker_terminal_receipt(
        &self,
        job: &AgentJobRecord,
    ) -> Option<(&'static str, Option<i32>, Option<String>)> {
        use ml_exp_core::managed::evidence::{Phase, Training};
        let slots = self.slots_dir.as_ref()?;
        let name = format!(
            "{}.json.exchange.json",
            native::attempt_slot(&job.project, &job.run_id, &job.attempt_id).ok()?
        );
        if !slots.entry_exists(OsStr::new(&name)).ok()? {
            return None;
        }
        let bytes = slots
            .read_regular(OsStr::new(&name), 16 * 1024 * 1024)
            .ok()?;
        let saved: super::super::exchange::Saved = serde_json::from_slice(&bytes).ok()?;
        if saved.evidence.worker.phase != Phase::Finished {
            return None;
        }
        let receipt = saved.evidence.worker.receipt.as_ref()?;
        let exit_code = receipt.process.exit_code;
        match receipt.training {
            Training::Completed => Some(("Succeeded", exit_code.or(Some(0)), None)),
            Training::Failed => Some((
                "Failed",
                exit_code,
                Some("reconciled from finished worker receipt".into()),
            )),
            Training::TimedOut => Some((
                "Timeout",
                exit_code,
                Some("reconciled from timed-out worker receipt".into()),
            )),
            Training::Cancelled => Some((
                "Cancelled",
                exit_code,
                Some("reconciled from cancelled worker receipt".into()),
            )),
            Training::Unknown => None,
        }
    }
}
