//! Supervise one training job.
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_claimed_job(
    job: ClaimedJob,
    self_exe: &Path,
    runtime_map: &BTreeMap<String, PathBuf>,
    ambient_path: &str,
    server: &str,
    token: &str,
    work_root: &Path,
    ephemeral: bool,
    gc_policy: GcPolicy,
    allow_gpus: Option<&BTreeSet<u32>>,
    tpu_model: Option<&str>,
    external_vram_threshold_mb: u64,
    min_free_vram_mb: Option<u64>,
    use_proxy: bool,
    is_tpu_host: bool,
    tpu_chip_count: usize,
    api_client: &reqwest::blocking::Client,
    shared: &Arc<Mutex<SharedState>>,
) {
    let (session_id, currently_leased) = match shared.lock() {
        Ok(st) => {
            let mut lg = BTreeSet::new();
            for r in st.running.values() {
                for &idx in &r.assigned_gpus {
                    lg.insert(idx);
                }
            }
            (st.session_id.clone(), lg)
        }
        Err(_) => return,
    };

    // Pre-spawn NVML / VRAM TOCTOU guard: re-verify that every assigned GPU is still free
    // right after the 25s long-poll claim returns. If an external baremetal script grabbed
    // VRAM during the wait window, losslessly requeue the job (`AgentJobState::Requeued`)
    // instead of colliding and crashing with CUDA OOM.
    if !is_tpu_host && !job.assigned_gpu_indices.is_empty() {
        let fresh_gpus = probe_accelerators(allow_gpus, tpu_model);
        let mut conflict_reason = None;
        for &idx in &job.assigned_gpu_indices {
            if currently_leased.contains(&idx) {
                conflict_reason = Some(format!("GPU {idx} is already leased on this session"));
                break;
            }
            if let Some(sample) = fresh_gpus.iter().find(|g| g.index == idx) {
                if gpu_is_externally_busy(sample, external_vram_threshold_mb, min_free_vram_mb) {
                    conflict_reason = Some(format!(
                        "GPU {idx} became externally busy before spawn (used={} MiB, free={} MiB); requeued",
                        sample.memory_used_mb, sample.memory_free_mb
                    ));
                    break;
                }
            }
        }
        if let Some(reason) = conflict_reason {
            eprintln!("ml-exp-agent: {reason} (job={})", job.job_id);
            post_state_with_retries(
                api_client,
                server,
                token,
                &job.job_id,
                &JobStateReport {
                    session_id,
                    lease_id: job.lease_id,
                    state: AgentJobState::Requeued,
                    exit_code: None,
                    reason: Some(reason),
                    worker_receipt_delivered: false,
                },
            );
            return;
        }
    }

    let mut cmd = Command::new(self_exe);
    cmd.args([
        "cloud-launch",
        "--agent-mode",
        "--package-url",
        &job.package_url,
        "--package-token-env",
        PACKAGE_TOKEN_ENV,
        "--package-sha256",
        &job.package_sha256,
    ]);
    cmd.env(PACKAGE_TOKEN_ENV, &job.package_token);
    let assigned_csv = job
        .assigned_gpu_indices
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    if is_tpu_host {
        if std::env::var_os("PJRT_DEVICE").is_none() {
            cmd.env("PJRT_DEVICE", "TPU");
        }
        if std::env::var_os("JAX_PLATFORMS").is_none() {
            cmd.env("JAX_PLATFORMS", "tpu,cpu");
        }
        if tpu_chip_count > 1 && !assigned_csv.is_empty() {
            cmd.env("TPU_VISIBLE_CHIPS", &assigned_csv);
        }
    } else {
        cmd.env("CUDA_VISIBLE_DEVICES", &assigned_csv);
    }
    if use_proxy {
        cmd.env("ML_EXP_USE_PROXY", "1");
    }
    if ephemeral {
        cmd.env("ML_EXP_AGENT_EPHEMERAL", "1");
    }
    if let Some(py_path) = runtime_map
        .get(&job.runtime_name)
        .or_else(|| runtime_map.get("host"))
    {
        for (k, v) in runtime_env_overlay(py_path, ambient_path) {
            cmd.env(k, v);
        }
    }
    for (k, v) in &job.env_overrides {
        cmd.env(k, v);
    }
    cmd.stdin(Stdio::null());
    // SAFETY: setpgid(0, 0) is async-signal-safe and isolates each job in its own process group.
    unsafe {
        cmd.pre_exec(|| {
            if libc::setpgid(0, 0) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let accel_kind = if is_tpu_host { "tpus" } else { "gpus" };
    eprintln!(
        "ml-exp-agent: starting {}/{}/{} (job={} {accel_kind}=[{}] runtime={})",
        job.project, job.run_id, job.attempt_id, job.job_id, assigned_csv, job.runtime_name
    );

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            eprintln!(
                "ml-exp-agent: failed to spawn worker for {}: {err}",
                job.job_id
            );
            post_state_with_retries(
                api_client,
                server,
                token,
                &job.job_id,
                &JobStateReport {
                    session_id,
                    lease_id: job.lease_id,
                    state: AgentJobState::Failed,
                    exit_code: None,
                    reason: Some(format!("worker spawn failed: {err}")),
                    worker_receipt_delivered: false,
                },
            );
            return;
        }
    };
    let pid = child.id();

    if let Ok(mut st) = shared.lock() {
        st.last_activity = Instant::now();
        st.running.insert(
            job.job_id.clone(),
            RunningJob {
                job_id: job.job_id.clone(),
                lease_id: job.lease_id.clone(),
                project: job.project.clone(),
                run_id: job.run_id.clone(),
                attempt_id: job.attempt_id.clone(),
                pid,
                assigned_gpus: job.assigned_gpu_indices.clone(),
                cpus: job.cpus,
                memory_gb: job.memory_gb,
                drain_grace_secs: job.drain_grace_seconds.unwrap_or(180),
                state: AgentJobState::Running,
                cancel_requested: false,
                cancel_sent_at: None,
                drain_requested: false,
                drain_sent_at: None,
            },
        );
    }

    post_state_with_retries(
        api_client,
        server,
        token,
        &job.job_id,
        &JobStateReport {
            session_id,
            lease_id: job.lease_id.clone(),
            state: AgentJobState::Running,
            exit_code: None,
            reason: None,
            worker_receipt_delivered: false,
        },
    );

    let waiter_client = api_client.clone();
    let waiter_server = server.to_owned();
    let waiter_token = token.to_owned();
    let waiter_shared = Arc::clone(shared);
    let waiter_work_root = work_root.to_path_buf();
    thread::spawn(move || {
        let status = child.wait();
        let (latest_session_id, was_cancel, was_drain, active_rel_paths) = {
            let Ok(mut st) = waiter_shared.lock() else {
                return;
            };
            let removed = st.running.remove(&job.job_id);
            st.last_activity = Instant::now();
            st.completed_jobs = st.completed_jobs.saturating_add(1);
            let active: BTreeSet<PathBuf> = st
                .running
                .values()
                .map(|r| {
                    PathBuf::from(&r.project)
                        .join(&r.run_id)
                        .join(&r.attempt_id)
                })
                .collect();
            (
                st.session_id.clone(),
                removed.as_ref().is_some_and(|r| r.cancel_requested),
                removed.as_ref().is_some_and(|r| r.drain_requested),
                active,
            )
        };

        let (final_state, exit_code, reason) = match status {
            Ok(es) if was_cancel => (
                AgentJobState::Cancelled,
                es.code(),
                Some("cancelled by server".into()),
            ),
            Ok(es) if was_drain => (
                AgentJobState::Preempted,
                es.code(),
                Some("graceful drain before session deadline".into()),
            ),
            Ok(es) if es.success() => (AgentJobState::Succeeded, es.code(), None),
            Ok(es) => (
                AgentJobState::Failed,
                es.code(),
                Some(format!("worker exited with status {es}")),
            ),
            Err(err) => (
                AgentJobState::Failed,
                None,
                Some(format!("waitpid error: {err}")),
            ),
        };

        eprintln!(
            "ml-exp-agent: finished {}/{}/{} -> {:?} (exit={:?})",
            job.project, job.run_id, job.attempt_id, final_state, exit_code
        );

        post_state_with_retries(
            &waiter_client,
            &waiter_server,
            &waiter_token,
            &job.job_id,
            &JobStateReport {
                session_id: latest_session_id,
                lease_id: job.lease_id,
                state: final_state,
                exit_code,
                reason,
                worker_receipt_delivered: true,
            },
        );

        if gc_policy.is_enabled() {
            gc_completed_runs(&waiter_work_root, &gc_policy, &active_rel_paths);
        }
    });
}

pub(super) fn post_exec_state_with_retries(
    client: &reqwest::blocking::Client,
    server: &str,
    token: &str,
    exec_id: &str,
    report: &ExecStateReport,
) {
    let url = format!("{server}/api/agent/v1/exec/{exec_id}/state");
    for attempt in 0..4u32 {
        match post_json::<_, ExecStateResponse>(client, &url, token, report) {
            Ok(_) => return,
            Err(ApiError::Unauthorized(_))
            | Err(ApiError::Conflict(_))
            | Err(ApiError::NotFound(_)) => return,
            Err(_) => {
                thread::sleep(Duration::from_millis(400 * u64::from(attempt + 1)));
            }
        }
    }
}
