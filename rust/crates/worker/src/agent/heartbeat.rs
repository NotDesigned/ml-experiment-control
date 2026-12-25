//! Heartbeats, deadline drains and cancellation.
use super::*;

/// Reports this host, drains before a deadline and enforces cancellation.
pub(super) struct Heartbeat {
    pub(super) stop: Arc<AtomicBool>,
    pub(super) reexec: Arc<AtomicBool>,
    pub(super) shared: Arc<Mutex<SharedState>>,
    pub(super) client: reqwest::blocking::Client,
    pub(super) server: String,
    pub(super) token: String,
    pub(super) work_root: PathBuf,
    pub(super) allow_gpus: Option<BTreeSet<u32>>,
    pub(super) tpu_model: Option<String>,
    pub(super) vram_threshold_mb: u64,
    pub(super) min_free_vram_mb: Option<u64>,
    pub(super) gc_policy: GcPolicy,
    pub(super) session_deadline_unix: Option<i64>,
    pub(super) started_at: Instant,
}

impl Heartbeat {
    pub(super) fn run(self) {
        let Self {
            stop: hb_stop,
            reexec: hb_reexec,
            shared: hb_shared,
            client: hb_client,
            server: hb_server,
            token: hb_token,
            work_root: hb_work_root,
            allow_gpus: hb_allow_gpus,
            tpu_model: hb_tpu_model,
            vram_threshold_mb: hb_vram_thresh,
            min_free_vram_mb: hb_min_free_vram_mb,
            gc_policy: hb_gc_policy,
            session_deadline_unix,
            started_at,
        } = self;
        let mut last_periodic_gc = Instant::now();
        while !hb_stop.load(Ordering::Relaxed) {
            let interval = hb_shared
                .lock()
                .map(|s| s.heartbeat_interval_secs)
                .unwrap_or(15);
            // Sleep in 500ms slices so SIGTERM wakes quickly.
            let end = Instant::now() + Duration::from_secs(interval);
            while Instant::now() < end && !hb_stop.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(500));
            }
            if hb_stop.load(Ordering::Relaxed) {
                break;
            }
            if hb_reexec.swap(false, Ordering::Relaxed) {
                if let Ok(mut st) = hb_shared.lock() {
                    if !st.reexec_on_drain {
                        eprintln!(
                            "ml-exp-agent: received SIGUSR2 graceful upgrade signal; draining active jobs before in-place exec()"
                        );
                    }
                    st.local_draining = true;
                    st.reexec_on_drain = true;
                }
            }
            if hb_gc_policy.is_enabled() && last_periodic_gc.elapsed() >= Duration::from_secs(600) {
                let active_paths: BTreeSet<PathBuf> = hb_shared
                    .lock()
                    .map(|st| {
                        st.running
                            .values()
                            .map(|r| {
                                PathBuf::from(&r.project)
                                    .join(&r.run_id)
                                    .join(&r.attempt_id)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                gc_completed_runs(&hb_work_root, &hb_gc_policy, &active_paths);
                last_periodic_gc = Instant::now();
            }
            let now_unix = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs() as i64;
            let secs_until_deadline =
                session_deadline_unix.map(|d| d.saturating_sub(now_unix).max(0) as u64);

            let gpu_samples = probe_accelerators(hb_allow_gpus.as_ref(), hb_tpu_model.as_deref());
            let (_, disk_avail_bytes) = probe_disk_bytes(&hb_work_root);

            let (session_id, req, to_kill_sigkill) = {
                let Ok(mut st) = hb_shared.lock() else {
                    continue;
                };
                if st.need_reregister || st.fatal_disconnect {
                    continue;
                }
                // Proactive Colab deadline drain check:
                if let Some(rem) = secs_until_deadline {
                    let max_grace = st
                        .running
                        .values()
                        .map(|r| r.drain_grace_secs)
                        .max()
                        .unwrap_or(180);
                    if rem <= max_grace + 60 {
                        if !st.local_draining {
                            eprintln!(
                                "ml-exp-agent: session deadline in {rem}s; initiating graceful drain"
                            );
                            st.local_draining = true;
                        }
                        for job in st.running.values_mut() {
                            if !job.drain_requested {
                                job.drain_requested = true;
                                job.drain_sent_at = Some(Instant::now());
                                eprintln!(
                                    "ml-exp-agent: sending SIGUSR1 drain to job {} (pid={})",
                                    job.job_id, job.pid
                                );
                                signal_process_group(job.pid, libc::SIGUSR1);
                            } else if job.drain_sent_at.is_some_and(|t| {
                                t.elapsed() > Duration::from_secs(job.drain_grace_secs)
                            }) && job.cancel_sent_at.is_none()
                            {
                                job.cancel_sent_at = Some(Instant::now());
                                eprintln!(
                                    "ml-exp-agent: drain grace elapsed for {}; sending SIGTERM",
                                    job.job_id
                                );
                                signal_process_group(job.pid, libc::SIGTERM);
                            }
                        }
                    }
                }

                // Escalate to SIGKILL for children that do not end after a stop.
                let mut sigkill_pids = Vec::new();
                for job in st.running.values() {
                    if job
                        .cancel_sent_at
                        .is_some_and(|t| t.elapsed() > stop_grace(&hb_work_root, job))
                        && pid_is_alive(job.pid)
                    {
                        sigkill_pids.push(job.pid);
                    }
                }

                let mut leased_gpu_to_job: BTreeMap<u32, String> = BTreeMap::new();
                let mut active_leases = Vec::new();
                for job in st.running.values() {
                    for &g in &job.assigned_gpus {
                        leased_gpu_to_job.insert(g, job.job_id.clone());
                    }
                    active_leases.push(ActiveLeaseReport {
                        job_id: job.job_id.clone(),
                        lease_id: job.lease_id.clone(),
                        state: job.state,
                        pid_alive: pid_is_alive(job.pid),
                    });
                }
                for (exec_id, gpus) in &st.execs {
                    leased_gpu_to_job.extend(gpus.iter().map(|gpu| (*gpu, exec_id.clone())));
                }

                let gpu_hbs: Vec<GpuHeartbeat> = gpu_samples
                    .iter()
                    .map(|g| {
                        let leased = leased_gpu_to_job.get(&g.index).cloned();
                        let external_busy = leased.is_none()
                            && gpu_is_externally_busy(g, hb_vram_thresh, hb_min_free_vram_mb);
                        GpuHeartbeat {
                            index: g.index,
                            memory_used_mb: g.memory_used_mb,
                            memory_free_mb: g.memory_free_mb,
                            utilization_pct: g.utilization_pct,
                            external_busy,
                            leased_by_job_id: leased,
                        }
                    })
                    .collect();

                let sid = st.session_id.clone();
                let req = HeartbeatRequest {
                    session_id: sid.clone(),
                    draining: st.local_draining,
                    uptime_secs: started_at.elapsed().as_secs(),
                    seconds_until_deadline: secs_until_deadline,
                    gpus: gpu_hbs,
                    disk_avail_bytes,
                    active_leases,
                };
                (sid, req, sigkill_pids)
            };

            for pid in to_kill_sigkill {
                signal_process_group(pid, libc::SIGKILL);
            }

            let url = format!("{hb_server}/api/agent/v1/heartbeat");
            match post_json::<_, HeartbeatResponse>(&hb_client, &url, &hb_token, &req) {
                Ok(Some(resp)) => {
                    if let Ok(mut st) = hb_shared.lock() {
                        if st.session_id != session_id {
                            continue;
                        }
                        st.server_draining = resp.executor_draining;
                        // Keep heartbeats and cancellation running during a slow download.
                        // A remote upgrade must never trigger a plain local drain exit.
                        st.upgrade_pending = resp.upgrade_requested;
                        if resp.disconnect {
                            eprintln!(
                                "ml-exp-agent: server requested disconnect; will re-register if token active"
                            );
                            st.need_reregister = true;
                        }
                        for jid in resp.cancel_job_ids {
                            if let Some(job) = st.running.get_mut(&jid) {
                                if !job.cancel_requested {
                                    job.cancel_requested = true;
                                    job.cancel_sent_at = Some(Instant::now());
                                    eprintln!(
                                        "ml-exp-agent: cancelling job {} (pid={})",
                                        jid, job.pid
                                    );
                                    signal_process_group(job.pid, libc::SIGTERM);
                                }
                            }
                        }
                        for jid in resp.drain_job_ids {
                            if let Some(job) = st.running.get_mut(&jid) {
                                if !job.drain_requested {
                                    job.drain_requested = true;
                                    job.drain_sent_at = Some(Instant::now());
                                    eprintln!(
                                        "ml-exp-agent: draining job {} (pid={}) via SIGUSR1",
                                        jid, job.pid
                                    );
                                    signal_process_group(job.pid, libc::SIGUSR1);
                                }
                            }
                        }
                    }
                }
                Err(ApiError::Unauthorized(msg)) => {
                    eprintln!("ml-exp-agent: token revoked or invalid ({msg}); shutting down");
                    if let Ok(mut st) = hb_shared.lock() {
                        st.fatal_disconnect = true;
                    }
                    hb_stop.store(true, Ordering::Relaxed);
                    break;
                }
                Err(ApiError::NotFound(_)) | Err(ApiError::Conflict(_)) => {
                    if let Ok(mut st) = hb_shared.lock() {
                        st.need_reregister = true;
                    }
                }
                Err(err) => {
                    eprintln!("ml-exp-agent: heartbeat warning: {err}");
                }
                Ok(None) => {}
            }
        }
    }
}

/// Ask the remaining children to stop and wait briefly. A rented machine goes when the
/// agent ends, so there the wait lasts while a job delivers what training left.
pub(super) fn stop_children(shared: &Mutex<SharedState>, work_root: &Path, ephemeral: bool) {
    let remaining_pids: Vec<u32> = shared
        .lock()
        .map(|st| st.running.values().map(|r| r.pid).collect())
        .unwrap_or_default();
    for pid in remaining_pids {
        signal_process_group(pid, libc::SIGTERM);
    }
    let stopped = Instant::now();
    let mut told = false;
    loop {
        let grace = shared.lock().ok().and_then(|st| {
            let jobs = st.running.values();
            if ephemeral {
                jobs.map(|job| stop_grace(work_root, job)).max()
            } else {
                jobs.map(|_| Duration::from_secs(15)).max()
            }
        });
        if grace.is_none_or(|grace| stopped.elapsed() >= grace) {
            break;
        }
        if !told && stopped.elapsed() >= Duration::from_secs(15) {
            told = true;
            eprintln!("ml-exp-agent: waiting for a stopped job to deliver its results");
        }
        thread::sleep(Duration::from_millis(250));
    }
}

/// When this machine goes. An upgrade restarts the agent but not the session: `inherited` is
/// what the agent before it left in its environment.
pub(super) fn session_deadline(
    hours: Option<f64>,
    now_unix: i64,
    inherited: Option<&str>,
) -> Option<i64> {
    let hours = hours.filter(|h| *h > 0.0 && h.is_finite())?;
    inherited
        .and_then(|deadline| deadline.parse().ok())
        .or(Some(now_unix + (hours * 3600.0) as i64))
}

/// The upgraded binary in the place of this process.
pub(super) fn upgraded(
    self_exe: &Path,
    saved_argv: &[OsString],
    deadline_unix: Option<i64>,
) -> Command {
    let mut cmd = Command::new(self_exe);
    cmd.args(saved_argv.iter().skip(1));
    if let Some(deadline) = deadline_unix {
        cmd.env(DEADLINE_ENV, deadline.to_string());
    }
    cmd
}

/// Replace this process with the upgraded binary. Returns only on failure.
pub(super) fn exec_in_place(
    self_exe: &Path,
    saved_argv: &[OsString],
    deadline_unix: Option<i64>,
) -> String {
    let err = upgraded(self_exe, saved_argv, deadline_unix).exec();
    format!("in-place exec() of {} failed: {err}", self_exe.display())
}
