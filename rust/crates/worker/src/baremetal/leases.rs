//! Reconcile containers with device leases.
use super::*;

pub(super) fn inspect_container(
    cfg: &DriverConfig,
    container_name: &str,
    cancelled: &AtomicBool,
) -> io::Result<Option<ContainerInspect>> {
    let format = format!(
        "{{{{.State.Status}}}}|{{{{.State.ExitCode}}}}|{{{{.State.OOMKilled}}}}|{{{{.State.StartedAt}}}}|{{{{.State.FinishedAt}}}}|{{{{index .Config.Labels \"{LABEL_JOB_ID}\"}}}}|{{{{index .Config.Labels \"{LABEL_JOB_NAME}\"}}}}|{{{{index .Config.Labels \"{LABEL_COMMENT}\"}}}}|{{{{index .Config.Labels \"{LABEL_PARTITION}\"}}}}"
    );
    let args = vec![
        "inspect".into(),
        "--type".into(),
        "container".into(),
        "--format".into(),
        format,
        container_name.into(),
    ];
    let outcome = run_tool(
        &cfg.docker_program,
        &args,
        &cfg.state_root,
        Duration::from_secs(10),
        cancelled,
    )?;
    if outcome.timed_out || outcome.cancelled {
        return Err(io::Error::other("docker inspect timed out"));
    }
    if outcome.exit_code != Some(0) {
        return Ok(None);
    }
    let text = String::from_utf8(outcome.stdout.bytes)
        .map_err(|_| io::Error::other("invalid docker inspect output"))?;
    let parts: Vec<&str> = text.trim_end_matches(['\r', '\n']).split('|').collect();
    if parts.len() != 9 {
        return Err(io::Error::other("malformed docker inspect fields"));
    }
    let exit_code = parts[1]
        .parse::<i32>()
        .map_err(|_| io::Error::other("invalid container exit code"))?;
    let oom_killed = parts[2] == "true";
    Ok(Some(ContainerInspect {
        status: parts[0].to_owned(),
        exit_code,
        oom_killed,
        started_at: parts[3].to_owned(),
        finished_at: parts[4].to_owned(),
        label_job_id: parts[5].to_owned(),
        label_job_name: parts[6].to_owned(),
        label_comment: parts[7].to_owned(),
        label_partition: parts[8].to_owned(),
    }))
}

pub(super) fn parse_rfc3339_secs(raw: &str) -> Option<i64> {
    if raw.is_empty() || raw.starts_with("0001-01-01") {
        return None;
    }
    OffsetDateTime::parse(raw, &Rfc3339)
        .ok()
        .map(|dt| dt.unix_timestamp())
}

pub(super) fn format_elapsed(started_at: &str, finished_at: &str) -> String {
    let Some(start) = parse_rfc3339_secs(started_at) else {
        return "00:00:00".into();
    };
    let end = parse_rfc3339_secs(finished_at)
        .unwrap_or_else(|| OffsetDateTime::now_utc().unix_timestamp());
    let secs = (end - start).max(0) as u64;
    let hours = secs / 3600;
    let minutes = (secs % 3600) / 60;
    let seconds = secs % 60;
    format!("{hours:02}:{minutes:02}:{seconds:02}")
}

pub(super) fn classify_container(
    record: &JobRecord,
    inspected: &ContainerInspect,
) -> (String, String, String, bool) {
    let elapsed = format_elapsed(&inspected.started_at, &inspected.finished_at);
    let code = inspected.exit_code.max(0);
    match inspected.status.as_str() {
        "created" => ("PENDING".into(), "00:00:00".into(), "0:0".into(), false),
        "running" | "restarting" | "paused" => ("RUNNING".into(), elapsed, "0:0".into(), false),
        "exited" | "dead" | "removing" => {
            let (raw_state, exit_str) = if record.cancel_requested {
                ("CANCELLED".into(), format!("{code}:0"))
            } else if inspected.oom_killed {
                ("OUT_OF_MEMORY".into(), format!("{code}:0"))
            } else if code == 0 {
                ("COMPLETED".into(), "0:0".into())
            } else {
                ("FAILED".into(), format!("{code}:0"))
            };
            (raw_state, elapsed, exit_str, true)
        }
        _ => ("UNKNOWN".into(), elapsed, format!("{code}:0"), false),
    }
}

/// Reconcile every leased job against live Docker status, releasing leases of
/// any container that has already exited or disappeared.
pub(super) fn reconcile_leases(
    cfg: &DriverConfig,
    state: &mut State,
    cancelled: &AtomicBool,
) -> bool {
    let leased_jobs: BTreeSet<String> = state.leases.values().cloned().collect();
    let mut changed = false;
    for job_id in leased_jobs {
        let Some(record) = state.jobs.get(&job_id).cloned() else {
            state.leases.retain(|_, v| v != &job_id);
            changed = true;
            continue;
        };
        if record.terminal.is_some() {
            state.leases.retain(|_, v| v != &job_id);
            changed = true;
            continue;
        }
        match inspect_container(cfg, &record.container_name, cancelled) {
            Ok(Some(inspected)) => {
                let (raw_state, elapsed, exit_code, terminal) =
                    classify_container(&record, &inspected);
                if terminal {
                    if let Some(slot) = state.jobs.get_mut(&job_id) {
                        slot.terminal = Some(TerminalRecord {
                            raw_state,
                            elapsed,
                            exit_code,
                        });
                    }
                    state.leases.retain(|_, v| v != &job_id);
                    changed = true;
                }
            }
            Ok(None) => {
                // Container disappeared externally; release its lease so NPUs are not stuck.
                if let Some(slot) = state.jobs.get_mut(&job_id) {
                    slot.terminal = Some(TerminalRecord {
                        raw_state: if slot.cancel_requested {
                            "CANCELLED".into()
                        } else {
                            "FAILED".into()
                        },
                        elapsed: "00:00:00".into(),
                        exit_code: "1:0".into(),
                    });
                }
                state.leases.retain(|_, v| v != &job_id);
                changed = true;
            }
            Err(_) => {
                // Conservative: keep lease if docker inspect temporarily failed.
            }
        }
    }
    changed
}

/// Called by `slurm-helper` BEFORE `ledger.rs` commits `START`.
/// Rejecting here when NPUs are busy or the image is absent prevents false
/// `RECONCILE_REQUIRED` actions.
pub fn preflight_submit(
    cfg: &DriverConfig,
    helper_root: &Path,
    request: &helper::Request,
    cancelled: &AtomicBool,
) -> Result<(), helper::Rejection> {
    let intent = request.intent();
    let script_path = helper_root
        .join(&intent.scope.project)
        .join("runs")
        .join(&intent.scope.run_id)
        .join(format!(".submission-{}", intent.scope.attempt_id))
        .join("job.sbatch");
    let Ok(bytes) = std::fs::read(&script_path) else {
        // Missing ledger will be handled by `slurm::Helper` directly.
        return Ok(());
    };
    if helper::sha256_bytes(&bytes) != intent.script_sha256 {
        return Ok(());
    }
    let Ok(plan) = LaunchPlan::decode(&bytes) else {
        return Err(helper::Rejection::UnsupportedOperation);
    };
    let Ok((dir, _lock)) = lock_state(cfg, false) else {
        return Err(helper::Rejection::CapacityFull);
    };
    let Ok(mut state) = read_state(&dir) else {
        return Err(helper::Rejection::CapacityFull);
    };
    if reconcile_leases(cfg, &mut state, cancelled) {
        let _ = write_state(&dir, &state);
    }
    if verify_docker_image(cfg, &plan.image, &plan.image_id, cancelled).is_err() {
        return Err(helper::Rejection::UnsupportedOperation);
    }
    let Ok(inventory) = query_npu_smi(cfg, cancelled) else {
        return Err(helper::Rejection::CapacityFull);
    };
    let leased: BTreeSet<u32> = state.leases.keys().copied().collect();
    select_free_npus(
        &inventory,
        cfg.allowed_npu_ids.as_deref(),
        &leased,
        plan.npus,
        cfg.hbm_busy_threshold_mb,
    )
    .map(|_| ())
    .map_err(|_| helper::Rejection::CapacityFull)
}

pub(super) fn build_container_verify_command(plan: &LaunchPlan) -> io::Result<String> {
    let attempt_path = format!("{}/attempt.json", plan.attempt_dir);
    let mut script = format!(
        "set -eu\nif ! printf '%s  %s\\n' {} {} | sha256sum --check --status; then\n  printf '%s\\n' 'ML_EXPD_STAGING=FAILED code=ATTEMPT_VERIFICATION_FAILED' >&2\n  exit 78\nfi\nprintf '%s\\n' ML_EXPD_STAGING=READY\n",
        slurm::shell_quote(&plan.attempt_sha256[7..])
            .map_err(|_| io::Error::other("invalid attempt hash"))?,
        slurm::shell_quote(&attempt_path).map_err(|_| io::Error::other("invalid attempt path"))?,
    );
    if let Some(worker_sha) = &plan.worker_sha256 {
        script.push_str(&format!(
            "if ! printf '%s  %s\\n' {} {} | sha256sum --check --status; then\n  printf '%s\\n' 'ML_EXPD_WORKER=FAILED code=WORKER_VERIFICATION_FAILED' >&2\n  exit 78\nfi\nprintf '%s\\n' ML_EXPD_WORKER=VERIFIED\n",
            slurm::shell_quote(&worker_sha[7..])
                .map_err(|_| io::Error::other("invalid worker hash"))?,
            slurm::shell_quote(&plan.worker_path)
                .map_err(|_| io::Error::other("invalid worker path"))?,
        ));
    }
    let exec_cmd =
        slurm::shell_join(&plan.command).map_err(|_| io::Error::other("invalid launch command"))?;
    script.push_str(&format!("exec {exec_cmd}\n"));
    Ok(script)
}
