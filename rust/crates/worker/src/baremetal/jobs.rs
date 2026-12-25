//! Submit, observe and cancel a job.
use super::*;

/// Invoked as `sbatch_program` by `ledger.rs`.
/// Reads the frozen `LaunchPlan` JSON from `plan_bytes`, allocates free NPUs,
/// starts a detached Ascend Docker container, and returns the numeric `job_id`.
pub fn submit(
    cfg: &DriverConfig,
    job_name: &str,
    comment: &str,
    plan_bytes: &[u8],
    cancelled: &AtomicBool,
) -> io::Result<String> {
    cfg.validate()?;
    let plan = LaunchPlan::decode(plan_bytes)
        .map_err(|e| io::Error::other(format!("invalid baremetal launch plan: {e}")))?;
    let (dir, _lock) = lock_state(cfg, false)?;
    let mut state = read_state(&dir)?;
    let _ = reconcile_leases(cfg, &mut state, cancelled);
    remove_old_containers(cfg, &mut state, cancelled);

    verify_docker_image(cfg, &plan.image, &plan.image_id, cancelled)?;
    let inventory = query_npu_smi(cfg, cancelled)?;
    let leased: BTreeSet<u32> = state.leases.keys().copied().collect();
    let chosen_npus = select_free_npus(
        &inventory,
        cfg.allowed_npu_ids.as_deref(),
        &leased,
        plan.npus,
        cfg.hbm_busy_threshold_mb,
    )
    .map_err(|_| io::Error::other("insufficient free Ascend NPUs"))?;

    let job_id = state.next_job_id.to_string();
    state.next_job_id = state
        .next_job_id
        .checked_add(1)
        .ok_or_else(|| io::Error::other("job_id overflow"))?;
    let container_name = format!("ml-expd-job-{job_id}");
    let npu_csv = chosen_npus
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let now = OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .map_err(|_| io::Error::other("clock format"))?;

    let record = JobRecord {
        job_id: job_id.clone(),
        container_name: container_name.clone(),
        container_id: None,
        job_name: job_name.to_owned(),
        comment: comment.to_owned(),
        partition: cfg.partition.clone(),
        npu_ids: chosen_npus.clone(),
        cpus: plan.cpus,
        memory_gb: plan.memory_gb,
        created_at: now,
        cancel_requested: false,
        terminal: None,
    };

    // Reserve leases durably before launching the container.
    for &npu in &chosen_npus {
        state.leases.insert(npu, job_id.clone());
    }
    state.jobs.insert(job_id.clone(), record.clone());
    write_state(&dir, &state)?;

    let mut args: Vec<String> = vec![
        "run".into(),
        "-d".into(),
        "--name".into(),
        container_name.clone(),
        "--label".into(),
        format!("{LABEL_JOB_ID}={job_id}"),
        "--label".into(),
        format!("{LABEL_JOB_NAME}={job_name}"),
        "--label".into(),
        format!("{LABEL_COMMENT}={comment}"),
        "--label".into(),
        format!("{LABEL_PARTITION}={}", cfg.partition),
        "--label".into(),
        format!("{LABEL_NPU_IDS}={npu_csv}"),
        "--network".into(),
        cfg.network_mode.clone(),
        "--ipc".into(),
        cfg.ipc_mode.clone(),
    ];
    if let Some(shm) = &cfg.shm_size {
        args.extend(["--shm-size".into(), shm.clone()]);
    }
    if cfg.privileged {
        args.push("--privileged".into());
    } else {
        for &npu in &chosen_npus {
            args.extend(["--device".into(), format!("/dev/davinci{npu}")]);
        }
        args.extend([
            "--device".into(),
            "/dev/davinci_manager".into(),
            "--device".into(),
            "/dev/hisi_hdc".into(),
        ]);
    }
    if cfg.enforce_resource_limits {
        args.extend(["--cpus".into(), plan.cpus.to_string()]);
        if let Some(mem_gb) = plan.memory_gb {
            args.extend(["--memory".into(), format!("{mem_gb}g")]);
        }
    }
    args.extend([
        "-e".into(),
        format!("ASCEND_RT_VISIBLE_DEVICES={npu_csv}"),
        "-e".into(),
        format!("ASCEND_VISIBLE_DEVICES={npu_csv}"),
    ]);
    for (k, v) in &cfg.extra_env {
        args.extend(["-e".into(), format!("{k}={v}")]);
    }
    for bind in &cfg.host_binds {
        args.extend(["-v".into(), bind.clone()]);
    }
    args.extend([
        "-v".into(),
        format!("{}:{}", plan.mount_root, plan.mount_root),
    ]);
    for ds_root in &plan.dataset_roots {
        args.extend(["-v".into(), format!("{ds_root}:{ds_root}:ro")]);
    }
    let verify_cmd = build_container_verify_command(&plan)?;
    args.extend([
        "-w".into(),
        plan.workdir.clone(),
        "--entrypoint".into(),
        "/bin/sh".into(),
        plan.image.clone(),
        "-c".into(),
        verify_cmd,
    ]);

    let outcome = run_tool(
        &cfg.docker_program,
        &args,
        &cfg.state_root,
        Duration::from_secs(60),
        cancelled,
    )?;
    if outcome.exit_code != Some(0) || outcome.timed_out || outcome.cancelled {
        match after_failed_run(cfg, &record, &outcome) {
            Left::Started => return Ok(job_id),
            Left::Nothing => {
                state.leases.retain(|_, v| v != &job_id);
                state.jobs.remove(&job_id);
                let _ = write_state(&dir, &state);
            }
            // The saved lease and record stay. The next reconciliation settles them.
            Left::Unknown => {}
        }
        return Err(io::Error::other("docker run failed"));
    }

    let container_id = String::from_utf8_lossy(&outcome.stdout.bytes)
        .trim()
        .to_owned();
    if let Some(slot) = state.jobs.get_mut(&job_id) {
        slot.container_id = (!container_id.is_empty()).then_some(container_id);
    }
    write_state(&dir, &state)?;
    Ok(job_id)
}

pub(super) struct ObservedJob {
    pub(super) record: JobRecord,
    pub(super) raw_state: String,
    pub(super) elapsed: String,
    pub(super) exit_code: String,
    pub(super) terminal: bool,
}

pub(super) fn observe_record(
    cfg: &DriverConfig,
    dir: &Directory,
    state: &mut State,
    job_id: &str,
    cancelled: &AtomicBool,
) -> io::Result<Option<ObservedJob>> {
    let Some(record) = state.jobs.get(job_id).cloned() else {
        return Ok(None);
    };
    if let Some(term) = &record.terminal {
        return Ok(Some(ObservedJob {
            record: record.clone(),
            raw_state: term.raw_state.clone(),
            elapsed: term.elapsed.clone(),
            exit_code: term.exit_code.clone(),
            terminal: true,
        }));
    }
    let Some(inspected) = inspect_container(cfg, &record.container_name, cancelled)? else {
        // Container disappeared without prior terminal record.
        let term = TerminalRecord {
            raw_state: if record.cancel_requested {
                "CANCELLED".into()
            } else {
                "FAILED".into()
            },
            elapsed: "00:00:00".into(),
            exit_code: "1:0".into(),
        };
        if let Some(slot) = state.jobs.get_mut(job_id) {
            slot.terminal = Some(term.clone());
        }
        state.leases.retain(|_, v| v != job_id);
        write_state(dir, state)?;
        return Ok(Some(ObservedJob {
            record,
            raw_state: term.raw_state,
            elapsed: term.elapsed,
            exit_code: term.exit_code,
            terminal: true,
        }));
    };
    if !owns(&record, &inspected) {
        return Err(io::Error::other("container ownership labels mismatch"));
    }
    let (raw_state, elapsed, exit_code, terminal) = classify_container(&record, &inspected);
    if terminal {
        if let Some(slot) = state.jobs.get_mut(job_id) {
            slot.terminal = Some(TerminalRecord {
                raw_state: raw_state.clone(),
                elapsed: elapsed.clone(),
                exit_code: exit_code.clone(),
            });
        }
        state.leases.retain(|_, v| v != job_id);
        write_state(dir, state)?;
    }
    Ok(Some(ObservedJob {
        record,
        raw_state,
        elapsed,
        exit_code,
        terminal,
    }))
}

/// Emits one exact `sacct -X -n -P -o JobIDRaw,JobName,Comment,Partition,State,Elapsed,ExitCode` row.
pub fn observe_sacct(
    cfg: &DriverConfig,
    job_id: &str,
    cancelled: &AtomicBool,
) -> io::Result<String> {
    cfg.validate()?;
    let (dir, _lock) = lock_state(cfg, false)?;
    let mut state = read_state(&dir)?;
    let Some(observed) = observe_record(cfg, &dir, &mut state, job_id, cancelled)? else {
        return Ok(String::new());
    };
    Ok(format!(
        "{}|{}|{}|{}|{}|{}|{}\n",
        observed.record.job_id,
        observed.record.job_name,
        observed.record.comment,
        observed.record.partition,
        observed.raw_state,
        observed.elapsed,
        observed.exit_code
    ))
}

/// Emits one exact `squeue -h -o %i|%j|%k|%P|%T|%M|0:0|%R` row if the container is active.
pub fn observe_squeue(
    cfg: &DriverConfig,
    job_id: &str,
    cancelled: &AtomicBool,
) -> io::Result<String> {
    cfg.validate()?;
    let (dir, _lock) = lock_state(cfg, false)?;
    let mut state = read_state(&dir)?;
    let Some(observed) = observe_record(cfg, &dir, &mut state, job_id, cancelled)? else {
        return Ok(String::new());
    };
    if observed.terminal {
        return Ok(String::new());
    }
    let ObservedJob {
        record,
        raw_state,
        elapsed,
        ..
    } = observed;
    Ok(format!(
        "{}|{}|{}|{}|{}|{}|0:0|None\n",
        record.job_id, record.job_name, record.comment, record.partition, raw_state, elapsed
    ))
}

/// Stops the Docker container for `job_id`, marks cancel intent, and releases its NPU lease.
/// Falls back to `docker kill` if `docker stop -t 5` fails, times out, or leaves the container running.
pub fn cancel(cfg: &DriverConfig, job_id: &str, cancelled: &AtomicBool) -> io::Result<()> {
    cfg.validate()?;
    let (dir, _lock) = lock_state(cfg, false)?;
    let mut state = read_state(&dir)?;
    let Some(record) = state.jobs.get_mut(job_id) else {
        return Ok(());
    };
    record.cancel_requested = true;
    let container_name = record.container_name.clone();
    write_state(&dir, &state)?;

    let _ = run_tool(
        &cfg.docker_program,
        &[
            "stop".into(),
            "-t".into(),
            "5".into(),
            container_name.clone(),
        ],
        &cfg.state_root,
        Duration::from_secs(10),
        cancelled,
    );

    let still_active =
        |status: &str| matches!(status, "running" | "restarting" | "paused" | "created");
    if let Ok(Some(inspected)) = inspect_container(cfg, &container_name, cancelled) {
        if still_active(inspected.status.as_str()) {
            let _ = run_tool(
                &cfg.docker_program,
                &["kill".into(), container_name.clone()],
                &cfg.state_root,
                Duration::from_secs(10),
                cancelled,
            );
            for _ in 0..10 {
                match inspect_container(cfg, &container_name, cancelled) {
                    Ok(Some(after)) if still_active(after.status.as_str()) => {
                        std::thread::sleep(Duration::from_millis(200));
                    }
                    _ => break,
                }
            }
        }
    }

    if let Some(observed) = observe_record(cfg, &dir, &mut state, job_id, cancelled)? {
        if !observed.terminal {
            return Err(io::Error::other(format!(
                "container {container_name} is still {} after docker stop + kill",
                observed.raw_state
            )));
        }
    }
    Ok(())
}

pub(super) fn read_host_cpus() -> u64 {
    std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(1)
}

pub(super) fn read_host_memory_bytes() -> u64 {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            if let Some(kb) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
            {
                return kb.saturating_mul(1024);
            }
        }
    }
    0
}
