//! Supervise one diagnostic command.
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_claimed_exec(
    ex: ClaimedExec,
    session_id: &str,
    runtime_map: &BTreeMap<String, PathBuf>,
    ambient_path: &str,
    server: &str,
    token: &str,
    work_root: &Path,
    api_client: &reqwest::blocking::Client,
) {
    let session_id = session_id.to_owned();
    let py_path = runtime_map
        .get(&ex.runtime_name)
        .or_else(|| runtime_map.get("host"))
        .cloned();
    let ambient_path = ambient_path.to_owned();
    let server = server.to_owned();
    let token = token.to_owned();
    let work_root = work_root.to_path_buf();
    let client = api_client.clone();

    thread::spawn(move || {
        eprintln!("ml-exp-agent: starting ephemeral exec {}", ex.exec_id);
        let exec_container = work_root.join("runs").join(".exec").join(&ex.exec_id);
        let attempt_root = exec_container.join("attempt-001");
        if let Err(err) = fs::create_dir_all(&attempt_root) {
            post_exec_state_with_retries(
                &client,
                &server,
                &token,
                &ex.exec_id,
                &ExecStateReport {
                    session_id,
                    lease_id: ex.lease_id,
                    state: AgentJobState::Failed,
                    exit_code: Some(1),
                    log_lines: vec![format!("failed to create exec workdir: {err}")],
                    replace_logs: false,
                },
            );
            return;
        }
        let _ = fs::set_permissions(&exec_container, fs::Permissions::from_mode(0o700));

        let mut extra_env: BTreeMap<String, String> = BTreeMap::new();
        let exec_dir = if let (Some(src_id), Some(code_url), Some(code_token)) = (
            ex.code_source_id.as_deref(),
            ex.code_url.as_deref(),
            ex.code_token.as_deref(),
        ) {
            let cancel = AtomicBool::new(false);
            match crate::cloud_code::deliver_ephemeral_code(
                code_url,
                code_token,
                &attempt_root,
                src_id,
                &cancel,
            ) {
                Ok(code_dir) => {
                    let _ = fs::set_permissions(&code_dir, fs::Permissions::from_mode(0o700));
                    let code_str = code_dir.to_string_lossy().into_owned();
                    extra_env.insert("SOURCE_DIR".into(), code_str.clone());
                    let py_path_env = match std::env::var("PYTHONPATH") {
                        Ok(prev) if !prev.is_empty() => format!("{code_str}:{prev}"),
                        _ => code_str,
                    };
                    extra_env.insert("PYTHONPATH".into(), py_path_env);
                    code_dir
                }
                Err(err) => {
                    post_exec_state_with_retries(
                        &client,
                        &server,
                        &token,
                        &ex.exec_id,
                        &ExecStateReport {
                            session_id,
                            lease_id: ex.lease_id,
                            state: AgentJobState::Failed,
                            exit_code: Some(1),
                            log_lines: vec![err],
                            replace_logs: false,
                        },
                    );
                    let _ = fs::remove_dir_all(&exec_container);
                    return;
                }
            }
        } else {
            attempt_root.clone()
        };
        let mounts_dir = exec_dir.join("mounted_runs");
        if let Err(err) = fs::create_dir_all(&mounts_dir) {
            post_exec_state_with_retries(
                &client,
                &server,
                &token,
                &ex.exec_id,
                &ExecStateReport {
                    session_id,
                    lease_id: ex.lease_id,
                    state: AgentJobState::Failed,
                    exit_code: Some(1),
                    log_lines: vec![format!("failed to create mounted_runs dir: {err}")],
                    replace_logs: false,
                },
            );
            let _ = fs::remove_dir_all(&exec_container);
            return;
        }
        for (alias, target) in &ex.mounted_runs {
            let link = mounts_dir.join(alias);
            let _ = fs::remove_file(&link);
            let _ = std::os::unix::fs::symlink(target, &link);
            let env_key: String = alias
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() {
                        c.to_ascii_uppercase()
                    } else {
                        '_'
                    }
                })
                .collect();
            extra_env.insert(format!("ML_EXP_MOUNT_{env_key}"), target.clone());
        }
        if !ex.mounted_runs.is_empty() {
            if let Ok(encoded) = serde_json::to_string(&ex.mounted_runs) {
                extra_env.insert("MOUNTED_RUNS_JSON".into(), encoded);
            }
        }
        extra_env.insert("PYTHONUNBUFFERED".into(), "1".into());
        if !ex.assigned_gpu_indices.is_empty() {
            let cuda_csv = ex
                .assigned_gpu_indices
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            extra_env.insert("CUDA_VISIBLE_DEVICES".into(), cuda_csv);
        } else {
            extra_env.insert("CUDA_VISIBLE_DEVICES".into(), String::new());
        }
        extra_env.insert("ML_EXP_EXECUTOR_KIND".into(), "agent".into());

        let mut argv = ex.command.clone();
        if let Some(script_src) = &ex.script {
            let sp = exec_dir.join("script.py");
            if let Err(err) = fs::write(&sp, script_src) {
                post_exec_state_with_retries(
                    &client,
                    &server,
                    &token,
                    &ex.exec_id,
                    &ExecStateReport {
                        session_id,
                        lease_id: ex.lease_id,
                        state: AgentJobState::Failed,
                        exit_code: Some(1),
                        log_lines: vec![format!("failed to write script.py: {err}")],
                        replace_logs: false,
                    },
                );
                let _ = fs::remove_dir_all(&exec_container);
                return;
            }
            extra_env.insert("ML_EXP_SCRIPT".into(), sp.to_string_lossy().into_owned());
            if argv.is_empty() {
                let python_bin = py_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "python3".into());
                argv = vec![python_bin, "-u".into(), sp.to_string_lossy().into_owned()];
            }
        }
        if argv.is_empty() {
            post_exec_state_with_retries(
                &client,
                &server,
                &token,
                &ex.exec_id,
                &ExecStateReport {
                    session_id,
                    lease_id: ex.lease_id,
                    state: AgentJobState::Failed,
                    exit_code: Some(2),
                    log_lines: vec!["ml-exp exec: no command or script provided".into()],
                    replace_logs: false,
                },
            );
            let _ = fs::remove_dir_all(&exec_container);
            return;
        }

        let mut cmd = Command::new(&argv[0]);
        cmd.args(&argv[1..]);
        cmd.current_dir(&exec_dir);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        if let Some(py) = &py_path {
            for (k, v) in runtime_env_overlay(py, &ambient_path) {
                cmd.env(k, v);
            }
        }
        for (k, v) in &extra_env {
            cmd.env(k, v);
        }
        for (k, v) in &ex.env {
            cmd.env(k, v);
        }
        unsafe {
            cmd.pre_exec(|| {
                if libc::setpgid(0, 0) != 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                post_exec_state_with_retries(
                    &client,
                    &server,
                    &token,
                    &ex.exec_id,
                    &ExecStateReport {
                        session_id,
                        lease_id: ex.lease_id,
                        state: AgentJobState::Failed,
                        exit_code: Some(127),
                        log_lines: vec![format!("failed to spawn '{}': {err}", argv[0])],
                        replace_logs: false,
                    },
                );
                let _ = fs::remove_dir_all(&exec_container);
                return;
            }
        };
        let pid = child.id();

        post_exec_state_with_retries(
            &client,
            &server,
            &token,
            &ex.exec_id,
            &ExecStateReport {
                session_id: session_id.clone(),
                lease_id: ex.lease_id.clone(),
                state: AgentJobState::Running,
                exit_code: None,
                log_lines: Vec::new(),
                replace_logs: false,
            },
        );

        let (tx, rx) = mpsc::channel::<String>();
        let out_handle = child.stdout.take().map(|out| {
            let tx = tx.clone();
            thread::spawn(move || {
                for line in BufReader::new(out).lines().map_while(Result::ok) {
                    if tx.send(line).is_err() {
                        break;
                    }
                }
            })
        });
        let err_handle = child.stderr.take().map(|err| {
            let tx = tx.clone();
            thread::spawn(move || {
                for line in BufReader::new(err).lines().map_while(Result::ok) {
                    if tx.send(line).is_err() {
                        break;
                    }
                }
            })
        });
        drop(tx);

        let deadline = Instant::now() + Duration::from_secs(ex.max_time_seconds.clamp(10, 3600));
        let mut timed_out = false;
        let mut pending: Vec<String> = Vec::new();
        let mut last_flush = Instant::now();
        let mut exit_status: Option<std::process::ExitStatus> = None;

        loop {
            while let Ok(line) = rx.try_recv() {
                pending.push(line);
                if pending.len() >= 64 {
                    break;
                }
            }
            if !pending.is_empty()
                && (pending.len() >= 64 || last_flush.elapsed() >= Duration::from_millis(500))
            {
                let batch = std::mem::take(&mut pending);
                post_exec_state_with_retries(
                    &client,
                    &server,
                    &token,
                    &ex.exec_id,
                    &ExecStateReport {
                        session_id: session_id.clone(),
                        lease_id: ex.lease_id.clone(),
                        state: AgentJobState::Running,
                        exit_code: None,
                        log_lines: batch,
                        replace_logs: false,
                    },
                );
                last_flush = Instant::now();
            }
            if exit_status.is_none() {
                match child.try_wait() {
                    Ok(Some(st)) => exit_status = Some(st),
                    Ok(None) => {
                        if Instant::now() >= deadline && !timed_out {
                            timed_out = true;
                            signal_process_group(pid, libc::SIGTERM);
                            thread::sleep(Duration::from_secs(2));
                            if pid_is_alive(pid) {
                                signal_process_group(pid, libc::SIGKILL);
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            if exit_status.is_some() {
                if let Some(h) = out_handle {
                    let _ = h.join();
                }
                if let Some(h) = err_handle {
                    let _ = h.join();
                }
                while let Ok(line) = rx.try_recv() {
                    pending.push(line);
                }
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }

        let (final_state, exit_code) = if timed_out {
            pending.push(format!(
                "[ml-exp exec] timed out after {}s",
                ex.max_time_seconds
            ));
            (AgentJobState::Timeout, Some(124))
        } else if let Some(st) = exit_status {
            if st.success() {
                (AgentJobState::Succeeded, Some(0))
            } else {
                (AgentJobState::Failed, Some(st.code().unwrap_or(1)))
            }
        } else {
            (AgentJobState::Failed, Some(1))
        };

        post_exec_state_with_retries(
            &client,
            &server,
            &token,
            &ex.exec_id,
            &ExecStateReport {
                session_id,
                lease_id: ex.lease_id,
                state: final_state,
                exit_code,
                log_lines: pending,
                replace_logs: false,
            },
        );
        let _ = fs::remove_dir_all(&exec_container);
    });
}

#[cfg(test)]
mod tests;
