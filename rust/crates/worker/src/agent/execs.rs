//! Supervise one diagnostic command.
use super::*;

/// How a command ended, with the lines that were not reported yet.
struct Ended {
    state: AgentJobState,
    exit_code: i32,
    lines: Vec<String>,
}
fn failed(exit_code: i32, message: String) -> Ended {
    Ended {
        state: AgentJobState::Failed,
        exit_code,
        lines: vec![message],
    }
}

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
    let python = runtime_map
        .get(&ex.runtime_name)
        .or_else(|| runtime_map.get("host"))
        .cloned();
    let ambient_path = ambient_path.to_owned();
    let server = server.to_owned();
    let token = token.to_owned();
    let container = work_root.join("runs").join(".exec").join(&ex.exec_id);
    let client = api_client.clone();

    thread::spawn(move || {
        eprintln!("ml-exp-agent: starting ephemeral exec {}", ex.exec_id);
        let report = |state, exit_code, log_lines| {
            post_exec_state_with_retries(
                &client,
                &server,
                &token,
                &ex.exec_id,
                &ExecStateReport {
                    session_id: session_id.clone(),
                    lease_id: ex.lease_id.clone(),
                    state,
                    exit_code,
                    log_lines,
                    replace_logs: false,
                },
            );
        };
        let running = |lines| report(AgentJobState::Running, None, lines);
        let ended = prepare(&ex, python.as_deref(), &ambient_path, &container)
            .and_then(|command| supervise(command, ex.max_time_seconds, &running))
            .unwrap_or_else(|ended| ended);
        report(ended.state, Some(ended.exit_code), ended.lines);
        let _ = fs::remove_dir_all(&container);
    });
}

/// The command in a directory of its own, with its code, mounts and environment.
fn prepare(
    ex: &ClaimedExec,
    python: Option<&Path>,
    ambient_path: &str,
    container: &Path,
) -> Result<Command, Ended> {
    let attempt_root = container.join("attempt-001");
    fs::create_dir_all(&attempt_root)
        .map_err(|err| failed(1, format!("failed to create exec workdir: {err}")))?;
    let _ = fs::set_permissions(container, fs::Permissions::from_mode(0o700));

    let mut env: BTreeMap<String, String> = BTreeMap::new();
    let mut dir = attempt_root;
    if let (Some(source), Some(url), Some(token)) = (
        ex.code_source_id.as_deref(),
        ex.code_url.as_deref(),
        ex.code_token.as_deref(),
    ) {
        let cancel = AtomicBool::new(false);
        dir = crate::cloud_code::deliver_ephemeral_code(url, token, &dir, source, &cancel)
            .map_err(|err| failed(1, err))?;
        let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
        let code = dir.to_string_lossy().into_owned();
        env.insert("SOURCE_DIR".into(), code.clone());
        let search = match std::env::var("PYTHONPATH") {
            Ok(previous) if !previous.is_empty() => format!("{code}:{previous}"),
            _ => code,
        };
        env.insert("PYTHONPATH".into(), search);
    }

    let mounts = dir.join("mounted_runs");
    fs::create_dir_all(&mounts)
        .map_err(|err| failed(1, format!("failed to create mounted_runs dir: {err}")))?;
    for (alias, target) in &ex.mounted_runs {
        let link = mounts.join(alias);
        let _ = fs::remove_file(&link);
        let _ = std::os::unix::fs::symlink(target, &link);
    }
    let _ = ml_exp_core::environment::inject_mount_env(&mut env, &ex.mounted_runs);
    env.insert("PYTHONUNBUFFERED".into(), "1".into());
    let gpus: Vec<_> = ex.assigned_gpu_indices.iter().map(u32::to_string).collect();
    env.insert("CUDA_VISIBLE_DEVICES".into(), gpus.join(","));
    env.insert("ML_EXP_EXECUTOR_KIND".into(), "agent".into());

    let mut argv = ex.command.clone();
    if let Some(source) = &ex.script {
        let script = dir.join("script.py");
        fs::write(&script, source)
            .map_err(|err| failed(1, format!("failed to write script.py: {err}")))?;
        let script = script.to_string_lossy().into_owned();
        env.insert("ML_EXP_SCRIPT".into(), script.clone());
        if argv.is_empty() {
            let python = python.unwrap_or(Path::new("python3"));
            argv = vec![python.to_string_lossy().into_owned(), "-u".into(), script];
        }
    }
    let Some((program, arguments)) = argv.split_first() else {
        return Err(failed(
            2,
            "ml-exp exec: no command or script provided".into(),
        ));
    };
    let mut command = Command::new(program);
    command
        .args(arguments)
        .current_dir(&dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(python) = python {
        command.envs(runtime_env_overlay(python, ambient_path));
    }
    // What the user asked for wins over what the agent sets.
    command.envs(env).envs(&ex.env);
    unsafe {
        command.pre_exec(|| {
            if libc::setpgid(0, 0) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    Ok(command)
}

/// Send every line of one stream. The reader ends when the stream does.
fn forward(
    stream: Option<impl Read + Send + 'static>,
    lines: &mpsc::Sender<String>,
) -> Option<thread::JoinHandle<()>> {
    let (stream, lines) = (stream?, lines.clone());
    Some(thread::spawn(move || {
        for line in BufReader::new(stream).lines().map_while(Result::ok) {
            if lines.send(line).is_err() {
                break;
            }
        }
    }))
}

/// Run the command to its end or its time limit. `running` gets its lines meanwhile.
fn supervise(
    mut command: Command,
    max_time_seconds: u64,
    running: &dyn Fn(Vec<String>),
) -> Result<Ended, Ended> {
    let mut child = command.spawn().map_err(|err| {
        let program = command.get_program().to_string_lossy().into_owned();
        failed(127, format!("failed to spawn '{program}': {err}"))
    })?;
    let pid = child.id();
    running(Vec::new());

    let (tx, rx) = mpsc::channel::<String>();
    let readers = [
        forward(child.stdout.take(), &tx),
        forward(child.stderr.take(), &tx),
    ];
    drop(tx);

    let deadline = Instant::now() + Duration::from_secs(max_time_seconds.clamp(10, 3600));
    let mut timed_out = false;
    let mut pending: Vec<String> = Vec::new();
    let mut last_flush = Instant::now();
    let status = loop {
        while let Ok(line) = rx.try_recv() {
            pending.push(line);
            if pending.len() >= 64 {
                break;
            }
        }
        if !pending.is_empty()
            && (pending.len() >= 64 || last_flush.elapsed() >= Duration::from_millis(500))
        {
            running(std::mem::take(&mut pending));
            last_flush = Instant::now();
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                for reader in readers.into_iter().flatten() {
                    let _ = reader.join();
                }
                pending.extend(rx.try_iter());
                break Some(status);
            }
            Ok(None) if Instant::now() >= deadline && !timed_out => {
                timed_out = true;
                signal_process_group(pid, libc::SIGTERM);
                thread::sleep(Duration::from_secs(2));
                if pid_is_alive(pid) {
                    signal_process_group(pid, libc::SIGKILL);
                }
            }
            Ok(None) => {}
            Err(_) => break None,
        }
        thread::sleep(Duration::from_millis(100));
    };

    let (state, exit_code) = if timed_out {
        pending.push(format!("[ml-exp exec] timed out after {max_time_seconds}s"));
        (AgentJobState::Timeout, 124)
    } else {
        match status {
            Some(status) if status.success() => (AgentJobState::Succeeded, 0),
            status => (
                AgentJobState::Failed,
                status.and_then(|status| status.code()).unwrap_or(1),
            ),
        }
    };
    Ok(Ended {
        state,
        exit_code,
        lines: pending,
    })
}

#[cfg(test)]
mod tests;
