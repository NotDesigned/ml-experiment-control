//! Supervise one diagnostic command.
use super::*;
use std::collections::VecDeque;

/// The longest time limit that the server gives a command.
const MAX_SECONDS: u64 = 14_400;
/// The server takes 512 KiB in one request.
const REPORT_BYTES: usize = 480 * 1024;
/// A longer line is sent in pieces, also while the command still writes it.
const LINE_BYTES: u64 = 240 * 1024;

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

/// What a command wrote since the last report: its last lines, as many as one report holds.
#[derive(Default)]
struct Output {
    lines: VecDeque<(usize, String)>,
    bytes: usize,
    left_out: usize,
}
impl Output {
    fn push(&mut self, line: String) {
        let bytes = serde_json::to_string(&line).map_or(0, |json| json.len() + 1);
        self.bytes += bytes;
        self.lines.push_back((bytes, line));
        while self.bytes > REPORT_BYTES {
            let Some((bytes, _)) = self.lines.pop_front() else {
                break;
            };
            self.bytes -= bytes;
            self.left_out += 1;
        }
    }
    fn is_empty(&self) -> bool {
        self.lines.is_empty() && self.left_out == 0
    }
    fn take(&mut self) -> Vec<String> {
        let Self {
            lines, left_out, ..
        } = std::mem::take(self);
        let gap = (left_out > 0)
            .then(|| format!("[ml-exp exec] {left_out} lines of output are left out here"));
        gap.into_iter()
            .chain(lines.into_iter().map(|(_, line)| line))
            .collect()
    }
}

/// Holds a command and its GPUs in the shared state until its end is reported.
struct Held {
    shared: Arc<Mutex<SharedState>>,
    exec_id: String,
}
impl Drop for Held {
    fn drop(&mut self) {
        if let Ok(mut st) = self.shared.lock() {
            st.execs.remove(&self.exec_id);
            st.last_activity = Instant::now();
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_claimed_exec(
    ex: ClaimedExec,
    shared: &Arc<Mutex<SharedState>>,
    runtime_map: &BTreeMap<String, PathBuf>,
    ambient_path: &str,
    server: &str,
    token: &str,
    work_root: &Path,
    api_client: &reqwest::blocking::Client,
) {
    let session_id = {
        let Ok(mut st) = shared.lock() else {
            return;
        };
        st.execs
            .insert(ex.exec_id.clone(), ex.assigned_gpu_indices.clone());
        st.session_id.clone()
    };
    let held = Held {
        shared: Arc::clone(shared),
        exec_id: ex.exec_id.clone(),
    };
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
        let _held = held;
        eprintln!("ml-exp-agent: starting ephemeral exec {}", ex.exec_id);
        let report = |state, exit_code, log_lines| {
            post_exec_state(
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
            .map(|mut command| {
                hide_own_environment(&mut command, &token);
                command
            })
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
    lines: &mpsc::SyncSender<String>,
) -> Option<thread::JoinHandle<()>> {
    let (mut stream, lines) = (BufReader::new(stream?), lines.clone());
    Some(thread::spawn(move || {
        let mut line = Vec::new();
        while let Ok(1..) = stream
            .by_ref()
            .take(LINE_BYTES)
            .read_until(b'\n', &mut line)
        {
            if line.last() == Some(&b'\n') {
                line.pop();
                if line.last() == Some(&b'\r') {
                    line.pop();
                }
            }
            let text = String::from_utf8_lossy(&line).into_owned();
            if lines.send(text).is_err() {
                break;
            }
            line.clear();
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

    // A command that writes faster than this reads has to wait.
    let (tx, rx) = mpsc::sync_channel::<String>(256);
    let readers = [
        forward(child.stdout.take(), &tx),
        forward(child.stderr.take(), &tx),
    ];
    drop(tx);

    let limit = max_time_seconds.clamp(10, MAX_SECONDS);
    let deadline = Instant::now() + Duration::from_secs(limit);
    let mut timed_out = false;
    let mut output = Output::default();
    let mut last_flush = Instant::now();
    let mut status = None;
    loop {
        let pass = Instant::now() + Duration::from_millis(100);
        while let Some(wait) = pass.checked_duration_since(Instant::now()) {
            match rx.recv_timeout(wait) {
                Ok(line) => output.push(line),
                Err(mpsc::RecvTimeoutError::Timeout) => break,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    thread::sleep(wait);
                    break;
                }
            }
        }
        if !output.is_empty() && last_flush.elapsed() >= Duration::from_millis(500) {
            running(output.take());
            last_flush = Instant::now();
        }
        if status.is_none() {
            match child.try_wait() {
                Ok(ended) => status = ended,
                Err(_) => break,
            }
        }
        // What the command left running can still write, until the time limit.
        let read = readers.iter().flatten().all(|reader| reader.is_finished());
        if status.is_some() && (read || timed_out) {
            break;
        }
        if !timed_out && Instant::now() >= deadline {
            timed_out = true;
            signal_process_group(pid, libc::SIGTERM);
            thread::sleep(Duration::from_secs(2));
            signal_process_group(pid, libc::SIGKILL);
        }
    }
    let rest = Instant::now() + Duration::from_secs(2);
    while Instant::now() < rest {
        let Ok(line) = rx.recv_timeout(Duration::from_millis(200)) else {
            break;
        };
        output.push(line);
    }

    let mut lines = output.take();
    let (state, exit_code) = if timed_out {
        lines.push(format!("[ml-exp exec] timed out after {limit}s"));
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
        lines,
    })
}

#[cfg(test)]
mod tests;
