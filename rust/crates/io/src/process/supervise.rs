//! Run one process group to its end.
use super::*;

/// Same bounded execution as [`execute`], with optional pre-expiry `SIGUSR1`
/// drain signaling and progress stall-watchdog supervision.
pub fn execute_with_hooks(request: Request<'_>, hooks: ExecutionHooks) -> io::Result<Outcome> {
    if request.argv.is_empty()
        || request.argv[0].is_empty()
        || !request.cwd.is_dir()
        || request.termination_grace > Duration::from_secs(30)
        || request.drain_grace > Duration::from_secs(30)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid bounded process request",
        ));
    }
    let mut input = InputState::new(request.stdin)?;
    let mut stdout = CaptureState::new(request.stdout)?;
    let mut stderr = CaptureState::new(request.stderr)?;
    let mut result = Outcome {
        cancelled: request.cancelled.load(Ordering::Relaxed),
        stdin_complete: input.length == 0,
        ..Outcome::default()
    };
    if result.cancelled || Instant::now() >= request.deadline {
        result.timed_out = !result.cancelled;
        result.stdout.complete = true;
        result.stderr.complete = true;
        return Ok(result);
    }
    let mut command = Command::new(&request.argv[0]);
    command
        .args(&request.argv[1..])
        .current_dir(request.cwd)
        .process_group(0)
        .stdin(if matches!(input.input, Input::Null) {
            Stdio::null()
        } else {
            Stdio::piped()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let env = match request.environment {
        Environment::Inherit(env) => env,
        Environment::Replace(env) => {
            command.env_clear();
            env
        }
    };
    command.envs(env);
    let child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            result.fail("SPAWN", &error);
            result.stdout.complete = true;
            result.stderr.complete = true;
            return Ok(result);
        }
    };
    result.spawned = true;
    let mut group = Group {
        child,
        reaped: false,
    };
    let mut in_pipe = group.child.stdin.take();
    let mut out_pipe = group.child.stdout.take();
    let mut err_pipe = group.child.stderr.take();
    let setup = (|| {
        if let Some(pipe) = &in_pipe {
            nonblocking(pipe)?;
        }
        nonblocking(
            out_pipe
                .as_ref()
                .ok_or_else(|| io::Error::other("missing stdout pipe"))?,
        )?;
        nonblocking(
            err_pipe
                .as_ref()
                .ok_or_else(|| io::Error::other("missing stderr pipe"))?,
        )?;
        PipeSignals::block()
    })();
    let mut signals = match setup {
        Ok(guard) => Some(guard),
        Err(error) => {
            result.fail("PIPE_SETUP", &error);
            None
        }
    };
    if result.failure.is_some() {
        // A pipe whose nonblocking setup failed must never be read in cleanup.
        out_pipe = None;
        err_pipe = None;
    }
    if result.failure.is_none() {
        let pre_expiry_at = hooks
            .pre_expiry_signal_lead
            .and_then(|lead| request.deadline.checked_sub(lead));
        let mut pre_expiry_sent = false;
        let mut last_activity = Instant::now();
        let mut last_watch_poll = Instant::now();
        let file_sig = |p: &Path| {
            std::fs::metadata(p)
                .ok()
                .map(|m| (m.len(), m.modified().ok()))
        };
        let mut watch_sigs: Vec<Option<(u64, Option<std::time::SystemTime>)>> = hooks
            .stall_watch_paths
            .iter()
            .map(|p| file_sig(p))
            .collect();
        let watch_poll_interval = hooks
            .stall_timeout
            .map(|t| (t / 4).clamp(Duration::from_millis(25), Duration::from_secs(5)))
            .unwrap_or(Duration::from_secs(5));
        loop {
            let mut progressed = drain_outputs(
                &mut stdout,
                &mut out_pipe,
                &mut stderr,
                &mut err_pipe,
                &mut result,
            );
            if progressed {
                last_activity = Instant::now();
            }
            match input.pump(&mut in_pipe) {
                Ok(value) => progressed |= value,
                Err(error) => {
                    if error.kind() == io::ErrorKind::BrokenPipe {
                        if let Some(guard) = &mut signals {
                            guard.broken_pipe = true;
                        }
                    }
                    result.fail("STDIN", &error);
                }
            }
            match group.exited() {
                Ok(true) => break,
                Ok(false) => {}
                Err(error) => {
                    result.fail("WAIT", &error);
                    break;
                }
            }
            if result.failure.is_some() {
                break;
            }
            if request.cancelled.load(Ordering::Relaxed) {
                result.cancelled = true;
                break;
            }
            let now = Instant::now();
            if now >= request.deadline {
                result.timed_out = true;
                break;
            }
            if !pre_expiry_sent && pre_expiry_at.is_some_and(|at| now >= at) {
                pre_expiry_sent = true;
                let lead_secs = hooks.pre_expiry_signal_lead.map_or(0, |d| d.as_secs());
                eprintln!(
                    "[ml-expd] pre-expiry SIGUSR1 sent to process group ({lead_secs}s before walltime)"
                );
                let _ = group.signal(libc::SIGUSR1);
            }
            if let Some(stall_limit) = hooks.stall_timeout {
                if !hooks.stall_watch_paths.is_empty()
                    && last_watch_poll.elapsed() >= watch_poll_interval
                {
                    last_watch_poll = now;
                    for (idx, path) in hooks.stall_watch_paths.iter().enumerate() {
                        let current = file_sig(path);
                        if current != watch_sigs[idx] {
                            watch_sigs[idx] = current;
                            last_activity = now;
                        }
                    }
                }
                if last_activity.elapsed() >= stall_limit {
                    eprintln!(
                        "[ml-expd] stall watchdog triggered after {}s without progress; terminating process group",
                        stall_limit.as_secs()
                    );
                    result.failure = Some(Failure {
                        stage: "WATCHDOG",
                        code: "STALLED",
                    });
                    break;
                }
            }
            if !progressed {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }
    drop(in_pipe);
    if let Err(error) = group.signal(libc::SIGTERM) {
        result.fail("CLEANUP", &error);
    }
    let grace = Instant::now();
    while !group.reaped && grace.elapsed() < request.termination_grace {
        drain_outputs(
            &mut stdout,
            &mut out_pipe,
            &mut stderr,
            &mut err_pipe,
            &mut result,
        );
        match group.exited() {
            Ok(true) => break,
            Ok(false) => {}
            Err(error) => {
                result.fail("CLEANUP", &error);
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    if let Err(error) = group.signal(libc::SIGKILL) {
        result.fail("CLEANUP", &error);
    }
    match group.reap() {
        Ok(status) => {
            result.exit_code = status.code();
            result.termination_signal = status.signal();
        }
        Err(error) => result.fail("CLEANUP", &error),
    }
    // If a descendant escaped the group, it may retain a pipe indefinitely.
    // Never wait for its EOF without a second, explicit finite budget.
    let drain = Instant::now();
    while (out_pipe.is_some() || err_pipe.is_some()) && drain.elapsed() < request.drain_grace {
        let progressed = drain_outputs(
            &mut stdout,
            &mut out_pipe,
            &mut stderr,
            &mut err_pipe,
            &mut result,
        );
        if !progressed {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    if (out_pipe.is_some() || err_pipe.is_some()) && result.failure.is_none() {
        result.failure = Some(Failure {
            stage: "OUTPUT_DRAIN",
            code: "OUTPUT_DRAIN_TIMEOUT",
        });
    }
    drop(group);
    result.stdin_bytes_sent = input.sent;
    result.stdin_complete = input.sent == input.length;
    if !result.stdin_complete && result.failure.is_none() && !result.timed_out && !result.cancelled
    {
        result.failure = Some(Failure {
            stage: "STDIN",
            code: "STDIN_INCOMPLETE",
        });
    }
    result.stdout = stdout.finish();
    result.stderr = stderr.finish();
    Ok(result)
}
