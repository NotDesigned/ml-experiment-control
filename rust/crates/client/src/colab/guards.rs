//! Session, token and script guards, and one supervised Colab VM.
use super::*;

struct SessionGuard<'a> {
    colab_bin: &'a str,
    session_name: &'a str,
}

impl Drop for SessionGuard<'_> {
    fn drop(&mut self) {
        let name = self.session_name;
        rented::note(format_args!(
            "[ml-exp colab] releasing Colab VM '{name}' via `colab stop`..."
        ));
        rented::release(
            &format!("Colab VM '{name}'"),
            &format!("ml-exp agent colab down {name}"),
            || {
                let args = ["stop".into(), "-s".into(), name.to_owned()];
                run_colab_capture(self.colab_bin, &args).map(drop)
            },
        );
    }
}

/// `colab exec` gives up when the VM prints nothing for this long, and a training job may be
/// silent for hours. Some versions count the whole call instead, so this outlasts the session.
fn exec_timeout_seconds(max_session_hours: f64) -> u64 {
    let hours = if max_session_hours > 0.0 {
        max_session_hours.min(168.0)
    } else {
        168.0
    };
    (hours * 3600.0).ceil() as u64 + 3600
}

/// Colab machines are small, and a user should know that a token exists for them.
pub(super) fn scoped_token<'a>(
    client: &'a Client,
    file: Option<&PathBuf>,
    env: &str,
    work_root: &str,
    max_sessions: u32,
    note: &str,
) -> Result<(String, ScopedToken<'a>), String> {
    let limits = json!({"work_root":work_root,"max_gpus":1,"max_cpus":16,"max_memory_gb":128,
        "max_sessions":max_sessions.max(4),"note":note});
    let (token, guard) = agent_token::resolve(
        client,
        file.map(PathBuf::as_path),
        env,
        "colab",
        limits,
        false,
    )?;
    if let Some(id) = &guard.minted {
        rented::note(format_args!(
            "[ml-exp colab] minted ephemeral scoped `colab-*` token {id} (auto-revoked on exit)"
        ));
    }
    Ok((token, guard))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_one_colab_vm(
    colab_bin: &str,
    server_url: &str,
    session_name: &str,
    hardware: &ColabHardware,
    high_mem: bool,
    executor: &str,
    work_root: &str,
    agent_token: &str,
    max_session_hours: f64,
    idle_shutdown_minutes: u64,
    keep: bool,
    stop: &AtomicBool,
) -> Result<(), String> {
    if stop.load(Ordering::Relaxed) {
        return Err("interrupted before a VM was started".into());
    }
    let mut new_args = vec!["new".into(), "-s".into(), session_name.to_owned()];
    new_args.extend(hardware.colab_new_args(high_mem));
    rented::note(format_args!(
        "[ml-exp colab] provisioning VM '{session_name}' ({:?}{})...",
        hardware,
        if high_mem { ", high-mem" } else { "" }
    ));
    run_colab_capture(colab_bin, &new_args)?;
    let _guard = (!keep).then(|| SessionGuard {
        colab_bin,
        session_name,
    });
    // An agent that starts now could still claim a job before the VM goes.
    if stop.load(Ordering::Relaxed) {
        return Err("interrupted before the agent was started".into());
    }

    let bootstrap = render_headless_bootstrap_python(
        server_url,
        executor,
        work_root,
        max_session_hours,
        idle_shutdown_minutes,
        hardware.tpu_model(),
        session_name,
    );
    // Every user of this computer can read a command line, so the token goes in the file.
    let script = rented::script(
        "ml-exp-colab-bootstrap-",
        &format!(
            "import os\nos.environ[\"ML_EXP_AGENT_TOKEN\"] = {}\n{bootstrap}",
            json!(agent_token)
        ),
    )?;

    let mut exec_args = vec![
        "exec".into(),
        "-s".into(),
        session_name.to_owned(),
        "--timeout".into(),
        exec_timeout_seconds(max_session_hours).to_string(),
    ];
    if let Some(tpu) = hardware.tpu_model() {
        exec_args.push("--env".into());
        exec_args.push(format!("ML_EXP_AGENT_TPU_MODEL={tpu}"));
    }
    exec_args.push("-f".into());
    exec_args.push(script.to_string_lossy().into_owned());

    rented::note(format_args!(
        "[ml-exp colab] VM '{session_name}' ready; connecting agent to {server_url}..."
    ));
    let status = Command::new(colab_bin)
        .args(&exec_args)
        .stdin(Stdio::null())
        .spawn()
        .and_then(|child| rented::wait(child, stop))
        .map_err(|e| format!("failed to run `{colab_bin} exec`: {e}"))?;
    if !status.success() {
        return Err(format!(
            "Colab agent session '{session_name}' exited with status {:?}",
            status.code()
        ));
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct ColabUpOptions {
    pub colab_bin: String,
    pub server_url: String,
    pub hardware: ColabHardware,
    pub high_mem: bool,
    pub count: u32,
    pub session_prefix: Option<String>,
    pub executor: String,
    pub work_root: String,
    pub token_env: String,
    pub token_file: Option<PathBuf>,
    pub max_session_hours: f64,
    pub idle_shutdown_minutes: u64,
    pub keep: bool,
}

pub fn up(client: &Client, opts: ColabUpOptions) -> Result<Value, String> {
    let count = opts.count.clamp(1, 8);
    let stop = rented::stop_on_signals("colab")?;
    let (token, _tok_guard) = scoped_token(
        client,
        opts.token_file.as_ref(),
        &opts.token_env,
        &opts.work_root,
        count.max(4),
        "ml-exp agent colab up",
    )?;
    let prefix = opts
        .session_prefix
        .unwrap_or_else(|| format!("ml-exp-{}", opts.hardware.slug()));
    let suffix_base = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        % 10_000;

    let mut handles = Vec::with_capacity(count as usize);
    for idx in 1..=count {
        let sess_name = if count == 1 {
            format!("{prefix}-{suffix_base}")
        } else {
            format!("{prefix}-{suffix_base}-{idx}")
        };
        let colab_bin = opts.colab_bin.clone();
        let server_url = opts.server_url.clone();
        let hardware = opts.hardware.clone();
        let executor = opts.executor.clone();
        let work_root = opts.work_root.clone();
        let tok = token.clone();
        let high_mem = opts.high_mem;
        let max_hours = opts.max_session_hours;
        let idle_mins = opts.idle_shutdown_minutes;
        let keep = opts.keep;
        let stop = Arc::clone(&stop);
        handles.push(thread::spawn(move || {
            let res = run_one_colab_vm(
                &colab_bin,
                &server_url,
                &sess_name,
                &hardware,
                high_mem,
                &executor,
                &work_root,
                &tok,
                max_hours,
                idle_mins,
                keep,
                &stop,
            );
            (sess_name, res)
        }));
    }

    let mut sessions = Vec::new();
    let mut first_err: Option<String> = None;
    for h in handles {
        match h.join() {
            Ok((name, Ok(()))) => sessions.push(json!({"session": name, "status": "completed"})),
            Ok((name, Err(err))) => {
                sessions.push(json!({"session": name, "status": "error", "error": err}));
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
            Err(_) => {
                if first_err.is_none() {
                    first_err = Some("worker thread panicked".into());
                }
            }
        }
    }
    if let Some(err) = first_err {
        return Err(err);
    }
    Ok(json!({
        "hardware": opts.hardware.slug(),
        "sessions": sessions,
    }))
}

#[derive(Clone, Debug)]
pub struct ColabAutoscaleOptions {
    pub colab_bin: String,
    pub server_url: String,
    pub executors: Vec<String>,
    pub high_mem: bool,
    pub max_vms: u32,
    pub min_balance_cu: Option<f64>,
    pub work_root: String,
    pub token_env: String,
    pub token_file: Option<PathBuf>,
    pub max_session_hours: f64,
    pub idle_shutdown_minutes: u64,
    pub poll_secs: u64,
}
