//! Session, token and script guards, and one supervised Colab VM.
use super::*;

impl Drop for SessionGuard {
    fn drop(&mut self) {
        if !self.keep {
            eprintln!(
                "[ml-exp colab] releasing Colab VM '{}' via `colab stop`...",
                self.session_name
            );
            let _ = run_colab_capture(
                &self.colab_bin,
                &["stop".into(), "-s".into(), self.session_name.clone()],
            );
        }
    }
}

pub(super) struct TempScript(pub(super) PathBuf);

impl Drop for TempScript {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

pub(super) struct EphemeralTokenGuard<'a> {
    pub(super) client: &'a Client,
    pub(super) token_id: Option<String>,
}

impl Drop for EphemeralTokenGuard<'_> {
    fn drop(&mut self) {
        if let Some(tid) = self.token_id.take() {
            let _ = self.client.delete(&format!("/api/agents/tokens/{tid}"));
        }
    }
}

pub(super) fn resolve_or_mint_token<'a>(
    client: &'a Client,
    token_file: Option<&PathBuf>,
    token_env: &str,
    work_root: &str,
    max_sessions: u32,
    note: &str,
) -> Result<(String, EphemeralTokenGuard<'a>), String> {
    if let Some(path) = token_file {
        let tok = fs::read_to_string(path)
            .map_err(|e| format!("failed to read token file {}: {e}", path.display()))?
            .trim()
            .to_owned();
        if tok.is_empty() {
            return Err(format!("token file {} is empty", path.display()));
        }
        return Ok((
            tok,
            EphemeralTokenGuard {
                client,
                token_id: None,
            },
        ));
    }
    if let Ok(tok) = std::env::var(token_env) {
        let trimmed = tok.trim().to_owned();
        if !trimmed.is_empty() {
            return Ok((
                trimmed,
                EphemeralTokenGuard {
                    client,
                    token_id: None,
                },
            ));
        }
    }
    // Auto-mint a short-lived scoped `colab-*` token and revoke it automatically on exit.
    let resp = client
        .post(
            "/api/agents/tokens",
            &json!({
                "executor_prefix": "colab-",
                "work_root": work_root,
                "max_gpus": 1,
                "max_cpus": 16,
                "max_memory_gb": 128,
                "max_sessions": max_sessions.max(4),
                "ephemeral": true,
                "note": note,
            }),
        )
        .map_err(|e| format!("failed to auto-mint scoped colab-* agent token: {e}"))?;
    let tok = resp["token"]
        .as_str()
        .ok_or_else(|| "server response missing agent token".to_owned())?
        .to_owned();
    let tid = resp["token_id"].as_str().map(str::to_owned);
    eprintln!(
        "[ml-exp colab] minted ephemeral scoped `colab-*` token {} (auto-revoked on exit)",
        tid.as_deref().unwrap_or("?")
    );
    Ok((
        tok,
        EphemeralTokenGuard {
            client,
            token_id: tid,
        },
    ))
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
) -> Result<(), String> {
    let mut new_args = vec!["new".into(), "-s".into(), session_name.to_owned()];
    new_args.extend(hardware.colab_new_args(high_mem));
    eprintln!(
        "[ml-exp colab] provisioning VM '{session_name}' ({:?}{})...",
        hardware,
        if high_mem { ", high-mem" } else { "" }
    );
    run_colab_capture(colab_bin, &new_args)?;
    let _guard = SessionGuard {
        colab_bin: colab_bin.to_owned(),
        session_name: session_name.to_owned(),
        keep,
    };

    let script = render_headless_bootstrap_python(
        server_url,
        executor,
        work_root,
        max_session_hours,
        idle_shutdown_minutes,
        hardware.tpu_model(),
    );
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp_path = std::env::temp_dir().join(format!(
        "ml-exp-colab-bootstrap-{}-{ts}.py",
        std::process::id()
    ));
    fs::write(&tmp_path, script)
        .map_err(|e| format!("failed to write temporary bootstrap script: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600));
    }
    let _tmp_guard = TempScript(tmp_path.clone());

    let mut exec_args = vec![
        "exec".into(),
        "-s".into(),
        session_name.to_owned(),
        "--env".into(),
        format!("ML_EXP_AGENT_TOKEN={agent_token}"),
    ];
    if let Some(tpu) = hardware.tpu_model() {
        exec_args.push("--env".into());
        exec_args.push(format!("ML_EXP_AGENT_TPU_MODEL={tpu}"));
    }
    exec_args.push("-f".into());
    exec_args.push(tmp_path.to_string_lossy().into_owned());

    eprintln!("[ml-exp colab] VM '{session_name}' ready; connecting agent to {server_url}...");
    let status = Command::new(colab_bin)
        .args(&exec_args)
        .stdin(Stdio::null())
        .status()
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
    let (token, _tok_guard) = resolve_or_mint_token(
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
