//! Hardened systemd unit generator and installer for persistent Agent hosts
//! (`ml-exp-worker-rs agent install-systemd`).
use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Clone, Debug)]
pub struct SystemdInstallConfig {
    pub server_url: String,
    pub executor: String,
    pub work_root: PathBuf,
    pub binary_path: PathBuf,
    pub token_file: PathBuf,
    pub token_to_write: Option<String>,
    pub user_service: bool,
    pub run_as_user: Option<String>,
    pub max_concurrent_jobs: Option<u32>,
    pub allow_gpus: Option<String>,
    pub require_gpu_model: Option<String>,
    pub external_vram_threshold_mb: u64,
    pub min_free_vram_gb: Option<f64>,
    pub max_work_gb: Option<u64>,
    pub gc_older_than: Option<String>,
    pub runtimes: Vec<String>,
    pub shared_data: Vec<String>,
    pub labels: Vec<String>,
    pub use_proxy: bool,
    pub print_only: bool,
}

fn sanitize_unit_slug(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            out.push(ch);
        } else {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "default".into()
    } else {
        trimmed.to_owned()
    }
}

pub fn unit_name(executor: &str) -> String {
    format!("ml-exp-agent-{}.service", sanitize_unit_slug(executor))
}

fn quote_systemd_arg(arg: &str) -> String {
    if !arg.is_empty()
        && arg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_./:=@,+".contains(&b))
    {
        return arg.to_owned();
    }
    let escaped = arg
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('%', "%%");
    format!("\"{escaped}\"")
}

pub fn render_unit_file(cfg: &SystemdInstallConfig) -> String {
    let mut argv: Vec<String> = vec![
        cfg.binary_path.to_string_lossy().into_owned(),
        "agent".into(),
        "--server".into(),
        cfg.server_url.clone(),
        "--executor".into(),
        cfg.executor.clone(),
        "--token-file".into(),
        cfg.token_file.to_string_lossy().into_owned(),
        "--work-root".into(),
        cfg.work_root.to_string_lossy().into_owned(),
        "--persistent".into(),
        "--external-vram-threshold-mb".into(),
        cfg.external_vram_threshold_mb.to_string(),
    ];
    if let Some(n) = cfg.max_concurrent_jobs {
        argv.push("--max-concurrent-jobs".into());
        argv.push(n.to_string());
    }
    if let Some(gpus) = &cfg.allow_gpus {
        argv.push("--allow-gpus".into());
        argv.push(gpus.clone());
    }
    if let Some(req_gpu) = &cfg.require_gpu_model {
        argv.push("--require-gpu-model".into());
        argv.push(req_gpu.clone());
    }
    if let Some(vram_gb) = cfg.min_free_vram_gb {
        argv.push("--min-free-vram-gb".into());
        argv.push(vram_gb.to_string());
    }
    if let Some(max_gb) = cfg.max_work_gb {
        argv.push("--max-work-gb".into());
        argv.push(max_gb.to_string());
    }
    if let Some(older) = &cfg.gc_older_than {
        argv.push("--gc-older-than".into());
        argv.push(older.clone());
    }
    for rt in &cfg.runtimes {
        argv.push("--runtime".into());
        argv.push(rt.clone());
    }
    for ds in &cfg.shared_data {
        argv.push("--shared-data".into());
        argv.push(ds.clone());
    }
    for lbl in &cfg.labels {
        argv.push("--label".into());
        argv.push(lbl.clone());
    }
    if cfg.use_proxy {
        argv.push("--use-proxy".into());
    }
    let exec_start = argv
        .iter()
        .map(|a| quote_systemd_arg(a))
        .collect::<Vec<_>>()
        .join(" ");

    let mut lines = vec![
        "[Unit]".to_owned(),
        format!(
            "Description=ml-exp Reverse-Pull GPU Agent ({})",
            cfg.executor
        ),
        "After=network-online.target".to_owned(),
        "Wants=network-online.target".to_owned(),
        String::new(),
        "[Service]".to_owned(),
        "Type=simple".to_owned(),
    ];
    if !cfg.user_service {
        if let Some(user) = &cfg.run_as_user {
            lines.push(format!("User={user}"));
        }
    }
    lines.push(format!("ExecStart={exec_start}"));
    lines.push("Restart=always".to_owned());
    lines.push("RestartSec=5".to_owned());
    lines.push("KillMode=mixed".to_owned());
    lines.push("TimeoutStopSec=300".to_owned());
    lines.push("UMask=0077".to_owned());
    lines.push("NoNewPrivileges=true".to_owned());
    lines.push(String::new());
    lines.push("[Install]".to_owned());
    lines.push(if cfg.user_service {
        "WantedBy=default.target".to_owned()
    } else {
        "WantedBy=multi-user.target".to_owned()
    });
    lines.push(String::new());
    lines.join("\n")
}

fn write_private_file(path: &Path, content: &[u8], mode: u32) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, content).map_err(|e| format!("failed to write {}: {e}", tmp.display()))?;
    fs::set_permissions(&tmp, fs::Permissions::from_mode(mode))
        .map_err(|e| format!("failed to chmod {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("failed to publish {}: {e}", path.display()))?;
    Ok(())
}

pub fn install(cfg: &SystemdInstallConfig) -> Result<String, String> {
    let unit = unit_name(&cfg.executor);
    let content = render_unit_file(cfg);
    if cfg.print_only {
        return Ok(content);
    }

    if let Some(secret) = &cfg.token_to_write {
        if !cfg.token_file.exists() {
            if let Some(parent) = cfg.token_file.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
                let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
            }
            write_private_file(&cfg.token_file, format!("{secret}\n").as_bytes(), 0o600)?;
        }
    } else if !cfg.token_file.exists() {
        return Err(format!(
            "token file {} does not exist (set ML_EXP_AGENT_TOKEN or create the 0600 file first)",
            cfg.token_file.display()
        ));
    }

    fs::create_dir_all(&cfg.work_root).map_err(|e| {
        format!(
            "failed to create work_root {}: {e}",
            cfg.work_root.display()
        )
    })?;
    let _ = fs::set_permissions(&cfg.work_root, fs::Permissions::from_mode(0o700));

    let unit_dir = if cfg.user_service {
        let home = std::env::var("HOME")
            .map_err(|_| "HOME is not set for --user-service installation".to_owned())?;
        PathBuf::from(home).join(".config/systemd/user")
    } else {
        PathBuf::from("/etc/systemd/system")
    };
    let unit_path = unit_dir.join(&unit);
    write_private_file(&unit_path, content.as_bytes(), 0o644)?;

    let mut reload = Command::new("systemctl");
    let mut enable = Command::new("systemctl");
    if cfg.user_service {
        reload.arg("--user");
        enable.arg("--user");
    }
    let st1 = reload
        .arg("daemon-reload")
        .status()
        .map_err(|e| format!("failed to run systemctl daemon-reload: {e}"))?;
    if !st1.success() {
        return Err("systemctl daemon-reload exited non-zero".into());
    }
    let st2 = enable
        .args(["enable", "--now", &unit])
        .status()
        .map_err(|e| format!("failed to run systemctl enable --now {unit}: {e}"))?;
    if !st2.success() {
        return Err(format!("systemctl enable --now {unit} exited non-zero"));
    }

    let flag = if cfg.user_service { "--user " } else { "" };
    Ok(format!(
        "Installed and started {}\n  Unit:   {}\n  Token:  {}\n  Status: systemctl {}status {}\n  Logs:   journalctl {} -u {} -f",
        unit,
        unit_path.display(),
        cfg.token_file.display(),
        flag,
        unit,
        flag.trim(),
        unit
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_hardened_systemd_unit_without_embedding_token() {
        let cfg = SystemdInstallConfig {
            server_url: "https://ml-exp.adscn.dev".into(),
            executor: "local-5090".into(),
            work_root: PathBuf::from("/var/lib/ml-exp-agent"),
            binary_path: PathBuf::from("/usr/local/bin/ml-exp-worker-rs"),
            token_file: PathBuf::from("/etc/ml-exp-agent/local-5090.token"),
            token_to_write: Some("ml_exp_agt_deadbeef.secret".into()),
            user_service: false,
            run_as_user: Some("trainer".into()),
            max_concurrent_jobs: Some(2),
            allow_gpus: Some("0,1".into()),
            require_gpu_model: Some("RTX 5090".into()),
            external_vram_threshold_mb: 1024,
            min_free_vram_gb: Some(16.0),
            max_work_gb: Some(100),
            gc_older_than: Some("7d".into()),
            runtimes: vec!["py311=/opt/conda/envs/pt26/bin/python".into()],
            shared_data: vec!["fineweb=/data/fineweb".into()],
            labels: vec!["rack=home".into()],
            use_proxy: false,
            print_only: true,
        };
        assert_eq!(unit_name(&cfg.executor), "ml-exp-agent-local-5090.service");
        let rendered = render_unit_file(&cfg);
        assert!(rendered.contains("User=trainer"));
        assert!(rendered.contains("--token-file /etc/ml-exp-agent/local-5090.token"));
        assert!(rendered.contains("--require-gpu-model \"RTX 5090\""));
        assert!(rendered.contains("NoNewPrivileges=true"));
        assert!(rendered.contains("WantedBy=multi-user.target"));
        // Secret token MUST NEVER appear in the unit file!
        assert!(!rendered.contains("ml_exp_agt_"));
    }
}
