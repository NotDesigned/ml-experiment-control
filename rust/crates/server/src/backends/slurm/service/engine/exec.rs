//! Ephemeral 0-GPU diagnostic execution over Slurm gateway SSH (`ml-exp exec`).
//! Runs directly on the shared-filesystem gateway with `--mount-run` symlinks
//! pointing to read-only run `state/` directories; never creates a Run record.
use super::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

const EXIT_MARKER: &str = "ML_EXPD_EXEC_EXIT=";
const MAX_SCRIPT_BYTES: usize = 512 * 1024;

#[derive(Clone, Debug)]
pub struct SlurmExecRequest {
    pub executor: String,
    pub project: Option<String>,
    pub mount_runs: Vec<(String, String)>,
    pub command: Vec<String>,
    pub script: Option<String>,
    pub max_time_seconds: u64,
    pub env: BTreeMap<String, String>,
    pub code_source_id: Option<String>,
}

fn sanitize_env_alias(alias: &str) -> String {
    let mut out = String::with_capacity(alias.len());
    for ch in alias.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_uppercase());
        } else {
            out.push('_');
        }
    }
    out
}

impl Service {
    pub fn has_executor(&self, executor: &str) -> bool {
        self.backends.contains_key(executor)
    }

    pub(crate) fn is_baremetal(&self, executor: &str) -> bool {
        self.backends
            .get(executor)
            .is_some_and(|b| b.profile.kind.is_baremetal())
    }

    pub(crate) fn slurm_mount_root(&self, executor: &str) -> Option<String> {
        self.backends
            .get(executor)
            .map(|b| b.profile.mount_root.clone())
    }

    pub(crate) fn run_ssh_python(
        &self,
        executor: &str,
        py_script: &str,
        stdin_json: &[u8],
        timeout_secs: u64,
    ) -> std::result::Result<(i32, String, String), String> {
        let backend = self
            .backends
            .get(executor)
            .ok_or_else(|| format!("unknown slurm executor: {executor}"))?;
        let mut ssh = backend.ssh.clone();
        ssh.budget.timeout = std::time::Duration::from_secs(timeout_secs);
        let mut argv = ssh.argv();
        let sep = argv
            .iter()
            .position(|s| s == "--")
            .ok_or_else(|| "invalid ssh argv".to_owned())?;
        argv.truncate(sep + 2);
        let quoted = format!("'{}'", py_script.replace('\'', "'\"'\"'"));
        argv.push(format!("python3 -u -c {quoted}"));
        let env = ssh.environment();
        let res = ml_exp_io::process::execute(ml_exp_io::process::Request {
            argv: &argv,
            cwd: &ssh.local_cwd,
            environment: ml_exp_io::process::Environment::Replace(&env),
            stdin: ml_exp_io::process::Input::Bytes(stdin_json),
            stdout: ml_exp_io::process::Capture::Memory { limit: 256 * 1024 },
            stderr: ml_exp_io::process::Capture::Memory { limit: 256 * 1024 },
            deadline: std::time::Instant::now() + ssh.budget.timeout,
            termination_grace: ssh.budget.termination_grace,
            drain_grace: ssh.budget.drain_grace,
            cancelled: &AtomicBool::new(false),
        })
        .map_err(|e| format!("ssh execute error: {e}"))?;
        Ok((
            res.exit_code.unwrap_or(1),
            String::from_utf8_lossy(&res.stdout.bytes).into_owned(),
            String::from_utf8_lossy(&res.stderr.bytes).into_owned(),
        ))
    }

    pub(crate) fn slurm_shared_dataset_path(&self, executor: &str, name: &str) -> Option<String> {
        self.backends.get(executor).and_then(|b| {
            self.merged_shared_datasets(executor, &b.shared_datasets)
                .into_iter()
                .find(|d| d.name == name)
                .map(|d| d.path)
        })
    }

    pub(crate) fn slurm_sibling_executors_by_mount_root(&self, mount_root: &str) -> Vec<String> {
        self.backends
            .iter()
            .filter(|(_, b)| b.profile.mount_root == mount_root)
            .map(|(id, _)| id.clone())
            .collect()
    }

    /// Execute an ephemeral diagnostic command on a Slurm gateway via SSH without
    /// creating any Run record.
    pub fn run_ephemeral_exec(
        &self,
        req: SlurmExecRequest,
        cancelled: &AtomicBool,
    ) -> Result<Value> {
        if !self.enabled {
            return Err(Error::Disabled);
        }
        let backend = self.backends.get(&req.executor).ok_or(Error::Authority)?;
        if req.command.is_empty() && req.script.is_none() {
            return Err(Error::Authority);
        }
        if req
            .script
            .as_ref()
            .is_some_and(|s| s.len() > MAX_SCRIPT_BYTES)
        {
            return Err(Error::Authority);
        }

        if req.mount_runs.len() > 16 {
            return Err(Error::Authority);
        }
        let evaluation = req.env.contains_key("ML_EXP_ATTACH_EVAL_ARGV_JSON");
        if evaluation && (req.mount_runs.len() != 1 || req.env.contains_key("MOUNTED_RUNS_JSON")) {
            return Err(Error::Authority);
        }
        let mut mounted_runs = BTreeMap::new();
        let mut env_aliases = BTreeMap::new();
        for (raw_alias, run_ref) in &req.mount_runs {
            let (proj, run_id) = match run_ref.split_once('/') {
                Some((p, r)) => (p.to_owned(), r.to_owned()),
                None => (
                    req.project.clone().ok_or(Error::Authority)?,
                    run_ref.clone(),
                ),
            };
            let prepared = if evaluation {
                if req.project.as_deref() != Some(proj.as_str())
                    || req.env.get("ML_EXP_ATTACH_EVAL_RUN") != Some(&run_id)
                {
                    return Err(Error::Authority);
                }
                let attempt = req
                    .env
                    .get("ML_EXP_ATTACH_EVAL_ATTEMPT")
                    .map(String::as_str);
                let facts = self.facts_for(&proj, &run_id, attempt)?;
                let prepared = self.ended_attempt(&facts)?;
                if self.backends[&facts.backend].profile.run_root != backend.profile.run_root
                    || self.backends[&facts.backend].profile.mount_root
                        != backend.profile.mount_root
                {
                    return Err(Error::Authority);
                }
                prepared
            } else {
                self.validate_workspace(&proj, &run_id)?;
                self.saved(&proj, &run_id)?.ok_or(Error::Missing)?
            };
            self.check_mount(backend, &prepared)?;
            let attempt_id = &prepared.binding.attempt_id;
            let state_path = format!(
                "{}/{proj}/{run_id}/attempts/{attempt_id}/state",
                backend.profile.run_root.trim_end_matches('/')
            );
            let alias = if raw_alias.trim().is_empty() {
                run_id
            } else {
                raw_alias.trim().to_owned()
            };
            ml_exp_core::identity::validate_id(&alias).map_err(why!(Error::Authority))?;
            let key = sanitize_env_alias(&alias);
            if env_aliases.values().any(|existing| existing == &key) {
                return Err(Error::Authority);
            }
            env_aliases.insert(alias.clone(), key);
            mounted_runs.insert(alias, state_path);
        }

        let (_, nonce) =
            crate::projects::transition_context().map_err(why!(Error::Configuration))?;
        let exec_id =
            ml_exp_core::canonical::digest(&json!(["slurm-exec.v1", nonce, req.executor]))
                .map_err(why!(Error::Authority))?[..32]
                .to_owned();

        let mut env = req.env;
        env.remove("ML_EXP_SLURM_EVAL_SOURCE");
        if let Some(code) = req.code_source_id.as_deref() {
            let project = req.project.as_deref().ok_or(Error::Authority)?;
            ml_exp_core::identity::validate_id(project).map_err(why!(Error::Authority))?;
            self.require_active(project)?;
            let source = self.exec_source(backend, project, code, cancelled)?;
            if evaluation {
                // Only the evaluation child should import modules from the snapshot.
                env.insert("ML_EXP_SLURM_EVAL_SOURCE".into(), "1".into());
            } else {
                let mut python_path = source.clone();
                if let Some(previous) = env.get("PYTHONPATH").filter(|path| !path.is_empty()) {
                    python_path.push(':');
                    python_path.push_str(previous);
                }
                env.insert("PYTHONPATH".into(), python_path);
            }
            env.insert("SOURCE_DIR".into(), source);
            env.insert("PYTHONDONTWRITEBYTECODE".into(), "1".into());
        }
        let payload = serde_json::to_vec(&json!({
            "exec_id": exec_id,
            "eval_root": evaluation.then_some(&backend.profile.run_root),
            "mounted_runs": mounted_runs,
            "env_aliases": env_aliases,
            "env": env,
            "command": req.command,
            "script": req.script,
        }))
        .map_err(why!(Error::Authority))?;

        let mut ssh = backend.ssh.clone();
        let timeout_secs = req.max_time_seconds.clamp(10, 1800);
        ssh.budget.timeout = std::time::Duration::from_secs(timeout_secs);
        // Strip helper invocation after `-- <alias>` and invoke python3 reading JSON config from stdin.
        let mut argv = ssh.argv();
        let sep = argv
            .iter()
            .position(|s| s == "--")
            .ok_or(Error::Authority)?;
        argv.truncate(sep + 2); // keep up to `-- <alias>`
        argv.push(SLURM_EXEC_LAUNCHER.into());
        let environment = ssh.environment();
        let result = ml_exp_io::process::execute(ml_exp_io::process::Request {
            argv: &argv,
            cwd: &ssh.local_cwd,
            environment: ml_exp_io::process::Environment::Replace(&environment),
            stdin: ml_exp_io::process::Input::Bytes(&payload),
            stdout: ml_exp_io::process::Capture::Memory { limit: 1024 * 1024 },
            stderr: ml_exp_io::process::Capture::Memory { limit: 256 * 1024 },
            deadline: std::time::Instant::now() + ssh.budget.timeout,
            termination_grace: ssh.budget.termination_grace,
            drain_grace: ssh.budget.drain_grace,
            cancelled,
        })
        .map_err(why!(Error::Authority))?;

        let mut logs = Vec::new();
        let mut parsed_exit = None;
        for line in String::from_utf8_lossy(&result.stdout.bytes).lines() {
            if let Some(tail) = line.strip_prefix(EXIT_MARKER) {
                if let Ok(code) = tail.trim().parse::<i32>() {
                    parsed_exit = Some(code);
                }
                continue;
            }
            logs.push(line.to_owned());
        }
        for line in String::from_utf8_lossy(&result.stderr.bytes).lines() {
            logs.push(line.to_owned());
        }
        let exit_code = parsed_exit.or(result.exit_code).unwrap_or(1);
        let state = if result.timed_out {
            "TIMEOUT"
        } else if exit_code == 0 {
            "SUCCEEDED"
        } else {
            "FAILED"
        };
        Ok(json!({
            "exec_id": exec_id,
            "executor": req.executor,
            "kind": "slurm-ssh",
            "state": state,
            "job_id": Value::Null,
            "mounted_runs": mounted_runs,
            "logs": logs,
            "exit_code": exit_code,
        }))
    }
}

// Evaluation data belongs on the configured filesystem. Keep it separate
// from the delivered snapshot and the mounted Attempt, even on child failure.
const SLURM_EXEC_LAUNCHER: &str = r#"python3 -u -c '
import json, os, pathlib, subprocess, sys, tempfile
cfg = json.load(sys.stdin)
root = cfg.get("eval_root")
prefix = ".ml-exp-exec-" + cfg["exec_id"] + "-"
with tempfile.TemporaryDirectory(prefix=prefix, dir=root or "/tmp") as directory:
    work = pathlib.Path(directory)
    mdir = work / "mounted_runs"
    mdir.mkdir()
    env = os.environ.copy()
    mounts = cfg.get("mounted_runs") or {}
    for alias, path in mounts.items():
        os.symlink(path, mdir / alias)
        env["ML_EXP_MOUNT_" + cfg["env_aliases"][alias]] = path
    if mounts:
        env["MOUNTED_RUNS_JSON"] = json.dumps(mounts, sort_keys=True)
    env.update(cfg.get("env") or {})
    if root:
        env.update(TMPDIR=directory, TEMP=directory, TMP=directory)
    cmd = list(cfg.get("command") or [])
    script = cfg.get("script")
    sp = work / "script.py"
    if script is not None:
        sp.write_text(script, encoding="utf-8")
        env["ML_EXP_SCRIPT"] = str(sp)
    env["PYTHONUNBUFFERED"] = "1"
    p = subprocess.run(cmd or [sys.executable or "python3", "-u", str(sp)], cwd=directory, env=env)
print(f"ML_EXPD_EXEC_EXIT={p.returncode}", flush=True)
sys.exit(p.returncode)
'"#;

#[test]
fn slurm_exec_inline_python_parses_before_any_command_runs() {
    let script = SLURM_EXEC_LAUNCHER
        .strip_prefix("python3 -u -c '")
        .unwrap()
        .strip_suffix('\'')
        .unwrap();
    assert!(!script.contains('\''));
    let status = std::process::Command::new("python3")
        .args(["-c", "import ast,sys; ast.parse(sys.argv[1])", script])
        .status()
        .unwrap();
    assert!(status.success());
}
