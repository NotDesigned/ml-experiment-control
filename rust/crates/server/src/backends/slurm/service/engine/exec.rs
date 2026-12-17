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

impl SlurmExecRequest {
    fn prepare_code(&mut self, deliver: impl FnOnce(&str, &str) -> Result<String>) -> Result<()> {
        let Some(code) = self.code_source_id.as_deref() else {
            return Ok(());
        };
        let project = self.project.as_deref().ok_or(Error::Authority)?;
        let source = deliver(project, code)?;
        let mut search = source.clone();
        if let Some(previous) = self.env.get("PYTHONPATH").filter(|s| !s.is_empty()) {
            search.push(':');
            search.push_str(previous);
        }
        self.env.insert("SOURCE_DIR".into(), source);
        self.env.insert("PYTHONPATH".into(), search);
        self.env
            .insert("PYTHONDONTWRITEBYTECODE".into(), "1".into());
        Ok(())
    }
}

#[test]
fn exec_with_code_exports_only_the_delivered_tree() {
    let code = format!("source.{}", "a".repeat(64));
    let mut request = SlurmExecRequest {
        executor: "synthetic".into(),
        project: None,
        mount_runs: Vec::new(),
        command: Vec::new(),
        script: None,
        max_time_seconds: 30,
        env: BTreeMap::from([("PYTHONPATH".into(), "extra".into())]),
        code_source_id: Some(code.clone()),
    };
    assert!(request.prepare_code(|_, _| unreachable!()).is_err());
    request.project = Some("demo".into());
    assert!(
        request
            .prepare_code(|_, _| Err(Error::DeliveryRefused))
            .is_err()
    );
    assert!(!request.env.contains_key("SOURCE_DIR"));
    request
        .prepare_code(|project, source| {
            assert_eq!(project, "demo");
            assert_eq!(source, code);
            Ok("sealed-tree".into())
        })
        .unwrap();
    assert_eq!(request.env["SOURCE_DIR"], "sealed-tree");
    assert_eq!(request.env["PYTHONPATH"], "sealed-tree:extra");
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
        mut req: SlurmExecRequest,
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
            let prepared = self.saved(&proj, &run_id)?.ok_or(Error::Missing)?;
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

        req.prepare_code(|project, code| {
            self.deliver_exec_code(backend, project, code, cancelled)
        })?;

        let (_, nonce) =
            crate::projects::transition_context().map_err(why!(Error::Configuration))?;
        let exec_id =
            ml_exp_core::canonical::digest(&json!(["slurm-exec.v1", nonce, req.executor]))
                .map_err(why!(Error::Authority))?[..32]
                .to_owned();

        let payload = serde_json::to_vec(&json!({
            "exec_id": exec_id,
            "mounted_runs": mounted_runs,
            "env_aliases": env_aliases,
            "env": req.env,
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

const SLURM_EXEC_LAUNCHER: &str = "python3 -u -c 'import json,os,pathlib,shutil,subprocess,sys; cfg=json.load(sys.stdin); work=pathlib.Path(\"/tmp/ml-exp-exec-\"+cfg[\"exec_id\"]); mdir=work/\"mounted_runs\"; mdir.mkdir(parents=True,exist_ok=True); env=os.environ.copy(); mounts=cfg.get(\"mounted_runs\") or {}; [os.symlink(p,mdir/a) for a,p in mounts.items()]; [env.__setitem__(\"ML_EXP_MOUNT_\"+cfg[\"env_aliases\"][a],p) for a,p in mounts.items()]; (env.__setitem__(\"MOUNTED_RUNS_JSON\",json.dumps(mounts,sort_keys=True)) if mounts else None); [env.__setitem__(k,v) for k,v in (cfg.get(\"env\") or {}).items()]; cmd=list(cfg.get(\"command\") or []); sc=cfg.get(\"script\"); sp=work/\"script.py\"; (sp.write_text(sc,encoding=\"utf-8\"),env.__setitem__(\"ML_EXP_SCRIPT\",str(sp))) if sc is not None else None; cmd=(cmd or [sys.executable or \"python3\",\"-u\",str(sp)]); env[\"PYTHONUNBUFFERED\"]=\"1\"; p=subprocess.run(cmd,cwd=str(work),env=env); shutil.rmtree(work,ignore_errors=True); print(f\"ML_EXPD_EXEC_EXIT={p.returncode}\",flush=True); sys.exit(p.returncode)'";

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
