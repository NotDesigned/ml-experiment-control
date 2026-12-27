//! Ephemeral 0-GPU diagnostic execution over Slurm gateway SSH (`ml-exp exec`).
//! Runs directly on the shared-filesystem gateway with `--mount-run` symlinks
//! pointing to read-only run `state/` directories; never creates a Run record.
use super::*;
use ml_exp_io::process::Input;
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
        let quoted = format!("'{}'", py_script.replace('\'', "'\"'\"'"));
        let res = ssh
            .run(
                [format!("python3 -u -c {quoted}")],
                Input::Bytes(stdin_json),
                (256 * 1024, 256 * 1024),
                &AtomicBool::new(false),
            )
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
        let mut mounted = Vec::new();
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
            mounted.push(prepared);
        }
        let _held = self.hold_mounted_state(&mounted)?;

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
        let timeout_secs = req.max_time_seconds.clamp(10, 1800);
        let payload = serde_json::to_vec(&json!({
            "exec_id": exec_id,
            "eval_root": evaluation.then_some(&backend.profile.run_root),
            "mounted_runs": mounted_runs,
            "env_aliases": env_aliases,
            "env": env,
            "command": req.command,
            "script": req.script,
            "max_time_seconds": timeout_secs,
        }))
        .map_err(why!(Error::Authority))?;

        let mut ssh = backend.ssh.clone();
        ssh.budget = exec_budget(
            ssh.budget,
            timeout_secs,
            !evaluation && !backend.profile.kind.is_baremetal(),
        );
        let result = ssh
            .run(
                [SLURM_EXEC_LAUNCHER.to_owned()],
                Input::Bytes(&payload),
                (1024 * 1024, 256 * 1024),
                cancelled,
            )
            .map_err(why!(Error::Authority))?;

        let mut logs = Vec::new();
        let mut parsed_exit = None;
        let mut timed_out = result.timed_out;
        for line in String::from_utf8_lossy(&result.stdout.bytes).lines() {
            if let Some(tail) = line.strip_prefix(EXIT_MARKER) {
                if tail.trim() == "timeout" {
                    timed_out = true;
                    parsed_exit = Some(124);
                } else if let Ok(code) = tail.trim().parse::<i32>() {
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
        if timed_out {
            logs.push(format!(
                "[ml-exp exec] stopped after {timeout_secs}s. A command over SSH runs at most 1800s"
            ));
        }
        let state = if timed_out {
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

fn exec_budget(
    mut budget: crate::backends::slurm::Budget,
    command_seconds: u64,
    slurm_diagnostic: bool,
) -> crate::backends::slurm::Budget {
    // The remote timer starts after SSH exchanges banners. Of the existing
    // 15 extra seconds, leave 3 for expire() and 2 for the final output.
    const OVERHEAD: u64 = 15;
    if slurm_diagnostic {
        let handshake = budget.timeout.as_secs().min(OVERHEAD - 3 - 2);
        budget.connect_timeout_seconds = budget.connect_timeout_seconds.max(handshake as u32);
    }
    budget.timeout = std::time::Duration::from_secs(command_seconds + OVERHEAD);
    budget
}

#[test]
fn slurm_diagnostic_allows_a_slow_banner_without_extending_the_process_deadline() {
    use crate::backends::slurm::Budget;
    use std::time::Duration;

    let backend = Budget {
        timeout: Duration::from_secs(30),
        connect_timeout_seconds: 4,
        termination_grace: Duration::from_secs(2),
        drain_grace: Duration::from_secs(2),
    };
    let diagnostic = exec_budget(backend, 60, true);
    assert_eq!(diagnostic.connect_timeout_seconds, 10);
    assert_eq!(diagnostic.timeout, Duration::from_secs(75));
    assert_eq!(exec_budget(backend, 60, false).connect_timeout_seconds, 4);

    let short = Budget {
        timeout: Duration::from_secs(7),
        ..backend
    };
    assert_eq!(exec_budget(short, 60, true).connect_timeout_seconds, 7);
    let long = Budget {
        connect_timeout_seconds: 20,
        ..backend
    };
    assert_eq!(exec_budget(long, 60, true).connect_timeout_seconds, 20);
}

// Evaluation data belongs on the configured filesystem. Keep it separate
// from the delivered snapshot and the mounted Attempt, even on child failure.
const SLURM_EXEC_LAUNCHER: &str = r#"python3 -u -c '
import json, os, pathlib, signal, subprocess, sys, tempfile, threading, time
cfg = json.load(sys.stdin)
root = cfg.get("eval_root")
prefix = ".ml-exp-exec-" + cfg["exec_id"] + "-"

def stop(process, number):
    try:
        os.killpg(process.pid, number)
    except ProcessLookupError:
        pass

# Ends all that the command started, also what outlives it in the background.
def expire(process, late):
    late.set()
    stop(process, signal.SIGTERM)
    time.sleep(3)
    stop(process, signal.SIGKILL)

# The server takes 1 MiB of stdout and 256 KiB of stderr. Send the start and the end of each.
def relay(process, source, number, room):
    start, end, lost = room, b"", 0
    try:
        with open(number, "wb", closefd=False) as target:
            for data in iter(lambda: source.read1(65536), b""):
                target.write(data[:start])
                target.flush()
                data, start = data[start:], max(0, start - len(data))
                end += data
                if len(end) > room:
                    lost += len(end) - room
                    end = end[-room:]
            if lost:
                cut = end.find(b"\n") + 1
                note = "\n[ml-exp exec] %d bytes of output are left out here\n" % (lost + cut)
                end = note.encode() + end[cut:]
            target.write(end)
    except BrokenPipeError:
        stop(process, signal.SIGTERM)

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
    p = subprocess.Popen(cmd or [sys.executable or "python3", "-u", str(sp)], cwd=directory, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    relays = [threading.Thread(target=relay, args=(p, p.stdout, 1, 480 << 10)),
              threading.Thread(target=relay, args=(p, p.stderr, 2, 120 << 10))]
    for thread in relays:
        thread.start()
    late = threading.Event()
    limit = threading.Timer(cfg.get("max_time_seconds"), expire, (p, late))
    limit.daemon = True
    limit.start()
    code = p.wait()
    for thread in relays:
        thread.join()
    limit.cancel()
    if late.is_set():
        stop(p, signal.SIGKILL)
if late.is_set():
    print("\nML_EXPD_EXEC_EXIT=timeout", flush=True)
    sys.exit(124)
print(f"ML_EXPD_EXEC_EXIT={code}", flush=True)
sys.exit(code)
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
