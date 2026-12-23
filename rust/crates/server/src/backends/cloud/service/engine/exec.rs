//! Ephemeral 0-GPU read-only CPFS diagnostic execution (`ml-exp exec`).
//! Never creates a Run in the main `projects/` / `runs` registry, so `ml-exp ls`
//! and `ml-exp status` remain completely clean.
use super::*;
use ml_exp_core::cloud::{Job, pai::Allocation};
use std::collections::BTreeMap;

const EXIT_MARKER: &str = "ML_EXPD_EXEC_EXIT=";
const MAX_SCRIPT_BYTES: usize = 512 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EphemeralExecRequest {
    pub executor: String,
    pub project: Option<String>,
    /// Pairs of `(alias, run_ref)` where `run_ref` is `RUN` or `PROJECT/RUN`.
    #[serde(default)]
    pub mount_runs: Vec<(String, String)>,
    #[serde(default)]
    pub command: Vec<String>,
    #[serde(default)]
    pub script: Option<String>,
    #[serde(default)]
    pub gpus: u32,
    #[serde(default)]
    pub allocation: Option<String>,
    #[serde(default = "default_cpus")]
    pub cpus: u32,
    #[serde(default = "default_memory_gb")]
    pub memory_gb: u32,
    #[serde(default = "default_timeout_secs")]
    pub max_time_seconds: u64,
    #[serde(default)]
    pub image: Option<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub code_source_id: Option<String>,
}

fn default_cpus() -> u32 {
    4
}
fn default_memory_gb() -> u32 {
    8
}
fn default_timeout_secs() -> u64 {
    600
}

#[derive(Clone, Serialize, Deserialize)]
struct SavedExec {
    exec_id: String,
    executor: String,
    #[serde(default)]
    project: String,
    created_at: String,
    job: Job,
    mounted_runs: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    code_source_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    allocation: Option<Allocation>,
}

#[derive(Clone, Default, Serialize, Deserialize)]
struct SavedExecOutput {
    #[serde(default)]
    lines: Vec<String>,
    #[serde(default)]
    exit_code: Option<i32>,
    #[serde(default)]
    finished: bool,
}

impl SavedExecOutput {
    fn from_payload(body: &Value) -> cloud::Result<Self> {
        let invalid = || cloud::Error {
            code: "INVALID_EXEC_OUTPUT".into(),
            http_status: Some(422),
            uncertain: false,
        };
        let raw_lines = body
            .get("lines")
            .and_then(Value::as_array)
            .ok_or_else(invalid)?;
        if raw_lines.len() > 4500 {
            return Err(invalid());
        }
        let start_idx = raw_lines.len().saturating_sub(4000);
        let mut lines = Vec::with_capacity(raw_lines.len() - start_idx);
        for item in &raw_lines[start_idx..] {
            let s = item.as_str().ok_or_else(invalid)?;
            // The exchange bounds the whole request. Keep each retained line intact.
            lines.push(experiment_redact::redact_line(s));
        }
        let exit_code = match body.get("exit_code") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .ok_or_else(invalid)?,
            ),
        };
        let finished = body
            .get("finished")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        Ok(Self {
            lines,
            exit_code,
            finished,
        })
    }
}

fn exec_output_slot_name(exec_id: &str) -> cloud::Result<String> {
    if exec_id.len() != 32 || !exec_id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(cloud::Error::configuration());
    }
    Ok(format!("ephemeral-exec-{exec_id}.output.json"))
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

fn exec_slot_name(exec_id: &str) -> cloud::Result<String> {
    if exec_id.len() != 32 || !exec_id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(cloud::Error::configuration());
    }
    Ok(format!("ephemeral-exec-{exec_id}.json"))
}

// The entire configuration occupies one argument, including code delivery metadata.
// Compress only the script so channel secrets never share its compression context.
fn exec_config_argument(mut cfg: Value) -> cloud::Result<String> {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use flate2::{Compression, write::ZlibEncoder};
    use std::io::Write as _;

    let mut arg = serde_json::to_string(&cfg).map_err(why!(cloud::Error::evidence()))?;
    if let Some(script) = cfg["script"].as_str() {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(script.as_bytes()).map_err(io)?;
        let encoded = STANDARD.encode(encoder.finish().map_err(io)?);
        cfg["script"] = Value::Null;
        cfg["script_zlib"] = json!(encoded);
        let packed = serde_json::to_string(&cfg).map_err(why!(cloud::Error::evidence()))?;
        // shell_join expands each single quote from one byte to five.
        let quoted_len = |s: &str| s.len() + 4 * s.matches('\'').count();
        if quoted_len(&packed) < quoted_len(&arg) {
            arg = packed;
        }
    }
    if arg.len() > ml_exp_core::cloud::MAX_COMMAND_ARG_BYTES {
        return Err(exec_config_too_large());
    }
    Ok(arg)
}

fn exec_config_too_large() -> cloud::Error {
    cloud::Error {
        code: "EXEC_CONFIG_TOO_LARGE".into(),
        http_status: Some(422),
        uncertain: false,
    }
}

// Local preflight budget for the complete PAI exec UserCommand.
const MAX_PAI_EXEC_COMMAND_BYTES: usize = 32 * 1024;

fn pai_exec_command(cfg_json: String) -> cloud::Result<Vec<String>> {
    let command = vec![
        "python3".into(),
        "-u".into(),
        "-c".into(),
        build_exec_launcher_python().into(),
        cfg_json,
    ];
    let joined = ml_exp_core::cloud::shell_join(&command).map_err(why!(exec_config_too_large()))?;
    if joined.len() > MAX_PAI_EXEC_COMMAND_BYTES {
        return Err(exec_config_too_large());
    }
    Ok(command)
}

/// Build the Python launcher script that mounts read-only run `state/` dirs,
/// exports `MOUNTED_RUNS_JSON` + `ML_EXP_MOUNT_<ALIAS>`, writes any inline
/// `--script`, executes the user command streaming stdout/stderr live, and
/// emits `ML_EXPD_EXEC_EXIT=<code>` as its final line.
pub(crate) fn build_exec_launcher_python() -> &'static str {
    r#"import hashlib, json, os, pathlib, shutil, subprocess, sys, time, urllib.request
cfg = json.loads(sys.argv[1])
if "script_zlib" in cfg:
    import base64, zlib
    cfg["script"] = zlib.decompress(base64.b64decode(cfg.pop("script_zlib"), validate=True)).decode("utf-8")
work = pathlib.Path(f"/tmp/ml-exp-exec-{cfg['exec_id']}")
work.mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
out_url = cfg.get("output_url")
out_tok = cfg.get("output_token")

def push_output(lines_buf, exit_code=None, finished=False):
    if not out_url or not out_tok:
        return
    body = json.dumps({
        "lines": lines_buf[-4000:],
        "exit_code": exit_code,
        "finished": finished,
    }).encode("utf-8")
    tries = 3 if finished else 1
    for attempt in range(tries):
        try:
            req = urllib.request.Request(
                out_url,
                data=body,
                method="POST",
                headers={
                    "Authorization": f"Bearer {out_tok}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                resp.read()
            return
        except Exception:
            if attempt + 1 < tries:
                time.sleep(0.5 * (attempt + 1))

code_src = cfg.get("code_source_id")
if code_src:
    cache_root = cfg.get("code_cache_dir")
    cache_code = pathlib.Path(cache_root) / "code" if cache_root else None
    cache_manifest = pathlib.Path(cache_root) / ".code-manifest.json" if cache_root else None
    if cache_code and cache_manifest and cache_manifest.is_file() and cache_code.is_dir():
        shutil.copytree(cache_code, work, dirs_exist_ok=True)
    else:
        code_url = cfg["code_url"]
        tok = cfg["code_token"]
        hdrs = {"Authorization": f"Bearer {tok}"}
        m_req = urllib.request.Request(f"{code_url}/code", headers=hdrs)
        with urllib.request.urlopen(m_req, timeout=120) as resp:
            manifest = json.loads(resp.read().decode("utf-8"))
        for d in manifest.get("directories") or []:
            (work / d).mkdir(parents=True, exist_ok=True)
        c_req = urllib.request.Request(f"{code_url}/code-content", headers=hdrs)
        with urllib.request.urlopen(c_req, timeout=600) as stream:
            for fmeta in manifest.get("files") or []:
                rel = fmeta["path"]
                nbytes = int(fmeta["bytes"])
                exp_sha = fmeta["sha256"]
                if exp_sha.startswith("sha256:"):
                    exp_sha = exp_sha[7:]
                dst = work / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                rem = nbytes
                h = hashlib.sha256()
                with open(dst, "wb") as out_f:
                    while rem > 0:
                        chunk = stream.read(min(65536, rem))
                        if not chunk:
                            raise RuntimeError(f"truncated code download for {rel}")
                        h.update(chunk)
                        out_f.write(chunk)
                        rem -= len(chunk)
                if h.hexdigest() != exp_sha:
                    raise RuntimeError(f"code sha256 mismatch for {rel}")
                if fmeta.get("executable"):
                    os.chmod(dst, 0o755)
    env["SOURCE_DIR"] = str(work)
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{work}:{prev_pp}" if prev_pp else str(work)
mounts_dir = work / "mounted_runs"
mounts_dir.mkdir(parents=True, exist_ok=True)
mounts = cfg.get("mounted_runs") or {}
for alias, path in mounts.items():
    link = mounts_dir / alias
    if link.exists() or link.is_symlink():
        link.unlink()
    os.symlink(path, link)
    try:
        gdir = pathlib.Path("/ml-exp/mounts")
        gdir.mkdir(parents=True, exist_ok=True)
        glink = gdir / alias
        if glink.exists() or glink.is_symlink():
            glink.unlink()
        os.symlink(path, glink)
    except Exception:
        pass
    env["ML_EXP_MOUNT_" + cfg["env_aliases"][alias]] = path
if mounts:
    env["MOUNTED_RUNS_JSON"] = json.dumps(mounts, sort_keys=True)
for k, v in (cfg.get("env") or {}).items():
    env[k] = v
cmd = list(cfg.get("command") or [])
script = cfg.get("script")
if script is not None:
    sp = work / "script.py"
    sp.write_text(script, encoding="utf-8")
    env["ML_EXP_SCRIPT"] = str(sp)
    if not cmd:
        cmd = [sys.executable or "python3", "-u", str(sp)]
if not cmd:
    msg = "ml-exp exec: no command or script provided"
    print(msg, flush=True)
    push_output([msg], exit_code=2, finished=True)
    print("ML_EXPD_EXEC_EXIT=2", flush=True)
    sys.exit(2)
env["PYTHONUNBUFFERED"] = "1"
lines_buf = []
last_push = time.monotonic()
proc = subprocess.Popen(
    cmd,
    cwd=str(work),
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    encoding="utf-8",
    errors="replace",
    bufsize=1,
)
assert proc.stdout is not None
for raw_line in proc.stdout:
    sys.stdout.write(raw_line)
    sys.stdout.flush()
    lines_buf.append(raw_line.rstrip("\r\n"))
    if len(lines_buf) > 4500:
        lines_buf = lines_buf[-4000:]
    now_m = time.monotonic()
    if now_m - last_push >= 1.0:
        push_output(lines_buf, exit_code=None, finished=False)
        last_push = now_m
rc = proc.wait()
push_output(lines_buf, exit_code=rc, finished=True)
print(f"ML_EXPD_EXEC_EXIT={rc}", flush=True)
sys.exit(rc)
"#
}

/// Extract flat log lines + optional `ML_EXPD_EXEC_EXIT=<code>` from provider diagnostics.
pub(crate) fn extract_exec_logs_and_exit(diag: &Value) -> (Vec<String>, Option<i32>) {
    let mut lines = Vec::new();
    let mut exit_code = None;
    if let Some(pods) = diag.get("pods").and_then(Value::as_array) {
        for pod in pods {
            if let Some(arr) = pod.get("logs").and_then(Value::as_array) {
                for item in arr {
                    if let Some(raw) = item.as_str() {
                        for line in raw.lines() {
                            if let Some(idx) = line.find(EXIT_MARKER) {
                                let tail = line[idx + EXIT_MARKER.len()..].trim();
                                if let Ok(code) = tail.parse::<i32>() {
                                    exit_code = Some(code);
                                }
                                continue;
                            }
                            lines.push(line.to_owned());
                        }
                    }
                }
            }
        }
    }
    (lines, exit_code)
}

impl Service {
    pub fn has_executor(&self, executor: &str) -> bool {
        self.try_backend(executor).is_some()
    }

    pub fn default_executor_id(&self) -> Option<String> {
        self.all_backends().into_iter().next().map(|(k, _)| k)
    }

    pub(crate) fn shared_dataset_path(&self, executor: &str, name: &str) -> Option<String> {
        self.merged_shared_datasets(executor)
            .into_iter()
            .find(|d| d.name == name)
            .map(|d| d.path)
    }

    pub(crate) fn objects_store(&self) -> Option<&crate::objects::Store> {
        self.objects.as_ref()
    }

    pub(crate) fn slots_dir(&self) -> &Directory {
        &self.slots
    }

    pub(super) fn saved_exec_code_source(&self, exec_id: &str) -> Option<String> {
        let slot_name = exec_slot_name(exec_id).ok()?;
        let val = read(&self.slots, &slot_name).ok()?;
        let saved: SavedExec = serde_json::from_value(val).ok()?;
        saved.code_source_id
    }

    /// Submit a 0-GPU PAI DLC job (RO or RW CPFS) for data sync staging/download.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_data_sync_job(
        &self,
        executor: &str,
        sync_id: &str,
        stage_tag: &str,
        read_only_storage: bool,
        python_script: &str,
        config_json: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<(String, String)> {
        let backend = self.backend(executor)?;
        let image = self.resolve_exec_image(executor, None, &[])?;
        let token = canonical::digest(&json!(["data-sync-job.v1", sync_id, stage_tag]))
            .map_err(why!(cloud::Error::evidence()))?[..32]
            .to_owned();
        let job = Job {
            project: "ephemeral".into(),
            run_id: format!("datasync-{stage_tag}-{}", &token[..20]),
            attempt_id: "attempt-001".into(),
            submission_token: token,
            source_id: format!("source.{}", "0".repeat(64)),
            image,
            command: vec![
                "python3".into(),
                "-u".into(),
                "-c".into(),
                python_script.into(),
                config_json.into(),
            ],
            gpus: 0,
            cpus: 4,
            memory_gb: 8,
            max_time_seconds: 7200,
            priority: 5,
            read_only_storage,
        };
        job.validate()
            .map_err(why!(cloud::Error::configuration()))?;
        let adapter = backend.collector.as_ref().unwrap_or(&backend.adapter);
        let status = self.submit_once_or_reconcile(
            adapter,
            &job,
            Allocation::Guaranteed,
            &|| Ok(()),
            cancelled,
        )?;
        let job_id = status["handle"]["job_id"].as_str().unwrap_or("").to_owned();
        let mut state = status["observation"]["state"]
            .as_str()
            .unwrap_or("QUEUED")
            .to_owned();
        let deadline = std::time::Instant::now() + Duration::from_secs(7200);
        while !matches!(
            state.as_str(),
            "SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT"
        ) && std::time::Instant::now() < deadline
        {
            if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(cloud::Error::configuration());
            }
            std::thread::sleep(Duration::from_secs(5));
            let s = self.sync_outbox.reconcile(
                adapter,
                &job,
                Allocation::Guaranteed,
                &|| Ok(()),
                cancelled,
            )?;
            state = s["observation"]["state"]
                .as_str()
                .unwrap_or("QUEUED")
                .to_owned();
        }
        Ok((job_id, state))
    }

    /// Pick a pinned `@sha256:...` container image for an ephemeral 0-GPU job on `executor`:
    /// explicit override -> first mounted run's prepared slot -> most recent prepared slot on executor.
    fn resolve_exec_image(
        &self,
        executor: &str,
        explicit: Option<&str>,
        mounted_targets: &[(String, String, String)],
    ) -> cloud::Result<String> {
        if let Some(img) = explicit.filter(|s| !s.trim().is_empty()) {
            return Ok(img.trim().to_owned());
        }
        // Check mounted runs' slots first (highest chance of matching torch/safetensors/etc.)
        for (proj, run_id, attempt_id) in mounted_targets {
            if let Ok(stem) = Self::attempt_slot(proj, run_id, attempt_id) {
                let slot_file = format!("{stem}.json");
                if let Ok(v) = read(&self.slots, &slot_file) {
                    if let Some(img) = v["execution"]["job"]["image"].as_str() {
                        if img.contains("@sha256:") {
                            return Ok(img.to_owned());
                        }
                    }
                }
            }
        }
        // Fallback: most recently modified prepared slot on this executor.
        let slots_dir = self.slots.path();
        let mut recent: Vec<(std::time::SystemTime, String)> = self
            .slots
            .entry_names()
            .map_err(io)?
            .into_iter()
            .filter_map(|os| {
                let name = os.to_str()?.to_owned();
                if !super::super::observer::preparation_slot(&name) {
                    return None;
                }
                let mtime = std::fs::metadata(slots_dir.join(&name))
                    .ok()?
                    .modified()
                    .ok()?;
                Some((mtime, name))
            })
            .collect();
        recent.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, name) in recent.into_iter().take(32) {
            if let Ok(v) = read(&self.slots, &name) {
                if v["execution"]["backend_id"].as_str() == Some(executor) {
                    if let Some(img) = v["execution"]["job"]["image"].as_str() {
                        if img.contains("@sha256:") {
                            return Ok(img.to_owned());
                        }
                    }
                }
            }
        }
        Err(cloud::Error {
            code: "EXEC_IMAGE_REQUIRED".into(),
            http_status: Some(422),
            uncertain: false,
        })
    }

    /// Submit a 0-GPU read-only CPFS ephemeral diagnostic job on PAI without touching
    /// the main Run registry.
    pub fn start_ephemeral_exec(
        &self,
        req: EphemeralExecRequest,
        now: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<Value> {
        if !self.enabled {
            return Err(cloud::Error::configuration());
        }
        let backend = self.backend(&req.executor)?;
        if req.command.is_empty() && req.script.is_none() {
            return Err(cloud::Error::configuration());
        }
        if req
            .script
            .as_ref()
            .is_some_and(|s| s.len() > MAX_SCRIPT_BYTES)
        {
            return Err(cloud::Error::configuration());
        }
        if req.mount_runs.len() > 16 {
            return Err(cloud::Error::configuration());
        }

        let mut mounted_runs = BTreeMap::new();
        let mut env_aliases = BTreeMap::new();
        let mut mounted_targets = Vec::new();
        let mut inferred_project = req.project.clone();

        for (raw_alias, run_ref) in &req.mount_runs {
            let (proj, run_id) = match run_ref.split_once('/') {
                Some((p, r)) => (p.to_owned(), r.to_owned()),
                None => (
                    req.project
                        .clone()
                        .ok_or_else(cloud::Error::configuration)?,
                    run_ref.clone(),
                ),
            };
            ml_exp_core::identity::validate_id(&proj)
                .map_err(why!(cloud::Error::configuration()))?;
            ml_exp_core::identity::validate_id(&run_id)
                .map_err(why!(cloud::Error::configuration()))?;
            if inferred_project.is_none() {
                inferred_project = Some(proj.clone());
            }
            let attempt_id = self.current_attempt(&proj, &run_id)?;
            let state_path = format!(
                "{}/{proj}/{run_id}/{attempt_id}/state",
                backend.definition.run_root.trim_end_matches('/')
            );
            let alias = if raw_alias.trim().is_empty() {
                run_id.clone()
            } else {
                raw_alias.trim().to_owned()
            };
            env_aliases.insert(alias.clone(), sanitize_env_alias(&alias));
            mounted_runs.insert(alias, state_path);
            mounted_targets.push((proj, run_id, attempt_id));
        }

        let project = inferred_project.unwrap_or_else(|| "ephemeral".to_owned());
        ml_exp_core::identity::validate_id(&project)
            .map_err(why!(cloud::Error::configuration()))?;

        let (_, nonce) =
            projects::transition_context().map_err(why!(cloud::Error::configuration()))?;
        let exec_id = canonical::digest(&json!(["ephemeral-exec.v1", now, nonce, req.executor]))
            .map_err(why!(cloud::Error::evidence()))?[..32]
            .to_owned();

        let code_grant = if let Some(ref code_src) = req.code_source_id {
            ml_exp_core::sources::validate_source_id(code_src)
                .map_err(why!(cloud::Error::configuration()))?;
            self.sources
                .code_manifest(&project, code_src)
                .map_err(why!(cloud::Error {
                    code: "SOURCE_NOT_FOUND".into(),
                    http_status: Some(404),
                    uncertain: false,
                }))?;
            let ch = self
                .exchange
                .as_ref()
                .ok_or_else(cloud::Error::configuration)?
                .exec_code_channel(&self.workspace, &project, &exec_id, code_src)?;
            Some((code_src.clone(), ch.url, ch.token))
        } else {
            None
        };

        let inferred_runtime_name = mounted_targets
            .iter()
            .find_map(|(proj, run_id, attempt_id)| {
                let stem = Self::attempt_slot(proj, run_id, attempt_id).ok()?;
                let v = read(&self.slots, &format!("{stem}.json")).ok()?;
                let img = v["execution"]["job"]["image"].as_str()?;
                img.strip_prefix("agent-runtime/")
                    .and_then(|rest| rest.split('@').next())
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| "host".to_owned());

        if backend.adapter.profile.is_agent() {
            let (any_online, any_exec) = self.agent_broker.exec_online_status(&req.executor);
            if !any_online {
                return Err(cloud::Error {
                    code: "AGENT_OFFLINE".into(),
                    http_status: Some(503),
                    uncertain: false,
                });
            }
            if !any_exec
                || (code_grant.is_some()
                    && !self
                        .agent_broker
                        .exec_with_code_online_status(&req.executor))
            {
                return Err(cloud::Error {
                    code: "AGENT_UPGRADE_REQUIRED".into(),
                    http_status: Some(409),
                    uncertain: false,
                });
            }
            let max_agent_gpus = backend.adapter.profile.max_gpus();
            if req.gpus > max_agent_gpus {
                return Err(cloud::Error::configuration());
            }
            self.agent_broker.enqueue_exec(
                exec_id.clone(),
                req.executor.clone(),
                inferred_runtime_name,
                req.gpus,
                req.cpus.clamp(1, 32),
                req.memory_gb.clamp(1, 256),
                req.max_time_seconds.clamp(30, 14_400),
                req.command,
                req.script,
                mounted_runs.clone(),
                req.env,
                code_grant,
            )?;
            return Ok(json!({
                "exec_id": exec_id,
                "executor": req.executor,
                "kind": "agent",
                "state": "QUEUED",
                "gpus": req.gpus,
                "job_id": Value::Null,
                "code_source_id": req.code_source_id,
                "mounted_runs": mounted_runs,
                "logs": [],
                "exit_code": Value::Null,
            }));
        }

        let image =
            self.resolve_exec_image(&req.executor, req.image.as_deref(), &mounted_targets)?;

        let mut cfg_obj = json!({
            "exec_id": exec_id,
            "mounted_runs": mounted_runs,
            "env_aliases": env_aliases,
            "env": req.env,
            "command": req.command,
            "script": req.script,
        });
        if let Some(ref ex) = self.exchange {
            if let Ok(out_ch) = ex.exec_output_channel(&self.workspace, &project, &exec_id) {
                cfg_obj["output_url"] = json!(out_ch.url);
                cfg_obj["output_token"] = json!(out_ch.token);
            }
        }
        if let Some((ref src_id, ref code_url, ref code_tok)) = code_grant {
            cfg_obj["code_source_id"] = json!(src_id);
            cfg_obj["code_url"] = json!(code_url);
            cfg_obj["code_token"] = json!(code_tok);
            cfg_obj["code_cache_dir"] = json!(format!(
                "{}/.code-cache/{src_id}",
                backend.definition.run_root.trim_end_matches('/')
            ));
        }
        let cfg_json = exec_config_argument(cfg_obj)?;

        let adapter = if req.gpus > 0 {
            &backend.adapter
        } else {
            backend.collector.as_ref().unwrap_or(&backend.adapter)
        };
        if req.gpus > adapter.profile.max_gpus() {
            return Err(cloud::Error::configuration());
        }
        let allocation = if req.gpus > 0 {
            match req
                .allocation
                .as_deref()
                .and_then(Allocation::parse_flexible)
            {
                Some(Allocation::AllowIdle) => Allocation::AllowIdle,
                Some(Allocation::IdleOnly) => Allocation::IdleOnly,
                _ => Allocation::Guaranteed,
            }
        } else {
            Allocation::Guaranteed
        };

        let job = Job {
            project: project.clone(),
            run_id: format!("exec-{exec_id}"),
            attempt_id: "attempt-001".into(),
            submission_token: exec_id.clone(),
            source_id: format!("source.{}", "0".repeat(64)),
            image: image.clone(),
            command: pai_exec_command(cfg_json)?,
            gpus: req.gpus,
            cpus: req.cpus.clamp(1, adapter.profile.max_cpus().min(64)),
            memory_gb: req
                .memory_gb
                .clamp(1, adapter.profile.max_memory_gb().min(512)),
            max_time_seconds: req.max_time_seconds.clamp(30, 14_400),
            priority: 5,
            read_only_storage: true,
        };
        job.validate()
            .map_err(why!(cloud::Error::configuration()))?;

        let saved = SavedExec {
            exec_id: exec_id.clone(),
            executor: req.executor.clone(),
            project: project.clone(),
            created_at: now.to_owned(),
            job: job.clone(),
            mounted_runs: mounted_runs.clone(),
            code_source_id: req.code_source_id.clone(),
            allocation: (req.gpus > 0).then_some(allocation),
        };
        let slot_name = exec_slot_name(&exec_id)?;
        self.slots
            .replace_regular(OsStr::new(&slot_name), &encode(&saved)?)
            .map_err(io)?;

        let status =
            self.submit_once_or_reconcile(adapter, &job, allocation, &|| Ok(()), cancelled)?;
        let state = status["observation"]["state"]
            .as_str()
            .unwrap_or("QUEUED")
            .to_owned();
        let job_id = status["handle"]["job_id"].as_str().map(str::to_owned);

        Ok(json!({
            "exec_id": exec_id,
            "executor": req.executor,
            "kind": "pai-dlc",
            "state": state,
            "job_id": job_id,
            "image": image,
            "mounted_runs": mounted_runs,
            "logs": [],
            "exit_code": Value::Null,
        }))
    }

    /// Poll status + live pod stdout/stderr logs for an ephemeral 0-GPU PAI exec job.
    pub fn poll_ephemeral_exec(
        &self,
        exec_id: &str,
        max_lines: u32,
        cancelled: &AtomicBool,
    ) -> cloud::Result<Value> {
        let slot_name = exec_slot_name(exec_id)?;
        if let Some(view) = self.agent_broker.get_exec(exec_id, max_lines) {
            return Ok(view);
        }
        if !self
            .slots
            .entry_exists(OsStr::new(&slot_name))
            .map_err(io)?
        {
            return Err(cloud::Error {
                code: "EXEC_NOT_FOUND".into(),
                http_status: Some(404),
                uncertain: false,
            });
        }
        let saved: SavedExec = serde_json::from_value(read(&self.slots, &slot_name)?)
            .map_err(why!(cloud::Error::evidence()))?;
        let backend = self.backend(&saved.executor)?;
        let adapter = if saved.job.gpus > 0 {
            &backend.adapter
        } else {
            backend.collector.as_ref().unwrap_or(&backend.adapter)
        };
        let allocation = saved.allocation.unwrap_or(Allocation::Guaranteed);
        let status =
            self.sync_outbox
                .reconcile(adapter, &saved.job, allocation, &|| Ok(()), cancelled)?;
        let state = status["observation"]["state"]
            .as_str()
            .unwrap_or("QUEUED")
            .to_owned();
        let job_id = status["handle"]["job_id"].as_str().map(str::to_owned);

        let out_slot = exec_output_slot_name(exec_id)?;
        let pushed: Option<SavedExecOutput> = self
            .slots
            .entry_exists(OsStr::new(&out_slot))
            .ok()
            .filter(|&ok| ok)
            .and_then(|_| read(&self.slots, &out_slot).ok())
            .and_then(|v| serde_json::from_value(v).ok());

        let (mut logs, mut exit_code) = match pushed {
            Some(ref p) if !p.lines.is_empty() || p.finished => {
                let cap = (max_lines.clamp(100, 4000)) as usize;
                let start_idx = p.lines.len().saturating_sub(cap);
                (p.lines[start_idx..].to_vec(), p.exit_code)
            }
            _ => (Vec::new(), None),
        };

        if logs.is_empty() && exit_code.is_none() {
            if let Ok(handle) = serde_json::from_value::<crate::backends::cloud::adapter::Handle>(
                status["handle"].clone(),
            ) {
                if let Ok(diag) = adapter.pai_exec_diagnostics(
                    &saved.job,
                    &handle,
                    max_lines.clamp(100, 4000),
                    cancelled,
                ) {
                    let (d_logs, d_exit) = extract_exec_logs_and_exit(&diag);
                    logs = d_logs;
                    exit_code = d_exit;
                }
            }
        }

        if exit_code.is_none() {
            exit_code = match state.as_str() {
                "SUCCEEDED" => Some(0),
                "FAILED" | "TIMEOUT" | "CANCELLED" => Some(1),
                _ => None,
            };
        }

        Ok(json!({
            "exec_id": saved.exec_id,
            "executor": saved.executor,
            "kind": "pai-dlc",
            "state": state,
            "job_id": job_id,
            "mounted_runs": saved.mounted_runs,
            "logs": logs,
            "exit_code": exit_code,
        }))
    }

    /// Receive streamed stdout/stderr lines + optional exit code from an ephemeral
    /// PAI `ml-exp exec` launcher before the short-lived Kubernetes pod is torn down.
    pub fn receive_exec_output(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        token: &str,
        body: &Value,
    ) -> cloud::Result<Value> {
        use subtle::ConstantTimeEq;
        let denied = || cloud::Error {
            code: "WORKER_AUTH_DENIED".into(),
            http_status: Some(403),
            uncertain: false,
        };
        if attempt != "attempt-001" {
            return Err(denied());
        }
        let Some(exec_id) = run.strip_prefix("exec-") else {
            return Err(denied());
        };
        let slot_name = exec_slot_name(exec_id).map_err(|_| denied())?;
        let expected = self
            .exchange
            .as_ref()
            .ok_or_else(denied)?
            .exec_output_channel(&self.workspace, project, exec_id)?;
        if !bool::from(expected.token.as_bytes().ct_eq(token.as_bytes())) {
            return Err(denied());
        }
        if !self
            .slots
            .entry_exists(OsStr::new(&slot_name))
            .map_err(io)?
        {
            return Err(denied());
        }
        let saved: SavedExec = serde_json::from_value(read(&self.slots, &slot_name)?)
            .map_err(why!(cloud::Error::evidence()))?;
        if !saved.project.is_empty() && saved.project != project {
            return Err(denied());
        }
        let out_doc = SavedExecOutput::from_payload(body)?;
        let out_slot = exec_output_slot_name(exec_id)?;
        self.slots
            .replace_regular(OsStr::new(&out_slot), &encode(&out_doc)?)
            .map_err(io)?;
        Ok(json!({"recorded": true}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_exp_core::cloud::pai;

    #[test]
    fn exec_output_round_trips_long_json_and_redacts_beyond_4096() {
        let record = json!({"data": "x".repeat(8192), "end": "λ"});
        let line = record.to_string();
        let prefix = "z".repeat(4096);
        let payload = json!({
            "lines": [line, format!("{prefix} password=synthetic")],
            "exit_code": 0,
            "finished": true
        });
        let output = SavedExecOutput::from_payload(&payload).unwrap();
        let saved: SavedExecOutput = serde_json::from_slice(&encode(&output).unwrap()).unwrap();
        assert_eq!(saved.lines[0], line);
        assert_eq!(
            serde_json::from_str::<Value>(&saved.lines[0]).unwrap(),
            record
        );
        assert_eq!(saved.lines[1], format!("{prefix} password=<redacted>"));
        assert_eq!(saved.exit_code, Some(0));
        assert!(saved.finished);
    }

    #[test]
    fn exec_provider_fallback_keeps_complete_rows_within_tail_budget() {
        let line = json!({"data": "y".repeat(8192)}).to_string();
        let marker = format!("{EXIT_MARKER}0");
        let rows = json!(["older", line, marker]);
        let logs = pai::exec_log_tail(&rows, 2);
        assert_eq!(
            logs,
            pai::exec_log_tail(&json!(format!("{line}\n{marker}\n")), 2)
        );
        let diag = experiment_redact::redact_json(json!({"pods": [{"logs": logs}]}));
        assert_eq!(extract_exec_logs_and_exit(&diag), (vec![line], Some(0)));
        let oversized = json!(["x".repeat(256 * 1024), "last"]);
        assert_eq!(pai::exec_log_tail(&oversized, 2), vec!["last"]);
    }
}

#[cfg(test)]
mod config_tests {
    use super::*;
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use flate2::read::ZlibDecoder;
    use ml_exp_core::cloud::{MAX_COMMAND_ARG_BYTES, shell_join};
    use std::io::Read as _;

    #[test]
    fn large_inline_scripts_round_trip_with_cached_code() {
        for size in [28 * 1024, 85 * 1024, MAX_SCRIPT_BYTES] {
            let mut script = "# 'λ'\n".repeat(size / 7);
            script.push_str(&" ".repeat(size - script.len()));
            let source = format!("source.{}", "a".repeat(64));
            let cfg = json!({"script":script,"code_source_id":source,"mounted_runs":{}});
            let raw = cfg.to_string();
            assert_eq!(shell_join(&[raw]).is_err(), size > MAX_COMMAND_ARG_BYTES);
            let arg = exec_config_argument(cfg).unwrap();
            assert!(shell_join(std::slice::from_ref(&arg)).is_ok());
            assert!(pai_exec_command(arg.clone()).is_ok());
            let packed: Value = serde_json::from_str(&arg).unwrap();
            assert_eq!(packed["code_source_id"], source);
            assert!(packed["script"].is_null());
            let bytes = STANDARD
                .decode(packed["script_zlib"].as_str().unwrap())
                .unwrap();
            let mut decoded = String::new();
            ZlibDecoder::new(bytes.as_slice())
                .read_to_string(&mut decoded)
                .unwrap();
            assert_eq!(decoded, script);
        }
    }

    #[test]
    fn packed_script_can_fit_one_argument_but_exceed_the_pai_command_budget() {
        let mut state = 1_u32;
        let bytes: Vec<u8> = (0..30 * 1024)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect();
        let mut script = format!("#{}", STANDARD.encode(bytes));
        script.push_str(&" ".repeat(85 * 1024 - script.len()));
        let arg = exec_config_argument(json!({"script":script})).unwrap();
        assert!(arg.contains("script_zlib"));
        assert!(arg.len() < MAX_COMMAND_ARG_BYTES);
        let err = pai_exec_command(arg).unwrap_err();
        assert_eq!(err.code, "EXEC_CONFIG_TOO_LARGE");
        assert_eq!(err.http_status, Some(422));
        assert!(!err.uncertain);
    }

    #[test]
    fn user_command_boundary_includes_launcher_and_shell_quoting() {
        let mut cfg = json!({"script":null,"env":{"DATA":"λ'"}});
        let initial = pai_exec_command(exec_config_argument(cfg.clone()).unwrap()).unwrap();
        let remaining = 32 * 1024 - shell_join(&initial).unwrap().len();
        let padding = "x".repeat(remaining);
        cfg["env"]["DATA"] = json!(format!("λ'{padding}"));
        let command = pai_exec_command(exec_config_argument(cfg.clone()).unwrap()).unwrap();
        assert_eq!(shell_join(&command).unwrap().len(), 32 * 1024);
        cfg["env"]["DATA"] = json!(format!("λ'{padding}x"));
        let arg = exec_config_argument(cfg).unwrap();
        assert!(arg.len() < 32 * 1024);
        let err = pai_exec_command(arg).unwrap_err();
        assert_eq!(err.code, "EXEC_CONFIG_TOO_LARGE");
        assert_eq!(err.http_status, Some(422));
    }

    #[test]
    fn code_metadata_counts_toward_the_argument_limit() {
        let mut cfg = json!({"script":"#", "env":{"DATA":""}});
        let remaining = MAX_COMMAND_ARG_BYTES - cfg.to_string().len();
        cfg["env"]["DATA"] = json!("x".repeat(remaining));
        assert_eq!(exec_config_argument(cfg.clone()).unwrap(), cfg.to_string());
        cfg["code_source_id"] = json!(format!("source.{}", "b".repeat(64)));
        let err = exec_config_argument(cfg).unwrap_err();
        assert_eq!(err.code, "EXEC_CONFIG_TOO_LARGE");
        assert_eq!(err.http_status, Some(422));
    }
}
