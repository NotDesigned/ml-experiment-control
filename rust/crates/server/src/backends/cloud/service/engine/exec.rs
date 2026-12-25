//! Ephemeral 0-GPU read-only CPFS diagnostic execution (`ml-exp exec`).
//! Never creates a Run in the main `projects/` / `runs` registry, so `ml-exp ls`
//! and `ml-exp status` remain completely clean.
use super::*;
use ml_exp_core::cloud::{Job, pai::Allocation};
use std::collections::BTreeMap;

mod jobs;
mod output;
mod running;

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
    /// Shared datasets, or public OSS directories that PAI mounts read-only.
    #[serde(default)]
    pub shared_data: Vec<String>,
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

def last_lines(lines):
    kept, room = [], 2044 * 1024  # The server refuses a body over 2 MiB.
    for line in reversed(lines[-4000:]):
        room -= len(json.dumps(line)) + 2
        if room < 0:
            break
        kept.append(line)
    return kept[::-1]

def push_output(lines_buf, exit_code=None, finished=False):
    if not out_url or not out_tok:
        return
    body = json.dumps({
        "lines": last_lines(lines_buf),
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

/// What the provider says about a job that wrote no line itself.
pub(crate) fn provider_reason(diag: &Value) -> Vec<String> {
    let said = ["reason_code", "reason_message", "sub_status"]
        .iter()
        .filter_map(|field| diag[*field].as_str())
        .chain(
            diag["events"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str),
        );
    said.filter(|text| !text.is_empty())
        .map(|text| format!("[provider] {text}"))
        .collect()
}

impl Service {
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
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod config_tests;
