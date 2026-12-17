//! One-command post-hoc in-place evaluation (`ml-exp attach-eval <RUN> -- <CMD...>`).
//!
//! Mounts `<RUN>`'s `state/` & latest checkpoint on the target executor without creating
//! a separate Run row in `ml-exp list`, runs the evaluation command (or ingests a local
//! `--metrics-file`), and appends the resulting `eval/*` scalar metrics directly back onto
//! `<RUN>`'s Attempt via `/api/runs/{project}/{run}/attempts/{attempt}/derived-metrics`.
use crate::{
    Client, Error,
    observation::{self, Selection},
    projects, read, sources, status,
};
use ml_exp_core::records::{DERIVED_MAX_BYTES, DERIVED_MAX_RECORDS};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub const ATTACH_EVAL_JSON_MARKER: &str = "ML_EXPD_ATTACH_EVAL_JSON=";

pub type EvalMetricRow = (String, f64, Option<i64>);

pub struct AttachEvalOptions {
    pub project: String,
    pub run_id: String,
    pub attempt_id: Option<String>,
    pub executor: Option<String>,
    pub gpus: u32,
    pub allocation: Option<String>,
    pub cpus: u32,
    pub memory_gb: u32,
    pub time_seconds: u64,
    pub checkpoint: Option<String>,
    pub with_code: Option<PathBuf>,
    pub no_code: bool,
    pub exclude: Vec<String>,
    pub env: Vec<(String, String)>,
    pub metric_prefix: String,
    pub step_override: Option<i64>,
    pub metrics_file: Option<PathBuf>,
    pub dry_run: bool,
    pub json_mode: bool,
    pub command: Vec<String>,
}

const SKIP_COORDINATE_KEYS: &[&str] = &[
    "step",
    "global_step",
    "iter",
    "iteration",
    "epoch",
    "timestamp",
    "time",
    "wall_time",
    "elapsed_seconds",
];

fn is_coordinate_key(k: &str) -> bool {
    let low = k.trim().to_ascii_lowercase();
    SKIP_COORDINATE_KEYS.contains(&low.as_str())
}

fn sanitize_metric_segment(seg: &str) -> String {
    let trimmed = seg.trim().trim_matches('/');
    let mut out = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '/' | '_' | '-' | '.') {
            out.push(ch);
        } else if ch.is_whitespace() {
            out.push('_');
        }
    }
    out
}

fn flatten_numeric_object(
    prefix: &str,
    map: &Map<String, Value>,
    depth: usize,
    out: &mut Vec<(String, f64, Option<String>)>,
) {
    if depth > 6 {
        return;
    }
    // Check if this object itself is a canonical `{"name": "...", "value": 1.23, "unit": "..."}` record.
    if let (Some(name), Some(val)) = (
        map.get("name").and_then(Value::as_str),
        map.get("value")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite()),
    ) {
        let unit = map
            .get("unit")
            .and_then(Value::as_str)
            .filter(|u| !u.trim().is_empty())
            .map(str::to_owned);
        out.push((name.to_owned(), val, unit));
        return;
    }

    for (k, v) in map {
        if depth == 0 && is_coordinate_key(k) {
            continue;
        }
        let clean_k = sanitize_metric_segment(k);
        if clean_k.is_empty() {
            continue;
        }
        let full_key = if prefix.is_empty() {
            clean_k
        } else {
            format!("{prefix}/{clean_k}")
        };
        match v {
            Value::Number(n) => {
                if let Some(f) = n.as_f64().filter(|f| f.is_finite()) {
                    out.push((full_key, f, None));
                }
            }
            Value::Object(child) => {
                flatten_numeric_object(&full_key, child, depth + 1, out);
            }
            _ => {}
        }
    }
}

fn infer_step_from_object(map: &Map<String, Value>) -> Option<i64> {
    for key in ["step", "global_step", "iteration", "iter"] {
        if let Some(v) = map.get(key) {
            let parsed = v
                .as_i64()
                .or_else(|| v.as_u64().and_then(|u| i64::try_from(u).ok()))
                .or_else(|| {
                    v.as_f64()
                        .filter(|f| f.is_finite())
                        .map(|f| f.round() as i64)
                });
            if let Some(s) = parsed.filter(|&s| s >= 0) {
                return Some(s);
            }
        }
    }
    None
}

/// Normalize raw JSON objects (from `metrics.jsonl`, `eval_results.json`, or stdout `ML_EXP_METRIC`)
/// into deduplicated canonical derived-metrics JSONL records, avoiding collisions with any
/// existing training-time metric names on the Attempt.
pub fn normalize_eval_objects_to_derived_jsonl(
    objects: &[Value],
    metric_prefix: &str,
    default_step: Option<i64>,
    training_names: &BTreeSet<String>,
) -> Result<(String, Vec<EvalMetricRow>), Error> {
    let norm_prefix = {
        let p = sanitize_metric_segment(metric_prefix);
        if p.is_empty() {
            String::new()
        } else {
            format!("{p}/")
        }
    };

    // Deduplicate by `(final_name, step)` preserving latest value in stream order.
    let mut ordered: BTreeMap<(String, Option<i64>), (f64, String)> = BTreeMap::new();

    for item in objects {
        let Some(map) = item.as_object() else {
            continue;
        };
        if map.get("ml_exp") == Some(&json!(1)) && !map.get("value").is_some_and(Value::is_number) {
            continue; // SDK config headers and failed observations are not scores.
        }
        let step = infer_step_from_object(map).or(default_step);
        let mut extracted = Vec::new();
        flatten_numeric_object("", map, 0, &mut extracted);
        for (raw_name, val, unit_opt) in extracted {
            if !val.is_finite() {
                continue;
            }
            let clean = sanitize_metric_segment(&raw_name);
            if clean.is_empty() {
                continue;
            }
            // Skip internal throughput/process counters if a script happened to dump them alongside eval.
            if clean.starts_with("train/") || clean.starts_with("perf/") {
                continue;
            }
            let mut candidate = if !norm_prefix.is_empty() && !clean.starts_with(&norm_prefix) {
                format!("{norm_prefix}{clean}")
            } else {
                clean
            };
            if training_names.contains(&candidate) {
                let alt = if !norm_prefix.is_empty() && !candidate.starts_with(&norm_prefix) {
                    format!("{norm_prefix}{candidate}")
                } else {
                    format!("{candidate}_posthoc")
                };
                if training_names.contains(&alt) {
                    continue;
                }
                candidate = alt;
            }
            let unit = unit_opt.unwrap_or_else(|| "scalar".to_owned());
            ordered.insert((candidate, step), (val, unit));
        }
    }

    if ordered.is_empty() {
        return Err(Error::Submit(
            "evaluation finished with exit code 0, but no numeric metrics were found in \
             ml_exp.log(), $EVAL_RESULTS_PATH (*eval*.json / *results*.json), or `ML_EXP_METRIC {...}` stdout lines"
                .into(),
        ));
    }
    if ordered.len() > DERIVED_MAX_RECORDS {
        return Err(Error::Submit(format!(
            "evaluation produced {} metric records (limit {DERIVED_MAX_RECORDS})",
            ordered.len()
        )));
    }

    let mut jsonl = String::new();
    let mut summary = Vec::with_capacity(ordered.len());
    for ((name, step_opt), (val, unit)) in ordered {
        let mut rec = Map::new();
        rec.insert("name".into(), json!(name));
        rec.insert("value".into(), json!(val));
        rec.insert("unit".into(), json!(unit));
        if let Some(s) = step_opt {
            rec.insert("step".into(), json!(s));
        }
        let line = serde_json::to_string(&Value::Object(rec)).map_err(|_| Error::Response)?;
        jsonl.push_str(&line);
        jsonl.push('\n');
        summary.push((name, val, step_opt));
    }
    if jsonl.len() > DERIVED_MAX_BYTES {
        return Err(Error::Submit(
            "derived evaluation batch exceeds 2 MiB limit".into(),
        ));
    }
    Ok((jsonl, summary))
}

/// Parse a local JSON or JSONL file into `Vec<Value>` objects for `--metrics-file`.
pub fn parse_local_metrics_file(path: &Path) -> Result<Vec<Value>, Error> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        Error::Submit(format!(
            "cannot read --metrics-file {}: {e}",
            path.display()
        ))
    })?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(Error::Submit(format!(
            "--metrics-file {} is empty",
            path.display()
        )));
    }
    if let Ok(whole) = serde_json::from_str::<Value>(trimmed) {
        match whole {
            Value::Object(_) => return Ok(vec![whole]),
            Value::Array(arr) => return Ok(arr),
            _ => {}
        }
    }
    let mut out = Vec::new();
    for (idx, line) in trimmed.lines().enumerate() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(l).map_err(|e| {
            Error::Submit(format!(
                "invalid JSON on line {} of {}: {e}",
                idx + 1,
                path.display()
            ))
        })?;
        out.push(val);
    }
    Ok(out)
}

/// Build the remote Python wrapper executed inside `/api/exec` for `ml-exp attach-eval`.
pub fn build_attach_eval_python_wrapper() -> &'static str {
    r#"import json, os, pathlib, re, subprocess, sys

mounts = json.loads(os.environ.get("MOUNTED_RUNS_JSON") or "{}")
target_run = os.environ.get("ML_EXP_ATTACH_EVAL_RUN", "")
state_path = mounts.get(target_run) or (next(iter(mounts.values())) if mounts else "")
ckpt_hint = os.environ.get("ML_EXP_ATTACH_EVAL_CKPT_HINT", "").strip()

def discover_checkpoint(root_str, hint):
    if not root_str:
        return None
    root = pathlib.Path(root_str)
    if not root.exists():
        return None
    if hint:
        cand = root / hint
        if cand.exists():
            return cand
        matches = list(root.rglob(hint))
        if matches:
            return matches[0]
    step_re = re.compile(r"(?:step|iter|ckpt|checkpoint)[_-]?(\d+)", re.IGNORECASE)
    exts = {".pt", ".pth", ".safetensors", ".ckpt", ".bin"}
    scored = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_depth = len(pathlib.Path(dirpath).relative_to(root).parts)
        if rel_depth > 5:
            dirnames[:] = []
            continue
        for fn in filenames:
            p = pathlib.Path(dirpath) / fn
            if p.suffix.lower() in exts:
                m = step_re.search(fn) or step_re.search(str(p.parent.name))
                step_n = int(m.group(1)) if m else -1
                try:
                    mt = p.stat().st_mtime
                except OSError:
                    mt = 0.0
                is_latest_alias = fn.lower().startswith(("latest", "last", "final"))
                scored.append((step_n, 1 if is_latest_alias else 0, mt, p))
    if scored:
        scored.sort(key=lambda x: (x[0], x[1], x[2]))
        return scored[-1][3]
    return None

import tempfile

env = os.environ.copy()
work = pathlib.Path.cwd()
if env.pop("ML_EXP_SLURM_EVAL_SOURCE", "") == "1":
    work = pathlib.Path(env["SOURCE_DIR"])
    previous = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(work) + (os.pathsep + previous if previous else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
# Never discover results in the source tree or a mounted Run.
scratch = tempfile.TemporaryDirectory(prefix="attach-eval-")
out_dir = pathlib.Path(scratch.name).resolve()
output_identity = out_dir.stat()

def fresh_output(path):
    try:
        return (not out_dir.is_symlink()
                and os.path.samestat(output_identity, out_dir.stat())
                and path.resolve(strict=True) == path
                and path.is_file() and path.stat().st_nlink == 1)
    except (OSError, RuntimeError):
        return False
metrics_path = out_dir / "metrics.jsonl"
eval_results_path = out_dir / "eval_results.json"

env["OUTPUT_DIR"] = str(out_dir)
env["ML_EXP_METRICS_FILE"] = str(metrics_path)
env["EVAL_RESULTS_PATH"] = str(eval_results_path)
if state_path:
    env["STATE_DIR"] = state_path
    env["MOUNT_STATE_DIR"] = state_path
    env["RESUME_DIR"] = state_path
ckpt = discover_checkpoint(state_path, ckpt_hint)
if ckpt is not None:
    env["CHECKPOINT_PATH"] = str(ckpt)
    env["CHECKPOINT_DIR"] = str(ckpt.parent)
    print(f"[attach-eval] mounted state={state_path} checkpoint={ckpt}", flush=True)
elif state_path:
    env["CHECKPOINT_DIR"] = state_path
    print(f"[attach-eval] mounted state={state_path} (no *.pt/*.safetensors file auto-detected)", flush=True)

raw_argv = json.loads(os.environ["ML_EXP_ATTACH_EVAL_ARGV_JSON"])
def expand_token(tok):
    for k in ("CHECKPOINT_PATH", "CHECKPOINT_DIR", "RESUME_DIR", "STATE_DIR", "MOUNT_STATE_DIR", "OUTPUT_DIR", "EVAL_RESULTS_PATH", "SOURCE_DIR"):
        if k in env:
            tok = tok.replace("${" + k + "}", env[k]).replace("$" + k, env[k])
    return tok
argv = [expand_token(a) for a in raw_argv]

inline_objs = []
proc = subprocess.Popen(argv, cwd=str(work), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()
    s = line.strip()
    if s.startswith("ML_EXP_METRIC "):
        try:
            inline_objs.append(json.loads(s[len("ML_EXP_METRIC "):].strip()))
        except Exception:
            pass
rc = proc.wait()
if rc != 0:
    sys.exit(rc)

collected = []
if fresh_output(metrics_path):
    for ln in metrics_path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if ln:
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    collected.append(obj)
            except Exception:
                pass

for jp in sorted(out_dir.rglob("*.json")):
    if jp.name.startswith(".") or not fresh_output(jp):
        continue
    try:
        data = json.loads(jp.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            collected.append(data)
        elif isinstance(data, list):
            collected.extend(item for item in data if isinstance(item, dict))
    except Exception:
        pass

scratch.cleanup()
collected.extend(inline_objs)
payload_json = json.dumps(collected, separators=(",", ":"), ensure_ascii=True)
print("ML_EXPD_ATTACH_EVAL_JSON=" + payload_json, flush=True)
"#
}

fn fetch_existing_training_metrics_and_step(
    client: &Client,
    project: &str,
    run_id: &str,
    attempt_id: &str,
) -> (BTreeSet<String>, Option<i64>) {
    let mut names = BTreeSet::new();
    let mut max_step: Option<i64> = None;
    let sel = Selection {
        project: Some(project),
        run: Some(run_id),
        attempt: Some(attempt_id),
    };
    if let Ok(payload) = read::observe(
        client,
        None,
        sel,
        read::View::Metrics {
            max_points: 10_000,
            names: None,
        },
    ) {
        if let Some(records) = payload.get("records").and_then(Value::as_array) {
            for rec in records {
                let is_derived =
                    rec.get("source").and_then(Value::as_str) == Some("derived-post-hoc");
                if !is_derived {
                    if let Some(n) = rec.get("name").and_then(Value::as_str) {
                        names.insert(n.to_owned());
                    }
                }
                if let Some(s) = rec
                    .get("step")
                    .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)))
                {
                    max_step = Some(max_step.map_or(s, |prev| prev.max(s)));
                }
            }
        }
    }
    (names, max_step)
}

pub fn execute(client: &Client, opts: AttachEvalOptions) -> Result<Value, Error> {
    if opts.metrics_file.is_none() && opts.command.is_empty() {
        return Err(Error::Submit(
            "specify an evaluation command after `--` (`ml-exp attach-eval <RUN> -- python ...`) \
             or pass `--metrics-file <eval_results.json>`"
                .into(),
        ));
    }

    let health = client.health()?;
    let sel = Selection {
        project: Some(&opts.project),
        run: Some(&opts.run_id),
        attempt: opts.attempt_id.as_deref(),
    };
    let run_status = status::observe(client, &health, None, sel, false)?;
    let state = run_status["scheduler"]["state"]
        .as_str()
        .unwrap_or("UNKNOWN");
    if !matches!(
        state,
        "SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT" | "PREEMPTED"
    ) {
        return Err(Error::Submit(format!(
            "Run '{}/{}' is currently {state}; wait until the training Attempt ends before attaching post-hoc evaluation metrics",
            opts.project, opts.run_id
        )));
    }
    let attempt_id = opts
        .attempt_id
        .clone()
        .or_else(|| run_status["attempt_id"].as_str().map(str::to_owned))
        .ok_or(Error::Observation("target Run has no Attempt"))?;
    let run_executor = run_status["scheduler"]["backend"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let resolved_executor = opts.executor.clone().or(run_executor.clone());
    let frozen_code_source = run_status
        .pointer("/identity/code_source_id")
        .and_then(Value::as_str)
        .or_else(|| {
            run_status
                .pointer("/identity/environment_source_id")
                .and_then(Value::as_str)
        })
        .filter(|s| s.starts_with("source."))
        .map(str::to_owned);
    let status_step = run_status
        .pointer("/model/step")
        .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)));

    let (training_names, history_step) =
        fetch_existing_training_metrics_and_step(client, &opts.project, &opts.run_id, &attempt_id);
    let effective_step = opts.step_override.or(status_step).or(history_step);

    // Mode A: Direct local `--metrics-file` ingestion without launching a remote job.
    if let Some(ref local_file) = opts.metrics_file {
        let raw_objs = parse_local_metrics_file(local_file)?;
        let (jsonl, summary) = normalize_eval_objects_to_derived_jsonl(
            &raw_objs,
            &opts.metric_prefix,
            effective_step,
            &training_names,
        )?;
        if opts.dry_run {
            return Ok(json!({
                "dry_run": true,
                "mode": "metrics_file",
                "project": opts.project,
                "run_id": opts.run_id,
                "attempt_id": attempt_id,
                "step": effective_step,
                "metrics_count": summary.len(),
                "metrics": summary.iter().map(|(k, v, s)| json!({"name": k, "value": v, "step": s})).collect::<Vec<_>>(),
            }));
        }
        return post_derived_jsonl(
            client,
            &opts.project,
            &opts.run_id,
            &attempt_id,
            &jsonl,
            &summary,
            None,
        );
    }

    // Mode B: Execute evaluation command mounting `<RUN>`'s `state/` & checkpoint, then attach metrics.
    let Some(target_executor) = resolved_executor else {
        return Err(Error::Submit(
            "could not infer target executor from Run; pass `--executor <NAME>`".into(),
        ));
    };
    let code_source_id = if opts.no_code {
        None
    } else if let Some(ref code_dir) = opts.with_code {
        if client
            .get(&format!(
                "/api/projects/{}",
                observation::segment(&opts.project)?
            ))
            .is_err()
        {
            let create = projects::plan(projects::Command::Create {
                project: &opts.project,
                title: None,
            })?;
            let _ = projects::execute(client, &create, &health);
        }
        let (sid, reused, archive) = sources::ensure_published_directory(
            client,
            &opts.project,
            code_dir,
            &opts.exclude,
            &health,
        )?;
        if !opts.json_mode {
            if let Some(warn) = archive.large_bundle_warning(sources::LARGE_BUNDLE_WARN_BYTES) {
                eprintln!("[attach-eval] WARNING: {warn}");
            }
            if reused {
                eprintln!(
                    "[attach-eval] Code: reused existing {} (0 B uploaded, {} files)",
                    &sid[..sid.len().min(20)],
                    archive.paths.len()
                );
            } else {
                eprintln!(
                    "[attach-eval] Code: uploaded {} ({} files, {:.2} MiB)",
                    &sid[..sid.len().min(20)],
                    archive.paths.len(),
                    archive.bytes as f64 / (1024.0 * 1024.0)
                );
            }
        }
        Some(sid)
    } else {
        frozen_code_source
    };

    if opts.dry_run {
        return Ok(json!({
            "dry_run": true,
            "mode": "remote_eval",
            "project": opts.project,
            "run_id": opts.run_id,
            "attempt_id": attempt_id,
            "executor": target_executor,
            "gpus": opts.gpus,
            "allocation": opts.allocation,
            "cpus": opts.cpus,
            "memory_gb": opts.memory_gb,
            "max_time_seconds": opts.time_seconds,
            "code_source_id": code_source_id,
            "checkpoint_hint": opts.checkpoint,
            "step": effective_step,
            "command": opts.command,
        }));
    }

    let mut env_map: Map<String, Value> = opts
        .env
        .into_iter()
        .map(|(k, v)| (k, Value::String(v)))
        .collect();
    let argv_json = serde_json::to_string(&opts.command).map_err(|_| Error::Response)?;
    env_map.insert(
        "ML_EXP_ATTACH_EVAL_ARGV_JSON".into(),
        Value::String(argv_json),
    );
    env_map.insert(
        "ML_EXP_ATTACH_EVAL_RUN".into(),
        Value::String(opts.run_id.clone()),
    );
    env_map.insert(
        "ML_EXP_ATTACH_EVAL_ATTEMPT".into(),
        Value::String(attempt_id.clone()),
    );
    if let Some(ref ckpt) = opts.checkpoint {
        env_map.insert(
            "ML_EXP_ATTACH_EVAL_CKPT_HINT".into(),
            Value::String(ckpt.clone()),
        );
    }

    let exec_body = json!({
        "executor": target_executor,
        "project": opts.project,
        "mount_runs": [format!("{}/{}", opts.project, opts.run_id)],
        "command": [],
        "script": build_attach_eval_python_wrapper(),
        "gpus": opts.gpus,
        "allocation": opts.allocation,
        "cpus": opts.cpus,
        "memory_gb": opts.memory_gb,
        "max_time_seconds": opts.time_seconds,
        "env": env_map,
        "code_source_id": code_source_id,
    });

    let mut doc = client.post("/api/exec", &exec_body)?;
    let exec_id = doc["exec_id"].as_str().unwrap_or("").to_owned();
    let kind = doc["kind"].as_str().unwrap_or("pai-dlc").to_owned();
    if !opts.json_mode {
        let jid = doc["job_id"]
            .as_str()
            .map(|j| format!(" ({j})"))
            .unwrap_or_default();
        eprintln!(
            "[attach-eval] launched {exec_id} on {target_executor}{jid} ({kind}, gpus={}, mount={}/{})",
            opts.gpus, opts.project, opts.run_id
        );
    }

    let mut printed_lines = 0usize;
    let mut captured_json: Option<String> = None;
    let mut consume_logs = |d: &Value| {
        if let Some(arr) = d.get("logs").and_then(Value::as_array) {
            for line in arr.iter().skip(printed_lines) {
                if let Some(s) = line.as_str() {
                    if let Some(rest) = s.strip_prefix(ATTACH_EVAL_JSON_MARKER) {
                        captured_json = Some(rest.trim().to_owned());
                    } else if !opts.json_mode {
                        println!("{s}");
                    }
                }
            }
            printed_lines = arr.len();
        }
    };
    consume_logs(&doc);

    let is_terminal = |s: &str| {
        matches!(
            s,
            "SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT" | "PREEMPTED"
        )
    };
    if matches!(kind.as_str(), "pai-dlc" | "agent")
        && !is_terminal(doc["state"].as_str().unwrap_or(""))
    {
        let poll_interval = if kind == "agent" {
            std::time::Duration::from_millis(600)
        } else {
            std::time::Duration::from_secs(2)
        };
        let deadline = std::time::Instant::now()
            + std::time::Duration::from_secs(opts.time_seconds.saturating_add(180));
        let mut transient_errs = 0u32;
        while std::time::Instant::now() < deadline {
            std::thread::sleep(poll_interval);
            match client.get(&format!("/api/exec/{exec_id}?lines=4000")) {
                Ok(next_doc) => {
                    transient_errs = 0;
                    doc = next_doc;
                }
                Err(err)
                    if crate::transport::is_transient_poll_error(&err) && transient_errs < 8 =>
                {
                    transient_errs += 1;
                    std::thread::sleep(std::time::Duration::from_secs(
                        u64::from(transient_errs).min(8),
                    ));
                    continue;
                }
                Err(err) => return Err(err),
            }
            consume_logs(&doc);
            if is_terminal(doc["state"].as_str().unwrap_or("")) {
                break;
            }
        }
    }

    let exec_state = doc["state"].as_str().unwrap_or("UNKNOWN");
    let exit_code = doc["exit_code"].as_i64().unwrap_or(1);
    if exec_state != "SUCCEEDED" || exit_code != 0 {
        return Err(Error::Submit(format!(
            "attach-eval job {exec_id} finished with state={exec_state} exit_code={exit_code}; no metrics were attached to {}/{}",
            opts.project, opts.run_id
        )));
    }

    let raw_payload = captured_json.ok_or_else(|| {
        Error::Submit(
            "attach-eval job exited 0, but evaluation wrapper payload marker was missing from logs"
                .into(),
        )
    })?;
    let raw_objs: Vec<Value> = serde_json::from_str(&raw_payload).map_err(|_| Error::Response)?;
    let (jsonl, summary) = normalize_eval_objects_to_derived_jsonl(
        &raw_objs,
        &opts.metric_prefix,
        effective_step,
        &training_names,
    )?;

    post_derived_jsonl(
        client,
        &opts.project,
        &opts.run_id,
        &attempt_id,
        &jsonl,
        &summary,
        Some(&exec_id),
    )
}

fn post_derived_jsonl(
    client: &Client,
    project: &str,
    run_id: &str,
    attempt_id: &str,
    jsonl: &str,
    summary: &[EvalMetricRow],
    exec_id: Option<&str>,
) -> Result<Value, Error> {
    let confirmation = format!("APPEND {project}/{run_id}/{attempt_id}");
    let path = format!(
        "/api/runs/{}/{}/attempts/{}/derived-metrics",
        observation::segment(project)?,
        observation::segment(run_id)?,
        observation::segment(attempt_id)?,
    );
    let sha256 = format!("{:x}", Sha256::digest(jsonl.as_bytes()));
    let resp = client.post(
        &path,
        &json!({
            "sha256": sha256,
            "records": jsonl,
            "confirmation": confirmation,
        }),
    )?;
    let mut metrics_map = Map::new();
    for (name, val, _) in summary {
        metrics_map.insert(name.clone(), json!(val));
    }
    let step_used = summary.first().and_then(|(_, _, s)| *s);
    Ok(json!({
        "project": project,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "exec_id": exec_id,
        "step": step_used,
        "attached_count": summary.len(),
        "attached_metrics": metrics_map,
        "batch": resp["batch"],
        "wandb": resp["wandb"],
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_nested_eval_results_and_avoids_training_name_conflicts() {
        let raw = vec![
            json!({
                "passkey_acc_mean": 0.9375,
                "ruler": {
                    "acc_mean": 0.712,
                    "niah_single": 0.98
                },
                "val/loss": 3.412,
                "train/loss": 3.500
            }),
            json!({
                "name": "eval/hellaswag_acc",
                "value": 0.541,
                "unit": "accuracy",
                "step": 9537
            }),
        ];
        let mut training_names = BTreeSet::new();
        training_names.insert("val/loss".into());
        training_names.insert("train/loss".into());

        let (jsonl, summary) =
            normalize_eval_objects_to_derived_jsonl(&raw, "eval", Some(9537), &training_names)
                .unwrap();
        let map: BTreeMap<String, (f64, Option<i64>)> =
            summary.into_iter().map(|(k, v, s)| (k, (v, s))).collect();
        assert_eq!(
            map.get("eval/passkey_acc_mean"),
            Some(&(0.9375, Some(9537)))
        );
        assert_eq!(map.get("eval/ruler/acc_mean"), Some(&(0.712, Some(9537))));
        assert_eq!(map.get("eval/ruler/niah_single"), Some(&(0.98, Some(9537))));
        // `val/loss` collided with training_names and was cleanly remapped to `eval/val/loss`!
        assert_eq!(map.get("eval/val/loss"), Some(&(3.412, Some(9537))));
        assert_eq!(map.get("eval/hellaswag_acc"), Some(&(0.541, Some(9537))));
        // `train/loss` was skipped.
        assert!(!map.contains_key("train/loss"));

        // Verify the emitted JSONL passes `ml_exp_core::records::derived_observations`!
        let parsed =
            ml_exp_core::records::derived_observations(jsonl.as_bytes(), &json!({})).unwrap();
        assert_eq!(parsed.len(), 5);
    }
}
