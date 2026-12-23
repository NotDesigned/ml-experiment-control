//! The Python wrapper that runs an evaluation and collects its metrics.
use super::*;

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

pub(super) fn fetch_existing_training_metrics_and_step(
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
