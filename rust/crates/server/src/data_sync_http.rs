//! Cross-cluster shared dataset sync (`POST /api/data/sync`, `GET /api/data/sync/{sync_id}`).
//! Supports:
//! - Same-filesystem Slurm <-> Slurm zero-copy alias registration (< 1s).
//! - Cross-cluster PAI <-> Slurm resumable, SHA256-verified chunked sync via OSS staging
//!   with automatic shared_datasets registration and OSS staging cleanup.
use crate::{
    AppState, api,
    error::{Error, error},
    http_effect::{self, OnTimeout},
};
use axum::{
    Router,
    body::Bytes,
    extract::{
        DefaultBodyLimit, Path, State,
        rejection::{BytesRejection, PathRejection},
    },
    routing::{get, post},
};
use ml_exp_core::datasets::SharedDataset;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    ffi::OsStr,
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

mod polling;
mod start;
#[cfg(test)]
mod tests;
use polling::get_sync;
use start::start_sync;

const MAX_CHUNKS: usize = 128; // up to 128 GiB at 1 GiB/chunk

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SyncRequest {
    name: String,
    from_executor: String,
    to_executor: String,
    #[serde(default)]
    src_path: Option<String>,
    #[serde(default)]
    dst_path: Option<String>,
    #[serde(default)]
    description: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SyncStatus {
    sync_id: String,
    name: String,
    from_executor: String,
    to_executor: String,
    mode: String,
    state: String,
    phase: String,
    src_path: String,
    dst_path: String,
    #[serde(default)]
    detail: Option<String>,
    #[serde(default)]
    registered_executors: Vec<String>,
    updated_at: String,
}

pub(crate) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/data/sync", post(start_sync))
        .route("/api/data/sync/{sync_id}", get(get_sync))
        .layer(DefaultBodyLimit::max(16 * 1024))
}

fn invalid(msg: &'static str) -> Error {
    error(422, "INVALID_DATA_SYNC_REQUEST", msg)
}

fn plain_absolute(path: &str) -> bool {
    use std::path::{Component, Path};
    path.len() > 1
        && Path::new(path)
            .components()
            .enumerate()
            .all(|(i, part)| match part {
                Component::RootDir => i == 0,
                Component::Normal(_) => i > 0,
                _ => false,
            })
}

fn sync_file_name(sync_id: &str) -> Result<String, Error> {
    if sync_id.len() != 32 || !sync_id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(invalid("invalid sync_id"));
    }
    Ok(format!("data-sync-{sync_id}.json"))
}

fn now_rfc3339() -> String {
    time::OffsetDateTime::now_utc()
        .format(&time::format_description::well_known::Rfc3339)
        .unwrap_or_else(|_| "1970-01-01T00:00:00Z".into())
}

fn write_sync_status(api_svc: &api::Api, status: &SyncStatus) {
    let Ok(fname) = sync_file_name(&status.sync_id) else {
        return;
    };
    let Ok(bytes) = serde_json::to_vec_pretty(status) else {
        return;
    };
    if let Some(cloud) = api_svc.cloud() {
        let _ = cloud
            .slots_dir()
            .replace_regular(OsStr::new(&fname), &bytes);
    }
}

fn read_sync_status(api_svc: &api::Api, sync_id: &str) -> Result<SyncStatus, Error> {
    let fname = sync_file_name(sync_id)?;
    let Some(cloud) = api_svc.cloud() else {
        return Err(error(
            501,
            "DATA_SYNC_UNAVAILABLE",
            "cloud state storage not configured",
        ));
    };
    let raw = cloud
        .slots_dir()
        .read_regular(OsStr::new(&fname), 256 * 1024)
        .map_err(|_| error(404, "DATA_SYNC_NOT_FOUND", "data sync job not found"))?;
    serde_json::from_slice(&raw).map_err(|_| {
        error(
            500,
            "DATA_SYNC_CORRUPT",
            "saved data sync record is invalid",
        )
    })
}

fn validate_dataset_name(name: &str) -> Result<(), Error> {
    if name.is_empty()
        || name.len() > 128
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    {
        return Err(invalid(
            "dataset name must be 1..=128 chars of [A-Za-z0-9._-]",
        ));
    }
    Ok(())
}

/// Python uploader: archives `src_path` into a deterministic tar stream split into
/// 2 GiB parts, computes per-part SHA256, uploads parts + `manifest.json` to presigned
/// OSS PUT URLs (preferring internal OSS endpoint when reachable inside PAI).
const UPLOAD_TAR_CHUNKS_PY: &str = r#"
import hashlib, http.client, json, os, pathlib, socket, sys, tarfile, time, urllib.parse

cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else json.load(sys.stdin)
src = pathlib.Path(cfg["src_path"])
put_urls = cfg["put_urls"]
part_size = int(cfg.get("part_size", 1024 * 1024 * 1024))
assert src.exists(), f"source path does not exist: {src}"

use_internal = False
sample_host = urllib.parse.urlsplit(put_urls["manifest.json"]).netloc
if ".oss-" in sample_host and "-internal." not in sample_host:
    cand = sample_host.replace(".aliyuncs.com", "-internal.aliyuncs.com", 1)
    try:
        s = socket.create_connection((cand, 443), timeout=2)
        s.close()
        use_internal = True
    except Exception:
        pass

def resolve(url):
    if use_internal:
        return url.replace(".aliyuncs.com/", "-internal.aliyuncs.com/", 1)
    return url

def put_bytes(url, data):
    p = urllib.parse.urlsplit(resolve(url))
    pq = p.path + ("?" + p.query if p.query else "")
    for attempt in range(1, 5):
        try:
            conn = http.client.HTTPSConnection(p.netloc, timeout=600)
            conn.putrequest("PUT", pq)
            conn.putheader("Content-Length", str(len(data)))
            conn.endheaders()
            mv = memoryview(data)
            off = 0
            while off < len(mv):
                end = min(off + 8 * 1024 * 1024, len(mv))
                conn.send(mv[off:end])
                off = end
            resp = conn.getresponse()
            body = resp.read()
            conn.close()
            assert resp.status in (200, 201), f"HTTP {resp.status}: {body[:200]}"
            return
        except Exception as e:
            if attempt == 4:
                raise
            time.sleep(3 * attempt)

class ChunkUploader:
    def __init__(self):
        self.buf = bytearray()
        self.idx = 0
        self.parts = []
        self.total_bytes = 0
    def write(self, data):
        mv = memoryview(data)
        pos = 0
        while pos < len(mv):
            room = part_size - len(self.buf)
            take = min(room, len(mv) - pos)
            self.buf.extend(mv[pos:pos+take])
            pos += take
            if len(self.buf) >= part_size:
                self._flush()
        return len(data)
    def _flush(self):
        if not self.buf:
            return
        name = f"part_{self.idx:03d}"
        assert name in put_urls, f"dataset exceeds max supported chunks ({len(put_urls)-1})"
        h = hashlib.sha256(self.buf).hexdigest()
        put_bytes(put_urls[name], self.buf)
        self.parts.append({"name": name, "bytes": len(self.buf), "sha256": h})
        self.total_bytes += len(self.buf)
        self.idx += 1
        self.buf.clear()
    def close(self):
        self._flush()

up = ChunkUploader()
with tarfile.open(fileobj=up, mode="w|") as tf:
    if src.is_dir():
        for entry in sorted(src.iterdir()):
            tf.add(entry, arcname=entry.name)
    else:
        tf.add(src, arcname=src.name)
up.close()

manifest = {
    "total_bytes": up.total_bytes,
    "parts": up.parts,
    "is_dir": src.is_dir(),
}
put_bytes(put_urls["manifest.json"], json.dumps(manifest, indent=2).encode())
print(json.dumps({"ok": True, "parts": len(up.parts), "total_bytes": up.total_bytes}), flush=True)
"#;

/// Python downloader: downloads `manifest.json` + all chunks from OSS (directly,
/// with retries and SHA256 verification), extracts atomically into `dst_path`, and
/// sets read-only permissions (`0444`/`0555`).
const DOWNLOAD_TAR_CHUNKS_PY: &str = r#"
import concurrent.futures, hashlib, json, os, pathlib, shutil, socket, subprocess, sys, tarfile, time, urllib.parse

cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else json.load(sys.stdin)
dst = pathlib.Path(cfg["dst_path"])
get_urls = cfg["get_urls"]
if not cfg["replace"] and dst.exists() and (not dst.is_dir() or any(dst.iterdir())):
    sys.exit(f"{dst} already holds files, and data sync replaces only its own copy of this dataset; choose an empty or new path")
if cfg.get("check_only"):
    sys.exit(0)
staging = dst.parent / (".staging-" + dst.name + "-" + cfg["sync_id"][:8])
staging.mkdir(parents=True, exist_ok=True)

use_internal = False
sample_host = urllib.parse.urlsplit(get_urls["manifest.json"]).netloc
if ".oss-" in sample_host and "-internal." not in sample_host:
    cand = sample_host.replace(".aliyuncs.com", "-internal.aliyuncs.com", 1)
    try:
        s = socket.create_connection((cand, 443), timeout=2)
        s.close()
        use_internal = True
    except Exception:
        pass

def resolve(url):
    if use_internal:
        return url.replace(".aliyuncs.com/", "-internal.aliyuncs.com/", 1)
    return url

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def fetch(name, exp_bytes=None, exp_sha=None):
    out = staging / name
    url = resolve(get_urls[name])
    for attempt in range(1, 5):
        if out.exists() and exp_bytes is not None and out.stat().st_size == exp_bytes:
            if exp_sha is None or sha256_file(out) == exp_sha:
                return out
            out.unlink()
        proc = subprocess.run(
            ["curl", "-sSLf", "--retry", "5", "--retry-all-errors", "--connect-timeout", "30", "--max-time", "3600", "-C", "-", "-o", str(out), "-K", "-"],
            input='url = "' + url + '"\n',
            text=True,
            capture_output=True,
        )
        if proc.returncode != 0:
            if attempt == 4:
                raise RuntimeError(f"curl failed for {name}: {proc.stderr[:200]}")
            time.sleep(3 * attempt)
            continue
        if exp_bytes is not None and out.stat().st_size != exp_bytes:
            out.unlink(missing_ok=True)
            if attempt == 4:
                raise RuntimeError(f"size mismatch for {name}")
            continue
        if exp_sha is not None and sha256_file(out) != exp_sha:
            out.unlink(missing_ok=True)
            if attempt == 4:
                raise RuntimeError(f"sha256 mismatch for {name}")
            continue
        return out

m_path = fetch("manifest.json")
manifest = json.loads(m_path.read_text())
parts = manifest["parts"]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(fetch, p["name"], p["bytes"], p["sha256"]) for p in parts]
    for f in futs:
        f.result()

extract_dir = staging / "extracted"
extract_dir.mkdir(parents=True, exist_ok=True)

class MultiFileReader:
    def __init__(self, paths):
        self.paths = list(paths)
        self.cur = None
    def read(self, n=-1):
        out = bytearray()
        while n < 0 or len(out) < n:
            if self.cur is None:
                if not self.paths:
                    break
                self.cur = open(self.paths.pop(0), "rb")
            want = -1 if n < 0 else (n - len(out))
            chunk = self.cur.read(want)
            if not chunk:
                self.cur.close()
                self.cur = None
                continue
            out.extend(chunk)
        return bytes(out)

reader = MultiFileReader([staging / p["name"] for p in parts])
with tarfile.open(fileobj=reader, mode="r|") as tf:
    tf.extractall(path=extract_dir)

if dst.exists():
    for root, dirs, files in os.walk(dst):
        os.chmod(root, 0o755)
        for fn in files:
            os.chmod(os.path.join(root, fn), 0o644)
    shutil.rmtree(dst)
dst.parent.mkdir(parents=True, exist_ok=True)
extract_dir.rename(dst)
shutil.rmtree(staging, ignore_errors=True)
for root, dirs, files in os.walk(dst):
    for fn in files:
        os.chmod(os.path.join(root, fn), 0o444)
    for dn in dirs:
        os.chmod(os.path.join(root, dn), 0o555)
os.chmod(dst, 0o555)
print(json.dumps({"ok": True, "dst_path": str(dst), "parts": len(parts)}), flush=True)
"#;
