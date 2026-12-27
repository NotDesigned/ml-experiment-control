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
use ml_exp_io::directory::Directory;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    ffi::OsStr,
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

mod interrupted;
mod polling;
mod start;
#[cfg(test)]
mod tests;
pub use interrupted::settle_interrupted_syncs;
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

fn pai_destination_mount(dst: &str, mounts: &[Value]) -> Result<String, Error> {
    let refused = || {
        invalid(
            "PAI --dst-path must be a directory below a writable CPFS mount. Omit --dst-path to use the dataset default.",
        )
    };
    if !plain_absolute(dst)
        || dst.starts_with("//")
        || dst.contains('\0')
        || dst.split('/').any(|part| part == ".")
    {
        return Err(refused());
    }
    let path = std::path::Path::new(dst);
    // A more specific read-only mount takes precedence over its writable parent.
    let (root, mount) = mounts
        .iter()
        .filter_map(|mount| {
            let root = mount["MountPath"].as_str()?;
            path.starts_with(root).then_some((root, mount))
        })
        .max_by_key(|(root, _)| root.len())
        .ok_or_else(refused)?;
    if path == std::path::Path::new(root) || mount["MountAccess"] != "RW" {
        return Err(refused());
    }
    Ok(root.to_owned())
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

fn save_sync_status(slots: &Directory, status: &SyncStatus) {
    if let (Ok(fname), Ok(bytes)) = (
        sync_file_name(&status.sync_id),
        serde_json::to_vec_pretty(status),
    ) {
        let _ = slots.replace_regular(OsStr::new(&fname), &bytes);
    }
}

fn write_sync_status(api_svc: &api::Api, status: &SyncStatus) {
    if let Some(cloud) = api_svc.cloud() {
        save_sync_status(cloud.slots_dir(), status);
    }
}

/// The names of the temporary objects. With the sync's ID they give every key, so a later
/// process can delete them too.
fn staging_names() -> impl Iterator<Item = String> {
    std::iter::once("manifest.json".to_owned())
        .chain((0..MAX_CHUNKS).map(|i| format!("part_{i:03}")))
}

fn staging_key(sync_id: &str, name: &str) -> String {
    format!("ml-expd-data-sync/{sync_id}/{name}")
}

fn delete_staging(objects: Option<&crate::objects::Store>, sync_id: &str) {
    if let Some(objects) = objects {
        for name in staging_names() {
            let _ = objects.delete_transfer_key(&staging_key(sync_id, &name));
        }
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

# A broken SSH connection ends the parent process and nothing else.
parent = os.getppid() if "SSH_CONNECTION" in os.environ else None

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
        if parent is not None and os.getppid() != parent:
            sys.exit("nobody waits for this upload any more")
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
import atexit, concurrent.futures, hashlib, json, os, pathlib, shutil, socket, stat, sys, tarfile, time, urllib.parse, urllib.request

cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else json.load(sys.stdin)
dst = pathlib.Path(cfg["dst_path"])
get_urls = cfg["get_urls"]

def verify_storage():
    if not cfg.get("pai_mount"):
        return
    root = pathlib.Path(cfg["pai_mount"])
    reason = "PAI destination must stay on the writable CPFS mount without symlinks"
    if not root.is_mount() or root.resolve() != root or root not in dst.parents:
        sys.exit(reason)
    if os.statvfs(root).f_flag & os.ST_RDONLY:
        sys.exit(reason)
    device = root.stat().st_dev
    current = root
    for part in dst.relative_to(root).parts:
        current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            break
        if stat.S_ISLNK(info.st_mode) or info.st_dev != device:
            sys.exit(reason)

verify_storage()
if not cfg["replace"] and dst.exists() and (not dst.is_dir() or any(dst.iterdir())):
    sys.exit(f"{dst} already holds files, and data sync replaces only its own copy of this dataset; choose an empty or new path")
if cfg.get("check_only"):
    sys.exit(0)
staging = dst.parent / (".staging-" + dst.name + "-" + cfg["sync_id"][:8])
staging.mkdir(parents=True, exist_ok=not cfg.get("pai_mount"))
atexit.register(shutil.rmtree, staging, ignore_errors=True)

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
    for attempt in range(1, 7):
        try:
            have = out.stat().st_size if exp_bytes is not None and out.exists() else 0
            if exp_bytes is None or have < exp_bytes:
                headers = {"Range": f"bytes={have}-"} if have else {}
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as resp:
                    with open(out, "ab" if resp.status == 206 else "wb") as f:
                        shutil.copyfileobj(resp, f, 8 * 1024 * 1024)
            size = out.stat().st_size
            if exp_bytes is not None and size < exp_bytes:
                raise RuntimeError(f"{size} of {exp_bytes} bytes arrived")
            if exp_sha is not None and sha256_file(out) != exp_sha:
                out.unlink()
                raise RuntimeError("the bytes do not match their SHA-256")
            return out
        except Exception as error:
            if attempt == 6:
                sys.exit(f"cannot download {name}: {error}")
            time.sleep(3 * attempt)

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
# Python 3.14 refuses links to absolute paths unless told which rules apply.
rules = {"filter": "tar"} if hasattr(tarfile, "tar_filter") else {}
with tarfile.open(fileobj=reader, mode="r|") as tf:
    tf.extractall(path=extract_dir, **rules)
# Shared storage keeps a directory while a file in it is open.
if reader.cur is not None:
    reader.cur.close()

def set_modes(top, directory, file):
    for root, dirs, files in os.walk(top, topdown=False):
        for fn in files:
            path = os.path.join(root, fn)
            # A link may point to a file that only its own cluster has.
            if not os.path.islink(path):
                os.chmod(path, file)
        os.chmod(root, directory)

verify_storage()
if dst.exists():
    for root, dirs, files in os.walk(dst):
        os.chmod(root, 0o755)
    shutil.rmtree(dst)
dst.parent.mkdir(parents=True, exist_ok=True)
extract_dir.rename(dst)
shutil.rmtree(staging, ignore_errors=True)
set_modes(dst, 0o555, 0o444)
print(json.dumps({"ok": True, "dst_path": str(dst), "parts": len(parts)}), flush=True)
"#;
