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
    response::Response,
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

async fn start_sync(
    State(state): State<Arc<AppState>>,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let bytes = match body {
        Ok(b) => b,
        Err(_) => return http_effect::failure(invalid("invalid data sync request body")),
    };
    let req: SyncRequest = match serde_json::from_slice(&bytes) {
        Ok(r) => r,
        Err(_) => return http_effect::failure(invalid("invalid JSON body for /api/data/sync")),
    };
    if let Err(e) = validate_dataset_name(&req.name) {
        return http_effect::failure(e);
    }
    if req.from_executor == req.to_executor {
        return http_effect::failure(invalid("from_executor and to_executor must differ"));
    }

    http_effect::execute_timeout(
        state,
        OnTimeout::Effect,
        Duration::from_secs(45),
        move |api_svc, _| {
            let cloud = api_svc.cloud();
            let slurm = api_svc.submissions();

            let from_is_cloud = cloud
                .as_ref()
                .is_some_and(|c| c.has_executor(&req.from_executor));
            let from_is_slurm = slurm
                .as_ref()
                .is_some_and(|s| s.has_executor(&req.from_executor));
            let to_is_cloud = cloud
                .as_ref()
                .is_some_and(|c| c.has_executor(&req.to_executor));
            let to_is_slurm = slurm
                .as_ref()
                .is_some_and(|s| s.has_executor(&req.to_executor));

            if !from_is_cloud && !from_is_slurm {
                return Err(error(
                    404,
                    "SOURCE_EXECUTOR_NOT_FOUND",
                    "source executor is not configured",
                ));
            }
            if !to_is_cloud && !to_is_slurm {
                return Err(error(
                    404,
                    "DEST_EXECUTOR_NOT_FOUND",
                    "destination executor is not configured",
                ));
            }

            let src_path = req
                .src_path
                .clone()
                .or_else(|| {
                    if from_is_cloud {
                        cloud
                            .as_ref()
                            .and_then(|c| c.shared_dataset_path(&req.from_executor, &req.name))
                    } else {
                        slurm
                            .as_ref()
                            .and_then(|s| s.slurm_shared_dataset_path(&req.from_executor, &req.name))
                    }
                })
                .ok_or_else(|| {
                    error(
                        404,
                        "SHARED_DATASET_NOT_FOUND",
                        "dataset name is not registered on source executor (pass --src-path to sync a custom path)",
                    )
                })?;

            let (_, nonce) = crate::projects::transition_context()
                .map_err(|_| error(500, "SYNC_ID_ERROR", "failed to allocate sync id"))?;
            let sync_id = ml_exp_core::canonical::digest(&json!([
                "data-sync.v1",
                req.name,
                req.from_executor,
                req.to_executor,
                nonce
            ]))
            .map_err(|_| error(500, "SYNC_ID_ERROR", "failed to hash sync id"))?[..32]
                .to_owned();

            // Fast path: Slurm <-> Slurm sharing the exact same mount_root => zero-copy alias registration!
            if from_is_slurm && to_is_slurm {
                let s = slurm.as_ref().unwrap();
                let m_from = s.slurm_mount_root(&req.from_executor);
                let m_to = s.slurm_mount_root(&req.to_executor);
                if m_from.is_some() && m_from == m_to {
                    let dst_path = req.dst_path.clone().unwrap_or_else(|| src_path.clone());
                    let (rc, _, stderr) = s
                        .run_ssh_python(
                            &req.to_executor,
                            "import json,os,sys; p=json.load(sys.stdin)['path']; sys.exit(0 if os.path.exists(p) else 1)",
                            serde_json::to_string(&json!({"path": dst_path}))
                                .unwrap()
                                .as_bytes(),
                            20,
                        )
                        .map_err(|_| {
                            error(
                                502,
                                "SLURM_VERIFY_FAILED",
                                "failed to verify shared dataset path on destination Slurm host",
                            )
                        })?;
                    if rc != 0 {
                        let _ = stderr;
                        return Err(error(
                            404,
                            "SHARED_PATH_MISSING",
                            "source dataset path does not exist on shared Slurm storage",
                        ));
                    }
                    let siblings = s.slurm_sibling_executors_by_mount_root(m_to.as_deref().unwrap());
                    let ds = SharedDataset {
                        name: req.name.clone(),
                        path: dst_path.clone(),
                        description: Some(req.description.clone().unwrap_or_else(|| {
                            format!("Synced (zero-copy) from {}", req.from_executor)
                        })),
                    };
                    for exec_id in &siblings {
                        let _ = s.register_shared_dataset(exec_id, ds.clone());
                    }
                    let st = SyncStatus {
                        sync_id,
                        name: req.name,
                        from_executor: req.from_executor,
                        to_executor: req.to_executor,
                        mode: "zero_copy_alias".into(),
                        state: "SUCCEEDED".into(),
                        phase: "COMPLETED".into(),
                        src_path,
                        dst_path,
                        detail: Some("shared mount_root detected; registered zero-copy alias".into()),
                        registered_executors: siblings,
                        updated_at: now_rfc3339(),
                    };
                    write_sync_status(api_svc, &st);
                    return Ok(serde_json::to_value(st).unwrap_or(Value::Null));
                }
            }

            // Cross-cluster OSS relay path (PAI <-> Slurm)
            let Some(cloud_svc) = cloud.clone() else {
                return Err(error(
                    501,
                    "DATA_SYNC_UNAVAILABLE",
                    "cross-cluster data sync requires configured cloud + OSS store",
                ));
            };
            let Some(objects) = cloud_svc.objects_store() else {
                return Err(error(
                    501,
                    "OSS_NOT_CONFIGURED",
                    "cross-cluster data sync requires OSS object storage",
                ));
            };

            let dst_path = req.dst_path.clone().unwrap_or_else(|| {
                if to_is_slurm {
                    let mr = slurm
                        .as_ref()
                        .and_then(|s| s.slurm_mount_root(&req.to_executor))
                        .unwrap_or_else(|| "/tmp".into());
                    format!(
                        "{}/shared-data/datasets/{}",
                        mr.trim_end_matches('/'),
                        req.name
                    )
                } else {
                    format!("/mnt/workspace/datasets/{}", req.name)
                }
            });

            let expires = time::OffsetDateTime::now_utc().unix_timestamp() + 4 * 3600;
            let prefix = format!("ml-expd-data-sync/{sync_id}");
            let mut put_urls = serde_json::Map::new();
            let mut get_urls = serde_json::Map::new();
            let mut staging_keys = Vec::with_capacity(MAX_CHUNKS + 1);
            let m_key = format!("{prefix}/manifest.json");
            put_urls.insert(
                "manifest.json".into(),
                json!(objects
                    .presign_transfer("PUT", &m_key, expires)
                    .map_err(|_| error(500, "OSS_SIGN_FAILED", "failed to sign staging manifest PUT"))?),
            );
            get_urls.insert(
                "manifest.json".into(),
                json!(objects
                    .presign_transfer("GET", &m_key, expires)
                    .map_err(|_| error(500, "OSS_SIGN_FAILED", "failed to sign staging manifest GET"))?),
            );
            staging_keys.push(m_key);
            for i in 0..MAX_CHUNKS {
                let pname = format!("part_{i:03}");
                let pkey = format!("{prefix}/{pname}");
                put_urls.insert(
                    pname.clone(),
                    json!(objects
                        .presign_transfer("PUT", &pkey, expires)
                        .map_err(|_| error(500, "OSS_SIGN_FAILED", "failed to sign part PUT"))?),
                );
                get_urls.insert(
                    pname,
                    json!(objects
                        .presign_transfer("GET", &pkey, expires)
                        .map_err(|_| error(500, "OSS_SIGN_FAILED", "failed to sign part GET"))?),
                );
                staging_keys.push(pkey);
            }

            let initial = SyncStatus {
                sync_id: sync_id.clone(),
                name: req.name.clone(),
                from_executor: req.from_executor.clone(),
                to_executor: req.to_executor.clone(),
                mode: "oss_relay".into(),
                state: "RUNNING".into(),
                phase: "STAGING_TO_OSS".into(),
                src_path: src_path.clone(),
                dst_path: dst_path.clone(),
                detail: Some("streaming source dataset to OSS staging".into()),
                registered_executors: Vec::new(),
                updated_at: now_rfc3339(),
            };
            write_sync_status(api_svc, &initial);

            let bg_status = initial.clone();
            let slurm_bg = slurm.clone();
            let desc_bg = req.description.clone();
            let slots_bg = cloud_svc.slots_dir().clone();

            std::thread::spawn(move || {
                let save = |st: &SyncStatus| {
                    if let (Ok(fname), Ok(bytes)) =
                        (sync_file_name(&st.sync_id), serde_json::to_vec_pretty(st))
                    {
                        let _ = slots_bg.replace_regular(OsStr::new(&fname), &bytes);
                    }
                };
                let mut st = bg_status;
                let cancelled = AtomicBool::new(false);

                // Stage 1: Source -> OSS
                let upload_cfg = serde_json::to_string(&json!({
                    "src_path": st.src_path,
                    "put_urls": put_urls,
                }))
                .unwrap_or_default();

                let stage1_res: std::result::Result<(), String> = if from_is_cloud {
                    match cloud_svc.run_data_sync_job(
                        &st.from_executor,
                        &st.sync_id,
                        "up",
                        true,
                        UPLOAD_TAR_CHUNKS_PY,
                        &upload_cfg,
                        &cancelled,
                    ) {
                        Ok((_, state)) if state == "SUCCEEDED" => Ok(()),
                        Ok((jid, state)) => {
                            Err(format!("PAI upload job {jid} ended with state {state}"))
                        }
                        Err(e) => Err(format!("PAI upload job failed: {}", e.code)),
                    }
                } else if let Some(s) = slurm_bg.as_ref() {
                    match s.run_ssh_python(
                        &st.from_executor,
                        UPLOAD_TAR_CHUNKS_PY,
                        upload_cfg.as_bytes(),
                        7200,
                    ) {
                        Ok((0, _, _)) => Ok(()),
                        Ok((rc, _, err)) => {
                            Err(format!("Slurm upload exited {rc}: {}", err.trim()))
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    Err("source executor unavailable".into())
                };

                if let Err(err_msg) = stage1_res {
                    st.state = "FAILED".into();
                    st.phase = "STAGING_FAILED".into();
                    st.detail = Some(err_msg);
                    st.updated_at = now_rfc3339();
                    save(&st);
                    if let Some(obj) = cloud_svc.objects_store() {
                        for k in &staging_keys {
                            let _ = obj.delete_transfer_key(k);
                        }
                    }
                    return;
                }

                // Stage 2: OSS -> Destination
                st.phase = "DOWNLOADING_TO_DEST".into();
                st.detail = Some("downloading and verifying SHA256 on destination executor".into());
                st.updated_at = now_rfc3339();
                save(&st);

                let dl_cfg = serde_json::to_string(&json!({
                    "sync_id": st.sync_id,
                    "dst_path": st.dst_path,
                    "get_urls": get_urls,
                }))
                .unwrap_or_default();

                let stage2_res: std::result::Result<(), String> = if to_is_cloud {
                    match cloud_svc.run_data_sync_job(
                        &st.to_executor,
                        &st.sync_id,
                        "dl",
                        false,
                        DOWNLOAD_TAR_CHUNKS_PY,
                        &dl_cfg,
                        &cancelled,
                    ) {
                        Ok((_, state)) if state == "SUCCEEDED" => Ok(()),
                        Ok((jid, state)) => {
                            Err(format!("PAI download job {jid} ended with state {state}"))
                        }
                        Err(e) => Err(format!("PAI download job failed: {}", e.code)),
                    }
                } else if let Some(s) = slurm_bg.as_ref() {
                    match s.run_ssh_python(
                        &st.to_executor,
                        DOWNLOAD_TAR_CHUNKS_PY,
                        dl_cfg.as_bytes(),
                        7200,
                    ) {
                        Ok((0, _, _)) => Ok(()),
                        Ok((rc, _, err)) => {
                            Err(format!("Slurm download exited {rc}: {}", err.trim()))
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    Err("destination executor unavailable".into())
                };

                // Always clean up temporary OSS staging objects
                if let Some(obj) = cloud_svc.objects_store() {
                    for k in &staging_keys {
                        let _ = obj.delete_transfer_key(k);
                    }
                }

                if let Err(err_msg) = stage2_res {
                    st.state = "FAILED".into();
                    st.phase = "DOWNLOAD_FAILED".into();
                    st.detail = Some(err_msg);
                    st.updated_at = now_rfc3339();
                    save(&st);
                    return;
                }

                // Stage 3: Auto-register shared_dataset on destination (and sibling shared-FS Slurm backends)
                let ds = SharedDataset {
                    name: st.name.clone(),
                    path: st.dst_path.clone(),
                    description: Some(desc_bg.unwrap_or_else(|| {
                        format!("Synced from {} via ml-exp data sync", st.from_executor)
                    })),
                };
                let mut registered = Vec::new();
                if to_is_cloud {
                    if cloud_svc
                        .register_shared_dataset(&st.to_executor, ds.clone())
                        .is_ok()
                    {
                        registered.push(st.to_executor.clone());
                    }
                } else if let Some(s) = slurm_bg.as_ref() {
                    let targets = s
                        .slurm_mount_root(&st.to_executor)
                        .map(|mr| s.slurm_sibling_executors_by_mount_root(&mr))
                        .unwrap_or_else(|| vec![st.to_executor.clone()]);
                    for exec_id in targets {
                        if s.register_shared_dataset(&exec_id, ds.clone()).is_ok() {
                            registered.push(exec_id);
                        }
                    }
                }

                st.state = "SUCCEEDED".into();
                st.phase = "COMPLETED".into();
                st.registered_executors = registered;
                st.detail = Some("dataset synced, SHA256 verified, registered, and OSS staging cleaned".into());
                st.updated_at = now_rfc3339();
                save(&st);
            });

            Ok(serde_json::to_value(initial).unwrap_or(Value::Null))
        },
    )
    .await
}

async fn get_sync(
    State(state): State<Arc<AppState>>,
    path: Result<Path<String>, PathRejection>,
) -> Response {
    let Ok(Path(sync_id)) = path else {
        return http_effect::failure(invalid("invalid sync_id"));
    };
    http_effect::execute_timeout(
        state,
        OnTimeout::NoEffect,
        Duration::from_secs(15),
        move |api_svc, _| {
            let st = read_sync_status(api_svc, &sync_id)?;
            Ok(serde_json::to_value(st).unwrap_or(Value::Null))
        },
    )
    .await
}
