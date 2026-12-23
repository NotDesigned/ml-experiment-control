use super::*;
use ml_exp_core::capacity::{self, Observation};

mod catalogue;

impl Service {
    fn tracked_active_job_ids(&self, executor: &str) -> Vec<String> {
        let mut ids = Vec::new();
        let Ok(names) = self.slots.entry_names() else {
            return ids;
        };
        for name in names {
            if ids.len() >= 64 {
                break;
            }
            let Some(name) = name.to_str() else {
                continue;
            };
            if !super::super::observer::preparation_slot(name) {
                continue;
            }
            let Ok(prepared) = read(&self.slots, name).and_then(|v| {
                serde_json::from_value::<Prepared>(v).map_err(|_| cloud::Error::evidence())
            }) else {
                continue;
            };
            if prepared.execution.backend_id != executor {
                continue;
            }
            let Ok(Some(status)) = self.outbox.optional_status(&prepared.execution.job) else {
                continue;
            };
            let state = status["observation"]["state"].as_str().unwrap_or("");
            if matches!(state, "RUNNING" | "STARTING" | "QUEUED") {
                if let Some(jid) = status["handle"]["job_id"].as_str() {
                    ids.push(jid.to_owned());
                }
            }
        }
        ids
    }
    /// Return the freshest worker-reported filesystem free/total bytes (e.g. CPFS `/mnt/workspace`)
    /// observed on `executor` by checking the most recently updated exchange files.
    pub(super) fn latest_executor_fs_capacity(&self, executor: &str) -> Option<Value> {
        let slots_dir = self.slots.path();
        let mut recent: Vec<(std::time::SystemTime, String)> = self
            .slots
            .entry_names()
            .ok()?
            .into_iter()
            .filter_map(|os| {
                let name = os.to_str()?.to_owned();
                if !name.ends_with(".exchange.json") {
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
        for (_, ex_name) in recent.into_iter().take(24) {
            let slot_name = ex_name.strip_suffix(".exchange.json")?;
            let Ok(prep_val) = read(&self.slots, slot_name) else {
                continue;
            };
            if prep_val["execution"]["backend_id"].as_str() != Some(executor) {
                continue;
            }
            let Ok(ex_val) = read(&self.slots, &ex_name) else {
                continue;
            };
            let worker = &ex_val["evidence"]["worker"];
            let Some(avail) = worker["fs_avail_bytes"].as_u64() else {
                continue;
            };
            let total = worker["fs_total_bytes"].as_u64();
            let observed_at = ex_val["observed_at"].as_str();
            return Some(json!({
                "fs_avail_bytes": avail,
                "fs_total_bytes": total,
                "observed_at": observed_at,
            }));
        }
        None
    }

    pub fn capacity(&self, executor: &str, refresh: bool, now: &str) -> cloud::Result<Value> {
        let backend = self.backend(executor)?;
        if let Some(p) = backend.adapter.profile.agent() {
            let snap = self.agent_broker.executor_snapshot(executor);
            let mut data = json!({
                "kind": "agent",
                "online": snap.online,
                "draining": snap.draining,
                "resources": {
                    "gpus": {
                        "total": snap.total_gpus,
                        "allocated": snap.allocated_gpus + snap.external_busy_gpus,
                        "unallocated": snap.free_gpus,
                    },
                    "cpus": {
                        "total": snap.total_cpus,
                    },
                    "memory_gb": {
                        "total": snap.total_memory_gb,
                    }
                },
                "pending_queue_entries": snap.queued_jobs,
                "agent": {
                    "online": snap.online,
                    "draining": snap.draining,
                    "ephemeral": p.ephemeral,
                    "max_sessions": p.max_sessions,
                    "session_count": snap.session_count,
                    "claim_blocker": snap.claim_blocker,
                    "require_gpu_model": p.require_gpu_model,
                    "gpu_models": snap.gpu_models,
                    "free_gpus": snap.free_gpus,
                    "total_gpus": snap.total_gpus,
                    "allocated_gpus": snap.allocated_gpus,
                    "external_busy_gpus": snap.external_busy_gpus,
                    "queued_jobs": snap.queued_jobs,
                    "running_jobs": snap.running_jobs,
                    "min_seconds_until_deadline": snap.min_seconds_until_deadline,
                    "last_heartbeat_at": snap.last_heartbeat_at,
                    "autoscale_ready": snap.autoscale_ready,
                    "provisioner": snap.provisioner,
                    "sessions": snap.sessions_view,
                }
            });
            if let Some(avail) = snap.disk_avail_bytes {
                data["storage"] = json!({
                    "fs_avail_bytes": avail,
                    "fs_total_bytes": snap.disk_total_bytes,
                    "observed_at": snap.last_heartbeat_at.as_deref().unwrap_or(now),
                });
            }
            let status_str = if snap.online {
                if snap.draining { "DRAINING" } else { "ONLINE" }
            } else if snap.autoscale_ready {
                "STANDBY"
            } else {
                "OFFLINE"
            };
            return Ok(json!({
                "executor_id": executor,
                "status": status_str,
                "availability": if snap.online || snap.autoscale_ready { "available" } else { "offline" },
                "observed_at": snap.last_heartbeat_at.as_deref().unwrap_or(now),
                "stale": false,
                "data": data,
            }));
        }
        let name = format!("capacity-{executor}.json");
        let _effect = if refresh {
            Some(
                self.slots
                    .lock(
                        OsStr::new(&format!("capacity-{executor}.lock")),
                        LockOptions {
                            create: true,
                            ..Default::default()
                        },
                    )
                    .map_err(io)?,
            )
        } else {
            None
        };
        let old = if self.slots.entry_exists(OsStr::new(&name)).map_err(io)? {
            serde_json::from_value::<Observation>(read(&self.slots, &name)?)
                .map_err(why!(cloud::Error::evidence()))?
        } else {
            capacity::unknown(executor).map_err(why!(cloud::Error::configuration()))?
        };
        if old.executor_id != executor {
            return Err(cloud::Error::evidence());
        }
        if !refresh {
            let mut out = json!(capacity::view(old, now).map_err(why!(cloud::Error::evidence()))?);
            if let (Some(storage), Some(data_obj)) = (
                self.latest_executor_fs_capacity(executor),
                out["data"].as_object_mut(),
            ) {
                data_obj.insert("storage".into(), storage);
            }
            return Ok(out);
        }
        let cancelled = AtomicBool::new(false);
        let tracked = self.tracked_active_job_ids(executor);
        let data = backend.adapter.pai_quota(&cancelled).and_then(|row| {
            let mut view = ml_exp_core::cloud::pai::quota_view(backend.adapter.profile.pai(), &row)
                .map_err(why!(cloud::Error::evidence()))?;
            let free_gpus = view["resources"]["gpus"]["unallocated"]
                .as_u64()
                .unwrap_or(0);
            let total_gpus = view["resources"]["gpus"]["total"].as_u64();
            let dequeued = backend
                .adapter
                .pai_quota_workloads_status("Dequeued", &cancelled)
                .ok();
            let enqueued = backend
                .adapter
                .pai_quota_workloads_status("Enqueued", &cancelled)
                .ok()
                .or_else(|| backend.adapter.pai_quota_workloads(&cancelled).ok());
            let nodes = backend.adapter.pai_quota_nodes(&cancelled).ok();
            let summary = ml_exp_core::cloud::pai::quota_capacity_summary_with_quota(
                dequeued.as_ref(),
                enqueued.as_ref(),
                nodes.as_ref(),
                free_gpus,
                total_gpus,
                backend.definition.self_user_id.as_deref(),
                backend.definition.self_guaranteed_gpu_cap,
                backend.definition.self_cpu_cap,
                &tracked,
            );
            if !summary.is_null() {
                if let Some(q_cnt) = summary["queued_workloads"].as_u64() {
                    view["pending_queue_entries"] = json!(q_cnt);
                }
                view["queue_summary"] = summary;
            }
            if let Some(storage) = self.latest_executor_fs_capacity(executor) {
                view["storage"] = storage;
            }
            Ok(view)
        });
        let next = capacity::refresh(old, data.map_err(why!("unavailable")), now)
            .map_err(why!(cloud::Error::evidence()))?;
        self.slots
            .replace_regular(OsStr::new(&name), &encode(&next)?)
            .map_err(io)?;
        Ok(json!(next))
    }
}
