use super::*;
use ml_exp_core::capacity::{self, Observation};
impl Service {
    /// What a client needs to know a Runtime's identity before anything is uploaded.
    /// Absent where code cannot be delivered, so that client keeps code in the image.
    fn code_delivery(&self, executor: &str) -> Option<Value> {
        if !self.has_exchange() {
            return None;
        }
        let builds = self.builds.as_ref()?;
        // An earlier client reads only the worker. It asks after an ID that is not there
        // and says a build is to come, which the server then finds it does not need.
        Some(match self.bootstrap_identity(executor) {
            Some(identity) => {
                json!({"worker_sha256":builds.worker_sha256,"runtime_identity":identity})
            }
            None => json!({"worker_sha256":builds.worker_sha256}),
        })
    }
    pub(super) fn merged_shared_datasets(
        &self,
        executor: &str,
    ) -> Vec<ml_exp_core::datasets::SharedDataset> {
        let mut list = self
            .try_backend(executor)
            .map(|b| b.definition.shared_datasets.clone())
            .unwrap_or_default();
        if let Some(backend) = self.try_backend(executor) {
            if backend.adapter.profile.is_agent() {
                let snap = self.agent_broker.executor_snapshot(executor);
                for ds in snap.shared_datasets {
                    if let Some(existing) = list.iter_mut().find(|d| d.name == ds.name) {
                        *existing = ds;
                    } else {
                        list.push(ds);
                    }
                }
            }
        }
        if let Ok(extra) = read(&self.slots, "shared-datasets-extra.json") {
            if let Some(arr) = extra.get(executor).and_then(Value::as_array) {
                for item in arr {
                    if let Ok(ds) =
                        serde_json::from_value::<ml_exp_core::datasets::SharedDataset>(item.clone())
                    {
                        if let Some(existing) = list.iter_mut().find(|d| d.name == ds.name) {
                            *existing = ds;
                        } else {
                            list.push(ds);
                        }
                    }
                }
            }
        }
        list
    }
    pub(crate) fn register_shared_dataset(
        &self,
        executor: &str,
        dataset: ml_exp_core::datasets::SharedDataset,
    ) -> cloud::Result<()> {
        if self.try_backend(executor).is_none() {
            return Err(cloud::Error::configuration());
        }
        let mut extra = read(&self.slots, "shared-datasets-extra.json")
            .ok()
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        let mut entries: Vec<ml_exp_core::datasets::SharedDataset> = extra
            .get(executor)
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| serde_json::from_value(v.clone()).ok())
                    .collect()
            })
            .unwrap_or_default();
        if let Some(existing) = entries.iter_mut().find(|d| d.name == dataset.name) {
            *existing = dataset;
        } else {
            entries.push(dataset);
        }
        extra.insert(executor.to_owned(), json!(entries));
        self.slots
            .replace_regular(
                OsStr::new("shared-datasets-extra.json"),
                &encode(&Value::Object(extra))?,
            )
            .map_err(io)?;
        Ok(())
    }
    pub fn catalogue(&self) -> cloud::Result<Vec<Value>> {
        self.agent_broker.reap_expired();
        let worker_sha = self.builds.as_ref().map(|b| b.worker_sha256.as_str());
        self.all_backends().into_iter().map(|(id, backend)| {
            match &backend.adapter.profile {
                cloud::adapter::Profile::Pai(p) => {
                    let (kind, limits, allocation) = (
                        "pai-dlc",
                        json!({"gpus":p.max_gpus,"cpus":p.max_cpus,"memory_gb":p.max_memory_gb,"walltime_seconds":86400}),
                        json!(["auto","guaranteed","allow_idle","idle_only"]),
                    );
                    let mut caps = json!({"code_delivery":self.code_delivery(&id),"oci_images":true,"persistent_checkpoints":true,"dataset_upload":self.has_datasets(),"data_image_copy":false,"data_preparation":"inside_job","metrics":self.has_exchange(),"result_objects":self.has_artifacts(),"cpu_collection":backend.collector.is_some(),"capacity_query":true});
                    let merged_ds = self.merged_shared_datasets(&id);
                    if !merged_ds.is_empty() {
                        caps["shared_datasets"] = json!(merged_ds);
                    }
                    Ok(json!({"executor_id":id,"kind":kind,"enabled":self.enabled,"online":true,"health":{"status":"ONLINE"},"run_creation":self.creation,"limits":limits,"allocation_policies":allocation,"default_priority":5,
                        "capabilities":caps,"live_availability_checked":false}))
                }
                cloud::adapter::Profile::Agent(p) => {
                    let snap = self.agent_broker.executor_snapshot(&id);
                    let prebuilt_runtimes: Vec<Value> = snap
                        .runtimes
                        .iter()
                        .filter_map(|rt| {
                            let built = ml_exp_core::cloud::agent::prebuilt_runtime(
                                &id,
                                &rt.name,
                                worker_sha,
                                rt.default,
                            )
                            .ok()?;
                            Some(json!({
                                "runtime_id": built.runtime_id,
                                "name": rt.name,
                                "image": built.image,
                                "default": rt.default,
                                "python_version": rt.python_version,
                                "torch_version": rt.torch_version,
                                "cuda_version": rt.cuda_version,
                            }))
                        })
                        .collect();
                    let limits = json!({
                        "gpus": p.max_gpus,
                        "cpus": p.max_cpus,
                        "memory_gb": p.max_memory_gb,
                        "walltime_seconds": p.max_walltime_seconds,
                    });
                    let code_delivery = self.has_exchange().then(|| {
                        json!({"worker_sha256": worker_sha.unwrap_or("sha256:0000000000000000000000000000000000000000000000000000000000000000")})
                    });
                    let mut caps = json!({
                        "code_delivery": code_delivery,
                        "oci_images": false,
                        "prebuilt_runtimes": prebuilt_runtimes,
                        "persistent_checkpoints": self.has_artifacts() || !p.ephemeral,
                        "dataset_upload": self.has_datasets(),
                        "data_image_copy": false,
                        "data_preparation": "inside_job",
                        "metrics": self.has_exchange(),
                        "result_objects": self.has_artifacts(),
                        "cpu_collection": false,
                        "capacity_query": true,
                        "agent": {
                            "claim_blocker": snap.claim_blocker,
                            "sdk_ready": if snap.online && !snap.draining { Some(snap.sessions_view.iter().any(|s|s["sdk_ready"]==true)) }else{None},
                            "ephemeral": p.ephemeral,
                            "max_sessions": p.max_sessions,
                            "require_gpu_model": p.require_gpu_model,
                            "work_root": p.work_root,
                        }
                    });
                    let merged_ds = self.merged_shared_datasets(&id);
                    if !merged_ds.is_empty() {
                        caps["shared_datasets"] = json!(merged_ds);
                    }
                    let health = if snap.online {
                        if snap.draining {
                            json!({
                                "status": "DRAINING",
                                "sessions": snap.session_count,
                                "free_gpus": snap.free_gpus,
                                "total_gpus": snap.total_gpus,
                                "gpu_models": snap.gpu_models,
                                "last_heartbeat_at": snap.last_heartbeat_at,
                                "autoscale_ready": snap.autoscale_ready,
                                "provisioner": snap.provisioner,
                            })
                        } else {
                            json!({
                                "status": "ONLINE",
                                "sessions": snap.session_count,
                                "free_gpus": snap.free_gpus,
                                "total_gpus": snap.total_gpus,
                                "gpu_models": snap.gpu_models,
                                "last_heartbeat_at": snap.last_heartbeat_at,
                                "autoscale_ready": snap.autoscale_ready,
                                "provisioner": snap.provisioner,
                            })
                        }
                    } else if snap.autoscale_ready {
                        json!({
                            "status": "STANDBY",
                            "sessions": 0,
                            "autoscale_ready": true,
                            "provisioner": snap.provisioner,
                        })
                    } else {
                        json!({
                            "status": "OFFLINE",
                            "error": "no active agent session connected",
                            "sessions": 0,
                            "autoscale_ready": false,
                        })
                    };
                    Ok(json!({
                        "executor_id": id,
                        "kind": "agent",
                        "hidden_by_default": snap.idle_offline(),
                        "enabled": self.enabled,
                        "online": snap.online,
                        "health": health,
                        "run_creation": self.creation,
                        "limits": limits,
                        "allocation_policies": Value::Null,
                        "default_priority": 5,
                        "capabilities": caps,
                        "live_availability_checked": true,
                    }))
                }
            }
        }).collect()
    }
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
