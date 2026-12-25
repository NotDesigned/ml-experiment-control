//! The executors that this server offers and what each of them accepts.
use super::*;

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
    pub(in super::super) fn merged_shared_datasets(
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
                    let mut merged_ds = self.merged_shared_datasets(&id);
                    let (mountable, complete) = self.mountable_datasets(&backend);
                    if !complete {
                        caps["shared_datasets_incomplete"] = json!(true);
                    }
                    for offered in mountable {
                        if merged_ds.iter().all(|own| own.name != offered.name) {
                            merged_ds.push(offered);
                        }
                    }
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
}
