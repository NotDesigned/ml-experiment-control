//! Uses the configured SSH identity and pinned known-hosts policy. The only
//! remote command is the pure scheduler observation plan, with bounded output.
use super::*;
use ml_exp_core::capacity::{self, Observation};
fn fresh_storage(sample: &Value, executor: &str, now: i64) -> Option<Value> {
    if sample["executor_id"].as_str() != Some(executor) {
        return None;
    }
    let age = now.checked_sub(sample["observed_unix"].as_i64()?)?;
    if !(0..1800).contains(&age) {
        return None;
    }
    let pair = |unit: &str| {
        let free = sample[format!("fs_avail_{unit}")].as_u64()?;
        let total = sample[format!("fs_total_{unit}")].as_u64()?;
        (total > 0 && free <= total).then_some((free, total))
    };
    let (available, total) = pair("bytes")?;
    let mut storage = json!({"fs_avail_bytes":available,"fs_total_bytes":total,"age_seconds":age});
    if let Some((a, t)) = pair("inodes") {
        storage["fs_avail_inodes"] = json!(a);
        storage["fs_total_inodes"] = json!(t);
    }
    Some(storage)
}

#[test]
fn shared_sample_requires_fresh_exact_executor_and_known_pool() {
    let mut sample = json!({"executor_id":"cluster","observed_unix":10,"fs_avail_bytes":3,"fs_total_bytes":100,"fs_avail_inodes":0,"fs_total_inodes":100});
    assert_eq!(
        fresh_storage(&sample, "cluster", 11).unwrap()["fs_avail_inodes"],
        0
    );
    assert!(fresh_storage(&sample, "other", 11).is_none());
    assert!(fresh_storage(&sample, "cluster", 1810).is_none());
    assert!(fresh_storage(&sample, "cluster", 9).is_none());
    sample["fs_total_inodes"] = json!(0);
    assert!(fresh_storage(&sample, "cluster", 11).unwrap()["fs_avail_inodes"].is_null());
}

pub(super) fn cache_shared_storage(
    slots: &Directory,
    executor: &str,
    at: time::OffsetDateTime,
    bytes: Option<(u64, u64)>,
    inodes: Option<(u64, u64)>,
    clock: impl FnOnce() -> time::OffsetDateTime,
) {
    let Some((available, total)) = bytes else {
        return;
    };
    let sample = json!({"executor_id":executor,"observed_unix":at.unix_timestamp(),
        "subsec_nanos":at.nanosecond(),"fs_avail_bytes":available,"fs_total_bytes":total,
        "fs_avail_inodes":inodes.map(|i| i.0),"fs_total_inodes":inodes.map(|i| i.1)});
    // Runs on one executor have independent observation guards.
    let Ok(_guard) = slots.lock(
        OsStr::new(&format!("shared-storage-{executor}.lock")),
        LockOptions {
            create: true,
            wait: ml_exp_io::directory::Wait::Until {
                deadline: std::time::Instant::now() + std::time::Duration::from_secs(1),
                cancelled: None,
            },
            ..Default::default()
        },
    ) else {
        return;
    };
    let current = clock();
    if at > current || fresh_storage(&sample, executor, current.unix_timestamp()).is_none() {
        return;
    }
    let name = format!("shared-storage-{executor}.json");
    let name = OsStr::new(&name);
    let Ok(exists) = slots.entry_exists(name) else {
        return;
    };
    if exists {
        let Ok(bytes) = slots.read_regular(name, 4096) else {
            return;
        };
        if let Ok(old) = serde_json::from_slice::<Value>(&bytes) {
            if let Some(seconds) = old["observed_unix"].as_i64() {
                let nanos = old["subsec_nanos"].as_u64().unwrap_or(0);
                if nanos < 1_000_000_000
                    && (seconds, nanos)
                        <= (current.unix_timestamp(), u64::from(current.nanosecond()))
                    && fresh_storage(&old, executor, current.unix_timestamp()).is_some()
                    && (seconds, nanos) >= (at.unix_timestamp(), u64::from(at.nanosecond()))
                {
                    return;
                }
            }
        }
    }
    let _ = slots.replace_regular(name, sample.to_string().as_bytes());
}

fn read_shared_storage(slots: &Directory, executor: &str, now: i64) -> Option<Value> {
    let bytes = slots
        .read_regular(OsStr::new(&format!("shared-storage-{executor}.json")), 4096)
        .ok()?;
    fresh_storage(&serde_json::from_slice(&bytes).ok()?, executor, now)
}

#[test]
fn late_observation_cannot_overwrite_newer_executor_capacity() {
    let temp = tempfile::tempdir().unwrap();
    let slots = Directory::open(temp.path(), false).unwrap();
    let instant = |ms: i64| time::OffsetDateTime::UNIX_EPOCH + time::Duration::milliseconds(ms);
    let write = |ms, free, now| {
        let bytes = Some((free, 100));
        let inodes = Some((free + 1, 100));
        cache_shared_storage(&slots, "cluster", instant(ms), bytes, inodes, || {
            instant(now)
        })
    };
    for (ms, free) in [(1000, 90), (10500, 3), (10200, 80), (2000, 70), (10500, 60)] {
        write(ms, free, 15000);
    }
    let storage = read_shared_storage(&slots, "cluster", 15).unwrap();
    assert_eq!(storage["fs_avail_bytes"], 3);
    assert_eq!(storage["fs_avail_inodes"], 4);
    assert_eq!(storage["age_seconds"], 5);
    assert!(read_shared_storage(&slots, "other", 15).is_none());
    assert!(read_shared_storage(&slots, "cluster", 8).is_none());
    write(7000, 20, 8000);
    let recovered = read_shared_storage(&slots, "cluster", 8).unwrap();
    assert_eq!(recovered["fs_avail_bytes"], 20);
    assert_eq!(recovered["fs_avail_inodes"], 21);
    assert_eq!(recovered["age_seconds"], 1);
}

impl Service {
    fn attach_shared_storage(&self, executor: &str, out: &mut Value) {
        let now = time::OffsetDateTime::now_utc().unix_timestamp();
        if let Some(storage) = read_shared_storage(&self.slots, executor, now) {
            out["shared_storage"] = storage;
        }
    }
    /// Each executor this service runs, with whether it can run a data-preparation script.
    pub fn executors(&self) -> BTreeMap<String, bool> {
        self.backends
            .iter()
            .map(|(id, backend)| (id.clone(), backend.script_preparation))
            .collect()
    }
    /// The executors whose Runs may name a code source to deliver.
    pub fn code_executors(&self) -> std::collections::BTreeSet<String> {
        self.backends
            .keys()
            .filter(|id| self.delivers_code(id))
            .cloned()
            .collect()
    }
    // Policy changes less often than free GPU counts. Keep the last observed
    // scheduler type for up to one day, never blocking catalogue reads on SSH.
    fn cached_backfill(&self, id: &str) -> Option<Value> {
        let bytes = self
            .slots
            .read_regular(OsStr::new(&format!("capacity-{id}.json")), 2 * 1024 * 1024)
            .ok()?;
        let saved: Observation = serde_json::from_slice(&bytes).ok()?;
        let observed = time::OffsetDateTime::parse(
            saved.observed_at.as_deref()?,
            &time::format_description::well_known::Rfc3339,
        )
        .ok()?;
        let age = time::OffsetDateTime::now_utc() - observed;
        if saved.executor_id != id || age.is_negative() || age > time::Duration::days(1) {
            return None;
        }
        let mut info = saved.data?.pointer("/queue_summary/backfill")?.clone();
        if info["scheduler_type"] != "sched/backfill" {
            return None;
        }
        info["observed_at"] = json!(saved.observed_at);
        Some(info)
    }
    pub fn catalogue(&self) -> Vec<Value> {
        self.backends.iter().map(|(id,b)|{
            let baremetal = b.profile.kind.is_baremetal();
            let gw_health = self.backend_health(b);
            let mut value = json!({"executor_id":id,"kind":b.profile.kind.as_str(),"enabled":self.enabled,"online":!gw_health.is_offline(),"health":gw_health,"run_creation":self.can_create_runs(),"limits":{"gpus":b.profile.max_gpus,"cpus":b.profile.max_cpus,"memory_gb":b.profile.max_memory_gb,"walltime_seconds":b.profile.max_walltime_seconds},"partition":b.profile.partition,
            "capabilities":{"oci_to_sif":!baremetal && b.profile.launcher.is_apptainer(),"persistent_checkpoints":true,"dataset_upload":b.data_helper_config.is_some(),"data_preparation":if b.script_preparation{serde_json::json!("before_job")}else{serde_json::Value::Null},"metrics":true,"backend_result_stream":true,"capacity_query":true},"live_availability_checked":gw_health.last_checked_at.is_some()});
            if !baremetal {
                if let Some(info)=self.cached_backfill(id){
                    value["capabilities"]["backfill"]=info;
                }
                value["capabilities"]["checkpoint_retention"]=json!(self.supports_scanning(b) && self.supports_archive_restore(b));
                value["capabilities"]["checkpoint_glob"]=json!(self.supports_scanning(b));
                value["capabilities"]["oss_checkpoint_archive"]=json!(self.supports_scanning(b)&&self.supports_archive_restore(b));
                value["capabilities"]["oss_checkpoint_restore"] = json!(self.supports_archive_restore(b));
                value["capabilities"]["launcher"] = json!(b.profile.launcher);
                if !b.profile.launcher.is_apptainer() {
                    value["capabilities"]["prebuilt_only"] = json!(true);
                    if b.data_helper_config.is_some() {
                        value["capabilities"]["dataset_access"] = json!("sealed-files");
                    }
                }
            }
            if let Some(platform) = &b.platform {
                value["platform"] = json!(platform);
            }
            if let Some(accelerator) = &b.accelerator {
                value["accelerator"] = json!(accelerator);
            }
            if let Some(device_model) = &b.device_model {
                value["device_model"] = json!(device_model);
            }
            let prebuilt: Vec<Value> = b
                .runtimes
                .values()
                .filter(|rt| rt.prebuilt)
                .map(|rt| {
                    json!({
                        "runtime_id": rt.runtime_id,
                        "name": rt.name,
                        "image": rt.oci_image,
                        "default": b.default_runtime.as_deref() == Some(rt.runtime_id.as_str()),
                    })
                })
                .collect();
            if !prebuilt.is_empty() {
                value["capabilities"]["prebuilt_runtimes"] = json!(prebuilt);
            }
            let merged_ds = self.merged_shared_datasets(id, &b.shared_datasets);
            if !merged_ds.is_empty() {
                value["capabilities"]["shared_datasets"] = json!(merged_ds);
            }
            // What a client needs to name the Runtime before it uploads anything: when
            // delivery is configured, the worker is delivered to shared storage, so the
            // Runtime identity stays decoupled from `worker_sha256` upgrades.
            if let Some((_, worker)) = self.delivery_offer(b) {
                value["capabilities"]["code_delivery"] = json!({
                    "worker_sha256": worker,
                    "runtime_identity": ml_exp_core::cloud::build::BOOTSTRAP,
                });
            }
            if !baremetal && !gw_health.is_offline(){self.attach_shared_storage(id,&mut value);}
            value
        }).collect()
    }
    pub fn accepts(&self, executor: &str) -> bool {
        self.backends.contains_key(executor)
    }
    pub(super) fn merged_shared_datasets(
        &self,
        executor: &str,
        base: &[ml_exp_core::datasets::SharedDataset],
    ) -> Vec<ml_exp_core::datasets::SharedDataset> {
        let mut list = base.to_vec();
        if let Ok(raw) = self
            .slots
            .read_regular(OsStr::new("shared-datasets-extra.json"), 1024 * 1024)
        {
            if let Ok(extra) = serde_json::from_slice::<Value>(&raw) {
                if let Some(arr) = extra.get(executor).and_then(Value::as_array) {
                    for item in arr {
                        if let Ok(ds) = serde_json::from_value::<ml_exp_core::datasets::SharedDataset>(
                            item.clone(),
                        ) {
                            if let Some(existing) = list.iter_mut().find(|d| d.name == ds.name) {
                                *existing = ds;
                            } else {
                                list.push(ds);
                            }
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
    ) -> Result<()> {
        if !self.backends.contains_key(executor) {
            return Err(Error::Configuration);
        }
        let mut extra = self
            .slots
            .read_regular(OsStr::new("shared-datasets-extra.json"), 1024 * 1024)
            .ok()
            .and_then(|raw| serde_json::from_slice::<Value>(&raw).ok())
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
        let bytes =
            serde_json::to_vec_pretty(&Value::Object(extra)).map_err(why!(Error::Authority))?;
        self.slots
            .replace_regular(OsStr::new("shared-datasets-extra.json"), &bytes)
            .map_err(why!(Error::Authority))?;
        Ok(())
    }
    pub fn capacity(&self, executor: &str, refresh: bool, now: &str) -> Result<Value> {
        let backend = self.backends.get(executor).ok_or(Error::Configuration)?;
        let name = format!("capacity-{executor}.json");
        let effect = if refresh {
            match self
                .slots
                .lock(
                    OsStr::new(&format!("capacity-{executor}.lock")),
                    LockOptions {
                        create: true,
                        ..Default::default()
                    },
                )
                .map_err(why_lock!(Error::Busy, Error::Authority))
            {
                Ok(lock) => Some(lock),
                Err(Error::Busy) => None,
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        let old = if self
            .slots
            .entry_exists(OsStr::new(&name))
            .map_err(why!(Error::Authority))?
        {
            serde_json::from_slice::<Observation>(
                &self
                    .slots
                    .read_whole(OsStr::new(&name))
                    .map_err(why!(Error::Authority))?,
            )
            .map_err(why!(Error::Authority))?
        } else {
            capacity::unknown(executor).map_err(why!(Error::Configuration))?
        };
        if old.executor_id != executor {
            return Err(Error::Authority);
        }
        if effect.is_none() {
            let mut view = capacity::view(old, now).map_err(why!(Error::Authority))?;
            if refresh {
                // Another refresh owns the probe. Keep both original timestamps.
                view.status = if view.data.is_some() {
                    "STALE"
                } else {
                    "UNKNOWN"
                }
                .into();
                view.diagnostic = Some("CAPACITY_REFRESH_IN_PROGRESS".into());
                view.admission_guaranteed = false;
            }
            let mut out = json!(view);
            if !backend.profile.kind.is_baremetal() {
                self.attach_shared_storage(executor, &mut out);
            }
            let gw_health = self.backend_health(backend);
            out["gateway_health"] = json!(gw_health);
            if gw_health.is_offline() {
                out["status"] = json!("OFFLINE");
                out["diagnostic"] = json!("BACKEND_OFFLINE");
            }
            return Ok(out);
        }
        let gw_before = self.backend_health(backend);
        if gw_before.is_offline() {
            let checked_recently = gw_before
                .last_checked_at
                .as_deref()
                .and_then(|ts| {
                    let prev = time::OffsetDateTime::parse(
                        ts,
                        &time::format_description::well_known::Rfc3339,
                    )
                    .ok()?;
                    let curr = time::OffsetDateTime::parse(
                        now,
                        &time::format_description::well_known::Rfc3339,
                    )
                    .ok()?;
                    Some((curr - prev).whole_seconds())
                })
                .is_some_and(|age| (0..20).contains(&age));
            if checked_recently {
                let mut out = json!(capacity::view(old, now).map_err(why!(Error::Authority))?);
                out["gateway_health"] = json!(gw_before);
                out["status"] = json!("OFFLINE");
                out["diagnostic"] = json!("BACKEND_OFFLINE");
                return Ok(out);
            }
        }
        let baremetal_budget = if gw_before.is_offline() { 4 } else { 12 };
        let data = if backend.profile.kind.is_baremetal() {
            (|| {
                let mut argv = backend.ssh.argv();
                let at = argv
                    .iter()
                    .position(|s| s == &backend.ssh.helper_path)
                    .ok_or(Error::Configuration)?;
                argv.truncate(at);
                argv.extend([
                    backend.ssh.helper_path.clone(),
                    "slurm-helper".into(),
                    "--capacity".into(),
                    "--config".into(),
                    backend.ssh.helper_config_path.clone(),
                ]);
                let environment = backend.ssh.environment();
                let result = ml_exp_io::process::execute(ml_exp_io::process::Request {
                    argv: &argv,
                    cwd: &backend.ssh.local_cwd,
                    environment: ml_exp_io::process::Environment::Replace(&environment),
                    stdin: ml_exp_io::process::Input::Null,
                    stdout: ml_exp_io::process::Capture::Memory { limit: 1024 * 1024 },
                    stderr: ml_exp_io::process::Capture::Memory { limit: 65536 },
                    deadline: std::time::Instant::now()
                        + std::time::Duration::from_secs(baremetal_budget),
                    termination_grace: std::time::Duration::from_secs(2),
                    drain_grace: std::time::Duration::from_secs(2),
                    cancelled: &std::sync::atomic::AtomicBool::new(false),
                })
                .map_err(why!(Error::Authority))?;
                if result.exit_code != Some(0)
                    || result.timed_out
                    || result.cancelled
                    || result.failure.is_some()
                    || result.stdout.truncated
                    || !result.stdout.complete
                {
                    return Err(Error::Authority);
                }
                let value: Value =
                    serde_json::from_slice(&result.stdout.bytes).map_err(why!(Error::Authority))?;
                if !value.is_object() {
                    return Err(Error::Authority);
                }
                Ok(value)
            })()
        } else {
            (|| {
                let plan = ml_exp_core::slurm::allocation_plan(
                    &ml_exp_core::slurm::SshConnection {
                        ssh_binary: backend.ssh.ssh_binary.to_string_lossy().into_owned(),
                        alias: backend.ssh.target_alias.clone(),
                        control_path: None,
                    },
                    &backend.profile.partition,
                    &backend.profile.qos,
                )
                .map_err(why!(Error::Configuration))?;
                let mut argv = backend.ssh.argv();
                let at = argv
                    .iter()
                    .position(|s| s == &backend.ssh.helper_path)
                    .ok_or(Error::Configuration)?;
                argv.truncate(at);
                argv.push(plan.argv.last().ok_or(Error::Configuration)?.clone());
                let environment = backend.ssh.environment();
                let result = ml_exp_io::process::execute(ml_exp_io::process::Request {
                    argv: &argv,
                    cwd: &backend.ssh.local_cwd,
                    environment: ml_exp_io::process::Environment::Replace(&environment),
                    stdin: ml_exp_io::process::Input::Null,
                    stdout: ml_exp_io::process::Capture::Memory { limit: 1024 * 1024 },
                    stderr: ml_exp_io::process::Capture::Memory { limit: 65536 },
                    deadline: std::time::Instant::now()
                        + std::time::Duration::from_secs(u64::from(plan.timeout_seconds)),
                    termination_grace: std::time::Duration::from_secs(2),
                    drain_grace: std::time::Duration::from_secs(2),
                    cancelled: &std::sync::atomic::AtomicBool::new(false),
                })
                .map_err(why!(Error::Authority))?;
                if result.exit_code != Some(0)
                    || result.timed_out
                    || result.cancelled
                    || result.failure.is_some()
                    || result.stdout.truncated
                    || !result.stdout.complete
                {
                    return Err(Error::Authority);
                }
                let output =
                    std::str::from_utf8(&result.stdout.bytes).map_err(why!(Error::Authority))?;
                ml_exp_core::slurm::parse_capacity(output, &backend.profile.partition)
                    .map_err(why!(Error::Authority))
            })()
        };
        let refresh_ok = data.is_ok();
        let next = capacity::refresh(old, data.map_err(|_: Error| "unavailable"), now)
            .map_err(why!(Error::Authority))?;
        if refresh_ok {
            self.record_backend_probe_ok(backend, now);
        } else {
            self.record_backend_probe_fail(
                backend,
                now,
                "scheduler/SSH gateway unreachable during capacity refresh".into(),
                true,
            );
        }
        self.slots
            .replace_regular(
                OsStr::new(&name),
                &serde_json::to_vec(&next).map_err(why!(Error::Authority))?,
            )
            .map_err(why!(Error::Authority))?;
        let mut out = json!(next);
        if !backend.profile.kind.is_baremetal() {
            self.attach_shared_storage(executor, &mut out);
        }
        let gw_health = self.backend_health(backend);
        out["gateway_health"] = json!(gw_health);
        if gw_health.is_offline() {
            out["status"] = json!("OFFLINE");
            out["diagnostic"] = json!("BACKEND_OFFLINE");
        }
        Ok(out)
    }
}
