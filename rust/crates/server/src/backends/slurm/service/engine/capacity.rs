//! Uses the configured SSH identity and pinned known-hosts policy. The only
//! remote command is the pure scheduler observation plan, with bounded output.
use super::*;
use ml_exp_core::capacity::{self, Observation};
impl Service {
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
    pub fn catalogue(&self) -> Vec<Value> {
        self.backends.iter().map(|(id,b)|{
            let baremetal = b.profile.kind.is_baremetal();
            let mut value = json!({"executor_id":id,"kind":b.profile.kind.as_str(),"enabled":self.enabled,"run_creation":self.can_create_runs(),"limits":{"gpus":b.profile.max_gpus,"cpus":b.profile.max_cpus,"memory_gb":b.profile.max_memory_gb,"walltime_seconds":b.profile.max_walltime_seconds},"partition":b.profile.partition,
            "capabilities":{"oci_to_sif":!baremetal,"persistent_checkpoints":true,"dataset_upload":b.data_helper_config.is_some(),"data_preparation":if b.script_preparation{serde_json::json!("before_job")}else{serde_json::Value::Null},"metrics":true,"backend_result_stream":true,"capacity_query":true},"live_availability_checked":false});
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
            if !b.shared_datasets.is_empty() {
                value["capabilities"]["shared_datasets"] = json!(b.shared_datasets);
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
            value
        }).collect()
    }
    pub fn accepts(&self, executor: &str) -> bool {
        self.backends.contains_key(executor)
    }
    pub fn capacity(&self, executor: &str, refresh: bool, now: &str) -> Result<Value> {
        let backend = self.backends.get(executor).ok_or(Error::Configuration)?;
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
                    .map_err(why_lock!(Error::Authority))?,
            )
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
        if !refresh {
            return Ok(json!(
                capacity::view(old, now).map_err(why!(Error::Authority))?
            ));
        }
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
                    deadline: std::time::Instant::now() + std::time::Duration::from_secs(15),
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
                    deadline: std::time::Instant::now() + std::time::Duration::from_secs(12),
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
                let snapshot =
                    ml_exp_core::slurm::parse_allocation(output, &backend.profile.partition)
                        .map_err(why!(Error::Authority))?;
                let mut value = json!(snapshot);
                value["source"] = json!("slurm");
                value["scope"] = json!("partition");
                value["partition"] = json!(backend.profile.partition);
                value["queue_summary"] = ml_exp_core::slurm::summarize_allocation(&snapshot);
                Ok(value)
            })()
        };
        let next = capacity::refresh(old, data.map_err(|_: Error| "unavailable"), now)
            .map_err(why!(Error::Authority))?;
        self.slots
            .replace_regular(
                OsStr::new(&name),
                &serde_json::to_vec(&next).map_err(why!(Error::Authority))?,
            )
            .map_err(why!(Error::Authority))?;
        Ok(json!(next))
    }
}
