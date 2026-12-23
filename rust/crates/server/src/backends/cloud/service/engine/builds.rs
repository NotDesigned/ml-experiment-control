//! Rust owns Runtime identity, dispatch intent and reconciliation. The builder
//! is a separate Python process; its narrow native-image recipe receipt cannot
//! be mistaken for another image.
use super::*;
use ml_exp_core::cloud::{
    build::{BOOTSTRAP, Definition},
    run::Runtime,
};

mod bridge;
mod building;
mod preparing;
use bridge::now_rfc3339;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub socket: std::path::PathBuf,
    pub peer_uid: u32,
    pub worker_sha256: String,
    /// Every release's worker, each file named by its hash, for jobs to fetch the one their
    /// Run froze. Without it new Runtimes keep naming their worker, as they always did.
    #[serde(default)]
    pub worker_store: Option<std::path::PathBuf>,
    /// The base of SenseCore's data images. That backend was removed; the setting is
    /// still accepted so an existing configuration loads, and it is ignored.
    #[serde(default, rename = "data_base_image")]
    _data_base_image: Option<String>,
    #[serde(default)]
    pub slurm: std::collections::BTreeMap<String, Materializer>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Materializer {
    pub ssh: crate::backends::slurm::Ssh,
    pub target: helper::Target,
    pub ssh_alias: String,
}
impl Materializer {
    fn connection(&self) -> cloud::Result<crate::backends::slurm::SshConfig> {
        let s = &self.ssh;
        let value = crate::backends::slurm::SshConfig {
            target: self.target.clone(),
            ssh_binary: s.binary.clone(),
            config_file: s.config_file.clone(),
            known_hosts_file: s.known_hosts_file.clone(),
            target_alias: self.ssh_alias.clone(),
            helper_path: s.helper_path.clone(),
            helper_config_path: s.helper_config_path.clone(),
            local_cwd: s.local_cwd.clone(),
            agent_socket: s.agent_socket.clone(),
            budget: crate::backends::slurm::Budget {
                timeout: Duration::from_secs(7200),
                connect_timeout_seconds: s.connect_timeout_seconds,
                termination_grace: Duration::from_secs(3),
                drain_grace: Duration::from_secs(3),
            },
        };
        value
            .validate()
            .map_err(why!(cloud::Error::configuration()))?;
        Ok(value)
    }
}
impl Settings {
    pub fn validate(&self) -> cloud::Result<()> {
        if !ml_exp_core::managed::absolute(&self.socket)
            || !helper::valid_digest(&self.worker_sha256)
            || self
                .worker_store
                .as_ref()
                .is_some_and(|store| !ml_exp_core::managed::absolute(store))
        {
            return Err(cloud::Error::configuration());
        }
        for (id, target) in &self.slurm {
            if id != &target.target.backend_id {
                return Err(cloud::Error::configuration());
            }
            target.connection()?;
        }
        Ok(())
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    project: String,
    runtime_id: String,
    definition: Definition,
    source_receipt_sha256: String,
    worker_sha256: String,
    started: bool,
    slurm_runtime: Option<ml_exp_core::first_submission::native::Runtime>,
    runtime: Option<Runtime>,
    diagnostic: Option<Value>,
    /// Original image identity for provenance. Never forward another project's logs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reused_from: Option<String>,
}
struct Activity {
    active: Arc<std::sync::Mutex<std::collections::BTreeSet<String>>>,
    id: String,
}
impl Drop for Activity {
    fn drop(&mut self) {
        if let Ok(mut active) = self.active.lock() {
            active.remove(&self.id);
        }
    }
}
pub(super) fn worker_unavailable() -> cloud::Error {
    cloud::Error {
        code: "WORKER_BINARY_UNAVAILABLE".into(),
        http_status: Some(409),
        uncertain: false,
    }
}
fn name(id: &str) -> cloud::Result<String> {
    if !id
        .strip_prefix("runtime.")
        .is_some_and(|s| helper::valid_digest(&format!("sha256:{s}")))
    {
        return Err(cloud::Error::configuration());
    }
    Ok(format!("{id}.runtime.json"))
}
fn retry_proven(proof: &Value, id: &str) -> bool {
    let observed = proof["observed_at"].as_str().and_then(|value| {
        time::OffsetDateTime::parse(value, &time::format_description::well_known::Rfc3339).ok()
    });
    proof.as_object().is_some_and(|fields| fields.len() == 6)
        && proof["source"] == "pai-dsw-reconcile.v1"
        && proof["bundle_id"].as_str() == id.strip_prefix("runtime.")
        && proof["registry_manifest_status"].as_u64() == Some(404)
        && proof["active_builders"].as_u64() == Some(0)
        && proof["leases_clear"] == true
        && observed.is_some_and(|at| {
            let age = time::OffsetDateTime::now_utc() - at;
            age >= time::Duration::ZERO && age <= time::Duration::seconds(60)
        })
}
#[test]
fn only_fresh_exact_deleted_dsw_proof_grants_runtime_retry() {
    let id = format!("runtime.{}", "a".repeat(64));
    let proof = json!({"source":"pai-dsw-reconcile.v1","bundle_id":"a".repeat(64),
        "observed_at":time::OffsetDateTime::now_utc().format(&time::format_description::well_known::Rfc3339).unwrap(),
        "registry_manifest_status":404,"active_builders":0,"leases_clear":true});
    assert!(retry_proven(&proof, &id));
    for (key, value) in [
        ("bundle_id", json!("b".repeat(64))),
        ("registry_manifest_status", json!(200)),
        ("active_builders", json!(1)),
        ("leases_clear", json!(false)),
        ("observed_at", json!("2020-01-01T00:00:00Z")),
        ("observed_at", json!("2099-01-01T00:00:00Z")),
        ("extra", json!(true)),
    ] {
        let mut changed = proof.clone();
        changed[key] = value;
        assert!(!retry_proven(&changed, &id));
    }
    assert!(!retry_proven(&Value::Null, &id));
}
fn bootstraps(record: &Record) -> bool {
    record
        .definition
        .id(&record.project, BOOTSTRAP)
        .is_ok_and(|id| id == record.runtime_id)
}
impl Service {
    pub fn has_builds(&self) -> bool {
        self.builds.is_some()
    }
    /// `Some` where a new Runtime on this executor is decoupled from `worker_sha256`
    /// upgrades: PAI (via worker exchange) and Slurm (via shared-storage worker delivery),
    /// once a server holds a `worker_store`.
    pub(super) fn bootstrap_identity(&self, executor: &str) -> Option<&'static str> {
        let settings = self.builds.as_ref()?;
        settings.worker_store.as_ref()?;
        ((self.has_exchange() && self.accepts(executor) && !settings.slurm.contains_key(executor))
            || settings.slurm.contains_key(executor))
        .then_some(BOOTSTRAP)
    }
    /// Told by the stored identity, which a record cannot disagree with. A Runtime named in
    /// a backend's configuration has no record, and is built with the worker it names.
    pub(super) fn runtime_bootstraps(&self, project: &str, id: &str) -> cloud::Result<bool> {
        if !self.runtime_recorded(id)? {
            return Ok(false);
        }
        Ok(bootstraps(&self.build_record(project, id)?))
    }
    /// What a new Run on this Runtime freezes, so that the Run shows which worker it ran
    /// with. Refused here rather than when a job starts if no job could fetch it.
    pub(super) fn worker_for_new_run(
        &self,
        project: &str,
        runtime: &str,
    ) -> cloud::Result<Option<String>> {
        if !self.runtime_bootstraps(project, runtime)? {
            return Ok(None);
        }
        let settings = self.builds.as_ref().ok_or_else(worker_unavailable)?;
        // Hashing about 8 MiB is cheap beside a job that could not start.
        self.stored_worker(&settings.worker_sha256)?;
        Ok(Some(settings.worker_sha256.clone()))
    }
    pub fn runtimes(&self, project: &str) -> cloud::Result<Value> {
        self.project_hash(project)?;
        let mut rows = Vec::new();
        for name in self.slots.entry_names().map_err(io)? {
            let Some(id) = name.to_str().and_then(|s| s.strip_suffix(".runtime.json")) else {
                continue;
            };
            let value = read(
                &self.slots,
                name.to_str().ok_or_else(cloud::Error::evidence)?,
            )?;
            if value["project"] == project {
                rows.push(self.runtime_status(project, id)?);
            }
        }
        Ok(json!({"project":project,"runtimes":rows}))
    }
    fn build_record(&self, project: &str, id: &str) -> cloud::Result<Record> {
        let record: Record = serde_json::from_value(read(&self.slots, &name(id)?)?)
            .map_err(why!(cloud::Error::evidence()))?;
        if record.project != project
            || record.runtime_id != id
            || !bootstraps(&record)
                && record
                    .definition
                    .id(project, &record.worker_sha256)
                    .map_err(why!(cloud::Error::evidence()))?
                    != id
            || canonical::protocol_identity(
                &self
                    .sources
                    .read(project, &record.definition.source_id)
                    .map_err(why!(cloud::Error::evidence()))?,
            )
            .map_err(why!(cloud::Error::evidence()))?
                != record.source_receipt_sha256
        {
            return Err(cloud::Error::evidence());
        }
        if let Some(runtime) = &record.runtime {
            runtime.validate().map_err(why!(cloud::Error::evidence()))?;
            if runtime.runtime_id != id
                || runtime.source_id != record.definition.source_id
                || runtime.worker_sha256 != record.worker_sha256
                || !record.started
            {
                return Err(cloud::Error::evidence());
            }
        }
        if let Some(origin) = &record.reused_from {
            if origin == id
                || name(origin).is_err()
                || !bootstraps(&record)
                || record.runtime.is_none()
                || record.slurm_runtime.is_some()
                || record.diagnostic.is_some()
            {
                return Err(cloud::Error::evidence());
            }
        }
        Ok(record)
    }
    fn build_view(&self, record: &Record) -> Value {
        let active = self
            .active_builds
            .lock()
            .is_ok_and(|s| s.contains(&record.runtime_id));
        let is_slurm = self
            .builds
            .as_ref()
            .is_some_and(|s| s.slurm.contains_key(&record.definition.executor));
        let ready = record.runtime.is_some() && (!is_slurm || record.slurm_runtime.is_some());
        let in_progress_diag = record.diagnostic.as_ref().filter(|d| {
            matches!(
                d.get("code").and_then(Value::as_str),
                Some("OCI_TO_SIF_EXECUTING" | "BUILD_EXECUTING")
            )
        });
        let oci_in_progress = in_progress_diag
            .and_then(|d| d.get("code"))
            .and_then(Value::as_str)
            == Some("OCI_TO_SIF_EXECUTING");
        let status = if ready {
            "READY"
        } else if active || oci_in_progress {
            "EXECUTING"
        } else if record.started {
            "RECONCILE_REQUIRED"
        } else {
            "PREPARED"
        };
        let phase = if ready {
            "READY"
        } else if is_slurm && record.runtime.is_some() {
            "OCI_TO_SIF"
        } else if active || record.started {
            "DOCKER_BUILD"
        } else {
            "PREPARED"
        };
        let progress = if status == "EXECUTING" {
            json!({
                "phase": phase,
                "state": "EXECUTING",
                "started_at": in_progress_diag
                    .and_then(|d| d.get("started_at"))
                    .cloned()
                    .unwrap_or(Value::Null),
            })
        } else {
            Value::Null
        };
        let build_error = if in_progress_diag.is_some() {
            Value::Null
        } else {
            json!(record.diagnostic)
        };
        let mut view = json!({
            "project": record.project,
            "runtime_id": record.runtime_id,
            "source_id": record.definition.source_id,
            "executor": record.definition.executor,
            "status": status,
            "phase": phase,
            "progress": progress,
            "runtime": record.runtime,
            "slurm_runtime": record.slurm_runtime,
            "build_error": build_error,
            "retry_safe": !record.started && !active,
            "scheduler_submitted": false,
            "confirmation": format!("BUILD {}", record.runtime_id)
        });
        if record.reused_from.is_some() {
            view["image_reused"] = json!(true);
        }
        // An upgrade gave a stuck build a new identity. This one keeps its identity, and
        // nothing here can prove that a build left nothing behind, so a person must.
        if view["status"] == "RECONCILE_REQUIRED" && bootstraps(record) {
            view["operator_step"] = json!(format!(
                "An operator must act if reconciling does not settle this: confirm that no builder is running and that tag bundle-{} is not in the registry, then remove {}.runtime.json from cloud-submissions/slots in the registry root; the next attempt starts over",
                record
                    .runtime_id
                    .strip_prefix("runtime.")
                    .unwrap_or(&record.runtime_id),
                record.runtime_id,
            ));
        }
        view
    }
    pub fn runtime(&self, project: &str, executor: &str, id: &str) -> cloud::Result<Runtime> {
        if let Some(backend) = self.try_backend(executor) {
            if let Some(runtime) = backend.definition.runtimes.get(id) {
                return Ok(runtime.clone());
            }
            if backend.adapter.profile.is_agent() {
                let worker_sha = self.builds.as_ref().map(|b| b.worker_sha256.as_str());
                if let Some(runtime) = self.agent_broker.resolve_runtime(executor, id, worker_sha) {
                    return Ok(runtime);
                }
            }
        }
        let record = self.build_record(project, id)?;
        if record.definition.executor != executor {
            return Err(cloud::Error::evidence());
        }
        record.runtime.ok_or_else(cloud::Error::evidence)
    }
}
