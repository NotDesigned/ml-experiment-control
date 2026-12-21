//! Rust owns Runtime identity, dispatch intent and reconciliation. The builder
//! is a separate Python process; its narrow native-image recipe receipt cannot
//! be mistaken for another image.
use super::*;
use ml_exp_core::cloud::{
    build::{BOOTSTRAP, Definition},
    run::Runtime,
};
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
    pub fn prepare_runtime(&self, project: &str, definition: Definition) -> cloud::Result<Value> {
        let _lock = self.lock("builds.prepare_runtime")?;
        let settings = self
            .builds
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?;
        definition
            .validate()
            .map_err(why!(cloud::Error::configuration()))?;
        if !(self.accepts(&definition.executor)
            || settings.slurm.contains_key(&definition.executor))
        {
            return Err(cloud::Error::configuration());
        }
        let source = self
            .sources
            .read(project, &definition.source_id)
            .map_err(why!(cloud::Error::evidence()))?;
        let id = definition
            .id(
                project,
                self.bootstrap_identity(&definition.executor)
                    .unwrap_or(&settings.worker_sha256),
            )
            .map_err(why!(cloud::Error::configuration()))?;
        if self
            .slots
            .entry_exists(OsStr::new(&name(&id)?))
            .map_err(io)?
        {
            let record = self.build_record(project, &id)?;
            drop(_lock);
            return self.reuse_or_view(&record);
        }
        let record = Record {
            project: project.into(),
            runtime_id: id,
            definition,
            source_receipt_sha256: canonical::protocol_identity(&source)
                .map_err(why!(cloud::Error::evidence()))?,
            worker_sha256: settings.worker_sha256.clone(),
            started: false,
            slurm_runtime: None,
            runtime: None,
            diagnostic: None,
            reused_from: None,
        };
        write(&self.slots, &name(&record.runtime_id)?, &record)?;
        drop(_lock);
        self.reuse_or_view(&record)
    }

    fn reuse_or_view(&self, record: &Record) -> cloud::Result<Value> {
        Ok(self
            .reuse_image(record)?
            .unwrap_or_else(|| self.build_view(record)))
    }

    /// Only local projects with identical sealed inputs can share PAI images.
    /// Validate both records again after registry I/O, outside the metadata lock.
    fn reuse_image(&self, target: &Record) -> cloud::Result<Option<Value>> {
        let executor = &target.definition.executor;
        if !self.enabled
            || target.started
            || target.runtime.is_some()
            || !bootstraps(target)
            || self.bootstrap_identity(executor) != Some(BOOTSTRAP)
            || !self
                .try_backend(executor)
                .is_some_and(|b| b.adapter.profile.try_pai().is_some())
            || self
                .active_builds
                .lock()
                .map_err(|_| cloud::Error::evidence())?
                .contains(&target.runtime_id)
        {
            return Ok(None);
        }
        self.require_active(&target.project)?;
        let mut projects = self
            .settings
            .known_projects()
            .map_err(why!(cloud::Error::evidence()))?;
        projects.sort_by(|a, b| a.project.cmp(&b.project));
        for other in projects {
            if other.project == target.project {
                continue;
            }
            let origin = target
                .definition
                .id(&other.project, BOOTSTRAP)
                .map_err(why!(cloud::Error::evidence()))?;
            if !self.runtime_recorded(&origin)? || self.require_active(&other.project).is_err() {
                continue;
            }
            let Ok(donor) = self.build_record(&other.project, &origin) else {
                continue;
            };
            let Some(runtime) = donor.runtime.as_ref() else {
                continue;
            };
            if donor.reused_from.is_some()
                || donor.diagnostic.is_some()
                || runtime.prebuilt
                || donor.definition != target.definition
                || donor.slurm_runtime.is_some()
                || !bootstraps(&donor)
            {
                continue;
            }
            // The builder checks the original receipt, registry, manifest digest,
            // linux/amd64 platform, source, worker and image labels. No tag lookup.
            let (status, proof) = self.builder_call(&donor, "verify")?;
            if status != 200 || proof["runtime_id"] != origin {
                return Err(cloud::Error {
                    code: "IMAGE_REUSE_UNVERIFIED".into(),
                    http_status: Some(503),
                    uncertain: false,
                });
            }
            if proof["available"] == false {
                continue;
            }
            if proof["available"] != true || proof["runtime"] != json!(runtime) {
                return Err(cloud::Error::evidence());
            }
            let _guard = self.lock("builds.reuse_image")?;
            self.require_active(&target.project)?;
            self.require_active(&other.project)?;
            let mut current = self.build_record(&target.project, &target.runtime_id)?;
            if encode(&current)? != encode(target)?
                || self
                    .active_builds
                    .lock()
                    .map_err(|_| cloud::Error::evidence())?
                    .contains(&target.runtime_id)
            {
                return Ok(Some(self.build_view(&current)));
            }
            if encode(&self.build_record(&other.project, &origin)?)? != encode(&donor)? {
                return Err(cloud::Error::evidence());
            }
            // Preserve the worker actually embedded in the image. A new run
            // separately freezes and fetches the current worker at launch.
            let mut pinned = runtime.clone();
            pinned.runtime_id = current.runtime_id.clone();
            pinned.validate().map_err(why!(cloud::Error::evidence()))?;
            current.worker_sha256 = pinned.worker_sha256.clone();
            current.runtime = Some(pinned);
            current.started = true;
            current.diagnostic = None;
            current.reused_from = Some(origin);
            self.slots
                .replace_regular(OsStr::new(&name(&current.runtime_id)?), &encode(&current)?)
                .map_err(io)?;
            return Ok(Some(self.build_view(&current)));
        }
        Ok(None)
    }
    pub(super) fn runtime_recorded(&self, id: &str) -> cloud::Result<bool> {
        self.slots.entry_exists(OsStr::new(&name(id)?)).map_err(io)
    }
    /// What `build_view` shows of a Runtime whose record does not exist yet.
    pub(super) fn unrecorded_runtime(project: &str, id: &str) -> Value {
        json!({"project":project,"runtime_id":id,"status":"PREPARED","retry_safe":true,
            "scheduler_submitted":false,"confirmation":format!("BUILD {id}")})
    }
    pub fn runtime_status(&self, project: &str, id: &str) -> cloud::Result<Value> {
        Ok(self.build_view(&self.build_record(project, id)?))
    }
    fn builder_call(&self, record: &Record, operation: &str) -> cloud::Result<(u16, Value)> {
        let settings = self
            .builds
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?;
        // Only a new build embeds the configured worker. Reads of an earlier
        // build's logs, progress or late publication stay valid across upgrades.
        if operation == "build" && record.worker_sha256 != settings.worker_sha256 {
            return Err(cloud::Error {
                code: "NATIVE_BUILD_NOT_DISPATCHED".into(),
                http_status: None,
                uncertain: false,
            });
        }
        // The Slurm gateways cannot pull from the main registry. `false` is what a PAI
        // build has always sent; SenseCore's `true` is retired.
        let executor = &record.definition.executor;
        let mirror = if settings.slurm.contains_key(executor) {
            json!("slurm")
        } else {
            json!(false)
        };
        let payload = json!({"operation":format!("native-{operation}"),"runtime_id":record.runtime_id,"project":record.project,"source_id":record.definition.source_id,
            "base_image":record.definition.base_image,"dockerfile":record.definition.dockerfile,"worker_sha256":record.worker_sha256,"mirror":mirror});
        let timeout = if operation == "build" { 7200 } else { 30 };
        let (status, bytes) = ml_exp_io::unix_http::request_observed(
            &settings.socket,
            settings.peer_uid,
            &encode(&payload)?,
            Duration::from_secs(timeout),
        )
        .map_err(|error| cloud::Error {
            code: if error.may_have_sent {
                "NATIVE_BUILD_RPC_UNCERTAIN"
            } else {
                "NATIVE_BUILD_NOT_DISPATCHED"
            }
            .into(),
            http_status: None,
            uncertain: error.may_have_sent,
        })?;
        let value = Value::Object(
            ml_exp_core::json::mapping(&bytes).map_err(why!(cloud::Error::evidence()))?,
        );
        Ok((status, value))
    }
    fn accept_build(&self, record: &mut Record, status: u16, result: Value) -> cloud::Result<()> {
        if status == 200 {
            let runtime: Runtime = serde_json::from_value(result["runtime"].clone())
                .map_err(why!(cloud::Error::evidence()))?;
            runtime.validate().map_err(why!(cloud::Error::evidence()))?;
            if result["runtime_id"] != record.runtime_id
                || result["project"] != record.project
                || result["source_id"] != record.definition.source_id
                || result["recipe"] != ml_exp_core::cloud::build::CONTRACT
                || runtime.runtime_id != record.runtime_id
                || runtime.source_id != record.definition.source_id
                || runtime.worker_sha256 != record.worker_sha256
            {
                return Err(cloud::Error::evidence());
            }
            if record.runtime.as_ref().is_some_and(|old| *old != runtime) {
                return Err(cloud::Error::evidence());
            }
            record.runtime = Some(runtime);
            record.started = true;
            record.diagnostic = None;
        } else {
            // Diagnostics have no commands, URLs, credentials or raw response.
            let missing = result["code"] == "BUILD_RECEIPT_MISSING";
            let retry = missing && retry_proven(&result["retry_proof"], &record.runtime_id);
            let mut diagnostic = json!({"http_status":status,"code":result["code"].as_str().filter(|s|s.len()<=100&&s.bytes().all(|b|b.is_ascii_uppercase()||b.is_ascii_digit()||b==b'_')).unwrap_or("NATIVE_BUILD_UNRESOLVED"),"retry_safe":retry});
            let mut details = serde_json::Map::new();
            for key in ["error_class", "phase", "reason", "instance_id"] {
                if let Some(value) = result["details"][key].as_str().filter(|s| {
                    !s.is_empty()
                        && s.len() <= 100
                        && s.bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                }) {
                    details.insert(key.into(), json!(value));
                }
            }
            for key in [
                "log_offset",
                "poll_failures",
                "timeout_seconds",
                "exit_code",
            ] {
                if let Some(value) = result["details"][key].as_u64() {
                    details.insert(key.into(), json!(value));
                }
            }
            if !details.is_empty() {
                diagnostic["details"] = Value::Object(details);
            }
            if missing {
                if let Some(previous) = &record.diagnostic {
                    if previous["code"] == "BUILD_RECEIPT_MISSING" {
                        if let Some(original) = previous.get("build_failure") {
                            diagnostic["build_failure"] = original.clone();
                        }
                    } else if previous["code"] != "BUILD_EXECUTING" {
                        diagnostic["build_failure"] = previous.clone();
                    }
                }
            }
            if retry {
                record.started = false;
                diagnostic["retry_proof"] = result["retry_proof"].clone();
            }
            record.diagnostic = Some(diagnostic);
        }
        self.slots
            .replace_regular(OsStr::new(&name(&record.runtime_id)?), &encode(record)?)
            .map_err(io)
    }
    pub fn execute_runtime(
        self: &Arc<Self>,
        project: &str,
        id: &str,
        confirmation: &str,
    ) -> cloud::Result<Value> {
        if !self.enabled || confirmation != format!("BUILD {id}") {
            return Err(cloud::Error::configuration());
        }
        if let Some(view) = self.reuse_image(&self.build_record(project, id)?)? {
            return Ok(view);
        }
        let lock = self.lock("builds.execute_runtime#1")?;
        let mut record = self.build_record(project, id)?;
        if record.started || self.active_builds.lock().is_ok_and(|s| s.contains(id)) {
            return Ok(self.build_view(&record));
        }
        // Its identity does not depend on the worker, and only the current one can be
        // embedded, so one prepared before an upgrade is built with the one after it.
        if bootstraps(&record) {
            if let Some(settings) = &self.builds {
                record.worker_sha256 = settings.worker_sha256.clone();
            }
        }
        record.started = true;
        let started_at = now_rfc3339();
        record.diagnostic = Some(json!({
            "code": "BUILD_EXECUTING",
            "phase": "BUILDING_ON_DSW",
            "started_at": started_at,
            "retry_safe": false,
        }));
        self.slots
            .replace_regular(OsStr::new(&name(id)?), &encode(&record)?)
            .map_err(io)?;
        drop(lock);
        let response = json!({"project":record.project,"runtime_id":record.runtime_id,"status":"EXECUTING","scheduler_submitted":false,"retry_safe":false});
        let service = Arc::clone(self);
        let project = project.to_owned();
        let id = id.to_owned();
        self.active_builds
            .lock()
            .map_err(|_| cloud::Error::evidence())?
            .insert(id.clone());
        let activity = Activity {
            active: Arc::clone(&self.active_builds),
            id: id.clone(),
        };
        std::thread::Builder::new()
            .name("native-image-build".into())
            .spawn(move || {
                let _activity = activity;
                let result = service.builder_call(&record, "build");
                // A busy metadata lock cannot erase an uncertain effect. The saved
                // intent remains reconcilable if receipt publication cannot commit.
                if let Ok(_lock) = service.lock("builds.execute_runtime#2") {
                    if let Ok(mut current) = service.build_record(&project, &id) {
                        match result {
                            Ok((status, value)) => {
                                let _ = service.accept_build(&mut current, status, value);
                            }
                            Err(error)
                                if error.code == "NATIVE_BUILD_NOT_DISPATCHED"
                                    && !error.uncertain
                                    && current.runtime.is_none() =>
                            {
                                current.started = false;
                                current.diagnostic =
                                    Some(json!({"code":"NATIVE_BUILD_NOT_DISPATCHED",
                                    "retry_safe":true,"scheduler_submitted":false}));
                                if let (Ok(name), Ok(bytes)) = (name(&id), encode(&current)) {
                                    let _ =
                                        service.slots.replace_regular(OsStr::new(&name), &bytes);
                                }
                            }
                            Err(_) => {
                                let _ = service.accept_build(
                                    &mut current,
                                    503,
                                    json!({"code":"NATIVE_BUILD_RPC_UNCERTAIN"}),
                                );
                            }
                        }
                    }
                }
                if service
                    .builds
                    .as_ref()
                    .is_some_and(|s| s.slurm.contains_key(&record.definition.executor))
                {
                    let should_materialize = if let Ok(_lock) =
                        service.lock("builds.execute_runtime#3")
                    {
                        if let Ok(mut current) = service.build_record(&project, &id) {
                            if current.runtime.is_some() && current.slurm_runtime.is_none() {
                                current.diagnostic = Some(json!({
                                    "code": "OCI_TO_SIF_EXECUTING",
                                    "phase": "OCI_TO_SIF",
                                    "started_at": now_rfc3339(),
                                    "retry_safe": false,
                                    "scheduler_submitted": false,
                                }));
                                if let (Ok(slot), Ok(bytes)) = (name(&id), encode(&current)) {
                                    let _ =
                                        service.slots.replace_regular(OsStr::new(&slot), &bytes);
                                }
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if should_materialize {
                        let _ = service.materialize_runtime(&project, &id, true);
                    }
                }
            })
            .map_err(why!(cloud::Error {
                code: "BUILD_DISPATCH_UNCERTAIN".into(),
                http_status: None,
                uncertain: true,
            }))?;
        Ok(response)
    }
    pub fn start_materialize_runtime(
        self: &Arc<Self>,
        project: &str,
        id: &str,
    ) -> cloud::Result<Value> {
        let lock = self.lock("builds.start_materialize_runtime")?;
        let mut record = self.build_record(project, id)?;
        if !self.enabled {
            return Err(cloud::Error::configuration());
        }
        if record.slurm_runtime.is_some() || self.active_builds.lock().is_ok_and(|s| s.contains(id))
        {
            return Ok(self.build_view(&record));
        }
        if record.runtime.is_none() {
            return Err(cloud::Error::evidence());
        }
        if !self
            .builds
            .as_ref()
            .is_some_and(|s| s.slurm.contains_key(&record.definition.executor))
        {
            return Err(cloud::Error::configuration());
        }
        record.diagnostic = Some(json!({
            "code": "OCI_TO_SIF_EXECUTING",
            "phase": "OCI_TO_SIF",
            "started_at": now_rfc3339(),
            "retry_safe": false,
            "scheduler_submitted": false,
        }));
        self.slots
            .replace_regular(OsStr::new(&name(id)?), &encode(&record)?)
            .map_err(io)?;
        drop(lock);
        self.active_builds
            .lock()
            .map_err(|_| cloud::Error::evidence())?
            .insert(id.to_owned());
        let response = self.build_view(&record);
        let service = Arc::clone(self);
        let project = project.to_owned();
        let id = id.to_owned();
        let activity = Activity {
            active: Arc::clone(&self.active_builds),
            id: id.clone(),
        };
        std::thread::Builder::new()
            .name("native-image-materialize".into())
            .spawn(move || {
                let _activity = activity;
                let _ = service.materialize_runtime(&project, &id, true);
            })
            .map_err(why!(cloud::Error {
                code: "BUILD_DISPATCH_UNCERTAIN".into(),
                http_status: None,
                uncertain: true,
            }))?;
        Ok(response)
    }
    pub fn reconcile_runtime(&self, project: &str, id: &str) -> cloud::Result<Value> {
        let mut record = self.build_record(project, id)?;
        if self.active_builds.lock().is_ok_and(|s| s.contains(id)) {
            return Ok(self.build_view(&record));
        }
        if record.runtime.is_none() && record.started {
            let observed = encode(&record)?;
            let (status, value) = self.builder_call(&record, "reconcile")?;
            let _lock = self.lock("builds.reconcile_runtime")?;
            record = self.build_record(project, id)?;
            if encode(&record)? != observed
                || self.active_builds.lock().is_ok_and(|s| s.contains(id))
            {
                return Ok(self.build_view(&record));
            }
            self.accept_build(&mut record, status, value)?;
        }
        if self
            .builds
            .as_ref()
            .is_some_and(|s| s.slurm.contains_key(&record.definition.executor))
            && record.runtime.is_some()
            && record.slurm_runtime.is_none()
        {
            return self.materialize_runtime(project, id, false);
        }
        self.reuse_or_view(&record)
    }
    pub fn runtime_logs(&self, project: &str, id: &str, progress: bool) -> cloud::Result<Value> {
        let record = self.build_record(project, id)?;
        if record.reused_from.is_some() {
            let note =
                "Reused a verified PAI image from an identical build. No new build was started.";
            let mut result =
                json!({"runtime_id":id,"lines":[note],"truncated":false,"image_reused":true});
            if progress {
                result["progress"] =
                    json!({"status":"READY","phase":"READY","message":note,"events":[]});
            }
            return Ok(result);
        }
        let (status, value) =
            self.builder_call(&record, if progress { "progress" } else { "logs" })?;
        if status != 200 || value["runtime_id"] != id {
            return Err(cloud::Error::evidence());
        }
        let text = experiment_redact::redact_line(&value.to_string());
        let mut doc: Value = serde_json::from_str(&text).map_err(why!(cloud::Error::evidence()))?;
        let is_slurm = self
            .builds
            .as_ref()
            .is_some_and(|s| s.slurm.contains_key(&record.definition.executor));
        if is_slurm && record.runtime.is_some() {
            if let Some(mat) = self.materialize_logs(&record) {
                let mat_status = mat["status"].as_str().unwrap_or("IDLE");
                let partial_bytes = mat["partial_bytes"].as_u64().unwrap_or(0);
                let sif_bytes = mat["sif_bytes"].as_u64().unwrap_or(0);
                let mut appended = Vec::new();
                if mat_status != "NOT_STARTED" {
                    appended.push(format!(
                        "--- OCI -> SIF ({}) ---",
                        record.definition.executor
                    ));
                    let size_note = if sif_bytes > 0 {
                        format!(" sif={:.1} MB", sif_bytes as f64 / (1024.0 * 1024.0))
                    } else if partial_bytes > 0 {
                        format!(
                            " partial_sif={:.1} MB",
                            partial_bytes as f64 / (1024.0 * 1024.0)
                        )
                    } else {
                        String::new()
                    };
                    appended.push(format!("[oci-to-sif] status={mat_status}{size_note}"));
                    if let Some(mat_lines) = mat["lines"].as_array() {
                        for line in mat_lines {
                            if let Some(s) = line.as_str() {
                                appended.push(s.to_owned());
                            }
                        }
                    }
                }
                if !appended.is_empty() {
                    if let Some(lines) = doc.get_mut("lines").and_then(Value::as_array_mut) {
                        for line in appended {
                            lines.push(json!(line));
                        }
                    }
                }
                if progress && record.slurm_runtime.is_none() && mat_status == "EXECUTING" {
                    let msg = if partial_bytes > 0 {
                        format!(
                            "converting OCI -> SIF on {} ({:.1} MB written)",
                            record.definition.executor,
                            partial_bytes as f64 / (1024.0 * 1024.0)
                        )
                    } else {
                        format!("converting OCI -> SIF on {}", record.definition.executor)
                    };
                    if let Some(prog) = doc.get_mut("progress").and_then(Value::as_object_mut) {
                        prog.insert("phase".into(), json!("OCI_TO_SIF"));
                        prog.insert("status".into(), json!("EXECUTING"));
                        prog.insert("message".into(), json!(msg));
                    }
                }
                if let Some(obj) = doc.as_object_mut() {
                    obj.insert("oci_to_sif".into(), mat);
                }
            }
        }
        Ok(doc)
    }

    fn materialize_logs(&self, record: &Record) -> Option<Value> {
        let settings = self
            .builds
            .as_ref()?
            .slurm
            .get(&record.definition.executor)?;
        let runtime = record.runtime.clone()?;
        let mut ssh = settings.connection().ok()?;
        let request = ml_exp_core::cloud::materialize::Request {
            operation: "logs".into(),
            executor: record.definition.executor.clone(),
            runtime,
        };
        request.validate().ok()?;
        ssh.budget.timeout = Duration::from_secs(15);
        let mut argv = ssh.argv();
        let at = argv.iter().position(|s| s == "slurm-helper")?;
        argv[at] = "image-materialize".into();
        argv.remove(at + 1);
        let environment = ssh.environment();
        let bytes = encode(&request).ok()?;
        let result = ml_exp_io::process::execute(ml_exp_io::process::Request {
            argv: &argv,
            cwd: &ssh.local_cwd,
            environment: ml_exp_io::process::Environment::Replace(&environment),
            stdin: ml_exp_io::process::Input::Bytes(&bytes),
            stdout: ml_exp_io::process::Capture::Memory { limit: 131072 },
            stderr: ml_exp_io::process::Capture::Memory { limit: 16384 },
            deadline: std::time::Instant::now() + ssh.budget.timeout,
            termination_grace: ssh.budget.termination_grace,
            drain_grace: ssh.budget.drain_grace,
            cancelled: &AtomicBool::new(false),
        })
        .ok()?;
        if result.exit_code != Some(0) || result.timed_out || !result.stdout.complete {
            return None;
        }
        let redacted =
            experiment_redact::redact_line(&String::from_utf8_lossy(&result.stdout.bytes));
        serde_json::from_str(&redacted).ok()
    }
}

impl crate::backends::slurm::service::RuntimeBuilder for Service {
    fn checkpoint_upload(
        &self,
        document: &Value,
    ) -> std::result::Result<
        ml_exp_core::slurm::staging::CheckpointSync,
        crate::backends::slurm::service::Error,
    > {
        use crate::backends::slurm::service::Error as E;
        self.objects
            .as_ref()
            .ok_or(E::CheckpointUnavailable)?
            .slurm_checkpoint_upload(document)
            .map_err(|_| E::CheckpointUnavailable)
    }
    fn verify_upload(
        &self,
        document: &Value,
        parts: &[u64],
    ) -> std::result::Result<bool, crate::backends::slurm::service::Error> {
        use crate::backends::slurm::service::Error as E;
        self.objects
            .as_ref()
            .ok_or(E::CheckpointUnavailable)?
            .verify_checkpoint_parts(document, parts)
            .map_err(|_| E::CheckpointUnavailable)
    }
    fn supports_archive_restore(&self) -> bool {
        self.has_artifacts()
    }

    fn archived_checkpoint(
        &self,
        project: &str,
        executor: &str,
        reference: &ml_exp_core::checkpoints::Reference,
    ) -> std::result::Result<
        (Value, ml_exp_core::checkpoints::archive::Receipt),
        crate::backends::slurm::service::Error,
    > {
        use crate::backends::slurm::service::Error as E;
        let (document,scope) = self.restore_reference_with_scope(project, executor, reference)
            .map_err(|e| match e.code.as_str() {
                "CROSS_EXECUTOR_CHECKPOINT_NOT_ARCHIVED" => E::Admission(ml_exp_core::first_submission::native::Error(
                    "cross-executor restore requires a verified OSS archive of the selected checkpoint")),
                _ => E::CheckpointConflict,
            })?;
        if scope.is_none() {
            return Err(E::CheckpointConflict);
        }
        let (context, _) = ml_exp_core::checkpoints::validate_document(
            &document,
            None,
            Some(&reference.checkpoint_id),
        )
        .map_err(|_| E::CheckpointConflict)?;
        crate::checkpoints::Store::open_existing(&self.settings.registry_root)
            .and_then(|store| store.archived(&context, &reference.checkpoint_id))
            .map_err(|_| E::CheckpointConflict)?
            .and_then(|(record, receipt)| {
                receipt.filter(|_| record == document).map(|r| (record, r))
            })
            .ok_or(E::CheckpointUnavailable)
    }

    fn checkpoint_urls(
        &self,
        document: &Value,
        receipt: &ml_exp_core::checkpoints::archive::Receipt,
    ) -> std::result::Result<Vec<String>, crate::backends::slurm::service::Error> {
        self.objects
            .as_ref()
            .ok_or(crate::backends::slurm::service::Error::CheckpointUnavailable)?
            .slurm_checkpoint_urls(document, receipt)
            .map_err(|_| crate::backends::slurm::service::Error::CheckpointUnavailable)
    }

    fn slurm_runtime(
        &self,
        project: &str,
        executor: &str,
        id: &str,
    ) -> std::result::Result<
        ml_exp_core::first_submission::native::Runtime,
        crate::backends::slurm::service::Error,
    > {
        self.materialized_runtime(project, executor, id)
            .map_err(why!(crate::backends::slurm::service::Error::Authority))
    }
    /// Only with a store of every release's worker, which a later Attempt may ask for.
    fn current_worker(&self) -> Option<String> {
        self.builds
            .as_ref()
            .filter(|settings| settings.worker_store.is_some())
            .map(|settings| settings.worker_sha256.clone())
    }
    fn worker_file(
        &self,
        sha256: &str,
    ) -> std::result::Result<(u64, std::fs::File), crate::backends::slurm::service::Error> {
        let content = self.stored_worker(sha256).map_err(why!(
            crate::backends::slurm::service::Error::WorkerUnavailable
        ))?;
        Ok((content.bytes, content.into_file()))
    }
}

impl Service {
    fn materialized_runtime(
        &self,
        project: &str,
        executor: &str,
        id: &str,
    ) -> cloud::Result<ml_exp_core::first_submission::native::Runtime> {
        let record = self.build_record(project, id)?;
        if record.definition.executor != executor {
            return Err(cloud::Error::evidence());
        }
        record.slurm_runtime.ok_or_else(cloud::Error::evidence)
    }
    pub fn materialize_runtime(
        &self,
        project: &str,
        id: &str,
        build: bool,
    ) -> cloud::Result<Value> {
        let record = self.build_record(project, id)?;
        if record.slurm_runtime.is_some() {
            return Ok(self.build_view(&record));
        }
        let settings = self
            .builds
            .as_ref()
            .and_then(|s| s.slurm.get(&record.definition.executor))
            .ok_or_else(cloud::Error::configuration)?;
        let mut ssh = settings.connection()?;
        let request = ml_exp_core::cloud::materialize::Request {
            operation: if build { "build" } else { "get" }.into(),
            executor: record.definition.executor.clone(),
            runtime: record.runtime.clone().ok_or_else(cloud::Error::evidence)?,
        };
        request
            .validate()
            .map_err(why!(cloud::Error::configuration()))?;
        if !build {
            ssh.budget.timeout = Duration::from_secs(90);
        }
        let mut argv = ssh.argv();
        let at = argv
            .iter()
            .position(|s| s == "slurm-helper")
            .ok_or_else(cloud::Error::configuration)?;
        argv[at] = "image-materialize".into();
        argv.remove(at + 1);
        let environment = ssh.environment();
        let bytes = encode(&request)?;
        let result = ml_exp_io::process::execute(ml_exp_io::process::Request {
            argv: &argv,
            cwd: &ssh.local_cwd,
            environment: ml_exp_io::process::Environment::Replace(&environment),
            stdin: ml_exp_io::process::Input::Bytes(&bytes),
            stdout: ml_exp_io::process::Capture::Memory { limit: 65536 },
            stderr: ml_exp_io::process::Capture::Memory { limit: 65536 },
            deadline: std::time::Instant::now() + ssh.budget.timeout,
            termination_grace: ssh.budget.termination_grace,
            drain_grace: ssh.budget.drain_grace,
            cancelled: &AtomicBool::new(false),
        })
        .map_err(io)?;
        if result.exit_code != Some(0)
            || result.timed_out
            || result.cancelled
            || result.failure.is_some()
            || !result.stdin_complete
            || !result.stdout.complete
            || result.stdout.truncated
        {
            let raw_stderr = String::from_utf8_lossy(&result.stderr.bytes);
            let redacted_stderr = experiment_redact::redact_line(raw_stderr.trim());
            let stderr_tail: String = if redacted_stderr.chars().count() > 400 {
                redacted_stderr
                    .chars()
                    .rev()
                    .take(400)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect()
            } else {
                redacted_stderr.clone()
            };
            if !build && redacted_stderr.contains("OCI_TO_SIF_IN_PROGRESS") {
                let _lock = self.lock("builds.materialize_runtime#in_progress")?;
                let mut current = self.build_record(project, id)?;
                if current.slurm_runtime.is_none() {
                    let existing_started = current
                        .diagnostic
                        .as_ref()
                        .and_then(|d| d.get("started_at"))
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .unwrap_or_else(now_rfc3339);
                    current.diagnostic = Some(json!({
                        "code": "OCI_TO_SIF_EXECUTING",
                        "phase": "OCI_TO_SIF",
                        "started_at": existing_started,
                        "retry_safe": false,
                        "scheduler_submitted": false,
                    }));
                    self.slots
                        .replace_regular(OsStr::new(&name(id)?), &encode(&current)?)
                        .map_err(io)?;
                    let mut view = self.build_view(&current);
                    view["status"] = json!("EXECUTING");
                    return Ok(view);
                }
                return Ok(self.build_view(&current));
            }
            let _lock = self.lock("builds.materialize_runtime#1")?;
            let mut current = self.build_record(project, id)?;
            if current.slurm_runtime.is_none() {
                let mut diag = json!({
                    "code": "OCI_TO_SIF_UNCONFIRMED",
                    "phase": "OCI_TO_SIF",
                    "scheduler_submitted": false,
                    "process": result.diagnostic(),
                });
                if !stderr_tail.is_empty() {
                    diag["stderr"] = json!(stderr_tail);
                }
                current.diagnostic = Some(diag);
                self.slots
                    .replace_regular(OsStr::new(&name(id)?), &encode(&current)?)
                    .map_err(io)?;
            }
            return Err(cloud::Error {
                code: "OCI_TO_SIF_UNCONFIRMED".into(),
                http_status: Some(503),
                uncertain: false,
            });
        }
        let value = Value::Object(
            ml_exp_core::json::mapping(&result.stdout.bytes)
                .map_err(why!(cloud::Error::evidence()))?,
        );
        let runtime: ml_exp_core::first_submission::native::Runtime =
            serde_json::from_value(value["runtime"].clone())
                .map_err(why!(cloud::Error::evidence()))?;
        let expected = record.runtime.as_ref().ok_or_else(cloud::Error::evidence)?;
        if runtime.runtime_id != id
            || runtime.source_id != expected.source_id
            || runtime.oci_image != expected.image
            || runtime.image_id
                != expected
                    .image
                    .rsplit_once('@')
                    .ok_or_else(cloud::Error::evidence)?
                    .1
            || !helper::valid_digest(&runtime.sif_sha256)
            || !ml_exp_core::slurm::absolute_path(&runtime.sif_path)
            || runtime.worker.program != expected.worker_path
        {
            return Err(cloud::Error::evidence());
        }
        let _lock = self.lock("builds.materialize_runtime#2")?;
        let mut current = self.build_record(project, id)?;
        if current
            .slurm_runtime
            .as_ref()
            .is_some_and(|r| *r != runtime)
        {
            return Err(cloud::Error::evidence());
        }
        current.slurm_runtime = Some(runtime);
        current.diagnostic = None;
        self.slots
            .replace_regular(OsStr::new(&name(id)?), &encode(&current)?)
            .map_err(io)?;
        Ok(self.build_view(&current))
    }
}

fn now_rfc3339() -> String {
    time::OffsetDateTime::now_utc()
        .format(&time::format_description::well_known::Rfc3339)
        .unwrap_or_default()
}
