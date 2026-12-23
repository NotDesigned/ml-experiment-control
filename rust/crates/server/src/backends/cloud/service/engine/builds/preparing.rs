//! Prepare or reuse a Runtime.
use super::*;

impl Service {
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

    pub(super) fn reuse_or_view(&self, record: &Record) -> cloud::Result<Value> {
        Ok(self
            .reuse_image(record)?
            .unwrap_or_else(|| self.build_view(record)))
    }

    /// Only local projects with identical sealed inputs can share PAI images.
    /// Perform registry I/O outside the lock, then recheck both records under it.
    pub(super) fn reuse_image(&self, target: &Record) -> cloud::Result<Option<Value>> {
        let executor = &target.definition.executor;
        if !self.enabled
            || target.started
            || target.runtime.is_some()
            || !bootstraps(target)
            || self.bootstrap_identity(executor) != Some(BOOTSTRAP)
            || self
                .try_backend(executor)
                .is_none_or(|b| b.adapter.profile.try_pai().is_none())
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

    pub(in super::super) fn runtime_recorded(&self, id: &str) -> cloud::Result<bool> {
        self.slots.entry_exists(OsStr::new(&name(id)?)).map_err(io)
    }

    /// What `build_view` shows of a Runtime whose record does not exist yet.
    pub(in super::super) fn unrecorded_runtime(project: &str, id: &str) -> Value {
        json!({"project":project,"runtime_id":id,"status":"PREPARED","retry_safe":true,
            "scheduler_submitted":false,"confirmation":format!("BUILD {id}")})
    }

    pub fn runtime_status(&self, project: &str, id: &str) -> cloud::Result<Value> {
        Ok(self.build_view(&self.build_record(project, id)?))
    }

    pub(super) fn builder_call(
        &self,
        record: &Record,
        operation: &str,
    ) -> cloud::Result<(u16, Value)> {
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

    pub(super) fn accept_build(
        &self,
        record: &mut Record,
        status: u16,
        result: Value,
    ) -> cloud::Result<()> {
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
}
