//! Build, materialize and reconcile a Runtime.
use super::*;

impl Service {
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

    pub(super) fn materialize_logs(&self, record: &Record) -> Option<Value> {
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
