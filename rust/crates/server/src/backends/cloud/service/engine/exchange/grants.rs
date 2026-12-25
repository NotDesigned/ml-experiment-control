//! What an authenticated worker may read.
use super::*;

fn same(expected: &str, token: &str) -> bool {
    bool::from(expected.as_bytes().ct_eq(token.as_bytes()))
}

impl Service {
    /// Whether this token was issued to the worker of this Attempt, or with `output` to the
    /// diagnostic command that sends its output there. This decides only who may send a body.
    /// The operation that receives it checks the token and everything else again.
    pub fn holds_worker_token(
        &self,
        (project, run, attempt): (&str, &str, &str),
        output: bool,
        token: &str,
    ) -> cloud::Result<bool> {
        let named = ml_exp_core::identity::validate_id(project).is_ok()
            && ml_exp_core::identity::validate_id(run).is_ok()
            && ml_exp_core::identity::validate_attempt(attempt).is_ok();
        let Some(exchange) = self.exchange.as_ref().filter(|_| named) else {
            return Ok(false);
        };
        let expected = if output {
            let Some(exec_id) = run.strip_prefix("exec-") else {
                return Ok(false);
            };
            exchange.exec_output_channel(&self.workspace, project, exec_id)?
        } else {
            let Some(prepared) = self.saved_attempt(project, run, attempt)? else {
                return Ok(false);
            };
            exchange.channel(&self.workspace, &prepared.execution)?
        };
        Ok(same(&expected.token, token))
    }

    /// The same for the jobs that move one dataset. Each operation has a token of its own.
    pub fn holds_dataset_token(
        &self,
        (project, executor, asset): (&str, &str, &str),
        operation: &str,
        token: &str,
    ) -> cloud::Result<bool> {
        let Some(exchange) = &self.exchange else {
            return Ok(false);
        };
        let access = match operation {
            "ready" => "ready",
            other if other.starts_with("oss-") => "oss-import.v2",
            _ => "download",
        };
        let channel =
            exchange.dataset_channel(&self.workspace, project, executor, asset, access)?;
        Ok(same(&channel.token, token))
    }

    /// Exactly the Attempt this token was issued for, while its Run exists.
    pub(in super::super) fn worker_attempt(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        token: &str,
    ) -> cloud::Result<Prepared> {
        let denied = || cloud::Error {
            code: "WORKER_AUTH_REQUIRED".into(),
            http_status: Some(401),
            uncertain: false,
        };
        let prepared = self
            .saved_attempt(project, run, attempt)?
            .ok_or_else(denied)?;
        let expected = self
            .exchange
            .as_ref()
            .ok_or_else(denied)?
            .channel(&self.workspace, &prepared.execution)?;
        if !bool::from(expected.token.as_bytes().ct_eq(token.as_bytes())) {
            return Err(denied());
        }
        self.require_live(project, run)?;
        Ok(prepared)
    }

    /// The frozen package of that Attempt.
    pub(in super::super) fn worker_authorized(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        token: &str,
    ) -> cloud::Result<ml_exp_core::cloud::launch::Package> {
        self.worker_attempt(project, run, attempt, token)?
            .execution
            .package()
            .map_err(why!(cloud::Error::evidence()))
    }

    pub fn worker_package(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        token: &str,
    ) -> cloud::Result<Value> {
        let package = self.worker_authorized(project, run, attempt, token)?;
        serde_json::to_value(package).map_err(why!(cloud::Error::evidence()))
    }

    /// Only the source frozen in this Attempt's package. A request names no source,
    /// so holding a token cannot reach any other code in the Project.
    pub(super) fn worker_code_source(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        token: &str,
    ) -> cloud::Result<String> {
        // A Run may be named like an exec job, which is never a Run.
        let exec = run
            .strip_prefix("exec-")
            .filter(|_| attempt == "attempt-001")
            .and_then(|exec_id| {
                self.agent_broker
                    .exec_code_source(exec_id)
                    .or_else(|| self.saved_exec_code_source(exec_id))
                    .map(|source_id| (exec_id, source_id))
            });
        if let Some((exec_id, source_id)) = exec {
            let denied = || cloud::Error {
                code: "WORKER_AUTH_DENIED".into(),
                http_status: Some(403),
                uncertain: false,
            };
            let expected = self
                .exchange
                .as_ref()
                .ok_or_else(denied)?
                .exec_code_channel(&self.workspace, project, exec_id, &source_id)?;
            if !bool::from(expected.token.as_bytes().ct_eq(token.as_bytes())) {
                return Err(denied());
            }
            return Ok(source_id);
        }
        self.worker_authorized(project, run, attempt, token)?
            .code_source_id
            .ok_or_else(missing)
    }

    pub fn worker_code(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        token: &str,
    ) -> cloud::Result<Value> {
        let source = self.worker_code_source(project, run, attempt, token)?;
        let manifest = self
            .sources
            .code_manifest(project, &source)
            .map_err(why!(cloud::Error::evidence()))?;
        serde_json::to_value(manifest).map_err(why!(cloud::Error::evidence()))
    }

    /// Proof that this token may read this Attempt's code, before a transfer is begun.
    pub fn worker_code_grant(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        token: &str,
    ) -> cloud::Result<CodeGrant> {
        Ok(CodeGrant {
            project: project.to_owned(),
            source: self.worker_code_source(project, run, attempt, token)?,
        })
    }

    pub fn worker_code_content(&self, grant: &CodeGrant) -> cloud::Result<sources::CodeContent> {
        self.sources
            .code_content(&grant.project, &grant.source)
            .map_err(why!(cloud::Error::evidence()))
    }

    /// Proof that this token may read this Attempt's worker, before a transfer is begun.
    /// A request names no worker, so a token reaches only the one its Attempt froze.
    pub fn worker_binary_grant(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        token: &str,
    ) -> cloud::Result<WorkerGrant> {
        Ok(WorkerGrant {
            worker: self
                .worker_authorized(project, run, attempt, token)?
                .worker_sha256,
        })
    }

    /// Proof that this token may read the server's current worker for storage maintenance.
    /// Uses the same Attempt capability token, but resolves to `builds.worker_sha256` so
    /// quota-recovery fixes apply even to Attempts launched from older base images.
    pub fn maintenance_worker_binary_grant(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        token: &str,
    ) -> cloud::Result<WorkerGrant> {
        let package = self.worker_authorized(project, run, attempt, token)?;
        let worker = self
            .builds
            .as_ref()
            .map(|b| b.worker_sha256.clone())
            .unwrap_or(package.worker_sha256);
        Ok(WorkerGrant { worker })
    }

    /// From the configured store only, with a name that is a validated hash, and refused
    /// unless the file really has that hash.
    pub fn worker_binary(&self, grant: &WorkerGrant) -> cloud::Result<WorkerContent> {
        self.stored_worker(&grant.worker)
    }

    pub(in super::super) fn stored_worker(&self, worker: &str) -> cloud::Result<WorkerContent> {
        use sha2::Digest;
        use std::io::{Read, Seek};
        let unavailable = super::super::builds::worker_unavailable;
        let store = self
            .builds
            .as_ref()
            .and_then(|settings| settings.worker_store.as_ref())
            .ok_or_else(unavailable)?;
        if !helper::valid_digest(worker) {
            return Err(unavailable());
        }
        let name = worker.strip_prefix("sha256:").ok_or_else(unavailable)?;
        let mut file = Directory::open(store, false)
            .and_then(|directory| directory.open_regular_read(OsStr::new(name)))
            .map_err(why!(unavailable()))?;
        let bytes = file.metadata().map_err(why!(unavailable()))?.len();
        if bytes > ml_exp_core::cloud::launch::MAX_WORKER_BYTES {
            return Err(unavailable());
        }
        let mut hasher = Sha256::new();
        let mut buffer = vec![0; 256 * 1024];
        loop {
            let count = file.read(&mut buffer).map_err(why!(unavailable()))?;
            if count == 0 {
                break;
            }
            hasher.update(&buffer[..count]);
        }
        if format!("{:x}", hasher.finalize()) != name {
            crate::why::record(file!(), line!(), &"a stored worker differs from its name");
            return Err(unavailable());
        }
        file.rewind().map_err(why!(unavailable()))?;
        Ok(WorkerContent { bytes, file })
    }

    pub fn has_exchange(&self) -> bool {
        self.exchange.is_some()
    }

    pub(super) fn exchange_name(prepared: &Prepared) -> cloud::Result<String> {
        Ok(format!(
            "{}.exchange.json",
            Self::attempt_slot(
                &prepared.execution.job.project,
                &prepared.execution.job.run_id,
                &prepared.execution.job.attempt_id
            )?
        ))
    }

    pub(in super::super) fn exchange_saved(
        &self,
        prepared: &Prepared,
    ) -> cloud::Result<Option<Saved>> {
        let name = Self::exchange_name(prepared)?;
        if !self.slots.entry_exists(OsStr::new(&name)).map_err(io)? {
            return Ok(None);
        }
        let bytes = self.slots.read_whole(OsStr::new(&name)).map_err(io)?;
        let saved: Saved = serde_json::from_value(Value::Object(
            ml_exp_core::json::own_mapping(&bytes).map_err(why!(cloud::Error::evidence()))?,
        ))
        .map_err(why!(cloud::Error::evidence()))?;
        if saved.sequence == 0
            || saved.package_sha256
                != helper::sha256_bytes(&encode(
                    &prepared
                        .execution
                        .package()
                        .map_err(why!(cloud::Error::evidence()))?,
                )?)
            || !helper::valid_digest(&saved.packet_sha256)
            || saved.complete != saved.importer.is_none()
        {
            return Err(cloud::Error::evidence());
        }
        Ok(Some(saved))
    }

    pub(in super::super) fn checkpoint_context(
        &self,
        prepared: &Prepared,
    ) -> cloud::Result<ml_exp_core::checkpoints::Context> {
        let execution = &prepared.execution;
        let package = execution
            .package()
            .map_err(why!(cloud::Error::evidence()))?;
        package
            .checkpoint_context
            .ok_or_else(cloud::Error::evidence)
    }

    pub(in super::super) fn exchange_records(
        &self,
        prepared: &Prepared,
    ) -> cloud::Result<crate::records::Store> {
        let store = crate::records::Store::open(&self.settings.registry_root, &self.workspace)
            .map_err(why!(cloud::Error::evidence()))?;
        let b = &prepared.execution.binding;
        let root = self
            .authority(&b.project, &b.run_id)?
            .child(OsStr::new(&b.run_id), false)
            .map_err(io)?;
        let manifest = read(&root, "manifest.json")?;
        let binding = ml_exp_core::records::native_binding(&manifest, &b.run_sha256)
            .map_err(why!(cloud::Error::evidence()))?;
        let guard = store
            .guard(&b.project, &b.run_id)
            .map_err(why!(cloud::Error::evidence()))?;
        // bind checks equality of an existing route/config; ingress cannot reroute it.
        store
            .bind(&guard, &binding["route"], &binding["config"])
            .map_err(why!(cloud::Error::evidence()))?;
        drop(guard);
        Ok(store)
    }
}
