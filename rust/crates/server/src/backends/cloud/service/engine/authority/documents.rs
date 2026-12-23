//! Compile the documents of an execution.
use super::*;

impl Service {
    pub(in super::super) fn documents(
        &self,
        project: &str,
        request: &run::Create,
        route: &Value,
        now: &str,
    ) -> cloud::Result<creation::Documents> {
        let backend = self.backend(&request.executor)?;
        let mut runtime = self.runtime(project, &request.executor, &request.runtime_id)?;
        self.refuse_frozen_profile(project, &request.run_id)?;
        let root = self.authority(project, &request.run_id)?;
        let existing = if root.entry_exists(OsStr::new(&request.run_id)).map_err(io)? {
            Some(read(
                &root.child(OsStr::new(&request.run_id), false).map_err(io)?,
                "manifest.json",
            )?)
        } else {
            None
        };
        if let Some(saved_run) = &existing {
            bind_frozen_prebuilt_runtime(&mut runtime, saved_run);
        }
        let profile = &backend.adapter.profile;
        let source_id = if runtime.prebuilt {
            request
                .code_source_id
                .as_deref()
                .ok_or_else(cloud::Error::configuration)?
        } else {
            runtime.source_id.as_str()
        };
        let source = self
            .sources
            .read(project, source_id)
            .map_err(why!(cloud::Error::evidence()))?;
        if let Some(code) = &request.code_source_id {
            self.check_code(project, code)?;
        }
        let target = backend.definition.target()?;
        let data_root = backend.definition.data_root()?;
        let datasets = request
            .data
            .iter()
            .map(|input| {
                if let Some(receipt) = backend
                    .definition
                    .datasets
                    .iter()
                    .find(|r| r.project == project && r.asset_id == input.asset_id)
                {
                    return Ok(receipt.clone());
                }
                if let Some(receipt) = self
                    .data_saved(project, &request.executor, &input.asset_id)?
                    .and_then(|saved| saved.state.ready)
                {
                    return Ok(receipt);
                }
                self.undelivered_receipt(&backend, project, &request.executor, &input.asset_id)
            })
            .collect::<cloud::Result<Vec<_>>>()?;
        let (checkpoint, checkpoint_source_scope) = if let Some(reference) = &request.resume_from {
            if let Some(saved_manifest) = &existing {
                let value = saved_manifest["native_checkpoint"].clone();
                if value.is_null() {
                    return Err(cloud::Error::evidence());
                }
                let cross_scope = if saved_manifest["native_cloud"]["checkpoint_archive"] == true {
                    match self.saved_attempt(project, &reference.run_id, &reference.attempt_id)? {
                        Some(prepared) if prepared.execution.backend_id != request.executor => {
                            let ctx = self.checkpoint_context(&prepared)?;
                            Some((ctx.storage_scope, ctx.state_root))
                        }
                        Some(_) => None,
                        None => ml_exp_core::checkpoints::validate_document(
                            &value,
                            None,
                            Some(&reference.checkpoint_id),
                        )
                        .ok()
                        .and_then(|(ctx, _)| {
                            (ctx.storage_scope != target.storage_scope)
                                .then_some((ctx.storage_scope, ctx.state_root))
                        }),
                    }
                } else {
                    None
                };
                (Some(value), cross_scope)
            } else {
                let (doc, scope) =
                    self.restore_reference_with_scope(project, &request.executor, reference)?;
                (Some(doc), scope)
            }
        } else {
            (None, None)
        };
        if existing.is_none() {
            self.check_state_sources(project, request)?;
        }
        let mut documents = run::documents(
            project,
            request,
            &runtime,
            run::Authority {
                project_sha256: &self.project_hash(project)?,
                source_receipt_sha256: &canonical::protocol_identity(&source)
                    .map_err(why!(cloud::Error::evidence()))?,
                profile_sha256: &profile.digest()?,
                tracking_route: route,
                target: &target,
                run_root: &backend.definition.run_root,
                data_root: &data_root,
                datasets: &datasets,
                checkpoint: checkpoint.as_ref(),
                checkpoint_source_scope: checkpoint_source_scope
                    .as_ref()
                    .map(|(s, r)| (s.as_str(), r.as_str())),
            },
            now,
        )
        .map_err(planning_error)?;
        let storage = backend.definition.storage_layout()?;
        // PAI prepares data inside the job. Only the retired SenseCore backend ran it in a
        // separate job before, but every Run keeps the field it was authored with.
        if request.data_preparation.is_some() {
            documents.run["native_cloud"]["data_preparation_before_job"] = json!(false);
            documents.attempt["native_cloud"]["data_preparation_before_job"] = json!(false);
        }
        // Authorship freezes this provisioning plan. A missing or conflicting plan
        // in an existing Run is evidence of a problem and is never repaired.
        if existing
            .as_ref()
            .is_some_and(|run| run["native_cloud"].get("storage") != Some(&json!(storage)))
        {
            return Err(cloud::Error::evidence());
        }
        documents.run["native_cloud"]["storage"] = json!(storage);
        documents.attempt["native_cloud"]["storage"] = json!(storage);
        // A Run keeps the worker it was created with, through every upgrade and retry. One
        // created without any, on an image that cannot bootstrap, stays without.
        let is_agent = backend.adapter.profile.is_agent();
        let worker = match &existing {
            Some(run) => run["native_cloud"].get("worker_sha256").cloned(),
            None if is_agent => Some(Value::from(
                self.builds
                    .as_ref()
                    .map(|b| b.worker_sha256.clone())
                    .unwrap_or_else(|| runtime.worker_sha256.clone()),
            )),
            None => self
                .worker_for_new_run(project, &request.runtime_id)?
                .map(Value::from),
        };
        // A new Run copies its checkpoints to the object store only with a worker that
        // declares it can, frozen with it, and an object store to copy to. Every later
        // Attempt keeps what the Run was created with.
        let archive = match &existing {
            Some(run) => run["native_cloud"].get("checkpoint_archive").cloned(),
            None if request.checkpoint_archive
                == Some(
                    ml_exp_core::first_submission::native::creation::CheckpointArchiveMode::Off,
                ) =>
            {
                None
            }
            None if is_agent && self.has_artifacts() => Some(json!(true)),
            None => match worker.as_ref().and_then(Value::as_str) {
                Some(worker) if self.has_artifacts() && self.worker_can_archive(worker)? => {
                    Some(json!(true))
                }
                _ => None,
            },
        };
        if request.periodic_eval.is_some() && archive.as_ref() != Some(&Value::Bool(true)) {
            return Err(cloud::Error {
                code: "PERIODIC_EVAL_REQUIRES_CHECKPOINT_ARCHIVE".into(),
                http_status: Some(422),
                uncertain: false,
            });
        }
        // A Run that reads a generation in place must not read one whose Attempt's
        // state/ the platform purges once copied, nor one from a different executor
        // whose local filesystem is unreachable; it must copy via OSS archive as well.
        if let Some(reference) = &request.resume_from {
            let source_archived = self.checkpoint_source_archives(project, reference)?;
            // A Slurm source has no cloud slot and can only be read via OSS.
            let cross_executor = checkpoint_source_scope.is_some();
            if super::super::state_purge::resume_refused(
                existing.is_none(),
                archive.is_some(),
                source_archived || cross_executor,
            ) {
                return Err(cloud::Error {
                    code: "RESUME_FROM_ARCHIVED_CHECKPOINT_NEEDS_ARCHIVE".into(),
                    http_status: Some(409),
                    uncertain: false,
                });
            }
        }
        if let Some(worker) = worker {
            let project_cache = match &existing {
                Some(run) => run["native_cloud"].get("project_cache").cloned(),
                None => Some(json!(true)),
            };
            documents.run["native_cloud"]["worker_sha256"] = worker.clone();
            documents.attempt["native_cloud"]["worker_sha256"] = worker;
            if let Some(pc) = project_cache {
                documents.run["native_cloud"]["project_cache"] = pc.clone();
                documents.attempt["native_cloud"]["project_cache"] = pc;
            }
        }
        if let Some(archive) = archive {
            documents.run["native_cloud"]["checkpoint_archive"] = archive.clone();
            documents.attempt["native_cloud"]["checkpoint_archive"] = archive;
        }
        if !request.shared_data.is_empty() {
            let resolved_shared: BTreeMap<String, String> = if let Some(saved_shared) = existing
                .as_ref()
                .and_then(|run| run["native_cloud"].get("shared_datasets"))
            {
                let map: BTreeMap<String, String> = serde_json::from_value(saved_shared.clone())
                    .map_err(why!(cloud::Error::evidence()))?;
                if map.len() != request.shared_data.len()
                    || request.shared_data.iter().any(|k| !map.contains_key(k))
                {
                    return Err(cloud::Error::evidence());
                }
                map
            } else {
                let available = self.merged_shared_datasets(&request.executor);
                let mut map = BTreeMap::new();
                for wanted in &request.shared_data {
                    let found = available
                        .iter()
                        .find(|d| d.name == *wanted)
                        .ok_or_else(|| cloud::Error {
                            code: "SHARED_DATASET_NOT_FOUND".into(),
                            http_status: Some(409),
                            uncertain: false,
                        })?;
                    let clean_path = ml_exp_core::datasets::normalize_shared_path(&found.path)
                        .map_err(|_| cloud::Error::configuration())?;
                    map.insert(wanted.clone(), clean_path);
                }
                map
            };
            documents.run["native_cloud"]["shared_datasets"] = json!(resolved_shared);
            documents.attempt["native_cloud"]["shared_datasets"] = json!(resolved_shared);
        }
        let consumer_ref = format!("{project}/{}", request.run_id);
        for m in &request.mount_runs {
            let src_proj = m.project.as_deref().unwrap_or(project);
            self.pin_mounted_source(src_proj, &m.run_id, &m.attempt_id, &consumer_ref)?;
        }
        if let Some(src) = &request.resume_state_from {
            let src_proj = src.project.as_deref().unwrap_or(project);
            self.pin_mounted_source(src_proj, &src.run_id, &src.attempt_id, &consumer_ref)?;
        }
        Ok(documents)
    }

    /// Whether this stored worker build declares that it copies checkpoints.
    pub(super) fn worker_can_archive(&self, worker: &str) -> cloud::Result<bool> {
        let mut bytes = Vec::new();
        self.stored_worker(worker)?
            .each_chunk(|chunk| {
                bytes.extend_from_slice(&chunk);
                Ok(())
            })
            .map_err(io)?;
        Ok(ml_exp_core::checkpoints::archive::declares_capability(
            &bytes,
        ))
    }

    /// Whether the Attempt a reference names belongs to a Run that copies checkpoints.
    pub(super) fn checkpoint_source_archives(
        &self,
        project: &str,
        reference: &ml_exp_core::checkpoints::Reference,
    ) -> cloud::Result<bool> {
        Ok(self
            .saved_attempt(project, &reference.run_id, &reference.attempt_id)?
            .map(|prepared| prepared.execution.package())
            .transpose()
            .map_err(why!(cloud::Error::evidence()))?
            .is_some_and(|package| package.checkpoint_archive))
    }

    pub(in super::super) fn current_execution(
        &self,
        project: &str,
        run_id: &str,
        attempt_id: &str,
        token: &str,
    ) -> cloud::Result<Execution> {
        self.current_execution_inner(project, run_id, attempt_id, token, true)
    }
}
