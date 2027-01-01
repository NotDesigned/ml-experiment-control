//! Publish a new Run once.
use super::*;

impl Service {
    pub(super) fn publish_run(
        &self,
        project: &str,
        mut request: Request,
        now: &str,
        parent: Option<&Binding>,
    ) -> Result<Value> {
        // A short dependency scan can finish before the client's first one-second
        // backoff. Wait only for admission, before taking any Run or service lock.
        let _admission = self.authorship_wait(ml_exp_io::directory::Wait::Until {
            deadline: std::time::Instant::now()
                + self.lock_wait.min(std::time::Duration::from_millis(500)),
            cancelled: None,
        })?;
        request.validate(project)?;
        // The Run freezes the reference with its Attempt, whether or not it was given.
        self.resolve_checkpoint_owner(project, &mut request)?;
        let root = self.creation_root(project)?;
        let _guard = self
            .fence
            .existing_observation_guard(project, &request.run_id)
            .map_err(why!(Error::Authority))?;
        let _lock = self.lock()?;
        // A concurrent retry must not change the source Attempt during publication.
        if let Some(binding) = parent {
            if self.facts(project, &binding.run_id)?.binding != *binding {
                return Err(Error::Conflict);
            }
        }
        self.validate_workspace(project, &request.run_id)?;
        let project_document = self
            .evidence
            .project(project, None)
            .map_err(why!(Error::Authority))?;
        let backend = self
            .backends
            .get(&request.executor)
            .ok_or(Error::Authority)?;
        if request.checkpoint_glob.is_some() {
            if !self.supports_scanning(backend) {
                return Err(Error::Admission(native::Error(
                    "checkpoint_glob requires enabled Slurm polling and a managed delivery worker",
                )));
            }
            if request.checkpoint_archive.unwrap_or_default()
                != native::creation::CheckpointArchiveMode::Off
                && !self.supports_archive_restore(backend)
            {
                return Err(Error::Admission(native::Error(
                    "Slurm checkpoint archiving requires object storage or explicit checkpoint_archive=off",
                )));
            }
        }
        if !backend.profile.kind.is_baremetal()
            && !backend.profile.launcher.is_apptainer()
            && !request.shared_data.is_empty()
        {
            return Err(Error::Admission(native::Error(
                "ht-run cannot enforce read-only shared_data mounts; choose another executor",
            )));
        }
        let runtime = self.runtime(project, &request.executor, &request.runtime_id)?;
        if request.data_preparation.is_some() && !backend.script_preparation {
            return Err(Error::Configuration);
        }
        let source_id = if runtime.prebuilt {
            request
                .code_source_id
                .as_deref()
                .ok_or(Error::Admission(native::Error(
                    "prebuilt runtime requires code_source_id",
                )))?
        } else {
            runtime.source_id.as_str()
        };
        let source = self
            .sources
            .read(project, source_id)
            .map_err(why!(Error::Authority))?;
        let source_sha = canonical::protocol_identity(&source).map_err(why!(Error::Authority))?;
        let backend_sha = backend.fingerprint()?;
        let (checkpoint, archive) = if let Some(reference) = &request.resume_from {
            let src = self.resolve(project, &reference.run_id)?;
            let snapshot = self
                .evidence
                .snapshot_metadata(&src)
                .map_err(why!(Error::Authority))?;
            if ml_exp_core::records::RunKind::of(&snapshot.run.metadata)
                == ml_exp_core::records::RunKind::Cloud
            {
                if !self.supports_archive_restore(backend) {
                    return Err(Error::Admission(native::Error(
                        "Slurm checkpoint restore requires OSS and a configured delivery worker",
                    )));
                }
                let (doc, receipt) = self
                    .runtime_builder
                    .as_ref()
                    .ok_or(Error::Configuration)?
                    .archived_checkpoint(project, &request.executor, reference)?;
                (Some(doc), Some(receipt))
            } else {
                let document = self.checkpoints(
                    project,
                    &reference.run_id,
                    &reference.attempt_id,
                    Some(&reference.checkpoint_id),
                )?;
                let archive = if self.supports_archive_restore(backend) {
                    self.slurm_archive(&document)?
                } else {
                    None
                };
                (Some(document), archive)
            }
        } else {
            (None, None)
        };
        let discovery = self
            .evidence
            .discover(project)
            .map_err(why!(Error::Authority))?;
        let existing = discovery
            .runs
            .iter()
            .find(|run| run.reference.run_id == request.run_id)
            .map(|existing| {
                if existing.reference.root_index != 0
                    || existing.reference.relative_components != [request.run_id.clone()]
                {
                    return Err(Error::Conflict);
                }
                let published = root
                    .child(OsStr::new(&request.run_id), false)
                    .map_err(why!(Error::Authority))?;
                let manifest = read_json(&published, "manifest.json")?;
                Ok((published, manifest))
            })
            .transpose()?;
        // The upload of the source checkpoint may have ended since the Run was created.
        let archive = match &existing {
            Some((_, manifest)) => manifest
                .get(ml_exp_core::slurm::staging::ARCHIVE)
                .cloned()
                .map(serde_json::from_value)
                .transpose()
                .map_err(why!(Error::Authority))?,
            None => archive,
        };
        // A repeat keeps what the Run froze, even after an upgrade changed the worker.
        let (route, offer, project_cache, retention) = if let Some((_, manifest)) = &existing {
            let frozen = ml_exp_core::slurm::delivery::Frozen::from_document(manifest)
                .map_err(why!(Error::Authority))?;
            (
                manifest.get("tracking_route").cloned(),
                frozen.map(|frozen| {
                    (
                        ml_exp_core::slurm::delivery::Settings { root: frozen.root },
                        frozen.worker_sha256,
                    )
                }),
                manifest["native_creation"].get("project_cache").cloned(),
                manifest["native_creation"].get("state_retention").cloned(),
            )
        } else {
            self.check_state_sources(project, &request)?;
            let resolved = crate::records::resolve_tracking_route(
                &self.settings.registry_root,
                &self.tracking,
                project,
                request.wandb.as_ref(),
                request.mlflow.as_ref(),
                |parent_run| {
                    root.entry_exists(OsStr::new(parent_run))
                        .ok()
                        .filter(|&found| found)
                        .and_then(|_| root.child(OsStr::new(parent_run), false).ok())
                        .and_then(|dir| read_json(&dir, "manifest.json").ok())
                },
            )
            .map_err(why!(Error::Authority))?
            .ok_or(Error::Admission(native::Error(
                "wandb resume_from target run has no enabled W&B tracking route",
            )))?;
            (
                Some(resolved),
                self.delivery_offer(backend),
                Some(json!(true)),
                super::super::retention::policy(&request),
            )
        };
        if let Some(code) = &request.code_source_id {
            // Over 64 MiB or 20,000 entries, it stays in the image, as on a cloud executor.
            self.sources.check_code(project, code).map_err(|error| {
                if error.code == "CODE_SOURCE_TOO_LARGE" {
                    Error::Admission(native::Error(
                        "the code source is over 64 MiB or 20,000 entries; keep it in the image",
                    ))
                } else {
                    crate::why::record(file!(), line!(), &error.code);
                    Error::Authority
                }
            })?;
        }
        let mut documents = creation::plan_with_archive(
            project,
            &request,
            &backend.profile,
            &runtime,
            creation::Authority {
                project_sha256: &project_document.raw_sha256,
                source_receipt_sha256: &source_sha,
                backend_config_sha256: &backend_sha,
                checkpoint: checkpoint.as_ref(),
                datasets: &request
                    .data
                    .iter()
                    .map(|input| {
                        self.dataset_state(project, &request.executor, &input.asset_id)?
                            .ready
                            .ok_or(Error::DatasetUnavailable)
                    })
                    .collect::<Result<Vec<_>>>()?,
                tracking_route: route.as_ref(),
                delivery: offer.as_ref().map(|(settings, worker)| creation::Delivery {
                    settings,
                    worker_sha256: worker,
                }),
            },
            now,
            archive.as_ref(),
        )?;
        if let Some(policy) = retention {
            documents.run["native_creation"]["state_retention"] = policy.clone();
            documents.attempt["native_creation"]["state_retention"] = policy;
        }
        if let Some(pc) = project_cache {
            documents.run["native_creation"]["project_cache"] = pc.clone();
            documents.attempt["native_creation"]["project_cache"] = pc;
        }
        if !request.shared_data.is_empty() {
            let resolved_shared: BTreeMap<String, String> = if let Some((_, manifest)) = &existing {
                let map: BTreeMap<String, String> =
                    serde_json::from_value(manifest["native_creation"]["shared_datasets"].clone())
                        .map_err(why!(Error::Authority))?;
                if map.len() != request.shared_data.len()
                    || request.shared_data.iter().any(|k| !map.contains_key(k))
                {
                    return Err(Error::Conflict);
                }
                map
            } else {
                let available =
                    self.merged_shared_datasets(&request.executor, &backend.shared_datasets);
                let mut map = BTreeMap::new();
                for wanted in &request.shared_data {
                    let found = available
                        .iter()
                        .find(|d| d.name == *wanted)
                        .ok_or(Error::DatasetUnavailable)?;
                    let clean_path = ml_exp_core::datasets::normalize_shared_path(&found.path)
                        .map_err(|_| Error::Configuration)?;
                    map.insert(wanted.clone(), clean_path);
                }
                map
            };
            documents.run["native_creation"]["shared_datasets"] = json!(resolved_shared);
            documents.attempt["native_creation"]["shared_datasets"] = json!(resolved_shared);
        }
        if let Some((published, _)) = existing {
            return creation_receipt(project, &request, &published, &documents, true);
        }
        if root
            .entry_exists(OsStr::new(&request.run_id))
            .map_err(why!(Error::Authority))?
        {
            return Err(Error::Conflict);
        }
        // The staging parent is outside discovery. The no-replace directory
        // rename publishes all manifests and states together or none of them.
        let mut random = [0u8; 16];
        getrandom::fill(&mut random).map_err(why!(Error::Configuration))?;
        let stage = self
            .slots
            .create_new_child(OsStr::new(&format!(
                "run-{:032x}",
                u128::from_be_bytes(random)
            )))
            .map_err(why!(Error::Uncertain))?;
        let result = (|| {
            publish_json(&stage, "manifest.json", &documents.run)?;
            publish_json(&stage, "request.json", &documents.request)?;
            publish_json(&stage, "status.json", &documents.status)?;
            let attempts = stage
                .create_new_child(OsStr::new("attempts"))
                .map_err(why!(Error::Uncertain))?;
            let attempt = attempts
                .create_new_child(OsStr::new("attempt-001"))
                .map_err(why!(Error::Uncertain))?;
            publish_json(&attempt, "attempt.json", &documents.attempt)?;
            publish_json(&attempt, "status.json", &documents.status)?;
            self.validate_workspace(project, &request.run_id)?;
            self.evidence
                .project(project, Some(&project_document.raw_sha256))
                .map_err(why!(Error::Authority))?;
            if backend.fingerprint()? != backend_sha
                || self
                    .sources
                    .read(project, source_id)
                    .map_err(why!(Error::Authority))?
                    != source
            {
                return Err(Error::Authority);
            }
            self.reserve_local_inputs(&documents.attempt)?;
            let published = stage
                .publish_directory(&root, OsStr::new(&request.run_id))
                .map_err(why!(Error::Uncertain))?;
            self.validate_workspace(project, &request.run_id)
                .map_err(why!(Error::Uncertain))?;
            let reference = RunRef {
                project: project.into(),
                run_id: request.run_id.clone(),
                root_index: 0,
                relative_components: vec![request.run_id.clone()],
            };
            let snapshot = self
                .evidence
                .snapshot_metadata(&reference)
                .map_err(why!(Error::Uncertain))?;
            if snapshot.run.raw_sha256
                != helper::sha256_bytes(
                    &serde_json::to_vec(&documents.run).map_err(why!(Error::Configuration))?,
                )
                || snapshot.attempts.len() != 1
                || !snapshot.attempts[0].provenance.compared_fields_complete
            {
                return Err(Error::Uncertain);
            }
            creation_receipt(project, &request, &published, &documents, false)
        })();
        // A renamed stage is no longer at its staged name, so cleanup can never
        // follow the published destination after a post-rename error.
        if stage.still_at_staged_name().unwrap_or(false)
            && cleanup_stage(&self.slots, &stage).is_err()
        {
            return Err(Error::Uncertain);
        }
        result
    }
}

pub(in super::super) fn publish_json(
    directory: &Directory,
    name: &str,
    value: &Value,
) -> Result<()> {
    directory
        .publish_new(
            OsStr::new(name),
            &serde_json::to_vec(value).map_err(why!(Error::Configuration))?,
        )
        .map_err(why!(Error::Uncertain))
}

pub(in super::super) fn read_json(directory: &Directory, name: &str) -> Result<Value> {
    let bytes = directory
        .read_whole(OsStr::new(name))
        .map_err(why!(Error::Authority))?;
    let value = ml_exp_core::json::own_mapping(&bytes)
        .map(Value::Object)
        .map_err(why!(Error::Authority))?;
    // These files are our immutable publications. A semantic JSON match alone
    // cannot establish the original byte hash reported by the creation receipt.
    if serde_json::to_vec(&value).map_err(why!(Error::Authority))? != bytes {
        return Err(Error::Authority);
    }
    Ok(value)
}
