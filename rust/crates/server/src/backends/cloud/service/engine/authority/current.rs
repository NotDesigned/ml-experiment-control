//! The current execution of a Run.
use super::*;

impl Service {
    pub(super) fn current_execution_inner(
        &self,
        project: &str,
        run_id: &str,
        attempt_id: &str,
        token: &str,
        enforce_storage_gate: bool,
    ) -> cloud::Result<Execution> {
        let root = self.authority(project, run_id)?;
        let directory = root.child(OsStr::new(run_id), false).map_err(io)?;
        let run = read(&directory, "manifest.json")?;
        let original = read(&directory, "request.json")?;
        let request: run::Create =
            serde_json::from_value(original.clone()).map_err(why!(cloud::Error::evidence()))?;
        let attempt = read(
            &directory
                .child(OsStr::new("attempts"), false)
                .map_err(io)?
                .child(OsStr::new(attempt_id), false)
                .map_err(io)?,
            "attempt.json",
        )?;
        let docs = self.documents(
            project,
            &request,
            &run["tracking_route"],
            run["created_at"]
                .as_str()
                .ok_or_else(cloud::Error::evidence)?,
        )?;
        let mut first = run.clone();
        first["attempt_id"] = json!("attempt-001");
        if !creation::same_creation(&docs, &run, &first, &original) {
            return Err(cloud::Error::evidence());
        }
        let backend = self.backend(&request.executor)?;
        // Pre-prepare storage health check: fail fast before consuming a launch
        // if a recent (< 30m) worker statvfs reports critically low free space.
        if enforce_storage_gate && !backend.adapter.profile.is_agent() {
            if let Some(storage) = self.latest_executor_fs_capacity(&request.executor) {
                const MIN_PREPARE_FREE_BYTES: u64 = 20 * 1024 * 1024 * 1024;
                if let Some(avail) = storage["fs_avail_bytes"].as_u64() {
                    if avail < MIN_PREPARE_FREE_BYTES {
                        let fresh = storage["observed_at"]
                            .as_str()
                            .and_then(|s| {
                                time::OffsetDateTime::parse(
                                    s,
                                    &time::format_description::well_known::Rfc3339,
                                )
                                .ok()
                            })
                            .is_some_and(|obs| {
                                (time::OffsetDateTime::now_utc() - obs)
                                    .whole_seconds()
                                    .abs()
                                    <= 1800
                            });
                        if fresh {
                            return Err(cloud::Error {
                                code: "CLOUD_STORAGE_LOW".into(),
                                http_status: Some(409),
                                uncertain: false,
                            });
                        }
                    }
                }
            }
        }
        let mut runtime = self.runtime(project, &request.executor, &request.runtime_id)?;
        bind_frozen_prebuilt_runtime(&mut runtime, &run);
        let binding = Binding {
            project: project.into(),
            run_id: run_id.into(),
            attempt_id: attempt_id.into(),
            project_sha256: self.project_hash(project)?,
            run_sha256: helper::sha256_bytes(&encode(&run)?),
            attempt_sha256: helper::sha256_bytes(&encode(&attempt)?),
            source_receipt_sha256: run["native_creation"]["source_receipt_sha256"]
                .as_str()
                .ok_or_else(cloud::Error::evidence)?
                .into(),
            backend_config_sha256: backend.adapter.profile.digest()?,
        };
        let channel = self
            .exchange
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?
            .channel_for(&self.workspace, &binding, token)?;
        let mut execution = run::execution(
            &run,
            &attempt,
            binding,
            &runtime,
            &backend.definition.run_root,
            token,
            backend.definition.allocation,
            channel,
        )
        .map_err(launch_error)?;
        let raw_alloc = execution.allocation;
        // Explicit fallback allocation from a retry receipt (e.g. --allocation auto
        // stepping down from guaranteed to allow_idle after CheckSelfQuotaFailed).
        let has_pinned_fallback_alloc = attempt
            .get("native_cloud_retry")
            .and_then(|r| r.get("fallback_allocation"))
            .is_some();
        if let Some(fallback_alloc) = attempt
            .get("native_cloud_retry")
            .and_then(|r| r.get("fallback_allocation"))
            .and_then(|v| {
                serde_json::from_value::<ml_exp_core::cloud::pai::Allocation>(v.clone()).ok()
            })
        {
            execution.allocation = fallback_alloc;
        } else if !backend.adapter.profile.is_agent()
            && raw_alloc == ml_exp_core::cloud::pai::Allocation::Auto
        {
            // Upfront resolution using cached self-quota + idle-pool evidence when available:
            // if self guaranteed cap is already exhausted (or < requested GPUs) AND either
            // the cluster has idle GPUs or guaranteed can never satisfy the request, start
            // directly as allow_idle; otherwise start as guaranteed (observer falls back
            // automatically if PAI reports CheckSelfQuotaFailed / GuaranteedCheckSelfFail).
            let cap_file = format!("capacity-{}.json", request.executor);
            let use_idle_upfront = self
                .slots
                .entry_exists(OsStr::new(&cap_file))
                .ok()
                .filter(|&ok| ok)
                .and_then(|_| read(&self.slots, &cap_file).ok())
                .map(|doc| {
                    super::super::retry::should_use_allow_idle_upfront(&doc, execution.job.gpus)
                })
                .unwrap_or(false);
            execution.allocation = if use_idle_upfront {
                ml_exp_core::cloud::pai::Allocation::AllowIdle
            } else {
                ml_exp_core::cloud::pai::Allocation::Guaranteed
            };
        }
        let mut package = execution
            .package()
            .map_err(why!(cloud::Error::evidence()))?;
        package.result_upload = self.objects.is_some();
        let mut materialized = std::collections::BTreeSet::new();
        for mount in &package.config.datasets {
            if let Some(receipt) = self
                .data_saved(project, &request.executor, &mount.receipt.asset_id)?
                .and_then(|s| s.state.ready)
            {
                if receipt != mount.receipt {
                    return Err(cloud::Error::evidence());
                }
                materialized.insert(mount.receipt.asset_id.clone());
            }
        }
        package.imports = backend
            .definition
            .imports
            .iter()
            .filter(|i| {
                i.project == project
                    && !materialized.contains(&i.definition.asset_id())
                    && package
                        .config
                        .datasets
                        .iter()
                        .any(|m| m.receipt.asset_id == i.definition.asset_id())
            })
            .cloned()
            .collect();
        for mount in &package.config.datasets {
            if !materialized.contains(&mount.receipt.asset_id)
                && !package
                    .imports
                    .iter()
                    .any(|i| i.definition.asset_id() == mount.receipt.asset_id)
                && self
                    .uploaded_data(project, &request.executor, &mount.receipt.asset_id)?
                    .is_some()
            {
                package.imports.push(ml_exp_core::datasets::import::Config {
                    root: backend.definition.data_root()?,
                    target: backend.definition.target()?,
                    project: project.into(),
                    definition: mount.receipt.definition.clone(),
                    source: ml_exp_core::datasets::import::Source::ExchangeParts {
                        channel: package.channel.clone(),
                    },
                    timeout_seconds: 3600,
                });
            }
        }
        let _ = has_pinned_fallback_alloc;
        execution.job.command = package
            .download_command(&runtime.worker_path)
            .map_err(launch_error)?;
        execution.launch_package = Box::new(package);
        Ok(execution)
    }

    /// The first-spend gate: the Attempt about to be spent still matches its frozen
    /// Run, source and profile. It runs before reuse and the claim,
    /// never afterwards, and before a retry publishes the Attempt that would be spent
    /// next. A running Attempt stays readable and cancellable after an edit; a drifted
    /// one that has not started stays unspendable, and the remedy is a new Run.
    pub(in super::super) fn check(&self, prepared: &Prepared) -> cloud::Result<()> {
        let mut current = self.current_execution_inner(
            &prepared.execution.job.project,
            &prepared.execution.job.run_id,
            &prepared.execution.job.attempt_id,
            &prepared.execution.job.submission_token,
            false,
        )?;
        // The submitted command belongs to the saved Action. A change to the
        // service's public URL only affects future submissions; it cannot change
        // whether the original job's evidence is readable.
        current.job.command = prepared.execution.job.command.clone();
        current.launch_package = prepared.execution.launch_package.clone();
        // When the frozen Run/backend requested dynamic `Allocation::Auto` (with no pinned
        // `fallback_allocation` on the Attempt), `current_execution_inner` resolves `Auto`
        // against live `capacity-<executor>.json` into either `Guaranteed` or `AllowIdle`.
        // Quota fluctuations after preparation must never invalidate `check` with 409.
        if current.allocation != prepared.execution.allocation
            && matches!(
                prepared.execution.allocation,
                ml_exp_core::cloud::pai::Allocation::Guaranteed
                    | ml_exp_core::cloud::pai::Allocation::AllowIdle
            )
            && matches!(
                current.allocation,
                ml_exp_core::cloud::pai::Allocation::Guaranteed
                    | ml_exp_core::cloud::pai::Allocation::AllowIdle
            )
        {
            let b = &prepared.execution.binding;
            let root = self.authority(&b.project, &b.run_id)?;
            let dir = root.child(OsStr::new(&b.run_id), false).map_err(io)?;
            let run_doc = read(&dir, "manifest.json")?;
            let att_doc = read(
                &dir.child(OsStr::new("attempts"), false)
                    .map_err(io)?
                    .child(OsStr::new(&b.attempt_id), false)
                    .map_err(io)?,
                "attempt.json",
            )?;
            let pinned_fb = att_doc
                .get("native_cloud_retry")
                .and_then(|r| r.get("fallback_allocation"))
                .is_some();
            let run_alloc = run_doc["native_cloud"]["scheduling"]["allocation"].as_str();
            let backend_auto = self
                .try_backend(&prepared.execution.backend_id)
                .is_some_and(|bk| {
                    bk.definition.allocation == ml_exp_core::cloud::pai::Allocation::Auto
                });
            if !pinned_fb && (run_alloc == Some("auto") || (run_alloc.is_none() && backend_auto)) {
                current.allocation = prepared.execution.allocation;
            }
        }
        if current != prepared.execution {
            return Err(cloud::Error::evidence());
        }
        action::validate(&prepared.plan, &prepared.execution)
            .map_err(why!(cloud::Error::evidence()))
    }
}
