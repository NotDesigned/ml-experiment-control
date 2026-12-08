use super::*;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContinueRequest {
    #[serde(default)]
    pub new_run_id: Option<String>,
    #[serde(default)]
    pub gpus: Option<u32>,
    #[serde(default)]
    pub cpus: Option<u32>,
    #[serde(default)]
    pub memory_gb: Option<u32>,
    #[serde(default)]
    pub walltime_seconds: Option<u64>,
    #[serde(default)]
    pub allocation: Option<ml_exp_core::cloud::pai::Allocation>,
    #[serde(default)]
    pub priority: Option<u8>,
    #[serde(default)]
    pub retry_on_preempt: Option<u32>,
    #[serde(default)]
    pub max_continuations: Option<u32>,
    #[serde(default)]
    pub drain_grace_seconds: Option<u64>,
    #[serde(default)]
    pub stall_timeout_seconds: Option<u64>,
    #[serde(default)]
    pub min_gpus: Option<u32>,
    #[serde(default)]
    pub fallback_timeout_seconds: Option<u64>,
    #[serde(default)]
    pub checkpoint_id: Option<String>,
    /// Optional newly uploaded code source ID (`--reupload-code`); omitted freezes the parent's exact code snapshot.
    #[serde(default)]
    pub code_source_id: Option<String>,
    /// Optional target executor for cross-executor OSS checkpoint continuation (e.g. `colab-a100` -> `pai-h200`).
    #[serde(default)]
    pub executor: Option<String>,
    /// Optional target runtime ID (or prebuilt runtime name) when switching executors.
    #[serde(default)]
    pub runtime_id: Option<String>,
}

impl Service {
    /// Author a cross-shape continuation Run from an ended Run's exact `request.json`,
    /// reusing its already-built Runtime and delivered code while inheriting `state/`
    /// and any registered checkpoint.
    pub fn continue_run(
        &self,
        project: &str,
        parent_run: &str,
        overrides: ContinueRequest,
        now: &str,
    ) -> cloud::Result<Value> {
        self.require_live(project, parent_run)?;
        let parent_attempt = self.current_attempt(project, parent_run)?;
        let parent_prep = self
            .saved_attempt(project, parent_run, &parent_attempt)?
            .ok_or_else(missing)?;
        let outbox = self.outbox.optional_status(&parent_prep.execution.job)?;
        let terminal = outbox
            .as_ref()
            .and_then(|s| super::sync_jobs::proven_terminal(s).ok().flatten())
            .is_some();
        if !terminal {
            return Err(cloud::Error {
                code: "ATTEMPT_NOT_TERMINAL".into(),
                http_status: Some(409),
                uncertain: false,
            });
        }
        let root = self.authority(project, parent_run)?;
        let parent_dir = root.child(OsStr::new(parent_run), false).map_err(io)?;
        let mut req: run::Create = serde_json::from_value(read(&parent_dir, "request.json")?)
            .map_err(why!(cloud::Error::evidence()))?;
        let parent_executor = req.executor.clone();
        let parent_runtime_id = req.runtime_id.clone();
        if let Some(dest_exec) = overrides.executor.as_deref() {
            ml_exp_core::identity::validate_id(dest_exec)
                .map_err(why!(cloud::Error::configuration()))?;
            req.executor = dest_exec.to_owned();
        }
        let cross_executor = req.executor != parent_executor;
        let backend = self.backend(&req.executor)?;
        let target_is_agent = backend.adapter.profile.is_agent();
        let max_gpus = backend.definition.profile.max_gpus();
        let max_cpus = backend.definition.profile.max_cpus();
        let max_mem = backend.definition.profile.max_memory_gb();
        let max_walltime = backend.definition.profile.max_walltime_seconds();

        if cross_executor {
            if target_is_agent {
                let worker_sha = self.builds.as_ref().map(|b| b.worker_sha256.as_str());
                let runtimes = self
                    .agent_broker
                    .prebuilt_runtimes(&req.executor, worker_sha);
                let chosen_rt = match overrides.runtime_id.as_deref() {
                    Some(wanted) => runtimes
                        .iter()
                        .find(|r| r.runtime_id == wanted || r.name.as_deref() == Some(wanted))
                        .map(|r| r.runtime_id.clone())
                        .ok_or_else(cloud::Error::configuration)?,
                    None => runtimes
                        .iter()
                        .find(|r| r.default)
                        .or_else(|| runtimes.first())
                        .map(|r| r.runtime_id.clone())
                        .ok_or_else(cloud::Error::configuration)?,
                };
                req.runtime_id = chosen_rt;
                req.scheduling = None;
                req.min_gpus = None;
                req.fallback_timeout_seconds = None;
                // Agent prebuilt runtimes deliver code from `code_source_id`; if parent
                // baked code into a Docker runtime, carry its source_id if stored.
                if req.code_source_id.is_none() && overrides.code_source_id.is_none() {
                    if let Ok(parent_rt) =
                        self.runtime(project, &parent_executor, &parent_runtime_id)
                    {
                        if self.check_code(project, &parent_rt.source_id).is_ok() {
                            req.code_source_id = Some(parent_rt.source_id);
                        }
                    }
                }
            } else if let Some(rt) = overrides.runtime_id.as_deref() {
                req.runtime_id = rt.to_owned();
            }
            if overrides.gpus.is_none() && req.resources.gpus > max_gpus {
                req.resources.gpus = max_gpus;
            }
            if overrides.cpus.is_none() && req.resources.cpus > max_cpus {
                req.resources.cpus = max_cpus.max(1);
            }
            if overrides.memory_gb.is_none() {
                if let Some(m) = req.resources.memory_gb {
                    if m > max_mem {
                        req.resources.memory_gb = Some(max_mem.max(1));
                    }
                }
            }
            if overrides.walltime_seconds.is_none() && req.walltime_seconds > max_walltime {
                req.walltime_seconds = max_walltime;
            }
        } else if let Some(rt) = overrides.runtime_id.as_deref() {
            req.runtime_id = rt.to_owned();
        }

        if let Some(gpus) = overrides.gpus {
            if (!target_is_agent && gpus == 0) || gpus > max_gpus {
                return Err(cloud::Error::configuration());
            }
            req.resources.gpus = gpus;
            if overrides.cpus.is_none() {
                req.resources.cpus = gpus.max(1).saturating_mul(8).clamp(1, max_cpus);
            }
            if overrides.memory_gb.is_none() {
                req.resources.memory_gb = Some(gpus.max(1).saturating_mul(32).clamp(4, max_mem));
            }
        }
        if let Some(cpus) = overrides.cpus {
            req.resources.cpus = cpus;
        }
        if let Some(mem) = overrides.memory_gb {
            req.resources.memory_gb = Some(mem);
        }
        if let Some(t) = overrides.walltime_seconds {
            req.walltime_seconds = t;
        }
        if let Some(alloc) = overrides.allocation {
            match req.scheduling.as_mut() {
                Some(sched) => sched.allocation = alloc,
                None => {
                    req.scheduling = Some(creation::Scheduling {
                        allocation: alloc,
                        priority: 5,
                    });
                }
            }
        }
        if let Some(prio) = overrides.priority {
            if !(1..=9).contains(&prio) {
                return Err(cloud::Error::configuration());
            }
            match req.scheduling.as_mut() {
                Some(sched) => sched.priority = prio,
                None => {
                    req.scheduling = Some(creation::Scheduling {
                        allocation: backend.definition.allocation,
                        priority: prio,
                    });
                }
            }
        }
        if let Some(rop) = overrides.retry_on_preempt {
            req.retry_on_preempt = rop;
        }
        if let Some(mc) = overrides.max_continuations {
            if mc > 50 {
                return Err(cloud::Error::configuration());
            }
            req.max_continuations = mc;
        }
        if let Some(dg) = overrides.drain_grace_seconds {
            if !(10..=3600).contains(&dg) || dg >= req.walltime_seconds {
                return Err(cloud::Error::configuration());
            }
            req.drain_grace_seconds = Some(dg);
        } else if req
            .drain_grace_seconds
            .is_some_and(|dg| dg >= req.walltime_seconds)
        {
            req.drain_grace_seconds = None;
        }
        if let Some(st) = overrides.stall_timeout_seconds {
            if !(60..=86400).contains(&st) {
                return Err(cloud::Error::configuration());
            }
            req.stall_timeout_seconds = Some(st);
        }
        if let Some(mg) = overrides.min_gpus {
            if mg == 0 || mg >= req.resources.gpus {
                return Err(cloud::Error::configuration());
            }
            req.min_gpus = Some(mg);
        } else if req.min_gpus.is_some_and(|mg| mg >= req.resources.gpus) {
            req.min_gpus = None;
        }
        if let Some(ft) = overrides.fallback_timeout_seconds {
            if !(15..=86400).contains(&ft) {
                return Err(cloud::Error::configuration());
            }
            req.fallback_timeout_seconds = Some(ft);
        }

        let ckpt_id = match overrides.checkpoint_id.clone() {
            Some(cid) => Some((String::new(), cid)),
            None => self
                .checkpoints(project, parent_run, &parent_attempt, None)
                .ok()
                .and_then(|v| {
                    let last = v["checkpoints"].as_array()?.last()?;
                    Some((
                        last["attempt_id"]
                            .as_str()
                            .unwrap_or(&parent_attempt)
                            .to_owned(),
                        last["checkpoint_id"].as_str()?.to_owned(),
                    ))
                }),
        };
        if let Some(new_code) = overrides.code_source_id.as_deref() {
            ml_exp_core::sources::validate_source_id(new_code)
                .map_err(why!(cloud::Error::configuration()))?;
            self.check_code(project, new_code)?;
            req.code_source_id = Some(new_code.to_owned());
        }
        req.resume_from = ckpt_id.map(|(att, cid)| ml_exp_core::checkpoints::Reference {
            run_id: parent_run.into(),
            attempt_id: att,
            checkpoint_id: cid,
        });
        req.resume_state_from = if cross_executor {
            // Different executors do not share CPFS/local state/; cross-executor resume
            // restores the verified OSS archive via `resume_from`.
            None
        } else {
            self.resolve_provenance_state_source(project, parent_run, &parent_attempt)
                .or_else(|| {
                    Some(
                        ml_exp_core::first_submission::native::creation::StateSource {
                            project: None,
                            run_id: parent_run.into(),
                            attempt_id: parent_attempt.clone(),
                        },
                    )
                })
        };
        let parent_wandb_enabled = read(&parent_dir, "manifest.json")
            .ok()
            .is_some_and(|m| m["tracking_route"]["enabled"] == true);
        if req.wandb.as_ref().is_none_or(|w| w.enabled) && parent_wandb_enabled {
            req.wandb.get_or_insert_with(Default::default).resume_from =
                Some(parent_run.to_owned());
        }

        let new_run_id = match overrides.new_run_id {
            Some(id) => id,
            None => {
                let mut key = json!([
                    "continue-run.v1",
                    parent_run,
                    parent_attempt,
                    req.resources,
                    req.walltime_seconds,
                    req.scheduling,
                    req.retry_on_preempt,
                    req.resume_from,
                ]);
                if let Some(ref code) = overrides.code_source_id {
                    key.as_array_mut().unwrap().push(json!(code));
                }
                if overrides.max_continuations.is_some()
                    || overrides.drain_grace_seconds.is_some()
                    || overrides.stall_timeout_seconds.is_some()
                {
                    key.as_array_mut().unwrap().push(json!([
                        overrides.max_continuations,
                        overrides.drain_grace_seconds,
                        overrides.stall_timeout_seconds,
                    ]));
                }
                if cross_executor || overrides.runtime_id.is_some() {
                    key.as_array_mut()
                        .unwrap()
                        .push(json!([&req.executor, &req.runtime_id]));
                }
                let digest = canonical::digest(&key).map_err(why!(cloud::Error::evidence()))?;
                let prefix_limit = 64usize.saturating_sub(8);
                let base: String = parent_run.chars().take(prefix_limit).collect();
                let base = base.trim_end_matches(['-', '_', '.']);
                format!("{base}-c{}", &digest[..6])
            }
        };
        req.run_id = new_run_id;
        self.create_run(project, req, now)
    }

    /// A new Run with delivered code needs a worker that knows how to fetch it, and only
    /// the current one is known to. A Run already created stays valid across upgrades.
    pub fn create_run(
        &self,
        project: &str,
        request: run::Create,
        now: &str,
    ) -> cloud::Result<Value> {
        if request.code_source_id.is_some() {
            let runtime = self.runtime(project, &request.executor, &request.runtime_id)?;
            self.check_new_code_run(project, &request.run_id, &runtime)?;
        }
        self.author_run(project, request, now)
    }
    /// Only when this is about to create the Run: one that exists keeps its worker.
    pub(super) fn check_new_code_run(
        &self,
        project: &str,
        run: &str,
        runtime: &run::Runtime,
    ) -> cloud::Result<()> {
        if self
            .authority(project, run)?
            .entry_exists(OsStr::new(run))
            .map_err(io)?
        {
            return Ok(());
        }
        self.check_code_worker(project, runtime)
    }
    pub(super) fn author_run(
        &self,
        project: &str,
        mut request: run::Create,
        now: &str,
    ) -> cloud::Result<Value> {
        let _admission = crate::administration::authorship_guard(&self.settings.registry_root)
            .map_err(why!(cloud::Error::evidence()))?;
        // The Run freezes the reference with its Attempt, whether or not it was given.
        let resolved = match request.resume_from.as_mut() {
            Some(reference) => {
                crate::checkpoints::resolve(&self.settings.registry_root, project, reference)
                    .map_err(why!(cloud::Error::evidence()))?
            }
            None => true,
        };
        if !resolved {
            return Err(missing());
        }
        if !self.creation {
            return Err(cloud::Error {
                code: "CLOUD_RUN_CREATION_DISABLED".into(),
                http_status: Some(403),
                uncertain: false,
            });
        }
        let _lock = self.lock("authorship.author_run")?;
        let root = self.authority(project, &request.run_id)?;
        let exists = root.entry_exists(OsStr::new(&request.run_id)).map_err(io)?;
        if !exists {
            self.enforce_checkpoint_policy(project, &request)?;
        }
        let route = if exists {
            read(
                &root.child(OsStr::new(&request.run_id), false).map_err(io)?,
                "manifest.json",
            )?["tracking_route"]
                .clone()
        } else {
            crate::records::resolve_tracking_route(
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
                        .and_then(|dir| read(&dir, "manifest.json").ok())
                },
            )
            .map_err(why!(cloud::Error::evidence()))?
            .ok_or_else(|| cloud::Error {
                code: "WANDB_LINEAGE_UNAVAILABLE".into(),
                http_status: Some(404),
                uncertain: false,
            })?
        };
        let docs = self.documents(project, &request, &route, now)?;
        let checked = |directory: &Directory, reused: bool| -> cloud::Result<Value> {
            let run = read(directory, "manifest.json")?;
            let original = read(directory, "request.json")?;
            let attempt = read(
                &directory
                    .child(OsStr::new("attempts"), false)
                    .map_err(io)?
                    .child(OsStr::new("attempt-001"), false)
                    .map_err(io)?,
                "attempt.json",
            )?;
            if !creation::same_creation(&docs, &run, &attempt, &original) {
                return Err(cloud::Error::evidence());
            }
            creation::receipt(project, &request, &run, &attempt, reused)
                .map_err(why!(cloud::Error::evidence()))
        };
        if exists {
            return checked(
                &root.child(OsStr::new(&request.run_id), false).map_err(io)?,
                true,
            );
        }
        let (_, random) =
            projects::transition_context().map_err(why!(cloud::Error::configuration()))?;
        let stage = self
            .slots
            .create_new_child(OsStr::new(&format!("run-{random}")))
            .map_err(io)?;
        write(&stage, "manifest.json", &docs.run)?;
        write(&stage, "request.json", &docs.request)?;
        write(&stage, "status.json", &docs.status)?;
        let attempts = stage.create_new_child(OsStr::new("attempts")).map_err(io)?;
        let attempt = attempts
            .create_new_child(OsStr::new("attempt-001"))
            .map_err(io)?;
        write(&attempt, "attempt.json", &docs.attempt)?;
        write(&attempt, "status.json", &docs.status)?;
        self.authority(project, &request.run_id)?;
        let current = self.documents(project, &request, &route, now)?;
        if current.run != docs.run || current.attempt != docs.attempt {
            return Err(cloud::Error::evidence());
        }
        let published = stage
            .publish_directory(&root, OsStr::new(&request.run_id))
            .map_err(why!(cloud::Error {
                code: "CLOUD_RUN_CREATION_UNCERTAIN".into(),
                http_status: None,
                uncertain: true,
            }))?;
        checked(&published, false)
    }
}
