use super::*;

pub use crate::runs::continuation::ContinueRequest;
use crate::runs::continuation::{INLINE_SCRIPT, apply_command_overrides};

mod creating;
mod starting;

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
        self.continued(project, parent_run, overrides, now)
            .map_err(|mut error| {
                // The settings were refused, which is not a matter of evidence.
                if error.code == cloud::Error::configuration().code {
                    error.http_status = Some(422);
                }
                error
            })
    }

    fn continued(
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
        let root = self.authority(project, parent_run)?;
        let parent_dir = root.child(OsStr::new(parent_run), false).map_err(io)?;
        let mut req: run::Create = serde_json::from_value(read(&parent_dir, "request.json")?)
            .map_err(why!(cloud::Error::evidence()))?;
        req.periodic_eval = None; // Independent runs must explicitly authorize their own budget.
        let parent_gpus = parent_prep.execution.job.gpus;
        let parent_executor = req.executor.clone();
        let parent_runtime_id = req.runtime_id.clone();
        if let Some(dest_exec) = overrides.executor.as_deref() {
            ml_exp_core::identity::validate_id(dest_exec)
                .map_err(why!(cloud::Error::configuration()))?;
            req.executor = dest_exec.to_owned();
        }
        let cross_executor = req.executor != parent_executor;
        let asked = req.resources.clone();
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
            let change = (asked.gpus, gpus);
            let memory = asked
                .memory_gb
                .unwrap_or_else(|| asked.gpus.saturating_mul(32));
            req.resources.gpus = gpus;
            req.resources.cpus = Self::scaled(asked.cpus, change, 8, max_cpus);
            req.resources.memory_gb = Some(Self::scaled(memory, change, 32, max_mem));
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
        if let Some(tg) = overrides.target_gpus {
            if tg == 0 || tg > max_gpus || tg < req.resources.gpus {
                return Err(cloud::Error::configuration());
            }
            req.target_gpus = if tg == req.resources.gpus {
                None
            } else {
                Some(tg)
            };
        } else if req.target_gpus.is_some_and(|tg| tg <= req.resources.gpus) {
            req.target_gpus = None;
        }
        if let Some(ref cmd) = overrides.command {
            if cmd.is_empty() || cmd[0].trim().is_empty() {
                return Err(cloud::Error::configuration());
            }
            req.command = cmd.clone();
        }
        if !overrides.overrides.is_empty() {
            apply_command_overrides(&mut req.command, &mut req.parameters, &overrides.overrides)
                .map_err(|reason| match reason {
                    INLINE_SCRIPT => cloud::Error {
                        code: "OVERRIDE_NOT_READ".into(),
                        http_status: Some(422),
                        uncertain: false,
                    },
                    _ => cloud::Error::configuration(),
                })?;
        }
        for (k, v) in &overrides.env {
            req.env.insert(k.clone(), v.clone());
        }

        (req.resume_from, req.resume_state_from) = self.continuation_start(
            (project, parent_run, &parent_attempt),
            overrides.checkpoint_id.clone(),
            req.resume_from.take(),
            !cross_executor,
        )?;
        if let Some(new_code) = overrides.code_source_id.as_deref() {
            ml_exp_core::sources::validate_source_id(new_code)
                .map_err(why!(cloud::Error::configuration()))?;
            self.check_code(project, new_code)?;
            req.code_source_id = Some(new_code.to_owned());
        }
        let parent_wandb_enabled = read(&parent_dir, "manifest.json")
            .ok()
            .is_some_and(|m| m["tracking_route"]["enabled"] == true);
        if overrides.new_wandb_run {
            let wb = req.wandb.get_or_insert_with(Default::default);
            wb.resume_from = None;
            wb.fork_new_run = true;
        } else if req
            .wandb
            .as_ref()
            .is_none_or(|w| w.enabled && !w.fork_new_run)
            && parent_wandb_enabled
        {
            req.wandb.get_or_insert_with(Default::default).resume_from =
                Some(parent_run.to_owned());
        }

        let mut note_parts = Vec::new();
        if req.resources.gpus != parent_gpus {
            note_parts.push(format!("{parent_gpus}->{} GPU", req.resources.gpus));
        } else {
            note_parts.push(format!("{} GPU", req.resources.gpus));
        }
        if cross_executor {
            note_parts.push(format!("{parent_executor}->{}", req.executor));
        }
        if let Some(ref code) = overrides.code_source_id {
            let short = code.strip_prefix("source.").unwrap_or(code);
            note_parts.push(format!("code={}", &short[..short.len().min(8)]));
        }
        if !overrides.overrides.is_empty() {
            note_parts.push(overrides.overrides.join(", "));
        } else if overrides.command.is_some() {
            note_parts.push("updated-cmd".into());
        }
        let transition_note = format!("continued from {parent_run} ({})", note_parts.join(", "));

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
                if overrides.command.is_some()
                    || !overrides.overrides.is_empty()
                    || !overrides.env.is_empty()
                    || overrides.target_gpus.is_some()
                    || overrides.new_wandb_run
                {
                    key.as_array_mut().unwrap().push(json!([
                        &overrides.command,
                        &overrides.overrides,
                        &overrides.env,
                        overrides.target_gpus,
                        overrides.new_wandb_run,
                    ]));
                }
                let digest = canonical::digest(&key).map_err(why!(cloud::Error::evidence()))?;
                crate::runs::continuation::default_run_id(parent_run, &digest)
            }
        };
        req.run_id = new_run_id;
        if req.resume_state_from.is_none() && !cross_executor {
            // The `state/` may be purged since the same request created this Run.
            let name = OsStr::new(&req.run_id);
            let runs = self.authority(project, &req.run_id)?;
            if runs.entry_exists(name).map_err(io)? {
                let made = read(&runs.child(name, false).map_err(io)?, "request.json")?;
                let source: Option<creation::StateSource> =
                    serde_json::from_value(made["resume_state_from"].clone())
                        .map_err(why!(cloud::Error::evidence()))?;
                req.resume_state_from = source.filter(|source| source.run_id == parent_run);
            }
        }
        let size = &req.resources;
        if size.cpus > max_cpus
            || size.memory_gb.is_some_and(|gb| gb > max_mem)
            || req.walltime_seconds > max_walltime
        {
            return Err(cloud::Error::configuration());
        }
        // Last, because a client asks before it stops the job, and a request that can never
        // be met must not cost that job.
        if !terminal {
            self.confirm_new_inputs(project, &req)?;
            return Err(cloud::Error {
                code: "ATTEMPT_NOT_TERMINAL".into(),
                http_status: Some(409),
                uncertain: false,
            });
        }
        self.create_run_with_note(project, req, now, Some(transition_note))
    }

    /// A new Run with delivered code needs a worker that knows how to fetch it, and only
    /// the current one is known to. A Run already created stays valid across upgrades.
    pub fn create_run(
        &self,
        project: &str,
        request: run::Create,
        now: &str,
    ) -> cloud::Result<Value> {
        self.create_run_with_note(project, request, now, None)
    }

    fn create_run_with_note(
        &self,
        project: &str,
        request: run::Create,
        now: &str,
        transition_note: Option<String>,
    ) -> cloud::Result<Value> {
        if request.code_source_id.is_some() {
            let runtime = self.runtime(project, &request.executor, &request.runtime_id)?;
            self.check_new_code_run(project, &request.run_id, &runtime)?;
        }
        self.confirm_new_inputs(project, &request)?;
        self.author_run_with_note(project, request, now, transition_note)
    }
}

#[cfg(test)]
mod override_tests;
