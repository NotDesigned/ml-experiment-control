//! Read the capacity of one executor.
use super::*;

impl Service {
    pub fn capacity(&self, executor: &str, refresh: bool, now: &str) -> Result<Value> {
        let backend = self.backends.get(executor).ok_or(Error::Configuration)?;
        let name = format!("capacity-{executor}.json");
        let effect = if refresh {
            match self
                .slots
                .lock(
                    OsStr::new(&format!("capacity-{executor}.lock")),
                    LockOptions {
                        create: true,
                        ..Default::default()
                    },
                )
                .map_err(why_lock!(Error::Busy, Error::Authority))
            {
                Ok(lock) => Some(lock),
                Err(Error::Busy) => None,
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        let old = if self
            .slots
            .entry_exists(OsStr::new(&name))
            .map_err(why!(Error::Authority))?
        {
            serde_json::from_slice::<Observation>(
                &self
                    .slots
                    .read_whole(OsStr::new(&name))
                    .map_err(why!(Error::Authority))?,
            )
            .map_err(why!(Error::Authority))?
        } else {
            capacity::unknown(executor).map_err(why!(Error::Configuration))?
        };
        if old.executor_id != executor {
            return Err(Error::Authority);
        }
        if effect.is_none() {
            let mut view = capacity::view(old, now).map_err(why!(Error::Authority))?;
            if refresh {
                // Another refresh owns the probe. Keep both original timestamps.
                view.status = if view.data.is_some() {
                    "STALE"
                } else {
                    "UNKNOWN"
                }
                .into();
                view.diagnostic = Some("CAPACITY_REFRESH_IN_PROGRESS".into());
                view.admission_guaranteed = false;
            }
            let mut out = json!(view);
            if !backend.profile.kind.is_baremetal() {
                self.attach_shared_storage(executor, &mut out);
            }
            let gw_health = self.backend_health(backend);
            out["gateway_health"] = json!(gw_health);
            if gw_health.is_offline() {
                out["status"] = json!("OFFLINE");
                out["diagnostic"] = json!("BACKEND_OFFLINE");
            }
            return Ok(out);
        }
        let gw_before = self.backend_health(backend);
        if gw_before.is_offline() {
            let checked_recently = gw_before
                .last_checked_at
                .as_deref()
                .and_then(|ts| {
                    let prev = time::OffsetDateTime::parse(
                        ts,
                        &time::format_description::well_known::Rfc3339,
                    )
                    .ok()?;
                    let curr = time::OffsetDateTime::parse(
                        now,
                        &time::format_description::well_known::Rfc3339,
                    )
                    .ok()?;
                    Some((curr - prev).whole_seconds())
                })
                .is_some_and(|age| (0..20).contains(&age));
            if checked_recently {
                let mut out = json!(capacity::view(old, now).map_err(why!(Error::Authority))?);
                out["gateway_health"] = json!(gw_before);
                out["status"] = json!("OFFLINE");
                out["diagnostic"] = json!("BACKEND_OFFLINE");
                return Ok(out);
            }
        }
        let baremetal_budget = if gw_before.is_offline() { 4 } else { 12 };
        let data = if backend.profile.kind.is_baremetal() {
            (|| {
                let mut argv = backend.ssh.argv();
                let at = argv
                    .iter()
                    .position(|s| s == &backend.ssh.helper_path)
                    .ok_or(Error::Configuration)?;
                argv.truncate(at);
                argv.extend([
                    backend.ssh.helper_path.clone(),
                    "slurm-helper".into(),
                    "--capacity".into(),
                    "--config".into(),
                    backend.ssh.helper_config_path.clone(),
                ]);
                let environment = backend.ssh.environment();
                let result = ml_exp_io::process::execute(ml_exp_io::process::Request {
                    argv: &argv,
                    cwd: &backend.ssh.local_cwd,
                    environment: ml_exp_io::process::Environment::Replace(&environment),
                    stdin: ml_exp_io::process::Input::Null,
                    stdout: ml_exp_io::process::Capture::Memory { limit: 1024 * 1024 },
                    stderr: ml_exp_io::process::Capture::Memory { limit: 65536 },
                    deadline: std::time::Instant::now()
                        + std::time::Duration::from_secs(baremetal_budget),
                    termination_grace: std::time::Duration::from_secs(2),
                    drain_grace: std::time::Duration::from_secs(2),
                    cancelled: &std::sync::atomic::AtomicBool::new(false),
                })
                .map_err(why!(Error::Authority))?;
                if result.exit_code != Some(0)
                    || result.timed_out
                    || result.cancelled
                    || result.failure.is_some()
                    || result.stdout.truncated
                    || !result.stdout.complete
                {
                    return Err(Error::Authority);
                }
                let value: Value =
                    serde_json::from_slice(&result.stdout.bytes).map_err(why!(Error::Authority))?;
                if !value.is_object() {
                    return Err(Error::Authority);
                }
                Ok(value)
            })()
        } else {
            (|| {
                let plan = ml_exp_core::slurm::allocation_plan(
                    &ml_exp_core::slurm::SshConnection {
                        ssh_binary: backend.ssh.ssh_binary.to_string_lossy().into_owned(),
                        alias: backend.ssh.target_alias.clone(),
                        control_path: None,
                    },
                    &backend.profile.partition,
                    &backend.profile.qos,
                )
                .map_err(why!(Error::Configuration))?;
                let mut argv = backend.ssh.argv();
                let at = argv
                    .iter()
                    .position(|s| s == &backend.ssh.helper_path)
                    .ok_or(Error::Configuration)?;
                argv.truncate(at);
                argv.push(plan.argv.last().ok_or(Error::Configuration)?.clone());
                let environment = backend.ssh.environment();
                let result = ml_exp_io::process::execute(ml_exp_io::process::Request {
                    argv: &argv,
                    cwd: &backend.ssh.local_cwd,
                    environment: ml_exp_io::process::Environment::Replace(&environment),
                    stdin: ml_exp_io::process::Input::Null,
                    stdout: ml_exp_io::process::Capture::Memory { limit: 1024 * 1024 },
                    stderr: ml_exp_io::process::Capture::Memory { limit: 65536 },
                    deadline: std::time::Instant::now()
                        + std::time::Duration::from_secs(u64::from(plan.timeout_seconds)),
                    termination_grace: std::time::Duration::from_secs(2),
                    drain_grace: std::time::Duration::from_secs(2),
                    cancelled: &std::sync::atomic::AtomicBool::new(false),
                })
                .map_err(why!(Error::Authority))?;
                if result.exit_code != Some(0)
                    || result.timed_out
                    || result.cancelled
                    || result.failure.is_some()
                    || result.stdout.truncated
                    || !result.stdout.complete
                {
                    return Err(Error::Authority);
                }
                let output =
                    std::str::from_utf8(&result.stdout.bytes).map_err(why!(Error::Authority))?;
                ml_exp_core::slurm::parse_capacity(output, &backend.profile.partition)
                    .map_err(why!(Error::Authority))
            })()
        };
        let refresh_ok = data.is_ok();
        let next = capacity::refresh(old, data.map_err(|_: Error| "unavailable"), now)
            .map_err(why!(Error::Authority))?;
        if refresh_ok {
            self.record_backend_probe_ok(backend, now);
        } else {
            self.record_backend_probe_fail(
                backend,
                now,
                "scheduler/SSH gateway unreachable during capacity refresh".into(),
                true,
            );
        }
        self.slots
            .replace_regular(
                OsStr::new(&name),
                &serde_json::to_vec(&next).map_err(why!(Error::Authority))?,
            )
            .map_err(why!(Error::Authority))?;
        let mut out = json!(next);
        if !backend.profile.kind.is_baremetal() {
            self.attach_shared_storage(executor, &mut out);
        }
        let gw_health = self.backend_health(backend);
        out["gateway_health"] = json!(gw_health);
        if gw_health.is_offline() {
            out["status"] = json!("OFFLINE");
            out["diagnostic"] = json!("BACKEND_OFFLINE");
        }
        Ok(out)
    }
}
