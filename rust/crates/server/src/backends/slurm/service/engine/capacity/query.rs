//! Read the capacity of one executor.
use super::*;

fn gateway_output(result: ml_exp_io::process::Outcome) -> Result<ml_exp_io::process::Captured> {
    if result.exit_code != Some(0)
        || result.timed_out
        || result.cancelled
        || result.failure.is_some()
        || !result.stdout.complete
    {
        return Err(Error::Authority);
    }
    Ok(result.stdout)
}

fn refresh_capacity(
    old: Observation,
    answer: Result<ml_exp_io::process::Captured>,
    baremetal: bool,
    partition: &str,
    now: &str,
) -> Result<(Observation, bool)> {
    // The local capture limit can discard bytes even when SSH succeeded and reached EOF.
    let answered = answer.is_ok();
    let data = answer.and_then(|output| {
        if output.truncated {
            return Err(Error::Authority);
        }
        if baremetal {
            let value: Value =
                serde_json::from_slice(&output.bytes).map_err(why!(Error::Authority))?;
            return value.is_object().then_some(value).ok_or(Error::Authority);
        }
        let output = std::str::from_utf8(&output.bytes).map_err(why!(Error::Authority))?;
        ml_exp_core::slurm::parse_capacity(output, partition).map_err(why!(Error::Authority))
    });
    let unreadable = answered && data.is_err();
    let mut next = capacity::refresh(old, data.map_err(|_: Error| "unavailable"), now)
        .map_err(why!(Error::Authority))?;
    if unreadable {
        next.diagnostic = Some("SCHEDULER_OUTPUT_UNREADABLE".into());
    }
    Ok((next, answered))
}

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
        let query = |remote: Vec<String>, seconds: u64| -> Result<ml_exp_io::process::Captured> {
            let mut ssh = backend.ssh.clone();
            ssh.budget.timeout = std::time::Duration::from_secs(seconds);
            ssh.budget.termination_grace = std::time::Duration::from_secs(2);
            ssh.budget.drain_grace = std::time::Duration::from_secs(2);
            let result = ssh
                .run(
                    remote,
                    ml_exp_io::process::Input::Null,
                    (1024 * 1024, 65536),
                    &std::sync::atomic::AtomicBool::new(false),
                )
                .map_err(why!(Error::Authority))?;
            gateway_output(result)
        };
        let baremetal = backend.profile.kind.is_baremetal();
        let answer = if baremetal {
            query(
                backend.ssh.helper(&["slurm-helper", "--capacity"]),
                baremetal_budget,
            )
        } else {
            (|| {
                let mut plan = ml_exp_core::slurm::allocation_plan(
                    &ml_exp_core::slurm::SshConnection {
                        ssh_binary: backend.ssh.ssh_binary.to_string_lossy().into_owned(),
                        alias: backend.ssh.target_alias.clone(),
                        control_path: None,
                    },
                    &backend.profile.partition,
                    &backend.profile.qos,
                )
                .map_err(why!(Error::Configuration))?;
                let remote = plan.argv.pop().ok_or(Error::Configuration)?;
                query(vec![remote], u64::from(plan.timeout_seconds))
            })()
        };
        let (next, answered) =
            refresh_capacity(old, answer, baremetal, &backend.profile.partition, now)?;
        if answered {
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

#[test]
fn truncated_capacity_keeps_a_successful_gateway_online_without_refreshing_data() {
    use ml_exp_io::process::{Captured, Outcome};

    let previous = capacity::refresh(
        capacity::unknown("pool").unwrap(),
        Ok(json!({"available": 2})),
        "2026-01-01T00:00:00Z",
    )
    .unwrap();
    let now = "2026-01-01T00:00:10Z";
    let probe = |exit_code, baremetal| {
        let answer = gateway_output(Outcome {
            spawned: true,
            exit_code: Some(exit_code),
            stdout: Captured {
                // Even a parseable retained prefix must never replace the snapshot.
                bytes: b"{}".to_vec(),
                complete: true,
                truncated: true,
                ..Default::default()
            },
            ..Default::default()
        });
        refresh_capacity(previous.clone(), answer, baremetal, "batch", now).unwrap()
    };

    for baremetal in [false, true] {
        let (next, answered) = probe(0, baremetal);
        assert!(answered);
        assert_eq!(next.status, "STALE");
        assert_eq!(
            next.diagnostic.as_deref(),
            Some("SCHEDULER_OUTPUT_UNREADABLE")
        );
        assert_eq!(next.data, previous.data);
        assert_eq!(next.observed_at, previous.observed_at);
        assert_eq!(next.checked_at.as_deref(), Some(now));
        assert!(!next.admission_guaranteed);

        let (failed, answered) = probe(255, baremetal);
        assert!(!answered);
        assert_eq!(
            failed.diagnostic.as_deref(),
            Some("SCHEDULER_QUERY_UNAVAILABLE")
        );
    }
}
