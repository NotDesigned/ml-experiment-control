//! Metadata-only API storage and bounded pinned-SSH gateway delivery.
use super::*;
use ml_exp_core::datasets::{self, Command, Request, State};
use ml_exp_io::process::{self, Capture, Environment, Input};
use std::time::{Duration, Instant};

impl Service {
    pub fn dataset_list(&self, project: &str, executor: &str) -> Result<Value> {
        let backend = self.dataset_backend(project, executor)?;
        let mut rows = Vec::new();
        for name in self
            .slots
            .entry_names()
            .map_err(why!(Error::DatasetUnavailable))?
        {
            let Some(name) = name
                .to_str()
                .filter(|s| s.starts_with("dataset-") && s.ends_with(".json"))
            else {
                continue;
            };
            let raw = self
                .slots
                .read_whole(OsStr::new(name))
                .map_err(why!(Error::DatasetUnavailable))?;
            let value =
                ml_exp_core::json::own_mapping(&raw).map_err(why!(Error::DatasetUnavailable))?;
            if value["project"] != project || value["target"]["backend_id"] != executor {
                continue;
            }
            let asset = value["asset_id"]
                .as_str()
                .ok_or(Error::DatasetUnavailable)?;
            if name != Self::data_name(project, executor, asset)? {
                return Err(Error::DatasetUnavailable);
            }
            let state = self
                .data_read(project, backend, asset)?
                .ok_or(Error::DatasetMissing)?;
            rows.push(
                datasets::Summary::from_state(&state, state.ready.is_some())
                    .map_err(why!(Error::DatasetUnavailable))?,
            );
        }
        rows.sort_by(|a, b| a.asset_id.cmp(&b.asset_id));
        Ok(json!({"project":project,"executor":executor,"datasets":rows}))
    }
    pub fn has_datasets(&self) -> bool {
        self.backends
            .values()
            .any(|backend| backend.data_helper_config.is_some())
    }
    fn dataset_backend(&self, project: &str, executor: &str) -> Result<&Backend> {
        ml_exp_core::identity::validate_id(project).map_err(why!(Error::Authority))?;
        ml_exp_core::identity::validate_id(executor).map_err(why!(Error::Authority))?;
        self.validate_workspace(project, "dataset-transfer")?;
        self.evidence
            .project(project, None)
            .map_err(why!(Error::Authority))?;
        self.backends
            .get(executor)
            .filter(|b| b.data_helper_config.is_some())
            .ok_or(Error::DatasetUnsupported)
    }
    fn data_name(project: &str, executor: &str, asset: &str) -> Result<String> {
        let digest = canonical::protocol_identity(&json!([project, executor, asset]))
            .map_err(why!(Error::Configuration))?;
        Ok(format!("dataset-{}.json", &digest[7..]))
    }
    fn data_read(&self, project: &str, backend: &Backend, asset: &str) -> Result<Option<State>> {
        if !datasets::asset_id(asset) {
            return Err(Error::DatasetUnavailable);
        }
        let name = Self::data_name(project, &backend.profile.target.backend_id, asset)?;
        if !self
            .slots
            .entry_exists(OsStr::new(&name))
            .map_err(why!(Error::DatasetUnavailable))?
        {
            return Ok(None);
        }
        let bytes = self
            .slots
            .read_whole(OsStr::new(&name))
            .map_err(why!(Error::DatasetUnavailable))?;
        let mapping =
            ml_exp_core::json::own_mapping(&bytes).map_err(why!(Error::DatasetUnavailable))?;
        let state: State = serde_json::from_value(Value::Object(mapping))
            .map_err(why!(Error::DatasetUnavailable))?;
        state.validate().map_err(why!(Error::DatasetUnavailable))?;
        if state.project != project
            || state.target != backend.profile.target
            || state.asset_id != asset
        {
            return Err(Error::DatasetUnavailable);
        }
        if let Some(receipt) = &state.ready {
            receipt
                .bind(project, &backend.profile.target, &backend.profile.data_root)
                .map_err(why!(Error::DatasetUnavailable))?;
        }
        Ok(Some(state))
    }
    pub fn dataset_state(&self, project: &str, executor: &str, asset: &str) -> Result<State> {
        let backend = self.dataset_backend(project, executor)?;
        self.data_read(project, backend, asset)?
            .ok_or(Error::DatasetMissing)
    }
    pub fn dataset_transfer(
        &self,
        project: &str,
        executor: &str,
        command: Command,
        payload: &[u8],
        cancelled: &AtomicBool,
    ) -> Result<State> {
        if let Command::Begin { definition } = &command {
            definition
                .manifest_budget()
                .map_err(|_| Error::Admission(native::Error(datasets::ManifestsTooLarge::CAUSE)))?;
        }
        let backend = self.dataset_backend(project, executor)?;
        let fingerprint = backend.fingerprint()?;
        let request = Request {
            version: 1,
            project: project.into(),
            target: backend.profile.target.clone(),
            command,
        };
        request
            .validate()
            .map_err(why!(Error::DatasetUnavailable))?;
        if matches!(request.command, Command::Begin { .. }) {
            // The data helper is this server's own worker, made current before an upload.
            self.refresh_helper(backend, cancelled)
                .map_err(why!(Error::DatasetUnavailable))?;
        }
        let observed = transfer_state(&request, payload, |query, body| {
            Self::dataset_exchange(backend, query, body, cancelled)
        })?;
        if let Some(receipt) = &observed.ready {
            receipt
                .bind(project, &backend.profile.target, &backend.profile.data_root)
                .map_err(why!(Error::DatasetUnavailable))?;
        }
        self.dataset_backend(project, executor)?;
        if backend.fingerprint()? != fingerprint {
            return Err(Error::DatasetUnavailable);
        }
        // Remote effects happen outside this short metadata critical section.
        // A late response can reuse a newer state but cannot roll it back.
        let _lock = self.lock()?;
        let state = if let Some(old) = self.data_read(project, backend, &request.asset_id())? {
            if old.validate_successor(&observed).is_ok() {
                observed
            } else if observed.validate_successor(&old).is_ok() {
                old
            } else {
                return Err(Error::DatasetUnavailable);
            }
        } else {
            observed
        };
        let name = Self::data_name(project, executor, &state.asset_id)?;
        let bytes = serde_json::to_vec(&state).map_err(why!(Error::DatasetUnavailable))?;
        self.slots
            .replace_regular(OsStr::new(&name), &bytes)
            .map_err(why!(Error::DatasetUnavailable))?;
        Ok(state)
    }

    fn dataset_exchange(
        backend: &Backend,
        request: &Request,
        payload: &[u8],
        cancelled: &AtomicBool,
    ) -> Result<Option<Vec<u8>>> {
        let mut frame =
            datasets::encode_request(request).map_err(why!(Error::DatasetUnavailable))?;
        match &request.command {
            Command::Part { bytes, .. } if *bytes == payload.len() as u64 => {}
            Command::Part { .. } => return Err(Error::DatasetUnavailable),
            _ if !payload.is_empty() => return Err(Error::DatasetUnavailable),
            _ => {}
        }
        frame.extend_from_slice(payload);
        let mut ssh = backend.ssh.clone();
        ssh.helper_config_path = backend
            .data_helper_config
            .clone()
            .ok_or(Error::DatasetUnavailable)?;
        ssh.budget.timeout = Duration::from_secs(match request.command {
            Command::Part { bytes, .. } => datasets::part_gateway_seconds(bytes),
            Command::Complete { .. } => 1200,
            Command::Status { .. } => 15,
            _ => 90,
        });
        ssh.validate().map_err(why!(Error::Configuration))?;
        let mut argv = ssh.argv();
        let index = argv
            .iter()
            .position(|arg| arg == "slurm-helper")
            .ok_or(Error::Configuration)?;
        argv[index] = "data-helper".into();
        let environment = ssh.environment();
        let outcome = process::execute(process::Request {
            argv: &argv,
            cwd: &ssh.local_cwd,
            environment: Environment::Replace(&environment),
            stdin: Input::Bytes(&frame),
            stdout: Capture::Memory {
                limit: datasets::MAX_METADATA + 4,
            },
            stderr: Capture::Memory { limit: 65536 },
            deadline: Instant::now() + ssh.budget.timeout,
            termination_grace: ssh.budget.termination_grace,
            drain_grace: ssh.budget.drain_grace,
            cancelled,
        })
        .map_err(why!(Error::DatasetUnavailable))?;
        // A lost SSH session can follow a durable write. Never mask an explicit
        // helper refusal, a cancelled operation or an incomplete send.
        if outcome.cancelled
            || !outcome.stdin_complete
            || cancelled.load(std::sync::atomic::Ordering::Relaxed)
            || outcome
                .exit_code
                .is_some_and(|code| code != 0 && code != 255)
        {
            return Err(Error::DatasetUnavailable);
        }
        if outcome.exit_code != Some(0)
            || outcome.timed_out
            || outcome.failure.is_some()
            || !outcome.stdout.complete
            || outcome.stdout.truncated
            || outcome.stdout.bytes.is_empty()
        {
            return Ok(None);
        }
        Ok(Some(outcome.stdout.bytes))
    }
}

// Only a missing reply permits one independent observation. Complete must
// still perform its tree checks, which a metadata read cannot establish.
fn transfer_state(
    request: &Request,
    payload: &[u8],
    mut exchange: impl FnMut(&Request, &[u8]) -> Result<Option<Vec<u8>>>,
) -> Result<State> {
    if let Some(frame) = exchange(request, payload)? {
        return datasets::decode_reply(&frame, request)
            .map(|reply| reply.state)
            .map_err(why!(Error::DatasetUnavailable));
    }
    if !matches!(
        request.command,
        Command::Begin { .. } | Command::Part { .. }
    ) {
        return Err(Error::DatasetUnavailable);
    }
    let status = Request {
        command: Command::Status {
            asset_id: request.asset_id(),
        },
        ..request.clone()
    };
    let frame = exchange(&status, &[])?.ok_or(Error::DatasetUnavailable)?;
    let state = datasets::decode_reply(&frame, &status)
        .map_err(why!(Error::DatasetUnavailable))?
        .state;
    let confirmed = match &request.command {
        Command::Begin { definition } => state.definition == *definition,
        Command::Part {
            number,
            sha256,
            bytes,
            ..
        } => {
            use sha2::{Digest, Sha256};
            state
                .parts
                .get(number)
                .is_some_and(|p| p.bytes == *bytes && p.sha256 == *sha256)
                && payload.len() as u64 == *bytes
                && format!("{:x}", Sha256::digest(payload)) == *sha256
        }
        _ => false,
    };
    confirmed.then_some(state).ok_or(Error::DatasetUnavailable)
}

#[cfg(test)]
mod recovery_tests {
    use super::*;
    use ml_exp_core::{
        artifacts::FileReceipt,
        multipart::{PART_BYTES, PartRecord},
    };
    use sha2::{Digest, Sha256};

    fn lost_reply(request: &Request, payload: &[u8], remote: &State) -> Result<State> {
        let mut calls = 0;
        let result = transfer_state(request, payload, |query, body| {
            calls += 1;
            if calls == 1 {
                assert_eq!(query, request);
                assert_eq!(body, payload);
                return Ok(None);
            }
            assert_eq!(calls, 2);
            assert_eq!(
                query.command,
                Command::Status {
                    asset_id: request.asset_id()
                }
            );
            assert_eq!(query.project, request.project);
            assert_eq!(query.target, request.target);
            assert!(body.is_empty());
            Ok(Some(
                datasets::encode_reply(&datasets::Reply {
                    version: 1,
                    request_sha256: query.digest().unwrap(),
                    state: remote.clone(),
                })
                .unwrap(),
            ))
        });
        assert_eq!(calls, 2);
        result
    }

    #[test]
    fn lost_begin_and_last_part_require_exact_remote_evidence() {
        let size = 1_u64 << 30;
        let definition = datasets::Definition {
            archive_bytes: size + 4,
            sha256: "1".repeat(64),
            files: vec![FileReceipt {
                path: "sample.bin".into(),
                bytes: size - 4096,
                sha256: "2".repeat(64),
            }],
        };
        let mut request = Request {
            version: 1,
            project: "sample".into(),
            target: helper::Target {
                backend_id: "batch".into(),
                profile_sha256: format!("sha256:{}", "3".repeat(64)),
                storage_scope: format!("sha256:{}", "4".repeat(64)),
            },
            command: Command::Begin {
                definition: definition.clone(),
            },
        };
        let initial =
            State::new(request.project.clone(), request.target.clone(), definition).unwrap();
        assert_eq!(lost_reply(&request, &[], &initial).unwrap(), initial);
        let mut foreign = initial.clone();
        foreign.project = "another".into();
        assert!(lost_reply(&request, &[], &foreign).is_err());

        let number = size / PART_BYTES;
        let sha256 = format!("{:x}", Sha256::digest(b"tail"));
        request.command = Command::Part {
            asset_id: initial.asset_id.clone(),
            number,
            sha256: sha256.clone(),
            bytes: 4,
        };
        let recorded = initial
            .record_part(number, PartRecord { sha256, bytes: 4 })
            .unwrap();
        assert!(lost_reply(&request, b"tail", &initial).is_err());
        assert!(lost_reply(&request, b"fail", &recorded).is_err());
        assert_eq!(lost_reply(&request, b"tail", &recorded).unwrap(), recorded);

        request.command = Command::Complete {
            asset_id: initial.asset_id,
        };
        let mut calls = 0;
        assert!(
            transfer_state(&request, &[], |_, _| {
                calls += 1;
                Ok(None)
            })
            .is_err()
        );
        assert_eq!(calls, 1);
    }
}
