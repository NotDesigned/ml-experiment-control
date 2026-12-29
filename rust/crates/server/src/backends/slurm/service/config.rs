//! Trusted operator configuration; clients never supply SSH commands or image
//! materialization receipts. Parsing is pure and opening files is explicit.
use super::{Backend, Error};
use crate::backends::slurm::{Budget, Ssh, SshConfig};
use ml_exp_core::first_submission::native::{Profile, Runtime};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Duration,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub schema_version: u32,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub allow_run_creation: bool,
    #[serde(default)]
    pub polling: ml_exp_core::polling::Policy,
    pub backends: Vec<Definition>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Definition {
    pub profile: Profile,
    pub ssh: Ssh,
    pub runtimes: BTreeMap<String, Runtime>,
    #[serde(default)]
    pub data_helper_config: Option<String>,
    #[serde(default)]
    pub script_preparation: bool,
    /// Where the server places workers and code on shared storage. Without it, jobs
    /// run the worker in their image and code stays in the image.
    #[serde(default)]
    pub delivery: Option<ml_exp_core::slurm::delivery::Settings>,
    /// Optional per-backend worker binary (e.g. `aarch64-unknown-linux-musl` for
    /// ARM64 Ascend bare-metal hosts) and its pinned `sha256:<64hex>` digest.
    #[serde(default)]
    pub worker_binary: Option<PathBuf>,
    #[serde(default)]
    pub worker_sha256: Option<String>,
    /// Optional metadata advertised in `GET /api/executors`.
    #[serde(default)]
    pub platform: Option<String>,
    #[serde(default)]
    pub accelerator: Option<String>,
    #[serde(default)]
    pub device_model: Option<String>,
    #[serde(default)]
    pub default_runtime: Option<String>,
    /// Pre-staged read-only shared datasets available on this executor (surfaced in `ml-exp data ls --shared` and `--preflight`).
    #[serde(default)]
    pub shared_datasets: Vec<ml_exp_core::datasets::SharedDataset>,
}
pub(in crate::backends::slurm) const MAX_SSH_TIMEOUT_SECONDS: u32 = 90;

impl Settings {
    pub fn from_slice(bytes: &[u8]) -> Result<Self, Error> {
        // The shared parser rejects duplicate keys before typed deserialization.
        let value = ml_exp_core::json::mapping(bytes).map_err(why!(Error::Configuration))?;
        let settings: Self = serde_json::from_value(serde_json::Value::Object(value))
            .map_err(why!(Error::Configuration))?;
        if settings.schema_version != 1
            || !settings.polling.validate()
            || settings.backends.is_empty()
            || settings.backends.len() > 64
        {
            return Err(Error::Configuration);
        }
        Ok(settings)
    }
    pub fn into_backends(self) -> Result<Loaded, Error> {
        let enabled = self.enabled;
        let creation = self.allow_run_creation;
        let backends = self
            .backends
            .into_iter()
            .map(|definition| {
                let ssh = definition.ssh;
                if !(1..=MAX_SSH_TIMEOUT_SECONDS).contains(&ssh.timeout_seconds)
                    || ssh.connect_timeout_seconds > ssh.timeout_seconds
                {
                    return Err(Error::Configuration);
                }
                let backend = Backend {
                    ssh: SshConfig {
                        target: definition.profile.target.clone(),
                        ssh_binary: ssh.binary,
                        config_file: ssh.config_file,
                        known_hosts_file: ssh.known_hosts_file,
                        target_alias: definition.profile.ssh_alias.clone(),
                        helper_path: ssh.helper_path,
                        helper_config_path: ssh.helper_config_path,
                        local_cwd: ssh.local_cwd,
                        agent_socket: ssh.agent_socket,
                        budget: Budget {
                            timeout: Duration::from_secs(ssh.timeout_seconds.into()),
                            connect_timeout_seconds: ssh.connect_timeout_seconds,
                            termination_grace: Duration::from_secs(2),
                            drain_grace: Duration::from_secs(2),
                        },
                    },
                    profile: definition.profile,
                    runtimes: definition.runtimes,
                    data_helper_config: definition.data_helper_config,
                    script_preparation: definition.script_preparation,
                    delivery: definition.delivery,
                    worker_binary: definition.worker_binary,
                    worker_sha256: definition.worker_sha256,
                    platform: definition.platform,
                    accelerator: definition.accelerator,
                    device_model: definition.device_model,
                    default_runtime: definition.default_runtime,
                    shared_datasets: definition.shared_datasets,
                };
                backend.validate()?;
                Ok(backend)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(Loaded {
            enabled,
            creation,
            backends,
            polling: self.polling,
        })
    }
}
pub struct Loaded {
    pub enabled: bool,
    pub creation: bool,
    pub backends: Vec<Backend>,
    pub polling: ml_exp_core::polling::Policy,
}
impl Loaded {
    pub fn merge(mut self, other: Loaded) -> Result<Loaded, Error> {
        let mut ids: std::collections::BTreeSet<String> = self
            .backends
            .iter()
            .map(|b| b.profile.target.backend_id.clone())
            .collect();
        for b in other.backends {
            if !ids.insert(b.profile.target.backend_id.clone()) {
                return Err(Error::Configuration);
            }
            self.backends.push(b);
        }
        self.enabled = self.enabled || other.enabled;
        self.creation = self.creation || other.creation;
        if !self.polling.enabled && other.polling.enabled {
            self.polling = other.polling;
        }
        Ok(self)
    }
}
pub fn load(path: &Path) -> Result<Loaded, Error> {
    let bytes =
        ml_exp_io::read_private(path, 4 * 1024 * 1024, true).map_err(why!(Error::Configuration))?;
    Settings::from_slice(&bytes)?.into_backends()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strict_operator_configuration_refuses_unknown_duplicate_and_invalid_bounds() {
        for bytes in [
            br#"{"schema_version":1,"schema_version":1,"backends":[]}"#.as_slice(),
            br#"{"schema_version":1,"backends":[],"shell":"unsafe"}"#,
            br#"{"schema_version":2,"backends":[]}"#,
            br#"{"schema_version":1,"backends":[]}"#,
        ] {
            assert!(Settings::from_slice(bytes).is_err());
        }
    }
}
