//! One private deployment file selects existing independently approved configs.
//! Parsing grants no initialization or provider effects.
use serde::Deserialize;
use std::{
    collections::BTreeSet,
    net::SocketAddr,
    path::{Path, PathBuf},
};

#[derive(Debug, thiserror::Error)]
#[error("native deployment refused at {stage}; configuration and existing state were not reset")]
pub struct Error {
    pub stage: &'static str,
}
fn at(stage: &'static str) -> Error {
    Error { stage }
}

/// Safe local configuration facts. No credentials or private paths are returned.
#[derive(serde::Serialize)]
pub struct Check {
    pub configuration_valid: bool,
    pub provider_connectivity_checked: bool,
    pub registry_initialized: bool,
    pub projects: usize,
    pub executors: BTreeSet<String>,
    /// Valid settings that can still surprise an operator, as stable codes.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<&'static str>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub schema_version: u32,
    #[serde(default = "loopback")]
    pub bind: SocketAddr,
    pub token_file: PathBuf,
    pub read_config: PathBuf,
    pub submission_config: Option<PathBuf>,
    #[serde(default)]
    pub baremetal_config: Option<PathBuf>,
    pub cloud_config: Option<PathBuf>,
    pub tracking_config: Option<PathBuf>,
    #[serde(default)]
    pub project_lifecycle: bool,
    #[serde(default)]
    pub source_archives: bool,
    #[serde(default)]
    pub administration: bool,
}
fn loopback() -> SocketAddr {
    ([127, 0, 0, 1], 18765).into()
}
impl Settings {
    pub fn validate(&self) -> Result<(), crate::read_config::Error> {
        if self.schema_version != 1
            || std::iter::once(&self.token_file)
                .chain(std::iter::once(&self.read_config))
                .chain(self.submission_config.iter())
                .chain(self.baremetal_config.iter())
                .chain(self.cloud_config.iter())
                .chain(self.tracking_config.iter())
                .any(|p| {
                    !p.is_absolute()
                        || p.components().any(|c| {
                            matches!(
                                c,
                                std::path::Component::ParentDir | std::path::Component::CurDir
                            )
                        })
                })
            || !self.source_archives
                && (self.submission_config.is_some()
                    || self.baremetal_config.is_some()
                    || self.cloud_config.is_some()
                    || self.administration)
        {
            return Err(crate::read_config::Error);
        }
        Ok(())
    }
    pub fn from_json(bytes: &[u8]) -> Result<Self, crate::read_config::Error> {
        if bytes.len() > 64 * 1024 {
            return Err(crate::read_config::Error);
        }
        let mapping = ml_exp_core::json::mapping(bytes).map_err(why!(crate::read_config::Error))?;
        let value: Self = serde_json::from_value(serde_json::Value::Object(mapping))
            .map_err(why!(crate::read_config::Error))?;
        value.validate()?;
        Ok(value)
    }
    pub fn load(path: &Path) -> Result<Self, crate::read_config::Error> {
        Self::from_json(
            &ml_exp_io::read_private(path, 64 * 1024, true)
                .map_err(why!(crate::read_config::Error))?,
        )
    }

    /// Read private dependencies before any SDK/provider or initialization
    /// effects. Passing this check makes no claim about a remote connection.
    pub fn check(&self) -> Result<Check, Error> {
        self.validate().map_err(why!(at("deployment")))?;
        let reads = crate::read_config::load(&self.read_config).map_err(why!(at("read_config")))?;
        if crate::read_config::predates_restart(&reads.registry_root) {
            return Err(at(crate::read_config::PREDATES_RESTART));
        }
        // Checked before a deploy stops the running service.
        if crate::records::predates_compact_layout(&reads.registry_root) {
            return Err(at(crate::records::PREDATES_COMPACT_LAYOUT));
        }
        if !self.bind.ip().is_loopback() {
            return Err(at("loopback_bind"));
        }
        crate::Auth::load(&self.token_file)
            .map_err(why!(at("api_token"), "daemon token invalid"))?;
        if let Some(root) = &reads.projects_root {
            ml_exp_io::directory::Directory::open(root, false)
                .and_then(|directory| directory.require_private())
                .map_err(why!(at("projects_root")))?;
        }
        for project in &reads.projects {
            let parent = ml_exp_io::directory::Directory::open(
                project
                    .project_file
                    .parent()
                    .ok_or_else(|| at("project_definition"))?,
                false,
            )
            .map_err(why!(at("project_definition")))?;
            let bytes = parent
                .read_regular(
                    project
                        .project_file
                        .file_name()
                        .ok_or_else(|| at("project_definition"))?,
                    4 * 1024 * 1024,
                )
                .map_err(why!(at("project_definition")))?;
            let mapping =
                ml_exp_core::json::mapping(&bytes).map_err(why!(at("project_definition")))?;
            let definition = ml_exp_core::projects::ProjectDefinition::from_value(
                &serde_json::Value::Object(mapping),
            )
            .map_err(why!(at("project_definition")))?;
            if definition.project() != project.project {
                return Err(at("project_definition"));
            }
            for root in &project.run_roots {
                ml_exp_io::directory::Directory::open(root, false)
                    .map_err(why!(at("project_run_root")))?;
            }
        }
        let mut executors = BTreeSet::new();
        for (stage, ssh_stage, maybe_path) in [
            ("slurm_config", "slurm_ssh", &self.submission_config),
            ("baremetal_config", "baremetal_ssh", &self.baremetal_config),
        ] {
            if let Some(path) = maybe_path {
                let loaded =
                    crate::backends::slurm::service::config::load(path).map_err(why!(at(stage)))?;
                for backend in loaded.backends {
                    if !executors.insert(backend.profile.target.backend_id.clone()) {
                        return Err(at("duplicate_executor"));
                    }
                    for path in [&backend.ssh.config_file, &backend.ssh.known_hosts_file] {
                        ml_exp_io::read_private(path, 1024 * 1024, true)
                            .map_err(why!(at(ssh_stage)))?;
                    }
                    if let (Some(bin), Some(sha)) = (&backend.worker_binary, &backend.worker_sha256)
                    {
                        let mut file =
                            std::fs::File::open(bin).map_err(why!(at("baremetal_worker")))?;
                        let (actual, _) = ml_exp_io::artifacts::hash(&mut file)
                            .map_err(why!(at("baremetal_worker")))?;
                        if format!("sha256:{actual}") != *sha {
                            return Err(at("baremetal_worker"));
                        }
                    }
                }
            }
        }
        if let Some(path) = &self.cloud_config {
            let cloud = crate::backends::cloud::service::Settings::load(path).map_err(|error| {
                crate::why::record(file!(), line!(), &error);
                at(
                    if error.code == crate::backends::cloud::service::RUN_CREATION_REQUIRES_EXCHANGE
                    {
                        "cloud_run_creation_requires_exchange"
                    } else if error.code == crate::backends::cloud::service::BACKEND_RETIRED {
                        "cloud_backend_retired"
                    } else {
                        "cloud_config"
                    },
                )
            })?;
            for backend in &cloud.backends {
                if !executors.insert(backend.executor.clone()) {
                    return Err(at("duplicate_executor"));
                }
            }
            cloud.check_references().map_err(|error| {
                at(match error.code.as_str() {
                    "CLOUD_PROVIDER_CREDENTIALS_INVALID" => "cloud_provider_credentials",
                    "CLOUD_REGISTRY_AUTH_INVALID" => "cloud_registry_auth",
                    "CLOUD_EXCHANGE_CONFIGURATION_INVALID" => "cloud_exchange_configuration",
                    "CLOUD_OBJECTS_CONFIGURATION_INVALID" => "cloud_object_storage",
                    "CLOUD_BUILDER_CONFIGURATION_INVALID" => "cloud_builder_configuration",
                    "CLOUD_DEBUG_CONFIGURATION_INVALID" => "cloud_debug_configuration",
                    _ => "cloud_dependencies",
                })
            })?;
        }
        let mut warnings = Vec::new();
        if let Some(path) = &self.tracking_config {
            let settings =
                crate::tracking::Settings::load(path).map_err(why!(at("tracking_config")))?;
            settings
                .check_references()
                .map_err(why!(at("tracking_config")))?;
            // The server then asks W&B once when it starts. If that fails, every Run it
            // creates has W&B disabled for good.
            if settings.wandb.is_some_and(|wandb| {
                wandb.enabled && wandb.entity.as_deref().is_none_or(str::is_empty)
            }) {
                warnings.push("WANDB_ENTITY_NOT_SET");
            }
        }
        let parent = ml_exp_io::directory::Directory::open(
            reads
                .registry_root
                .parent()
                .ok_or_else(|| at("registry_parent"))?,
            false,
        )
        .map_err(why!(at("registry_parent")))?;
        let exists = parent
            .entry_exists(
                reads
                    .registry_root
                    .file_name()
                    .ok_or_else(|| at("registry_parent"))?,
            )
            .map_err(why!(at("registry_parent")))?;
        let registry_initialized =
            exists && crate::read_config::workspace(&reads.registry_root).is_ok();
        if exists && !registry_initialized {
            return Err(at("existing_non_native_registry"));
        }
        // A start opens these stores and never makes one, so it would fail on a backend that
        // was configured after the registry was initialized.
        if registry_initialized {
            let registry = ml_exp_io::directory::Directory::open(&reads.registry_root, false)
                .map_err(why!(at("registry")))?;
            let slurm = self.submission_config.is_some() || self.baremetal_config.is_some();
            for (configured, store, missing) in [
                (slurm, "submissions", "slurm_store_not_initialized"),
                (
                    self.cloud_config.is_some(),
                    "cloud-submissions",
                    "cloud_store_not_initialized",
                ),
                (
                    self.administration,
                    "administration",
                    "administration_store_not_initialized",
                ),
            ] {
                if configured
                    && !registry
                        .entry_exists(store.as_ref())
                        .map_err(why!(at("registry")))?
                {
                    return Err(at(missing));
                }
            }
        }
        Ok(Check {
            configuration_valid: true,
            provider_connectivity_checked: false,
            registry_initialized,
            projects: reads.projects.len(),
            executors,
            warnings,
        })
    }

    /// Bootstrap one entirely new registry. A repeated or partial bootstrap is
    /// refused, never repaired or erased. Existing granular commands remain
    /// available for an operator to inspect and finish a partial initialization.
    pub fn initialize(&self) -> Result<serde_json::Value, Error> {
        let checked = self.check()?;
        if checked.registry_initialized {
            return Err(at("registry_already_exists"));
        }
        let reads = crate::read_config::load(&self.read_config).map_err(why!(at("read_config")))?;
        // A new registry would discover whatever Runs an old root holds. Names only.
        for root in reads.projects.iter().flat_map(|p| &p.run_roots) {
            let names = ml_exp_io::directory::Directory::open(root, false)
                .and_then(|directory| directory.entry_names())
                .map_err(why!(at("project_run_root")))?;
            if !names.is_empty() {
                return Err(at("project_run_root_not_empty"));
            }
        }
        let workspace = crate::read_config::initialize(&reads.registry_root)
            .map_err(why!(at("registry_creation")))?;
        let mut stores = vec!["registry"];
        if self.project_lifecycle {
            let (now, identity) =
                crate::projects::transition_context().map_err(why!(at("project_lifecycle")))?;
            crate::projects::Service::initialize(&reads, &now, &identity)
                .map_err(why!(at("project_lifecycle")))?;
            stores.push("project_lifecycle");
        }
        if self.source_archives {
            crate::sources::Service::initialize(&reads).map_err(why!(at("source_archives")))?;
            stores.push("source_archives");
        }
        if self.submission_config.is_some() || self.baremetal_config.is_some() {
            crate::backends::slurm::service::Service::initialize(&reads)
                .map_err(why!(at("slurm_namespace")))?;
            stores.push("slurm");
        }
        if self.cloud_config.is_some() {
            crate::backends::cloud::service::Service::initialize(&reads)
                .map_err(why!(at("cloud_namespace")))?;
            stores.push("cloud");
        }
        if self.administration {
            crate::administration::Service::initialize(&reads)
                .map_err(why!(at("administration")))?;
            stores.push("administration");
        }
        Ok(
            serde_json::json!({"initialized":true,"workspace_id":workspace,"stores":stores,"provider_jobs_created":0}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn deployment_config_keeps_effects_explicit_and_paths_absolute() {
        let base = json!({"schema_version":1,"token_file":"/private/token","read_config":"/private/reads.json"});
        let parse = |v: &serde_json::Value| Settings::from_json(&serde_json::to_vec(v).unwrap());
        let s = parse(&base).unwrap();
        assert_eq!(s.bind, loopback());
        assert!(!s.source_archives && !s.project_lifecycle && !s.administration);
        for (field, value) in [
            ("token_file", json!("relative")),
            ("read_config", json!("/private/../reads.json")),
            ("cloud_config", json!("/private/cloud.json")),
            ("source_archives", json!("true")),
            ("schema_version", json!(2)),
            ("password", json!("never inline secrets")),
        ] {
            let mut v = base.clone();
            v[field] = value;
            assert!(parse(&v).is_err(), "{field}");
        }
        let mut v = base;
        v["source_archives"] = json!(true);
        v["cloud_config"] = json!("/private/cloud.json");
        assert!(parse(&v).is_ok());
        assert!(Settings::from_json(br#"{"schema_version":1,"schema_version":1}"#).is_err());
        Settings::from_json(include_bytes!("../../../deploy/server.example.json")).unwrap();
        crate::read_config::Settings::from_json(include_bytes!(
            "../../../deploy/reads.example.json"
        ))
        .unwrap();
        crate::backends::cloud::service::Settings::from_slice(include_bytes!(
            "../../../deploy/pai.example.json"
        ))
        .unwrap();
        // SenseCore support was removed: any profile that still names it is refused
        // with its own code, whichever role it has.
        let pai: serde_json::Value =
            serde_json::from_slice(include_bytes!("../../../deploy/pai.example.json")).unwrap();
        let retired = json!({"provider":"sensecore"});
        for field in ["profile", "collector", "data_copier"] {
            let mut config = pai.clone();
            config["backends"][0][field] = retired.clone();
            let refused = crate::backends::cloud::service::Settings::from_slice(
                &config.to_string().into_bytes(),
            )
            .err()
            .unwrap();
            assert_eq!(
                refused.code,
                crate::backends::cloud::service::BACKEND_RETIRED,
                "{field}"
            );
        }
        let mut config = pai;
        config["debug"] = json!({"max_active":1,"profiles":{"retired":{
            "profile":{"provider":"sensecore_cci"},"credentials_file":"/private/retired.json"}}});
        let refused =
            crate::backends::cloud::service::Settings::from_slice(&config.to_string().into_bytes())
                .err()
                .unwrap();
        assert_eq!(
            refused.code,
            crate::backends::cloud::service::BACKEND_RETIRED
        );
        crate::backends::slurm::service::config::Settings::from_slice(include_bytes!(
            "../../../deploy/slurm.example.json"
        ))
        .unwrap()
        .into_backends()
        .unwrap();
        let bm = crate::backends::slurm::service::config::Settings::from_slice(include_bytes!(
            "../../../deploy/baremetal-ascend.example.json"
        ))
        .unwrap()
        .into_backends()
        .unwrap();
        assert_eq!(bm.backends.len(), 1);
        assert!(bm.backends[0].profile.kind.is_baremetal());
        assert_eq!(bm.backends[0].device_model.as_deref(), Some("Ascend950DT"));
    }
}
