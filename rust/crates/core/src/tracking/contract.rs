use std::collections::BTreeSet;

use super::{Error, Result};
use crate::canonical;
use serde_json::{Value, json};

/// A missing preparation option stays absent from the intent JSON; an explicitly
/// supplied false must remain present and override the server default.
#[derive(Clone, Debug, PartialEq)]
pub struct WandbOptions {
    pub enabled: bool,
    pub preparation_enabled: Option<bool>,
    pub entity: Option<String>,
    pub project: Option<String>,
    pub resume_from: Option<String>,
    /// Optional W&B mirroring tier (`"off"`, `"on_metric"`, or `"always"`).
    pub mirror: Option<String>,
    /// Explicitly start a fresh W&B Run instead of inheriting parent `wandb_id` on continuation/fork.
    pub fork_new_run: bool,
}
impl Default for WandbOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            preparation_enabled: None,
            entity: None,
            project: None,
            resume_from: None,
            mirror: None,
            fork_new_run: false,
        }
    }
}

/// Normalize flexible `wandb_mirror` strings into `"off"`, `"on_metric"`, or `"always"`.
pub fn parse_wandb_mirror(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "false" | "0" | "disabled" => Some("off"),
        "on_metric" | "on-metric" | "metrics" | "metric" | "non_empty" | "non-empty" => {
            Some("on_metric")
        }
        "always" | "on" | "all" | "true" | "1" => Some("always"),
        _ => None,
    }
}
impl serde::Serialize for WandbOptions {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        self.to_value().serialize(serializer)
    }
}
impl<'de> serde::Deserialize<'de> for WandbOptions {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let value = <Value as serde::Deserialize>::deserialize(deserializer)?;
        Self::from_value(&value).map_err(serde::de::Error::custom)
    }
}
fn boolean(value: &Value) -> Result<bool> {
    match value {
        Value::Bool(value) => Ok(*value),
        Value::Number(value) => match value.as_f64() {
            Some(0.0) => Ok(false),
            Some(1.0) => Ok(true),
            _ => Err(Error::Contract("boolean")),
        },
        Value::String(value) => match value.to_ascii_lowercase().as_str() {
            "0" | "off" | "f" | "false" | "n" | "no" => Ok(false),
            "1" | "on" | "t" | "true" | "y" | "yes" => Ok(true),
            _ => Err(Error::Contract("boolean")),
        },
        _ => Err(Error::Contract("boolean")),
    }
}
fn target(value: Option<&Value>) -> Result<Option<String>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value))
            if !value.is_empty()
                && value.len() <= 128
                && value
                    .bytes()
                    .enumerate()
                    .all(|(i, c)| c.is_ascii_alphanumeric() || i > 0 && b"_.-".contains(&c)) =>
        {
            Ok(Some(value.clone()))
        }
        _ => Err(Error::Contract("entity/project identifier")),
    }
}
impl WandbOptions {
    pub fn from_value(value: &Value) -> Result<Self> {
        let object = value.as_object().ok_or(Error::Contract("options object"))?;
        if object.keys().any(|key| {
            ![
                "enabled",
                "preparation_enabled",
                "entity",
                "project",
                "resume_from",
                "mirror",
                "new_run",
            ]
            .contains(&key.as_str())
        }) {
            return Err(Error::Contract("unknown option"));
        }
        let preparation_enabled = object
            .get("preparation_enabled")
            .map(|value| {
                value
                    .as_bool()
                    .ok_or(Error::Contract("strict preparation boolean"))
            })
            .transpose()?;
        let resume_from = match object.get("resume_from") {
            None | Some(Value::Null) => None,
            Some(Value::String(run)) => {
                crate::identity::validate_id(run)
                    .map_err(|_| Error::Contract("resume_from run identifier"))?;
                Some(run.clone())
            }
            _ => return Err(Error::Contract("resume_from run identifier")),
        };
        let mirror = match object.get("mirror") {
            None | Some(Value::Null) => None,
            Some(Value::String(raw)) => Some(
                parse_wandb_mirror(raw)
                    .ok_or(Error::Contract("wandb mirror mode"))?
                    .to_owned(),
            ),
            _ => return Err(Error::Contract("wandb mirror mode")),
        };
        let fork_new_run = object
            .get("new_run")
            .map(boolean)
            .transpose()?
            .unwrap_or(false);
        let mut enabled = object
            .get("enabled")
            .map(boolean)
            .transpose()?
            .unwrap_or(true);
        if mirror.as_deref() == Some("off") {
            enabled = false;
        }
        Ok(Self {
            enabled,
            preparation_enabled,
            entity: target(object.get("entity"))?,
            project: target(object.get("project"))?,
            resume_from,
            mirror,
            fork_new_run,
        })
    }
    pub fn to_value(&self) -> Value {
        let mut value = json!({"enabled":self.enabled,"entity":self.entity,"project":self.project});
        if let Some(preparation) = self.preparation_enabled {
            value["preparation_enabled"] = json!(preparation);
        }
        if let Some(ref resume_from) = self.resume_from {
            value["resume_from"] = json!(resume_from);
        }
        if let Some(ref mirror) = self.mirror {
            value["mirror"] = json!(mirror);
        }
        if self.fork_new_run {
            value["new_run"] = json!(true);
        }
        value
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MlflowOptions {
    pub enabled: bool,
    pub experiment: Option<String>,
}
impl Default for MlflowOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            experiment: None,
        }
    }
}
impl serde::Serialize for MlflowOptions {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        self.to_value().serialize(serializer)
    }
}
impl<'de> serde::Deserialize<'de> for MlflowOptions {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let value = <Value as serde::Deserialize>::deserialize(deserializer)?;
        Self::from_value(&value).map_err(serde::de::Error::custom)
    }
}
fn experiment_name(value: Option<&Value>) -> Result<Option<String>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value))
            if !value.is_empty()
                && value.chars().count() <= 250
                && value.trim() == value
                && !value.chars().any(char::is_control) =>
        {
            Ok(Some(value.clone()))
        }
        _ => Err(Error::Contract("MLflow experiment name")),
    }
}
impl MlflowOptions {
    pub fn from_value(value: &Value) -> Result<Self> {
        let object = value.as_object().ok_or(Error::Contract("options object"))?;
        if object
            .keys()
            .any(|key| !["enabled", "experiment"].contains(&key.as_str()))
        {
            return Err(Error::Contract("unknown option"));
        }
        Ok(Self {
            enabled: object
                .get("enabled")
                .map(boolean)
                .transpose()?
                .unwrap_or(true),
            experiment: experiment_name(object.get("experiment"))?,
        })
    }
    pub fn to_value(&self) -> Value {
        json!({"enabled":self.enabled,"experiment":self.experiment})
    }
}

/// Validation-only request data. It intentionally has no Debug or Serialize
/// implementation; accessing a credential requires an explicit accessor. The
/// effect owner, rather than core, decides whether/where to store the secret.
#[derive(Clone)]
pub struct WandbSettings {
    pub options: WandbOptions,
    pub clear_credentials: bool,
    api_key: Option<String>,
    provided: BTreeSet<String>,
}
fn key_whitespace(value: char) -> bool {
    matches!(value,'\t'..='\r'|'\u{1c}'..='\u{20}'|'\u{85}'|'\u{a0}'|'\u{1680}'|'\u{2000}'..='\u{200a}'|'\u{2028}'|'\u{2029}'|'\u{202f}'|'\u{205f}'|'\u{3000}')
}
impl WandbSettings {
    pub fn from_value(value: &Value) -> Result<Self> {
        let object = value
            .as_object()
            .ok_or(Error::Contract("settings object"))?;
        if object.keys().any(|key| {
            ![
                "enabled",
                "preparation_enabled",
                "entity",
                "project",
                "api_key",
                "clear_credentials",
            ]
            .contains(&key.as_str())
        }) {
            return Err(Error::Contract("unknown setting"));
        }
        let mut options = object.clone();
        options.remove("api_key");
        options.remove("clear_credentials");
        let api_key = match object.get("api_key") {
            None | Some(Value::Null) => None,
            Some(Value::String(key))
                if (1..=512).contains(&key.chars().count())
                    && !key.chars().any(|c| c < '!' || key_whitespace(c)) =>
            {
                Some(key.clone())
            }
            _ => return Err(Error::Contract("private API key")),
        };
        Ok(Self {
            options: WandbOptions::from_value(&Value::Object(options))?,
            clear_credentials: object
                .get("clear_credentials")
                .map(boolean)
                .transpose()?
                .unwrap_or(false),
            api_key,
            provided: object.keys().cloned().collect(),
        })
    }
    pub fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }
    pub fn provided(&self, field: &str) -> bool {
        self.provided.contains(field)
    }
}

/// Already validated server settings without any credential material. SDK/network
/// availability is deliberately absent: it must not rewrite a frozen opt-in route.
#[derive(Clone, Debug, PartialEq)]
pub struct RoutingSettings {
    pub enabled: bool,
    pub preparation_enabled: bool,
    pub credentials_configured: bool,
    pub resolved_entity: Option<String>,
    pub project: Option<String>,
    /// Present only when the operator configured MLflow. Absent, every route is
    /// exactly what it was before MLflow support.
    pub mlflow: Option<MlflowRouting>,
}
impl Default for RoutingSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            preparation_enabled: false,
            credentials_configured: false,
            resolved_entity: None,
            project: None,
            mlflow: None,
        }
    }
}

/// Server MLflow defaults without credentials or the server address. A Run
/// freezes the decision and the experiment name, as it freezes its W&B route.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MlflowRouting {
    pub enabled: bool,
    pub experiment_prefix: String,
    /// When set, only these ML-Expd projects publish to MLflow.
    pub projects: Option<BTreeSet<String>>,
}
/// The frozen MLflow part of a Run's route: one MLflow experiment per project
/// unless the request overrides `experiment`.
pub fn mlflow_route_with(
    options: Option<&MlflowOptions>,
    settings: &MlflowRouting,
    project: &str,
) -> Value {
    let default = MlflowOptions::default();
    let options = options.unwrap_or(&default);
    let experiment = options
        .experiment
        .as_deref()
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("{}{project}", settings.experiment_prefix));
    let reason = if !options.enabled {
        Some("DISABLED_BY_REQUEST")
    } else if !settings.enabled {
        Some("DISABLED_BY_SERVER")
    } else if settings
        .projects
        .as_ref()
        .is_some_and(|projects| !projects.contains(project))
    {
        Some("PROJECT_NOT_SELECTED")
    } else {
        None
    };
    json!({"enabled":reason.is_none(),"reason":reason,"experiment":experiment})
}
pub fn mlflow_route(settings: &MlflowRouting, project: &str) -> Value {
    mlflow_route_with(None, settings, project)
}
pub fn resolve_routes(
    options: Option<&WandbOptions>,
    mlflow: Option<&MlflowOptions>,
    settings: &RoutingSettings,
    project: &str,
) -> Value {
    let default = WandbOptions::default();
    let options = options.unwrap_or(&default);
    let entity = options
        .entity
        .as_ref()
        .filter(|value| !value.is_empty())
        .or(settings.resolved_entity.as_ref());
    let effective_enabled = options.enabled && options.mirror.as_deref() != Some("off");
    let reason = if !effective_enabled {
        Some("DISABLED_BY_REQUEST")
    } else if !settings.enabled {
        Some("DISABLED_BY_SERVER")
    } else if !settings.credentials_configured {
        Some("CREDENTIALS_NOT_CONFIGURED")
    } else if entity.is_none_or(|value| value.is_empty()) {
        Some("DEFAULT_ENTITY_UNAVAILABLE")
    } else {
        None
    };
    let mut route = json!({"requested":effective_enabled,"enabled":reason.is_none(),"reason":reason,"entity":entity,"project":options.project.as_deref().filter(|value|!value.is_empty()).or(settings.project.as_deref().filter(|value|!value.is_empty())).unwrap_or(project)});
    if let Some(ref mirror) = options.mirror {
        if mirror != "off" {
            route["mirror"] = json!(mirror);
        }
    }
    // W&B options never change the MLflow decision: each destination stands alone.
    if let Some(server_mlflow) = &settings.mlflow {
        route["mlflow"] = mlflow_route_with(mlflow, server_mlflow, project);
    } else if let Some(requested) = mlflow {
        let experiment = requested
            .experiment
            .as_deref()
            .filter(|value| !value.is_empty())
            .unwrap_or(project);
        let reason = if requested.enabled {
            "CREDENTIALS_NOT_CONFIGURED"
        } else {
            "DISABLED_BY_REQUEST"
        };
        route["mlflow"] = json!({"enabled":false,"reason":reason,"experiment":experiment});
    }
    route
}
pub fn resolve(options: Option<&WandbOptions>, settings: &RoutingSettings, project: &str) -> Value {
    resolve_routes(options, None, settings, project)
}
pub fn resolve_preparation(
    options: Option<&WandbOptions>,
    settings: &RoutingSettings,
    project: &str,
) -> Value {
    let selected = WandbOptions {
        enabled: options
            .and_then(|v| v.preparation_enabled)
            .unwrap_or(settings.preparation_enabled),
        preparation_enabled: None,
        entity: options.and_then(|v| v.entity.clone()),
        project: options.and_then(|v| v.project.clone()),
        resume_from: None,
        mirror: None,
        fork_new_run: false,
    };
    // A preparation Run is build and data progress, never an MLflow run.
    let mut route = resolve(Some(&selected), settings, project);
    if let Some(route) = route.as_object_mut() {
        route.remove("mlflow");
    }
    route
}

pub fn finite_parameters(value: &Value) -> Result<&Value> {
    if !value.is_null() {
        canonical::bytes(value)?;
    }
    Ok(value)
}
