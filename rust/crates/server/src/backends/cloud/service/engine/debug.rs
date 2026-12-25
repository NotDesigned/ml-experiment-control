//! Durable debug lifecycle. Every non-idempotent effect has a saved claim;
//! refresh observes that claim after response loss instead of creating again.
use super::*;
use ml_exp_core::cloud::debug as domain;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

mod lifecycle;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Definition {
    pub profile: domain::Profile,
    pub credentials_file: PathBuf,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    #[serde(default)]
    pub enabled: bool,
    pub max_active: usize,
    pub profiles: BTreeMap<String, Definition>,
}
pub struct Runtime {
    pub enabled: bool,
    max_active: usize,
    profiles: BTreeMap<String, (domain::Profile, Client)>,
}
impl Runtime {
    pub fn open(settings: Settings) -> cloud::Result<Self> {
        if settings.max_active == 0
            || settings.max_active > 16
            || settings.profiles.is_empty()
            || settings.profiles.len() > 64
        {
            return Err(cloud::Error::configuration());
        }
        let profiles = settings
            .profiles
            .into_iter()
            .map(|(name, d)| {
                ml_exp_core::identity::validate_id(&name)
                    .map_err(why!(cloud::Error::configuration()))?;
                d.profile
                    .validate()
                    .map_err(why!(cloud::Error::configuration()))?;
                let credentials = Credentials::load(&d.credentials_file)?;
                Ok((
                    name,
                    (
                        d.profile,
                        Client::new(credentials, Duration::from_secs(30))?,
                    ),
                ))
            })
            .collect::<cloud::Result<_>>()?;
        Ok(Self {
            enabled: settings.enabled,
            max_active: settings.max_active,
            profiles,
        })
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Saved {
    recipe: domain::Recipe,
    provider_id: Option<String>,
    claims: BTreeSet<String>,
    stop_requested: bool,
    delete_requested: bool,
    terminal: bool,
    network_clean: bool,
    deleted: bool,
    connection: Option<Value>,
    diagnostic: Option<String>,
    observed_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    create_rejection: Option<CreateRejection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    create_error: Option<cloud::FailureEvidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    provider_state: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    provider_message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_error: Option<OperationError>,
}
impl Saved {
    /// The provider read the last deletion and refused it. The same request gets the same
    /// answer, so only a person sends it again.
    fn delete_refused(&self) -> bool {
        self.last_error.as_ref().is_some_and(|error| {
            let status = error.response.http_status;
            error.operation == "DeleteInstance"
                && (400..500).contains(&status)
                && !ml_exp_core::retry::may_pass(status)
        })
    }
    /// DSW knows no machine of this name, four hours after the lease of a create whose reply
    /// was lost or refused. No request is on its way for that long, so none can still appear.
    fn never_created(&self, timestamp: i64) -> bool {
        self.provider_id.is_none()
            && self.claims.contains("create")
            && timestamp >= self.recipe.expires_at.saturating_add(4 * 3600)
    }
    fn needs_refresh(&self, timestamp: i64) -> bool {
        if self.deleted || self.delete_refused() {
            return false;
        }
        (self.delete_requested || !(self.terminal && self.network_clean))
            && (self.recipe.expires_at <= timestamp
                || self.stop_requested
                || self.delete_requested
                || self.terminal)
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OperationError {
    operation: String,
    response: cloud::FailureEvidence,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateRejection {
    code: String,
    http_status: u16,
}
impl CreateRejection {
    fn from_error(error: &cloud::Error) -> Option<Self> {
        // This is a positive DSW validation rejection, not a transport failure
        // or an absent lookup after a possibly accepted create.
        (error.http_status == Some(400) && error.code == "ValidationError").then(|| Self {
            code: error.code.clone(),
            http_status: 400,
        })
    }
}
/// The contract only the retired SenseCore debug profile issued.
const RETIRED_CONTRACT: &str = "native-debug-machine.v1";
fn name(id: &str) -> cloud::Result<String> {
    if id
        .strip_prefix("debug.")
        .is_none_or(|s| ml_exp_core::sources::validate_archive_digest(s).is_err())
    {
        return Err(cloud::Error::configuration());
    }
    Ok(format!("{id}.debug.json"))
}
impl Service {
    pub fn has_debug(&self) -> bool {
        self.debug.as_ref().is_some_and(|d| d.enabled)
    }
    fn debug_save(&self, record: &Saved) -> cloud::Result<()> {
        self.slots
            .replace_regular(
                OsStr::new(&name(&record.recipe.identity)?),
                &encode(record)?,
            )
            .map_err(io)
    }
    fn debug_load(&self, id: &str) -> cloud::Result<Saved> {
        let saved: Saved = serde_json::from_value(read(&self.slots, &name(id)?)?)
            .map_err(why!(cloud::Error::evidence()))?;
        if saved.recipe.contract == RETIRED_CONTRACT {
            return Err(super::authority::retired_backend());
        }
        let runtime = self
            .debug
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?;
        let (profile, _) = runtime
            .profiles
            .get(&saved.recipe.request.profile)
            .ok_or_else(cloud::Error::configuration)?;
        if saved.recipe.identity != id || profile.check_recipe(&saved.recipe).is_err() {
            return Err(cloud::Error::evidence());
        }
        if let Some(rejection) = &saved.create_rejection {
            if rejection.http_status != 400
                || rejection.code != "ValidationError"
                || saved.provider_id.is_some()
                || !saved.claims.contains("create")
                || !saved.terminal
                || !saved.network_clean
            {
                return Err(cloud::Error::evidence());
            }
        }
        Ok(saved)
    }
    fn debug_records(&self) -> cloud::Result<Vec<Saved>> {
        let mut records = Vec::new();
        for n in self.slots.entry_names().map_err(io)? {
            if let Some(id) = n.to_str().and_then(|s| s.strip_suffix(".debug.json")) {
                // A SenseCore machine stays on disk but is no longer listed or counted.
                match self.debug_load(id) {
                    Err(error) if error.code == super::authority::retired_backend().code => {}
                    loaded => records.push(loaded?),
                }
            }
        }
        Ok(records)
    }
    fn debug_view(record: &Saved) -> Value {
        let provider_status = domain::status(record.provider_state.as_deref(), record.terminal);
        let state = if record.deleted {
            "DELETED"
        } else if record.delete_requested {
            "DELETING"
        } else if record.create_rejection.is_some() {
            "FAILED"
        } else if record.terminal && record.network_clean {
            provider_status
        } else if record.stop_requested || record.terminal {
            "STOPPING"
        } else if record.connection.is_some() && provider_status == "RUNNING" {
            "RUNNING"
        } else if record.provider_id.is_some() {
            if provider_status == "QUEUED" {
                "QUEUED"
            } else {
                "STARTING"
            }
        } else {
            "RECONCILE_REQUIRED"
        };
        json!({"debug_id":record.recipe.identity,"profile":record.recipe.request.profile,"name":record.recipe.name,"provider_id":record.provider_id,
            "state":state,
            "resources":{"gpus":record.recipe.request.gpus,"cpus":record.recipe.request.cpus,"memory_gb":record.recipe.request.memory_gb},"expires_at":record.recipe.expires_at,
            "connection":record.connection.as_ref().filter(|_|state=="RUNNING"),"diagnostic":record.diagnostic,"provider_state":record.provider_state,"provider_message":record.provider_message,"create_rejection":record.create_rejection,"create_error":record.create_error,"last_error":record.last_error,"observed_at":record.observed_at,"confirmation":format!("STOP {}",record.recipe.identity),"retry_safe":false})
    }
    pub fn debug_list(&self) -> cloud::Result<Value> {
        let runtime = self
            .debug
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?;
        let profiles = runtime
            .profiles
            .keys()
            .map(|name| json!({"name":name,"provider":"pai_dsw","delete_supported":true}))
            .collect::<Vec<_>>();
        Ok(
            json!({"enabled":runtime.enabled,"profiles":profiles,"machines":self.debug_records()?.iter().map(Self::debug_view).collect::<Vec<_>>()}),
        )
    }
    pub fn debug_status(&self, id: &str) -> cloud::Result<Value> {
        Ok(Self::debug_view(&self.debug_load(id)?))
    }
    pub fn debug_create(&self, request: domain::Create, now: &str) -> cloud::Result<Value> {
        let lock = self.lock("debug.debug_create")?;
        let runtime = self
            .debug
            .as_ref()
            .filter(|d| d.enabled)
            .ok_or_else(cloud::Error::configuration)?;
        let (profile, _) = runtime
            .profiles
            .get(&request.profile)
            .ok_or_else(cloud::Error::configuration)?;
        let recipe = profile
            .recipe(request.clone(), now)
            .map_err(why!(cloud::Error::configuration()))?;
        let records = self.debug_records()?;
        if let Some(existing) = records
            .iter()
            .find(|r| r.recipe.request.request_id == request.request_id)
        {
            if existing.recipe.request != request
                || existing.recipe.profile_sha256 != recipe.profile_sha256
            {
                return Err(cloud::Error::evidence());
            }
            return Ok(Self::debug_view(existing));
        }
        if records
            .iter()
            .filter(|r| !(r.terminal && r.network_clean || r.deleted))
            .count()
            >= runtime.max_active
        {
            return Err(cloud::Error {
                code: "DEBUG_MACHINE_LIMIT".into(),
                http_status: Some(409),
                uncertain: false,
            });
        }
        let record = Saved {
            recipe,
            provider_id: None,
            claims: BTreeSet::new(),
            stop_requested: false,
            delete_requested: false,
            terminal: false,
            network_clean: true,
            deleted: false,
            connection: None,
            diagnostic: None,
            observed_at: None,
            create_rejection: None,
            create_error: None,
            provider_state: None,
            provider_message: None,
            last_error: None,
        };
        self.debug_save(&record)?;
        drop(lock);
        self.debug_refresh(&record.recipe.identity, now)
    }
    fn debug_lookup(
        profile: &domain::Profile,
        client: &Client,
        saved: &Saved,
    ) -> cloud::Result<Option<Value>> {
        let request = profile
            .get(&saved.recipe, saved.provider_id.as_deref())
            .map_err(why!(cloud::Error::configuration()))?;
        let result = client.call(&request, &AtomicBool::new(false));
        let value = match result {
            Ok(v) => v,
            Err(e) if e.http_status == Some(404) || e.code == "InstanceNotExistError" => {
                return Ok(None);
            }
            Err(e) => return Err(e),
        };
        if saved.provider_id.is_none() {
            let rows = value["Instances"]
                .as_array()
                .ok_or_else(cloud::Error::evidence)?;
            let total = value["TotalCount"]
                .as_u64()
                .ok_or_else(cloud::Error::evidence)?;
            if total != rows.len() as u64 || total > 100 {
                return Err(cloud::Error::evidence());
            }
            let matching = rows
                .iter()
                .filter(|r| r["InstanceName"] == saved.recipe.name)
                .collect::<Vec<_>>();
            if matching.len() > 1 {
                return Err(cloud::Error::evidence());
            }
            let Some(row) = matching.first() else {
                return Ok(None);
            };
            let id = row["InstanceId"]
                .as_str()
                .ok_or_else(cloud::Error::evidence)?;
            let value = client.call(
                &profile
                    .get(&saved.recipe, Some(id))
                    .map_err(why!(cloud::Error::configuration()))?,
                &AtomicBool::new(false),
            )?;
            profile
                .checked(&saved.recipe, None, &value)
                .map_err(why!(cloud::Error::evidence()))?;
            return Ok(Some(value));
        }
        profile
            .checked(&saved.recipe, saved.provider_id.as_deref(), &value)
            .map_err(why!(cloud::Error::evidence()))?;
        Ok(Some(value))
    }
    fn debug_call(
        &self,
        saved: &mut Saved,
        client: &Client,
        request: &ml_exp_core::cloud::Request,
    ) -> cloud::Result<Value> {
        let mut evidence = None;
        let result = client.call_observed(request, &AtomicBool::new(false), &mut |v| {
            evidence = Some(v);
        });
        if let Some(evidence) = evidence {
            if request.action == "CreateInstance" {
                saved.create_error = Some(evidence.clone());
            }
            saved.last_error = Some(OperationError {
                operation: request.action.clone(),
                response: evidence,
            });
            self.debug_save(saved)?;
        }
        result
    }
}

#[cfg(test)]
mod tests;
