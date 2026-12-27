//! Pure shared-storage admission for a frozen Slurm Attempt. No pathname is
//! opened and no directory is created here; the helper supplies those effects.
use super::{ExecutionConfig, JobSpec, Resources, SlurmConfig, Storage, absolute_path, helper};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Only the server can supply this receipt, never the creation request.
/// Its presence switches the launch to a private restored copy. The source
/// state_root stays in the signed checkpoint identity and is never opened.
pub const ARCHIVE: &str = "native_checkpoint_archive";
pub const RECEIVE: &str = "slurm-restore";
pub const RESTORED: &str = "ML_EXPD_SLURM_RESTORE=VERIFIED";
pub const TRANSFER_LIMIT: u64 = 16 * 1024 * 1024;

/// Ephemeral SSH stdin only. Contains presigned URLs, never log or persist it.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transfer {
    pub runs_root: String,
    pub scope: helper::Scope,
    pub document: Value,
    pub receipt: crate::checkpoints::archive::Receipt,
    pub urls: Vec<String>,
}

/// Ephemeral gateway requests. A scan has no OSS access. Only an already
/// registered document can be sent with tightly scoped PUT capabilities.
pub const CHECKPOINT_SYNC: &str = "slurm-checkpoint-sync";
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum CheckpointSync {
    Reclaim(Box<Reclaim>),
    Scan {
        state_root: String,
        pattern: String,
        registered: std::collections::BTreeSet<String>,
        next_step: u64,
    },
    Upload {
        document: Value,
        urls: Vec<String>,
        headers: Value,
    },
    /// Only for the current worker of a server. The one that a Run froze may not know it.
    StateFiles(Box<StateFiles>),
}

/// Asks for the files of an ended Attempt's state/ that no archive covers. The answer is
/// `Idle` for none, `Ready` with one manifest of them all, or `Protected` when one of them
/// cannot have a copy.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateFiles {
    pub state_root: String,
    pub pattern: String,
    pub archives: Vec<(Value, crate::checkpoints::archive::Receipt)>,
}
/// More than this is no leftover of a program, and a person decides about it.
pub const STATE_FILES_LIMIT: usize = 1000;
pub const STATE_FILES_BYTES: u64 = 1 << 30;

/// The document of those files. It has the form of a checkpoint, so that every worker can
/// copy and remove its files, but no registry lists it and nothing resumes from it.
pub fn state_files_document(
    context: &crate::checkpoints::Context,
    ready: &Value,
) -> crate::checkpoints::Result<Value> {
    let mut document = crate::checkpoints::document(context, ready)?;
    document["status"] = "REGISTERED".into();
    Ok(document)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum SyncResult {
    Reclaimed {
        request_id: String,
        removed_bytes: u64,
    },
    Protected,
    Idle,
    /// A registered file no longer exists. Nothing was uploaded.
    Vanished,
    Ready(Value),
    Uploaded {
        part_crc64: Vec<u64>,
        file_sha256: Vec<String>,
    },
}

/// Only issued by the observer after fresh object-store verification. An
/// empty prune list is never interpreted as permission to purge a workspace.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reclaim {
    pub plan: crate::maintenance::Plan,
    pub pattern: String,
    pub archives: Vec<(Value, crate::checkpoints::archive::Receipt)>,
    pub operation: ReclaimOperation,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ReclaimOperation {
    Prune(std::collections::BTreeSet<String>),
    PurgeState,
}

pub fn incoming_name(attempt: &str, checkpoint_id: &str) -> helper::Result<String> {
    crate::identity::validate_attempt(attempt).map_err(|_| helper::Error::Identity)?;
    crate::checkpoints::validate_checkpoint_id(checkpoint_id)
        .map_err(|_| helper::Error::Identity)?;
    Ok(format!(".restore-{attempt}-{checkpoint_id}"))
}

pub fn select_checkpoint(
    reference: &crate::checkpoints::Reference,
    value: &Value,
    project: &str,
    storage_scope: &str,
    runs_root: &str,
    archive: Option<&Value>,
) -> crate::checkpoints::Result<crate::checkpoints::RestorePlan> {
    use crate::checkpoints;
    let Some(archive) = archive else {
        return checkpoints::selected(reference, value, project, storage_scope, runs_root);
    };
    let receipt: checkpoints::archive::Receipt =
        serde_json::from_value(archive.clone()).map_err(|_| checkpoints::Error::Document)?;
    receipt.validate(value)?;
    let (source, _) = checkpoints::validate_document(value, None, Some(&reference.checkpoint_id))?;
    checkpoints::selected_at(
        reference,
        value,
        project,
        &source.storage_scope,
        &source.state_root,
    )
}

pub const CONTRACT: &str = "slurm-shared-attempt.v1";
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Requirement {
    pub runs_root: String,
    pub worker: super::managed::Runtime,
}
impl Requirement {
    pub fn validate(&self) -> helper::Result<()> {
        self.worker.validate()?;
        validate_runs_root(&self.runs_root)
    }
}
/// The operator's shared root, checked on its own before any Attempt names it.
pub fn validate_runs_root(runs_root: &str) -> helper::Result<()> {
    if !absolute_path(runs_root)
        || runs_root == "/"
        || runs_root.ends_with('/')
        || runs_root.contains("//")
    {
        return Err(helper::Error::Metadata);
    }
    Ok(())
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub contract: String,
    pub scope: helper::Scope,
    pub intent_sha256: String,
    pub manifest_sha256: String,
    pub runs_root: String,
    pub run_dir: String,
    pub attempt_dir: String,
    pub managed: super::managed::Package,
}
fn decode<T: serde::de::DeserializeOwned>(value: &Value) -> helper::Result<T> {
    serde_json::from_value(value.clone()).map_err(|_| helper::Error::Metadata)
}
/// Only the immutable Attempt may select its scoped directory. A shared-root
/// capability is independent operator policy and cannot be supplied by a client.
pub fn admit(intent: &helper::FrozenIntent, manifest: &[u8]) -> helper::Result<Plan> {
    intent.validate()?;
    let requirement = &intent.staging;
    if helper::sha256_bytes(manifest) != intent.manifest_sha256 {
        return Err(helper::Error::Content);
    }
    let doc = Value::Object(crate::json::mapping(manifest).map_err(|_| helper::Error::Metadata)?);
    if doc["schema_version"] != 1
        || doc["project"] != intent.scope.project
        || doc["run_id"] != intent.scope.run_id
        || doc["attempt_id"] != intent.scope.attempt_id
    {
        return Err(helper::Error::Identity);
    }
    let spec = JobSpec {
        run_id: intent.scope.run_id.clone(),
        attempt_id: intent.scope.attempt_id.clone(),
        image_id: doc["image_id"]
            .as_str()
            .ok_or(helper::Error::Metadata)?
            .into(),
        backend: decode::<SlurmConfig>(&doc["backend"])?,
        storage: decode::<Storage>(&doc["storage"])?,
        resources: decode::<Resources>(&doc["resources"])?,
        execution: decode::<ExecutionConfig>(&doc["execution"])?,
        command: decode(&doc["command"])?,
    };
    spec.validate().map_err(|_| helper::Error::Metadata)?;
    let datasets = crate::datasets::document_mounts(
        &doc,
        &intent.scope.project,
        &intent.target,
        &spec.storage.project_data_root,
    )
    .map_err(|_| helper::Error::Identity)?;
    let run_dir = format!(
        "{}/{}/{}",
        requirement.runs_root, intent.scope.project, intent.scope.run_id
    );
    if spec.storage.run_dir != run_dir {
        return Err(helper::Error::Identity);
    }
    match (
        doc.get("resume_from").filter(|v| !v.is_null()),
        doc.get("native_checkpoint"),
    ) {
        (Some(reference), Some(value)) => {
            let reference: crate::checkpoints::Reference = decode(reference)?;
            select_checkpoint(
                &reference,
                value,
                &intent.scope.project,
                &intent.target.storage_scope,
                &requirement.runs_root,
                doc.get(ARCHIVE),
            )
            .map_err(|_| helper::Error::Identity)?;
            if reference.run_id == intent.scope.run_id {
                let receipt: crate::first_submission::native::retry::Receipt =
                    decode(&doc["native_retry"])?;
                receipt
                    .validate(&doc, &intent.scope.attempt_id)
                    .map_err(|_| helper::Error::Identity)?;
                if receipt.request.resume_from.as_ref() != Some(&reference) {
                    return Err(helper::Error::Identity);
                }
            }
        }
        (None, None) if doc.get(ARCHIVE).is_none() => {}
        _ => return Err(helper::Error::Identity),
    }
    Ok(Plan {
        contract: CONTRACT.into(),
        scope: intent.scope.clone(),
        intent_sha256: intent.digest()?,
        manifest_sha256: intent.manifest_sha256.clone(),
        runs_root: requirement.runs_root.clone(),
        attempt_dir: format!("{run_dir}/attempts/{}", intent.scope.attempt_id),
        run_dir,
        managed: super::managed::plan_for_document(
            &intent.scope,
            &spec,
            &requirement.worker,
            &doc,
            &datasets,
        )?,
    })
}

pub fn checkpoint_context(
    intent: &helper::FrozenIntent,
    manifest: &[u8],
) -> helper::Result<crate::checkpoints::Context> {
    let plan = admit(intent, manifest)?;
    let doc = Value::Object(crate::json::mapping(manifest).map_err(|_| helper::Error::Metadata)?);
    let context = crate::checkpoints::Context {
        project: intent.scope.project.clone(),
        run_id: intent.scope.run_id.clone(),
        attempt_id: intent.scope.attempt_id.clone(),
        source_id: doc["source_id"]
            .as_str()
            .ok_or(helper::Error::Metadata)?
            .into(),
        image_id: doc["image_id"]
            .as_str()
            .ok_or(helper::Error::Metadata)?
            .into(),
        storage_scope: intent.target.storage_scope.clone(),
        state_root: format!("{}/state", plan.attempt_dir),
    };
    Ok(context)
}
