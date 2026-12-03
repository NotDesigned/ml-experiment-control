//! Pure persistent-checkpoint manifests, identities and restore plans.
//!
//! Checkpoint bytes remain on backend storage. This module only validates the
//! worker's ready manifest, derives its immutable identity, binds it to the
//! exact Run/Attempt and returns a restore plan. Filesystem verification,
//! sealing and HTTP registration belong to an outer effect shell.
use crate::{canonical, identity, sources};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

pub mod archive;

pub const MANIFEST_LIMIT: usize = 256 * 1024;
pub const MAX_FILES: usize = 20_000;
pub const MAX_PATH_BYTES: usize = 4096;
pub const MAX_GENERATION_BYTES: usize = 128;
pub const MAX_GLOB_BYTES: usize = 256;
pub const STAGING_DIRECTORY: &str = ".checkpoint-staging";
pub const REGISTER_QUEUE_DIRECTORY: &str = ".checkpoint-register-queue";

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("invalid persistent checkpoint manifest")]
    Manifest,
    #[error("invalid checkpoint identity or provenance")]
    Identity,
    #[error("checkpoint generation is already bound to another manifest")]
    GenerationConflict,
    #[error("registered checkpoint identity differs")]
    Document,
    #[error("invalid checkpoint registration timestamp")]
    Timestamp,
    #[error("checkpoint storage scope differs")]
    StorageScope,
}
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileRecord {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub step: u64,
    pub files: Vec<FileRecord>,
    pub generation: String,
}
impl Manifest {
    /// Whether this manifest uses the legacy `checkpoints/<generation>/...` directory layout.
    pub fn is_legacy(&self) -> bool {
        is_legacy_layout(&self.files)
    }
}

/// True when every file uses the legacy `checkpoints/<generation>/...` directory layout.
pub fn is_legacy_layout(files: &[FileRecord]) -> bool {
    files
        .iter()
        .all(|file| file.path.starts_with("checkpoints/"))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Context {
    pub project: String,
    pub run_id: String,
    pub attempt_id: String,
    pub source_id: String,
    pub image_id: String,
    pub storage_scope: String,
    pub state_root: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestorePlan {
    pub checkpoint_id: String,
    pub step: u64,
    pub generation: String,
    pub state_root: String,
    pub files: Vec<FileRecord>,
}
impl RestorePlan {
    pub fn is_legacy(&self) -> bool {
        is_legacy_layout(&self.files)
    }
    /// The `RESUME_DIR` exposed to training for this checkpoint under `state_root`.
    /// Legacy `checkpoints/<gen>/...` manifests point directly at `<state_root>/checkpoints/<gen>`;
    /// flexible `$STATE_DIR`-relative manifests point at `<state_root>` so relative paths match `$STATE_DIR`.
    pub fn resume_dir(&self, state_root: &str) -> String {
        if self.is_legacy() {
            format!("{state_root}/checkpoints/{}", self.generation)
        } else {
            state_root.to_owned()
        }
    }
}

/// An explicit choice in the same Project; neither "latest" nor a free path.
///
/// A request may leave `attempt_id` out: the checkpoint identity already names its
/// Attempt, so the server fills it from the registry before anything is frozen.
/// Every stored reference is resolved, so it serializes exactly as before.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    pub run_id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub attempt_id: String,
    pub checkpoint_id: String,
}
impl Reference {
    pub fn validate(&self) -> Result<()> {
        identity::validate_id(&self.run_id).map_err(|_| Error::Identity)?;
        identity::validate_attempt(&self.attempt_id).map_err(|_| Error::Identity)?;
        validate_checkpoint_id(&self.checkpoint_id)?;
        Ok(())
    }
    /// Whether the server still has to fill the Attempt from the registry.
    pub fn unresolved(&self) -> bool {
        self.attempt_id.is_empty()
    }
    /// Validate a reference as received, whose Attempt may be left to the server.
    /// Every use of a reference validates it again with [`Reference::validate`].
    pub fn validate_received(&self) -> Result<()> {
        if self.unresolved() {
            identity::validate_id(&self.run_id).map_err(|_| Error::Identity)?;
            validate_checkpoint_id(&self.checkpoint_id)?;
            return Ok(());
        }
        self.validate()
    }
}

/// Bind a registered choice to operator-approved shared storage, never a path
/// supplied by a client. Source/image provenance stays in the frozen document.
pub fn selected(
    reference: &Reference,
    value: &Value,
    project: &str,
    storage_scope: &str,
    runs_root: &str,
) -> Result<RestorePlan> {
    selected_at(
        reference,
        value,
        project,
        storage_scope,
        &format!(
            "{runs_root}/{project}/{}/attempts/{}/state",
            reference.run_id, reference.attempt_id
        ),
    )
}
/// Same immutable checks for a backend with a different approved directory
/// convention. `state_root` is constructed by the operator-side compiler.
pub fn selected_at(
    reference: &Reference,
    value: &Value,
    project: &str,
    storage_scope: &str,
    state_root: &str,
) -> Result<RestorePlan> {
    reference.validate()?;
    let (context, _) = validate_document(value, None, Some(&reference.checkpoint_id))?;
    if context.project != project
        || context.run_id != reference.run_id
        || context.attempt_id != reference.attempt_id
        || context.state_root != state_root
        || value["status"] != "REGISTERED"
        || value["verification"] != "worker-sha256"
        || value["registered_at"]
            .as_str()
            .is_none_or(|s| OffsetDateTime::parse(s, &Rfc3339).is_err())
    {
        return Err(Error::Identity);
    }
    restore_plan(value, Some(storage_scope))
}

fn object(value: &Value) -> Result<&Map<String, Value>> {
    value.as_object().ok_or(Error::Manifest)
}

fn exact_keys<'a>(value: &'a Value, keys: &[&str]) -> Result<&'a Map<String, Value>> {
    let fields = object(value)?;
    if fields.len() != keys.len() || keys.iter().any(|key| !fields.contains_key(*key)) {
        return Err(Error::Manifest);
    }
    Ok(fields)
}

fn string<'a>(fields: &'a Map<String, Value>, key: &str, maximum: usize) -> Result<&'a str> {
    let value = fields
        .get(key)
        .and_then(Value::as_str)
        .ok_or(Error::Manifest)?;
    if value.is_empty() || value.len() > maximum || value.contains(['\\', '\0']) {
        return Err(Error::Manifest);
    }
    Ok(value)
}

fn sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn generation(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_GENERATION_BYTES
        && value.bytes().enumerate().all(|(index, byte)| {
            byte.is_ascii_alphanumeric() || (index > 0 && b"_.-".contains(&byte))
        })
}

/// Validate a `$STATE_DIR`-relative glob pattern for automatic checkpoint discovery.
pub fn validate_glob(pattern: &str) -> Result<()> {
    if pattern.is_empty()
        || pattern.len() > MAX_GLOB_BYTES
        || pattern.contains(['\\', '\0'])
        || pattern.bytes().any(|b| b.is_ascii_control())
        || pattern.starts_with('/')
        || pattern.ends_with('/')
        || pattern == "checkpoint.ready.json"
    {
        return Err(Error::Manifest);
    }
    for part in pattern.split('/') {
        if part.is_empty() || part == "." || part == ".." || part.starts_with('.') {
            return Err(Error::Manifest);
        }
    }
    Ok(())
}

/// Validate a safe `$STATE_DIR`-relative file path. Returns `Some(generation)` if it is
/// under the legacy `checkpoints/<generation>/...` directory convention, or `None` for
/// arbitrary safe `$STATE_DIR`-relative paths (such as `work/train/checkpoints/step_1000.pt`).
pub fn safe_relative_path(value: &str) -> Result<Option<&str>> {
    if value.is_empty()
        || value.len() > MAX_PATH_BYTES
        || value.contains(['\\', '\0'])
        || value == "checkpoint.ready.json"
    {
        return Err(Error::Manifest);
    }
    let parts: Vec<_> = value.split('/').collect();
    if parts
        .iter()
        .any(|part| part.is_empty() || *part == "." || *part == ".." || part.starts_with('.'))
    {
        return Err(Error::Manifest);
    }
    if parts[0] == "checkpoints" {
        if parts.len() < 3 || !generation(parts[1]) {
            return Err(Error::Manifest);
        }
        Ok(Some(parts[1]))
    } else {
        Ok(None)
    }
}

fn bounded_manifest(value: &Value) -> Result<()> {
    let encoded = serde_json::to_vec(value).map_err(|_| Error::Manifest)?;
    if encoded.len() > MANIFEST_LIMIT {
        return Err(Error::Manifest);
    }
    Ok(())
}

/// Validate the worker's `{step, files}` ready marker and canonicalize file order.
pub fn manifest(value: &Value) -> Result<Manifest> {
    let fields = exact_keys(value, &["step", "files"])?;
    bounded_manifest(value)?;
    let step = fields
        .get("step")
        .and_then(Value::as_u64)
        .ok_or(Error::Manifest)?;
    let rows = fields
        .get("files")
        .and_then(Value::as_array)
        .ok_or(Error::Manifest)?;
    if rows.is_empty() || rows.len() > MAX_FILES {
        return Err(Error::Manifest);
    }
    let mut files = Vec::with_capacity(rows.len());
    let mut seen = BTreeSet::new();
    let mut legacy_generations = BTreeSet::new();
    let mut saw_legacy = false;
    let mut saw_flexible = false;
    for row in rows {
        let fields = exact_keys(row, &["path", "bytes", "sha256"])?;
        let path = string(fields, "path", MAX_PATH_BYTES)?;
        match safe_relative_path(path)? {
            Some(gen_name) => {
                saw_legacy = true;
                legacy_generations.insert(gen_name.to_owned());
            }
            None => {
                saw_flexible = true;
            }
        }
        let bytes = fields
            .get("bytes")
            .and_then(Value::as_u64)
            .filter(|value| *value < (1u64 << 63))
            .ok_or(Error::Manifest)?;
        let sha = string(fields, "sha256", 64)?;
        if !sha256(sha) || !seen.insert(path.to_owned()) {
            return Err(Error::Manifest);
        }
        files.push(FileRecord {
            path: path.to_owned(),
            bytes,
            sha256: sha.to_owned(),
        });
    }
    let generation = if saw_legacy && !saw_flexible {
        if legacy_generations.len() != 1 {
            return Err(Error::Manifest);
        }
        legacy_generations
            .into_iter()
            .next()
            .ok_or(Error::Manifest)?
    } else if saw_flexible && !saw_legacy {
        format!("step-{step}")
    } else {
        return Err(Error::Manifest);
    };
    files.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(Manifest {
        step,
        files,
        generation,
    })
}

fn context_string(value: &Value, key: &str, maximum: usize) -> Result<String> {
    let fields = object(value)?;
    Ok(string(fields, key, maximum)?.to_owned())
}

pub fn context(value: &Value) -> Result<Context> {
    let fields = object(value)?;
    if fields.len() != 7 {
        return Err(Error::Identity);
    }
    let project = context_string(value, "project", 128)?;
    let run_id = context_string(value, "run_id", 128)?;
    let attempt_id = context_string(value, "attempt_id", 128)?;
    identity::validate_id(&project).map_err(|_| Error::Identity)?;
    identity::validate_id(&run_id).map_err(|_| Error::Identity)?;
    identity::validate_attempt(&attempt_id).map_err(|_| Error::Identity)?;
    let source_id = context_string(value, "source_id", 128)?;
    sources::validate_source_id(&source_id).map_err(|_| Error::Identity)?;
    let image_id = context_string(value, "image_id", 512)?;
    let storage_scope = context_string(value, "storage_scope", 256)?;
    let state_root = context_string(value, "state_root", 4096)?;
    if !state_root.starts_with('/') || state_root.split('/').any(|part| part == "..") {
        return Err(Error::Identity);
    }
    Ok(Context {
        project,
        run_id,
        attempt_id,
        source_id,
        image_id,
        storage_scope,
        state_root,
    })
}

fn file_values(files: &[FileRecord]) -> Vec<Value> {
    files
        .iter()
        .map(|file| json!({"path":file.path,"bytes":file.bytes,"sha256":file.sha256}))
        .collect()
}

fn context_value(context: &Context) -> Value {
    json!({
        "project": context.project,
        "run_id": context.run_id,
        "attempt_id": context.attempt_id,
        "source_id": context.source_id,
        "image_id": context.image_id,
        "storage_scope": context.storage_scope,
        "state_root": context.state_root,
    })
}

fn identity_digest(value: &Value) -> Result<String> {
    let digest = canonical::digest(value).map_err(|_| Error::Document)?;
    Ok(format!("checkpoint.{digest}"))
}

/// Build the immutable checkpoint document and derive its exact identity.
pub fn document(context: &Context, ready: &Value) -> Result<Value> {
    self::context(&context_value(context))?;
    let manifest = manifest(ready)?;
    let mut fields = context_value(context)
        .as_object()
        .cloned()
        .ok_or(Error::Document)?;
    fields.insert("schema_version".into(), Value::from(1));
    fields.insert("step".into(), Value::from(manifest.step));
    fields.insert("files".into(), Value::Array(file_values(&manifest.files)));
    let base = Value::Object(fields);
    let checkpoint_id = identity_digest(&base)?;
    let mut result = base.as_object().cloned().ok_or(Error::Document)?;
    result.insert("checkpoint_id".into(), Value::String(checkpoint_id));
    Ok(Value::Object(result))
}

pub fn validate_checkpoint_id(value: &str) -> Result<&str> {
    if !value.starts_with("checkpoint.") || !value.strip_prefix("checkpoint.").is_some_and(sha256) {
        return Err(Error::Identity);
    }
    Ok(value)
}

fn valid_checkpoint_id(value: &str) -> bool {
    value.strip_prefix("checkpoint.").is_some_and(sha256)
}

/// Validate a persisted document against its exact context and optional ID.
pub fn validate_document(
    value: &Value,
    expected_context: Option<&Context>,
    expected_id: Option<&str>,
) -> Result<(Context, Manifest)> {
    let fields = object(value)?;
    if fields.get("schema_version").and_then(Value::as_u64) != Some(1)
        || !valid_checkpoint_id(
            fields
                .get("checkpoint_id")
                .and_then(Value::as_str)
                .unwrap_or(""),
        )
    {
        return Err(Error::Document);
    }
    let mut context_fields = Map::new();
    for key in [
        "project",
        "run_id",
        "attempt_id",
        "source_id",
        "image_id",
        "storage_scope",
        "state_root",
    ] {
        context_fields.insert(key.into(), fields.get(key).cloned().ok_or(Error::Document)?);
    }
    let context_value = Value::Object(context_fields);
    let actual_context = context(&context_value)?;
    if expected_context.is_some_and(|expected| expected != &actual_context) {
        return Err(Error::Document);
    }
    if expected_id.is_some_and(|expected| expected != fields["checkpoint_id"].as_str().unwrap()) {
        return Err(Error::Document);
    }
    let ready = json!({
        "step": fields.get("step").cloned().ok_or(Error::Document)?,
        "files": fields.get("files").cloned().ok_or(Error::Document)?,
    });
    let actual_manifest = manifest(&ready)?;
    let expected = document(&actual_context, &ready)?;
    if expected["checkpoint_id"] != fields["checkpoint_id"] {
        return Err(Error::Document);
    }
    Ok((actual_context, actual_manifest))
}

pub fn register(value: &Value, registered_at: &str) -> Result<Value> {
    let (context, _) = validate_document(value, None, None)?;
    let _ = context;
    if OffsetDateTime::parse(registered_at, &Rfc3339).is_err() {
        return Err(Error::Timestamp);
    }
    let mut result = object(value)?.clone();
    result.insert("status".into(), Value::String("REGISTERED".into()));
    result.insert("verification".into(), Value::String("worker-sha256".into()));
    result.insert("registered_at".into(), Value::String(registered_at.into()));
    Ok(Value::Object(result))
}

pub fn restore_plan(value: &Value, expected_scope: Option<&str>) -> Result<RestorePlan> {
    let (context, manifest) = validate_document(value, None, None)?;
    if expected_scope.is_some_and(|scope| scope != context.storage_scope) {
        return Err(Error::StorageScope);
    }
    Ok(RestorePlan {
        checkpoint_id: value["checkpoint_id"]
            .as_str()
            .ok_or(Error::Document)?
            .to_owned(),
        step: manifest.step,
        generation: manifest.generation,
        state_root: context.state_root,
        files: manifest.files,
    })
}

pub fn ensure_generation_compatible(existing: &[Value], candidate: &Value) -> Result<()> {
    let (_, candidate_manifest) = validate_document(candidate, None, None)?;
    for value in existing {
        let (_, existing_manifest) = validate_document(value, None, None)?;
        if existing_manifest.generation == candidate_manifest.generation
            && value["checkpoint_id"] != candidate["checkpoint_id"]
        {
            return Err(Error::GenerationConflict);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context_value() -> Value {
        json!({
            "project":"demo",
            "run_id":"trial",
            "attempt_id":"attempt-001",
            "source_id":format!("source.{}", "a".repeat(64)),
            "image_id":format!("sha256:{}", "b".repeat(64)),
            "storage_scope":format!("storage.{}", "c".repeat(64)),
            "state_root":"/data/demo/trial/attempt-001/state"
        })
    }

    fn ready() -> Value {
        json!({
            "step":42,
            "files":[
                {"path":"checkpoints/step-0042/model.pt","bytes":7,"sha256":"9a129038d9a00aed0cf6a7ea059ca50a813449061ab87848cf1a13eafdf33b2c"},
                {"path":"checkpoints/step-0042/optimizer.bin","bytes":3,"sha256":"dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"}
            ]
        })
    }

    #[test]
    fn a_reference_without_its_attempt_is_received_but_never_valid_to_use() {
        let id = format!("checkpoint.{}", "e".repeat(64));
        let received: Reference =
            serde_json::from_value(json!({"run_id":"trial","checkpoint_id":id})).unwrap();
        assert!(received.unresolved());
        received.validate_received().unwrap();
        assert!(received.validate().is_err());
        assert_eq!(
            serde_json::to_value(&received).unwrap(),
            json!({"run_id":"trial","checkpoint_id":id})
        );
        let resolved = Reference {
            attempt_id: "attempt-001".into(),
            ..received
        };
        resolved.validate().unwrap();
        assert_eq!(
            serde_json::to_value(&resolved).unwrap(),
            json!({"run_id":"trial","attempt_id":"attempt-001","checkpoint_id":id})
        );
        let bad = Reference {
            attempt_id: "attempt-1".into(),
            ..resolved
        };
        assert!(bad.validate_received().is_err());
    }

    #[test]
    fn checkpoint_identity_and_sorted_manifest_are_exact() {
        let context = context(&context_value()).unwrap();
        let value = document(&context, &ready()).unwrap();
        assert_eq!(
            value["checkpoint_id"],
            "checkpoint.8eba860d7883dfe578d7e998cf184ef752493fe0b041b6c9c3ebfb3acfac67fd"
        );
        let (_, manifest) = validate_document(&value, Some(&context), None).unwrap();
        assert_eq!(manifest.files[0].path, "checkpoints/step-0042/model.pt");
    }

    #[test]
    fn mixed_generations_paths_and_identity_changes_fail_closed() {
        let context = context(&context_value()).unwrap();
        let value = document(&context, &ready()).unwrap();
        let mut mixed = ready();
        mixed["files"]
            .as_array_mut()
            .unwrap()
            .push(json!({"path":"checkpoints/other/state.bin","bytes":1,"sha256":"a".repeat(64)}));
        assert_eq!(manifest(&mixed), Err(Error::Manifest));
        let mut changed = value.clone();
        changed["step"] = 43.into();
        assert_eq!(
            validate_document(&changed, None, None),
            Err(Error::Document)
        );
        assert_eq!(
            restore_plan(&value, Some("storage.bad")),
            Err(Error::StorageScope)
        );
    }

    #[test]
    fn registration_and_generation_conflicts_are_explicit() {
        let context = context(&context_value()).unwrap();
        let value = document(&context, &ready()).unwrap();
        let registered = register(&value, "2026-10-28T00:00:00Z").unwrap();
        assert_eq!(registered["status"], "REGISTERED");
        assert!(ensure_generation_compatible(&[registered], &value).is_ok());
        let mut different = ready();
        different["files"][0]["bytes"] = 8.into();
        let different = document(&context, &different).unwrap();
        assert_eq!(
            ensure_generation_compatible(&[value], &different),
            Err(Error::GenerationConflict)
        );
    }

    #[test]
    fn explicit_restore_refuses_foreign_projects_storage_paths_and_unregistered_choices() {
        let root = "/shared/runs";
        let mut context = context(&context_value()).unwrap();
        context.state_root = format!("{root}/demo/trial/attempts/attempt-001/state");
        let doc = register(
            &document(&context, &ready()).unwrap(),
            "2026-10-29T00:00:00Z",
        )
        .unwrap();
        let reference = Reference {
            run_id: "trial".into(),
            attempt_id: "attempt-001".into(),
            checkpoint_id: doc["checkpoint_id"].as_str().unwrap().into(),
        };
        assert_eq!(
            selected(&reference, &doc, "demo", &context.storage_scope, root)
                .unwrap()
                .step,
            42
        );
        for (project, scope, path) in [
            ("other", context.storage_scope.as_str(), root),
            ("demo", "other", root),
            ("demo", context.storage_scope.as_str(), "/other"),
        ] {
            assert!(selected(&reference, &doc, project, scope, path).is_err());
        }
        let mut outputs = context.clone();
        outputs.state_root = format!("{root}/demo/trial/attempts/attempt-001/outputs");
        let outside_state = register(
            &document(&outputs, &ready()).unwrap(),
            "2026-10-29T00:00:00Z",
        )
        .unwrap();
        let reference_outside = Reference {
            checkpoint_id: outside_state["checkpoint_id"].as_str().unwrap().into(),
            ..reference.clone()
        };
        assert!(
            selected(
                &reference_outside,
                &outside_state,
                "demo",
                &context.storage_scope,
                root
            )
            .is_err()
        );
        let mut absent = doc.clone();
        absent.as_object_mut().unwrap().remove("status");
        assert!(selected(&reference, &absent, "demo", &context.storage_scope, root).is_err());
        let mut other = reference.clone();
        other.attempt_id = "attempt-002".into();
        assert!(selected(&other, &doc, "demo", &context.storage_scope, root).is_err());
        let mut other = reference.clone();
        other.run_id = "../foreign".into();
        assert!(other.validate().is_err());
        assert!(serde_json::from_value::<Reference>(json!({"run_id":"trial","attempt_id":"attempt-001","checkpoint_id":reference.checkpoint_id,"path":"/other"})).is_err());
    }

    #[test]
    fn flexible_state_dir_paths_and_glob_validation() {
        let context = context(&context_value()).unwrap();
        let flex = json!({
            "step": 10000,
            "files": [
                {"path": "work/train/checkpoints/step_0010000.pt", "bytes": 128, "sha256": "a".repeat(64)},
                {"path": "work/train/checkpoints/latest.txt", "bytes": 16, "sha256": "b".repeat(64)},
                {"path": "work/train/config.yaml", "bytes": 42, "sha256": "c".repeat(64)},
                {"path": "work/train/metrics.jsonl", "bytes": 64, "sha256": "d".repeat(64)}
            ]
        });
        let m = manifest(&flex).unwrap();
        assert!(!m.is_legacy());
        assert_eq!(m.generation, "step-10000");
        assert_eq!(m.files.len(), 4);
        let doc = document(&context, &flex).unwrap();
        let plan = restore_plan(&doc, None).unwrap();
        assert!(!plan.is_legacy());
        assert_eq!(plan.resume_dir("/r/.restore/abc"), "/r/.restore/abc");

        // Unsafe paths and mixing legacy checkpoints/<gen> with flexible paths fail closed.
        for bad_path in [
            "/abs/step.pt",
            "../escape.pt",
            "work/.hidden/step.pt",
            "checkpoint.ready.json",
            "work//step.pt",
        ] {
            let bad = json!({"step": 1, "files": [{"path": bad_path, "bytes": 1, "sha256": "a".repeat(64)}]});
            assert_eq!(manifest(&bad), Err(Error::Manifest), "{bad_path}");
        }
        let mixed = json!({
            "step": 1,
            "files": [
                {"path": "checkpoints/s1/m.pt", "bytes": 1, "sha256": "a".repeat(64)},
                {"path": "work/config.yaml", "bytes": 1, "sha256": "b".repeat(64)}
            ]
        });
        assert_eq!(manifest(&mixed), Err(Error::Manifest));

        validate_glob("work/train/checkpoints/step_*.pt").unwrap();
        validate_glob("**/step_*.pt").unwrap();
        for bad_glob in [
            "",
            "/abs/*.pt",
            "../x/*.pt",
            ".restore/*.pt",
            "a//b.pt",
            "checkpoint.ready.json",
        ] {
            assert!(validate_glob(bad_glob).is_err(), "{bad_glob}");
        }
    }
}
