//! Checkpoint documents, identities and restore plans.
use super::*;

pub(super) fn context_value(context: &Context) -> Value {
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

pub(super) fn identity_digest(value: &Value) -> Result<String> {
    let digest = canonical::digest(value).map_err(|_| Error::Document)?;
    Ok(format!("checkpoint.{digest}"))
}

/// Build the immutable checkpoint document and derive its exact identity.
pub fn document(context: &Context, ready: &Value) -> Result<Value> {
    super::context(&context_value(context))?;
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

pub(super) fn valid_checkpoint_id(value: &str) -> bool {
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

/// A text file that a trainer may go on writing beside a checkpoint, such as its metrics.
pub fn is_companion(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    let extension = name.rsplit_once('.').map(|(_, extension)| extension);
    extension.is_some_and(|extension| {
        matches!(
            extension.to_ascii_lowercase().as_str(),
            "txt" | "yaml" | "yml" | "json" | "jsonl" | "toml" | "cfg" | "ini"
        )
    })
}

/// Whether two manifests of one generation hold the same weights and differ only in the
/// text files beside them. A checkpoint directory is one unit, so there any change counts.
pub fn same_weights(left: &Value, right: &Value) -> Result<bool> {
    let weights = |value: &Value| -> Result<Vec<FileRecord>> {
        let (_, manifest) = validate_document(value, None, None)?;
        let legacy = manifest.is_legacy();
        let mut files = manifest.files;
        files.retain(|file| legacy || !is_companion(&file.path));
        files.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(files)
    };
    let left = weights(left)?;
    Ok(!left.is_empty() && left == weights(right)?)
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

/// Sorts checkpoint documents of one Attempt from the earliest step to the latest.
pub fn order(document: &Value) -> (u64, Option<OffsetDateTime>) {
    let registered = document["registered_at"].as_str();
    (
        document["step"].as_u64().unwrap_or(0),
        registered.and_then(|at| OffsetDateTime::parse(at, &Rfc3339).ok()),
    )
}

/// The checkpoint to continue from, out of a checkpoint listing: the latest step that is
/// sure to restore. A verified copy is. So are the originals on the same storage, unless
/// a text file beside the weights may have changed since: its snapshot can be gone, and an
/// older frozen worker does not read it. A purged `state/` has no originals, so there only a
/// copy counts. Without a sure one it is the latest step.
pub fn latest(listing: &Value, same_storage: bool) -> Option<&Value> {
    let rows = listing["checkpoints"].as_array()?;
    let purged = purged(listing);
    let unchanging = |row: &Value| {
        row["files"].as_array().is_some_and(|files| {
            let mut paths = files.iter().map(|file| file["path"].as_str().unwrap_or(""));
            paths.clone().all(|path| path.starts_with("checkpoints/")) || !paths.any(is_companion)
        })
    };
    let sure = |row: &&Value| {
        let id = row["checkpoint_id"].as_str().unwrap_or("");
        listing["archives"].get(id).is_some() || (same_storage && !purged && unchanging(row))
    };
    let newest = rows.iter().filter(sure).max_by_key(|row| order(row));
    newest.or_else(|| rows.iter().filter(|_| !purged).max_by_key(|row| order(row)))
}

/// Whether the listed Attempt's `state/` is gone, or may go at any moment.
pub fn purged(listing: &Value) -> bool {
    matches!(
        listing["state_purge"]["status"].as_str(),
        Some("PURGING" | "PURGED")
    )
}
