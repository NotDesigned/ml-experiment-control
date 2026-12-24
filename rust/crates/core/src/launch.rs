//! Sealed exact-Attempt launch contract. Validation, encoding and verification
//! are pure; delivery and process execution belong to shells.
use crate::{
    canonical,
    identity::{validate_attempt, validate_id},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub const CONTRACT: &str = "launcher-manifest.v1";
pub const MAX_BYTES: usize = 256 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct Error(&'static str);
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Identity {
    pub project: String,
    pub run_id: String,
    pub attempt_id: String,
}
// Environment values can contain signed URLs. Do not expose them through Debug.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub contract: String,
    pub identity: Identity,
    pub environment: BTreeMap<String, String>,
    pub argv: Vec<String>,
    pub workdir: String,
    pub timeout_seconds: u64,
}
/// Which sealed manifest an Attempt starts from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub identity: Identity,
    pub sha256: String,
}
impl Binding {
    pub fn validate(&self) -> Result<(), Error> {
        validate_identity(&self.identity)?;
        if self.sha256.len() != 64
            || !self
                .sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(Error("invalid sealed manifest checksum"));
        }
        Ok(())
    }
}

fn exact_keys(value: &Value, expected: &[&str]) -> bool {
    value
        .as_object()
        .is_some_and(|v| v.len() == expected.len() && expected.iter().all(|k| v.contains_key(*k)))
}
fn environment_key(value: &str) -> bool {
    let mut bytes = value.bytes();
    bytes
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
        && bytes.all(|c| c.is_ascii_alphanumeric() || c == b'_')
}
fn validate_identity(value: &Identity) -> Result<(), Error> {
    if validate_id(&value.project).is_err()
        || validate_id(&value.run_id).is_err()
        || validate_attempt(&value.attempt_id).is_err()
    {
        return Err(Error("invalid launch manifest identity"));
    }
    Ok(())
}

pub fn encode(document: &Value) -> Result<Vec<u8>, Error> {
    if !exact_keys(
        document,
        &[
            "contract",
            "identity",
            "environment",
            "argv",
            "workdir",
            "timeout_seconds",
        ],
    ) || document["contract"] != CONTRACT
    {
        return Err(Error("invalid launch manifest contract"));
    }
    if !exact_keys(&document["identity"], &["project", "run_id", "attempt_id"]) {
        return Err(Error("invalid launch manifest identity"));
    }
    let identity: Identity = serde_json::from_value(document["identity"].clone())
        .map_err(|_| Error("invalid launch manifest identity"))?;
    validate_identity(&identity)?;
    let environment = document["environment"]
        .as_object()
        .ok_or(Error("invalid launch manifest environment"))?;
    if environment.iter().any(|(key, value)| {
        !environment_key(key)
            || value.as_str().is_none_or(|v| v.contains('\0'))
            || matches!(
                key.as_str(),
                "ML_EXPD_UPLOAD_TOKEN" | "ML_EXPD_BOOTSTRAP_TOKEN"
            )
    }) || !environment
        .get("OUTPUT_DIR")
        .and_then(Value::as_str)
        .is_some_and(|v| v.starts_with('/'))
    {
        return Err(Error("invalid launch manifest environment"));
    }
    if !document["argv"].as_array().is_some_and(|args| {
        !args.is_empty()
            && args
                .first()
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
            && args
                .iter()
                .all(|arg| arg.as_str().is_some_and(|s| !s.contains('\0')))
    }) {
        return Err(Error("invalid launch manifest argv"));
    }
    if !document["workdir"]
        .as_str()
        .is_some_and(|v| v.starts_with('/') && !v.contains('\0'))
    {
        return Err(Error("invalid launch manifest workdir"));
    }
    if !document["timeout_seconds"]
        .as_number()
        .is_some_and(|n| n.is_u64() && n.as_u64().is_some_and(|n| (1..1000 * 3600).contains(&n)))
    {
        return Err(Error("invalid launch manifest timeout"));
    }
    let body = canonical::bytes(document).map_err(|_| Error("invalid launch manifest encoding"))?;
    if body.len() > MAX_BYTES {
        return Err(Error("launch manifest exceeds size limit"));
    }
    Ok(body)
}

impl Manifest {
    pub fn from_value(document: &Value) -> Result<Self, Error> {
        encode(document)?;
        serde_json::from_value(document.clone())
            .map_err(|_| Error("invalid launch manifest contract"))
    }
    pub fn encode(&self) -> Result<Vec<u8>, Error> {
        encode(&serde_json::to_value(self).map_err(|_| Error("invalid launch manifest encoding"))?)
    }
}

pub fn verify_binding(body: &[u8], binding: &Binding) -> Result<Manifest, Error> {
    binding.validate()?;
    if body.len() > MAX_BYTES {
        return Err(Error("launch manifest exceeds size limit"));
    }
    if format!("{:x}", Sha256::digest(body)) != binding.sha256 {
        return Err(Error("launch manifest checksum differs"));
    }
    let document: Value =
        serde_json::from_slice(body).map_err(|_| Error("invalid launch manifest encoding"))?;
    if encode(&document)? != body {
        return Err(Error("launch manifest identity or encoding differs"));
    }
    let manifest = Manifest::from_value(&document)?;
    if manifest.identity != binding.identity {
        return Err(Error("launch manifest identity or encoding differs"));
    }
    Ok(manifest)
}
