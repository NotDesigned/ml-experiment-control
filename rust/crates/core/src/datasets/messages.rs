//! Mount documents and dataset helper messages.
use super::*;

pub fn manifest_budget(values: &[Mount]) -> std::result::Result<(), ManifestsTooLarge> {
    if serde_json::to_vec(values).is_ok_and(|bytes| bytes.len() <= MAX_MANIFEST_BYTES) {
        Ok(())
    } else {
        Err(ManifestsTooLarge)
    }
}

pub fn inputs(values: &[Input]) -> Result<()> {
    let mut names = BTreeSet::new();
    if values.len() > 32 {
        return Err(Error);
    }
    for v in values {
        identity::validate_id(&v.name).map_err(|_| Error)?;
        if !asset_id(&v.asset_id) || !names.insert(&v.name) {
            return Err(Error);
        }
    }
    Ok(())
}

pub fn mounts(values: &[Mount]) -> Result<()> {
    manifest_budget(values).map_err(|_| Error)?;
    inputs(
        &values
            .iter()
            .map(|v| Input {
                name: v.name.clone(),
                asset_id: v.receipt.asset_id.clone(),
            })
            .collect::<Vec<_>>(),
    )?;
    for value in values {
        value.receipt.validate()?;
    }
    Ok(())
}

/// `DATASETS_JSON` on every backend: each declared name maps to its receipt root.
pub fn paths_json(values: &[Mount]) -> Result<String> {
    let paths: BTreeMap<_, _> = values
        .iter()
        .map(|v| (v.name.as_str(), v.receipt.root.as_str()))
        .collect();
    serde_json::to_string(&paths).map_err(|_| Error)
}

/// Normalize a pre-staged `SharedDataset` host path (trimming trailing slashes) and check `root_path`.
pub fn normalize_shared_path(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let cleaned = if trimmed == "/" {
        trimmed
    } else {
        trimmed.trim_end_matches('/')
    };
    if !root_path(cleaned) {
        return Err(Error);
    }
    Ok(cleaned.to_owned())
}

/// `DATASETS_JSON` combining immutable `--data` mounts and pre-staged `--shared-data` roots.
pub fn merged_paths_json(values: &[Mount], shared: &BTreeMap<String, String>) -> Result<String> {
    let mut paths: BTreeMap<&str, &str> = values
        .iter()
        .map(|v| (v.name.as_str(), v.receipt.root.as_str()))
        .collect();
    for (name, path) in shared {
        if paths.insert(name.as_str(), path.as_str()).is_some() {
            return Err(Error);
        }
    }
    serde_json::to_string(&paths).map_err(|_| Error)
}

pub fn select(
    inputs_: &[Input],
    receipts: &[Receipt],
    project: &str,
    target: &Target,
    data_root: &str,
) -> Result<Vec<Mount>> {
    inputs(inputs_)?;
    if inputs_.len() != receipts.len() {
        return Err(Error);
    }
    inputs_
        .iter()
        .zip(receipts)
        .map(|(input, receipt)| {
            receipt.bind(project, target, data_root)?;
            if input.asset_id != receipt.asset_id {
                return Err(Error);
            }
            Ok(Mount {
                name: input.name.clone(),
                receipt: receipt.clone(),
            })
        })
        .collect()
}

/// Read only server-frozen bindings, and confine their roots to this exact
/// Project/backend shared-data namespace. Absence preserves old encodings.
pub fn document_mounts(
    document: &serde_json::Value,
    project: &str,
    target: &Target,
    project_data_root: &str,
) -> Result<Vec<Mount>> {
    let values: Vec<Mount> = document
        .get("native_datasets")
        .map(|v| serde_json::from_value(v.clone()).map_err(|_| Error))
        .transpose()?
        .unwrap_or_default();
    mounts(&values)?;
    if !root_path(project_data_root) {
        return Err(Error);
    }
    for value in &values {
        if value.receipt.project != project
            || &value.receipt.target != target
            || value.receipt.root != format!("{project_data_root}/{}/tree", value.receipt.asset_id)
        {
            return Err(Error);
        }
    }
    Ok(values)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    Begin {
        definition: Definition,
    },
    Status {
        asset_id: String,
    },
    Part {
        asset_id: String,
        number: u64,
        sha256: String,
        bytes: u64,
    },
    Complete {
        asset_id: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub version: u16,
    pub project: String,
    pub target: Target,
    pub command: Command,
}

impl Request {
    pub fn validate(&self) -> Result<()> {
        if self.version != 1 {
            return Err(Error);
        }
        identity::validate_id(&self.project).map_err(|_| Error)?;
        self.target.validate().map_err(|_| Error)?;
        match &self.command {
            Command::Begin { definition } => definition.validate()?,
            Command::Status { asset_id: id } | Command::Complete { asset_id: id } => {
                if !asset_id(id) {
                    return Err(Error);
                }
            }
            Command::Part {
                asset_id: id,
                number,
                sha256,
                bytes,
            } => {
                if !asset_id(id)
                    || *number >= MAX_PARTS
                    || *bytes == 0
                    || *bytes > PART_BYTES
                    || crate::sources::validate_archive_digest(sha256).is_err()
                {
                    return Err(Error);
                }
            }
        }
        Ok(())
    }
    pub fn asset_id(&self) -> String {
        match &self.command {
            Command::Begin { definition } => definition.asset_id(),
            Command::Status { asset_id }
            | Command::Part { asset_id, .. }
            | Command::Complete { asset_id } => asset_id.clone(),
        }
    }
    pub fn digest(&self) -> Result<String> {
        self.validate()?;
        digest(self)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reply {
    pub version: u16,
    pub request_sha256: String,
    pub state: State,
}

impl Reply {
    pub fn validate(&self, request: &Request) -> Result<()> {
        request.validate()?;
        self.state.validate()?;
        if self.version != 1
            || self.request_sha256 != request.digest()?
            || self.state.project != request.project
            || self.state.target != request.target
            || self.state.asset_id != request.asset_id()
        {
            return Err(Error);
        }
        match &request.command {
            Command::Begin { definition } => {
                if self.state.definition != *definition {
                    return Err(Error);
                }
            }
            Command::Part {
                number,
                sha256,
                bytes,
                ..
            } => {
                if self.state.parts.get(number)
                    != Some(&multipart::PartRecord {
                        sha256: sha256.clone(),
                        bytes: *bytes,
                    })
                {
                    return Err(Error);
                }
            }
            Command::Complete { .. } => {
                if self.state.ready.is_none() {
                    return Err(Error);
                }
            }
            _ => {}
        }
        Ok(())
    }
}

pub(super) fn encode(value: &impl Serialize) -> Result<Vec<u8>> {
    let body = serde_json::to_vec(value).map_err(|_| Error)?;
    if body.is_empty() || body.len() > MAX_METADATA {
        return Err(Error);
    }
    let mut frame = (body.len() as u32).to_be_bytes().to_vec();
    frame.extend(body);
    Ok(frame)
}

pub(super) fn decode<T: serde::de::DeserializeOwned>(frame: &[u8]) -> Result<T> {
    if frame.len() < 5 || frame.len() > MAX_METADATA + 4 {
        return Err(Error);
    }
    let count = u32::from_be_bytes(frame[..4].try_into().map_err(|_| Error)?) as usize;
    if count + 4 != frame.len() {
        return Err(Error);
    }
    let value = crate::json::mapping(&frame[4..]).map_err(|_| Error)?;
    serde_json::from_value(serde_json::Value::Object(value)).map_err(|_| Error)
}

pub fn encode_request(request: &Request) -> Result<Vec<u8>> {
    request.validate()?;
    encode(request)
}

pub fn decode_request(frame: &[u8]) -> Result<Request> {
    let request: Request = decode(frame)?;
    request.validate()?;
    Ok(request)
}

pub fn encode_reply(reply: &Reply) -> Result<Vec<u8>> {
    reply.state.validate()?;
    encode(reply)
}

pub fn decode_reply(frame: &[u8], request: &Request) -> Result<Reply> {
    let reply: Reply = decode(frame)?;
    reply.validate(request)?;
    Ok(reply)
}

/// A valid receipt whose file inventory alone exceeds [`MAX_MANIFEST_BYTES`].
#[cfg(test)]
pub(crate) fn oversized_receipt(project: &str, target: &Target, data_root: &str) -> Receipt {
    let definition = Definition {
        sha256: "1".repeat(64),
        archive_bytes: 1024 * 1024,
        files: (0..5000)
            .map(|n| FileReceipt {
                path: format!("dataset/tasks/sample-{n:05}.bin"),
                sha256: "2".repeat(64),
                bytes: 128,
            })
            .collect(),
    };
    let asset_id = definition.asset_id();
    Receipt {
        contract: CONTRACT.into(),
        project: project.into(),
        target: target.clone(),
        root: format!("{data_root}/{project}/{asset_id}/tree"),
        asset_id,
        definition,
    }
}
