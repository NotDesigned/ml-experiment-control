//! Source identities, code manifests and import metadata.
use super::*;

impl TreeDigest {
    pub fn new(plan: TreePlan) -> Self {
        let mut state = Self {
            plan,
            index: 0,
            offset: 0,
            digest: Sha256::new(),
        };
        state.advance_headers();
        state
    }
    pub(super) fn advance_headers(&mut self) {
        while let Some(entry) = self.plan.entries.get(self.index) {
            match entry.kind {
                TreeKind::Directory => {
                    field(&mut self.digest, b"D");
                    field(&mut self.digest, entry.path.as_bytes());
                    self.index += 1;
                }
                TreeKind::File { size, executable } => {
                    field(&mut self.digest, b"F");
                    field(&mut self.digest, entry.path.as_bytes());
                    field(&mut self.digest, if executable { b"X" } else { b"-" });
                    if size > 0 {
                        return;
                    }
                    self.index += 1;
                }
            }
        }
    }
    pub fn next_chunk(&self) -> Option<ChunkRequest<'_>> {
        let entry = self.plan.entries.get(self.index)?;
        let TreeKind::File { size, .. } = entry.kind else {
            return None;
        };
        Some(ChunkRequest {
            path: &entry.path,
            offset: self.offset,
            len: (size - self.offset).min(CHUNK_BYTES as u64) as usize,
        })
    }
    pub fn consume(mut self, bytes: &[u8]) -> Result<Self> {
        let expected = self.next_chunk().ok_or(Error::Chunk)?;
        if bytes.len() != expected.len {
            return Err(Error::Chunk);
        }
        field(&mut self.digest, bytes);
        self.offset += bytes.len() as u64;
        let TreeKind::File { size, .. } = self.plan.entries[self.index].kind else {
            return Err(Error::Topology);
        };
        if self.offset == size {
            self.index += 1;
            self.offset = 0;
            self.advance_headers();
        }
        Ok(self)
    }
    pub fn finish(self) -> Result<String> {
        if self.index != self.plan.entries.len() {
            return Err(Error::Incomplete);
        }
        Ok(format!("sha256:{:x}", self.digest.finalize()))
    }
}

/// The source identity of a tree, given a way to read each exact frame of it.
pub fn tree_source_id(
    plan: TreePlan,
    mut frame: impl FnMut(&str, u64, usize) -> std::io::Result<Vec<u8>>,
) -> std::io::Result<String> {
    let mut digest = TreeDigest::new(plan);
    while let Some(request) = digest.next_chunk() {
        let bytes = frame(request.path, request.offset, request.len)?;
        digest = digest.consume(&bytes).map_err(std::io::Error::other)?;
    }
    source_id(&digest.finish().map_err(std::io::Error::other)?).map_err(std::io::Error::other)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CodeFile {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    pub executable: bool,
}

/// What a worker needs to unpack a code source and name a file that differs. The
/// file hashes only say which file; `source_id` is what proves the whole tree, so a
/// manifest altered along with its files still fails.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CodeManifest {
    pub source_id: String,
    pub directories: Vec<String>,
    pub files: Vec<CodeFile>,
}

impl CodeManifest {
    pub fn plan(&self) -> Result<TreePlan> {
        let policy = Policy {
            max_archive_bytes: MAX_ARCHIVE_BYTES,
            max_source_bytes: MAX_CODE_BYTES,
            max_source_files: crate::artifacts::MAX_FILES,
        };
        // A worker's walks of its copy are bounded by entries, not only by files.
        if self.directories.len() + self.files.len() > crate::artifacts::MAX_FILES {
            return Err(Error::Limit);
        }
        let directories = self.directories.iter().map(|path| TreeEntry {
            path: path.clone(),
            kind: TreeKind::Directory,
        });
        let files = self.files.iter().map(|file| TreeEntry {
            path: file.path.clone(),
            kind: TreeKind::File {
                size: file.bytes,
                executable: file.executable,
            },
        });
        TreePlan::new(directories.chain(files).collect(), &policy)
    }
    /// Paths are safe, parents exist, and the order is the one the content arrives in.
    pub fn validate(&self, source: &str) -> Result<TreePlan> {
        validate_source_id(source)?;
        if self.source_id != source
            || self.files.is_empty()
            || !self.directories.windows(2).all(|w| w[0] < w[1])
            || !self.files.windows(2).all(|w| w[0].path < w[1].path)
        {
            return Err(Error::Identity);
        }
        for file in &self.files {
            validate_archive_digest(&file.sha256)?;
        }
        self.plan()
    }
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|file| file.bytes).sum()
    }
    /// A hash has a fixed length, so this answers before any content has been read.
    pub fn listing_fits(&self) -> bool {
        serde_json::to_vec(self).is_ok_and(|bytes| bytes.len() <= MAX_CODE_LISTING_BYTES)
    }
}

pub fn validate_archive_digest(value: &str) -> Result<&str> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(Error::Identity);
    }
    Ok(value)
}

pub fn source_id(tree_digest: &str) -> Result<String> {
    let value = tree_digest.strip_prefix("sha256:").ok_or(Error::Identity)?;
    validate_archive_digest(value)?;
    Ok(format!("source.{value}"))
}

pub fn validate_source_id(value: &str) -> Result<&str> {
    let suffix = value.strip_prefix("source.").ok_or(Error::Identity)?;
    validate_archive_digest(suffix)?;
    Ok(value)
}

pub(super) fn bounded_json(value: &Value) -> Result<()> {
    let mut pending = vec![(value, 0usize)];
    let mut nodes = 0usize;
    let mut text = 0usize;
    while let Some((value, depth)) = pending.pop() {
        nodes += 1;
        if nodes > 8192 || depth > 32 {
            return Err(Error::Limit);
        }
        match value {
            Value::String(value) => text = text.checked_add(value.len()).ok_or(Error::Limit)?,
            Value::Object(fields) => {
                if fields.len() > 8192usize.saturating_sub(nodes + pending.len()) {
                    return Err(Error::Limit);
                }
                for (k, v) in fields {
                    text = text.checked_add(k.len()).ok_or(Error::Limit)?;
                    pending.push((v, depth + 1));
                }
            }
            Value::Array(values) => {
                if values.len() > 8192usize.saturating_sub(nodes + pending.len()) {
                    return Err(Error::Limit);
                }
                pending.extend(values.iter().map(|v| (v, depth + 1)));
            }
            Value::Number(v) => {
                let raw = v.to_string();
                text = text.checked_add(raw.len()).ok_or(Error::Limit)?;
                if raw.contains(['.', 'e', 'E']) && !v.as_f64().is_some_and(f64::is_finite) {
                    return Err(Error::Metadata);
                }
            }
            _ => {}
        }
        if text > MAX_METADATA_BYTES || pending.len() > 8192 {
            return Err(Error::Limit);
        }
    }
    if canonical::bytes(value).map_err(|_| Error::Metadata)?.len() > MAX_METADATA_BYTES {
        return Err(Error::Limit);
    }
    Ok(())
}

pub(super) fn observation(value: &Value) -> Result<()> {
    bounded_json(value)?;
    let fields = value.as_object().ok_or(Error::Metadata)?;
    if fields.get("kind").and_then(Value::as_str) != Some("archive") {
        return Err(Error::Unsupported);
    }
    validate_archive_digest(
        fields
            .get("sha256")
            .and_then(Value::as_str)
            .ok_or(Error::Metadata)?,
    )?;
    Ok(())
}

/// Preserves bounded unknown provenance; none of it authorizes execution. The
/// archive-only native path deliberately refuses Git/proposal metadata.
#[derive(Clone)]
pub struct Metadata {
    pub(super) value: Value,
}

impl Metadata {
    pub fn new(
        project: &str,
        tree_digest: &str,
        created_at: &str,
        observation_value: &Value,
        policy: &Policy,
    ) -> Result<Self> {
        policy.validate()?;
        identity::validate_id(project).map_err(|_| Error::Identity)?;
        if created_at.is_empty() || created_at.len() > 128 {
            return Err(Error::Metadata);
        }
        observation(observation_value)?;
        let source = source_id(tree_digest)?;
        Self::from_value(
            &json!({"schema_version":1,"project":project,"source_id":source,"tree":"tree","tree_digest":tree_digest,"created_at":created_at,"observation":observation_value}),
            project,
            &source,
            policy,
        )
    }
    pub fn from_value(value: &Value, project: &str, source: &str, policy: &Policy) -> Result<Self> {
        policy.validate()?;
        bounded_json(value)?;
        identity::validate_id(project).map_err(|_| Error::Identity)?;
        validate_source_id(source)?;
        let fields = value.as_object().ok_or(Error::Metadata)?;
        if fields.get("schema_version").and_then(Value::as_u64) != Some(1)
            || fields.get("project").and_then(Value::as_str) != Some(project)
            || fields.get("source_id").and_then(Value::as_str) != Some(source)
            || fields.get("tree").and_then(Value::as_str) != Some("tree")
            || fields
                .get("tree_digest")
                .and_then(Value::as_str)
                .map(source_id)
                .transpose()?
                .as_deref()
                != Some(source)
            || !fields
                .get("created_at")
                .and_then(Value::as_str)
                .is_some_and(|v| !v.is_empty() && v.len() <= 128)
        {
            return Err(Error::Metadata);
        }
        observation(fields.get("observation").ok_or(Error::Unsupported)?)?;
        Ok(Self {
            value: value.clone(),
        })
    }
    pub fn to_value(&self) -> Value {
        self.value.clone()
    }
    pub fn project(&self) -> &str {
        self.value["project"].as_str().expect("validated project")
    }
    pub fn source_id(&self) -> &str {
        self.value["source_id"].as_str().expect("validated source")
    }
    pub fn tree_digest(&self) -> &str {
        self.value["tree_digest"]
            .as_str()
            .expect("validated digest")
    }
    pub fn observation(&self) -> &Value {
        &self.value["observation"]
    }
}

pub fn response(
    metadata: &Metadata,
    current_observation: &Value,
    registration: Value,
    policy: &Policy,
) -> Result<Value> {
    policy.validate()?;
    observation(current_observation)?;
    bounded_json(&registration)?;
    let result = json!({"project":metadata.project(),"source_id":metadata.source_id(),"tree_digest":metadata.tree_digest(),"observation":current_observation,"registration":registration});
    bounded_json(&result)?;
    Ok(result)
}
