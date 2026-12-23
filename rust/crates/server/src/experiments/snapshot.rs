//! Evidence reads. Only fixed names below an exact manifested Attempt
//! are opened. File mtime is provenance, never a daemon heartbeat or freshness.
use super::{Document, Error, Provenance};
use ml_exp_io::directory::Directory;
use serde::Serialize;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::{
    ffi::OsStr,
    io::{Read, Seek, SeekFrom},
    time::UNIX_EPOCH,
};

mod reads;
pub(super) use reads::{heavy, unloaded};

const MAX_TAIL_BYTES: u64 = 1024 * 1024;
const MAX_TAIL_LINES: usize = 10_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum EvidenceProblem {
    Io,
    InvalidJson,
    IdentityConflict,
    Truncated,
    PartialFinalLine,
    InvalidUtf8,
    MalformedRecord,
    ForeignRecord,
    NotLoaded,
    NoExplicitCurrent,
    CurrentAttemptUnavailable,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Diagnostic {
    pub source: String,
    pub code: EvidenceProblem,
    pub count: usize,
}

// No Debug: any record or log can include user environment values.
#[derive(Clone, Serialize)]
#[serde(tag = "availability", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum EvidenceDocument {
    Missing,
    Present {
        source: String,
        metadata: Map<String, Value>,
        raw_sha256: String,
        modified_at_unix: Option<f64>,
    },
    Unavailable {
        source: String,
        code: EvidenceProblem,
    },
}
impl EvidenceDocument {
    pub fn metadata(&self) -> Option<&Map<String, Value>> {
        match self {
            Self::Present { metadata, .. } => Some(metadata),
            _ => None,
        }
    }
}
#[derive(Clone, Serialize)]
pub struct LogTail {
    pub source: Option<String>,
    pub lines: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub head_lines: Vec<String>,
    pub available_lines: usize,
    pub truncated: bool,
    pub offset_bytes: u64,
    pub sampled_bytes: u64,
    pub modified_at_unix: Option<f64>,
    pub diagnostics: Vec<Diagnostic>,
}
#[derive(Clone, Serialize)]
pub struct MetricTail {
    pub source: Option<String>,
    pub records: Vec<Value>,
    pub source_attempt_id: Option<String>,
    pub truncated: bool,
    pub diagnostics: Vec<Diagnostic>,
}
#[derive(Clone, Serialize)]
pub struct AttemptSnapshot {
    pub attempt_id: String,
    pub manifest: Document,
    pub provenance: Provenance,
    pub status: EvidenceDocument,
    /// Set from a worker observation; never read from a file.
    pub collection: EvidenceDocument,
    pub stdout: LogTail,
    pub stderr: LogTail,
    pub metrics: MetricTail,
}
#[derive(Clone, Serialize)]
pub struct Snapshot {
    pub project: String,
    pub run_id: String,
    pub run: Document,
    pub current_status: EvidenceDocument,
    pub current_attempt_id: Option<String>,
    pub current_selection_source: Option<String>,
    pub attempts: Vec<AttemptSnapshot>,
    pub diagnostics: Vec<Diagnostic>,
}

pub(super) fn manifest(
    directory: &Directory,
    source: super::ManifestSource,
) -> Result<Document, Error> {
    let name = OsStr::new(source.filename());
    if !directory.entry_exists(name)? {
        return Err(Error::Missing);
    }
    let mut file = directory.open_regular_read(name)?;
    let length = file.metadata()?.len();
    let mut bytes = Vec::new();
    (&mut file).take(length + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != length {
        return Err(Error::BytesChanged);
    }
    Ok(Document::decode(&bytes, source)?)
}
fn diagnostic(source: &str, code: EvidenceProblem, count: usize) -> Diagnostic {
    Diagnostic {
        source: source.into(),
        code,
        count,
    }
}
fn modified(metadata: &std::fs::Metadata) -> Option<f64> {
    metadata
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|v| v.as_secs_f64())
}
fn unavailable(source: &str, code: EvidenceProblem) -> EvidenceDocument {
    EvidenceDocument::Unavailable {
        source: source.into(),
        code,
    }
}
fn identity_conflict(
    map: &Map<String, Value>,
    project: &str,
    run: &str,
    attempt: Option<&str>,
) -> bool {
    [
        ("project", Some(project)),
        ("run_id", Some(run)),
        ("attempt_id", attempt),
    ]
    .into_iter()
    .any(|(key, expected)| {
        expected.is_some_and(|expected| {
            map.get(key)
                .is_some_and(|value| !value.is_null() && value.as_str() != Some(expected))
        })
    })
}
pub(super) fn evidence(
    directory: &Directory,
    filename: &str,
    source: &str,
    project: &str,
    run: &str,
    attempt: Option<&str>,
) -> EvidenceDocument {
    match directory.entry_exists(OsStr::new(filename)) {
        Ok(false) => return EvidenceDocument::Missing,
        Err(_) => return unavailable(source, EvidenceProblem::Io),
        Ok(true) => {}
    }
    let result = (|| {
        let mut file = directory
            .open_regular_read(OsStr::new(filename))
            .map_err(why!(EvidenceProblem::Io))?;
        let before = file.metadata().map_err(why!(EvidenceProblem::Io))?;
        let mut bytes = Vec::new();
        (&mut file)
            .take(before.len() + 1)
            .read_to_end(&mut bytes)
            .map_err(why!(EvidenceProblem::Io))?;
        if bytes.len() as u64 != before.len() {
            return Err(EvidenceProblem::Io);
        }
        let map = ml_exp_core::json::mapping(&bytes).map_err(why!(EvidenceProblem::InvalidJson))?;
        if identity_conflict(&map, project, run, attempt) {
            return Err(EvidenceProblem::IdentityConflict);
        }
        Ok(EvidenceDocument::Present {
            source: source.into(),
            metadata: map,
            raw_sha256: format!("sha256:{:x}", Sha256::digest(&bytes)),
            modified_at_unix: modified(&before),
        })
    })();
    result.unwrap_or_else(|code| unavailable(source, code))
}

pub(super) fn current(
    status: &EvidenceDocument,
    attempts: &[String],
) -> (Option<String>, Option<String>, Vec<Diagnostic>) {
    let not_named = || {
        (
            None,
            None,
            vec![diagnostic(
                "status.json",
                EvidenceProblem::NoExplicitCurrent,
                1,
            )],
        )
    };
    match status {
        EvidenceDocument::Missing => not_named(),
        EvidenceDocument::Unavailable { source, code } => {
            (None, None, vec![diagnostic(source, *code, 1)])
        }
        EvidenceDocument::Present {
            source, metadata, ..
        } => {
            let Some(value) = metadata.get("attempt_id").filter(|value| !value.is_null()) else {
                return not_named();
            };
            let Some(attempt) = value
                .as_str()
                .filter(|id| ml_exp_core::identity::validate_id(id).is_ok())
            else {
                return (
                    None,
                    None,
                    vec![diagnostic(source, EvidenceProblem::IdentityConflict, 1)],
                );
            };
            if attempts.iter().filter(|id| id.as_str() == attempt).count() == 1 {
                (Some(attempt.into()), Some(source.clone()), Vec::new())
            } else {
                (
                    None,
                    None,
                    vec![diagnostic(
                        source,
                        EvidenceProblem::CurrentAttemptUnavailable,
                        1,
                    )],
                )
            }
        }
    }
}
struct TailBytes {
    bytes: Vec<u8>,
    offset: u64,
    sampled: u64,
    truncated: bool,
    modified: Option<f64>,
}
fn text_line_end(bytes: &[u8], offset: usize) -> Option<usize> {
    let suffix = &bytes[offset..];
    match suffix[0] {
        b'\r' => Some(offset + if suffix.get(1) == Some(&b'\n') { 2 } else { 1 }),
        b'\n' | 0x0b | 0x0c | 0x1c..=0x1e => Some(offset + 1),
        0xc2 if suffix.starts_with(b"\xc2\x85") => Some(offset + 2),
        0xe2 if suffix.starts_with(b"\xe2\x80\xa8") || suffix.starts_with(b"\xe2\x80\xa9") => {
            Some(offset + 3)
        }
        _ => None,
    }
}
/// Unicode text line splitting, including CRLF as one separator and no
/// extra empty record after a terminal separator. JSONL keeps its LF framing.
fn text_lines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut offset = 0;
    while offset < text.len() {
        if let Some(end) = text_line_end(text.as_bytes(), offset) {
            lines.push(&text[start..offset]);
            start = end;
            offset = end;
        } else {
            offset += text[offset..]
                .chars()
                .next()
                .expect("nonempty suffix")
                .len_utf8();
        }
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}
fn tail_bytes(
    directory: &Directory,
    filename: &str,
    text: bool,
) -> Result<TailBytes, EvidenceProblem> {
    let mut file = directory
        .open_regular_read(OsStr::new(filename))
        .map_err(why!(EvidenceProblem::Io))?;
    let before = file.metadata().map_err(why!(EvidenceProblem::Io))?;
    let start = before.len().saturating_sub(MAX_TAIL_BYTES);
    // Retain a preceding full separator so an aligned UTF-8 boundary or CRLF
    // does not discard its following complete line.
    let window = start.saturating_sub(if text { 3 } else { 1 });
    file.seek(SeekFrom::Start(window))
        .map_err(why!(EvidenceProblem::Io))?;
    let mut bytes = Vec::new();
    (&mut file)
        .take(before.len() - window)
        .read_to_end(&mut bytes)
        .map_err(why!(EvidenceProblem::Io))?;
    if bytes.len() as u64 != before.len() - window {
        return Err(EvidenceProblem::Io);
    }
    let mut offset = window;
    if start > 0 {
        let minimum = (start - window) as usize;
        let drop = (0..bytes.len())
            .filter_map(|index| {
                if text {
                    text_line_end(&bytes, index)
                } else {
                    (bytes[index] == b'\n').then_some(index + 1)
                }
            })
            .find(|end| *end >= minimum)
            .unwrap_or(bytes.len());
        offset += drop as u64;
        bytes.drain(..drop);
    }
    Ok(TailBytes {
        sampled: bytes.len() as u64,
        bytes,
        offset,
        truncated: start > 0,
        modified: modified(&before),
    })
}
fn head_lines_from_file(directory: &Directory, filename: &str) -> Vec<String> {
    const MAX_HEAD_BYTES: u64 = 64 * 1024;
    const MAX_HEAD_LINES: usize = 500;
    let Ok(mut file) = directory.open_regular_read(OsStr::new(filename)) else {
        return Vec::new();
    };
    let mut bytes = Vec::new();
    if (&mut file)
        .take(MAX_HEAD_BYTES)
        .read_to_end(&mut bytes)
        .is_err()
    {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&bytes);
    let mut lines: Vec<String> = text_lines(&text).into_iter().map(str::to_owned).collect();
    if bytes.len() as u64 == MAX_HEAD_BYTES && !bytes.ends_with(b"\n") && lines.len() > 1 {
        lines.pop();
    }
    lines.truncate(MAX_HEAD_LINES);
    lines
}
