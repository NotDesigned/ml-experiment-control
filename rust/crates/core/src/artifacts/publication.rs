//! Backend-resident result bundles. Choices and identities are pure; only an
//! explicit verified ACK can authorize deleting the generated download copy.
use super::*;
use crate::slurm::helper::{FrozenIntent, valid_digest};

pub const CONTRACT: &str = "backend-artifacts.v1";
pub const MAX_SKIPPED_ROWS: usize = 1024;
const MAX_SKIPPED_PATH: usize = 512;
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    #[serde(default)]
    pub required_files: Vec<String>,
}
impl Policy {
    pub fn validate(&self) -> Result<()> {
        let mut names = BTreeSet::new();
        // Required paths are relative to OUTPUT_DIR. A leading `outputs` is almost
        // certainly that mistake, and accepting it would only surface after training.
        if self.required_files.len() > MAX_FILES
            || self.required_files.iter().any(|p| {
                !export_path(p) || p == "outputs" || p.starts_with("outputs/") || !names.insert(p)
            })
        {
            return Err(Error::Receipt);
        }
        Ok(())
    }
    pub fn check(&self, files: &[FileReceipt]) -> Result<()> {
        self.validate()?;
        if self
            .required_files
            .iter()
            .any(|p| !files.iter().any(|f| f.path == *p))
        {
            return Err(Error::Receipt);
        }
        Ok(())
    }
}
pub fn export_path(path: &str) -> bool {
    receipt_path(path) && !path.chars().any(char::is_control)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkipReason {
    SymbolicLink,
    SpecialFile,
    /// The name is not UTF-8, or holds a control character or backslash, or the path
    /// is too long or too deep.
    UnsupportedPath,
    /// The archive holds as many files as a receipt can list.
    FileLimit,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkippedPath {
    pub path: String,
    pub reason: SkipReason,
}
/// What the archive leaves out. This list is the only record of what is missing:
/// nothing else compares the archive with the original directory. A row naming a
/// directory covers what lies beneath it, though a required file there is still
/// archived. `.` is OUTPUT_DIR itself. A path is for reading, not for opening: control
/// characters are escaped and a very long path is cut short. `unlisted` counts entries
/// skipped after the rows ran out or past a directory's listing limit.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Skipped {
    pub paths: Vec<SkippedPath>,
    pub unlisted: u64,
}
impl Skipped {
    pub fn add(&mut self, path: &str, reason: SkipReason) {
        if self.paths.len() >= MAX_SKIPPED_ROWS {
            self.unlisted = self.unlisted.saturating_add(1);
            return;
        }
        let mut shown = String::new();
        for c in path.chars() {
            if shown.len() >= MAX_SKIPPED_PATH {
                shown.push_str("...");
                break;
            }
            if c.is_control() {
                shown.extend(c.escape_default());
            } else {
                shown.push(c);
            }
        }
        self.paths.push(SkippedPath {
            path: shown,
            reason,
        });
    }
    fn validate(&self) -> Result<()> {
        if self.paths.len() > MAX_SKIPPED_ROWS
            || self.paths.iter().any(|row| {
                row.path.is_empty()
                    || row.path.len() > MAX_SKIPPED_PATH + 16
                    || row.path.chars().any(char::is_control)
            })
        {
            return Err(Error::Receipt);
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bundle {
    pub contract: String,
    pub intent_sha256: String,
    pub config_sha256: String,
    pub archive: ArchiveReceipt,
    pub skipped: Skipped,
}
impl Bundle {
    pub fn validate(&self) -> Result<()> {
        validate_receipt(&self.archive)?;
        self.skipped.validate()?;
        if self.contract != CONTRACT
            || !valid_digest(&self.intent_sha256)
            || !valid_digest(&self.config_sha256)
            || self.archive.files.iter().any(|f| !export_path(&f.path))
        {
            return Err(Error::Receipt);
        }
        Ok(())
    }
    pub fn bind(&self, intent: &FrozenIntent, config: Option<&str>) -> Result<()> {
        self.validate()?;
        if self.intent_sha256 != intent.digest().map_err(|_| Error::Identity)?
            || self.archive.project != intent.scope.project
            || self.archive.run_id != intent.scope.run_id
            || self.archive.attempt_id != intent.scope.attempt_id
            || config.is_some_and(|v| v != self.config_sha256)
        {
            return Err(Error::Identity);
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct State {
    pub bundle: Bundle,
    pub retention: Retention,
    pub acknowledgement: Option<Acknowledgement>,
}
impl State {
    pub fn new(bundle: Bundle) -> Result<Self> {
        bundle.validate()?;
        Ok(Self {
            retention: Retention {
                status: RetentionStatus::Keep,
                sha256: bundle.archive.sha256.clone(),
                release_after: None,
                released_at: None,
            },
            bundle,
            acknowledgement: None,
        })
    }
    pub fn validate(&self) -> Result<()> {
        self.bundle.validate()?;
        validate_retention(&self.retention, &self.bundle.archive.sha256)?;
        if let Some(ack) = &self.acknowledgement {
            proof_matches(&self.bundle.archive, &ack.proof)?;
            timestamp(&ack.verified_at)?;
            if self.retention.status != RetentionStatus::Keep
                && self.retention.release_after.as_ref() != Some(&ack.verified_at)
            {
                return Err(Error::Transition);
            }
        } else if self.retention.status != RetentionStatus::Keep {
            return Err(Error::Transition);
        }
        Ok(())
    }
    /// Remote observations may complete an ACK, but cannot undo a durable
    /// local release intent after its response was lost.
    pub fn validate_successor(&self, next: &Self) -> Result<()> {
        self.validate()?;
        next.validate()?;
        let rank = |status| match status {
            RetentionStatus::Keep => 0,
            RetentionStatus::Scheduled => 1,
            RetentionStatus::Releasing => 2,
            RetentionStatus::Released => 3,
        };
        if self.bundle != next.bundle
            || rank(next.retention.status) < rank(self.retention.status)
            || self.retention.status == RetentionStatus::Released && self != next
        {
            return Err(Error::Transition);
        }
        if let Some(old) = &self.acknowledgement {
            if next.acknowledgement.as_ref().map(|a| &a.proof) != Some(&old.proof) {
                return Err(Error::ProofConflict);
            }
        }
        Ok(())
    }
    pub fn available(&self) -> Result<bool> {
        self.validate()?;
        Ok(self.retention.status == RetentionStatus::Keep)
    }
    /// An exact duplicate ACK is idempotent, including after release. A KEEP
    /// receipt can later be explicitly released; release cannot revert to KEEP.
    pub fn acknowledge(
        &self,
        proof: DownloadProof,
        verified_at: &str,
        release: bool,
    ) -> Result<Self> {
        self.validate()?;
        let (ack, retention) =
            super::acknowledge(&self.bundle.archive, proof, verified_at, release)?;
        if let Some(old) = &self.acknowledgement {
            if old.proof != ack.proof {
                return Err(Error::ProofConflict);
            }
            if self.retention.status != RetentionStatus::Keep || !release {
                return Ok(self.clone());
            }
        }
        Ok(Self {
            bundle: self.bundle.clone(),
            retention,
            acknowledgement: Some(ack),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    Collect,
    Download {
        sha256: String,
    },
    Acknowledge {
        proof: DownloadProof,
        verified_at: String,
        release: bool,
    },
}
impl Command {
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Download { sha256: value } if !sha256(value) => Err(Error::Identity),
            Self::Acknowledge {
                proof, verified_at, ..
            } => {
                timestamp(verified_at)?;
                if !sha256(&proof.archive_sha256)
                    || proof.archive_bytes == 0
                    || proof.files.len() > MAX_FILES
                {
                    return Err(Error::ProofConflict);
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests;
