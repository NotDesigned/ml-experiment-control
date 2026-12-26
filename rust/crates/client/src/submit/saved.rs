//! The remembered submission, and parsers for times and variables.
use super::*;

/// Everything derived before anything is sent.
#[derive(Debug, PartialEq)]
pub struct Plan {
    pub request_id: String,
    pub preparation_id: String,
    pub run_id: String,
    pub base_image: String,
    pub executor: String,
    pub gpus: u32,
    pub cpus: u32,
    pub memory_gb: u32,
    pub max_gpu_hours: f64,
    /// `None` where the executor has no such choice.
    pub allocation: Option<String>,
    /// Prebuilt runtime ID on a bare-metal executor (`None` when building from Dockerfile).
    pub prebuilt_runtime_id: Option<String>,
}

pub struct Hooks<'a> {
    /// Shown what will be spent. Returning false stops before anything is sent.
    pub confirm: &'a mut dyn FnMut(&str) -> Result<bool, Error>,
    pub progress: &'a mut dyn FnMut(&str),
    pub poll: Duration,
    pub deadline: Duration,
    /// How long to wait for a server that reports nothing about a job before saying so.
    pub silence: Duration,
    /// Keep showing the backend's status until the job ends.
    pub follow: bool,
    pub follow_poll: Duration,
}

/// The last submission from this machine, so short commands need no identifiers.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Latest {
    pub project: String,
    pub run_id: String,
    /// None while it is still being prepared: nothing can be running yet.
    pub submission_id: Option<String>,
    /// A send began and its outcome was never learned. Repeating `retry` must find
    /// out what happened to this one rather than start another.
    #[serde(default)]
    pub unsettled: bool,
}

pub(super) const LATEST: &str = "latest.json";

pub(super) const RUNS: &str = "runs";

/// Only a convenience: failing to save this must not disturb a submission.
pub(super) fn remember(directory: &Path, latest: &Latest) {
    let Ok(bytes) = serde_json::to_vec(latest) else {
        return;
    };
    // Whatever this acted on is now the latest, even if it was named. Each Run also keeps
    // its own record, so it can still be named after a newer one.
    let root = records_root(directory);
    let _ = ml_exp_io::write_atomic(&root.join(LATEST), &bytes, false);
    let own = run_records(root, &latest.project, &latest.run_id);
    if std::fs::create_dir_all(&own).is_ok() {
        let _ = ml_exp_io::write_atomic(&own.join(LATEST), &bytes, false);
    }
}

pub(super) fn run_records(root: &Path, project: &str, run: &str) -> PathBuf {
    root.join(RUNS).join(project).join(run)
}

/// The directory holding the latest record, given it or a named Run's records beneath it.
pub(super) fn records_root(directory: &Path) -> &Path {
    let mut above = directory.ancestors();
    match (above.nth(2), above.next()) {
        (Some(runs), Some(root)) if runs.file_name() == Some(OsStr::new(RUNS)) => root,
        _ => directory,
    }
}

/// Where the record of a named Run is kept, for the commands that act on the latest
/// one by default. `--project` is only needed when two Projects used the same Run name.
pub fn run_directory(directory: &Path, project: Option<&str>, run: &str) -> Result<PathBuf, Error> {
    let runs = directory.join(RUNS);
    let valid = |id: &str| {
        ml_exp_core::identity::validate_id(id)
            .map(|_| ())
            .map_err(|_| Error::Submit(format!("{id} is not a valid name")))
    };
    valid(run)?;
    let unknown = || {
        Error::Submit(format!(
            "this machine has no record of submitting {run}; `ml-exp run --help` acts on a \
             Submission by its ID"
        ))
    };
    if let Some(project) = project {
        valid(project)?;
        let found = runs.join(project).join(run);
        return if found.join(LATEST).is_file() {
            Ok(found)
        } else {
            Err(unknown())
        };
    }
    let entries = std::fs::read_dir(&runs).map_err(|_| unknown())?;
    let paths = entries.flatten().map(|entry| entry.path().join(run));
    unique_record(
        paths.filter(|path| path.join(LATEST).is_file()).map(Ok),
        run,
    )?
    .ok_or_else(unknown)
}

fn unique_record(
    paths: impl Iterator<Item = Result<PathBuf, Error>>,
    run: &str,
) -> Result<Option<PathBuf>, Error> {
    let mut found = None;
    for path in paths {
        if found.replace(path?).is_some() {
            return Err(Error::Submit(format!(
                "more than one Project has a Run named {run}; say which with --project"
            )));
        }
    }
    Ok(found)
}

/// Resolve a bare observation name without updating either submission pointer.
pub fn remembered_project(directory: &Path, run: &str) -> Result<Option<String>, Error> {
    ml_exp_core::identity::validate_observation_id(run)
        .map_err(|_| Error::Observation("invalid Run name"))?;
    let unavailable = || Error::Observation("cannot verify local Run records; specify PROJECT/RUN");
    let entries = match std::fs::read_dir(directory.join(RUNS)) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(unavailable()),
    };
    let paths = entries.filter_map(|entry| {
        let Ok(entry) = entry else {
            return Some(Err(unavailable()));
        };
        let path = entry.path().join(run);
        match path.join(LATEST).try_exists() {
            Ok(true) => Some(Ok(path)),
            Ok(false) => None,
            Err(_) => Some(Err(unavailable())),
        }
    });
    let Some(path) = unique_record(paths, run)? else {
        return Ok(None);
    };
    let record = latest(&path).map_err(|_| unavailable())?;
    if record.run_id != run
        || ml_exp_core::identity::validate_id(&record.project).is_err()
        || path != run_records(directory, &record.project, run)
    {
        return Err(unavailable());
    }
    Ok(Some(record.project))
}

pub fn latest(directory: &Path) -> Result<Latest, Error> {
    let none = || {
        Error::Observation(
            "no submission from this machine yet; use `ml-exp submit`, or name one with --project and --run",
        )
    };
    let bytes = ml_exp_io::read_private(&directory.join(LATEST), 4096, true).map_err(|_| none())?;
    serde_json::from_slice(&bytes).map_err(|_| none())
}

/// The latest Submission, for commands that need one to exist.
pub(super) fn sent(latest: &Latest) -> Result<&str, Error> {
    latest.submission_id.as_deref().ok_or_else(|| {
        Error::Submit(format!(
            "the latest `ml-exp submit`, {}, has not sent a job. Any earlier job is unaffected; \
             `ml-exp run --help` acts on one by its ID",
            latest.run_id
        ))
    })
}

/// `0` (unlimited), `90`, `90s`, `30m`, `2h` or `1d`.
pub fn parse_timeout(value: &str) -> Result<u64, String> {
    let trimmed = value.trim();
    if trimmed == "0" || trimmed == "0s" {
        return Ok(0);
    }
    parse_time(trimmed)
}

/// `90`, `90s`, `10m`, `2h`, `1d`, or units from large to small such as `3h30m`.
pub fn parse_time(value: &str) -> Result<u64, String> {
    let invalid = || "use a time such as 90s, 10m, 2h, 3h30m or 1d".to_owned();
    if let Ok(seconds) = value.parse::<u64>() {
        return if seconds > 0 {
            Ok(seconds)
        } else {
            Err(invalid())
        };
    }
    let (mut total, mut rest, mut previous) = (0u64, value, u64::MAX);
    while !rest.is_empty() {
        let end = rest
            .find(|c: char| !c.is_ascii_digit())
            .ok_or_else(invalid)?;
        let factor = match rest.as_bytes()[end] {
            b's' => 1,
            b'm' => 60,
            b'h' => 3600,
            b'd' => 86400,
            _ => return Err(invalid()),
        };
        if factor >= previous {
            return Err(invalid());
        }
        total = rest[..end]
            .parse::<u64>()
            .ok()
            .and_then(|n| n.checked_mul(factor))
            .and_then(|n| n.checked_add(total))
            .ok_or_else(invalid)?;
        previous = factor;
        rest = &rest[end + 1..];
    }
    if total == 0 {
        return Err(invalid());
    }
    Ok(total)
}

/// `KEY=VALUE`.
pub fn parse_env(value: &str) -> Result<(String, String), String> {
    value
        .split_once('=')
        .filter(|(key, _)| !key.is_empty())
        .map(|(key, value)| (key.to_owned(), value.to_owned()))
        .ok_or_else(|| "use KEY=VALUE".into())
}

/// `NAME=asset.HASH` or `NAME=@ALIAS`.
pub fn parse_data(value: &str) -> Result<(String, String), String> {
    let Some((name, target)) = value.split_once('=') else {
        return Err(
            "use NAME=asset.HASH or NAME=@ALIAS (for pre-staged shared datasets use `--shared-data NAME`; if passing `--dataset` to your training script, place it after `--`)"
                .into(),
        );
    };
    if name.is_empty() {
        return Err(
            "use NAME=asset.HASH or NAME=@ALIAS (for pre-staged shared datasets use `--shared-data NAME`)"
                .into(),
        );
    }
    if target.starts_with("asset.") {
        return Ok((name.to_owned(), target.to_owned()));
    }
    if let Some(alias) = target.strip_prefix('@') {
        if ml_exp_core::identity::validate_id(alias).is_ok() {
            return Ok((name.to_owned(), target.to_owned()));
        }
    }
    Err("use NAME=asset.HASH or NAME=@ALIAS; ml-exp data upload --alias sets an alias".into())
}

/// `mlflow,wandb`, `mlflow`, `wandb` or `none`.
pub fn parse_tracking(value: &str) -> Result<Tracking, String> {
    let usage = || "choose from `mlflow`, `wandb`, `mlflow,wandb` and `none`".to_owned();
    let parts: Vec<&str> = value.split(',').map(str::trim).collect();
    if parts.is_empty() || parts.contains(&"") {
        return Err(usage());
    }
    if parts.iter().any(|part| part.eq_ignore_ascii_case("none")) {
        return if parts.len() == 1 {
            Ok(Tracking {
                mlflow: false,
                wandb: false,
            })
        } else {
            Err("use `none` by itself, or choose from `mlflow` and `wandb`".into())
        };
    }
    let mut tracking = Tracking {
        mlflow: false,
        wandb: false,
    };
    for part in parts {
        if part.eq_ignore_ascii_case("mlflow") {
            tracking.mlflow = true;
        } else if part.eq_ignore_ascii_case("wandb") {
            tracking.wandb = true;
        } else {
            return Err(usage());
        }
    }
    Ok(tracking)
}

/// One instruction per entry: continuations joined, comments gone, as the builder reads them.
pub(crate) fn instructions(dockerfile: &str) -> Vec<String> {
    let mut all = Vec::new();
    let mut current = String::new();
    for line in dockerfile.lines().map(str::trim) {
        if line.starts_with('#') {
            continue;
        }
        if let Some(head) = line.strip_suffix('\\') {
            current.push_str(head);
            current.push(' ');
        } else {
            current.push_str(line);
            all.push(std::mem::take(&mut current));
        }
    }
    all.push(current);
    all
}

/// The last external image, which the builder requires `base_image` to equal. The
/// builder's parser stays the authority: this saves writing the digest twice, and
/// refuses what the builder is known to refuse before anything is confirmed or sent.
pub fn base_image(dockerfile: &str) -> Result<String, Error> {
    let refused = Error::Submit;
    for line in dockerfile.lines() {
        if let Some(comment) = line.trim().strip_prefix('#') {
            let word = comment.trim_start().to_ascii_lowercase();
            if ["syntax", "escape"].iter().any(|directive| {
                word.strip_prefix(directive)
                    .is_some_and(|rest| rest.trim_start().starts_with('='))
            }) {
                return Err(refused(
                    "the builder does not support `# syntax=` or `# escape=`; remove that line"
                        .into(),
                ));
            }
        }
    }
    let mut stages = Vec::new();
    let mut last = None;
    for line in instructions(dockerfile) {
        let mut words = line.split_whitespace();
        if !words
            .next()
            .is_some_and(|word| word.eq_ignore_ascii_case("FROM"))
        {
            continue;
        }
        let mut parts: Vec<&str> = words.map(|word| word.trim_matches(['"', '\''])).collect();
        if let Some(flag) = parts.first().filter(|word| word.starts_with("--")) {
            if *flag != "--platform=linux/amd64" {
                return Err(refused(format!(
                    "the builder supports only linux/amd64 and no other FROM option, not {flag}"
                )));
            }
            parts.remove(0);
        }
        let named = parts.len() == 3 && parts[1].eq_ignore_ascii_case("AS");
        if parts.len() != 1 && !named {
            return Err(refused(format!(
                "this FROM is not one the builder accepts: {line}"
            )));
        }
        let image = parts[0];
        if image != "scratch" && !stages.contains(&image.to_ascii_lowercase()) {
            if !pinned(image) {
                return Err(refused(format!(
                    "FROM {image} must be pinned as IMAGE@sha256:DIGEST; \
                     `docker buildx imagetools inspect IMAGE` prints the digest"
                )));
            }
            last = Some(image.to_owned());
        }
        if named {
            stages.push(parts[2].to_ascii_lowercase());
        }
    }
    last.ok_or_else(|| {
        refused(
            "the Dockerfile needs a FROM pinned as IMAGE@sha256:DIGEST; \
             `docker buildx imagetools inspect IMAGE` prints the digest"
                .into(),
        )
    })
}

pub(super) fn pinned(image: &str) -> bool {
    image.split_once("@sha256:").is_some_and(|(name, digest)| {
        !name.is_empty()
            && digest.len() == 64
            && digest
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    })
}
