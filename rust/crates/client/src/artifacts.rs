//! Exact result requests plus a streaming local verification shell. Complete
//! files are durable before ACK; GET/download never authorizes deletion alone.
use crate::{Client, Error, session};
use ml_exp_core::{
    artifacts::{self, publication::State},
    multipart,
    operations::validate_action_id,
};
use ml_exp_io::directory::Directory;
use serde_json::{Value, json};
use std::{
    fs::File,
    path::{Path, PathBuf},
};
mod collecting;
use collecting::collector;
pub use collecting::{Collection, collect_files, collector_message};
mod files;
use files::download_replacing;
pub use files::{
    cat as cat_file, download as download_file, download_cat_file, list as files,
    logs as verified_logs,
};

mod download;
mod unpack;
#[cfg(test)]
use download::{ArchiveTransport, extraction_error, unpack_download, verify_existing_archive};
pub use download::{download_and_extract, download_and_extract_filtered};
use download::{download_verified, local_output, matches_any_result_glob};
use unpack::unpack_tar_into_filtered;

#[derive(Clone, Copy)]
enum Selection<'a> {
    Exact(&'a str),
    Cat(&'a str),
}

impl Selection<'_> {
    fn validate(self) -> Result<(), Error> {
        self.resolve(|_| Some(())).ok_or_else(|| match self {
            Self::Exact(_) => invalid(),
            Self::Cat(path) => Error::Submit(format!("invalid relative path for cat: {path}")),
        })
    }

    fn find(self, files: &[artifacts::FileReceipt]) -> Option<&artifacts::FileReceipt> {
        self.resolve(|path| files.iter().find(|file| file.path == path))
    }

    fn resolve<T>(self, accept: impl Fn(&str) -> Option<T>) -> Option<T> {
        use artifacts::publication::export_path;

        let exact = |path: &str| export_path(path).then(|| accept(path)).flatten();
        let requested = match self {
            Self::Exact(path) => return exact(path),
            Self::Cat(path) => path,
        };
        // Spaces belong to the name, including when toggling the archive prefix.
        let lookup = |path: &str| {
            exact(path).or_else(|| match path.strip_prefix("outputs/") {
                Some(relative) => exact(relative),
                None => exact(&format!("outputs/{path}")),
            })
        };
        let literal = requested.trim_start_matches("./");
        lookup(literal).or_else(|| {
            let trimmed = requested.trim().trim_start_matches("./");
            if trimmed == literal {
                return None;
            }
            lookup(trimmed)
        })
    }
}

#[derive(Clone)]
pub struct Plan {
    path: String,
    body: Option<Vec<u8>>,
    action: String,
}
impl Plan {
    pub(crate) fn path(&self) -> &str {
        &self.path
    }
    pub(crate) fn body(&self) -> Option<&[u8]> {
        self.body.as_deref()
    }
}
fn invalid() -> Error {
    Error::Observation("invalid exact artifact identity or archive proof; no acknowledgement sent")
}
fn enabled(health: &Value) -> Result<(), Error> {
    session::validate_health(health)?;
    session::require(
        health,
        "native-artifacts.v1",
        "server has not enabled native-artifacts.v1",
    )?;
    Ok(())
}
pub fn plan(action: &str, operation: &str, body: Option<Value>) -> Result<Plan, Error> {
    validate_action_id(action).map_err(|_| invalid())?;
    if !matches!(
        (operation, body.is_some()),
        ("artifacts", false)
            | ("collect", true)
            | ("acknowledge", true)
            | ("download-ticket", true)
    ) {
        return Err(invalid());
    }
    let body = body
        .map(|v| serde_json::to_vec(&v).map_err(|_| invalid()))
        .transpose()?;
    if body.as_ref().is_some_and(|b| b.len() > 8 * 1024 * 1024) {
        return Err(invalid());
    }
    Ok(Plan {
        path: format!("/api/submissions/{action}/{operation}"),
        body,
        action: action.into(),
    })
}
pub fn validate(plan: &Plan, value: Value) -> Result<(Value, State), Error> {
    if value["submission_id"] != plan.action || value["scheduler_mutation_performed"] != false {
        return Err(Error::Response);
    }
    let state: State =
        serde_json::from_value(value["state"].clone()).map_err(|_| Error::Response)?;
    state.validate().map_err(|_| Error::Response)?;
    if value["download_available"] != state.available().map_err(|_| Error::Response)? {
        return Err(Error::Response);
    }
    Ok((value, state))
}
pub fn observe(
    client: &Client,
    action: &str,
    collect: bool,
    health: &Value,
) -> Result<Value, Error> {
    enabled(health)?;
    let plan = plan(
        action,
        if collect { "collect" } else { "artifacts" },
        if collect { Some(json!({})) } else { None },
    )?;
    let result = client.send_artifact(&plan)?;
    if collect
        && result["submission_id"] == action
        && result["status"] == "COLLECTING"
        && result["download_available"] == false
        && result["training_replayed"] == false
        && result["synchronization"]["resources"]["gpus"] == 0
    {
        let digest = ml_exp_core::canonical::digest(&json!(["native-cloud-collect.v1", action]))
            .map_err(|_| Error::Response)?;
        if result["synchronization"]["request_id"] != digest[..32]
            || result["synchronization"]["training_replayed"] != false
        {
            return Err(Error::Response);
        }
        let mut result = result;
        result["collector"] = collector(action, &result);
        return Ok(result);
    }
    Ok(validate(&plan, result)?.0)
}
pub struct DownloadPlan {
    path: String,
    bytes: u64,
}
impl DownloadPlan {
    pub(crate) fn path(&self) -> &str {
        &self.path
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}
fn destination(path: &Path) -> Result<PathBuf, Error> {
    let path = if path.is_absolute() {
        path.to_owned()
    } else {
        std::env::current_dir().map_err(|_| invalid())?.join(path)
    };
    if path.file_name().is_none()
        || path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(invalid());
    }
    let parent = resolved(path.parent().ok_or_else(invalid)?).map_err(|_| invalid())?;
    Directory::open(&parent, false).map_err(|_| invalid())?;
    Ok(parent.join(path.file_name().ok_or_else(invalid)?))
}
/// The user chose this directory, so links leading to it are theirs. Resolve them once;
/// everything below the result is still opened without following links. Windows keeps the
/// given path, where canonical paths take the verbatim form.
fn resolved(dir: &Path) -> std::io::Result<PathBuf> {
    if cfg!(unix) {
        dir.canonicalize()
    } else {
        Ok(dir.to_owned())
    }
}
fn output_directory(dir: &Path) -> Result<(PathBuf, Directory), Error> {
    if cfg!(unix) {
        std::fs::create_dir_all(dir).map_err(local_output)?;
    }
    let dir = resolved(dir).map_err(local_output)?;
    let root = Directory::open(&dir, true).map_err(local_output)?;
    Ok((dir, root))
}
/// A repeated command verifies the existing complete local tar and sends only
/// the same proof. It never overwrites a file or redownloads after release.
pub fn download(
    client: &Client,
    action: &str,
    output: &Path,
    release: bool,
    health: &Value,
) -> Result<Value, Error> {
    download_verified(client, action, output, release, health, None)
}

#[cfg(test)]
mod selection_tests {
    use super::*;

    #[test]
    fn cat_save_resolves_the_receipt_name_for_verified_copy() {
        let files =
            ["nested/score.json", "outputs/nested/score.json"].map(|path| artifacts::FileReceipt {
                path: path.into(),
                bytes: 1,
                sha256: "a".repeat(64),
            });
        let plain = &files[..1];
        let prefixed = &files[1..];
        let request = Selection::Cat("outputs/nested/score.json");
        request.validate().unwrap();
        assert_eq!(request.find(plain), Some(&files[0]));
        assert_eq!(request.find(&files), Some(&files[1]));
        let relative = Selection::Cat("./nested/score.json");
        relative.validate().unwrap();
        assert_eq!(relative.find(prefixed), Some(&files[1]));
        assert_eq!(relative.find(&files), Some(&files[0]));
        assert!(
            Selection::Exact("outputs/nested/score.json")
                .find(plain)
                .is_none()
        );
        assert!(Selection::Cat("score.json").find(&files).is_none());
        assert!(
            Selection::Cat("outputs/outputs/nested/score.json")
                .find(plain)
                .is_none()
        );
    }

    #[test]
    fn cat_limits_each_receipt_name_in_bytes() {
        let path = "é".repeat(artifacts::MAX_PATH / 2);
        let request = format!("outputs/{path}");
        let file = artifacts::FileReceipt {
            path,
            bytes: 1,
            sha256: "a".repeat(64),
        };
        let padded = format!(" {} ", file.path);
        let combined = format!(" ./{request} ");
        for name in [&request, &padded, &combined] {
            let selection = Selection::Cat(name);
            selection.validate().unwrap();
            assert_eq!(selection.find(std::slice::from_ref(&file)), Some(&file));
            assert!(Selection::Exact(name).validate().is_err());
        }
        assert!(
            Selection::Cat(&format!(" ./{request}x "))
                .validate()
                .is_err()
        );
        assert!(Selection::Exact(&request).validate().is_err());
        assert!(Selection::Cat(&format!("{request}x")).validate().is_err());

        let relative = "é".repeat((artifacts::MAX_PATH - "outputs/".len()) / 2);
        let prefixed = artifacts::FileReceipt {
            path: format!("outputs/{relative}"),
            ..file
        };
        let padded = format!(" ./{relative} ");
        let selection = Selection::Cat(&padded);
        selection.validate().unwrap();
        assert_eq!(
            selection.find(std::slice::from_ref(&prefixed)),
            Some(&prefixed)
        );
        let oversized = artifacts::FileReceipt {
            path: format!("outputs/{relative}x"),
            ..prefixed
        };
        assert!(
            Selection::Cat(&format!(" ./{relative}x "))
                .find(&[oversized])
                .is_none()
        );
    }

    #[test]
    fn cat_rejects_invalid_paths_before_archive_access() {
        for path in [
            "",
            "./",
            "/score",
            "./../score",
            "outputs/../score",
            "a//b",
            "a\\b",
            "a\0b",
        ] {
            assert!(Selection::Cat(path).validate().is_err());
        }
    }
}

#[cfg(test)]
mod extraction_tests;

#[cfg(test)]
mod glob_filter_tests;
