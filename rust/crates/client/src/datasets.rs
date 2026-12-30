//! Deterministic local packing and exact-identity resumable transfer. Only the
//! backend gateway keeps dataset payloads; the API acknowledges durable parts.
use crate::{Client, Error};
use ml_exp_core::{
    datasets::{self, Definition, State},
    multipart::PartRecord,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    io::{Cursor, Read, Seek, SeekFrom},
    path::Path,
    sync::Arc,
    time::Duration,
};

mod browse;
mod transfer;
pub use browse::list_oss;
pub use transfer::{download, list, upload, upload_with};

/// Keep the terminal phase separate from the local diagnostic and sync ID.
#[derive(Debug, thiserror::Error)]
#[error("data sync {sync_id} failed ({detail})")]
pub struct SyncFailure {
    sync_id: String,
    pub(crate) phase: String,
    pub(crate) detail: String,
}

impl SyncFailure {
    pub fn from_status(doc: &Value) -> Option<Self> {
        (doc["state"] == "FAILED").then(|| Self {
            sync_id: doc["sync_id"].as_str().unwrap_or_default().to_owned(),
            phase: doc["phase"].as_str().unwrap_or_default().to_owned(),
            detail: doc["detail"].as_str().unwrap_or_default().to_owned(),
        })
    }
}

/// v2: each part is sent with its CRC-64/XZ, which the server compares with the object
/// store's own, so `complete` reads no byte. A server that offers only v1 would read
/// the archive back, and this client sends through it instead.
const DIRECT_UPLOAD: &str = "native-dataset-direct-upload.v2";
/// One part's bytes, shared with the request sending them: a retry sends them again
/// without a second copy, so an upload holds about one part in memory.
#[derive(Clone)]
pub struct Part(Arc<Vec<u8>>);
impl AsRef<[u8]> for Part {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}
impl Part {
    pub(crate) fn new(bytes: Vec<u8>) -> Self {
        Self(Arc::new(bytes))
    }
    pub(crate) fn reader(&self) -> Cursor<Self> {
        Cursor::new(self.clone())
    }
    pub(crate) fn len(&self) -> u64 {
        self.0.len() as u64
    }
    fn into_vec(self) -> Vec<u8> {
        Arc::unwrap_or_clone(self.0)
    }
}
/// What a direct upload does outside this process. Tests replace it, because a ticket
/// must be HTTPS and a local fake is not.
pub trait ObjectStore {
    /// One PUT. The status, or why there is none, in words that hold no ticket.
    fn put(&mut self, url: &url::Url, part: &Part) -> Result<u16, String>;
    fn wait(&mut self, delay: Duration);
}
struct Real<'a>(&'a Client);
impl ObjectStore for Real<'_> {
    fn put(&mut self, url: &url::Url, part: &Part) -> Result<u16, String> {
        self.0.put_object(url, part)
    }
    fn wait(&mut self, delay: Duration) {
        std::thread::sleep(delay);
    }
}
enum Attempt {
    Again(String),
    Stop(Error),
}
/// A call to the server: a passing failure is tried again, and the rest stop.
fn server_attempt(error: Error) -> Attempt {
    match error {
        Error::Transport => Attempt::Again("the server did not answer".into()),
        Error::Http(failure) if ml_exp_core::retry::may_pass(failure.status) => {
            Attempt::Again(format!("the server answered HTTP {}", failure.status))
        }
        other => Attempt::Stop(other),
    }
}
/// As the worker repeats a result part: bounded, with the same waits.
fn repeated<T>(
    store: &mut dyn ObjectStore,
    gave_up: &'static str,
    mut attempt: impl FnMut(&mut dyn ObjectStore) -> Result<T, Attempt>,
) -> Result<T, Error> {
    let mut count = 0;
    loop {
        count += 1;
        match attempt(store) {
            Ok(value) => return Ok(value),
            Err(Attempt::Stop(error)) => return Err(error),
            Err(Attempt::Again(failure)) => {
                if count >= ml_exp_core::retry::ATTEMPTS {
                    eprintln!("Giving up after {count} attempts: {failure}");
                    return Err(Error::Observation(gave_up));
                }
                eprintln!("Attempt {count} failed: {failure}; trying again");
                store.wait(ml_exp_core::retry::delay(count));
            }
        }
    }
}
/// The checks the worker makes on a result ticket, and that it names this very part.
fn ticket_url(ticket: &Value, part: u64, bytes: u64, tail: &str) -> Result<url::Url, Error> {
    if ticket["part"] != part || ticket["bytes"] != bytes {
        return Err(Error::Response);
    }
    let uri = url::Url::parse(ticket["url"].as_str().ok_or(Error::Response)?)
        .map_err(|_| Error::Response)?;
    if !uri.path().ends_with(tail)
        || ml_exp_core::multipart::classify_presigned_object_url(
            uri.scheme(),
            uri.port_or_known_default(),
            !uri.username().is_empty() || uri.password().is_some(),
            uri.fragment().is_some(),
            uri.host_str(),
            uri.query(),
            Some(&ticket["headers"]),
        )
        .is_none()
    {
        return Err(Error::Response);
    }
    Ok(uri)
}
const PUT_GAVE_UP: &str = "direct upload to object storage kept failing. Accepted parts are kept: \
     repeat this command to resume, or add --via-server to send the rest through the server";
const PUT_REFUSED: &str = "object storage refused a direct upload. Accepted parts are kept: \
     repeat this command to resume, or add --via-server to send the rest through the server";
const RECORD_GAVE_UP: &str = "the server did not record a part sent to object storage. Repeat \
     this command to resume: a part already stored is not sent twice";
struct Direct<'a> {
    client: &'a Client,
    base: String,
    /// The object key's end, up to the part number.
    tail: String,
}
impl Direct<'_> {
    /// `None` when this executor has no object store. Only the first part can choose
    /// that: nothing has been sent yet, so sending through the server is no retreat.
    fn send(
        &self,
        store: &mut dyn ObjectStore,
        number: u64,
        sha256: &str,
        crc64: u64,
        part: &Part,
        first: bool,
    ) -> Result<Option<Value>, Error> {
        let identity = serde_json::json!({"part":number,"sha256":sha256,"crc64":crc64});
        let tail = format!("{}/{number:05}", self.tail);
        let mut unsupported = false;
        repeated(store, PUT_GAVE_UP, |store| {
            // A new ticket each time: one lasts minutes, and waits can pass that.
            let ticket = match self
                .client
                .post(&format!("{}/upload-ticket", self.base), &identity)
            {
                Ok(ticket) => ticket,
                Err(Error::Http(failure))
                    if failure.error_code == "DATASET_DIRECT_UPLOAD_UNSUPPORTED" =>
                {
                    unsupported = true;
                    return Ok(());
                }
                Err(error) => return Err(server_attempt(error)),
            };
            let uri = ticket_url(&ticket, number, part.len(), &tail).map_err(Attempt::Stop)?;
            match store.put(&uri, part) {
                // 409: already stored and never replaced. The server compares the stored
                // object's CRC-64 with this part's before it records it.
                Ok(200 | 409 | 412) => Ok(()),
                Ok(status) if ml_exp_core::retry::may_pass(status) => Err(Attempt::Again(format!(
                    "object storage answered HTTP {status}"
                ))),
                Ok(status) => {
                    eprintln!("Object storage answered HTTP {status}");
                    Err(Attempt::Stop(Error::Observation(PUT_REFUSED)))
                }
                Err(failure) => Err(Attempt::Again(failure)),
            }
        })?;
        if unsupported {
            return if first {
                Ok(None)
            } else {
                Err(Error::Observation(
                    "this executor stopped offering direct upload during this upload; \
                     add --via-server",
                ))
            };
        }
        repeated(store, RECORD_GAVE_UP, |_| {
            self.client
                .post(&format!("{}/part-uploaded", self.base), &identity)
                .map_err(server_attempt)
        })
        .map(Some)
    }
}
pub(crate) struct Plan {
    pub(crate) path: String,
    pub(crate) method: reqwest::Method,
    pub(crate) body: Vec<u8>,
    pub(crate) timeout: Duration,
}
pub fn validate(project: &str, executor: &str, asset: Option<&str>) -> Result<(), Error> {
    ml_exp_core::identity::validate_id(project).map_err(|_| Error::Path)?;
    ml_exp_core::identity::validate_id(executor).map_err(|_| Error::Path)?;
    if asset.is_some_and(|v| !datasets::asset_id(v)) {
        return Err(Error::Path);
    }
    Ok(())
}
pub fn aliases(client: &Client, project: &str) -> Result<Value, Error> {
    ml_exp_core::identity::validate_id(project).map_err(|_| Error::Path)?;
    client.get(&format!("/api/projects/{project}/dataset-aliases"))
}
pub fn set_alias(
    client: &Client,
    project: &str,
    alias: &str,
    asset_id: Option<&str>,
) -> Result<Value, Error> {
    ml_exp_core::identity::validate_id(project).map_err(|_| Error::Path)?;
    ml_exp_core::identity::validate_id(alias).map_err(|_| Error::Path)?;
    if asset_id.is_some_and(|a| !datasets::asset_id(a)) {
        return Err(Error::Path);
    }
    client.post(
        &format!("/api/projects/{project}/dataset-aliases"),
        &serde_json::json!({"alias": alias, "asset_id": asset_id}),
    )
}
fn capability(health: &Value) -> Result<(), Error> {
    crate::session::require(
        health,
        "native-datasets.v1",
        "native dataset delivery is not configured on this server",
    )?;
    Ok(())
}
fn state(mut value: Value, project: &str, executor: &str, asset: &str) -> Result<State, Error> {
    if let Some(m) = value.as_object_mut() {
        for field in [
            "archive_verified",
            "materialization",
            "data_image",
            "copy_job",
            "new_request_allowed",
            "diagnostic",
            "import_source",
            "runtime_id",
        ] {
            m.remove(field);
        }
    }
    let state: State = serde_json::from_value(value).map_err(|_| Error::Response)?;
    state.validate().map_err(|_| Error::Response)?;
    if state.project != project || state.target.backend_id != executor || state.asset_id != asset {
        return Err(Error::Response);
    }
    Ok(state)
}
pub fn validate_submit_dataset_rows(
    requested: &[(String, String)],
    rows: &[Value],
) -> Result<(), Error> {
    let mut available = Vec::new();
    for row in rows {
        let asset = row["asset_id"].as_str().ok_or(Error::Response)?;
        let status = row["status"].as_str().ok_or(Error::Response)?;
        available.push((asset, status));
    }
    available.sort_unstable_by(|a, b| a.0.cmp(b.0));
    let candidates = if available.is_empty() {
        "none".to_owned()
    } else {
        available
            .iter()
            .map(|(asset, status)| format!("{asset} ({status})"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    for (name, asset) in requested {
        match available.iter().find(|(id, _)| *id == asset.as_str()) {
            Some((_, "READY" | "ARCHIVED")) => {}
            Some((_, status)) => {
                return Err(Error::Submit(format!(
                    "dataset `{name}` ({asset}) is {status}, but submit requires a usable archive; available: {candidates}"
                )));
            }
            None => {
                return Err(Error::Submit(format!(
                    "dataset `{name}` ({asset}) was not found; available: {candidates}"
                )));
            }
        }
    }
    Ok(())
}

pub fn validate_submit_datasets(
    client: &Client,
    project: &str,
    executor: &str,
    requested: &[(String, String)],
    health: &Value,
) -> Result<(), Error> {
    if requested.is_empty() {
        return Ok(());
    }
    let listed = list(client, project, executor, health)?;
    let rows = listed["datasets"].as_array().ok_or(Error::Response)?;
    validate_submit_dataset_rows(requested, rows)
}

pub fn import_oss(
    client: &Client,
    project: &str,
    executor: &str,
    source: datasets::oss::Import,
    health: &Value,
) -> Result<Value, Error> {
    validate(project, executor, None)?;
    source.validate().map_err(|_| Error::Path)?;
    capability(health)?;
    crate::session::require(
        health,
        "native-oss-dataset-import.v2",
        "in-region OSS import requires the upgraded client and server (native-oss-dataset-import.v2)",
    )?;
    let asset = source.asset_id();
    let outcome = (|| {
        let value = send(
            client,
            format!("/api/projects/{project}/datasets/{executor}/import-oss"),
            reqwest::Method::POST,
            serde_json::to_vec(&source).map_err(|_| Error::Response)?,
            120,
        )?;
        if value["contract"] != "oss-import.v2" {
            return Err(Error::Response);
        }
        import_progress(&value, project, executor, &asset)?;
        if value["import_source"] != serde_json::to_value(&source).map_err(|_| Error::Response)? {
            return Err(Error::Response);
        }
        Ok(value)
    })();
    outcome.map_err(|source| Error::DatasetOutcomeUnknown {
        asset,
        source: Box::new(source),
    })
}
fn import_progress(value: &Value, project: &str, executor: &str, asset: &str) -> Result<(), Error> {
    let source: datasets::oss::Import =
        serde_json::from_value(value["import_source"].clone()).map_err(|_| Error::Response)?;
    source.validate().map_err(|_| Error::Response)?;
    let copied = value["copied_parts"].as_u64().ok_or(Error::Response)?;
    let total =
        ml_exp_core::multipart::part_count(source.archive_bytes).map_err(|_| Error::Response)?;
    let status = value["status"].as_str().ok_or(Error::Response)?;
    if value["project"] != project
        || value["executor"] != executor
        || value["asset_id"] != asset
        || source.asset_id() != asset
        || value["total_parts"] != total
        || copied > total
        || !matches!(
            status,
            "SUBMITTING" | "QUEUED" | "COPYING_VERIFYING" | "FAILED" | "ARCHIVED"
        )
        || value["archive_verified"] != (status == "ARCHIVED")
        || status == "ARCHIVED" && copied != total
    {
        return Err(Error::Response);
    }
    Ok(())
}
fn send(
    client: &Client,
    path: String,
    method: reqwest::Method,
    body: Vec<u8>,
    timeout_seconds: u64,
) -> Result<Value, Error> {
    client.send_dataset(&Plan {
        path,
        method,
        body,
        timeout: Duration::from_secs(timeout_seconds),
    })
}
pub fn show(
    client: &Client,
    project: &str,
    executor: &str,
    asset: &str,
    health: &Value,
) -> Result<Value, Error> {
    validate(project, executor, Some(asset))?;
    capability(health)?;
    let value = client.get(&format!(
        "/api/projects/{project}/datasets/{executor}/{asset}"
    ))?;
    if value["contract"] == "oss-import.v2" {
        import_progress(&value, project, executor, asset)?;
        return Ok(value);
    }
    state(value.clone(), project, executor, asset)?;
    Ok(value)
}

#[cfg(test)]
mod submit_validation_tests {
    use super::*;

    #[test]
    fn missing_dataset_reports_sorted_candidates() {
        let requested = vec![("train".into(), "asset.missing".into())];
        let rows = vec![
            serde_json::json!({"asset_id":"asset.z","status":"READY"}),
            serde_json::json!({"asset_id":"asset.a","status":"ARCHIVED"}),
        ];
        let error = validate_submit_dataset_rows(&requested, &rows).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("available: asset.a (ARCHIVED), asset.z (READY)")
        );
    }

    #[test]
    fn uploading_dataset_is_rejected_before_submit() {
        let requested = vec![("eval".into(), "asset.a".into())];
        let rows = vec![serde_json::json!({"asset_id":"asset.a","status":"UPLOADING"})];
        let error = validate_submit_dataset_rows(&requested, &rows).unwrap_err();
        assert!(error.to_string().contains("requires a usable archive"));
    }

    #[test]
    fn archived_dataset_is_accepted_for_cloud_materialization() {
        let requested = vec![("eval".into(), "asset.a".into())];
        let rows = vec![serde_json::json!({"asset_id":"asset.a","status":"ARCHIVED"})];
        assert!(validate_submit_dataset_rows(&requested, &rows).is_ok());
    }

    #[test]
    fn ready_dataset_is_accepted() {
        let requested = vec![("train".into(), "asset.a".into())];
        let rows = vec![serde_json::json!({"asset_id":"asset.a","status":"READY"})];
        assert!(validate_submit_dataset_rows(&requested, &rows).is_ok());
    }
}
