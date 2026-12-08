//! Private OSS object effects. Large archives are immutable 16MiB objects;
//! the API retains receipts only, never payload files or full archive buffers.
use base64::{Engine, engine::general_purpose::STANDARD};
use hmac::{Hmac, Mac};
use ml_exp_core::{
    artifacts::ArchiveReceipt,
    multipart::{MAX_PARTS, PART_BYTES},
};
use serde::Deserialize;
use sha1::Sha1;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::{self, Read},
    path::Path,
    time::Duration,
};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub endpoint: String,
    pub bucket: String,
    pub prefix: String,
    pub credentials_file: std::path::PathBuf,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Credentials {
    access_key_id: String,
    access_key_secret: String,
    security_token: Option<String>,
}
pub struct Store {
    settings: Settings,
    /// `https://bucket.endpoint`, checked at open. Only a test points it elsewhere.
    origin: String,
    credentials: Credentials,
    http: reqwest::blocking::Client,
}
fn invalid() -> io::Error {
    io::Error::other("object store scope, credentials or response cannot be verified")
}
fn safe_component(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 255
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        && !matches!(s, "." | "..")
}
mod oss_import;
pub use oss_import::ObjectIdentity;
pub fn parts(archive: &ArchiveReceipt) -> io::Result<u64> {
    let n = archive.bytes.div_ceil(PART_BYTES);
    if n == 0 || n > MAX_PARTS {
        return Err(invalid());
    }
    Ok(n)
}
impl Store {
    /// A real socket for tests of the signed requests. Configuration cannot reach this.
    #[doc(hidden)]
    pub fn redirect_for_tests(&mut self, origin: String) {
        self.origin = origin;
    }
    pub fn validate_import(&self, request: &ml_exp_core::datasets::oss::Import) -> io::Result<()> {
        request.bind(&self.settings.prefix).map_err(why!(invalid()))
    }
    pub fn open(settings: Settings) -> io::Result<Self> {
        let expected = format!("https://{}.{}", settings.bucket, settings.endpoint);
        let url = url::Url::parse(&expected).map_err(why!(invalid()))?;
        if !settings.endpoint.starts_with("oss-")
            || !settings.endpoint.ends_with(".aliyuncs.com")
            || !settings
                .endpoint
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-.".contains(&b))
            || !safe_component(&settings.bucket)
            || url.host_str() != Some(format!("{}.{}", settings.bucket, settings.endpoint).as_str())
            || !settings.prefix.starts_with("users/")
            || !settings.prefix.ends_with('/')
            || settings
                .prefix
                .trim_end_matches('/')
                .split('/')
                .any(|v| !safe_component(v))
            || settings.prefix.split('/').count() < 4
        {
            return Err(invalid());
        }
        let bytes = ml_exp_io::read_private(Path::new(&settings.credentials_file), 16384, true)?;
        let credentials: Credentials = serde_json::from_value(serde_json::Value::Object(
            ml_exp_core::json::mapping(&bytes).map_err(why!(
                invalid(),
                "object store credentials are not one mapping"
            ))?,
        ))
        .map_err(why!(invalid(), "object store credentials schema invalid"))?;
        if credentials.access_key_id.is_empty()
            || credentials.access_key_secret.is_empty()
            || [&credentials.access_key_id, &credentials.access_key_secret]
                .iter()
                .any(|v| v.chars().any(char::is_control))
            || credentials
                .security_token
                .as_ref()
                .is_some_and(|s| s.is_empty() || s.chars().any(char::is_control))
        {
            return Err(invalid());
        }
        let http = reqwest::blocking::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(300))
            .build()
            .map_err(why!(invalid()))?;
        Ok(Self {
            origin: expected,
            settings,
            credentials,
            http,
        })
    }
    fn key(&self, archive: &ArchiveReceipt, part: u64) -> io::Result<String> {
        ml_exp_core::artifacts::validate_receipt(archive).map_err(why!(invalid()))?;
        if part >= parts(archive)? {
            return Err(invalid());
        }
        Ok(format!(
            "{}results/{}/{}/{}/{}/parts/{part:05}",
            self.settings.prefix,
            archive.project,
            archive.run_id,
            archive.attempt_id,
            archive.sha256
        ))
    }
    fn url(
        &self,
        method: &str,
        archive: &ArchiveReceipt,
        part: u64,
        expires: i64,
    ) -> io::Result<String> {
        self.signed_url(method, &self.key(archive, part)?, expires)
    }
    fn signed_url(&self, method: &str, key: &str, expires: i64) -> io::Result<String> {
        let mut query = BTreeMap::new();
        if let Some(token) = &self.credentials.security_token {
            query.insert("security-token", token.clone());
        }
        let canonical_resource = format!(
            "/{}/{}{}",
            self.settings.bucket,
            key,
            query
                .get("security-token")
                .map(|t| format!("?security-token={t}"))
                .unwrap_or_default()
        );
        let headers = if method == "PUT" {
            "x-oss-forbid-overwrite:true\n"
        } else {
            ""
        };
        let canonical = format!("{method}\n\n\n{expires}\n{headers}{canonical_resource}");
        let mut mac = Hmac::<Sha1>::new_from_slice(self.credentials.access_key_secret.as_bytes())
            .map_err(why!(invalid(), "object store signing key rejected"))?;
        mac.update(canonical.as_bytes());
        query.insert("OSSAccessKeyId", self.credentials.access_key_id.clone());
        query.insert("Expires", expires.to_string());
        query.insert("Signature", STANDARD.encode(mac.finalize().into_bytes()));
        let mut url =
            url::Url::parse(&format!("{}/{key}", self.origin)).map_err(why!(invalid()))?;
        url.query_pairs_mut().extend_pairs(query);
        Ok(url.into())
    }
    pub fn ticket(
        &self,
        archive: &ArchiveReceipt,
        part: u64,
        upload: bool,
        now: i64,
    ) -> io::Result<serde_json::Value> {
        if part >= parts(archive)? {
            return Err(invalid());
        }
        let bytes =
            (archive.bytes - part.checked_mul(PART_BYTES).ok_or_else(invalid)?).min(PART_BYTES);
        Ok(
            serde_json::json!({"url":self.url(if upload{"PUT"}else{"GET"},archive,part,now.checked_add(300).ok_or_else(invalid)?)?,"part":part,"bytes":bytes,
            "headers":if upload{serde_json::json!({"x-oss-forbid-overwrite":"true"})}else{serde_json::json!({})},"expires_in_seconds":300}),
        )
    }
    /// Read the whole archive back through this host. Only for a worker too old to
    /// report its parts' CRC-64: its frozen binary cannot be replaced.
    pub fn verify(&self, archive: &ArchiveReceipt) -> io::Result<()> {
        let mut reader = Reader {
            store: self,
            archive,
            part: 0,
            current: None,
            remaining: 0,
        };
        ml_exp_io::artifacts::verify_stream(&mut reader, archive)?;
        Ok(())
    }
    /// `length` bytes of a result archive from `offset`. Whole parts are read from the
    /// one that holds `offset`, so at most one part's worth before it is fetched and
    /// dropped; nothing is kept on disk. The caller checks what it reads.
    pub fn read_archive_range<'a>(
        &'a self,
        archive: &'a ArchiveReceipt,
        offset: u64,
        length: u64,
    ) -> io::Result<impl Read + 'a> {
        if offset
            .checked_add(length)
            .is_none_or(|end| end > archive.bytes)
        {
            return Err(invalid());
        }
        let part = offset / PART_BYTES;
        let mut reader = Reader {
            store: self,
            archive,
            part,
            current: None,
            remaining: 0,
        };
        let skip = offset - part * PART_BYTES;
        if io::copy(&mut (&mut reader).take(skip), &mut io::sink())? != skip {
            return Err(invalid());
        }
        Ok(reader.take(length))
    }
    /// Verify a result archive without moving its bytes: every part must exist with its
    /// exact size and the CRC-64/XZ the worker computed from the bytes it sent. Returns
    /// the parts that are missing or differ, so empty means all match. An error means the
    /// store could not be asked. The worker's archive SHA256 is the receipt's own.
    pub fn wrong_archive_parts(
        &self,
        archive: &ArchiveReceipt,
        part_crc64: &[u64],
    ) -> io::Result<Vec<u64>> {
        let count = parts(archive)?;
        if part_crc64.len() as u64 != count {
            return Ok((0..count).collect());
        }
        let mut expected = Vec::with_capacity(part_crc64.len());
        for (part, crc) in (0..count).zip(part_crc64) {
            let bytes = (archive.bytes - part * PART_BYTES).min(PART_BYTES);
            expected.push((self.key(archive, part)?, bytes, *crc));
        }
        Ok(self
            .wrong_objects(&expected)?
            .into_iter()
            .map(|index| index as u64)
            .collect())
    }
    /// The object store's own size and CRC-64/XZ of one object, without its bytes.
    /// `None` when there is no object. A HEAD without the CRC header is an error: it
    /// says nothing about the bytes.
    fn head(&self, key: &str) -> io::Result<Option<(u64, u64)>> {
        let response = self
            .http
            .head(self.signed_url(
                "HEAD",
                key,
                time::OffsetDateTime::now_utc().unix_timestamp() + 300,
            )?)
            .send()
            .map_err(|error| error.without_url())
            .map_err(why_chain!(invalid()))?;
        // Read directly: reqwest reports the empty body of a HEAD as length 0.
        let header = |name: &str| -> io::Result<u64> {
            response
                .headers()
                .get(name)
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.parse().ok())
                .ok_or_else(invalid)
        };
        match response.status().as_u16() {
            404 => Ok(None),
            200 => Ok(Some((
                header("content-length")?,
                header("x-oss-hash-crc64ecma")?,
            ))),
            _ => Err(invalid()),
        }
    }
    /// HEAD each `(key, bytes, crc64)` and return the indices whose object is missing or
    /// has another size or CRC. A failed HEAD is an error and names nothing.
    fn wrong_objects(&self, expected: &[(String, u64, u64)]) -> io::Result<Vec<usize>> {
        // A few HEADs at once: each is a round trip to another region.
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results: Vec<io::Result<Vec<usize>>> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| -> io::Result<Vec<usize>> {
                        let mut wrong = Vec::new();
                        loop {
                            let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some((key, bytes, crc)) = expected.get(index) else {
                                return Ok(wrong);
                            };
                            if self.head(key)? != Some((*bytes, *crc)) {
                                wrong.push(index);
                            }
                        }
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|worker| worker.join().unwrap_or_else(|_| Err(invalid())))
                .collect()
        });
        let mut wrong = Vec::new();
        for result in results {
            wrong.extend(result?);
        }
        wrong.sort_unstable();
        Ok(wrong)
    }
    fn data_key(
        &self,
        project: &str,
        executor: &str,
        definition: &ml_exp_core::datasets::Definition,
        part: u64,
    ) -> io::Result<String> {
        ml_exp_core::identity::validate_id(project)
            .and_then(|_| ml_exp_core::identity::validate_id(executor))
            .map_err(why!(invalid()))?;
        if part >= definition.part_count().map_err(why!(invalid()))? {
            return Err(invalid());
        }
        Ok(format!(
            "{}datasets/{project}/{executor}/{}/parts/{part:05}",
            self.settings.prefix, definition.sha256
        ))
    }
    pub fn data_ticket(
        &self,
        project: &str,
        executor: &str,
        definition: &ml_exp_core::datasets::Definition,
        part: u64,
    ) -> io::Result<serde_json::Value> {
        let key = self.data_key(project, executor, definition, part)?;
        Ok(
            serde_json::json!({"part":part,"bytes":definition.part_size(part).map_err(why!(invalid()))?,"url":self.signed_url("GET",&key,time::OffsetDateTime::now_utc().unix_timestamp()+300)?}),
        )
    }
    /// One PUT of one part of one asset, for 300 seconds, that cannot replace an object:
    /// the header is signed, so a request without it is refused. The signature does not
    /// cover the bytes: the object store's CRC-64 of them, against the client's, does.
    pub fn data_upload_ticket(
        &self,
        project: &str,
        executor: &str,
        definition: &ml_exp_core::datasets::Definition,
        part: u64,
    ) -> io::Result<serde_json::Value> {
        let key = self.data_key(project, executor, definition, part)?;
        Ok(serde_json::json!({
            "part": part,
            "bytes": definition.part_size(part).map_err(why!(invalid()))?,
            "url": self.signed_url("PUT", &key, time::OffsetDateTime::now_utc().unix_timestamp() + 300)?,
            "headers": {"x-oss-forbid-overwrite": "true"},
            "expires_in_seconds": 300,
        }))
    }
    /// The size and the object store's CRC-64 of a stored part, without reading it.
    /// `None` when there is no object.
    pub fn data_part_head(
        &self,
        project: &str,
        executor: &str,
        definition: &ml_exp_core::datasets::Definition,
        part: u64,
    ) -> io::Result<Option<(u64, u64)>> {
        self.head(&self.data_key(project, executor, definition, part)?)
    }
    /// Presign a temporary staging object under `ml-expd-data-sync/` for cross-cluster
    /// dataset transfer (no `x-oss-forbid-overwrite` header so chunk retries are idempotent).
    pub(crate) fn presign_transfer(
        &self,
        method: &str,
        key: &str,
        expires: i64,
    ) -> io::Result<String> {
        let full_key = format!(
            "{}/{}",
            self.settings.prefix.trim_end_matches('/'),
            key.trim_start_matches('/')
        );
        let mut query = BTreeMap::new();
        if let Some(token) = &self.credentials.security_token {
            query.insert("security-token", token.clone());
        }
        let canonical_resource = format!(
            "/{}/{}{}",
            self.settings.bucket,
            full_key,
            query
                .get("security-token")
                .map(|t| format!("?security-token={t}"))
                .unwrap_or_default()
        );
        let canonical = format!("{method}\n\n\n{expires}\n{canonical_resource}");
        let mut mac = Hmac::<Sha1>::new_from_slice(self.credentials.access_key_secret.as_bytes())
            .map_err(why!(invalid(), "object store signing key rejected"))?;
        mac.update(canonical.as_bytes());
        query.insert("OSSAccessKeyId", self.credentials.access_key_id.clone());
        query.insert("Expires", expires.to_string());
        query.insert("Signature", STANDARD.encode(mac.finalize().into_bytes()));
        let mut url =
            url::Url::parse(&format!("{}/{full_key}", self.origin)).map_err(why!(invalid()))?;
        url.query_pairs_mut().extend_pairs(query);
        Ok(url.into())
    }
    /// Best-effort DELETE of a temporary transfer staging object under the configured prefix.
    pub(crate) fn delete_transfer_key(&self, key: &str) -> io::Result<()> {
        let url = self.presign_transfer(
            "DELETE",
            key,
            time::OffsetDateTime::now_utc().unix_timestamp() + 300,
        )?;
        let response = self
            .http
            .delete(url)
            .send()
            .map_err(|error| error.without_url())
            .map_err(why_chain!(invalid()))?;
        if !matches!(response.status().as_u16(), 204 | 404) {
            return Err(invalid());
        }
        Ok(())
    }
    /// Remove one part of an asset the caller holds unaccepted. Missing is fine.
    pub fn delete_data(
        &self,
        project: &str,
        executor: &str,
        definition: &ml_exp_core::datasets::Definition,
        part: u64,
    ) -> io::Result<()> {
        let key = self.data_key(project, executor, definition, part)?;
        let response = self
            .http
            .delete(self.signed_url(
                "DELETE",
                &key,
                time::OffsetDateTime::now_utc().unix_timestamp() + 300,
            )?)
            .send()
            .map_err(|error| error.without_url())
            .map_err(why_chain!(invalid()))?;
        if !matches!(response.status().as_u16(), 204 | 404) {
            return Err(invalid());
        }
        Ok(())
    }
    /// The parts of an asset whose object is missing, or whose size or CRC-64 in the
    /// object store differs from the one recorded for it. A part with no recorded CRC
    /// is wrong: nothing binds its stored bytes to its record. A failed HEAD is an
    /// error and names no part. No byte is read.
    pub fn wrong_data_parts(
        &self,
        project: &str,
        executor: &str,
        definition: &ml_exp_core::datasets::Definition,
        part_crc64: &BTreeMap<u64, u64>,
    ) -> io::Result<Vec<u64>> {
        let count = definition.part_count().map_err(why!(invalid()))?;
        let mut wrong = Vec::new();
        let mut expected = Vec::new();
        let mut numbers = Vec::new();
        for part in 0..count {
            match part_crc64.get(&part) {
                None => wrong.push(part),
                Some(crc) => {
                    expected.push((
                        self.data_key(project, executor, definition, part)?,
                        definition.part_size(part).map_err(why!(invalid()))?,
                        *crc,
                    ));
                    numbers.push(part);
                }
            }
        }
        wrong.extend(
            self.wrong_objects(&expected)?
                .into_iter()
                .map(|index| numbers[index]),
        );
        wrong.sort_unstable();
        Ok(wrong)
    }
    /// Store one part that came through this server, and return its CRC-64. A HEAD
    /// then shows the stored object has these bytes' size and CRC: a lost PUT response
    /// or a duplicate never overwrites a different object, and nothing is read back.
    pub fn put_data(
        &self,
        project: &str,
        executor: &str,
        definition: &ml_exp_core::datasets::Definition,
        part: u64,
        sha256: &str,
        bytes: &[u8],
    ) -> io::Result<u64> {
        if definition.part_size(part).map_err(why!(invalid()))? != bytes.len() as u64
            || format!("{:x}", Sha256::digest(bytes)) != sha256
        {
            return Err(invalid());
        }
        let key = self.data_key(project, executor, definition, part)?;
        let response = self
            .http
            .put(self.signed_url(
                "PUT",
                &key,
                time::OffsetDateTime::now_utc().unix_timestamp() + 300,
            )?)
            .header("x-oss-forbid-overwrite", "true")
            .body(bytes.to_vec())
            .send()
            .map_err(why_chain!(invalid()))?;
        if !matches!(response.status().as_u16(), 200 | 409) {
            return Err(invalid());
        }
        let crc = ml_exp_core::checkpoints::archive::crc64(bytes);
        match self.head(&key)? {
            Some(found) if found == (bytes.len() as u64, crc) => Ok(crc),
            // A 200 or 409 with nothing there says nothing about the bytes.
            None => Err(invalid()),
            // An unrecorded object from a direct PUT can differ. It cannot be overwritten.
            Some(_) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "stored object differs from this part",
            )),
        }
    }
    /// Delete exactly one generated immutable part. Missing means the original
    /// deletion succeeded; other errors never advance the durable cursor.
    pub fn release(&self, archive: &ArchiveReceipt, part: u64) -> io::Result<()> {
        let expires = time::OffsetDateTime::now_utc().unix_timestamp() + 300;
        let response = self
            .http
            .delete(self.url("DELETE", archive, part, expires)?)
            .send()
            .map_err(why_chain!(invalid()))?;
        if !matches!(response.status().as_u16(), 204 | 404) {
            return Err(invalid());
        }
        Ok(())
    }
}
/// Registered checkpoints. The document decides every key, size and hash; a request
/// only chooses which of its parts to name.
impl Store {
    fn checkpoint_key(
        &self,
        document: &serde_json::Value,
        part: &ml_exp_core::checkpoints::archive::Part,
    ) -> io::Result<String> {
        let (context, manifest) = ml_exp_core::checkpoints::validate_document(document, None, None)
            .map_err(why!(invalid()))?;
        let file = manifest.files.get(part.file).ok_or_else(invalid)?;
        let suffix = ml_exp_core::checkpoints::archive::object_suffix(
            &context.project,
            &context.run_id,
            &context.attempt_id,
            document["checkpoint_id"].as_str().ok_or_else(invalid)?,
            file,
            part.part,
        )
        .map_err(why!(invalid()))?;
        Ok(format!("{}{suffix}", self.settings.prefix))
    }
    /// Short-lived tickets for parts `start..start+count` of a registered document: PUT
    /// that cannot replace an object, or GET. A GET ticket carries the part's recorded
    /// CRC-64 when `crc64` is given.
    pub fn checkpoint_tickets(
        &self,
        document: &serde_json::Value,
        start: u64,
        count: u64,
        upload: bool,
        crc64: Option<&[u64]>,
        now: i64,
    ) -> io::Result<serde_json::Value> {
        let (_, manifest) = ml_exp_core::checkpoints::validate_document(document, None, None)
            .map_err(why!(invalid()))?;
        let parts =
            ml_exp_core::checkpoints::archive::parts(&manifest.files).map_err(why!(invalid()))?;
        let total = parts.len() as u64;
        if start > total {
            return Err(invalid());
        }
        let expires = now.checked_add(300).ok_or_else(invalid)?;
        let mut tickets = Vec::new();
        if crc64.is_some_and(|values| values.len() != parts.len()) {
            return Err(invalid());
        }
        for part in parts.iter().skip(start as usize).take(count as usize) {
            let key = self.checkpoint_key(document, part)?;
            let mut ticket = serde_json::json!({
                "index": part.index,
                "file": manifest.files[part.file].path,
                "part": part.part,
                "offset": part.offset,
                "bytes": part.bytes,
                "url": self.signed_url(if upload { "PUT" } else { "GET" }, &key, expires)?,
                "headers": if upload { serde_json::json!({"x-oss-forbid-overwrite":"true"}) } else { serde_json::json!({}) },
            });
            if let Some(values) = crc64 {
                ticket["crc64"] = serde_json::json!(values[part.index as usize]);
            }
            tickets.push(ticket);
        }
        Ok(serde_json::json!({
            "parts": total,
            "part_bytes": PART_BYTES,
            "tickets": tickets,
            "expires_in_seconds": 300,
        }))
    }
    /// Verify a copy without moving its bytes: every part object must exist with its
    /// exact size and the CRC-64/XZ the worker computed from the bytes it sent. True when
    /// all match; false when an object is missing or differs. An error means the store
    /// could not be asked, which says nothing about the bytes. The caller checks the
    /// worker's file SHA256 values against the registered document.
    pub fn verify_checkpoint_parts(
        &self,
        document: &serde_json::Value,
        part_crc64: &[u64],
    ) -> io::Result<bool> {
        let (_, manifest) = ml_exp_core::checkpoints::validate_document(document, None, None)
            .map_err(why!(invalid()))?;
        let parts =
            ml_exp_core::checkpoints::archive::parts(&manifest.files).map_err(why!(invalid()))?;
        if parts.len() != part_crc64.len() {
            return Ok(false);
        }
        let mut expected = Vec::with_capacity(parts.len());
        for (part, crc) in parts.iter().zip(part_crc64) {
            expected.push((self.checkpoint_key(document, part)?, part.bytes, *crc));
        }
        Ok(self.wrong_objects(&expected)?.is_empty())
    }
}
struct Reader<'a> {
    store: &'a Store,
    archive: &'a ArchiveReceipt,
    part: u64,
    current: Option<reqwest::blocking::Response>,
    remaining: u64,
}
impl Read for Reader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if let Some(response) = &mut self.current {
                let limit = buf.len().min(self.remaining.saturating_add(1) as usize);
                let n = response.read(&mut buf[..limit])?;
                if n as u64 > self.remaining {
                    return Err(invalid());
                }
                if n > 0 {
                    self.remaining -= n as u64;
                    return Ok(n);
                }
                if self.remaining != 0 {
                    return Err(invalid());
                }
                self.current = None;
            }
            if self.part >= parts(self.archive)? {
                return Ok(0);
            }
            let expires = time::OffsetDateTime::now_utc().unix_timestamp() + 300;
            let response = self
                .store
                .http
                .get(self.store.url("GET", self.archive, self.part, expires)?)
                .send()
                .map_err(why_chain!(invalid()))?;
            self.remaining = (self.archive.bytes - self.part * PART_BYTES).min(PART_BYTES);
            if response.status() != 200 || response.content_length() != Some(self.remaining) {
                return Err(invalid());
            }
            self.current = Some(response);
            self.part += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_exp_core::datasets::{Definition, State};
    use ml_exp_core::{artifacts::FileReceipt, multipart::PartRecord};
    use std::{
        collections::BTreeMap as Map,
        io::{BufRead, BufReader, Write},
        net::TcpListener,
        sync::{Arc, Mutex},
    };

    /// The object-store behaviour these requests rely on, over a real socket, so that
    /// real reqwest parses each response. Real OSS checks signatures; this does not.
    #[derive(Default)]
    struct Oss {
        objects: Mutex<Map<String, Vec<u8>>>,
        requests: Mutex<Vec<String>>,
    }
    fn serve(oss: Arc<Oss>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for socket in listener.incoming() {
                let mut socket = socket.unwrap();
                let mut reader = BufReader::new(socket.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let mut words = line.split_whitespace();
                let method = words.next().unwrap_or_default().to_owned();
                let target = words.next().unwrap_or_default().to_owned();
                let mut length = 0;
                let mut forbid = false;
                loop {
                    let mut header = String::new();
                    reader.read_line(&mut header).unwrap();
                    let lower = header.trim().to_lowercase();
                    if lower.is_empty() {
                        break;
                    }
                    if let Some(value) = lower.strip_prefix("content-length: ") {
                        length = value.parse().unwrap();
                    }
                    forbid |= lower == "x-oss-forbid-overwrite: true";
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                let key = target.split('?').next().unwrap().to_owned();
                oss.requests.lock().unwrap().push(format!("{method} {key}"));
                let mut objects = oss.objects.lock().unwrap();
                // OSS reports its own CRC-64 of every stored object.
                let crc = match objects.get(&key) {
                    Some(found) if matches!(method.as_str(), "HEAD" | "GET") => format!(
                        "x-oss-hash-crc64ecma: {}\r\n",
                        ml_exp_core::checkpoints::archive::crc64(found)
                    ),
                    _ => String::new(),
                };
                let (status, reply, size): (&str, Vec<u8>, usize) = match method.as_str() {
                    "PUT" if forbid && objects.contains_key(&key) => ("409 Conflict", vec![], 0),
                    "PUT" => {
                        objects.insert(key, body);
                        ("200 OK", vec![], 0)
                    }
                    "DELETE" => {
                        objects.remove(&key);
                        ("204 No Content", vec![], 0)
                    }
                    "HEAD" | "GET" => match objects.get(&key) {
                        None => ("404 Not Found", vec![], 0),
                        Some(found) if method == "HEAD" => ("200 OK", vec![], found.len()),
                        Some(found) => ("200 OK", found.clone(), found.len()),
                    },
                    _ => ("400 Bad Request", vec![], 0),
                };
                let _ = write!(
                    socket,
                    "HTTP/1.1 {status}\r\nContent-Length: {size}\r\n{crc}Connection: close\r\n\r\n"
                );
                let _ = socket.write_all(&reply);
            }
        });
        origin
    }
    fn store(oss: &Arc<Oss>) -> (tempfile::TempDir, Store) {
        let temp = tempfile::tempdir().unwrap();
        let credentials = temp.path().join("credentials");
        ml_exp_io::write_atomic(
            &credentials,
            br#"{"access_key_id":"id","access_key_secret":"secret"}"#,
            true,
        )
        .unwrap();
        let mut store = Store::open(Settings {
            endpoint: "oss-cn-example.aliyuncs.com".into(),
            bucket: "bucket".into(),
            prefix: "users/alice/ml-expd/".into(),
            credentials_file: credentials,
        })
        .unwrap();
        store.redirect_for_tests(serve(oss.clone()));
        (temp, store)
    }
    /// A tar of one file, with its parts recorded as the client would report them.
    fn asset() -> (Vec<u8>, State) {
        let mut tar = tar::Builder::new(Vec::new());
        let content = vec![7u8; 1024];
        let mut header = tar::Header::new_gnu();
        header.set_size(content.len() as u64);
        header.set_mode(0o600);
        header.set_cksum();
        tar.append_data(&mut header, "train.bin", content.as_slice())
            .unwrap();
        let archive = tar.into_inner().unwrap();
        let definition = Definition {
            sha256: format!("{:x}", Sha256::digest(&archive)),
            archive_bytes: archive.len() as u64,
            files: vec![FileReceipt {
                path: "train.bin".into(),
                sha256: format!("{:x}", Sha256::digest(&content)),
                bytes: content.len() as u64,
            }],
        };
        let target = ml_exp_core::slurm::helper::Target {
            backend_id: "pai".into(),
            profile_sha256: format!("sha256:{}", "3".repeat(64)),
            storage_scope: format!("sha256:{}", "4".repeat(64)),
        };
        let mut state = State::new("demo".into(), target, definition).unwrap();
        state.parts.insert(
            0,
            PartRecord {
                sha256: format!("{:x}", Sha256::digest(&archive)),
                bytes: archive.len() as u64,
            },
        );
        (archive, state)
    }
    fn key(state: &State) -> String {
        format!(
            "/users/alice/ml-expd/datasets/demo/pai/{}/parts/00000",
            state.definition.sha256
        )
    }
    #[test]
    fn a_ticket_names_one_part_of_one_asset_for_a_short_time_and_cannot_overwrite() {
        let oss = Arc::new(Oss::default());
        let (_temp, store) = store(&oss);
        let (_, state) = asset();
        let ticket = store
            .data_upload_ticket("demo", "pai", &state.definition, 0)
            .unwrap();
        let url = url::Url::parse(ticket["url"].as_str().unwrap()).unwrap();
        assert_eq!(url.path(), key(&state));
        assert_eq!(ticket["bytes"], state.definition.archive_bytes);
        assert_eq!(ticket["headers"]["x-oss-forbid-overwrite"], "true");
        assert_eq!(ticket["expires_in_seconds"], 300);
        let query: Map<_, _> = url.query_pairs().into_owned().collect();
        let expires: i64 = query["Expires"].parse().unwrap();
        let now = time::OffsetDateTime::now_utc().unix_timestamp();
        assert!((now..=now + 300).contains(&expires));
        // The method, the key and the overwrite header are all inside the signature.
        let signature = |method: &str, name: &str, headers: &str| {
            let canonical =
                format!("{method}\n\n\n{expires}\n{headers}/bucket/users/alice/ml-expd/{name}");
            let mut mac = Hmac::<Sha1>::new_from_slice(b"secret").unwrap();
            mac.update(canonical.as_bytes());
            STANDARD.encode(mac.finalize().into_bytes())
        };
        let name = format!("datasets/demo/pai/{}/parts/00000", state.definition.sha256);
        let forbid = "x-oss-forbid-overwrite:true\n";
        assert_eq!(query["Signature"], signature("PUT", &name, forbid));
        assert_ne!(query["Signature"], signature("PUT", &name, ""));
        assert_ne!(query["Signature"], signature("GET", &name, ""));
        let other = format!("datasets/other/pai/{}/parts/00000", state.definition.sha256);
        assert_ne!(query["Signature"], signature("PUT", &other, forbid));
        // A part this asset does not have gets no ticket.
        assert!(
            store
                .data_upload_ticket("demo", "pai", &state.definition, 1)
                .is_err()
        );
    }
    #[test]
    fn the_size_and_crc_of_a_part_are_read_from_a_real_head_without_its_bytes() {
        let oss = Arc::new(Oss::default());
        let (_temp, store) = store(&oss);
        let (archive, state) = asset();
        let head = || store.data_part_head("demo", "pai", &state.definition, 0);
        assert_eq!(head().unwrap(), None);
        oss.objects
            .lock()
            .unwrap()
            .insert(key(&state), archive.clone());
        let crc = ml_exp_core::checkpoints::archive::crc64(&archive);
        assert_eq!(head().unwrap(), Some((archive.len() as u64, crc)));
        store
            .delete_data("demo", "pai", &state.definition, 0)
            .unwrap();
        assert_eq!(head().unwrap(), None);
        assert!(no_get(&oss));
    }
    /// No object body was ever read through this host.
    fn no_get(oss: &Oss) -> bool {
        !oss.requests
            .lock()
            .unwrap()
            .iter()
            .any(|r| r.starts_with("GET "))
    }
    #[test]
    fn only_the_recorded_crc_verifies_a_part_and_a_wrong_part_is_named() {
        let oss = Arc::new(Oss::default());
        let (_temp, store) = store(&oss);
        let (archive, state) = asset();
        let crc = ml_exp_core::checkpoints::archive::crc64(&archive);
        let recorded = Map::from([(0u64, crc)]);
        let wrong = |crcs: &Map<u64, u64>| {
            store
                .wrong_data_parts("demo", "pai", &state.definition, crcs)
                .unwrap()
        };
        // Missing.
        assert_eq!(wrong(&recorded), [0]);
        // The right size with other bytes: the object store's CRC differs.
        let mut other = archive.clone();
        *other.last_mut().unwrap() ^= 1;
        oss.objects.lock().unwrap().insert(key(&state), other);
        assert_eq!(wrong(&recorded), [0]);
        // The exact bytes.
        oss.objects
            .lock()
            .unwrap()
            .insert(key(&state), archive.clone());
        assert!(wrong(&recorded).is_empty());
        // The exact bytes under another CRC, or no CRC at all: nothing binds them.
        assert_eq!(wrong(&Map::from([(0u64, crc ^ 1)])), [0]);
        assert_eq!(wrong(&Map::new()), [0]);
        assert!(no_get(&oss));
    }
    #[test]
    fn a_result_archive_verifies_by_head_only() {
        let oss = Arc::new(Oss::default());
        let (_temp, store) = store(&oss);
        let (bytes, _) = asset();
        let receipt = ArchiveReceipt {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
            object_key: format!("demo/train/attempt-001/{:x}.tar", Sha256::digest(&bytes)),
            sha256: format!("{:x}", Sha256::digest(&bytes)),
            bytes: bytes.len() as u64,
            files: vec![FileReceipt {
                path: "train.bin".into(),
                sha256: format!("{:x}", Sha256::digest(vec![7u8; 1024])),
                bytes: 1024,
            }],
        };
        let key = format!(
            "/users/alice/ml-expd/results/demo/train/attempt-001/{}/parts/00000",
            receipt.sha256
        );
        let crc = ml_exp_core::checkpoints::archive::crc64(&bytes);
        assert_eq!(store.wrong_archive_parts(&receipt, &[crc]).unwrap(), [0]);
        let mut other = bytes.clone();
        other[0] ^= 1;
        oss.objects.lock().unwrap().insert(key.clone(), other);
        assert_eq!(store.wrong_archive_parts(&receipt, &[crc]).unwrap(), [0]);
        oss.objects.lock().unwrap().insert(key.clone(), bytes);
        assert!(
            store
                .wrong_archive_parts(&receipt, &[crc])
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            store.wrong_archive_parts(&receipt, &[crc ^ 1]).unwrap(),
            [0]
        );
        // The wrong number of CRCs names every part.
        assert_eq!(store.wrong_archive_parts(&receipt, &[]).unwrap(), [0]);
        assert!(no_get(&oss));
        // The legacy read, for a worker that reports no CRC, reads the bytes.
        let _ = store.verify(&receipt);
        assert!(!no_get(&oss));
        // One member's bytes, read from where it lies, and nothing past the archive.
        let mut member = Vec::new();
        store
            .read_archive_range(&receipt, 512, 1024)
            .unwrap()
            .read_to_end(&mut member)
            .unwrap();
        assert_eq!(member, vec![7u8; 1024]);
        assert!(
            store
                .read_archive_range(&receipt, 512, receipt.bytes)
                .is_err()
        );
    }
    #[test]
    fn a_checkpoint_copy_verifies_only_with_every_registered_byte() {
        let oss = Arc::new(Oss::default());
        let (_temp, store) = store(&oss);
        let context = ml_exp_core::checkpoints::Context {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
            source_id: format!("source.{}", "a".repeat(64)),
            image_id: format!("sha256:{}", "b".repeat(64)),
            storage_scope: format!("storage.{}", "c".repeat(64)),
            state_root: "/data/demo/train/attempt-001/state".into(),
        };
        let model = b"weights".to_vec();
        let sha = |b: &[u8]| format!("{:x}", Sha256::digest(b));
        let ready = serde_json::json!({"step":3,"files":[
            {"path":"checkpoints/s3/empty","bytes":0,"sha256":sha(b"")},
            {"path":"checkpoints/s3/model.pt","bytes":model.len(),"sha256":sha(&model)}
        ]});
        let document = ml_exp_core::checkpoints::document(&context, &ready).unwrap();
        let tickets = store
            .checkpoint_tickets(&document, 0, 8, true, None, 1_000_000)
            .unwrap();
        assert_eq!(tickets["parts"], 1);
        let ticket = &tickets["tickets"][0];
        assert_eq!(ticket["file"], "checkpoints/s3/model.pt");
        assert_eq!(ticket["headers"]["x-oss-forbid-overwrite"], "true");
        let url = url::Url::parse(ticket["url"].as_str().unwrap()).unwrap();
        let hex = &document["checkpoint_id"].as_str().unwrap()["checkpoint.".len()..];
        let key = format!(
            "/users/alice/ml-expd/checkpoints/demo/train/attempt-001/{hex}/{}/00000",
            sha(&model)
        );
        assert_eq!(url.path(), key);
        let crc = ml_exp_core::checkpoints::archive::crc64(&model);
        // Missing: the object store has nothing under the key.
        assert!(!store.verify_checkpoint_parts(&document, &[crc]).unwrap());
        // The right size with other bytes: OSS's CRC differs from the worker's.
        let mut wrong = model.clone();
        wrong[0] ^= 1;
        oss.objects.lock().unwrap().insert(key.clone(), wrong);
        assert!(!store.verify_checkpoint_parts(&document, &[crc]).unwrap());
        oss.objects.lock().unwrap().insert(key.clone(), model);
        assert!(store.verify_checkpoint_parts(&document, &[crc]).unwrap());
        // A worker that reports another CRC, or the wrong number of parts, is refused.
        assert!(
            !store
                .verify_checkpoint_parts(&document, &[crc ^ 1])
                .unwrap()
        );
        assert!(!store.verify_checkpoint_parts(&document, &[]).unwrap());
        // Verification sends HEADs only: no object body is read through this host.
        assert!(
            !oss.requests
                .lock()
                .unwrap()
                .iter()
                .any(|r| r.starts_with("GET ") && r.contains("/checkpoints/"))
        );
        let download = store
            .checkpoint_tickets(&document, 0, 8, false, Some(&[crc]), 1_000_000)
            .unwrap();
        assert_eq!(download["tickets"][0]["crc64"], crc);
        assert!(
            store
                .checkpoint_tickets(&document, 2, 8, false, None, 1_000_000)
                .is_err()
        );
    }
    #[test]
    fn an_unreachable_store_says_nothing_about_the_bytes() {
        let oss = Arc::new(Oss::default());
        let (_temp, mut store) = store(&oss);
        let (_, state) = asset();
        let closed = TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", closed.local_addr().unwrap());
        drop(closed);
        store.redirect_for_tests(origin);
        let crcs = Map::from([(0u64, 1u64)]);
        assert!(
            store
                .wrong_data_parts("demo", "pai", &state.definition, &crcs)
                .is_err()
        );
        assert!(
            store
                .data_part_head("demo", "pai", &state.definition, 0)
                .is_err()
        );
    }
    #[test]
    fn an_unrecorded_wrong_object_is_reported_as_different_bytes_not_a_failed_store() {
        let oss = Arc::new(Oss::default());
        let (_temp, store) = store(&oss);
        let (archive, state) = asset();
        let mut wrong = archive.clone();
        wrong[0] ^= 1;
        oss.objects.lock().unwrap().insert(key(&state), wrong);
        let sha = format!("{:x}", Sha256::digest(&archive));
        let error = store
            .put_data("demo", "pai", &state.definition, 0, &sha, &archive)
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        // Once the wrong object is gone the same bytes are stored and checked by HEAD.
        store
            .delete_data("demo", "pai", &state.definition, 0)
            .unwrap();
        let crc = store
            .put_data("demo", "pai", &state.definition, 0, &sha, &archive)
            .unwrap();
        assert_eq!(crc, ml_exp_core::checkpoints::archive::crc64(&archive));
        // A repeat is answered 409 and still checks out.
        assert_eq!(
            store
                .put_data("demo", "pai", &state.definition, 0, &sha, &archive)
                .unwrap(),
            crc
        );
        assert!(no_get(&oss));
    }
}
