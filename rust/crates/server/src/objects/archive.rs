//! Result archives and dataset readers.
use super::*;

/// Registered checkpoints. The document decides every key, size and hash; a request
/// only chooses which of its parts to name.
impl Store {
    /// One bounded batch, delivered only over the gateway SSH stdin. Tickets
    /// must last through transfer, never through scheduler queue time.
    pub(crate) fn slurm_checkpoint_urls(
        &self,
        document: &serde_json::Value,
        receipt: &ml_exp_core::checkpoints::archive::Receipt,
    ) -> io::Result<Vec<String>> {
        receipt.validate(document).map_err(|_| invalid())?;
        self.gateway_part_urls(document, "GET")
    }

    pub(crate) fn slurm_checkpoint_upload(
        &self,
        document: &serde_json::Value,
    ) -> io::Result<ml_exp_core::slurm::staging::CheckpointSync> {
        if document["status"] != "REGISTERED" {
            return Err(invalid());
        }
        Ok(ml_exp_core::slurm::staging::CheckpointSync::Upload {
            document: document.clone(),
            urls: self.gateway_part_urls(document, "PUT")?,
            headers: self.upload_headers(),
        })
    }

    pub(super) fn gateway_part_urls(
        &self,
        document: &serde_json::Value,
        method: &str,
    ) -> io::Result<Vec<String>> {
        use ml_exp_core::checkpoints::{archive, validate_document};
        let (source, manifest) = validate_document(document, None, None).map_err(|_| invalid())?;
        let ttl = 1200;
        let expires = time::OffsetDateTime::now_utc().unix_timestamp() + ttl;
        let mut budget = ml_exp_core::slurm::staging::TRANSFER_LIMIT;
        archive::parts(&manifest.files)
            .map_err(|_| invalid())?
            .iter()
            .map(|part| {
                let suffix = archive::object_suffix(
                    &source.project,
                    &source.run_id,
                    &source.attempt_id,
                    document["checkpoint_id"].as_str().ok_or_else(invalid)?,
                    &manifest.files[part.file],
                    part.part,
                )
                .map_err(|_| invalid())?;
                let key = format!("{}{suffix}", self.settings.prefix);
                let url = match self.settings.provider {
                    ObjectProvider::Oss => self.signed_url_oss(method, &key, expires, true)?,
                    ObjectProvider::S3 => self.signed_url_s3(method, &key, expires, ttl)?,
                };
                budget = budget.checked_sub(url.len() as u64).ok_or_else(invalid)?;
                Ok(url)
            })
            .collect()
    }
    pub(super) fn checkpoint_key(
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
                "headers": if upload { self.upload_headers() } else { serde_json::json!({}) },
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

pub(super) struct Reader<'a> {
    pub(super) store: &'a Store,
    pub(super) archive: &'a ArchiveReceipt,
    pub(super) part: u64,
    pub(super) current: Option<reqwest::blocking::Response>,
    pub(super) remaining: u64,
}

impl Read for Reader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if let Some(response) = &mut self.current {
                let limit = buf.len().min(self.remaining.saturating_add(1) as usize);
                let n = response
                    .read(&mut buf[..limit])
                    .map_err(why_chain!(unanswered()))?;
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
                .map_err(why_chain!(unanswered()))?;
            if response.status() != 200 {
                return Err(unexpected(response.status()));
            }
            self.remaining = (self.archive.bytes - self.part * PART_BYTES).min(PART_BYTES);
            if response.content_length() != Some(self.remaining) {
                return Err(invalid());
            }
            self.current = Some(response);
            self.part += 1;
        }
    }
}
