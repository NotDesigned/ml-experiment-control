//! Verify, sign and delete object parts.
use super::*;

/// One lost connection must not end an upload that ran for hours, and its caller may have
/// no other try.
const HEAD_ATTEMPTS: u32 = 3;
const HEAD_LIMIT: Duration = Duration::from_secs(10);

impl Store {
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
    pub(super) fn head(&self, key: &str) -> io::Result<Option<(u64, u64)>> {
        for attempt in 1..HEAD_ATTEMPTS {
            match self.head_once(key) {
                Err(error) if may_pass(&error) => {
                    std::thread::sleep(Duration::from_millis(250) * attempt.pow(2));
                }
                answered => return answered,
            }
        }
        self.head_once(key)
    }

    fn head_once(&self, key: &str) -> io::Result<Option<(u64, u64)>> {
        let response = self
            .http
            .head(self.signed_url(
                "HEAD",
                key,
                time::OffsetDateTime::now_utc().unix_timestamp() + 300,
            )?)
            .timeout(HEAD_LIMIT)
            .send()
            .map_err(|error| error.without_url())
            .map_err(why_chain!(unanswered()))?;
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
            200 => {
                let len = header("content-length")?;
                let crc = match self.settings.provider {
                    ObjectProvider::Oss => header("x-oss-hash-crc64ecma")?,
                    ObjectProvider::S3 => header("x-amz-meta-crc64ecma")
                        .or_else(|_| header("x-oss-hash-crc64ecma"))?,
                };
                Ok(Some((len, crc)))
            }
            _ => Err(unexpected(response.status())),
        }
    }

    /// HEAD each `(key, bytes, crc64)` and return the indices whose object is missing or
    /// has another size or CRC. A failed HEAD is an error and names nothing.
    pub(super) fn wrong_objects(&self, expected: &[(String, u64, u64)]) -> io::Result<Vec<usize>> {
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

    pub(super) fn data_key(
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
            "headers": self.upload_headers(),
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
        match self.settings.provider {
            ObjectProvider::Oss => self.signed_url_oss(method, &full_key, expires, false),
            // SigV4 dates a signature at its start, which must not lie in the future.
            ObjectProvider::S3 => {
                let now = time::OffsetDateTime::now_utc().unix_timestamp();
                self.signed_url_s3(method, &full_key, expires, (expires - now).max(1))
            }
        }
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
            .map_err(why_chain!(unanswered()))?;
        if !matches!(response.status().as_u16(), 204 | 404) {
            return Err(unexpected(response.status()));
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
        let crc = ml_exp_core::checkpoints::archive::crc64(bytes);
        let mut req = self.http.put(self.signed_url(
            "PUT",
            &key,
            time::OffsetDateTime::now_utc().unix_timestamp() + 300,
        )?);
        match self.settings.provider {
            ObjectProvider::Oss => {
                req = req.header("x-oss-forbid-overwrite", "true");
            }
            ObjectProvider::S3 => {
                req = req.header("x-amz-meta-crc64ecma", crc.to_string());
            }
        }
        let response = req
            .body(bytes.to_vec())
            .send()
            .map_err(why_chain!(unanswered()))?;
        if !matches!(response.status().as_u16(), 200 | 409 | 412) {
            return Err(unexpected(response.status()));
        }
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
