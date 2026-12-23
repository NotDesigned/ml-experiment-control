//! Upload parts directly or through the server.
use super::*;

impl Service {
    pub fn dataset_transfer(
        &self,
        project: &str,
        executor: &str,
        command: Command,
        payload: &[u8],
    ) -> cloud::Result<Value> {
        if let Command::Begin { definition } = &command {
            definition.manifest_budget().map_err(|_| cloud::Error {
                code: "DATASET_MANIFESTS_TOO_LARGE".into(),
                http_status: Some(422),
                uncertain: false,
            })?;
        }
        if !self.has_datasets() {
            return Err(cloud::Error::configuration());
        }
        let backend = self.backend(executor)?;
        self.project_hash(project)?;
        let asset = match &command {
            Command::Begin { definition } => definition.asset_id(),
            Command::Part { asset_id, .. }
            | Command::Complete { asset_id }
            | Command::Status { asset_id } => asset_id.clone(),
        };
        let lock = self.lock("datasets.dataset_transfer#1")?;
        let mut saved = self.data_saved(project, executor, &asset)?;
        if let Command::Begin { definition } = &command {
            definition
                .validate()
                .map_err(why!(cloud::Error::configuration()))?;
            if let Some(saved) = &saved {
                if saved.state.definition != *definition {
                    return Err(cloud::Error::evidence());
                }
            } else {
                saved = Some(Saved {
                    state: State::new(
                        project.into(),
                        backend.definition.target()?,
                        definition.clone(),
                    )
                    .map_err(why!(cloud::Error::configuration()))?,
                    archive_verified: false,
                    image_recipe: None,
                    image_started: false,
                    image: None,
                    copy_request_id: None,
                    copy_storage: None,
                    copy_runtime: None,
                    copy_intent: None,
                    copy_status: None,
                    diagnostic: None,
                    discards: 0,
                    import_source: None,
                    part_crc64: BTreeMap::new(),
                });
            }
        }
        let mut saved = saved.ok_or_else(missing)?;
        let name = Self::data_name(project, executor, &asset)?;
        match command {
            Command::Part {
                number,
                sha256,
                bytes,
                ..
            } => {
                if bytes != payload.len() as u64 {
                    return Err(cloud::Error::configuration());
                }
                let record = ml_exp_core::multipart::PartRecord {
                    sha256: sha256.clone(),
                    bytes,
                };
                let state = saved
                    .state
                    .record_part(number, record.clone())
                    .map_err(why!(cloud::Error::evidence()))?;
                if saved.archive_verified {
                    return Ok(Self::data_view(saved));
                }
                drop(lock);
                let objects = self
                    .objects
                    .as_ref()
                    .ok_or_else(cloud::Error::configuration)?;
                let put = || {
                    objects.put_data(
                        project,
                        executor,
                        &state.definition,
                        number,
                        &sha256,
                        payload,
                    )
                };
                let crc = match put() {
                    // A direct PUT that was never recorded left other bytes, and nothing
                    // can overwrite them. Without this, --via-server could not recover.
                    Err(error) if error.kind() == std::io::ErrorKind::InvalidData => {
                        self.dataset_discard_parts(
                            project,
                            executor,
                            &asset,
                            &[number],
                            saved.discards,
                        )?;
                        put().map_err(io)?
                    }
                    other => other.map_err(io)?,
                };
                let _lock = self.lock("datasets.dataset_transfer#2")?;
                saved = self
                    .data_saved(project, executor, &asset)?
                    .ok_or_else(missing)?;
                saved.state = saved
                    .state
                    .record_part(number, record)
                    .map_err(why!(cloud::Error::evidence()))?;
                record_crc(&mut saved, number, crc)?;
                self.slots
                    .replace_regular(OsStr::new(&name), &encode(&saved)?)
                    .map_err(io)?;
                return Ok(Self::data_view(saved));
            }
            Command::Complete { .. } => {
                if !payload.is_empty()
                    || saved.state.parts.len() as u64
                        != saved
                            .state
                            .definition
                            .part_count()
                            .map_err(why!(cloud::Error::evidence()))?
                {
                    return Err(cloud::Error::evidence());
                }
                if !saved.archive_verified {
                    // One HEAD per part, with the lock released: no byte is read. The
                    // uploader's archive SHA256 is the asset's identity and its member
                    // list is the definition; the object store's CRC-64 of each stored
                    // part must be the one the uploader computed from the bytes it sent.
                    drop(lock);
                    let wrong = self
                        .objects
                        .as_ref()
                        .ok_or_else(cloud::Error::configuration)?
                        .wrong_data_parts(
                            project,
                            executor,
                            &saved.state.definition,
                            &saved.part_crc64,
                        )
                        .map_err(io)?;
                    if wrong.is_empty() {
                        return self.dataset_archive_verified(
                            project,
                            executor,
                            &asset,
                            &saved.state,
                            saved.discards,
                        );
                    }
                    // Nothing is accepted. Each wrong part is removed so that the repeat
                    // can send it again, since a PUT can never replace it. A part recorded
                    // before CRCs were kept has none and is sent again the same way.
                    self.dataset_discard_parts(project, executor, &asset, &wrong, saved.discards)?;
                    return Err(refused("DATASET_PART_REJECTED"));
                }
                return Ok(Self::data_view(saved));
            }
            Command::Begin { .. } | Command::Status { .. } => {}
        }
        if !payload.is_empty() {
            return Err(cloud::Error::configuration());
        }
        self.slots
            .replace_regular(OsStr::new(&name), &encode(&saved)?)
            .map_err(io)?;
        Ok(Self::data_view(saved))
    }

    /// A signed PUT of one part, after the same checks a part through this server has.
    /// The record comes from `dataset_part_uploaded`, and `complete` checks the bytes by
    /// the object store's CRC-64.
    pub fn dataset_upload_ticket(
        &self,
        project: &str,
        executor: &str,
        asset: &str,
        part: u64,
        sha256: &str,
    ) -> cloud::Result<Value> {
        let saved = self
            .data_saved(project, executor, asset)?
            .ok_or_else(missing)?;
        if saved.archive_verified {
            return Err(cloud::Error::evidence());
        }
        self.part_record(&saved.state, part, sha256)?;
        self.objects
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?
            .data_upload_ticket(project, executor, &saved.state.definition, part)
            .map_err(io)
    }

    pub(super) fn part_record(
        &self,
        state: &State,
        part: u64,
        sha256: &str,
    ) -> cloud::Result<ml_exp_core::multipart::PartRecord> {
        let record = ml_exp_core::multipart::PartRecord {
            sha256: sha256.into(),
            bytes: state
                .definition
                .part_size(part)
                .map_err(why!(cloud::Error::configuration()))?,
        };
        state
            .record_part(part, record.clone())
            .map_err(why!(cloud::Error::evidence()))?;
        Ok(record)
    }

    /// A direct PUT finished. A HEAD shows the object exists at the exact size with the
    /// CRC-64 the client computed from the bytes it sent, without reading it back on this
    /// small host; the lock is not held for it. A resume skips the record, and nothing
    /// else can use it: every reader of the parts needs `archive_verified`, which
    /// `complete` sets after a second HEAD of every part.
    pub fn dataset_part_uploaded(
        &self,
        project: &str,
        executor: &str,
        asset: &str,
        part: u64,
        sha256: &str,
        crc64: u64,
    ) -> cloud::Result<Value> {
        let saved = self
            .data_saved(project, executor, asset)?
            .ok_or_else(missing)?;
        let record = self.part_record(&saved.state, part, sha256)?;
        if saved.part_crc64.get(&part).is_some_and(|c| *c != crc64) {
            return Err(cloud::Error::evidence());
        }
        if saved.archive_verified || saved.state.parts.contains_key(&part) {
            return Ok(Self::data_view(saved));
        }
        let head = self
            .objects
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?
            .data_part_head(project, executor, &saved.state.definition, part)
            .map_err(io)?;
        match head {
            None => return Err(refused("DATASET_PART_NOT_STORED")),
            Some(found) if found != (record.bytes, crc64) => {
                self.dataset_discard_parts(project, executor, asset, &[part], saved.discards)?;
                return Err(refused("DATASET_PART_REJECTED"));
            }
            Some(_) => {}
        }
        let _lock = self.lock("datasets.dataset_part_uploaded")?;
        let mut saved = self
            .data_saved(project, executor, asset)?
            .ok_or_else(missing)?;
        saved.state = saved
            .state
            .record_part(part, record)
            .map_err(why!(cloud::Error::evidence()))?;
        record_crc(&mut saved, part, crc64)?;
        self.slots
            .replace_regular(
                OsStr::new(&Self::data_name(project, executor, asset)?),
                &encode(&saved)?,
            )
            .map_err(io)?;
        Ok(Self::data_view(saved))
    }

    /// Remove parts refused as wrong, so that a repeat can send them again. Once the
    /// archive is verified its parts are in use, and no earlier observation removes one.
    /// `observed` is the count the refusal was read under. If anything was removed since,
    /// the part may already be a new one, so nothing happens and the repeat looks again.
    ///
    /// Only a few go per call, because each DELETE can take minutes. The lock is not held
    /// for them: raising the count first ends every read that started earlier, and a
    /// record outliving its object is safe, since `complete` calls a missing part wrong.
    pub(super) fn dataset_discard_parts(
        &self,
        project: &str,
        executor: &str,
        asset: &str,
        wrong: &[u64],
        observed: u64,
    ) -> cloud::Result<()> {
        let name = Self::data_name(project, executor, asset)?;
        let definition = {
            let _lock = self.lock("datasets.dataset_discard_parts#1")?;
            let mut current = self
                .data_saved(project, executor, asset)?
                .ok_or_else(missing)?;
            if current.archive_verified || current.state.ready.is_some() {
                return Err(cloud::Error::evidence());
            }
            if current.discards != observed {
                return Ok(());
            }
            current.discards += 1;
            self.slots
                .replace_regular(OsStr::new(&name), &encode(&current)?)
                .map_err(io)?;
            current.state.definition
        };
        let objects = self
            .objects
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?;
        let removing = &wrong[..wrong.len().min(MAX_DISCARDED_PARTS)];
        for part in removing {
            objects
                .delete_data(project, executor, &definition, *part)
                .map_err(io)?;
        }
        let _lock = self.lock("datasets.dataset_discard_parts#2")?;
        let mut current = self
            .data_saved(project, executor, asset)?
            .ok_or_else(missing)?;
        for part in removing {
            current.state.parts.remove(part);
            current.part_crc64.remove(part);
        }
        self.slots
            .replace_regular(OsStr::new(&name), &encode(&current)?)
            .map_err(io)
    }

    /// Record a verification that ran with the lock released. Anything else may have
    /// happened meanwhile, including a copy job starting, so only the flag is set, on
    /// the record as it stands now. Writing back the older snapshot would erase that
    /// job's identity and let a second paid copy start with no proof the first ended.
    #[doc(hidden)]
    pub fn dataset_archive_verified(
        &self,
        project: &str,
        executor: &str,
        asset: &str,
        verified: &State,
        discards: u64,
    ) -> cloud::Result<Value> {
        let _lock = self.lock("datasets.dataset_archive_verified")?;
        let mut current = self
            .data_saved(project, executor, asset)?
            .ok_or_else(missing)?;
        if current.state != *verified || current.discards != discards {
            return Err(cloud::Error::evidence());
        }
        current.archive_verified = true;
        self.slots
            .replace_regular(
                OsStr::new(&Self::data_name(project, executor, asset)?),
                &encode(&current)?,
            )
            .map_err(io)?;
        Ok(Self::data_view(current))
    }

    pub(in super::super) fn uploaded_data(
        &self,
        project: &str,
        executor: &str,
        asset: &str,
    ) -> cloud::Result<Option<datasets::Definition>> {
        Ok(self
            .data_saved(project, executor, asset)?
            .filter(|s| s.archive_verified)
            .map(|s| s.state.definition))
    }
}
