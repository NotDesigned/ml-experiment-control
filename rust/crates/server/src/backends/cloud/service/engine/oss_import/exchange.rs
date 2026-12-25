//! Answer the import job and show its copy.
use super::super::datasets::too_many_files;
use super::*;

impl Service {
    pub fn oss_import_exchange(
        &self,
        project: &str,
        executor: &str,
        asset: &str,
        token: &str,
        operation: &str,
        body: Value,
    ) -> cloud::Result<Value> {
        let saved = self.oss_auth(project, executor, asset, token)?;
        if operation == "oss-copy" {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Request {
                part: u64,
            }
            let request: Request =
                serde_json::from_value(body).map_err(why!(cloud::Error::configuration()))?;
            return self.oss_copy(saved, request.part);
        }
        if body["request_id"] != saved.request_id {
            return Err(conflict());
        }
        if operation == "oss-failed" {
            let code = body["code"]
                .as_str()
                .filter(|s| {
                    !s.is_empty()
                        && s.len() <= 64
                        && s.bytes()
                            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_')
                })
                .ok_or_else(cloud::Error::configuration)?;
            let _lock = self.lock("oss_import.failed")?;
            let mut saved = self
                .oss_saved(project, executor, asset)?
                .ok_or_else(missing)?;
            if self
                .data_saved(project, executor, asset)?
                .is_some_and(|s| s.archive_verified)
            {
                // The dataset commit precedes the progress commit. A lost final
                // response or a crash between them cannot turn verified bytes
                // into a failed import.
                saved.status = "ARCHIVED".into();
                saved.error = None;
                self.oss_write(&saved)?;
            } else if saved.status != "ARCHIVED" {
                saved.status = "FAILED".into();
                saved.error = Some(code.into());
                self.oss_write(&saved)?;
            }
            return Self::oss_view(&saved);
        }
        if operation != "oss-complete" {
            return Err(cloud::Error::configuration());
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Report {
            request_id: String,
            definition: datasets::Definition,
            parts: BTreeMap<u64, PartRecord>,
        }
        let report: Report =
            serde_json::from_value(body).map_err(why!(cloud::Error::configuration()))?;
        saved
            .source
            .matches(&report.definition)
            .map_err(why!(cloud::Error::evidence()))?;
        report
            .definition
            .manifest_budget()
            .map_err(|_| too_many_files())?;
        if report.request_id != saved.request_id
            || saved.status == "FAILED"
            || report.parts.len() as u64
                != report
                    .definition
                    .part_count()
                    .map_err(why!(cloud::Error::evidence()))?
        {
            return Err(conflict());
        }
        for (number, part) in &report.parts {
            if saved
                .copied
                .get(number)
                .is_none_or(|m| m.bytes != part.bytes)
            {
                return Err(conflict());
            }
        }
        self.dataset_transfer(
            project,
            executor,
            Command::Begin {
                definition: report.definition.clone(),
            },
            &[],
        )?;
        let _lock = self.lock("oss_import.complete")?;
        if self
            .oss_saved(project, executor, asset)?
            .ok_or_else(missing)?
            .status
            == "FAILED"
        {
            return Err(conflict());
        }
        let mut dataset = self
            .data_saved(project, executor, asset)?
            .ok_or_else(missing)?;
        dataset.state = dataset
            .state
            .record_parts(report.parts)
            .map_err(why!(cloud::Error::evidence()))?;
        dataset.archive_verified = true;
        dataset.import_source = Some(saved.source);
        self.slots
            .replace_regular(
                OsStr::new(&Self::data_name(project, executor, asset)?),
                &encode(&dataset)?,
            )
            .map_err(io)?;
        let mut saved = self
            .oss_saved(project, executor, asset)?
            .ok_or_else(missing)?;
        saved.status = "ARCHIVED".into();
        saved.error = None;
        self.oss_write(&saved)?;
        Ok(json!({"asset_id":asset,"archive_verified":true,"status":"ARCHIVED"}))
    }

    pub(super) fn oss_copy(&self, mut saved: Saved, part: u64) -> cloud::Result<Value> {
        let asset = saved.source.asset_id();
        let _part = self
            .slots
            .lock(
                OsStr::new(&format!(
                    "{}.part-{part}.lock",
                    name(&saved.project, &saved.executor, &asset)?
                )),
                LockOptions {
                    create: true,
                    ..Default::default()
                },
            )
            .map_err(why_lock!(
                // The verifier asked again before its first request had ended.
                cloud::Error {
                    code: "CLOUD_RUN_BUSY".into(),
                    http_status: Some(503),
                    uncertain: false,
                },
                cloud::Error::evidence()
            ))?;
        if matches!(saved.status.as_str(), "ARCHIVED" | "FAILED") {
            return Err(conflict());
        }
        let objects = self
            .objects
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?;
        let size = ml_exp_core::multipart::part_size(saved.source.archive_bytes, part)
            .map_err(why!(cloud::Error::configuration()))?;
        let source_identity = match &saved.source_identity {
            Some(v) => v.clone(),
            None => objects
                .import_source_identity(&saved.source)
                .map_err(store_io)?,
        };
        {
            let _lock = self.lock("oss_import.snapshot")?;
            saved = self
                .oss_saved(&saved.project, &saved.executor, &asset)?
                .ok_or_else(missing)?;
            if matches!(saved.status.as_str(), "FAILED" | "ARCHIVED") {
                return Err(conflict());
            }
            if saved
                .source_identity
                .as_ref()
                .is_some_and(|v| *v != source_identity)
            {
                return Err(conflict());
            }
            saved.source_identity = Some(source_identity.clone());
            saved.status = "COPYING_VERIFYING".into();
            saved.error = None;
            self.oss_write(&saved)?;
        }
        let identity = match objects
            .import_part_identity(&saved.project, &saved.executor, &saved.source, part)
            .map_err(store_io)?
        {
            Some(identity) => identity,
            None => {
                let upload = match saved.uploads.get(&part) {
                    Some(id) => id.clone(),
                    None => {
                        let id = objects
                            .begin_import_part(&saved.project, &saved.executor, &saved.source, part)
                            .map_err(store_io)?;
                        let _lock = self.lock("oss_import.upload")?;
                        saved = self
                            .oss_saved(&saved.project, &saved.executor, &asset)?
                            .ok_or_else(missing)?;
                        saved.uploads.insert(part, id.clone());
                        self.oss_write(&saved)?;
                        id
                    }
                };
                objects
                    .finish_import_part(
                        &saved.project,
                        &saved.executor,
                        &saved.source,
                        part,
                        &source_identity.etag,
                        &upload,
                    )
                    .map_err(store_io)?
            }
        };
        if identity.bytes != size {
            return Err(conflict());
        }
        {
            let _lock = self.lock("oss_import.copied")?;
            saved = self
                .oss_saved(&saved.project, &saved.executor, &asset)?
                .ok_or_else(missing)?;
            if saved.copied.get(&part).is_some_and(|v| *v != identity) {
                return Err(conflict());
            }
            saved.copied.insert(part, identity.clone());
            self.oss_write(&saved)?;
        }
        objects
            .import_read_ticket(
                &saved.project,
                &saved.executor,
                &saved.source,
                part,
                &identity,
            )
            .map_err(io)
    }
}
