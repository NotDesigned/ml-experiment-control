//! Bounded API relay to immutable object parts. Dataset trees materialize only
//! on the backend; an uploaded archive is never reported as a ready NAS tree.
use super::*;
use ml_exp_core::datasets::{self, Command, State};

mod tickets;
mod transfer;
use tickets::record_crc;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Saved {
    pub(super) state: State,
    pub(super) archive_verified: bool,
    pub(super) image_recipe: Option<ml_exp_core::cloud::data::Image>,
    pub(super) image_started: bool,
    pub(super) image: Option<String>,
    pub(super) copy_request_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) copy_runtime: Option<ml_exp_core::cloud::run::Runtime>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) copy_intent: Option<ml_exp_core::cloud::Job>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) copy_storage: Option<ml_exp_core::cloud::launch::StorageLayout>,
    pub(super) copy_status: Option<Value>,
    pub(super) diagnostic: Option<Value>,
    /// How many times parts were removed. An observation made before a removal says
    /// nothing about what is stored after it, so it cannot accept or remove anything.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub(super) discards: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) import_source: Option<datasets::oss::Import>,
    /// The CRC-64/XZ of each recorded part as its uploader computed it, which the object
    /// store's own CRC of the stored object must equal. An asset verified before these
    /// were kept has none, and stays verified.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(super) part_crc64: BTreeMap<u64, u64>,
}
/// How many wrong parts one call removes.
const MAX_DISCARDED_PARTS: usize = 64;
fn is_zero(value: &u64) -> bool {
    *value == 0
}
fn refused(code: &str) -> cloud::Error {
    cloud::Error {
        code: code.into(),
        http_status: Some(409),
        uncertain: false,
    }
}
pub(super) fn too_many_files() -> cloud::Error {
    cloud::Error {
        code: "DATASET_MANIFESTS_TOO_LARGE".into(),
        http_status: Some(422),
        uncertain: false,
    }
}
fn configured_import_summary(
    definition: &datasets::Definition,
) -> cloud::Result<datasets::Summary> {
    let part_count = definition
        .part_count()
        .map_err(why!(cloud::Error::evidence()))?;
    let summary = datasets::Summary {
        asset_id: definition.asset_id(),
        archive_bytes: definition.archive_bytes,
        file_count: definition.files.len(),
        part_count,
        received_parts: part_count,
        status: "ARCHIVED".into(),
    };
    summary.validate().map_err(why!(cloud::Error::evidence()))?;
    Ok(summary)
}
impl Service {
    /// A real socket for tests of the object store requests. Configuration cannot reach this.
    #[doc(hidden)]
    pub fn redirect_objects_for_tests(&mut self, origin: String) {
        if let Some(objects) = &mut self.objects {
            objects.redirect_for_tests(origin);
        }
    }
    pub fn dataset_list(&self, project: &str, executor: &str) -> cloud::Result<Value> {
        self.project_hash(project)?;
        if self.try_backend(executor).is_none() {
            return Err(cloud::Error::configuration());
        }
        let mut rows = Vec::new();
        for name in self.slots.entry_names().map_err(io)? {
            let Some(name) = name
                .to_str()
                .filter(|s| s.starts_with("dataset-") && s.ends_with(".json"))
            else {
                continue;
            };
            let raw = self.slots.read_whole(OsStr::new(name)).map_err(io)?;
            let value =
                ml_exp_core::json::own_mapping(&raw).map_err(why!(cloud::Error::evidence()))?;
            let state = &value["state"];
            if state["project"] != project || state["target"]["backend_id"] != executor {
                continue;
            }
            let asset = state["asset_id"]
                .as_str()
                .ok_or_else(cloud::Error::evidence)?;
            if name != Self::data_name(project, executor, asset)? {
                return Err(cloud::Error::evidence());
            }
            let saved = self
                .data_saved(project, executor, asset)?
                .ok_or_else(missing)?;
            rows.push(
                datasets::Summary::from_state(&saved.state, saved.archive_verified)
                    .map_err(why!(cloud::Error::evidence()))?,
            );
        }
        let backend = self.backend(executor)?;
        let mut known = rows
            .iter()
            .map(|row| row.asset_id.clone())
            .collect::<std::collections::BTreeSet<_>>();
        for import in &backend.definition.imports {
            let asset = import.definition.asset_id();
            if import.project == project
                && import.target.backend_id == executor
                && known.insert(asset)
            {
                rows.push(configured_import_summary(&import.definition)?);
            }
        }
        rows.sort_by(|a, b| a.asset_id.cmp(&b.asset_id));
        Ok(json!({"project":project,"executor":executor,"datasets":rows}))
    }
    pub fn has_datasets(&self) -> bool {
        self.objects.is_some() && self.exchange.is_some()
    }
    pub(super) fn data_name(project: &str, executor: &str, asset: &str) -> cloud::Result<String> {
        ml_exp_core::identity::validate_id(project)
            .and_then(|_| ml_exp_core::identity::validate_id(executor))
            .map_err(why!(cloud::Error::configuration()))?;
        if !datasets::asset_id(asset) {
            return Err(cloud::Error::configuration());
        }
        Ok(format!(
            "dataset-{}.json",
            canonical::digest(&json!([project, executor, asset]))
                .map_err(why!(cloud::Error::evidence()))?
        ))
    }
    pub(super) fn data_saved(
        &self,
        project: &str,
        executor: &str,
        asset: &str,
    ) -> cloud::Result<Option<Saved>> {
        let backend = self.backend(executor)?;
        self.project_hash(project)?;
        let name = Self::data_name(project, executor, asset)?;
        if !self.slots.entry_exists(OsStr::new(&name)).map_err(io)? {
            return Ok(None);
        }
        let saved: Saved = serde_json::from_value(read(&self.slots, &name)?)
            .map_err(why!(cloud::Error::evidence()))?;
        saved
            .state
            .validate()
            .map_err(why!(cloud::Error::evidence()))?;
        if saved.state.project != project
            || saved.state.target != backend.definition.target()?
            || saved.state.asset_id != asset
            || saved.archive_verified
                && saved.state.parts.len() as u64
                    != saved
                        .state
                        .definition
                        .part_count()
                        .map_err(why!(cloud::Error::evidence()))?
        {
            return Err(cloud::Error::evidence());
        }
        if saved
            .part_crc64
            .keys()
            .any(|part| !saved.state.parts.contains_key(part))
        {
            return Err(cloud::Error::evidence());
        }
        if saved
            .copy_storage
            .as_ref()
            .is_some_and(|s| backend.definition.storage_layout().as_ref().ok() != Some(s))
        {
            return Err(cloud::Error::evidence());
        }
        if let Some(source) = &saved.import_source {
            source
                .matches(&saved.state.definition)
                .map_err(why!(cloud::Error::evidence()))?;
            self.objects
                .as_ref()
                .ok_or_else(cloud::Error::configuration)?
                .validate_import(source)
                .map_err(io)?;
        }
        if let Some(runtime) = &saved.copy_runtime {
            runtime.validate().map_err(why!(cloud::Error::evidence()))?;
            if !matches!(backend.adapter.profile, cloud::adapter::Profile::Pai(_))
                || saved.image_recipe.is_some()
                || saved.image_started
                || saved.image.is_some()
                || saved.copy_request_id.is_none()
                || self.runtime(project, executor, &runtime.runtime_id)? != *runtime
            {
                return Err(cloud::Error::evidence());
            }
            let job = saved
                .copy_intent
                .as_ref()
                .ok_or_else(cloud::Error::evidence)?;
            let (config, channel) = ml_exp_core::cloud::data::materialization_inputs(job)
                .map_err(why!(cloud::Error::evidence()))?;
            let storage = saved
                .copy_storage
                .as_ref()
                .ok_or_else(cloud::Error::evidence)?;
            if config.project != project
                || config.target != backend.definition.target()?
                || config.root != backend.definition.data_root()?
                || config.definition != saved.state.definition
            {
                return Err(cloud::Error::evidence());
            }
            let mut expected = ml_exp_core::cloud::data::materialization_job(
                runtime,
                &config,
                &channel,
                storage,
                saved
                    .copy_request_id
                    .as_deref()
                    .ok_or_else(cloud::Error::evidence)?,
            )
            .map_err(why!(cloud::Error::evidence()))?;
            // Launcher bytes and scoped channels belong to the original intent,
            // not the current API executable or current public URL.
            expected.command[3] = job
                .command
                .get(3)
                .ok_or_else(cloud::Error::evidence)?
                .clone();
            if expected != *job {
                return Err(cloud::Error::evidence());
            }
        } else if saved.copy_intent.is_some() {
            return Err(cloud::Error::evidence());
        }
        Ok(Some(saved))
    }
    pub(super) fn data_view(saved: Saved) -> Value {
        let mut value = json!(saved.state);
        value["archive_verified"] = json!(saved.archive_verified);
        value["materialization"] = json!(if saved.state.ready.is_some() {
            "READY"
        } else if saved.image_recipe.is_some() {
            "CCR_IMAGE_TO_NAS"
        } else if saved.copy_runtime.is_some() {
            "OSS_PARTS_TO_CPFS"
        } else {
            "ON_BACKEND_BEFORE_TRAINING"
        });
        value["data_image"] = json!(saved.image);
        value["copy_job"] = json!(saved.copy_status);
        value["new_request_allowed"] = json!(
            saved.state.ready.is_none()
                && saved
                    .copy_status
                    .as_ref()
                    .is_some_and(data_copies::allows_new_request)
        );
        value["diagnostic"] = json!(saved.diagnostic);
        value["import_source"] = json!(saved.import_source);
        value["runtime_id"] = json!(saved.copy_runtime.as_ref().map(|r| &r.runtime_id));
        value
    }
    pub fn dataset_state(
        &self,
        project: &str,
        executor: &str,
        asset: &str,
    ) -> cloud::Result<Value> {
        let dataset = self.data_saved(project, executor, asset)?;
        if dataset.as_ref().is_some_and(|saved| saved.archive_verified) {
            return Ok(Self::data_view(dataset.ok_or_else(missing)?));
        }
        if let Some(view) = self.oss_import_view(project, executor, asset)? {
            if view["archive_verified"] != true {
                return Ok(view);
            }
        }
        Ok(Self::data_view(dataset.ok_or_else(|| cloud::Error {
            code: "DATASET_NOT_FOUND".into(),
            http_status: Some(404),
            uncertain: false,
        })?))
    }
    pub fn dataset_download(
        &self,
        project: &str,
        executor: &str,
        asset: &str,
        part: u64,
    ) -> cloud::Result<Value> {
        let saved = self
            .data_saved(project, executor, asset)?
            .filter(|s| s.archive_verified)
            .ok_or_else(missing)?;
        self.data_read_ticket(project, executor, &saved, part)
    }
    /// A GET of one part of a verified asset, with the part's CRC-64 when it is known, so
    /// that a reader can check each part as it arrives. Every reader still checks the
    /// archive and member hashes before it uses any byte.
    fn data_read_ticket(
        &self,
        project: &str,
        executor: &str,
        saved: &Saved,
        part: u64,
    ) -> cloud::Result<Value> {
        let mut ticket = self
            .objects
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?
            .data_ticket(project, executor, &saved.state.definition, part)
            .map_err(io)?;
        if let Some(crc) = saved.part_crc64.get(&part) {
            ticket["crc64"] = json!(crc);
        }
        Ok(ticket)
    }
}
#[cfg(test)]
mod configured_import_tests {
    use super::*;

    #[test]
    fn configured_import_is_listed_as_archived_summary() {
        let definition = datasets::Definition {
            sha256: "a".repeat(64),
            archive_bytes: 4096,
            files: vec![ml_exp_core::artifacts::FileReceipt {
                path: "train.bin".into(),
                bytes: 5,
                sha256: "b".repeat(64),
            }],
        };
        let summary = configured_import_summary(&definition).unwrap();
        assert_eq!(summary.asset_id, definition.asset_id());
        assert_eq!(summary.status, "ARCHIVED");
        assert_eq!(summary.received_parts, summary.part_count);
    }
}
