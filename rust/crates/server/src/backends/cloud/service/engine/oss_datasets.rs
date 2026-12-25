//! Directories of the object store: the listing that people read and the mounts of a job.
use super::*;
use ml_exp_core::datasets::{normalize_shared_path, oss};

/// The read-only inputs that a job names: where it finds each one, and what PAI must
/// mount for that.
#[derive(Default)]
pub(super) struct SharedInputs {
    pub paths: BTreeMap<String, String>,
    pub mounts: BTreeMap<String, String>,
}
fn refused(code: &str, http_status: u16) -> cloud::Error {
    cloud::Error {
        code: code.into(),
        http_status: Some(http_status),
        uncertain: false,
    }
}
fn not_found() -> cloud::Error {
    refused("SHARED_DATASET_NOT_FOUND", 409)
}

impl Service {
    pub fn lists_oss(&self) -> bool {
        self.objects
            .as_ref()
            .is_some_and(|objects| objects.listing_roots().is_some())
    }

    /// One level of a directory below the approved roots. No object body is read.
    pub fn oss_listing(&self, prefix: Option<&str>, page: Option<&str>) -> cloud::Result<Value> {
        let unsupported = || refused("OSS_LISTING_UNSUPPORTED", 501);
        let objects = self.objects.as_ref().ok_or_else(unsupported)?;
        let roots = objects.listing_roots().ok_or_else(unsupported)?;
        let prefix = prefix.unwrap_or(oss::PUBLIC);
        if !oss::listable(prefix, &roots) {
            return Err(refused("OSS_DATASET_SCOPE_DENIED", 422));
        }
        let found = objects
            .list(prefix, page)
            .map_err(|_| refused("OSS_LISTING_UNAVAILABLE", 503))?;
        let files: Vec<Value> = found
            .files
            .iter()
            .map(|file| json!({"name":file.name,"bytes":file.bytes,"modified":file.modified}))
            .collect();
        Ok(
            json!({"contract":"oss-listing.v1","bucket":objects.bucket(),"prefix":prefix,"roots":roots,
            "directories":found.directories,"files":files,"next":found.next}),
        )
    }

    /// Resolves names for a job that starts now. A name that nobody registered is a public
    /// directory of the object store, which must hold something at this moment.
    pub(super) fn shared_inputs(
        &self,
        executor: &str,
        names: &[String],
    ) -> cloud::Result<SharedInputs> {
        let backend = self.backend(executor)?;
        let registered = self.merged_shared_datasets(executor);
        let mut inputs = SharedInputs::default();
        for name in names {
            let path = match registered.iter().find(|dataset| dataset.name == *name) {
                Some(dataset) => normalize_shared_path(&dataset.path)
                    .map_err(why!(cloud::Error::configuration()))?,
                None => {
                    let uri = self.oss_mount(&backend, name)?;
                    inputs.mounts.insert(name.clone(), uri);
                    oss::mount_path(name)
                }
            };
            inputs.paths.insert(name.clone(), path);
        }
        Ok(inputs)
    }

    fn oss_mount(&self, backend: &Backend, name: &str) -> cloud::Result<String> {
        let profile = backend.definition.profile.try_pai().ok_or_else(not_found)?;
        let objects = self
            .objects
            .as_ref()
            .filter(|objects| objects.import_region(&profile.region))
            .ok_or_else(not_found)?;
        let uri =
            oss::mount_uri(objects.bucket(), &profile.region, name).map_err(|_| not_found())?;
        let found = objects
            .list(&format!("{}{name}/", oss::PUBLIC), None)
            .map_err(|_| refused("OSS_LISTING_UNAVAILABLE", 503))?;
        if found.directories.is_empty() && found.files.is_empty() {
            return Err(not_found());
        }
        Ok(uri)
    }
}
