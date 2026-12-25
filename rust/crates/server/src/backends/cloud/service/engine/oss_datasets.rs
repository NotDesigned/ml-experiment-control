//! Directories of the object store: the listing that people read, the names that an
//! executor offers and the mounts of a job.
use super::*;
use crate::objects::listing::Failure;
use ml_exp_core::{
    datasets::{SharedDataset, normalize_shared_path, oss},
    environment::shared_dataset_env_key,
};

/// The read-only inputs that a job names: where it finds each one, and what PAI must
/// mount for that.
#[derive(Default)]
pub(super) struct SharedInputs {
    pub paths: BTreeMap<String, String>,
    pub mounts: BTreeMap<String, String>,
}
impl SharedInputs {
    /// What an existing Run froze. Its names never mean anything else later.
    pub fn frozen(run: &Value, names: &[String]) -> cloud::Result<Option<Self>> {
        let options = &run["native_cloud"];
        let Some(paths) = options.get("shared_datasets") else {
            return Ok(None);
        };
        let map = |value: &Value| -> cloud::Result<BTreeMap<String, String>> {
            serde_json::from_value(value.clone()).map_err(why!(cloud::Error::evidence()))
        };
        let inputs = Self {
            paths: map(paths)?,
            mounts: options
                .get("oss_mounts")
                .map(map)
                .transpose()?
                .unwrap_or_default(),
        };
        if inputs.paths.len() != names.len()
            || names.iter().any(|name| !inputs.paths.contains_key(name))
        {
            return Err(cloud::Error::evidence());
        }
        Ok(Some(inputs))
    }
    /// Freezes them in a Run or an Attempt. Without a mount nothing says so.
    pub fn freeze(&self, document: &mut Value) {
        document["native_cloud"]["shared_datasets"] = json!(self.paths);
        if !self.mounts.is_empty() {
            document["native_cloud"]["oss_mounts"] = json!(self.mounts);
        }
    }
}

/// The names of the public directories, as the bucket last gave them.
#[derive(Default)]
pub(super) struct PublicDirectories {
    names: Vec<String>,
    /// Whether these are all of them: the last question was answered, and in one page.
    complete: bool,
    ask_after: Option<std::time::Instant>,
}
impl PublicDirectories {
    fn due(&self) -> bool {
        self.ask_after
            .is_none_or(|at| std::time::Instant::now() >= at)
    }
}
const FRESH: Duration = Duration::from_secs(60);
const AFTER_FAILURE: Duration = Duration::from_secs(10);
/// Clients give the list of executors five seconds.
const NAMES_LIMIT: Duration = Duration::from_secs(2);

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
impl From<Failure> for cloud::Error {
    fn from(failure: Failure) -> Self {
        match failure {
            Failure::Page => refused("OSS_LISTING_PAGE_INVALID", 422),
            Failure::Denied => refused("OSS_LISTING_DENIED", 403),
            Failure::Unavailable => refused("OSS_LISTING_UNAVAILABLE", 503),
        }
    }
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
        let found = objects.list(prefix, page, Duration::from_secs(20))?;
        // OSS answers a wrong address like an empty directory.
        if page.is_none() && !found.exists() && !roots.iter().any(|root| root == prefix) {
            return Err(refused("OSS_DIRECTORY_NOT_FOUND", 404));
        }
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

    /// Resolves names for a new job, with no request to anyone: Run creation calls this
    /// under the service lock. A name that nobody registered is a public directory of the
    /// object store, and `confirm_mounts` asks whether it exists.
    pub(super) fn shared_inputs(
        &self,
        executor: &str,
        names: &[String],
    ) -> cloud::Result<SharedInputs> {
        let backend = self.backend(executor)?;
        let registered = self.merged_shared_datasets(executor);
        let mut inputs = SharedInputs::default();
        let mut variables = BTreeMap::new();
        for name in names {
            // The second of two such names would replace the first without a word.
            let other = variables.insert(shared_dataset_env_key(name), name);
            if other.is_some_and(|other| other != name) {
                return Err(refused("SHARED_DATASET_NAMES_COLLIDE", 422));
            }
            let path = match registered.iter().find(|dataset| dataset.name == *name) {
                Some(dataset) => normalize_shared_path(&dataset.path)
                    .map_err(why!(cloud::Error::configuration()))?,
                None => {
                    let uri = self.oss_mount(&backend, name).ok_or_else(not_found)?;
                    inputs.mounts.insert(name.clone(), uri);
                    oss::mount_path(name)
                }
            };
            inputs.paths.insert(name.clone(), path);
        }
        Ok(inputs)
    }

    /// Asks the bucket whether each mounted directory holds something at this moment. PAI
    /// would start a paid job on an empty one. Call it with no lock held.
    pub(super) fn confirm_mounts(&self, inputs: &SharedInputs) -> cloud::Result<()> {
        for name in inputs.mounts.keys() {
            let objects = self.objects.as_ref().ok_or_else(not_found)?;
            let directory = format!("{}{name}/", oss::PUBLIC);
            let found = objects.list(&directory, None, Duration::from_secs(10))?;
            if found.directories.is_empty() && found.files.is_empty() {
                return Err(not_found());
            }
        }
        Ok(())
    }

    /// Whether PAI can mount the bucket in this executor's jobs.
    fn mounts_oss(&self, backend: &Backend) -> bool {
        let region = backend
            .definition
            .profile
            .try_pai()
            .filter(|profile| profile.storage.is_some())
            .map(|profile| &profile.region);
        region.is_some_and(|region| {
            self.objects
                .as_ref()
                .is_some_and(|objects| objects.import_region(region))
        })
    }
    fn oss_mount(&self, backend: &Backend, name: &str) -> Option<String> {
        if !self.mounts_oss(backend) {
            return None;
        }
        let region = &backend.definition.profile.try_pai()?.region;
        oss::mount_uri(self.objects.as_ref()?.bucket(), region, name).ok()
    }

    /// The same for a Run that is about to be created. One that exists keeps what it froze,
    /// and nobody is asked about it.
    pub(super) fn confirm_new_inputs(
        &self,
        project: &str,
        request: &run::Create,
    ) -> cloud::Result<()> {
        if request.shared_data.is_empty()
            || self
                .authority(project, &request.run_id)?
                .entry_exists(OsStr::new(&request.run_id))
                .map_err(io)?
        {
            return Ok(());
        }
        self.confirm_mounts(&self.shared_inputs(&request.executor, &request.shared_data)?)
    }

    /// Whether a continuation of this Run on its own executor would read the same inputs.
    /// An automatic step asks before it stops the job that still reads them.
    pub(super) fn inputs_remain(&self, executor: &str, run: &Value) -> bool {
        let Some(paths) = run["native_cloud"]["shared_datasets"].as_object() else {
            return true;
        };
        let names: Vec<String> = paths.keys().cloned().collect();
        let (Ok(Some(frozen)), Ok(now)) = (
            SharedInputs::frozen(run, &names),
            self.shared_inputs(executor, &names),
        ) else {
            return false;
        };
        now.paths == frozen.paths
            && now.mounts == frozen.mounts
            && self.confirm_mounts(&now).is_ok()
    }

    /// Asks the bucket for its public directories, at most once a minute. Only the list of
    /// executors does this, and no lock that another reader needs is held meanwhile.
    pub fn refresh_public_directories(&self) {
        let mountable = self
            .all_backends()
            .iter()
            .any(|(_, backend)| self.mounts_oss(backend));
        let (true, Some(objects)) = (mountable, self.objects.as_ref()) else {
            return;
        };
        let state = || {
            self.public_directories
                .lock()
                .map_or((false, false), |known| {
                    (known.due(), known.names.is_empty())
                })
        };
        let (true, cold) = state() else { return };
        // One caller asks. The others go on with the names so far, or wait for the first.
        let turn = if cold {
            self.asking_directories.lock().ok()
        } else {
            self.asking_directories.try_lock().ok()
        };
        let (Some(_turn), (true, _)) = (turn, state()) else {
            return;
        };
        let found = objects.list(oss::PUBLIC, None, NAMES_LIMIT);
        let Ok(mut known) = self.public_directories.lock() else {
            return;
        };
        known.complete = found.as_ref().is_ok_and(|page| page.next.is_none());
        let wait = if found.is_ok() { FRESH } else { AFTER_FAILURE };
        known.ask_after = Some(std::time::Instant::now() + wait);
        if let Ok(found) = found {
            known.names = found
                .directories
                .iter()
                .map(|name| name.trim_end_matches('/').to_owned())
                .filter(|name| ml_exp_core::identity::validate_id(name).is_ok())
                .collect();
        }
    }

    /// The public directories that this executor can mount, for its catalogue row, and
    /// whether they are all of them. Health shows the row too and must ask nobody, so these
    /// are the names known so far.
    pub(super) fn mountable_datasets(&self, backend: &Backend) -> (Vec<SharedDataset>, bool) {
        if !self.mounts_oss(backend) {
            return (Vec::new(), true);
        }
        let Ok(known) = self.public_directories.lock() else {
            return (Vec::new(), false);
        };
        let offered = known.names.iter().map(|name| SharedDataset {
            name: name.clone(),
            path: oss::mount_path(name),
            description: Some("OSS directory, mounted read-only".into()),
        });
        (offered.collect(), known.complete)
    }
    pub fn offers_public_directory(&self, executor: &str, name: &str) -> bool {
        self.try_backend(executor).is_some_and(|backend| {
            let (offered, _) = self.mountable_datasets(&backend);
            offered.iter().any(|dataset| dataset.name == name)
        })
    }
}
