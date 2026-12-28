//! Durable experiment setup over the same build and submission contracts.
//! Continuing may build the environment and freeze an Action; it never
//! executes training. GET only reads retained evidence.
use super::{oss_datasets::SharedInputs, *};
use ml_exp_core::preparation::Request;

mod progress;
pub use progress::Armed;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Saved {
    project: String,
    request: Request,
    worker_sha256: String,
    /// What the Runtime's identity is built from, when that is not `worker_sha256`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    runtime_identity: Option<String>,
    started: bool,
    submission: Option<Value>,
    #[serde(default)]
    auto_submit: bool,
    #[serde(default)]
    auto_submitted: bool,
    /// Permanently settled as failed/cancelled without ever creating a scheduler submission;
    /// prevents historical failed preparations from resurrecting if a later Run rebuilds the
    /// same shared `runtime_id`.
    #[serde(default, skip_serializing_if = "is_false")]
    abandoned: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    cancelled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    abandoned_reason: Option<String>,
}
fn is_false(v: &bool) -> bool {
    !*v
}
impl Saved {
    fn frozen(&self) -> &str {
        self.runtime_identity
            .as_deref()
            .unwrap_or(&self.worker_sha256)
    }
    /// True once this preparation terminated before creating a scheduler submission
    /// (including legacy records where auto-submit gave up with `submission == None`).
    fn is_abandoned(&self) -> bool {
        self.abandoned || (self.auto_submit && self.auto_submitted && self.submission.is_none())
    }
    /// True once the preparation has been submitted and any server-side auto-submit
    /// has finished, OR permanently abandoned; immutable thereafter so listing/auto-submit
    /// scans skip it and never resurrect terminal Runs when a shared runtime is rebuilt.
    fn is_settled(&self) -> bool {
        self.is_abandoned()
            || (self.submission.is_some() && (!self.auto_submit || self.auto_submitted))
    }
}
/// The executors this service does not run. The caller supplies them; refusing here,
/// before a build or a copy, is the only reason this service looks.
#[derive(Default)]
pub struct ExternalExecutors {
    /// Each one, with whether it can run a data-preparation script.
    pub executors: std::collections::BTreeMap<String, bool>,
    /// Those whose Runs may name a code source to deliver.
    pub code_delivery: std::collections::BTreeSet<String>,
}
/// How far a continue got. Nothing here submits a Run on another backend: the
/// caller does that with no lock held, then records it with `experiment_finish`.
pub enum Continue {
    View(Value),
    SubmitElsewhere {
        run: Box<ml_exp_core::first_submission::native::creation::Request>,
        approval: ml_exp_core::first_submission::native::Approval,
    },
}
fn name(id: &str) -> cloud::Result<String> {
    if !id.strip_prefix("preparation-").is_some_and(|s| {
        s.len() == 32
            && s.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    }) {
        return Err(cloud::Error::configuration());
    }
    Ok(format!("{id}.setup.json"))
}
impl Service {
    /// Check provider resources, input references and the dataset manifest budget
    /// before image construction or a CPU copy can spend anything. The compiled
    /// worker package checks its actual serialized size later; request bytes and
    /// dataset inventories are not a package-size estimate.
    fn setup_preflight(
        &self,
        project: &str,
        request: &Request,
        frozen: &str,
        external: Option<&ExternalExecutors>,
    ) -> cloud::Result<SharedInputs> {
        let mut shared = SharedInputs::default();
        let run = request
            .resolve(project, frozen)
            .map_err(why!(cloud::Error::configuration()))?;
        if let Some(backend) = self.try_backend(&run.executor) {
            self.check_state_sources(project, &run)?;
            self.enforce_checkpoint_policy(project, &run)?;
            if let Some(code) = &run.code_source_id {
                self.check_code(project, code)?;
            }
            let (source_id, image) = if let Some(recipe) = &request.runtime {
                (recipe.source_id.clone(), recipe.base_image.clone())
            } else {
                let runtime = self.runtime(project, &run.executor, &run.runtime_id)?;
                if run.code_source_id.is_some() && !runtime.prebuilt {
                    self.check_new_code_run(project, &run.run_id, &runtime)?;
                }
                (runtime.source_id, runtime.image)
            };
            shared = self.shared_inputs(&run.executor, &run.shared_data)?;
            let resources = &run.resources;
            let job = ml_exp_core::cloud::Job {
                project: project.into(),
                run_id: run.run_id.clone(),
                attempt_id: "attempt-001".into(),
                submission_token: "0".repeat(32),
                source_id,
                image,
                command: run.command.clone(),
                gpus: resources.gpus,
                cpus: resources.cpus,
                memory_gb: resources
                    .memory_gb
                    .ok_or_else(cloud::Error::configuration)?,
                max_time_seconds: run.walltime_seconds,
                priority: run.scheduling.as_ref().map(|s| s.priority).unwrap_or(5),
                read_only_storage: false,
                oss_mounts: shared.mounts.clone(),
            };
            backend
                .adapter
                .profile
                .validate_create(
                    &job,
                    run.scheduling
                        .as_ref()
                        .map(|s| s.allocation)
                        .unwrap_or(backend.definition.allocation),
                )
                .map_err(why!(cloud::Error {
                    code: "INVALID_CLOUD_REQUEST".into(),
                    http_status: Some(422),
                    uncertain: false,
                }))?;
            let mut mounts = Vec::with_capacity(run.data.len());
            for input in &run.data {
                let receipt = match backend
                    .definition
                    .datasets
                    .iter()
                    .find(|r| r.project == project && r.asset_id == input.asset_id)
                {
                    Some(receipt) => receipt.clone(),
                    None => {
                        self.undelivered_receipt(&backend, project, &run.executor, &input.asset_id)?
                    }
                };
                mounts.push(ml_exp_core::datasets::Mount {
                    name: input.name.clone(),
                    receipt,
                });
            }
            ml_exp_core::datasets::manifest_budget(&mounts).map_err(|_| cloud::Error {
                code: "DATASET_MANIFESTS_TOO_LARGE".into(),
                http_status: Some(422),
                uncertain: false,
            })?;
        } else if !external.is_some_and(|e| e.executors.contains_key(&run.executor))
            || run.scheduling.is_some()
        {
            return Err(cloud::Error::configuration());
        } else if let Some(code) = &run.code_source_id {
            // Before any image is built for a Run that could never be created.
            if !external.is_some_and(|e| e.code_delivery.contains(&run.executor)) {
                return Err(cloud::Error {
                    code: "CODE_DELIVERY_UNSUPPORTED".into(),
                    http_status: Some(422),
                    uncertain: false,
                });
            }
            // The job's worker comes from shared storage, so any Runtime takes code.
            self.check_code(project, code)?;
        }
        if self.try_backend(&run.executor).is_none()
            && run.data_preparation.is_some()
            && external.and_then(|e| e.executors.get(&run.executor)) != Some(&true)
        {
            return Err(cloud::Error {
                code: "SCRIPT_PREPARATION_NOT_CONFIGURED".into(),
                http_status: Some(422),
                uncertain: false,
            });
        }
        Ok(shared)
    }
    fn setup_load(&self, project: &str, id: &str) -> cloud::Result<Saved> {
        let slot = name(id)?;
        if !self.slots.entry_exists(OsStr::new(&slot)).map_err(io)? {
            return Err(missing());
        }
        let saved: Saved = serde_json::from_value(read(&self.slots, &slot)?)
            .map_err(why!(cloud::Error::evidence()))?;
        if saved.project != project
            || saved
                .request
                .id(project)
                .map_err(why!(cloud::Error::evidence()))?
                != id
        {
            return Err(cloud::Error::evidence());
        }
        Ok(saved)
    }
    /// An identity that names a worker can only be built with that worker, so an unbuilt
    /// preparation frozen with an old one could never finish. Nothing ran under the old
    /// identity, so it moves on, but only once its build is proven to have left nothing
    /// behind. A built Runtime keeps its identity, and an identity that names no worker
    /// has nothing to follow. A frozen identity with no record at all was left by a stop
    /// between saving and creating it, and nothing can have run under that either.
    ///
    /// True means a record of the current identity must exist before this is relied on.
    fn follow_current_worker(&self, saved: &mut Saved) -> cloud::Result<bool> {
        let Some(settings) = &self.builds else {
            return Ok(false);
        };
        let Some(definition) = &saved.request.runtime else {
            return Ok(false);
        };
        let identity = self.bootstrap_identity(&definition.executor);
        let old = saved
            .request
            .resolve(&saved.project, saved.frozen())
            .map_err(why!(cloud::Error::evidence()))?;
        let recorded = self.runtime_recorded(&old.runtime_id)?;
        if saved.frozen() == identity.unwrap_or(&settings.worker_sha256) {
            return Ok(!recorded);
        }
        let unbuilt = !recorded || {
            let status = self.runtime_status(&saved.project, &old.runtime_id)?;
            status["runtime"].is_null() && status["retry_safe"] == true
        };
        if unbuilt {
            saved.worker_sha256 = settings.worker_sha256.clone();
            saved.runtime_identity = identity.map(str::to_owned);
            return Ok(true);
        }
        Ok(false)
    }
    fn setup_view(&self, saved: &Saved) -> cloud::Result<Value> {
        let id = saved
            .request
            .id(&saved.project)
            .map_err(why!(cloud::Error::evidence()))?;
        let run = saved
            .request
            .resolve(&saved.project, saved.frozen())
            .map_err(why!(cloud::Error::evidence()))?;
        let runtime = if saved.request.runtime.is_some() {
            if self.runtime_recorded(&run.runtime_id)? {
                self.runtime_status(&saved.project, &run.runtime_id)?
            } else {
                // A read creates nothing. The next continue does.
                Self::unrecorded_runtime(&saved.project, &run.runtime_id)
            }
        } else {
            json!({"runtime_id":run.runtime_id,"status":"EXISTING"})
        };
        let abandoned = saved.is_abandoned();
        let mut value = json!({"project":saved.project,"preparation_id":id,"run_id":run.run_id,"attempt_id":if saved.submission.is_some(){Some("attempt-001")}else{None},"runtime":runtime,
            "status":if abandoned{"ABANDONED"}else if saved.submission.is_some(){"READY"}else if saved.started{"PREPARING"}else{"PREPARED"},"phase":if saved.submission.is_some(){"SUBMISSION_PREPARED"}else{"ENVIRONMENT_PREPARATION"},
            "confirmation":format!("PREPARE {id}"),"submission":saved.submission,"training_authorized":false,"scheduler_submitted":false,"auto_submit":saved.auto_submit,"auto_submitted":saved.auto_submitted,"abandoned":abandoned,
            "frozen":{"executor":run.executor,"gpus":run.resources.gpus,"cpus":run.resources.cpus,"memory_gb":run.resources.memory_gb,"max_gpu_hours":saved.request.approval.max_gpu_hours}});
        if saved.cancelled {
            value["cancelled"] = json!(true);
        }
        if let Some(reason) = &saved.abandoned_reason {
            value["abandoned_reason"] = json!(reason);
        }
        if let Some(code) = &run.code_source_id {
            value["frozen"]["code_source_id"] = json!(code);
        }
        if let Some(group) = &run.group {
            value["frozen"]["group"] = json!(group);
        }
        // What this preparation will run as, including one saved before it had a choice.
        if let Some(backend) = self.try_backend(&run.executor) {
            if !backend.adapter.profile.is_agent() {
                value["frozen"]["allocation"] = json!(
                    run.scheduling
                        .as_ref()
                        .map_or(backend.definition.allocation, |s| s.allocation)
                );
            }
        }
        Ok(value)
    }
    // Called under the preparation lock after checking for an exact replay.
    // The Run status file selects the current Attempt. Only its retained
    // provider observation can establish that this PAI job succeeded.
    fn check_pai_run_name(&self, project: &str, request: &Request) -> cloud::Result<()> {
        let field = |key: &str| {
            request
                .run
                .get(key)
                .and_then(Value::as_str)
                .ok_or_else(cloud::Error::configuration)
        };
        let Some(backend) = self.try_backend(field("executor")?) else {
            return Ok(());
        };
        if backend.adapter.profile.is_agent() {
            return Ok(());
        }
        let run = field("run_id")?;
        let root = self.authority(project, run)?;
        if !root.entry_exists(OsStr::new(run)).map_err(io)? {
            return Ok(());
        }
        let Some(prepared) = self.saved(project, run)? else {
            return Ok(());
        };
        if self
            .outbox
            .optional_status(&prepared.execution.job)?
            .is_some_and(|state| state["observation"]["state"] == "SUCCEEDED")
        {
            return Err(cloud::Error {
                code: "RUN_ALREADY_EXISTS".into(),
                http_status: Some(409),
                uncertain: false,
            });
        }
        Ok(())
    }

    pub fn experiment_prepare(
        &self,
        project: &str,
        request: Request,
        external: Option<&ExternalExecutors>,
    ) -> cloud::Result<Value> {
        request
            .validate(project)
            .map_err(why!(cloud::Error::configuration()))?;
        let id = request
            .id(project)
            .map_err(why!(cloud::Error::configuration()))?;
        self.project_hash(project)?;
        // Reserve the deterministic request slot before any build effect. A
        // repeated request ID with another payload is always a conflict.
        {
            let _lock = self.lock("preparations.experiment_prepare#1")?;
            if self
                .slots
                .entry_exists(OsStr::new(&name(&id)?))
                .map_err(io)?
            {
                let saved = self.setup_load(project, &id)?;
                if json!(saved.request) != json!(request) {
                    return Err(cloud::Error::evidence());
                }
                return self.setup_view(&saved);
            }
            self.check_pai_run_name(project, &request)?;
        }
        let worker = self
            .builds
            .as_ref()
            .map(|s| s.worker_sha256.clone())
            .unwrap_or_else(|| format!("sha256:{}", "0".repeat(64)));
        let identity = request
            .runtime
            .as_ref()
            .and_then(|definition| self.bootstrap_identity(&definition.executor));
        let shared =
            self.setup_preflight(project, &request, identity.unwrap_or(&worker), external)?;
        // Once, before an image is built. Later steps repeat, and must not wait for OSS.
        self.confirm_mounts(&shared)?;
        if let Some(definition) = &request.runtime {
            self.prepare_runtime(project, definition.clone())?;
        }
        let _lock = self.lock("preparations.experiment_prepare#2")?;
        if self
            .slots
            .entry_exists(OsStr::new(&name(&id)?))
            .map_err(io)?
        {
            let saved = self.setup_load(project, &id)?;
            if json!(saved.request) != json!(request) {
                return Err(cloud::Error::evidence());
            }
            return self.setup_view(&saved);
        }
        let saved = Saved {
            project: project.into(),
            request,
            worker_sha256: worker,
            runtime_identity: identity.map(str::to_owned),
            started: false,
            submission: None,
            auto_submit: false,
            auto_submitted: false,
            abandoned: false,
            cancelled: false,
            abandoned_reason: None,
        };
        write(&self.slots, &name(&id)?, &saved)?;
        self.setup_view(&saved)
    }
    pub fn experiment_status(&self, project: &str, id: &str) -> cloud::Result<Value> {
        self.setup_view(&self.setup_load(project, id)?)
    }
}
