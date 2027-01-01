//! Durable experiment preparation slots for prebuilt runtimes on Slurm /
//! bare-metal deployments when no cloud builder service is configured.
use super::*;
use ml_exp_core::preparation::Request;
use serde::{Deserialize, Serialize};

const MAX_SETUP_BYTES: u64 = 256 * 1024;
const ZERO_WORKER: &str = "sha256:0000000000000000000000000000000000000000000000000000000000000000";

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Saved {
    project: String,
    request: Request,
    started: bool,
    submission: Option<Value>,
}

fn slot_file(id: &str) -> Result<String> {
    if !id.strip_prefix("preparation-").is_some_and(|s| {
        s.len() == 32
            && s.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    }) {
        return Err(Error::Configuration);
    }
    Ok(format!("{id}.setup.json"))
}

fn encode(saved: &Saved) -> Result<Vec<u8>> {
    serde_json::to_vec(saved).map_err(why!(Error::Configuration))
}

// Slots are shared across Projects. Check the stored binding before filtering.
fn decode_setup(bytes: &[u8], project: &str, id: &str) -> Result<Option<Saved>> {
    let saved: Saved = serde_json::from_slice(bytes).map_err(why!(Error::Authority))?;
    if saved
        .request
        .id(&saved.project)
        .map_err(why!(Error::Authority))?
        != id
    {
        return Err(Error::Authority);
    }
    Ok((saved.project == project).then_some(saved))
}

impl Service {
    fn require_project(&self, project: &str) -> Result<()> {
        let (_, workspace) =
            read_config::workspace(&self.settings.registry_root).map_err(why!(Error::Authority))?;
        if workspace != self.workspace {
            return Err(Error::Authority);
        }
        self.evidence
            .project(project, None)
            .map_err(why!(Error::Authority))?;
        self.require_active(project)
    }

    fn setup_read(&self, project: &str, id: &str) -> Result<Saved> {
        self.setup_for_project(project, id)?.ok_or(Error::Authority)
    }

    fn setup_for_project(&self, project: &str, id: &str) -> Result<Option<Saved>> {
        let filename = slot_file(id)?;
        if !self
            .slots
            .entry_exists(OsStr::new(&filename))
            .map_err(why!(Error::Authority))?
        {
            return Err(Error::Missing);
        }
        let bytes = self
            .slots
            .read_regular(OsStr::new(&filename), MAX_SETUP_BYTES)
            .map_err(why!(Error::Authority))?;
        decode_setup(&bytes, project, id)
    }

    fn setup_view(&self, saved: &Saved) -> Result<Value> {
        let id = saved
            .request
            .id(&saved.project)
            .map_err(why!(Error::Authority))?;
        let run = saved
            .request
            .resolve(&saved.project, ZERO_WORKER)
            .map_err(why!(Error::Authority))?;
        let mut value = json!({
            "project": saved.project,
            "preparation_id": id,
            "run_id": run.run_id,
            "attempt_id": if saved.submission.is_some() { Some("attempt-001") } else { None },
            "runtime": {
                "runtime_id": run.runtime_id,
                "status": "EXISTING"
            },
            "status": if saved.submission.is_some() {
                "READY"
            } else if saved.started {
                "PREPARING"
            } else {
                "PREPARED"
            },
            "phase": if saved.submission.is_some() {
                "SUBMISSION_PREPARED"
            } else {
                "ENVIRONMENT_PREPARATION"
            },
            "confirmation": format!("PREPARE {id}"),
            "submission": saved.submission,
            "training_authorized": false,
            "scheduler_submitted": false,
            "frozen": {
                "executor": run.executor,
                "gpus": run.resources.gpus,
                "cpus": run.resources.cpus,
                "memory_gb": run.resources.memory_gb,
                "max_gpu_hours": saved.request.approval.max_gpu_hours
            }
        });
        if let Some(code) = &run.code_source_id {
            value["frozen"]["code_source_id"] = json!(code);
        }
        Ok(value)
    }

    pub fn experiment_prepare(&self, project: &str, request: Request) -> Result<Value> {
        if !self.enabled || !self.can_create_runs() {
            return Err(Error::Disabled);
        }
        if request.runtime.is_some() {
            return Err(Error::Configuration);
        }
        request
            .validate(project)
            .map_err(why!(Error::Configuration))?;
        let id = request.id(project).map_err(why!(Error::Configuration))?;
        let run = request
            .resolve(project, ZERO_WORKER)
            .map_err(why!(Error::Configuration))?;
        self.require_project(project)?;
        let backend = self
            .backends
            .get(&run.executor)
            .ok_or(Error::Configuration)?;
        if !backend.runtimes.contains_key(&run.runtime_id) || run.scheduling.is_some() {
            return Err(Error::Configuration);
        }
        if let Some(code) = &run.code_source_id {
            if !self.delivers_code(&run.executor) {
                return Err(Error::Configuration);
            }
            self.sources
                .check_code(project, code)
                .map_err(why!(Error::Authority))?;
        }
        let filename = slot_file(&id)?;
        let _lock = self.lock()?;
        if self
            .slots
            .entry_exists(OsStr::new(&filename))
            .map_err(why!(Error::Authority))?
        {
            let saved = self.setup_read(project, &id)?;
            if json!(saved.request) != json!(request) {
                return Err(Error::Conflict);
            }
            return self.setup_view(&saved);
        }
        let saved = Saved {
            project: project.into(),
            request,
            started: false,
            submission: None,
        };
        self.slots
            .replace_regular(OsStr::new(&filename), &encode(&saved)?)
            .map_err(why!(Error::Uncertain))?;
        self.setup_view(&saved)
    }

    pub fn experiment_status(&self, project: &str, id: &str) -> Result<Value> {
        self.require_project(project)?;
        let saved = self.setup_read(project, id)?;
        self.setup_view(&saved)
    }

    pub fn experiment_for_run(&self, project: &str, run: &str) -> Result<Option<Value>> {
        ml_exp_core::identity::validate_id(project)
            .and_then(|_| ml_exp_core::identity::validate_id(run))
            .map_err(why!(Error::Configuration))?;
        self.require_project(project)?;
        let mut found = None;
        for entry in self.slots.entry_names().map_err(why!(Error::Authority))? {
            let Some(id) = entry.to_str().and_then(|s| s.strip_suffix(".setup.json")) else {
                continue;
            };
            let Some(saved) = self.setup_for_project(project, id)? else {
                continue;
            };
            if saved.request.run.get("run_id").and_then(Value::as_str) != Some(run) {
                continue;
            }
            if found.is_some() {
                return Err(Error::Conflict);
            }
            found = Some(self.setup_view(&saved)?);
        }
        Ok(found)
    }

    pub fn experiment_continue(
        &self,
        project: &str,
        id: &str,
        confirmation: &str,
        context: Context<'_>,
    ) -> Result<Value> {
        if !self.enabled || !self.can_create_runs() || confirmation != format!("PREPARE {id}") {
            return Err(Error::Configuration);
        }
        self.require_project(project)?;
        let filename = slot_file(id)?;
        let saved = {
            let _lock = self.lock()?;
            let mut saved = self.setup_read(project, id)?;
            if saved.submission.is_some() {
                return self.setup_view(&saved);
            }
            saved.started = true;
            self.slots
                .replace_regular(OsStr::new(&filename), &encode(&saved)?)
                .map_err(why!(Error::Uncertain))?;
            saved
        };
        let run = saved
            .request
            .resolve(project, ZERO_WORKER)
            .map_err(why!(Error::Authority))?;
        let run_id = run.run_id.clone();
        self.create_run(project, run, context.now)?;
        let submission = self.prepare(project, &run_id, saved.request.approval.clone(), context)?;
        let _lock = self.lock()?;
        let mut current = self.setup_read(project, id)?;
        if let Some(existing) = &current.submission {
            if existing["submission_id"] != submission["submission_id"] {
                return Err(Error::Conflict);
            }
            return self.setup_view(&current);
        }
        current.submission = Some(submission);
        self.slots
            .replace_regular(OsStr::new(&filename), &encode(&current)?)
            .map_err(why!(Error::Uncertain))?;
        self.setup_view(&current)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wait_discovers_only_its_project_before_the_run_exists() {
        let request: Request = serde_json::from_value(json!({
            "request_id": "a".repeat(32),
            "run": {
                "run_id": "trial", "runtime_id": format!("runtime.{}", "1".repeat(64)),
                "executor": "slurm-test", "command": ["fixture"],
                "resources": {"gpus": 1, "cpus": 2, "memory_gb": 4},
                "walltime_seconds": 300, "seed": 42
            }
        }))
        .unwrap();
        let slot = |project: &str| {
            let id = request.id(project).unwrap();
            let bytes = encode(&Saved {
                project: project.into(),
                request: request.clone(),
                started: false,
                submission: None,
            })
            .unwrap();
            (id, bytes)
        };
        let foreign = slot("alpha");
        let local = slot("beta");
        assert!(matches!(
            decode_setup(&foreign.1, "beta", &local.0),
            Err(Error::Authority)
        ));
        let mut matches = Vec::new();
        for (id, bytes) in [foreign, local] {
            if let Some(saved) = decode_setup(&bytes, "beta", &id).unwrap() {
                matches.push(saved.project);
            }
        }
        assert_eq!(matches, ["beta"]);
    }
}
