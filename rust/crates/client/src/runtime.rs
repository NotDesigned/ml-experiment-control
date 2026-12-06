//! Runtime commands share one bounded request plan, independent of credentials.
use crate::{Client, Error};
use clap::Subcommand;
use serde_json::{Value, json};
use std::{io::Read, path::PathBuf};
#[derive(Subcommand)]
pub enum Command {
    /// List reusable Dockerfile runtime environments in the Project.
    #[command(visible_alias = "ls")]
    List {
        #[arg(long)]
        project: Option<String>,
    },
    /// Build (and on Slurm, materialize to `.sif`) a reusable Dockerfile runtime without submitting a job.
    Build {
        /// Local repository directory containing the Dockerfile (default `.`).
        dir: Option<PathBuf>,
        /// Target executor (e.g. `wyd-l40s`, `wyd-h200`, `pai-h200`); defaults to `ml-exp.toml` / saved config.
        #[arg(long)]
        executor: Option<String>,
        #[arg(long)]
        project: Option<String>,
        /// Dockerfile path relative to directory (defaults to `ml-exp.toml` or `Dockerfile`).
        #[arg(long)]
        dockerfile: Option<String>,
        /// Trigger the build asynchronously and return immediately without waiting for completion.
        #[arg(long)]
        no_wait: bool,
    },
    /// Freeze a source + Dockerfile build; does not submit training.
    Prepare {
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        file: PathBuf,
    },
    Show {
        runtime: String,
        #[arg(long)]
        project: Option<String>,
    },
    Execute {
        runtime: String,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        confirmation: String,
    },
    Materialize {
        runtime: String,
        #[arg(long)]
        project: Option<String>,
    },
    Reconcile {
        runtime: String,
        #[arg(long)]
        project: Option<String>,
    },
    Logs {
        runtime: String,
        #[arg(long)]
        project: Option<String>,
    },
    Progress {
        runtime: String,
        #[arg(long)]
        project: Option<String>,
    },
}
pub struct Plan {
    path: String,
    body: Option<Value>,
    project: String,
    runtime: Option<String>,
}
fn invalid() -> Error {
    Error::Observation("invalid runtime identity or request; no request sent")
}
impl Command {
    pub fn plan(&self) -> Result<Plan, Error> {
        self.plan_with_default(None)
    }

    pub fn plan_with_default(&self, default_project: Option<&str>) -> Result<Plan, Error> {
        let (project_opt, runtime) = match self {
            Self::Build { .. } => {
                return Err(Error::Observation(
                    "use `runtime::build` for standalone runtime builds",
                ));
            }
            Self::Prepare { project, .. } | Self::List { project } => (project.as_deref(), None),
            Self::Show { project, runtime }
            | Self::Execute {
                project, runtime, ..
            }
            | Self::Materialize { project, runtime }
            | Self::Reconcile { project, runtime }
            | Self::Logs { project, runtime }
            | Self::Progress { project, runtime } => (project.as_deref(), Some(runtime)),
        };
        let project = project_opt.or(default_project).ok_or(Error::Observation(
            "pass --project, set `project` in ml-exp.toml, or run `ml-exp config set --project P`",
        ))?;
        ml_exp_core::identity::validate_id(project).map_err(|_| invalid())?;
        if runtime.is_some_and(|id| {
            id.strip_prefix("runtime.")
                .is_none_or(|s| ml_exp_core::sources::validate_archive_digest(s).is_err())
        }) {
            return Err(invalid());
        }
        let base = format!("/api/projects/{project}/runtimes");
        let (path, body) = match self {
            Self::Build { .. } => unreachable!(),
            Self::List { .. } => (base, None),
            Self::Prepare { file, .. } => {
                let mut bytes = Vec::new();
                std::fs::File::open(file)
                    .map_err(|_| invalid())?
                    .take(65537)
                    .read_to_end(&mut bytes)
                    .map_err(|_| invalid())?;
                if bytes.len() > 65536 {
                    return Err(invalid());
                }
                let definition: ml_exp_core::cloud::build::Definition = serde_json::from_value(
                    Value::Object(ml_exp_core::json::mapping(&bytes).map_err(|_| invalid())?),
                )
                .map_err(|_| invalid())?;
                definition.validate().map_err(|_| invalid())?;
                (base, Some(json!(definition)))
            }
            Self::Execute {
                runtime,
                confirmation,
                ..
            } => {
                if confirmation != &format!("BUILD {runtime}") {
                    return Err(invalid());
                }
                (
                    format!("{base}/{runtime}/execute"),
                    Some(json!({"confirmation":confirmation})),
                )
            }
            Self::Materialize { runtime, .. } => {
                (format!("{base}/{runtime}/materialize"), Some(json!({})))
            }
            Self::Reconcile { runtime, .. } => {
                (format!("{base}/{runtime}/reconcile"), Some(json!({})))
            }
            Self::Show { runtime, .. } => (format!("{base}/{runtime}"), None),
            Self::Logs { runtime, .. } => (format!("{base}/{runtime}/logs"), None),
            Self::Progress { runtime, .. } => (format!("{base}/{runtime}/progress"), None),
        };
        Ok(Plan {
            path,
            body,
            project: project.to_owned(),
            runtime: runtime.cloned(),
        })
    }
}
pub fn execute(client: &Client, plan: Plan, health: &Value) -> Result<Value, Error> {
    if !health["capabilities"]
        .as_array()
        .is_some_and(|a| a.iter().any(|v| v == "native-runtime-builds.v1"))
    {
        return Err(Error::Observation(
            "server has not configured native runtime builds",
        ));
    }
    let value = match plan.body {
        Some(body) => client.post(&plan.path, &body)?,
        None => client.get(&plan.path)?,
    };
    if plan
        .runtime
        .as_ref()
        .is_some_and(|id| value["runtime_id"] != *id)
        || value.get("project").is_some_and(|p| p != &plan.project)
    {
        return Err(Error::Response);
    }
    Ok(value)
}

/// Decoupled one-command runtime pre-warming: upload source, build OCI image, and
/// (for Slurm executors with `oci_to_sif`) materialize the `.sif` with live log streaming,
/// without authoring or submitting any training job.
#[allow(clippy::too_many_arguments)]
pub fn build(
    client: &Client,
    health: &Value,
    dir: &std::path::Path,
    project: &str,
    executor: &str,
    dockerfile: &str,
    wait: bool,
    mut on_status: impl FnMut(&str),
) -> Result<Value, Error> {
    if !health["capabilities"]
        .as_array()
        .is_some_and(|a| a.iter().any(|v| v == "native-runtime-builds.v1"))
    {
        return Err(Error::Observation(
            "server has not configured native runtime builds",
        ));
    }
    ml_exp_core::identity::validate_id(project).map_err(|_| invalid())?;
    ml_exp_core::identity::validate_id(executor).map_err(|_| invalid())?;
    let df_path = dir.join(dockerfile);
    let df_text = std::fs::read_to_string(&df_path)
        .map_err(|_| Error::Submit(format!("cannot read Dockerfile {}", df_path.display())))?;
    let base_image = crate::submit::base_image(&df_text)?;
    let executors = client.get("/api/executors")?;
    let exec_doc = executors["executors"]
        .as_array()
        .and_then(|arr| arr.iter().find(|e| e["executor_id"] == executor))
        .ok_or_else(|| Error::Submit(format!("unknown executor `{executor}`")))?;
    let needs_sif = exec_doc["capabilities"]["oci_to_sif"] == true;

    on_status(&format!(
        "Packing source ({}) for {project} on {executor}...",
        dir.display()
    ));
    let uploaded = crate::sources::import_directory(client, project, dir, health)?;
    let source_id = uploaded["source_id"]
        .as_str()
        .ok_or(Error::Response)?
        .to_owned();
    let definition = ml_exp_core::cloud::build::Definition {
        source_id,
        executor: executor.to_owned(),
        base_image,
        dockerfile: dockerfile.to_owned(),
    };
    definition.validate().map_err(|_| invalid())?;
    let base = format!("/api/projects/{project}/runtimes");
    let mut current = client.post(&base, &json!(definition))?;
    let runtime_id = current["runtime_id"]
        .as_str()
        .ok_or(Error::Response)?
        .to_owned();
    on_status(&format!(
        "Runtime {runtime_id} ({executor}): status={}",
        current["status"].as_str().unwrap_or("?")
    ));
    if current["status"] == "READY" && (!needs_sif || current["slurm_runtime"].is_object()) {
        return Ok(current);
    }
    if current["status"] == "PREPARED" {
        let confirmation = format!("BUILD {runtime_id}");
        current = client.post(
            &format!("{base}/{runtime_id}/execute"),
            &json!({"confirmation": confirmation}),
        )?;
    }
    if !wait {
        return Ok(current);
    }
    let mut printed_lines = 0usize;
    let mut last_note = String::new();
    let mut materialize_triggered = false;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(7200);
    while std::time::Instant::now() < deadline {
        let status = current["status"].as_str().unwrap_or("");
        if status == "READY" && (!needs_sif || current["slurm_runtime"].is_object()) {
            return Ok(current);
        }
        if status == "RECONCILE_REQUIRED" {
            let err_msg = current["build_error"]["stderr"]
                .as_str()
                .or_else(|| current["build_error"]["code"].as_str())
                .unwrap_or("runtime build failed");
            return Err(Error::Submit(format!(
                "runtime {runtime_id} failed: {err_msg}"
            )));
        }
        if needs_sif
            && current["runtime"].is_object()
            && current["slurm_runtime"].is_null()
            && !materialize_triggered
        {
            materialize_triggered = true;
            on_status(&format!(
                "OCI image ready; converting OCI -> SIF on {executor} gateway..."
            ));
            match client.post(&format!("{base}/{runtime_id}/materialize"), &json!({})) {
                Ok(v) => {
                    current = v;
                    continue;
                }
                Err(Error::Http(f)) if f.error_code == "OCI_TO_SIF_EXECUTING" => {}
                Err(err) => return Err(err),
            }
        }
        if let Ok(logs) = client.get(&format!("{base}/{runtime_id}/logs")) {
            if let Some(lines) = logs["lines"].as_array() {
                for line in lines.iter().skip(printed_lines) {
                    if let Some(s) = line.as_str() {
                        on_status(s);
                    }
                }
                printed_lines = lines.len();
            }
            let p_mb = logs["partial_bytes"].as_u64().unwrap_or(0) / (1024 * 1024);
            let c_mb = logs["cache_bytes"].as_u64().unwrap_or(0) / (1024 * 1024);
            let t_mb = logs["tmpdir_bytes"].as_u64().unwrap_or(0) / (1024 * 1024);
            if p_mb > 0 || c_mb > 0 || t_mb > 0 {
                let note = format!(
                    "  [SIF progress] partial={p_mb} MiB, cache={c_mb} MiB, tmp={t_mb} MiB"
                );
                if note != last_note {
                    on_status(&note);
                    last_note = note;
                }
            }
        }
        std::thread::sleep(std::time::Duration::from_secs(5));
        current = client.get(&format!("{base}/{runtime_id}"))?;
    }
    Err(Error::Submit(format!(
        "timed out waiting for runtime {runtime_id} to become READY"
    )))
}
