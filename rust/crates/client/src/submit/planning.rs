//! Build the plan and request, and show the image build.
use super::*;

/// Apply `ml-exp.toml` `path_prepend` according to target runtime kind:
/// - Container builds (`prebuilt_host == false`): synthesize `PATH = "<prepend>:<DEFAULT_CONTAINER_PATH>"`
///   when `PATH` is not explicitly set, preserving exact container behavior and hashes.
/// - Prebuilt host/Agent runtimes (`prebuilt_host == true`): never clobber `PATH` with a
///   container `PATH` (so `enable_host_runtime_env()` forwards the Agent's runtime `$VIRTUAL_ENV/bin`
///   and ambient host `PATH`), and pass `ML_EXP_PATH_PREPEND` for worker-side prepending.
pub fn apply_path_prepend(spec: &Spec, prebuilt_host: bool) -> Spec {
    if spec.path_prepend.is_empty() {
        return spec.clone();
    }
    let mut out = spec.clone();
    out.path_prepend.clear();
    if !out.env.contains_key("PATH") {
        if prebuilt_host {
            out.env
                .entry(PATH_PREPEND_ENV.into())
                .or_insert_with(|| spec.path_prepend.join(":"));
        } else {
            let mut parts: Vec<&str> = spec.path_prepend.iter().map(String::as_str).collect();
            parts.push(crate::repo_config::DEFAULT_CONTAINER_PATH);
            out.env.insert("PATH".into(), parts.join(":"));
        }
    }
    out
}

pub fn plan(
    spec: &Spec,
    content_sha256: &str,
    dockerfile: &str,
    executor: &Value,
    directory_name: &str,
) -> Result<Plan, Error> {
    let spec = apply_path_prepend(spec, false);
    resolve(
        &spec,
        identify(&spec, content_sha256, dockerfile, directory_name)?,
        executor,
    )
}

pub(super) fn latest_for(
    spec: &Spec,
    run_id: &str,
    submission: Option<&str>,
    unsettled: bool,
) -> Latest {
    Latest {
        project: spec.project.clone(),
        run_id: run_id.to_owned(),
        submission_id: submission.map(str::to_owned),
        unsettled,
    }
}

pub(super) fn slug(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
        .take(40)
        .collect();
    let cleaned = cleaned.trim_start_matches(['-', '_']);
    if cleaned.is_empty() {
        "run".into()
    } else {
        cleaned.into()
    }
}

/// Rounded up to a hundredth.
pub(super) fn gpu_hours(gpus: u32, walltime_seconds: u64) -> f64 {
    (f64::from(gpus) * walltime_seconds as f64 / 36.0).ceil() / 100.0
}

/// What the user agrees to. It must show everything that decides the spend.
pub fn summary(spec: &Spec, plan: &Plan, files: usize, environment: &str) -> String {
    let mut lines = vec![
        format!("Run {}", plan.run_id),
        format!("  executor  {}", plan.executor),
        format!("  command   {}", spec.command.join(" ")),
        format!("  image     {}", plan.base_image),
        format!(
            "  source    {files} files from {}",
            spec.directory.display()
        ),
        format!("  environment {environment}"),
        format!(
            "  resources {} GPU, {} CPU, {} GB",
            plan.gpus, plan.cpus, plan.memory_gb
        ),
        format!("  time      up to {} seconds", spec.walltime_seconds),
        // Not `max_gpu_hours`: a file can set that note to anything.
        format!(
            "  spend     up to {} GPU hours",
            gpu_hours(plan.gpus, spec.walltime_seconds)
        ),
    ];
    match plan.allocation.as_deref() {
        Some("guaranteed") => lines.push("  allocation guaranteed: only the quota".into()),
        Some(name) => {
            let may = if name == "idle_only" { "only" } else { "also" };
            lines.push(format!(
                "  allocation {name}: uses {may} idle resources, so THIS JOB MAY BE PREEMPTED and \
                 end early. Write checkpoints; --allocation guaranteed avoids this"
            ));
        }
        None => {}
    }
    if !spec.data.is_empty() {
        let names: Vec<&str> = spec.data.iter().map(|(name, _)| name.as_str()).collect();
        lines.push(format!("  data      {}", names.join(", ")));
    }
    if !spec.shared_datasets.is_empty() {
        lines.push(format!("  shared    {}", spec.shared_datasets.join(", ")));
    }
    if !spec.env.is_empty() {
        let names: Vec<&str> = spec.env.keys().map(String::as_str).collect();
        lines.push(format!("  env       {}", names.join(", ")));
    }
    if let Some(p) = spec.extra.get("periodic_eval") {
        lines.push(format!(
            "  periodic  {} on {} every {} steps, at most {} evaluations × {} GPU × {} seconds per Run",
            p["label"].as_str().unwrap_or("-"),p["executor"].as_str().unwrap_or(&spec.executor),p["every_steps"], p["max_jobs"], p["gpus"], p["walltime_seconds"]
        ));
    }
    if !spec.extra.is_empty() {
        let names: Vec<&str> = spec.extra.keys().map(String::as_str).collect();
        lines.push(format!("  also      {}", names.join(", ")));
    }
    lines.join("\n")
}

pub(super) fn request(
    spec: &Spec,
    plan: &Plan,
    source_id: &str,
    code_source_id: Option<&str>,
) -> Result<preparation::Request, Error> {
    let mut run = json!({
        "run_id": plan.run_id,
        "executor": plan.executor,
        "command": spec.command,
        "resources": {"gpus": plan.gpus, "cpus": plan.cpus, "memory_gb": plan.memory_gb},
        "walltime_seconds": spec.walltime_seconds,
        "seed": spec.seed,
    });
    if !spec.env.is_empty() {
        run["env"] = json!(spec.env);
    }
    if !spec.data.is_empty() {
        run["data"] = spec
            .data
            .iter()
            .map(|(name, asset)| json!({"name": name, "asset_id": asset}))
            .collect();
    }
    if !spec.shared_datasets.is_empty() {
        run["shared_data"] = json!(spec.shared_datasets);
    }
    if let Value::Object(run) = &mut run {
        run.extend(spec.extra.clone());
        let scheduling = run.get("scheduling").and_then(Value::as_object);
        let only_alloc = scheduling.is_some_and(|m| m.len() == 1 && m.contains_key("allocation"));
        if plan.allocation.is_none()
            && (scheduling.is_some_and(Map::is_empty)
                || (only_alloc && (plan.gpus > 0 || spec.allocation_from_config)))
        {
            run.remove("scheduling");
        }
    }
    if let Some(code) = code_source_id {
        run["code_source_id"] = json!(code);
    }
    // A chosen allocation is already here. This freezes a defaulted one in the new Run,
    // since a Run with no `scheduling` means guaranteed. A guaranteed job stays absent,
    // and its Run is what it was before there was any choice.
    if let Some(name) = plan
        .allocation
        .as_deref()
        .filter(|name| *name != "guaranteed")
    {
        run["scheduling"]["allocation"] = json!(name);
    }
    let runtime_field = if let Some(runtime_id) = &plan.prebuilt_runtime_id {
        run["runtime_id"] = json!(runtime_id);
        Value::Null
    } else {
        json!({
            "source_id": source_id,
            "executor": plan.executor,
            "base_image": plan.base_image,
            "dockerfile": spec.dockerfile,
        })
    };
    let request: preparation::Request = serde_json::from_value(json!({
        "request_id": plan.request_id,
        "runtime": runtime_field,
        "run": run,
        "approval": {
            "max_gpu_hours": plan.max_gpu_hours,
            "reason": spec.reason.as_deref().unwrap_or(REASON),
        },
    }))
    .map_err(|_| Error::Response)?;
    request
        .validate(&spec.project)
        .map_err(Error::Observation)?;
    Ok(request)
}

/// Why waiting longer cannot help. Stopping the wait never stops anything on the server.
///
/// A missing receipt alone proves nothing: after an API restart the build may still be
/// running, and it reports just that. Only the builder saying it is idle ends that wait.
pub(super) fn stopped(view: &Value, builder_idle: bool) -> Option<String> {
    if view["abandoned"] == true || view["status"] == "ABANDONED" {
        return Some(ml_exp_core::preparation::classify_pending(view, None).note);
    }
    if let Some(code) = view["error_code"].as_str() {
        return Some(format!("data preparation failed with {code}"));
    }
    let runtime = &view["runtime"];
    let error = &runtime["build_error"];
    let idle = matches!(
        runtime["status"].as_str(),
        Some("PREPARED" | "RECONCILE_REQUIRED")
    );
    if idle
        && !error.is_null()
        && !matches!(
            error["code"].as_str(),
            Some("BUILD_EXECUTING" | "OCI_TO_SIF_EXECUTING")
        )
    {
        let id = runtime["runtime_id"].as_str().unwrap_or("RUNTIME");
        let project = view["project"].as_str().unwrap_or("PROJECT");
        let logs = format!("`ml-exp env logs {id} --project {project}`");
        // The original cause is kept beside a later "receipt missing".
        let cause = if error["build_failure"].is_null() {
            error
        } else {
            &error["build_failure"]
        };
        let code = cause["code"].as_str().unwrap_or("UNKNOWN");
        let step = runtime["operator_step"]
            .as_str()
            .map(|step| format!(". {step}"))
            .unwrap_or_default();
        if matches!(code, "BUILD_RECEIPT_MISSING" | "NATIVE_BUILD_RPC_UNCERTAIN") {
            // Proof that nothing was left means it is not running, whatever was last seen.
            return (builder_idle || runtime["retry_safe"] == true).then(|| {
                format!(
                    "the image build is not running and left no result ({code}), so its outcome \
                     is unresolved. See {logs}. Running this command again checks once more \
                     and builds again if nothing was left behind; changing the code or the \
                     Dockerfile starts a new build{step}"
                )
            });
        }
        let reason = cause["stderr"]
            .as_str()
            .filter(|s| !s.is_empty())
            .or(cause["details"]["reason"].as_str())
            .or(cause["details"]["error_class"].as_str())
            .map(|reason| format!(" ({reason})"))
            .unwrap_or_default();
        return Some(format!(
            "the image build failed with {code}{reason}. See {logs}. Running this command \
             again builds again if nothing was left behind; changing the code or the \
             Dockerfile starts a new build{step}"
        ));
    }
    if view["data"]["new_request_allowed"] == true {
        let later = if view["auto_submit"] == true {
            format!(
                ". The server may start another copy and submit the job later; \
                 `ml-exp cancel {}` stops that",
                view["run_id"].as_str().unwrap_or("RUN")
            )
        } else {
            String::new()
        };
        return Some(format!(
            "the dataset copy failed; see `ml-exp data diagnose`, then run this command again{later}"
        ));
    }
    None
}

/// What an earlier command's build left behind is proven safe to start over. One
/// command does this once: a build that fails while it watches is reported, not repeated.
pub(super) fn may_build_again(view: &Value) -> bool {
    let runtime = &view["runtime"];
    runtime["retry_safe"] == true && !runtime["build_error"].is_null()
}

/// The Runtime still being built, if any. Progress is read for this one.
pub(super) fn building(view: &Value) -> Option<&str> {
    let runtime = &view["runtime"];
    matches!(
        runtime["status"].as_str(),
        Some("PREPARED" | "EXECUTING" | "RECONCILE_REQUIRED")
    )
    .then(|| runtime["runtime_id"].as_str())
    .flatten()
}

pub(super) fn stage(view: &Value) -> &'static str {
    if building(view).is_some() {
        let rt = &view["runtime"];
        let err = &rt["build_error"];
        if rt["phase"] == "OCI_TO_SIF"
            || rt["progress"]["phase"] == "OCI_TO_SIF"
            || err["phase"] == "OCI_TO_SIF"
            || err["code"] == "OCI_TO_SIF_EXECUTING"
        {
            "converting OCI -> SIF on Slurm gateway"
        } else {
            "building the image"
        }
    } else if view["phase"] == "DATA_PREPARATION" {
        "preparing data"
    } else {
        "preparing"
    }
}

/// Only the lines not shown yet. Each read returns the end of the log, so the two
/// reads overlap wherever the end of the old one is the start of the new one.
pub fn new_lines<'a>(shown: &[String], current: &'a [String]) -> &'a [String] {
    let overlap = (0..=shown.len().min(current.len()))
        .rev()
        .find(|size| shown[shown.len() - size..] == current[..*size])
        .unwrap_or(0);
    &current[overlap..]
}

#[derive(Default)]
pub(super) struct BuildView {
    pub(super) phase: String,
    pub(super) lines: Vec<String>,
    pub(super) warned: bool,
}

/// Best effort: a failed read only means less to show, and never affects the build.
pub(super) fn show_build(
    client: &Client,
    spec: &Spec,
    runtime: &str,
    health: &Value,
    view: &mut BuildView,
    progress: &mut dyn FnMut(&str),
) -> Option<bool> {
    let command = runtime::Command::Progress {
        project: Some(spec.project.clone()),
        runtime: runtime.to_owned(),
    };
    let value = command
        .plan()
        .and_then(|plan| runtime::execute(client, plan, health))
        .ok()?;
    let state = &value["progress"];
    if let Some(phase) = state["phase"].as_str().filter(|phase| *phase != view.phase) {
        progress(&match state["message"].as_str() {
            Some(message) => format!("[build] {phase}: {message}"),
            None => format!("[build] {phase}"),
        });
        view.phase = phase.to_owned();
    }
    let lines: Vec<String> = value["lines"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|line| line.as_str().map(str::to_owned))
        .collect();
    for line in new_lines(&view.lines, &lines) {
        progress(&format!("  {line}"));
    }
    view.lines = lines;
    if state["no_progress_warning"] == true && !view.warned {
        progress("[build] no new output for two minutes; it may still be working");
    }
    view.warned = state["no_progress_warning"] == true;
    state["status"].as_str().map(|status| status != "EXECUTING")
}

pub(super) fn show(client: &Client, id: &str, health: &Value) -> Result<Value, Error> {
    submissions::execute(
        client,
        &submissions::plan(submissions::Command::Show { submission: id })?,
        health,
    )
}

/// Only this can be sent. Anything else may already have a job, or can never have
/// one until it is prepared again, so sending is out of the question.
pub(super) fn unsent(status: &Value) -> bool {
    status.as_str() == Some("PREPARED")
}

/// Prepared again or never: BLOCKED and an expired gate have no job.
pub(super) fn may_exist(status: &Value) -> bool {
    !unsent(status) && status != "BLOCKED"
}
