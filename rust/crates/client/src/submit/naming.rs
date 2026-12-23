//! Choose an executor and the frozen identity of a job.
use super::*;

/// `--executor` names one executor, or a family of fixed shapes by its prefix. A family
/// takes the smallest shape that holds the request, and the question shows which.
pub fn choose<'a>(spec: &Spec, rows: &'a [Value]) -> Result<&'a Value, Error> {
    if let Some(row) = rows.iter().find(|row| row["executor_id"] == spec.executor) {
        return Ok(row);
    }
    let prefix = format!("{}-", spec.executor);
    let family: Vec<&Value> = rows
        .iter()
        .filter(|row| {
            row["limits"]["fixed_resources"] == true
                && row["enabled"] == true
                && row["run_creation"] == true
                && row["executor_id"]
                    .as_str()
                    .is_some_and(|id| id.starts_with(&prefix))
        })
        .collect();
    if family.is_empty() {
        return Err(Error::Submit(format!(
            "no executor named {}; `ml-exp backend` lists them",
            spec.executor
        )));
    }
    let size = |row: &Value, key: &str| row["limits"][key].as_u64().unwrap_or(0);
    family
        .into_iter()
        .filter(|row| {
            u64::from(spec.gpus) <= size(row, "gpus")
                && u64::from(spec.cpus.unwrap_or(0)) <= size(row, "cpus")
                && u64::from(spec.memory_gb.unwrap_or(0)) <= size(row, "memory_gb")
        })
        .min_by_key(|row| {
            (
                size(row, "gpus"),
                size(row, "cpus"),
                size(row, "memory_gb"),
                row["executor_id"].to_string(),
            )
        })
        .ok_or_else(|| {
            Error::Submit(format!(
                "no {} shape holds this request; `ml-exp backend` lists them",
                spec.executor
            ))
        })
}

/// GPUs, CPUs and memory for this executor. A fixed shape always runs whole, so the
/// request only has to fit. Otherwise they are sized from the GPU count unless given.
pub fn resources(spec: &Spec, executor: &str, limits: &Value) -> Result<(u32, u32, u32), Error> {
    let limit = |key: &str| limits[key].as_u64();
    let cap = |wanted: u32, key: &str| match limit(key) {
        Some(max) => wanted.min(u32::try_from(max).unwrap_or(u32::MAX)),
        None => wanted,
    };
    let exceeded = |what: &str, wanted: u64, max: u64| {
        Error::Submit(format!(
            "{what} {wanted} exceeds {max} on {executor} (hint: lower {what} to <= {max} or check `ml-exp backend {executor}`)"
        ))
    };
    if let Some(max) = limit("gpus").filter(|max| u64::from(spec.gpus) > *max) {
        return Err(exceeded("--gpus", spec.gpus.into(), max));
    }
    if let Some(max) = limit("walltime_seconds").filter(|max| spec.walltime_seconds > *max) {
        return Err(exceeded("--time in seconds", spec.walltime_seconds, max));
    }
    let scaled = |each: u32, minimum: u32| spec.gpus.saturating_mul(each).max(minimum);
    let fixed = limits["fixed_resources"] == true;
    let (gpus, default_cpus, default_memory) = if fixed {
        (
            cap(u32::MAX, "gpus"),
            cap(u32::MAX, "cpus"),
            cap(u32::MAX, "memory_gb"),
        )
    } else {
        (
            spec.gpus,
            cap(scaled(8, 2), "cpus"),
            cap(scaled(32, 4), "memory_gb"),
        )
    };
    if spec.gpus == 0 && gpus > 0 {
        return Err(Error::Submit(format!(
            "{executor} always has {gpus} GPUs; use a CPU executor for --gpus 0"
        )));
    }
    let cpus = spec.cpus.unwrap_or(default_cpus);
    let memory = spec.memory_gb.unwrap_or(default_memory);
    if let Some(max) = limit("cpus").filter(|max| u64::from(cpus) > *max) {
        return Err(exceeded("--cpus", cpus.into(), max));
    }
    if let Some(max) = limit("memory_gb").filter(|max| u64::from(memory) > *max) {
        return Err(exceeded("--memory", memory.into(), max));
    }
    Ok(if fixed {
        (gpus, default_cpus, default_memory)
    } else {
        (gpus, cpus, memory)
    })
}

/// Who this job is, known from the inputs alone and before asking the server anything.
pub struct Identity {
    pub request_id: String,
    pub preparation_id: String,
    pub run_id: String,
    pub base_image: String,
    pub prebuilt_runtime_id: Option<String>,
}

/// Select an operator-registered prebuilt runtime on a bare-metal executor, if applicable.
pub fn select_prebuilt_runtime(
    spec: &Spec,
    executor: &Value,
) -> Result<Option<(String, String)>, Error> {
    let prebuilt = executor
        .pointer("/capabilities/prebuilt_runtimes")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if let Some(wanted) = spec.runtime.as_deref() {
        let found = prebuilt.iter().find(|rt| {
            rt["name"].as_str() == Some(wanted)
                || rt["runtime_id"].as_str() == Some(wanted)
                || rt["image"].as_str() == Some(wanted)
        });
        let Some(rt) = found else {
            let names: Vec<&str> = prebuilt
                .iter()
                .filter_map(|r| r["name"].as_str().or_else(|| r["runtime_id"].as_str()))
                .collect();
            let hint = if names.is_empty() {
                "this executor has no prebuilt runtimes".to_owned()
            } else {
                format!("available runtimes: {}", names.join(", "))
            };
            return Err(Error::Submit(format!(
                "unknown runtime '{wanted}' on {} ({hint})",
                executor["executor_id"].as_str().unwrap_or(&spec.executor)
            )));
        };
        let id = rt["runtime_id"].as_str().ok_or(Error::Response)?.to_owned();
        let image = rt["image"].as_str().ok_or(Error::Response)?.to_owned();
        return Ok(Some((id, image)));
    }
    let prebuilt_only = executor["capabilities"]["prebuilt_only"] == true;
    if (prebuilt_only || matches!(executor["kind"].as_str(), Some("baremetal" | "agent")))
        && !prebuilt.is_empty()
    {
        let picked = prebuilt
            .iter()
            .find(|rt| rt["default"] == true)
            .or_else(|| (prebuilt.len() == 1).then(|| &prebuilt[0]));
        if let Some(rt) = picked {
            let id = rt["runtime_id"].as_str().ok_or(Error::Response)?.to_owned();
            let image = rt["image"].as_str().ok_or(Error::Response)?.to_owned();
            return Ok(Some((id, image)));
        }
    }
    if prebuilt_only {
        return Err(Error::Submit(
            "select a registered runtime with --runtime".into(),
        ));
    }
    Ok(None)
}

pub fn identify_prebuilt(
    spec: &Spec,
    content_sha256: &str,
    runtime_id: &str,
    image: &str,
    directory_name: &str,
) -> Result<Identity, Error> {
    let mut fields = vec![
        json!("ml-exp-submit-prebuilt.v1"),
        json!(spec.project),
        json!(spec.executor),
        json!(directory_name),
        json!(content_sha256),
        json!(runtime_id),
        json!(image),
        json!(spec.command),
        json!(spec.gpus),
        json!(spec.cpus),
        json!(spec.memory_gb),
        json!(spec.walltime_seconds),
        json!(spec.seed),
        json!(spec.run_id),
        json!(spec.data),
        json!(spec.env),
        json!(spec.extra),
        json!(spec.max_gpu_hours.map(|hours| hours.to_string())),
        json!(spec.reason),
    ];
    if !spec.shared_datasets.is_empty() {
        fields.push(json!(spec.shared_datasets));
    }
    let identity = canonical::digest(&Value::Array(fields)).map_err(|_| Error::Response)?;
    let request_id = identity[..32].to_owned();
    let run_id = match &spec.run_id {
        Some(run) => run.clone(),
        None => format!("{}-{}", slug(directory_name), &identity[..8]),
    };
    identity::validate_id(&run_id)
        .map_err(|_| Error::Submit(format!("{run_id} is not a valid Run name")))?;
    let preparation_id = preparation::id(&spec.project, &request_id).map_err(Error::Observation)?;
    Ok(Identity {
        request_id,
        preparation_id,
        run_id,
        base_image: image.to_owned(),
        prebuilt_runtime_id: Some(runtime_id.to_owned()),
    })
}

pub fn identify(
    spec: &Spec,
    content_sha256: &str,
    dockerfile: &str,
    directory_name: &str,
) -> Result<Identity, Error> {
    let base_image = base_image(dockerfile)?;
    // What was asked for, not what today's limits and shapes resolve it to, so that a
    // repeat finds the same job even if the operator has changed them since. The server
    // is left out: preparations are already per server, and it can have many spellings.
    // The content, not the archive, so that a change of compression changes nothing.
    let mut fields = vec![
        json!("ml-exp-submit.v2"),
        json!(spec.project),
        json!(spec.executor),
        json!(directory_name),
        json!(content_sha256),
        json!(spec.dockerfile),
        json!(base_image),
        json!(spec.command),
        json!(spec.gpus),
        json!(spec.cpus),
        json!(spec.memory_gb),
        json!(spec.walltime_seconds),
        json!(spec.seed),
        json!(spec.run_id),
        json!(spec.data),
        json!(spec.env),
        json!(spec.extra),
        json!(spec.max_gpu_hours.map(|hours| hours.to_string())),
        json!(spec.reason),
    ];
    if !spec.shared_datasets.is_empty() {
        fields.push(json!(spec.shared_datasets));
    }
    let identity = canonical::digest(&Value::Array(fields)).map_err(|_| Error::Response)?;
    let request_id = identity[..32].to_owned();
    let run_id = match &spec.run_id {
        Some(run) => run.clone(),
        None => format!("{}-{}", slug(directory_name), &identity[..8]),
    };
    identity::validate_id(&run_id)
        .map_err(|_| Error::Submit(format!("{run_id} is not a valid Run name")))?;
    let preparation_id = preparation::id(&spec.project, &request_id).map_err(Error::Observation)?;
    Ok(Identity {
        request_id,
        preparation_id,
        run_id,
        base_image,
        prebuilt_runtime_id: None,
    })
}

/// What it will run on and spend, which depends on the executor as it is today.
pub fn resolve(spec: &Spec, identity: Identity, executor: &Value) -> Result<Plan, Error> {
    let chosen = executor["executor_id"]
        .as_str()
        .ok_or(Error::Response)?
        .to_owned();
    let (gpus, cpus, memory_gb) = resources(spec, &chosen, &executor["limits"])?;
    if gpus == 0 && matches!(executor["kind"].as_str(), Some("slurm" | "baremetal")) {
        return Err(Error::Submit(format!(
            "{chosen} requires at least one accelerator; use --gpus 1 (or --npus 1) or a \
             CPU executor from `ml-exp backend`"
        )));
    }
    let allocation = allocation(spec, &chosen, executor, gpus)?;
    validate_environment(spec)?;
    Ok(Plan {
        request_id: identity.request_id,
        preparation_id: identity.preparation_id,
        run_id: identity.run_id,
        base_image: identity.base_image,
        executor: chosen,
        gpus,
        cpus,
        memory_gb,
        max_gpu_hours: spec
            .max_gpu_hours
            .unwrap_or((f64::from(gpus) * spec.walltime_seconds as f64 / 36.0).ceil() / 100.0),
        allocation,
        prebuilt_runtime_id: identity.prebuilt_runtime_id,
    })
}

/// What this new job will ask for. The default is decided here, and `request` freezes
/// it in the Run. Slurm has nothing to choose, so it asks what it did.
pub(super) fn allocation(
    spec: &Spec,
    chosen: &str,
    executor: &Value,
    gpus: u32,
) -> Result<Option<String>, Error> {
    use ml_exp_core::cloud::pai::Allocation;
    let scheduling = spec.extra.get("scheduling");
    if scheduling.is_some_and(|value| !value.is_object()) {
        return Err(Error::Submit(
            "run.scheduling in the file is not an object".into(),
        ));
    }
    let asked = scheduling
        .and_then(|value| value.get("allocation"))
        .and_then(Value::as_str);
    match executor["kind"].as_str() {
        Some("pai-dlc") => Ok(Some(
            asked
                .unwrap_or(Allocation::for_new_run(gpus).name())
                .to_owned(),
        )),
        Some("slurm" | "baremetal" | "agent") if scheduling.is_some() => {
            let only_alloc = scheduling
                .and_then(Value::as_object)
                .is_some_and(|m| m.len() == 1 && m.contains_key("allocation"));
            if only_alloc {
                let alloc_name = asked.unwrap_or("allocation");
                let src = if spec.allocation_from_config {
                    " from ml-exp.toml"
                } else {
                    ""
                };
                let kind_label = match executor["kind"].as_str() {
                    Some("baremetal") => "baremetal",
                    Some("agent") => "agent",
                    _ => "Slurm",
                };
                eprintln!(
                    "note: ignoring PAI-only --allocation '{alloc_name}'{src} on {kind_label} executor {chosen}"
                );
                Ok(None)
            } else {
                Err(Error::Submit(format!(
                    "{chosen} is a {} executor, which has no priority choice (hint: remove run.scheduling.priority when targeting {chosen})",
                    executor["kind"].as_str().unwrap_or("Slurm")
                )))
            }
        }
        _ => Ok(None),
    }
}

/// What a saved preparation will run, whatever today's executors would resolve to. It
/// is frozen on the server, and it is what the user must be shown.
pub(super) fn frozen(identity: Identity, view: &Value) -> Result<Plan, Error> {
    let frozen = &view["frozen"];
    let number = |key: &str| {
        frozen[key]
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .ok_or(Error::Response)
    };
    Ok(Plan {
        request_id: identity.request_id,
        preparation_id: identity.preparation_id,
        run_id: identity.run_id,
        base_image: identity.base_image,
        executor: frozen["executor"]
            .as_str()
            .ok_or(Error::Response)?
            .to_owned(),
        gpus: number("gpus")?,
        cpus: number("cpus")?,
        memory_gb: number("memory_gb")?,
        max_gpu_hours: frozen["max_gpu_hours"].as_f64().ok_or(Error::Response)?,
        allocation: frozen["allocation"].as_str().map(str::to_owned),
        prebuilt_runtime_id: identity.prebuilt_runtime_id,
    })
}

pub const PATH_PREPEND_ENV: &str = "ML_EXP_PATH_PREPEND";
