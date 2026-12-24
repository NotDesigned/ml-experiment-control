//! Decide every setting of one Run, for a single submit and for each Run of a batch.
use super::*;
use ml_exp_client::batch_submit::{BatchDefaults, BatchRun};

/// The first layer that has a value.
fn first<T: Clone, const N: usize>(layers: [&Option<T>; N]) -> Option<T> {
    layers.into_iter().find_map(Clone::clone)
}
fn duration(raw: &Option<String>) -> Result<Option<u64>, String> {
    raw.as_deref().map(submit::parse_time).transpose()
}
/// Add each pair in place of an earlier one with the same name.
fn replace<'a>(
    pairs: &mut Vec<(String, String)>,
    more: impl IntoIterator<Item = (&'a String, &'a String)>,
) {
    for (name, value) in more {
        pairs.retain(|(known, _)| known != name);
        pairs.push((name.clone(), value.clone()));
    }
}
fn union(mut list: Vec<String>, more: &[String]) -> Vec<String> {
    for value in more {
        if !list.contains(value) {
            list.push(value.clone());
        }
    }
    list
}

/// Settings come from the Run's entry in the batch file, then the file's defaults, the
/// command line, and ml-exp.toml. Tracking and its names put the command line first. A
/// single submit has an empty entry and empty defaults.
pub(super) fn spec(
    args: &SubmitArgs,
    inputs: &Inputs<'_>,
    name: Option<&str>,
    item: &BatchRun,
    defs: &BatchDefaults,
) -> Result<submit::Spec, Box<dyn std::error::Error>> {
    let settings = inputs.settings;
    let profiled = match first([&item.profile, &defs.profile, &args.profile]) {
        Some(name) => inputs.repo.with_profile(&name)?,
        None => inputs.repo.clone(),
    };
    let executor = first([&item.executor, &defs.executor, &args.executor]);
    let repo = profiled.for_executor(
        executor
            .as_deref()
            .or(profiled.executor.as_deref())
            .or(settings.executor.as_deref()),
    );
    let project = first([&item.project, &defs.project, &args.project]);
    let (inline_project, run_id) = match name {
        Some(raw) => {
            let (project, run) = submit::split_project_run(project.as_deref(), raw)?;
            (project.map(str::to_owned), Some(run.to_owned()))
        }
        None => (None, None),
    };
    let allocation = first([&item.allocation, &defs.allocation, &args.allocation]);

    let mut env: Vec<(String, String)> = repo.env.clone().into_iter().collect();
    replace(&mut env, &defs.env);
    replace(&mut env, args.env.iter().map(|(k, v)| (k, v)));
    replace(&mut env, &item.env);
    let requirements = ml_exp_core::cloud::agent::AGENT_REQUIREMENTS_ENV.to_owned();
    replace(
        &mut env,
        args.requirements.iter().map(|file| (&requirements, file)),
    );
    let mut data = repo.data.clone();
    for layer in [&defs.data, &args.data, &item.data] {
        replace(&mut data, layer.iter().map(|(k, v)| (k, v)));
    }

    // Arguments that start with a dash continue the command of ml-exp.toml.
    let typed = &args.command;
    let continues = !repo.command.is_empty() && typed.first().is_some_and(|a| a.starts_with('-'));
    let batch = [&item.command, &defs.command]
        .into_iter()
        .find(|command| !command.is_empty());
    let mut command = match batch {
        Some(command) => command.clone(),
        None if typed.is_empty() || continues => repo.command.clone(),
        None => typed.clone(),
    };
    command.extend(repo.args.clone());
    if batch.is_none() && continues {
        command.extend(typed.clone());
    }
    command.extend(item.args.clone());

    let torchrun = match first([&item.launcher, &defs.launcher, &args.launcher]) {
        Some(l) if l.eq_ignore_ascii_case("torchrun") => true,
        Some(l) if l.eq_ignore_ascii_case("direct") || l.eq_ignore_ascii_case("none") => false,
        _ => first([&item.torchrun, &defs.torchrun])
            .unwrap_or(args.torchrun || repo.torchrun == Some(true)),
    };
    let fork = |state: &Option<String>| state.as_ref().map(|s| format!("state:{s}"));
    let resume_from = first([
        &fork(&item.fork_state),
        &item.resume_from,
        &fork(&args.fork_state),
        &args.resume_from,
    ]);
    let walltime_seconds = first([
        &duration(&item.time)?,
        &duration(&defs.time)?,
        &args.time,
        &repo.walltime_seconds,
    ]);
    let max_continuations = resolve_max_continuations(
        first([
            &item.max_continuations,
            &defs.max_continuations,
            &args.max_continuations,
        ]),
        args.total_time,
        walltime_seconds,
        repo.max_continuations,
    )?;
    let default_tracking = defs
        .tracking
        .as_deref()
        .map(submit::parse_tracking)
        .transpose()?;
    let tracking = args.tracking.or(default_tracking).or(repo.tracking);
    let wandb_mirror = first([
        &item.wandb_mirror,
        &defs.wandb_mirror,
        &args.wandb_mirror,
        &repo.wandb_mirror,
    ])
    .or_else(|| {
        (tracking.is_none_or(|t| t.wandb) && !inputs.file_disables_wandb)
            .then(|| "on_metric".into())
    });
    let mut spec = submit::spec(
        submit::Options {
            project: first([&inline_project, &project, &repo.project]),
            allocation_from_config: allocation.is_none() && repo.allocation.is_some(),
            allocation: allocation.or(repo.allocation),
            executor: executor.or(repo.executor),
            directory: inputs.directory.clone(),
            dockerfile: first([
                &item.dockerfile,
                &defs.dockerfile,
                &args.dockerfile,
                &repo.dockerfile,
            ]),
            runtime: first([&args.runtime, &repo.runtime]),
            command,
            gpus: first([&item.gpus, &defs.gpus, &args.gpus, &repo.gpus]),
            cpus: first([&item.cpus, &defs.cpus, &args.cpus, &repo.cpus]),
            memory_gb: first([&item.memory, &defs.memory, &args.memory, &repo.memory]),
            walltime_seconds,
            seed: item.seed.or(args.seed),
            run_id,
            data,
            shared_datasets: union(repo.shared_datasets, &args.shared_datasets),
            env,
            path_prepend: repo.path_prepend,
            priority: first([
                &item.priority,
                &defs.priority,
                &args.priority,
                &repo.priority,
            ]),
            tracking,
            mlflow_experiment: first([
                &args.mlflow_experiment,
                &defs.mlflow_experiment,
                &repo.mlflow_experiment,
            ]),
            wandb_project: first([
                &args.wandb_project,
                &defs.wandb_project,
                &repo.wandb_project,
            ]),
            wandb_mirror,
            wandb_resume_from: first([&item.wandb_resume_from, &args.wandb_resume_from]),
            new_wandb_run: item.new_wandb_run.unwrap_or(args.new_wandb_run),
            keep_state: first([&item.keep_state, &defs.keep_state])
                .unwrap_or(args.keep_state || repo.keep_state == Some(true)),
            auto_purge_state_on_success: first([
                &item.auto_purge_state_on_success,
                &defs.auto_purge_state_on_success,
            ])
            .unwrap_or(
                args.auto_purge_state_on_success || repo.auto_purge_state_on_success == Some(true),
            ),
            checkpoint_defaults: repo.checkpoints,
            checkpoints: item.checkpoints(defs, &inputs.checkpoints),
            exclude: union(repo.exclude, &args.exclude),
            retry_on_preempt: first([
                &item.retry_on_preempt,
                &defs.retry_on_preempt,
                &args.retry_on_preempt,
                &repo.retry_on_preempt,
            ]),
            max_continuations,
            drain_grace_seconds: resolve_drain_grace(
                first([
                    &duration(&item.drain_grace)?,
                    &duration(&defs.drain_grace)?,
                    &args.drain_grace,
                ]),
                repo.drain_grace_seconds,
                walltime_seconds,
            ),
            stall_timeout_seconds: first([
                &duration(&item.stall_timeout)?,
                &duration(&defs.stall_timeout)?,
                &args.stall_timeout,
                &repo.stall_timeout_seconds,
            ]),
            resume_from,
            mount_runs: args.mount_runs.clone(),
            torchrun,
            min_gpus: first([
                &item.min_gpus,
                &defs.min_gpus,
                &args.min_gpus,
                &repo.min_gpus,
            ]),
            fallback_timeout_seconds: first([
                &duration(&item.queue_timeout)?,
                &duration(&defs.queue_timeout)?,
                &args.queue_timeout,
                &repo.fallback_timeout_seconds,
            ]),
            target_gpus: first([
                &item.target_gpus,
                &defs.target_gpus,
                &args.target_gpus,
                &repo.target_gpus,
            ]),
            auto_upscale: first([&item.auto_upscale, &defs.auto_upscale])
                .unwrap_or(args.auto_upscale || repo.auto_upscale == Some(true)),
            group: first([
                &item.group,
                &defs.group,
                &args.group,
                &env_group(),
                &repo.group,
            ]),
        },
        inputs.file_bytes.as_deref(),
        settings.project.as_deref(),
        settings.executor.as_deref(),
    )?;
    inputs.views.apply(&mut spec)?;
    ml_exp_core::identity::validate_id(&spec.project)?;
    ml_exp_core::identity::validate_id(&spec.executor)?;
    Ok(spec)
}
