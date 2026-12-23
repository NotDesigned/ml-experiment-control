//! Wait for a condition.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: WaitArgs) -> CommandResult {
    let Context {
        client, settings, ..
    } = *ctx;
    let WaitArgs {
        runs,
        project,
        until,
        any,
        timeout,
        interval,
        tail,
    } = command;

    let cond = ml_exp_client::wait::WaitUntil::parse(&until)?;
    let repo_cfg = ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
        .unwrap_or_default();
    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
    let health = client.health()?;
    let mut targets = Vec::with_capacity(runs.len());
    for raw in runs {
        let (inline_proj, run_id) =
            ml_exp_client::submit::split_project_run(project.as_deref(), &raw)?;
        let proj = inline_proj
            .or(project.as_deref())
            .or(default_proj)
            .ok_or("specify --project (or set project in ml-exp.toml / ml-exp config)")?
            .to_owned();
        ml_exp_core::identity::validate_id(&proj)?;
        ml_exp_core::identity::validate_id(run_id)?;
        targets.push(ml_exp_client::wait::WaitTarget {
            project: proj,
            run_id: run_id.to_owned(),
            attempt: None,
        });
    }
    let opts = ml_exp_client::wait::Options {
        until: cond,
        any,
        timeout: std::time::Duration::from_secs(timeout),
        interval: std::time::Duration::from_secs(interval),
        tail_lines: tail,
    };
    let res = ml_exp_client::wait::run(client, &health, &targets, &opts, |msg| {
        eprintln!("{msg}");
    })?;
    if !res.exit_ok {
        if ctx.json {
            write_stdout_line(&serde_json::to_string_pretty(&res.value)?)?;
        } else {
            eprintln!("{}", presentation::wait_summary(&res.value));
        }
        use ml_exp_client::feedback::WaitExit;
        return Err(if res.value["status"] == "TIMEOUT" {
            WaitExit::Timeout
        } else {
            WaitExit::Failed
        }
        .into());
    }
    Ok(if ctx.json {
        Output::Json(res.value)
    } else {
        Output::Text(presentation::wait_summary(&res.value))
    })
}
