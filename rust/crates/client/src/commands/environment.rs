//! Build and inspect Runtimes.
use super::*;

pub(crate) fn handle(
    ctx: &Context<'_>,
    command: ml_exp_client::runtime::Command,
    plan: Option<ml_exp_client::runtime::Plan>,
) -> CommandResult {
    let Context {
        client, settings, ..
    } = *ctx;

    let health = client.health()?;
    let value = if let ml_exp_client::runtime::Command::Build {
        dir,
        executor,
        project,
        dockerfile,
        no_wait,
    } = command
    {
        let directory = dir.unwrap_or_else(|| PathBuf::from("."));
        let raw_cfg =
            ml_exp_client::repo_config::RepoConfig::discover(&directory).unwrap_or_default();
        let exec = executor
                            .or(raw_cfg.executor.clone())
                            .or_else(|| settings.executor.clone())
                            .ok_or(
                                "pass --executor, set `executor` in ml-exp.toml, or run `ml-exp config set --executor E`",
                            )?;
        let repo_cfg = raw_cfg.for_executor(Some(&exec));
        let proj = project
                            .or(repo_cfg.project)
                            .or_else(|| settings.project.clone())
                            .ok_or(
                                "pass --project, set `project` in ml-exp.toml, or run `ml-exp config set --project P`",
                            )?;
        let df = dockerfile
            .or(repo_cfg.dockerfile)
            .unwrap_or_else(|| "Dockerfile".into());
        let quiet = ctx.json;
        ml_exp_client::runtime::build(
            client,
            &health,
            &directory,
            &proj,
            &exec,
            &df,
            !no_wait,
            |msg| {
                if !quiet {
                    eprintln!("{msg}");
                }
            },
        )?
    } else {
        ml_exp_client::runtime::execute(client, plan.ok_or("runtime plan unavailable")?, &health)?
    };
    Ok(if ctx.json {
        Output::Json(value)
    } else {
        Output::Text(presentation::runtime_view(&value))
    })
}
