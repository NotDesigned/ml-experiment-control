//! Show retained state.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: StorageArgs) -> CommandResult {
    let Context {
        client, settings, ..
    } = *ctx;
    let StorageArgs {
        project,
        all_projects,
        live: _,
        all,
    } = command;

    let target_project = if all_projects {
        None
    } else {
        let repo_project =
            ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                .ok()
                .and_then(|c| c.project);
        project
            .or(repo_project)
            .or_else(|| settings.project.clone())
    };
    let doc = ml_exp_client::purge_state::storage(client, target_project.as_deref(), !all)?;
    Ok(if ctx.json {
        Output::Json(doc)
    } else {
        Output::Text(ml_exp_client::purge_state::render_storage(&doc, all))
    })
}
