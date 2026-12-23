//! Show backend capacity.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: BackendArgs) -> CommandResult {
    let Context {
        client, settings, ..
    } = *ctx;
    let BackendArgs {
        executors,
        refresh,
        timeout,
        all,
    } = command;

    let effective_timeout_secs = timeout
        .or(ctx.repo.backend_timeout_seconds)
        .unwrap_or(if refresh { 30 } else { 5 });
    let req_timeout = std::time::Duration::from_secs(effective_timeout_secs);
    let get_path = |cli: &Client, p: &str| cli.get_timeout(p, req_timeout);
    let post_path =
        |cli: &Client, p: &str, b: &serde_json::Value| cli.post_timeout(p, b, req_timeout);
    client.health()?;
    let mut targets = executors;
    if targets.is_empty() && refresh {
        let explicit_active: Vec<String> = ctx
            .repo
            .active_executors
            .iter()
            .filter(|s| !s.contains('*') && !s.contains('?'))
            .filter(|s| all || ctx.repo.allows_executor_in_listing(s))
            .cloned()
            .collect();
        if !explicit_active.is_empty() {
            targets = explicit_active;
        } else if let Some(ex) = ctx
            .repo
            .executor
            .clone()
            .or_else(|| settings.executor.clone())
        {
            targets.push(ex);
        } else {
            return Err(
                                "specify `<EXECUTOR>...` to refresh, or set `executor` / `active_executors` in ml-exp.toml"
                                    .into(),
                            );
        }
    }
    for ex in &targets {
        ml_exp_core::identity::validate_id(ex)?;
    }
    Ok(if targets.is_empty() {
        let mut value = get_path(client, "/api/executors")?;
        let hidden_count =
            ml_exp_client::agent::filter_listing(&mut value, "executors", all, |id| {
                ctx.repo.allows_executor_in_listing(id)
            });
        if ctx.json {
            Output::Json(value)
        } else {
            let mut rendered = presentation::backend_summary(&value);
            if hidden_count > 0 {
                rendered.push_str(&format!(
                    "\n({hidden_count} executor(s) hidden. Use --all to include them.)"
                ));
            }
            Output::Text(rendered)
        }
    } else if targets.len() == 1 {
        let executor = &targets[0];
        let path = format!("/api/backends/{executor}/capacity");
        let value = if refresh {
            post_path(client, &format!("{path}/refresh"), &serde_json::json!({}))?
        } else {
            get_path(client, &path)?
        };
        if ctx.json {
            Output::Json(value)
        } else {
            Output::Text(presentation::backend_summary(&value))
        }
    } else {
        let multi_timeout = req_timeout;
        let results: Vec<serde_json::Value> = std::thread::scope(|scope| {
            let handles: Vec<_> = targets
                .iter()
                .map(|ex| {
                    let ex_name = ex.clone();
                    let cli = client;
                    scope.spawn(move || {
                        let path = format!("/api/backends/{ex_name}/capacity");
                        let res = if refresh {
                            cli.post_timeout(
                                &format!("{path}/refresh"),
                                &serde_json::json!({}),
                                multi_timeout,
                            )
                        } else {
                            cli.get_timeout(&path, multi_timeout)
                        };
                        match res {
                            Ok(v) => v,
                            Err(err) => serde_json::json!({
                                "executor_id": ex_name,
                                "status": "OFFLINE",
                                "diagnostic": format!("TIMEOUT_OR_UNREACHABLE ({err})"),
                            }),
                        }
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(
                        |_| serde_json::json!({"status": "ERROR", "diagnostic": "worker panicked"}),
                    )
                })
                .collect()
        });
        if ctx.json {
            Output::Json(serde_json::json!({"backends": results}))
        } else {
            Output::Text(presentation::backend_multi_table(&results))
        }
    })
}
