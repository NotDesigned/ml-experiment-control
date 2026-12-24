//! Show backend capacity.
use super::*;

fn retryable_refresh_error(err: &ml_exp_client::Error) -> bool {
    matches!(
        err,
        ml_exp_client::Error::Http(failure)
            if failure.status == 503
                && matches!(
                    failure.error_code.as_str(),
                    "API_ERROR" | "SERVICE_UNAVAILABLE" | "GATEWAY_UNAVAILABLE" | ""
                )
    )
}

fn refresh_with_retry<T>(
    mut refresh: impl FnMut() -> Result<T, ml_exp_client::Error>,
    mut sleep: impl FnMut(std::time::Duration),
) -> Result<T, ml_exp_client::Error> {
    for attempt in 0..=2 {
        match refresh() {
            Ok(value) => return Ok(value),
            Err(err) if attempt < 2 && retryable_refresh_error(&err) => {
                sleep(match attempt {
                    0 => std::time::Duration::from_millis(250),
                    _ => std::time::Duration::from_millis(750),
                });
            }
            Err(err) => return Err(err),
        }
    }
    unreachable!("refresh retry loop returns on every attempt")
}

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
            refresh_with_retry(
                || post_path(client, &format!("{path}/refresh"), &serde_json::json!({})),
                std::thread::sleep,
            )?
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
                            refresh_with_retry(
                                || {
                                    cli.post_timeout(
                                        &format!("{path}/refresh"),
                                        &serde_json::json!({}),
                                        multi_timeout,
                                    )
                                },
                                std::thread::sleep,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn unavailable() -> ml_exp_client::Error {
        ml_exp_client::Error::Http(Box::new(
            ml_exp_core::diagnostic::HttpFailure::from_response(
                503,
                Some("API_ERROR"),
                None,
                b"{}",
                "",
                0,
            ),
        ))
    }

    #[test]
    fn capacity_refresh_retries_a_transient_outage_once_then_returns_data() {
        let mut attempts = 0;
        let mut delays = Vec::new();
        let value = refresh_with_retry(
            || {
                attempts += 1;
                if attempts == 1 {
                    Err(unavailable())
                } else {
                    Ok(serde_json::json!({"status":"READY"}))
                }
            },
            |delay| delays.push(delay),
        )
        .unwrap();
        assert_eq!(value["status"], "READY");
        assert_eq!(attempts, 2);
        assert_eq!(delays, [std::time::Duration::from_millis(250)]);
    }

    #[test]
    fn capacity_refresh_preserves_the_last_transient_error_at_the_bound() {
        let mut attempts = 0;
        let mut delays = Vec::new();
        let result = refresh_with_retry(
            || {
                attempts += 1;
                Err::<serde_json::Value, _>(unavailable())
            },
            |delay| delays.push(delay),
        );
        assert!(result.is_err());
        assert_eq!(attempts, 3);
        assert_eq!(delays.len(), 2);
    }

    #[test]
    fn capacity_refresh_does_not_retry_definitive_failures() {
        let mut attempts = 0;
        let result = refresh_with_retry(
            || {
                attempts += 1;
                Err::<serde_json::Value, _>(ml_exp_client::Error::Response)
            },
            |_| panic!("unexpected retry"),
        );
        assert!(result.is_err());
        assert_eq!(attempts, 1);
    }
}
