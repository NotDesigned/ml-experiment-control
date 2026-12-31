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

use ml_exp_client::repo_config::RepoConfig;

fn refresh_targets(
    repo: &RepoConfig,
    default_executor: Option<&str>,
    all: bool,
    catalogue: impl FnOnce() -> Result<serde_json::Value, ml_exp_client::Error>,
) -> Result<Vec<String>, ml_exp_client::Error> {
    let allowed = |id: &str| all || repo.allows_executor_in_listing(id);
    if repo.active_executors.is_empty() {
        return Ok(default_executor
            .filter(|id| allowed(id))
            .map(str::to_owned)
            .into_iter()
            .collect());
    }

    let use_catalogue = repo.active_executors.iter().any(|p| p.contains(['*', '?']));
    let mut candidates = Vec::new();
    if use_catalogue {
        let mut value = catalogue()?;
        ml_exp_client::agent::filter_listing(&mut value, "executors", all, allowed);
        let rows = value["executors"]
            .as_array()
            .ok_or(ml_exp_client::Error::Response)?;
        for row in rows {
            let id = row["executor_id"]
                .as_str()
                .ok_or(ml_exp_client::Error::Response)?;
            candidates.push(id.to_owned());
        }
    }

    let mut targets = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut add = |id: &str| {
        if seen.insert(id.to_owned()) {
            targets.push(id.to_owned());
        }
    };
    for pattern in &repo.active_executors {
        // In mixed lists, literals must pass the same catalogue checks as globs.
        if use_catalogue {
            for id in &candidates {
                if presentation::glob_match(pattern, id) {
                    add(id);
                }
            }
        } else if allowed(pattern) {
            add(pattern);
        }
    }
    Ok(targets)
}

pub(crate) fn handle(ctx: &Context<'_>, command: BackendArgs) -> CommandResult {
    let seconds = command
        .timeout
        .or(ctx.repo.backend_timeout_seconds)
        .unwrap_or(if command.refresh { 30 } else { 5 });
    let timeout = std::time::Duration::from_secs(seconds);
    let client = ctx.client;
    client.health()?;
    query_backends(
        ctx.repo,
        ctx.default_executor,
        ctx.json,
        command,
        |path| client.get_timeout(path, timeout),
        |path, body| client.post_timeout(path, body, timeout),
    )
}

fn query_backends(
    repo: &RepoConfig,
    default_executor: Option<&str>,
    json: bool,
    command: BackendArgs,
    get: impl Fn(&str) -> Result<serde_json::Value, ml_exp_client::Error> + Sync,
    post: impl Fn(&str, &serde_json::Value) -> Result<serde_json::Value, ml_exp_client::Error> + Sync,
) -> CommandResult {
    let BackendArgs {
        executors,
        refresh,
        all,
        ..
    } = command;
    let mut targets = executors;
    if targets.is_empty() && refresh {
        targets = refresh_targets(repo, default_executor, all, || get("/api/executors"))?;
        if targets.is_empty() {
            return Err("no executor selected for refresh; specify an executor or check executor, active_executors and ignore_executors".into());
        }
    }
    for ex in &targets {
        ml_exp_core::identity::validate_id(ex)?;
    }
    let capacity = |executor: &str| {
        let path = format!("/api/backends/{executor}/capacity");
        if refresh {
            refresh_with_retry(
                || post(&format!("{path}/refresh"), &serde_json::json!({})),
                std::thread::sleep,
            )
        } else {
            get(&path)
        }
    };
    Ok(if targets.is_empty() {
        let mut value = get("/api/executors")?;
        let hidden_count =
            ml_exp_client::agent::filter_listing(&mut value, "executors", all, |id| {
                repo.allows_executor_in_listing(id)
            });
        if json {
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
        let value = capacity(&targets[0])?;
        if json {
            Output::Json(value)
        } else {
            Output::Text(presentation::backend_summary(&value))
        }
    } else {
        // A wildcard can select an entire catalogue. Bound concurrent probes.
        let query_batch = |batch: &[String]| {
            std::thread::scope(|scope| {
                let capacity = &capacity;
                let handles: Vec<_> = batch
                    .iter()
                    .map(|ex| {
                        scope.spawn(move || match capacity(ex) {
                            Ok(value) => value,
                            Err(err) => serde_json::json!({
                                "executor_id": ex,
                                "status": "OFFLINE",
                                "diagnostic": format!("TIMEOUT_OR_UNREACHABLE ({err})"),
                            }),
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| {
                        handle.join().unwrap_or_else(|_| {
                            serde_json::json!({"status": "ERROR", "diagnostic": "worker panicked"})
                        })
                    })
                    .collect::<Vec<_>>()
            })
        };
        let results: Vec<_> = targets.chunks(8).flat_map(query_batch).collect();
        if json {
            Output::Json(serde_json::json!({"backends": results}))
        } else {
            Output::Text(presentation::backend_multi_table(&results))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wildcard_refresh_selects_registered_ids_instead_of_a_stale_default() {
        let repo = RepoConfig {
            active_executors: vec!["pool-*".into()],
            ignore_executors: vec!["pool-b".into()],
            ..Default::default()
        };
        let catalogue = || {
            Ok(serde_json::json!({"executors": [
                {"executor_id":"pool-a"},
                {"executor_id":"pool-b"},
                {"executor_id":"pool-c","hidden_by_default":true},
                {"executor_id":"other"}
            ]}))
        };
        let targets = refresh_targets(&repo, Some("retired"), false, catalogue).unwrap();
        assert_eq!(targets, ["pool-a"]);
        let all = refresh_targets(&repo, Some("retired"), true, catalogue).unwrap();
        assert_eq!(all, ["pool-a", "pool-b", "pool-c"]);
        assert!(
            refresh_targets(&repo, Some("retired"), false, || {
                Ok(serde_json::json!({"executors":[{"executor_id":"other"}]}))
            })
            .unwrap()
            .is_empty()
        );
        assert!(
            refresh_targets(&repo, Some("retired"), false, || {
                Err(ml_exp_client::Error::Response)
            })
            .is_err()
        );
    }

    #[test]
    fn mixed_refresh_keeps_literal_order_and_probes_each_match_once() {
        let repo = RepoConfig {
            active_executors: vec!["pool-b".into(), "pool-?".into(), "pool-*".into()],
            ..Default::default()
        };
        let targets = refresh_targets(&repo, None, false, || {
            Ok(serde_json::json!({"executors":[
                {"executor_id":"pool-a"}, {"executor_id":"pool-b"}
            ]}))
        })
        .unwrap();
        assert_eq!(targets, ["pool-b", "pool-a"]);
    }

    #[test]
    fn default_refresh_respects_ignore_without_fetching_a_catalogue() {
        let repo = RepoConfig {
            ignore_executors: vec!["retired".into()],
            ..Default::default()
        };
        let select =
            |id| refresh_targets(&repo, Some(id), false, || panic!("unexpected lookup")).unwrap();
        assert!(select("retired").is_empty());
        assert_eq!(select("current"), ["current"]);
    }

    fn missing_backend() -> ml_exp_client::Error {
        ml_exp_client::Error::Http(Box::new(
            ml_exp_core::diagnostic::HttpFailure::from_response(
                404,
                Some("BACKEND_NOT_FOUND"),
                None,
                b"{}",
                "",
                0,
            ),
        ))
    }

    #[test]
    fn mixed_refresh_posts_only_to_registered_matches() {
        use serde_json::json;
        let repo = RepoConfig {
            active_executors: vec!["retired".into(), "pool-b".into(), "pool-*".into()],
            ..Default::default()
        };
        for all in [false, true] {
            let requests = std::sync::Mutex::new(Vec::new());
            let result = query_backends(
                &repo,
                Some("retired"),
                true,
                BackendArgs {
                    executors: vec![],
                    refresh: true,
                    all,
                    timeout: None,
                },
                |path| {
                    requests.lock().unwrap().push(format!("GET {path}"));
                    Ok(json!({"executors": [
                        {"executor_id":"pool-a"}, {"executor_id":"pool-b"},
                        {"executor_id":"retired-next"}
                    ]}))
                },
                |path, body| {
                    requests.lock().unwrap().push(format!("POST {path} {body}"));
                    match path {
                        "/api/backends/pool-a/capacity/refresh" => {
                            Ok(json!({"executor_id":"pool-a"}))
                        }
                        "/api/backends/pool-b/capacity/refresh" => {
                            Ok(json!({"executor_id":"pool-b"}))
                        }
                        _ => Err(missing_backend()),
                    }
                },
            )
            .unwrap();
            let mut requests = requests.into_inner().unwrap();
            assert_eq!(
                requests.first().map(String::as_str),
                Some("GET /api/executors")
            );
            requests[1..].sort();
            assert_eq!(
                requests,
                [
                    "GET /api/executors",
                    "POST /api/backends/pool-a/capacity/refresh {}",
                    "POST /api/backends/pool-b/capacity/refresh {}",
                ]
            );
            let Output::Json(value) = result else {
                panic!("expected JSON")
            };
            assert_eq!(
                value["backends"],
                json!([
                    {"executor_id":"pool-b"}, {"executor_id":"pool-a"}
                ])
            );
        }
    }

    #[test]
    fn explicit_unknown_refresh_preserves_server_error() {
        let repo = RepoConfig {
            active_executors: vec!["pool-*".into()],
            ..Default::default()
        };
        let result = query_backends(
            &repo,
            None,
            true,
            BackendArgs {
                executors: vec!["retired".into()],
                refresh: true,
                timeout: None,
                all: false,
            },
            |_| panic!("unexpected catalogue request"),
            |path, _| {
                assert_eq!(path, "/api/backends/retired/capacity/refresh");
                Err(missing_backend())
            },
        );
        let Err(err) = result else {
            panic!("expected HTTP failure")
        };
        assert!(matches!(
            err.downcast_ref::<ml_exp_client::Error>(),
            Some(ml_exp_client::Error::Http(failure))
                if failure.status == 404 && failure.error_code == "BACKEND_NOT_FOUND"
        ));
    }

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
