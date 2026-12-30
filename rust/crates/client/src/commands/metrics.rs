//! Compare metrics by step.
use super::*;

fn target<'a>(
    raw: &'a str,
    explicit: Option<&'a str>,
    configured: Option<&str>,
    remembered: impl FnOnce(&str) -> Result<Option<String>, ml_exp_client::Error>,
    latest: impl FnOnce() -> Option<String>,
) -> Result<(String, &'a str), ml_exp_client::Error> {
    let (inline, run) = ml_exp_client::submit::split_project_run(explicit, raw)?;
    let project = match inline.or(configured) {
        Some(project) => project.to_owned(),
        None => remembered(run)?.or_else(latest).ok_or(ml_exp_client::Error::Observation(
            "pass --project, set `project` in ml-exp.toml, or save one with `ml-exp config set --project P`",
        ))?,
    };
    Ok((project, run))
}

fn selection<'a>(project: &'a str, run: &'a str) -> observation::Selection<'a> {
    observation::Selection {
        project: Some(project),
        run: Some(run),
        attempt: None,
    }
}

pub(crate) fn handle(ctx: &Context<'_>, command: MetricsArgs) -> CommandResult {
    let Context {
        client,
        config,
        settings,
        ..
    } = *ctx;
    let MetricsArgs {
        runs_pos,
        runs_flag,
        project,
        keys,
        steps,
        rows,
        max_points,
    } = command;

    let repo_cfg = ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
        .unwrap_or_default();
    let default_proj = project
        .as_deref()
        .or(repo_cfg.project.as_deref())
        .or(settings.project.as_deref());
    let state_dir = submissions_directory(config);
    let mut raw_runs = runs_pos;
    raw_runs.extend(runs_flag);
    raw_runs.retain(|s| !s.trim().is_empty());
    if raw_runs.is_empty() {
        return Err("specify which Run(s) to compare: `ml-exp metrics <RUN>[,<RUN2>...]`".into());
    }
    let wanted_keys = if keys.is_empty() {
        repo_cfg.metrics
    } else {
        keys
    };
    let key_mult = (wanted_keys.len().clamp(1, 8)) as i64;
    let scaled_points = max_points.saturating_mul(key_mult).min(50_000);
    let effective_max_points = if steps.is_empty() {
        scaled_points
    } else {
        scaled_points.max(20_000)
    };
    client.health()?;
    let mut fetched = Vec::with_capacity(raw_runs.len());
    for raw in &raw_runs {
        let (proj, r_name) = target(
            raw,
            project.as_deref(),
            default_proj,
            |run| ml_exp_client::submit::remembered_project(&state_dir, run),
            || {
                ml_exp_client::submit::latest(&state_dir)
                    .ok()
                    .map(|l| l.project)
            },
        )?;
        let payload = read::observe(
            client,
            None,
            selection(&proj, r_name),
            read::View::Metrics {
                max_points: effective_max_points,
                names: (!wanted_keys.is_empty()).then(|| wanted_keys.clone()),
            },
        )?;
        fetched.push((proj, r_name, payload));
    }
    Ok(compare_output(
        fetched,
        &wanted_keys,
        &steps,
        rows,
        ctx.json,
    ))
}

fn compare_output(
    results: Vec<(String, &str, serde_json::Value)>,
    wanted_keys: &[String],
    steps: &[i64],
    rows: usize,
    json: bool,
) -> Output {
    use std::collections::{BTreeMap, BTreeSet};

    let mut projects = BTreeMap::new();
    let mut ambiguous = BTreeSet::new();
    for (project, run, _) in &results {
        if projects
            .insert(*run, project)
            .is_some_and(|previous| previous != project)
        {
            ambiguous.insert(*run);
        }
    }
    let mut fetched: Vec<_> = results
        .into_iter()
        .map(|(project, run, payload)| {
            let label = if ambiguous.contains(run) {
                format!("{project}/{run}")
            } else {
                run.to_owned()
            };
            (label, payload)
        })
        .collect();

    if json {
        if !steps.is_empty() {
            Output::Json(presentation::metrics_compare_at_steps_json(
                &fetched,
                wanted_keys,
                steps,
            ))
        } else if fetched.len() == 1 {
            Output::Json(fetched.remove(0).1)
        } else {
            let map: serde_json::Map<String, serde_json::Value> = fetched.into_iter().collect();
            Output::Json(serde_json::Value::Object(map))
        }
    } else {
        Output::Text(presentation::metrics_compare_at_steps(
            &fetched,
            wanted_keys,
            steps,
            rows,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_exp_client::Error;
    use serde_json::json;

    fn compare_read(raw: &str) -> (String, &str, read::Read) {
        let (project, run) = target(
            raw,
            None,
            None,
            |name| Ok((name == "baseline").then(|| "alpha".to_owned())),
            || Some("beta".into()),
        )
        .unwrap();
        let view = read::View::Metrics {
            max_points: 10,
            names: Some(vec!["loss".into()]),
        };
        let read::Step::Read(request) =
            read::begin("", None, selection(&project, run), view).unwrap()
        else {
            panic!("expected an Attempt listing");
        };
        (project, run, request)
    }

    fn sample(raw: &str, step: i64, loss: f64) -> (String, &str, serde_json::Value) {
        let (project, run, listing) = compare_read(raw);
        let read::Step::Read(metrics) = listing.accept(Ok(json!({
            "project": project, "run_id": run, "current_attempt_id": "attempt-001",
            "attempts": [{"attempt_id": "attempt-001", "identity": format!("{run}::attempt-001")}]
        }))).unwrap() else {
            panic!("expected metrics request");
        };
        let read::Step::Complete(payload) = metrics
            .accept(Ok(json!({
                "project": project, "run_id": run, "attempt_id": "attempt-001",
                "records": [{"step": step, "name": "loss", "value": loss}]
            })))
            .unwrap()
        else {
            panic!("expected metrics payload");
        };
        (project, run, payload)
    }

    #[test]
    fn compare_qualifies_only_names_shared_across_projects() {
        let results = vec![
            sample("baseline", 1, 0.5),
            sample("beta/baseline", 2, 0.25),
            sample("beta/control", 1, 0.75),
        ];
        let keys = ["loss".to_owned()];
        let Output::Json(raw) = compare_output(results.clone(), &keys, &[], 10, true) else {
            panic!("expected raw JSON");
        };
        assert_eq!(
            raw,
            json!({
                "alpha/baseline": results[0].2,
                "beta/baseline": results[1].2,
                "control": results[2].2
            })
        );
        let Output::Json(matrix) = compare_output(results.clone(), &keys, &[2], 10, true) else {
            panic!("expected step JSON");
        };
        assert_eq!(
            matrix["runs"],
            json!(["alpha/baseline", "beta/baseline", "control"])
        );
        assert_eq!(
            matrix["rows"][0]["values"],
            json!({
                "alpha/baseline": {"loss": 0.5},
                "beta/baseline": {"loss": 0.25},
                "control": {"loss": 0.75}
            })
        );
        assert_eq!(
            matrix["rows"][0]["observed_steps"],
            json!({
                "alpha/baseline": {"loss": 1},
                "beta/baseline": {"loss": 2},
                "control": {"loss": 1}
            })
        );
        for steps in [&[][..], &[2][..]] {
            let Output::Text(table) = compare_output(results.clone(), &keys, steps, 10, false)
            else {
                panic!("expected text");
            };
            let header = table.lines().find(|line| line.contains("STEP")).unwrap();
            let columns: Vec<_> = header.split_whitespace().filter(|s| *s != "|").collect();
            assert_eq!(
                columns,
                ["STEP", "alpha/baseline", "beta/baseline", "control"]
            );
        }
    }

    #[test]
    fn unique_names_keep_the_original_json_shape() {
        let baseline = sample("baseline", 1, 0.5);
        let control = sample("beta/control", 1, 0.25);
        let Output::Json(single) = compare_output(vec![baseline.clone()], &[], &[], 10, true)
        else {
            panic!("expected one payload");
        };
        assert_eq!(single, baseline.2);
        let expected = json!({"baseline": baseline.2, "control": control.2});
        let Output::Json(multiple) = compare_output(vec![baseline, control], &[], &[], 10, true)
        else {
            panic!("expected a Run map");
        };
        assert_eq!(multiple, expected);
    }

    #[test]
    fn long_project_names_stay_distinct_in_text() {
        let results = vec![
            sample(
                "shared-project-with-a-long-common-prefix-alpha/base",
                1,
                0.5,
            ),
            sample(
                "shared-project-with-a-long-common-prefix-beta/base",
                1,
                0.25,
            ),
        ];
        for keys in [vec!["loss".into()], vec!["loss".into(), "score".into()]] {
            let Output::Text(table) = compare_output(results.clone(), &keys, &[], 10, false) else {
                panic!("expected text");
            };
            assert!(table.contains("shared-project-with-a-long-common-prefix-alpha/base"));
            assert!(table.contains("shared-project-with-a-long-common-prefix-beta/base"));
        }
    }

    #[test]
    fn mixed_projects_shorten_only_bare_run_headers() {
        let prefix = "synthetic-training-series-with-long-prefix-";
        let qualified = format!("{prefix}alpha/base");
        let first = format!("{prefix}first");
        let second = format!("{prefix}second");
        let mut results = vec![
            sample(&qualified, 1, 0.5),
            sample(&first, 1, 0.4),
            sample("beta/base", 1, 0.3),
            sample(&second, 1, 0.2),
        ];
        for (_, _, payload) in &mut results {
            payload["records"]
                .as_array_mut()
                .unwrap()
                .push(json!({"step": 1, "name": "score", "value": 0.8}));
        }
        for keys in [vec!["loss".into()], vec!["loss".into(), "score".into()]] {
            for steps in [&[][..], &[1][..]] {
                let Output::Text(table) = compare_output(results.clone(), &keys, steps, 10, false)
                else {
                    panic!("expected text");
                };
                assert!(
                    table.contains(&format!("Runs prefix: {prefix}*")),
                    "{table}"
                );
                let header = table.lines().find(|line| line.contains("STEP")).unwrap();
                let columns: Vec<_> = header.split_whitespace().filter(|s| *s != "|").collect();
                let mut expected = vec!["STEP".to_owned()];
                for label in [qualified.as_str(), "first", "beta/base", "second"] {
                    if keys.len() == 1 {
                        expected.push(label.to_owned());
                    } else {
                        expected.extend([format!("{label}:loss"), format!("{label}:score")]);
                    }
                }
                assert_eq!(columns, expected, "{table}");
            }
        }
    }

    #[test]
    fn earlier_run_reads_its_own_current_attempt_after_another_project_submits() {
        let (_, _, listing) = compare_read("baseline");
        assert_eq!(listing.path(), "/api/runs/alpha/baseline/attempts");
        let read::Step::Read(metrics) = listing
            .accept(Ok(json!({
                "project":"alpha", "run_id":"baseline", "current_attempt_id":"attempt-002",
                "attempts":[{"attempt_id":"attempt-002","identity":"baseline::attempt-002"}]
            })))
            .unwrap()
        else {
            panic!("expected exact metrics");
        };
        assert_eq!(
            metrics.path(),
            "/api/attempts/alpha/baseline%3A%3Aattempt-002/metrics?max_points=10&name=loss"
        );
        let payload = json!({
            "project":"alpha","run_id":"baseline","attempt_id":"attempt-002",
            "metrics":[{"step":1,"name":"loss","value":0.5}]
        });
        assert!(
            matches!(metrics.accept(Ok(payload.clone())), Ok(read::Step::Complete(value)) if value == payload)
        );
    }

    #[test]
    fn missing_run_keeps_the_original_failure() {
        let (_, _, listing) = compare_read("absent");
        assert_eq!(listing.path(), "/api/runs/beta/absent/attempts");
        let failure = ml_exp_core::diagnostic::HttpFailure::from_response(
            404,
            Some("EXPERIMENT_NOT_FOUND"),
            None,
            b"",
            "",
            0,
        );
        assert!(matches!(
            listing.accept(Err(Error::Http(Box::new(failure)))),
            Err(Error::Http(e)) if e.status == 404 && e.error_code == "EXPERIMENT_NOT_FOUND"
        ));
    }

    #[test]
    fn supplied_projects_take_precedence_over_local_records() {
        for (raw, explicit, expected) in [
            ("alpha/baseline", None, "alpha"),
            ("baseline", Some("beta"), "beta"),
            ("baseline", None, "configured"),
        ] {
            let (project, _) =
                target(raw, explicit, Some("configured"), |_| panic!(), || panic!()).unwrap();
            assert_eq!(project, expected);
        }
        assert!(
            target(
                "alpha/baseline",
                Some("beta"),
                None,
                |_| panic!(),
                || panic!()
            )
            .is_err()
        );
    }
}
