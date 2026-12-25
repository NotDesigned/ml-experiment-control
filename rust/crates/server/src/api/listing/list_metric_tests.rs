use super::{MetricRead, list_metrics};
use axum::response::IntoResponse;
use serde_json::json;

fn synthetic_list_api(root: &std::path::Path) -> super::Api {
    synthetic_list_with_slurm_state(root, None)
}

fn synthetic_list_with_slurm_state(
    root: &std::path::Path,
    native_state: Option<&str>,
) -> super::Api {
    use std::{fs, os::unix::fs::PermissionsExt};
    let mkdir = |path: &std::path::Path| {
        fs::create_dir(path).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
    };
    let write = |path: std::path::PathBuf, value: &serde_json::Value| {
        fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o600)).unwrap();
    };
    let registry = root.join("list-registry");
    crate::read_config::initialize(&registry).unwrap();
    let project = root.join("demo");
    mkdir(&project);
    let runs = project.join("runs");
    mkdir(&runs);
    write(
        project.join("project.json"),
        &json!({
            "schema_version":1,"project":"demo","title":"Synthetic list"
        }),
    );
    let mut bindings = Vec::new();
    for id in ["alpha", "beta", "gamma"] {
        let run = runs.join(id);
        mkdir(&run);
        mkdir(&run.join("attempts"));
        let attempt = run.join("attempts").join("attempt-001");
        mkdir(&attempt);
        let mut manifest = json!({
            "schema_version":1,"project":"demo","run_id":id,
            "source_id":"source.fixture","image_id":"sha256:fixture",
            "config_path":"config.json","seed":42,"campaign":"fixture",
            "created_at":"2026-10-27T00:00:00Z",
            "evaluation":{"protocol_id":"synthetic-protocol-v1"},
            "parameters":{"lr":0.001},"resources":{"gpus":1},
            "container":{"runtime_id":"runtime.fixture"},"backend":{"kind":"slurm"},"inputs":[]
        });
        if native_state.is_some() {
            manifest["native_creation"] = json!({"format":"native-run-creation.v1"});
        }
        write(run.join("manifest.json"), &manifest);
        manifest["attempt_id"] = json!("attempt-001");
        write(attempt.join("attempt.json"), &manifest);
        let status = json!({"project":"demo","run_id":id,"attempt_id":"attempt-001",
                "state":native_state.unwrap_or("RUNNING"),"updated_at":"2026-10-27T00:03:00Z"});
        write(run.join("status.json"), &status);
        write(attempt.join("status.json"), &status);
        bindings.push(json!({"run_id":id,"root_index":0,"relative_components":[id]}));
    }
    let settings = crate::read_config::Settings::from_json(
        &serde_json::to_vec(&json!({"schema_version":1,"registry_root":registry,
                "projects":[{"project":"demo","project_file":project.join("project.json"),
                    "run_roots":[runs],"runs":bindings}]}))
        .unwrap(),
    )
    .unwrap();
    super::Api::open(settings).unwrap()
}

#[test]
fn live_metrics_do_not_turn_slurm_wait_time_into_runtime() {
    let query = super::project_runs_query(Some("limit=3")).unwrap();
    for state in ["QUEUED", "STARTING"] {
        let temp = tempfile::tempdir().unwrap();
        let api = synthetic_list_with_slurm_state(temp.path(), Some(state));
        let page = api
            .project_runs_with_reader("demo", &query, 1_793_059_440.0, |snapshot, attempt, _| {
                assert_eq!(attempt, Some("attempt-001"));
                match snapshot.run_id.as_str() {
                    "alpha" => Some(vec![json!({"step":7})]),
                    "beta" => Some(vec![json!({"name":"loss","value":1})]),
                    _ => None,
                }
            })
            .unwrap();
        let rows = page["runs"].as_array().unwrap();
        assert_eq!(rows.len(), 3);
        for row in rows {
            if row["run_id"] == "gamma" {
                assert_eq!(row["state"], state);
                assert!(row["elapsed_seconds"].as_u64().is_some_and(|s| s > 0));
            } else {
                assert_eq!(row["state"], "RUNNING");
                assert_eq!(row["queue_reason"], "Running (metrics live)");
                assert_eq!(row.get("elapsed_seconds"), Some(&serde_json::Value::Null));
            }
        }
    }
}

/// `ps` and `ls -A` show a page of each Project, and say what all its Runs use. Only a Run
/// that has not ended uses GPUs.
#[test]
fn totals_and_gpu_use_count_the_runs_beyond_the_page() {
    for (state, active) in [(None, 3), (Some("SUCCEEDED"), 0)] {
        let temp = tempfile::tempdir().unwrap();
        let api = synthetic_list_with_slurm_state(temp.path(), state);
        for (raw, total) in [("limit=1", active), ("limit=1&state=all", 3)] {
            let query = super::active_runs_query(Some(raw)).unwrap();
            let view = api.active_runs(&query, 1_793_059_440.0).unwrap();
            assert_eq!(
                view["runs"].as_array().unwrap().len(),
                total.min(1),
                "{raw}"
            );
            assert_eq!(view["total_matched"], total, "{raw}");
            assert_eq!(view["summary"]["total_runs"], total, "{raw}");
            assert_eq!(view["summary"]["total_gpus"], active, "{raw}");
        }
    }
}

#[tokio::test]
async fn active_project_list_avoids_duplicate_read_timeout_but_keeps_deadline() {
    use crate::http_effect::{OnTimeout, execute_timeout, tests::state};
    use serde_json::Value;
    use std::{
        sync::{Arc, mpsc},
        time::Duration,
    };

    let (temp, mut app) = state();
    Arc::get_mut(&mut app).unwrap().api = Some(Arc::new(synthetic_list_api(temp.path())));
    let slots = app.effect_slots.available_permits();
    let deadline = Duration::from_secs(1);
    let mut expected = None;
    for (legacy, cost_ms, times_out) in [(true, 200, true), (false, 200, false), (false, 400, true)]
    {
        let (release, gate) = mpsc::channel();
        let (done, result) = mpsc::channel();
        let response =
            execute_timeout(app.clone(), OnTimeout::NoEffect, deadline, move |api, _| {
                let query = super::project_runs_query(Some("limit=3&state=running"))?;
                let mut elapsed = Duration::ZERO;
                let mut blocked = false;
                // Charge virtual I/O time. Only the first read beyond the budget
                // blocks, until the real HTTP timeout releases the test driver.
                let mut slow_read = |mode: MetricRead, step: usize| {
                    elapsed += Duration::from_millis(cost_ms);
                    if elapsed > deadline && !blocked {
                        blocked = true;
                        gate.recv_timeout(Duration::from_secs(5)).unwrap();
                    }
                    let latest = json!({"name":"loss","value":1,"step":step});
                    match mode {
                        MetricRead::Latest => vec![latest],
                        MetricRead::Recent => vec![json!({"name":"tps","value":12}), latest],
                        MetricRead::Selected(_) => panic!("unexpected column read"),
                        MetricRead::History => panic!("unexpected history read"),
                    }
                };
                let page = api.project_runs_with_reader(
                    "demo",
                    &query,
                    1_793_059_440.0,
                    |snapshot, attempt, mode| {
                        assert_eq!(snapshot.project, "demo");
                        assert_eq!(attempt, Some("attempt-001"));
                        let step = match snapshot.run_id.as_str() {
                            "alpha" => 1,
                            "beta" => 2,
                            "gamma" => 3,
                            _ => panic!("unexpected run"),
                        };
                        if legacy && matches!(mode, MetricRead::Recent) {
                            // The old active row fetched Latest before Recent.
                            let latest = slow_read(MetricRead::Latest, step);
                            let recent = slow_read(mode, step);
                            assert_eq!(latest.last(), recent.last());
                            return Some(recent);
                        }
                        Some(slow_read(mode, step))
                    },
                )?;
                done.send((page.clone(), elapsed, blocked)).unwrap();
                Ok(page)
            })
            .await
            .into_response();
        let status = response.status().as_u16();
        let body: Value = serde_json::from_slice(
            &axum::body::to_bytes(response.into_body(), 64 * 1024)
                .await
                .unwrap(),
        )
        .unwrap();
        if times_out {
            assert_eq!(status, 504);
            assert_eq!(body["code"], "READ_TIMEOUT");
            assert_eq!(app.effect_slots.available_permits(), slots - 1);
            release.send(()).unwrap();
        } else {
            assert_eq!(status, 200);
            assert_eq!(body["total_matched"], 3);
            let rows = body["runs"].as_array().unwrap();
            assert_eq!(rows.len(), 3);
            for (id, step) in [("alpha", 1), ("beta", 2), ("gamma", 3)] {
                let row = rows.iter().find(|row| row["run_id"] == id).unwrap();
                assert_eq!(row["attempt_id"], "attempt-001");
                assert_eq!(row["state"], "RUNNING");
                assert_eq!(row["step"], step);
                assert_eq!(row["latest_metric"], json!({"name":"loss","value":1}));
                assert_eq!(row["tok_per_sec"], 12.0);
            }
        }
        let (page, elapsed, blocked) = result.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(blocked, times_out);
        assert_eq!(
            elapsed,
            Duration::from_millis(if legacy { 6 } else { 3 } * cost_ms)
        );
        if !times_out {
            assert_eq!(body, page);
        }
        assert_eq!(expected.get_or_insert_with(|| page.clone()), &page);
        let permits = tokio::time::timeout(deadline, app.effect_slots.acquire_many(slots as u32))
            .await
            .unwrap()
            .unwrap();
        drop(permits);
    }
}

#[test]
fn active_list_reuses_one_recent_read_per_row_in_arrival_order() {
    let mut reads = 0;
    let (latest, records) = list_metrics(true, &[], |mode| {
        assert!(matches!(mode, MetricRead::Recent));
        reads += 1;
        Some(vec![
            json!({"name":"tps","step":90,"value":12}),
            json!({"name":"loss","step":2,"value":1}),
        ])
    });
    assert_eq!(reads, 1);
    assert_eq!(latest["step"], 2);
    let records = records.unwrap();
    assert_eq!(records[0]["name"], "tps");
    assert_eq!(records[1], latest);
}

#[test]
fn late_eval_uses_training_progress_even_beyond_the_recent_window() {
    let training = json!({"name":"train/loss","step":100,"status":"VALID"});
    let evaluation = json!({"name":"eval/score","step":50,"status":"VALID"});
    for active in [true, false] {
        for explicit in [true, false] {
            let names = if explicit {
                vec!["eval/score".into()]
            } else {
                vec![]
            };
            let (latest, _) = list_metrics(active, &names, |mode| match mode {
                MetricRead::Recent | MetricRead::Selected(_) => Some(vec![evaluation.clone()]),
                MetricRead::History => panic!("unexpected full history read"),
                MetricRead::Latest => Some(vec![training.clone()]),
            });
            assert_eq!(latest, training);
        }
    }
}
#[test]
fn missing_window_preserves_latest_and_history_never_supplies_live_state() {
    for window in [None, Some(vec![])] {
        let (latest, records) = list_metrics(true, &[], |mode| match mode {
            MetricRead::Recent => window.clone(),
            MetricRead::Latest => Some(vec![json!({"step":7})]),
            MetricRead::History | MetricRead::Selected(_) => panic!("unexpected history read"),
        });
        assert_eq!(latest["step"], 7);
        assert_eq!(records, window);
    }
    for active in [true, false] {
        let (latest, records) = list_metrics(active, &["loss".into()], |mode| match mode {
            MetricRead::Selected(_) => Some(vec![json!({"step":99})]),
            MetricRead::History => panic!("unexpected full history read"),
            MetricRead::Latest => Some(vec![json!({"step":7})]),
            MetricRead::Recent => panic!("unexpected recent read"),
        });
        assert_eq!(latest["step"], 7);
        assert_eq!(records.unwrap()[0]["step"], 99);
    }
    let (_, records) = list_metrics(false, &[], |mode| {
        assert!(matches!(mode, MetricRead::Latest));
        None
    });
    assert!(records.is_none());
}
