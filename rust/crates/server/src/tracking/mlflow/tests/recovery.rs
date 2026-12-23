//! Failures, derived batches and settings.
use super::*;

#[test]
fn a_derived_batch_after_the_end_lands_in_the_same_run() {
    use sha2::{Digest, Sha256};
    let mut fixture = Fixture::new();
    let scope = fixture.scope("train");
    fixture.append(&scope, 1..=3);
    fixture.end(&scope, "SUCCEEDED");
    fixture.until_idle(&scope);
    assert_eq!(fixture.state(&scope)["status"], "MLFLOW_FINISHED");
    let text = "{\"name\":\"eval/fid\",\"value\":3.0,\"unit\":\"fid\",\"step\":1}\n\
                {\"name\":\"eval/fid\",\"value\":2.5,\"unit\":\"fid\",\"step\":2}\n";
    let observations =
        ml_exp_core::records::derived_observations(text.as_bytes(), &json!({})).unwrap();
    let sha256 = format!("{:x}", Sha256::digest(text.as_bytes()));
    {
        let guard = fixture.store.guard("demo", "train").unwrap();
        fixture
            .store
            .append_derived(
                &guard,
                &scope,
                &sha256,
                "2026-11-07T00:00:00Z",
                &observations,
            )
            .unwrap();
    }
    assert!(candidate_scopes(&fixture.store).unwrap().contains(&scope));
    assert_eq!(fixture.view(&scope)["mlflow"]["pending"], 2);
    fixture.until_idle(&scope);
    let state = fixture.state(&scope);
    assert_eq!(state["confirmed"], fixture.total(&scope));
    assert_eq!(state["status"], "MLFLOW_FINISHED");
    assert_eq!(fixture.server.runs().len(), 1);
    assert_eq!(fixture.server.runs()[0].status, "FINISHED");
    assert_eq!(fixture.server.calls("runs/update"), 2);
    let fid = fixture.read_back(&scope, "eval/fid");
    assert_eq!(
        fid.into_iter().collect::<BTreeSet<_>>(),
        fixture.expected(&scope, "eval/fid")
    );
    assert_eq!(fixture.read_back(&scope, "loss").len(), 3);
    assert!(!candidate_scopes(&fixture.store).unwrap().contains(&scope));
}

#[test]
fn an_authentication_failure_is_shown_and_clears_once_fixed() {
    let mut fixture = Fixture::new();
    let scope = fixture.scope("train");
    fixture.append(&scope, 1..=2);
    let good = std::mem::replace(
        &mut fixture.runtime,
        fake::runtime(&fixture.server.url, fixture.root.path(), "wrong"),
    );
    let error = fixture.visit(&scope).unwrap_err();
    assert_eq!(error, Error::AuthFailed);
    record_failure(&fixture.store, &scope, error);
    let view = fixture.view(&scope)["mlflow"].clone();
    assert_eq!(view["status"], "MLFLOW_RETRY_PENDING");
    assert_eq!(view["error"], "MLFLOW_AUTH_FAILED");
    assert_eq!(view["pending"], 2);
    assert!(fixture.server.runs().is_empty());
    fixture.runtime = good;
    fixture.until_idle(&scope);
    let view = fixture.view(&scope)["mlflow"].clone();
    assert_eq!(view["status"], "MLFLOW_SYNCED");
    assert!(view.get("error").is_none());
    assert_eq!(view["pending"], 0);
}

#[test]
fn unreachable_failing_and_deleted_destinations_have_their_own_codes() {
    let mut fixture = Fixture::new();
    let scope = fixture.scope("train");
    fixture.append(&scope, 1..=2);
    let up = std::mem::replace(
        &mut fixture.runtime,
        fake::runtime(&fake::closed_url(), fixture.root.path(), PASSWORD),
    );
    assert_eq!(
        fixture.visit(&scope).unwrap_err().code(),
        "MLFLOW_UNREACHABLE"
    );
    fixture.runtime = up;
    fixture.server.with(|data| data.fail_with = Some(503));
    assert_eq!(
        fixture.visit(&scope).unwrap_err().code(),
        "MLFLOW_SERVER_ERROR"
    );
    fixture.server.with(|data| data.fail_with = None);
    fixture.until_idle(&scope);
    // A person deletes the run: it is never recreated, and the scope stops.
    fixture.server.with(|data| {
        for run in data.runs.values_mut() {
            run.lifecycle = "deleted".into();
        }
    });
    fixture.append(&scope, 3..=3);
    assert_eq!(fixture.visit(&scope).unwrap(), Next::Idle);
    let state = fixture.state(&scope);
    assert_eq!(state["status"], "MLFLOW_STOPPED");
    assert_eq!(state["error"], "MLFLOW_RUN_MISSING");
    assert_eq!(state["confirmed"], 2);
    assert!(!candidate_scopes(&fixture.store).unwrap().contains(&scope));
    assert_eq!(fixture.server.calls("runs/create"), 1);
    // A deleted experiment is reported, not recreated.
    let other = fixture.scope("other");
    fixture.append(&other, 1..=1);
    fixture.session = Session::default();
    fixture
        .server
        .with(|data| data.experiments[0].2 = "deleted".into());
    assert_eq!(
        fixture.visit(&other).unwrap_err().code(),
        "MLFLOW_EXPERIMENT_DELETED"
    );
}

#[test]
fn without_an_mlflow_route_there_is_no_mlflow_work() {
    let fixture = Fixture::new();
    let scope = fixture.bind(
        "train",
        &json!({"enabled":false,"reason":"CREDENTIALS_NOT_CONFIGURED"}),
    );
    fixture.append(&scope, 1..=2);
    assert!(candidate_scopes(&fixture.store).unwrap().is_empty());
    assert!(fixture.view(&scope).get("mlflow").is_none());
    let disabled = fixture.bind(
        "off",
        &json!({"enabled":false,"reason":"CREDENTIALS_NOT_CONFIGURED","mlflow":{"enabled":false,"reason":"PROJECT_NOT_SELECTED","experiment":"demo"}}),
    );
    fixture.append(&disabled, 1..=2);
    assert!(candidate_scopes(&fixture.store).unwrap().is_empty());
    assert!(fixture.view(&disabled).get("mlflow").is_none());
    assert_eq!(fixture.server.with(|data| data.calls.len()), 0);

    // No `mlflow` server settings: routes are exactly what they were before.
    let settings = ml_exp_core::tracking::RoutingSettings::default();
    let route = ml_exp_core::tracking::resolve(None, &settings, "demo");
    assert!(route.get("mlflow").is_none());
    let settings = ml_exp_core::tracking::RoutingSettings {
        mlflow: Some(MlflowRouting {
            enabled: true,
            experiment_prefix: "ml-expd/".into(),
            projects: Some(["demo".to_owned()].into()),
        }),
        ..Default::default()
    };
    assert_eq!(
        ml_exp_core::tracking::resolve(None, &settings, "demo")["mlflow"],
        json!({"enabled":true,"reason":null,"experiment":"ml-expd/demo"})
    );
    assert_eq!(
        ml_exp_core::tracking::resolve(None, &settings, "other")["mlflow"]["reason"],
        "PROJECT_NOT_SELECTED"
    );
    assert!(
        ml_exp_core::tracking::resolve_preparation(None, &settings, "demo")
            .get("mlflow")
            .is_none()
    );
    assert_eq!(
        ml_exp_core::tracking::resolve_routes(
            None,
            Some(&ml_exp_core::tracking::MlflowOptions {
                enabled: false,
                experiment: None,
            }),
            &settings,
            "demo",
        )["mlflow"],
        json!({"enabled":false,"reason":"DISABLED_BY_REQUEST","experiment":"ml-expd/demo"})
    );
    assert_eq!(
        ml_exp_core::tracking::resolve_routes(
            None,
            Some(&ml_exp_core::tracking::MlflowOptions {
                enabled: true,
                experiment: Some("override-exp".into()),
            }),
            &settings,
            "demo",
        )["mlflow"],
        json!({"enabled":true,"reason":null,"experiment":"override-exp"})
    );
}

#[test]
fn the_tracking_file_reads_both_destinations_and_stays_backward_compatible() {
    use std::os::unix::fs::PermissionsExt;
    let root = tempfile::tempdir().unwrap();
    let key = root.path().join("wandb.key");
    let write = |name: &str, value: Value| {
        let path = root.path().join(name);
        std::fs::write(&path, value.to_string()).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        path
    };
    let wandb = json!({"schema_version":1,"python":"/usr/bin/python3","api_key_file":key});
    let settings = super::super::super::Settings::load(&write("old.json", wandb.clone())).unwrap();
    assert!(settings.wandb.is_some());
    assert!(settings.mlflow.is_none());

    let mut both = wandb.clone();
    both["mlflow"] = json!({"url":"https://mlflow.example:5000/","username":"admin","password_file":"/etc/ml-exp/mlflow.password","experiment_prefix":"ml-expd/"});
    let path = write("both.json", both);
    let settings = super::super::super::Settings::load(&path).unwrap();
    assert!(settings.wandb.is_some());
    let mlflow = settings.mlflow.unwrap();
    assert_eq!(mlflow.base().unwrap(), "https://mlflow.example:5000");
    assert!(mlflow.enabled);
    // The W&B loader alone still accepts the file.
    assert!(super::super::super::Config::load(&path).is_ok());

    let only = write(
        "only.json",
        json!({"schema_version":1,"mlflow":{"url":"http://127.0.0.1:5000"}}),
    );
    let settings = super::super::super::Settings::load(&only).unwrap();
    assert!(settings.wandb.is_none());
    assert!(settings.mlflow.is_some());

    for bad in [
        json!({"url":"http://mlflow.example:5000","username":"admin","password_file":"/p"}),
        json!({"url":"http://mlflow.example:5000","token_file":"/t"}),
        json!({"url":"https://admin:pw@mlflow.example"}),
        json!({"url":"ftp://mlflow.example"}),
        json!({"url":"https://mlflow.example","username":"admin"}),
        json!({"url":"https://mlflow.example","password_file":"relative"}),
        json!({"url":"https://mlflow.example","token_file":"relative"}),
        json!({"url":"https://mlflow.example","username":"admin","password_file":"/p","token_file":"/t"}),
        json!({"url":"https://mlflow.example","unknown":true}),
        json!({"url":"https://mlflow.example","projects":["../x"]}),
        json!({"url":"https://mlflow.example","timeout_seconds":0}),
    ] {
        assert!(Config::from_value(bad.clone()).is_err(), "{bad}");
    }
    assert!(
        Config::from_value(
            json!({"url":"https://mlflow.example","token_file":"/etc/ml-exp/mlflow.token"})
        )
        .is_ok()
    );
    assert!(
        Config::from_value(
            json!({"url":"https://mlflow.example","projects":["demo"],"enabled":false})
        )
        .is_ok()
    );

    // Verify end-to-end Bearer Token auth against fake MLflow server on loopback.
    let temp = tempfile::tempdir().unwrap();
    let server = fake::Server::start_bearer("mlflow-secret-tok-123");
    let tok_file = temp.path().join("mlflow.token");
    std::fs::write(&tok_file, "mlflow-secret-tok-123\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tok_file, std::fs::Permissions::from_mode(0o600)).unwrap();
    }
    let cfg = Config::from_value(json!({"url": server.url, "token_file": tok_file})).unwrap();
    cfg.check_references().unwrap();
    let rt = Runtime::open(cfg).unwrap();
    let exp_id = rt.client.create_experiment("bearer-test").unwrap();
    assert!(!exp_id.is_empty());
    let wrong_file = temp.path().join("mlflow-wrong.token");
    std::fs::write(&wrong_file, "wrong-token\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&wrong_file, std::fs::Permissions::from_mode(0o600)).unwrap();
    }
    let bad_cfg = Config::from_value(json!({"url": server.url, "token_file": wrong_file})).unwrap();
    let bad_rt = Runtime::open(bad_cfg).unwrap();
    assert!(matches!(
        bad_rt.client.create_experiment("bearer-fail"),
        Err(Error::AuthFailed)
    ));
}

#[test]
fn mapping_keeps_mlflow_limits_and_skips_what_does_not_fit() {
    for key in ["loss", "train/loss", "eval acc", "a-b_c.d", "summary/loss"] {
        assert!(mapping::valid_key(key), "{key}");
    }
    let long = "k".repeat(251);
    for key in [
        "",
        "/a",
        "a/",
        "a//b",
        "./a",
        "a/../b",
        "a@b",
        "a:b",
        long.as_str(),
    ] {
        assert!(!mapping::valid_key(key), "{key}");
    }
    let observation = |name: &str, step: u64| json!({"name":name,"value":step as f64,"unit":"u","status":"VALID","step":step});
    let event = |seq: i64, observations: Vec<Value>| crate::records::EventRow {
        seq,
        event_id: format!("e{seq}"),
        payload: json!({"kind":"metrics","observations":observations}),
    };
    // One event with more points than one batch may hold is split, completed by its last part.
    let wide: Vec<Value> = (0..2500)
        .map(|i| observation(&format!("m{i}"), 1))
        .collect();
    let batch = mapping::next_batch(
        &[event(1, wide), event(2, vec![observation("loss", 1)])],
        0,
        1000,
    );
    assert_eq!(
        batch.chunks.iter().map(Vec::len).collect::<Vec<_>>(),
        [1000, 1000, 500]
    );
    assert_eq!(batch.through, 1);
    // Batches stop before an event that would overflow; repeats inside an event collapse.
    let events: Vec<_> = (1..=1500)
        .map(|seq| event(seq, vec![observation("loss", 1), observation("loss", 1)]))
        .collect();
    let batch = mapping::next_batch(&events, 0, 1000);
    assert_eq!(batch.chunks.len(), 1);
    assert_eq!(batch.chunks[0].len(), 1000);
    assert_eq!(batch.through, 1000);
    assert_eq!(batch.chunks[0][0]["timestamp"], 1001);
    // Invalid names, failed values and lifecycle events are not points.
    let mixed = vec![
        event(
            1,
            vec![
                observation("bad@name", 1),
                json!({"name":"x","value":null,"status":"FAILED"}),
            ],
        ),
        crate::records::EventRow {
            seq: 2,
            event_id: "life".into(),
            payload: json!({"kind":"lifecycle","data":{"phase":"TRAINING"}}),
        },
    ];
    let batch = mapping::next_batch(&mixed, 0, 0);
    assert!(batch.chunks.is_empty());
    assert_eq!(batch.through, 2);
    assert_eq!(batch.skipped.count, 1);
    assert!(batch.skipped.names.contains("bad@name"));
    let (mut params, skipped) = mapping::params(
        &json!({"ml_expd":{"parameters":{"lr":0.1,"list":[1,2],"long":"x".repeat(6001)}}}),
    );
    params.sort();
    assert_eq!(
        params,
        [
            ("list".to_owned(), "[1,2]".to_owned()),
            ("lr".to_owned(), "0.1".to_owned())
        ]
    );
    assert_eq!(skipped, ["long"]);
}

#[test]
fn sdk_config_arriving_after_run_creation_is_published_once() {
    let mut fixture = Fixture::new();
    let scope = fixture.scope("sdk");
    fixture.append(&scope, 1..=1);
    fixture.until_idle(&scope);
    fixture.events(
        &scope,
        vec![Event {
            event_id: "sdk".into(),
            payload: json!({"kind":"sdk_config","config":{"lr":0.2,"opt":{"name":"sgd"}}}),
        }],
    );
    fixture.until_idle(&scope);
    let runs = fixture.server.runs();
    assert_eq!(runs[0].params["sdk.lr"], "0.2");
    assert_eq!(runs[0].params["sdk.opt.name"], "sgd");
    assert_eq!(runs[0].params["lr"], "0.001");
}
