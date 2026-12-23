//! Native clients, damaged files and foreign journals.
use super::*;

#[test]
fn native_clients_pin_exact_attempt_and_keep_scientific_metric_dimensions() {
    let fixture = Fixture::new();
    fixture.journal_matching();
    let server = fixture.server();
    let client = server.client();
    let health = client.health().unwrap();
    assert_eq!(health["workspace_id"], fixture.workspace);
    assert_eq!(health["scheduler_mutations"], false);
    assert_eq!(client.get("/api/projects").unwrap()[0]["project"], "demo");
    let initial = status::observe(&client, &health, None, selected(None), true).unwrap();
    assert_eq!(initial["attempt_id"], "attempt-001");
    assert_eq!(initial["training"]["status"], "UNKNOWN");
    assert_eq!(
        initial["model"]["metric_record"]["source"],
        "canonical_record_journal"
    );
    assert_eq!(initial["model"]["last_metric"]["value"], 3.5);
    assert_eq!(initial["publication"]["download_available"], false);
    assert_eq!(
        initial["publication"]["diagnostic"],
        "ARTIFACT_PUBLICATION_NOT_OBSERVED"
    );
    assert_eq!(initial["publication"]["status"], "NOT_OBSERVED");
    fixture.current("attempt-002");
    let historical =
        status::observe(&client, &health, None, selected(Some("attempt-001")), true).unwrap();
    assert_eq!(historical["attempt_id"], "attempt-001");
    assert_eq!(historical["scheduler"]["state"], "SUCCEEDED");
    assert_eq!(historical["training"]["status"], "UNKNOWN");
    let compact_historical =
        status::observe(&client, &health, None, selected(Some("attempt-001")), false).unwrap();
    assert_eq!(compact_historical["scheduler"]["state"], "SUCCEEDED");
    assert_eq!(compact_historical["training"]["status"], "UNKNOWN");
    assert!(compact_historical.get("evidence").is_none());
    assert_eq!(
        historical["evidence"]["run"]["current_attempt_id"],
        "attempt-002"
    );
    let logs = read::observe(
        &client,
        None,
        selected(Some("attempt-001")),
        read::View::Logs {
            stream: "stdout".into(),
            lines: 80,
            head: false,
        },
    )
    .unwrap();
    assert_eq!(
        logs["streams"]["stdout"]["lines"],
        json!(["attempt-001 exact output"])
    );
    let metrics = read::observe(
        &client,
        None,
        selected(Some("attempt-001")),
        read::View::Metrics {
            max_points: 100,
            names: Some(vec!["validation/loss".into()]),
        },
    )
    .unwrap();
    let records = metrics["records"].as_array().unwrap();
    assert_eq!(records.len(), 2);
    assert_eq!(metrics["source_attempt_id"], "attempt-001");
    for (record, (variant, value)) in records.iter().zip([("left", 2.5), ("right", 3.5)]) {
        assert_eq!(record["unit"], "nats/token");
        assert_eq!(record["variant_id"], variant);
        assert_eq!(record["protocol_id"], "synthetic-protocol-v1");
        assert_eq!(record["dataset_id"], "dataset.fixture");
        assert_eq!(record["checkpoint_id"], "checkpoint.fixture");
        assert_eq!(record["numerator"], 250);
        assert_eq!(record["denominator"], 100);
        assert_eq!(record["value"], json!(value));
    }
}

#[test]
fn watch_resolves_current_once_then_keeps_attempt_across_real_http_rounds() {
    let fixture = Fixture::new();
    let server = fixture.server();
    let client = server.client();
    let health = client.health().unwrap();
    let elapsed = Cell::new(Duration::ZERO);
    let rounds = Cell::new(0);
    let result = watch::observe_with(
        Duration::from_secs(10),
        selected(None),
        |selection| {
            if rounds.get() > 0 {
                assert_eq!(selection.attempt, Some("attempt-001"));
            }
            rounds.set(rounds.get() + 1);
            status::observe(&client, &health, None, selection, false)
        },
        || elapsed.get(),
        |delay| elapsed.set(elapsed.get() + delay),
        |value| {
            assert_eq!(value["attempt_id"], "attempt-001");
            fixture.current("attempt-002");
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(rounds.get(), 2);
    assert_eq!(result["attempt_id"], "attempt-001");
    assert_eq!(result["publication"]["status"], "NOT_OBSERVED");
    assert_eq!(elapsed.get(), Duration::from_secs(10));
    assert!(!fixture.registry.join("tracking").exists());
}

#[test]
fn authentication_and_query_errors_never_echo_request_credentials() {
    let fixture = Fixture::new();
    let server = fixture.server();
    assert_eq!(server.raw("/api/projects", "").0, 401);
    assert_eq!(server.raw("/api/projects", &headers()).0, 200);
    assert_eq!(server.raw("/api/health", &headers()).0, 200);
    let response = server.raw("/api/projects", &(headers() + &headers()));
    assert_eq!(response.0, 401);
    assert!(!response.1.to_string().contains(TOKEN));
    for path in [
        "/api/projects?unknown=yes",
        "/api/attempts/demo/train::attempt-001/logs?lines=1&lines=2",
        "/api/attempts/demo/train::attempt-001/metrics?max_points=0",
        "/api/attempts/demo/train::attempt-001/metrics?name=%FF",
        "/api/attempts/demo/train::attempt-001/metrics?name=%",
        "/api/runs/demo/train?unused=1",
    ] {
        let response = server.raw(path, &headers());
        assert_eq!(response.0, 422, "{path}: {}", response.1);
        assert!(!response.1.to_string().contains(TOKEN));
    }
    let missing = http_failure(
        server
            .client()
            .get("/api/attempts/demo/train::attempt-999/logs")
            .unwrap_err(),
        404,
    );
    assert!(!missing.retryable);
    assert_eq!(missing.error_code, "EXPERIMENT_NOT_FOUND");
    let detail = |path: &str| {
        let (status, body) = server.raw(path, &headers());
        assert_eq!(
            (status, &body["code"]),
            (404, &json!("EXPERIMENT_NOT_FOUND"))
        );
        body["detail"].as_str().unwrap().to_owned()
    };
    assert!(detail("/api/runs/demo/missing").contains("no Run with that exact name"));
    assert!(detail("/api/runs/unregistered/train").contains("no Project with that name"));
    // A bare token in ordinary metadata is refused, not leaked or replaced.
    write_json(
        &fixture.project.join("project.json"),
        &json!({"schema_version":1,"project":"demo","title":TOKEN}),
    );
    let response = server.raw("/api/projects", &headers());
    assert_eq!(response.0, 409);
    assert_eq!(response.1["code"], "OUTWARD_SECRET_DETECTED");
    assert!(!response.1.to_string().contains(TOKEN));
    assert_eq!(server.raw("/api/projects", &headers()), response); // no automatic mutation or repair
    write_json(
        &fixture.project.join("project.json"),
        &json!({"schema_version":1,"project":"demo","title":"Synthetic science"}),
    );
    let journal = records::Store::open(&fixture.registry, &fixture.workspace).unwrap();
    let guard = journal.guard("demo", "train").unwrap();
    journal
        .bind(&guard, &json!({"enabled":false}), &fixture.journal_config)
        .unwrap();
    let scope = journal.scope(&guard, "attempt-001").unwrap();
    journal
        .append(
            &guard,
            &scope,
            &[Event {
                event_id: "synthetic-token-in-scientific-unit".into(),
                payload: normalized_metric(
                    &json!({"name":"custom/value","unit":TOKEN,"value":1.25}),
                    &fixture.journal_config,
                )
                .unwrap(),
            }],
        )
        .unwrap();
    let error = http_failure(
        server
            .client()
            .get("/api/attempts/demo/train::attempt-001/metrics")
            .unwrap_err(),
        409,
    );
    assert_eq!(error.error_code, "OUTWARD_SECRET_DETECTED");
    assert!(!error.response_body.unwrap().to_string().contains(TOKEN));
}

#[test]
fn missing_locks_corrupt_canonical_and_file_aliases_fail_without_repair() {
    for variant in ["missing-lock", "corrupt-canonical", "symlink-canonical"] {
        let fixture = Fixture::new();
        let server = fixture.server();
        let manifest = fixture.run().join("manifest.json");
        match variant {
            "missing-lock" => fs::remove_file(fixture.registry.join(".run-deletion.lock")).unwrap(),
            "corrupt-canonical" => {
                write_json(
                    &fixture.run().join("control_manifest.json"),
                    &fixture.manifest,
                );
                fs::write(&manifest, b"broken: [").unwrap();
            }
            "symlink-canonical" => {
                fs::rename(&manifest, fixture.run().join("original-manifest")).unwrap();
                symlink("original-manifest", &manifest).unwrap();
            }
            _ => unreachable!(),
        }
        let client = server.client();
        let error = http_failure(client.get("/api/runs/demo/train").unwrap_err(), 409);
        assert_eq!(error.error_code, "EXPERIMENT_EVIDENCE_UNAVAILABLE");
        if variant == "missing-lock" {
            assert!(!fixture.registry.join(".run-deletion.lock").exists());
        }
        if variant == "corrupt-canonical" {
            assert_eq!(fs::read(&manifest).unwrap(), b"broken: [");
        }
        if variant == "symlink-canonical" {
            assert!(
                fs::symlink_metadata(&manifest)
                    .unwrap()
                    .file_type()
                    .is_symlink()
            );
        }
    }
}

#[test]
fn copied_or_wrong_science_journals_never_supply_live_metrics() {
    for variant in [
        "wrong-workspace",
        "wrong-source",
        "wrong-protocol",
        "wrong-runtime",
        "wrong-backend",
        "wrong-resources",
        "wrong-parameters",
        "wrong-inputs",
        "corrupt-journal",
    ] {
        let fixture = Fixture::new();
        let mut config = fixture.journal_config.clone();
        let seed = if variant == "wrong-workspace" {
            "00000000000000000000000000000000"
        } else {
            fixture.workspace.as_str()
        };
        if variant == "wrong-source" {
            config["ml_expd"]["source_id"] = json!("source.foreign");
        }
        if variant == "wrong-protocol" {
            config["ml_expd"]["evaluation"]["protocol_id"] = json!("different-protocol");
        }
        if variant == "wrong-runtime" {
            config["ml_expd"]["runtime_id"] = json!("runtime.foreign");
        }
        if variant == "wrong-backend" {
            config["ml_expd"]["backend"] = json!("pai-dlc");
        }
        if variant == "wrong-resources" {
            config["ml_expd"]["resources"]["gpus"] = json!(8);
        }
        if variant == "wrong-parameters" {
            config["ml_expd"]["parameters"]["lr"] = json!(0.3);
        }
        if variant == "wrong-inputs" {
            config["ml_expd"]["inputs"] = json!([{"asset_id":"asset.foreign"}]);
        }
        fixture.journal(seed, &config);
        if variant == "corrupt-journal" {
            fs::write(
                fixture.registry.join("tracking/outbox.sqlite"),
                b"not sqlite",
            )
            .unwrap();
        }
        let server = fixture.server();
        let client = server.client();
        let error = http_failure(
            client
                .get("/api/attempts/demo/train::attempt-001/metrics")
                .unwrap_err(),
            409,
        );
        assert_eq!(
            error.error_code,
            if variant == "corrupt-journal" {
                "JOURNAL_UNAVAILABLE"
            } else {
                "JOURNAL_IDENTITY_MISMATCH"
            }
        );
        assert!(!error.to_string().contains(TOKEN));
        assert!(fixture.registry.join("tracking/outbox.sqlite").exists());
    }
}

#[test]
fn malformed_internal_journal_observations_never_become_complete_science() {
    let valid = json!({"name":"validation/loss","unit":"nats/token","value":2.5,"status":"VALID","source":null,
        "protocol_id":"synthetic-protocol-v1","variant_id":null});
    for (field, value) in [
        ("unit", json!("")),
        ("value", Value::Null),
        ("protocol_id", json!(17)),
        ("variant_id", json!({"unexpected":"object"})),
    ] {
        let fixture = Fixture::new();
        fixture.journal_matching();
        let store = records::Store::open(&fixture.registry, &fixture.workspace).unwrap();
        let guard = store.guard("demo", "train").unwrap();
        let scope = store.scope(&guard, "attempt-001").unwrap();
        let mut malformed = valid.clone();
        malformed[field] = value;
        store
            .append(
                &guard,
                &scope,
                &[Event {
                    event_id: "malformed-internal-record".into(),
                    payload: json!({"kind":"metrics","observations":[malformed]}),
                }],
            )
            .unwrap();
        drop(guard);
        let server = fixture.server();
        let client = server.client();
        for path in [
            "/api/runs/demo/train",
            "/api/attempts/demo/train::attempt-001/metrics",
        ] {
            let error = http_failure(client.get(path).unwrap_err(), 409);
            assert_eq!(
                error.error_code, "EXPERIMENT_EVIDENCE_UNAVAILABLE",
                "{field}: {path}"
            );
            assert!(!error.to_string().contains(TOKEN));
        }
        assert!(fixture.registry.join("tracking/outbox.sqlite").exists());
    }
}
