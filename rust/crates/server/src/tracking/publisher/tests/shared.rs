//! W&B Runs that a continuation shares, and records that W&B would refuse.
use super::*;

/// `run` continues the W&B Run `id` of `train`.
fn continuation(f: &Fixture, run: &str, id: &str) -> String {
    let guard = f.store.guard("demo", run).unwrap();
    f.store
        .bind(
            &guard,
            &json!({"enabled":true,"entity":"fixture","project":"science",
                "resume_wandb_id":id,"resume_from_run":"train"}),
            &json!({"ml_expd":{"run_id":run,"resources":{"gpus":4},
                "code_source_id":"source.0123456789abcdef"}}),
        )
        .unwrap();
    f.store.scope(&guard, "attempt-001").unwrap()
}

#[test]
fn a_late_evaluation_of_a_continued_run_keeps_the_continuations_summary_and_end() {
    for ended in [true, false] {
        let mut f = Fixture::new(json!({}));
        let parent = f.scope("train");
        f.append(&parent, 1..=3);
        end(&f, &parent, "FAILED");
        until_finished(&mut f, &parent);
        let id = f.status(&parent)["wandb_id"].as_str().unwrap().to_owned();
        assert_eq!(f.cloud()["runs"][&id]["state"], "failed");
        let next = continuation(&f, "continued", &id);
        f.append(&next, 4..=6);
        if ended {
            f.succeed(&next);
            until_finished(&mut f, &next);
        } else {
            until_synced(&mut f, &next);
        }
        let before = f.cloud()["runs"][&id].clone();
        assert_eq!(before["summary"]["loss"], 1.5);
        assert_eq!(before["summary"]["global_step"], 6);

        append_derived_text(
            &f,
            &parent,
            "{\"name\":\"eval/fid\",\"value\":3.0,\"unit\":\"fid\",\"step\":2}\n",
        );
        until_finished(&mut f, &parent);
        let after = f.cloud()["runs"][&id].clone();
        assert_eq!(after["state"], before["state"]);
        let mut summary = before["summary"].clone();
        summary["eval/fid"] = json!(3.0);
        assert_eq!(after["summary"], summary);
        let rows = |run: &Value| run["history"].as_array().unwrap().len();
        assert_eq!(rows(&after), rows(&before) + 1);
        assert!(!candidate_scopes(&f.store).unwrap().contains(&parent));
        if !ended {
            f.succeed(&next);
            until_finished(&mut f, &next);
            assert_eq!(f.cloud()["runs"][&id]["state"], "finished");
        }
    }
}

#[test]
fn a_continuation_notes_its_gpus_and_code() {
    let mut f = Fixture::new(json!({}));
    let parent = f.scope("train");
    f.append(&parent, 1..=1);
    settle(&mut f, &parent);
    let id = f.status(&parent)["wandb_id"].as_str().unwrap().to_owned();
    let next = continuation(&f, "continued", &id);
    f.append(&next, 2..=2);
    settle(&mut f, &next);
    assert_eq!(
        f.cloud()["runs"][&id]["summary"]["ml_expd/last_transition"],
        "continued from train -> continued (4 GPU, code=01234567)"
    );
}

#[test]
fn a_wildcard_name_or_a_mixed_table_never_stops_the_publication() {
    let mut f = Fixture::new(json!({}));
    let scope = f.scope("train");
    let mut events: Vec<_> = ["acc(*)/top1", "acc*", "loss"]
        .iter()
        .map(|name| Event {
            event_id: format!("metric.{name}"),
            payload: normalized_metric(
                &json!({"name":name,"unit":"1","step":1,"value":0.5}),
                &json!({}),
            )
            .unwrap(),
        })
        .collect();
    for (id, rows) in [
        ("typed", json!([["a", 1], [null, 2.5]])),
        ("mixed", json!([["a", 1], ["b", "n/a"]])),
    ] {
        let table = json!({"name":id,"columns":["split","score"],"rows":rows,"step":1});
        events.push(Event {
            event_id: format!("table.{id}"),
            payload: json!({"kind":"metric_table","table":table}),
        });
    }
    {
        let guard = f.store.guard("demo", "train").unwrap();
        f.store.append(&guard, &scope, &events).unwrap();
    }
    settle(&mut f, &scope);
    assert_eq!(f.status(&scope)["confirmed"], 5);
    let id = f.status(&scope)["wandb_id"].as_str().unwrap().to_owned();
    let run = f.cloud()["runs"][&id].clone();
    let rows = run["history"].as_array().unwrap();
    assert_eq!(rows[0]["acc(*)/top1"], 0.5);
    assert_eq!(rows[1]["acc*"], 0.5);
    assert_eq!(rows[3]["tables/typed"]["mixed"], false);
    assert_eq!(rows[4]["tables/mixed"]["mixed"], true);
    assert_eq!(rows[4]["tables/mixed"]["data"][1], json!(["b", "n/a"]));
    assert_eq!(run["summary"]["acc(*)/top1"], 0.5);
    let defined = run["definitions"].as_object().unwrap().keys();
    assert_eq!(
        defined.map(String::as_str).collect::<BTreeSet<_>>(),
        BTreeSet::from(["global_step", "loss", "ml_expd/*"])
    );
}
