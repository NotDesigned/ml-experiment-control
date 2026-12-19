//! The template never replaces an existing configuration. Suggestions are read-only.
use ml_exp_client::{Client, observation, read, repo_config::RepoConfig, submit};
use ml_exp_core::metric_view;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::Path,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn init(dir: &Path) -> Result<Value> {
    fs::create_dir_all(dir)?;
    let existing = RepoConfig::discover(dir)?.root.is_some();
    let config = dir.join(if existing {
        "ml-exp.metrics.toml"
    } else {
        "ml-exp.toml"
    });
    let sample = dir.join("ml_exp_example.py");
    if config.try_exists()? || sample.try_exists()? {
        return Err("template file already exists, nothing changed".into());
    }
    let mut out = fs::File::create_new(&config)?;
    out.write_all(include_bytes!(
        "../../../../docs/examples/llm-training.toml"
    ))?;
    fs::File::create_new(&sample)?
        .write_all(include_bytes!("../../../../docs/examples/llm_training.py"))?;
    Ok(
        json!({"config":config,"example":sample,"merge_required":existing,"next":if existing{
        "Merge the snippet into your existing project configuration. In pyproject.toml prefix the sections with tool.ml-exp."
    }else{"Choose a project and executor, then submit with --group to compare Runs."}}),
    )
}

fn family(name: &str) -> String {
    name.split_inclusive(['_', '/', '-'])
        .map(|part| {
            let token = part.trim_end_matches(['_', '/', '-']);
            let head = token.trim_end_matches(|c: char| c.is_ascii_digit());
            if token != head
                && matches!(
                    head,
                    "" | "len"
                        | "length"
                        | "step"
                        | "layer"
                        | "depth"
                        | "pos"
                        | "h"
                        | "l"
                        | "d"
                        | "k"
                        | "ctx"
                        | "chunk"
                        | "seed"
                )
            {
                format!("{head}*{}", &part[token.len()..])
            } else {
                part.to_owned()
            }
        })
        .collect()
}
fn recommendations(raw: &Value) -> Result<Value> {
    let rules: metric_view::Rules = raw
        .get("display")
        .cloned()
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default();
    let mut keys = BTreeSet::new();
    let mut families = BTreeMap::new();
    let mut scores = Vec::new();
    let mut details = Vec::new();
    let mut unknown = Vec::new();
    for item in raw["records"].as_array().ok_or("expected metric history")? {
        let Some(name) = item["name"].as_str().filter(|n| n.starts_with("eval/")) else {
            continue;
        };
        if !keys.insert(name) {
            continue;
        }
        let rule = metric_view::resolve(&rules, name);
        let pattern = family(name);
        if rule.publish == Some(false) {
            details.push(name);
        } else if rule.primary == Some(true)
            || rule.kind.as_deref() == Some("score")
            || name.ends_with("/val_bpb")
        {
            scores.push(name);
        } else if pattern != name {
            *families.entry(pattern).or_insert(0usize) += 1;
            details.push(name);
        } else {
            unknown.push(name);
        }
    }
    scores.sort_unstable();
    details.sort_unstable();
    unknown.sort_unstable();
    let mut toml = String::new();
    // Only propose exact keys. Never suppress future, unrelated evaluation scores.
    for &name in scores.iter().take(8).chain(details.iter()).take(128) {
        if !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_./".contains(&b))
        {
            continue;
        }
        if rules.contains_key(name) {
            continue;
        }
        let role = if scores.contains(&name) {
            "kind = \"score\"\nvisible = true\npublish = true\nprimary = true"
        } else {
            "kind = \"detail\"\npublish = false\nvisible = false"
        };
        toml.push_str(&format!("[display.\"{name}\"]\n{role}\n\n"));
    }
    let partial = raw["truncated"] == true || raw["downsampled"] == true;
    Ok(
        json!({"evaluation_metrics":keys.len(),"scores":scores,"details":details,"table_candidates":families,
        "review":unknown,"partial":partial,"suggested_toml":toml,
        "note":"Review the proposed keys. Move repeated dimensions into log_eval(tables=...). Raw metrics remain in ml-exp."}),
    )
}
pub fn suggest(
    client: &Client,
    run: &str,
    default_project: Option<&str>,
    as_json: bool,
) -> Result<crate::Output> {
    let (project, run) = submit::split_project_run(None, run)?;
    let selection = observation::Selection {
        project: project.or(default_project),
        run: Some(run),
        attempt: None,
    };
    let raw = read::observe(
        client,
        None,
        selection,
        read::View::Metrics {
            max_points: 100_000,
            names: None,
        },
    )?;
    let out = recommendations(&raw)?;
    if as_json {
        return Ok(crate::Output::Json(out));
    }
    let summary = format!(
        "{} evaluation metrics{} · {} scores · {} detail keys · {} table candidates · {} unclassified\n{}\n{}\n{}",
        out["evaluation_metrics"],
        if out["partial"] == true {
            " (partial)"
        } else {
            ""
        },
        out["scores"].as_array().map_or(0, Vec::len),
        out["details"].as_array().map_or(0, Vec::len),
        out["table_candidates"]
            .as_object()
            .map_or(0, serde_json::Map::len),
        out["review"].as_array().map_or(0, Vec::len),
        out["table_candidates"],
        out["note"].as_str().unwrap_or(""),
        out["suggested_toml"].as_str().unwrap_or("")
    );
    Ok(crate::Output::Text(summary))
}
pub fn sync(client: &Client, project: &str, group: &str) -> Result<Value> {
    let p = observation::segment(project)?;
    let g = observation::segment(group)?;
    let value = client.get(&format!(
        "/api/runs/{p}?limit=65&group={g}&include_expired=true"
    ))?;
    let rows = value["runs"].as_array().ok_or("missing group run list")?;
    let mut results = Vec::new();
    for row in rows.iter().take(64) {
        if row["group"] != group || row["project"] != project {
            return Err("unexpected Run identity".into());
        }
        let run = observation::segment(row["run_id"].as_str().ok_or("missing run_id")?)?;
        let response = match client.post(&format!("/api/runs/{p}/{run}/workspace-sync"), &json!({}))
        {
            Ok(v) => v,
            Err(ml_exp_client::Error::Http(err)) if err.error_code == "WORKSPACE_UNAVAILABLE" => {
                json!({"state":"SKIPPED"})
            }
            Err(e) => return Err(e.into()),
        };
        results.push(json!({"run":run,"workspace":response}));
    }
    if results.iter().all(|r| r["workspace"]["state"] == "SKIPPED") {
        return Err("No confirmed visible W&B metrics in this group".into());
    }
    Ok(
        json!({"group":group,"project":project,"runs":results,"partial":rows.len()>64,
        "next":"Check the saved workspace link with ml-exp run tracking PROJECT/RUN"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn template_and_suggestion_parse_and_do_not_hide_unknown_keys() {
        let cfg = RepoConfig::parse_ml_exp_toml(include_str!(
            "../../../../docs/examples/llm-training.toml"
        ))
        .unwrap();
        assert!(cfg.workspace.unwrap().auto_create);
        assert_eq!(
            metric_view::resolve(&cfg.display, "eval/detail/x").publish,
            Some(false)
        );
        let proposal=recommendations(&json!({"records":[{"name":"eval/a_len1024"},{"name":"eval/a_len512"},{"name":"eval/a_mean"},{"name":"eval/special"}]})).unwrap();
        assert_eq!(proposal["table_candidates"]["eval/a_len*"], 2);
        let parsed =
            RepoConfig::parse_ml_exp_toml(proposal["suggested_toml"].as_str().unwrap()).unwrap();
        assert_eq!(parsed.display["eval/a_mean"].primary, Some(true));
        assert!(!parsed.display.contains_key("eval/special"));
    }
}
