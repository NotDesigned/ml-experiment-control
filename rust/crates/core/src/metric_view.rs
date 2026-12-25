//! Presentation is independent of the validation schema and the scientific protocol.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub type Rules = BTreeMap<String, Rule>;
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct Rule {
    pub kind: Option<String>,
    pub group: Option<String>,
    pub goal: Option<String>,
    pub visible: Option<bool>,
    pub primary: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub publish: Option<bool>,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Workspace {
    pub template: Template,
    #[serde(default)]
    pub auto_create: bool,
    #[serde(default)]
    pub group_by: GroupBy,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum Template {
    LlmTraining,
}
#[derive(Clone, Default, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum GroupBy {
    #[default]
    Group,
}

/// Exclude observations before building either the external curves or the W&B audit payload.
/// Keep the event envelope so the publication cursor still indexes journal sequences.
pub fn filter_payload(rules: &Rules, payload: &mut Value) {
    if rules.is_empty() {
        return;
    }
    if let Some(items) = payload
        .get_mut("observations")
        .and_then(Value::as_array_mut)
    {
        items.retain(|item| {
            item["name"]
                .as_str()
                .is_some_and(|name| resolve(rules, name).publish != Some(false))
        });
    }
}

pub fn validate(rules: &Rules) -> bool {
    rules.len() <= 128
        && rules.iter().all(|(name, r)| {
            !name.is_empty()
                && name.len() <= 128
                && !name.trim_end_matches('*').contains('*')
                && !name.ends_with("**")
                && !name.chars().any(char::is_control)
                && r.kind
                    .as_deref()
                    .is_none_or(|v| matches!(v, "curve" | "diagnostic" | "score" | "detail"))
                && r.goal
                    .as_deref()
                    .is_none_or(|v| matches!(v, "minimize" | "maximize"))
                && r.group.as_ref().is_none_or(|v| {
                    !v.is_empty() && v.len() <= 64 && !v.chars().any(char::is_control)
                })
        })
}
/// Exact keys override prefixes one property at a time. A primary result is
/// still a history point, even when only one checkpoint has been evaluated.
pub fn resolve(rules: &Rules, name: &str) -> Rule {
    let group = name.split('/').next().unwrap_or(name);
    let kind = match group {
        "optim" | "perf" | "hc" => "diagnostic",
        "eval" if name.ends_with("_mean") || name.ends_with("_avg") || name == "eval/val_loss" => {
            "score"
        }
        "eval" => "detail",
        _ => "curve",
    };
    let mut rule = Rule {
        kind: Some(kind.into()),
        group: Some(group.into()),
        ..Rule::default()
    };
    let mut matches: Vec<_> = rules
        .iter()
        .filter(|(key, _)| {
            key.as_str() == name || key.strip_suffix('*').is_some_and(|p| name.starts_with(p))
        })
        .collect();
    matches.sort_by_key(|(k, _)| (!k.ends_with('*'), k.len()));
    for (_, r) in matches {
        if r.kind.is_some() {
            rule.kind.clone_from(&r.kind);
        }
        if r.group.is_some() {
            rule.group.clone_from(&r.group);
        }
        if r.goal.is_some() {
            rule.goal.clone_from(&r.goal);
        }
        rule.publish = r.publish.or(rule.publish);
        rule.primary = r.primary.or(rule.primary);
        rule.visible = r.visible.or(rule.visible);
    }
    rule.visible.get_or_insert(
        rule.primary == Some(true) || matches!(rule.kind.as_deref(), Some("curve" | "score")),
    );
    rule
}

/// Measured from a checkpoint, during the Run or after it, and not by training itself.
pub fn assessed(row: &Value) -> bool {
    matches!(
        row["source"].as_str(),
        Some("periodic-evaluation" | "derived-post-hoc")
    )
}
pub fn is_evaluation(row: &Value) -> bool {
    row["name"].as_str().is_some_and(|s| s.starts_with("eval/")) || assessed(row)
}
/// Keep an actual training observation with its original coordinates. A late
/// checkpoint evaluation must never acquire a newer step by relabelling it.
pub fn training_observation(row: &Value) -> bool {
    row["name"]
        .as_str()
        .is_some_and(|s| s.starts_with("train/"))
        && row["step"].as_u64().is_some()
        && row["summary"] != true
        && !assessed(row)
        && matches!(row["status"].as_str(), Some("VALID" | "PARTIAL"))
}
pub fn progress(records: &[Value]) -> Option<&Value> {
    let last = records
        .iter()
        .rev()
        .find(|r| !assessed(r))
        .or_else(|| records.last())?;
    if is_evaluation(last) {
        if let Some(train) = records
            .iter()
            .filter(|r| training_observation(r))
            .max_by_key(|r| (r["step"].as_u64(), r["name"] == "train/loss"))
        {
            return Some(train);
        }
    }
    Some(last)
}

/// Latest and best use measured steps, never arrival order. Conflicting
/// observations at one coordinate cannot be ranked. No inferred final score.
pub fn overview(records: &[Value], rules: &Rules, final_step: Option<u64>, all: bool) -> Value {
    let mut by_key: BTreeMap<String, BTreeMap<u64, Option<f64>>> = BTreeMap::new();
    let mut contexts = BTreeMap::new();
    for row in records {
        let conflicting = row["status"] == "CONFLICTING";
        if row["summary"] == true || (row["status"] != "VALID" && !conflicting) {
            continue;
        }
        let (Some(step), Some(name)) = (row["step"].as_u64(), row["name"].as_str()) else {
            continue;
        };
        let value = if conflicting {
            None
        } else if let Some(v) = row["value"].as_f64() {
            Some(v)
        } else {
            continue;
        };
        let ctx = json!({"name":name,"unit":row["unit"],"dataset_id":row["dataset_id"],"variant_id":row["variant_id"],"protocol_id":row["protocol_id"]});
        let key = ctx.to_string();
        contexts.entry(key.clone()).or_insert(ctx);
        by_key
            .entry(key)
            .or_default()
            .entry(step)
            .and_modify(|old| {
                if *old != value {
                    *old = None
                }
            })
            .or_insert(value);
    }
    let total = by_key.len();
    let mut entries = Vec::new();
    for (key, points) in by_key {
        let ctx = &contexts[&key];
        let name = ctx["name"].as_str().unwrap_or_default();
        let rule = resolve(rules, name);
        if !all && rule.primary != Some(true) && rule.visible != Some(true) {
            continue;
        }
        let mut best: Option<(u64, f64)> = None;
        let mut conflicts = BTreeSet::new();
        for (&s, v) in &points {
            let Some(v) = *v else {
                conflicts.insert(s);
                continue;
            };
            if rule.goal.is_some()
                && best.is_none_or(|(_, prev)| {
                    if rule.goal.as_deref() == Some("minimize") {
                        v < prev
                    } else {
                        v > prev
                    }
                })
            {
                best = Some((s, v))
            }
        }
        let point = |step: u64| {
            points
                .get(&step)
                .copied()
                .flatten()
                .map(|value| json!({"step":step,"value":value}))
        };
        entries.push(
            json!({"context":ctx,"rule":rule,"points":points.len()-conflicts.len(),
            "conflicts":conflicts,"latest":points.last_key_value().and_then(|(&s,_)|point(s)),
            "best":best.and_then(|(s,_)|point(s)),"final":final_step.and_then(point)}),
        );
    }
    json!({"series":entries,"total_series":total,"final_step":final_step})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inline_checkpoint_scores_never_relabel_or_rewind_progress() {
        let eval = json!({"name":"eval/accuracy","step":50,"value":0.3,"status":"VALID"});
        let train = json!({"name":"train/loss","step":100,"value":1.1,"status":"VALID"});
        let summary = json!({"name":"train/best","step":999,"summary":true,"status":"VALID"});
        assert_eq!(
            progress(&[train.clone(), summary, eval.clone()]),
            Some(&train)
        );
        assert_eq!(progress(std::slice::from_ref(&eval)), Some(&eval));
        let resumed = json!({"name":"train/loss","step":2,"status":"VALID"});
        assert_eq!(progress(&[train.clone(), resumed.clone()]), Some(&resumed));
        // An older checkpoint scored after the end, under a name outside eval/.
        let mut late = json!({"name":"bench/f1","step":3,"value":0.4,"status":"VALID"});
        late["source"] = json!("derived-post-hoc");
        assert!(is_evaluation(&late));
        assert_eq!(progress(&[train.clone(), late.clone()]), Some(&train));
        assert_eq!(progress(std::slice::from_ref(&late)), Some(&late));
    }
    #[test]
    fn publication_is_independent_from_visibility_and_tables() {
        let rules: Rules = serde_json::from_value(json!({"eval/*":{"publish":false},
            "eval/f1":{"publish":true,"visible":false}}))
        .unwrap();
        let mut row = json!({"kind":"derived_metrics","observations":[{"name":"eval/f1"},{"name":"eval/len8","value":7},{"name":"train/loss"}]});
        filter_payload(&rules, &mut row);
        assert_eq!(
            row["observations"],
            json!([{"name":"eval/f1"},{"name":"train/loss"}])
        );
        let mut table = json!({"kind":"metric_table","table":{"name":"eval/len8"}});
        filter_payload(&rules, &mut table);
        assert_eq!(table["table"]["name"], "eval/len8");
    }
    #[test]
    fn score_keeps_history_and_late_results_do_not_rewind_progress() {
        let rules: Rules =
            serde_json::from_value(json!({"eval/*":{"kind":"detail","visible":false},
            "eval/f1":{"primary":true,"kind":"score","goal":"maximize"}}))
            .unwrap();
        assert!(validate(&rules));
        let row = |step: u64, value: f64| json!({"name":"eval/f1","status":"VALID","step":step,"unit":"1","value":value});
        let rows = [row(4000, 0.6), row(2000, 0.8), row(2000, 0.8)];
        let r = overview(&rows, &rules, Some(6000), false);
        let s = &r["series"][0];
        assert_eq!(s["points"], 2);
        assert_eq!(s["latest"]["step"], 4000);
        assert_eq!(s["best"]["step"], 2000);
        assert!(s["final"].is_null());
        assert_eq!(
            overview(&rows, &rules, Some(4000), false)["series"][0]["final"]["value"],
            0.6
        );
        assert_eq!(
            overview(&[row(1, 0.3), row(1, 0.6)], &rules, None, false)["series"][0]["conflicts"],
            json!([1])
        );
    }
}
