//! Display, workspace and periodic evaluation settings of a submission.
use super::*;

pub(super) struct Views {
    rules: ml_exp_core::metric_view::Rules,
    workspace: Option<ml_exp_core::metric_view::Workspace>,
    evaluation: serde_json::Map<String, serde_json::Value>,
    /// Read once, and only when periodic evaluation was requested.
    catalog: Option<serde_json::Value>,
}

impl Views {
    pub(super) fn new(
        repo: &RepoConfig,
        periodic_eval: bool,
        client: &Client,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let mut rules = repo.display.clone();
        for key in &repo.metrics {
            rules
                .entry(key.clone())
                .or_default()
                .primary
                .get_or_insert(true);
        }
        let workspace_config = repo.workspace.clone();
        let evaluation_config = repo.periodic_eval.clone();
        let evaluation_catalog = if periodic_eval {
            if repo.periodic_eval.is_empty() {
                return Err("--periodic-eval needs [periodic_eval] in ml-exp.toml".into());
            }
            Some(client.get("/api/executors")?)
        } else {
            None
        };
        Ok(Self {
            rules,
            workspace: workspace_config,
            evaluation: evaluation_config,
            catalog: evaluation_catalog,
        })
    }

    pub(super) fn apply(&self, spec: &mut submit::Spec) -> Result<(), Box<dyn std::error::Error>> {
        if spec.extra.contains_key("periodic_eval") {
            return Err("use [periodic_eval] and --periodic-eval to authorize a budget".into());
        }
        // What is there already comes from the experiment file, and that one comes first.
        if let Some(workspace) = &self.workspace {
            spec.extra
                .entry("workspace")
                .or_insert_with(|| serde_json::json!(workspace));
        }
        if !self.rules.is_empty() {
            let mut rules = serde_json::json!(self.rules);
            let given = spec.extra.get("display").and_then(|v| v.as_object());
            if let (Some(rules), Some(given)) = (rules.as_object_mut(), given) {
                rules.extend(given.clone());
            }
            spec.extra.insert("display".into(), rules);
        }
        if let Some(catalog) = &self.catalog {
            let plan = submit::periodic_plan(spec, &self.evaluation, catalog)?;
            if !spec.extra.contains_key("checkpoint_glob")
                || spec
                    .extra
                    .get("checkpoint_archive")
                    .is_some_and(|m| m != "all")
            {
                return Err(
                    "periodic evaluation requires checkpoint_glob and checkpoint_archive = all"
                        .into(),
                );
            }
            spec.extra
                .insert("periodic_eval".into(), serde_json::json!(plan));
        }
        Ok(())
    }
}
