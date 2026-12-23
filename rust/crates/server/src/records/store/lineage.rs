//! W&B lineage and tracking routes.
use super::*;

/// Resolve the W&B Run ID (plus entity/project) that a continuation Run should
/// append to when resuming `parent_run` within `project`.
///
/// Lookup order:
/// 1. If `parent_manifest` already carries a frozen `tracking_route.resume_wandb_id`,
///    reuse it directly so multi-hop chains (`root -> cont1 -> cont2`) work even
///    before `cont1` has logged any metrics.
/// 2. Otherwise query the tracking journal (`outbox.sqlite`) for `parent_run`'s
///    latest W&B scope ID (which also reflects any W&B rebuilds).
/// 3. If `parent_run` has not opened a tracking scope yet, deterministically derive
///    its `attempt-001` W&B ID using the store's workspace seed and `parent_manifest`'s
///    frozen `tracking_route` (when `tracking_route.enabled == true`).
pub fn resolve_wandb_lineage(
    registry_root: &Path,
    project: &str,
    parent_run: &str,
    parent_manifest: Option<&Value>,
) -> Result<Option<LineageTarget>> {
    let manifest_route = parent_manifest.and_then(|m| m.get("tracking_route"));
    if let Some(route) = manifest_route {
        if route.get("enabled").and_then(Value::as_bool) != Some(true) {
            return Ok(None);
        }
        if let Some(wid) = route
            .get("resume_wandb_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            return Ok(Some(LineageTarget {
                wandb_id: wid.to_owned(),
                entity: route
                    .get("entity")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                project: route
                    .get("project")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            }));
        }
    }

    let store = Store::read_only(registry_root);
    if store.path().exists() {
        let from_db: Option<(String, Option<String>)> =
            store.database.read_only(|connection| -> Result<_> {
                let row: Option<(String, Option<String>)> = connection
                    .query_row(
                        "SELECT s.wandb_id, r.route \
                         FROM scopes s \
                         LEFT JOIN runs r ON r.project=s.project AND r.run=s.run \
                         WHERE s.project=? AND s.run=? \
                         ORDER BY s.attempt DESC LIMIT 1",
                        params![project, parent_run],
                        |row| Ok((row.get(0)?, row.get(1)?)),
                    )
                    .optional()?;
                Ok(row)
            })?;
        if let Some((wid, route_raw)) = from_db {
            let route: Option<Value> = route_raw
                .as_deref()
                .and_then(|s| serde_json::from_str(s).ok());
            if route
                .as_ref()
                .is_some_and(|r| r.get("enabled").and_then(Value::as_bool) != Some(true))
            {
                return Ok(None);
            }
            let r = route.as_ref().or(manifest_route);
            return Ok(Some(LineageTarget {
                wandb_id: wid,
                entity: r
                    .and_then(|v| v.get("entity"))
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                project: r
                    .and_then(|v| v.get("project"))
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            }));
        }
        if let Some(route) = manifest_route {
            let workspace = store.workspace()?;
            let scope = Scope::new(project, parent_run, "attempt-001").encoded()?;
            let wid = records::wandb_id(&workspace, &scope, route)?;
            return Ok(Some(LineageTarget {
                wandb_id: wid,
                entity: route
                    .get("entity")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                project: route
                    .get("project")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            }));
        }
    }
    Ok(None)
}

/// Resolve a new Run's frozen `tracking_route` (W&B + MLflow), including optional
/// W&B lineage continuation (`wandb.resume_from`). Returns `Ok(None)` if W&B is
/// enabled and `wandb.resume_from` was requested, but the parent Run has no
/// enabled W&B tracking route to resume.
pub fn resolve_tracking_route<F>(
    registry_root: &Path,
    settings: &ml_exp_core::tracking::RoutingSettings,
    project: &str,
    wandb: Option<&ml_exp_core::tracking::WandbOptions>,
    mlflow: Option<&ml_exp_core::tracking::MlflowOptions>,
    load_parent_manifest: F,
) -> Result<Option<Value>>
where
    F: FnOnce(&str) -> Option<Value>,
{
    let mut resolved = ml_exp_core::tracking::resolve_routes(wandb, mlflow, settings, project);
    resolved["metrics_protocol"] = json!(records::SDK_PROTOCOL);
    let lineage_parent = (resolved["enabled"] == true && !wandb.is_some_and(|w| w.fork_new_run))
        .then(|| wandb.and_then(|w| w.resume_from.as_deref()))
        .flatten();
    if let Some(parent_run) = lineage_parent {
        let parent_manifest = load_parent_manifest(parent_run);
        let Some(target) =
            resolve_wandb_lineage(registry_root, project, parent_run, parent_manifest.as_ref())?
        else {
            return Ok(None);
        };
        if let Some(entity) = target
            .entity
            .filter(|_| wandb.and_then(|w| w.entity.as_ref()).is_none())
        {
            resolved["entity"] = json!(entity);
        }
        if let Some(proj) = target
            .project
            .filter(|_| wandb.and_then(|w| w.project.as_ref()).is_none())
        {
            resolved["project"] = json!(proj);
        }
        resolved["resume_wandb_id"] = json!(target.wandb_id);
        resolved["resume_from_run"] = json!(parent_run);
    }
    Ok(Some(resolved))
}
