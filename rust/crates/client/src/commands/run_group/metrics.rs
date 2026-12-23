//! Read declared metrics or their overview.
use super::*;

pub(super) fn handle(
    ctx: &Context<'_>,
    saved: Option<&serde_json::Value>,
    args: RunMetricsArgs,
) -> CommandResult {
    let client = ctx.client;
    let RunMetricsArgs {
        target,
        max_points,
        names,
        overview,
        details,
        final_step,
        ..
    } = args;
    let raw = read::observe(
        client,
        saved,
        target.selection(),
        read::View::Metrics {
            max_points: if overview { 100_000 } else { max_points },
            names: (!names.is_empty()).then_some(names),
        },
    )?;
    Ok(if !overview {
        Output::Json(raw)
    } else {
        let records = raw["records"].as_array().ok_or("missing metric records")?;
        if raw["downsampled"] == true {
            return Err("cannot rank downsampled metrics".into());
        }
        let rules = raw
            .get("display")
            .cloned()
            .map(serde_json::from_value)
            .transpose()?
            .unwrap_or_default();
        let mut view = ml_exp_core::metric_view::overview(records, &rules, final_step, details);
        for key in [
            "project",
            "run_id",
            "attempt_id",
            "truncated",
            "periodic_eval",
        ] {
            if let Some(v) = raw.get(key) {
                view[key] = v.clone();
            }
        }
        if ctx.json {
            Output::Json(view)
        } else {
            Output::Text(presentation::metrics_overview(&view))
        }
    })
}
