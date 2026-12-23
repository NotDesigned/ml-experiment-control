//! Show or watch the state of one Run, or its frozen specification.
use super::*;

pub(super) fn handle(
    ctx: &Context<'_>,
    health: &serde_json::Value,
    saved: Option<&serde_json::Value>,
    watch_duration: Option<std::time::Duration>,
    args: RunStatusArgs,
) -> CommandResult {
    let client = ctx.client;
    let RunStatusArgs {
        target,
        details,
        concise,
        verbose_json,
        spec,
        ..
    } = args;
    Ok(if spec {
        let status_val =
            ml_exp_client::status::observe(client, health, saved, target.selection(), false)?;
        let proj = status_val["project"].as_str().unwrap_or_default();
        let rid = status_val["run_id"].as_str().unwrap_or_default();
        let run_doc = if !proj.is_empty() && !rid.is_empty() {
            client
                .get(&format!("/api/runs/{proj}/{rid}"))
                .unwrap_or_else(|_| serde_json::json!({}))
        } else {
            serde_json::json!({})
        };
        let structured = presentation::run_spec_structured(&status_val, &run_doc);
        if ctx.json {
            Output::Json(structured)
        } else {
            Output::Text(presentation::format_run_spec(&structured))
        }
    } else {
        let named = target.attempt.is_some();
        let render = |val: &serde_json::Value| {
            if concise && !details {
                presentation::concise_status_for(val, named)
            } else {
                presentation::status_summary_for(val, named)
            }
        };
        let json_view = |val: &serde_json::Value| {
            if !concise || verbose_json || details {
                val.clone()
            } else {
                presentation::compact_status_json(val)
            }
        };
        let value = if let Some(duration) = watch_duration {
            watch::observe(
                client,
                health,
                saved,
                target.selection(),
                details,
                duration,
                |value| {
                    let update = if ctx.json {
                        serde_json::to_string(&json_view(value))
                            .map_err(|_| ml_exp_client::Error::Response)?
                    } else {
                        render(value).map_err(|_| {
                            ml_exp_client::Error::Observation(
                                "cannot render malformed experiment evidence",
                            )
                        })?
                    };
                    eprintln!("{update}");
                    Ok(())
                },
            )?
        } else {
            ml_exp_client::status::observe(client, health, saved, target.selection(), details)?
        };
        if ctx.json {
            Output::Json(json_view(&value))
        } else {
            Output::Text(render(&value)?)
        }
    })
}
