//! Report feedback or list reports.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: FeedbackArgs) -> CommandResult {
    let Context { client, .. } = *ctx;
    let FeedbackArgs {
        message,
        kind,
        run,
        executor,
        list,
    } = command;

    let value = if list {
        client.get("/api/feedback")?
    } else {
        let run = run.map(|name| {
            if name.contains('/') {
                name
            } else {
                ctx.default_project
                    .map_or_else(|| name.clone(), |p| format!("{p}/{name}"))
            }
        });
        let executor = executor
            .or_else(|| run.as_deref().and_then(|r| client.feedback_executor(r)))
            .or_else(|| ctx.default_executor.map(String::from));
        client.feedback(
            ml_exp_core::feedback::Report {
                kind: kind.unwrap_or_else(|| "friction".into()),
                message: message.unwrap_or_default(),
                version: env!("CARGO_PKG_VERSION").into(),
                command: None,
                executor,
                run,
            },
            false,
        )?
    };
    Ok(if ctx.json {
        Output::Json(value)
    } else {
        let rows = if list {
            value["feedback"]
                .as_array()
                .ok_or(ml_exp_client::Error::Response)?
                .as_slice()
        } else {
            std::slice::from_ref(&value)
        };
        Output::Text(
            rows.iter()
                .map(|v| {
                    format!(
                        "{} ×{} [{}] {}  (latest v{}{}{}{}){}",
                        v["id"].as_str().unwrap_or("?"),
                        v["count"],
                        v["report"]["kind"].as_str().unwrap_or("?"),
                        v["report"]["message"].as_str().unwrap_or(""),
                        v["report"]["version"].as_str().unwrap_or("?"),
                        v["report"]["command"]
                            .as_str()
                            .map(|s| format!(" · ml-exp {s}"))
                            .unwrap_or_default(),
                        v["report"]["executor"]
                            .as_str()
                            .map(|s| format!(" · {s}"))
                            .unwrap_or_default(),
                        v["report"]["run"]
                            .as_str()
                            .map(|s| format!(" · {s}"))
                            .unwrap_or_default(),
                        v["contexts"]
                            .as_array()
                            .map(|items| {
                                use std::fmt::Write;
                                let mut counts = String::new();
                                for c in items {
                                    let _ = write!(
                                        counts,
                                        "  v{}/{} ×{}",
                                        c["version"].as_str().unwrap_or("?"),
                                        c["executor"].as_str().unwrap_or("?"),
                                        c["count"]
                                    );
                                }
                                if v["unattributed_count"].as_u64().unwrap_or(0) > 0 {
                                    let _ =
                                        write!(counts, "  unknown ×{}", v["unattributed_count"]);
                                }
                                counts
                            })
                            .unwrap_or_default()
                    )
                })
                .collect::<Vec<_>>()
                .join("\n"),
        )
    })
}
