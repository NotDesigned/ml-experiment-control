//! Optional publication decisions and disposable metric displays. No filesystem,
//! environment, clock, SDK, HTTP or database access; accepted journal records
//! remain authoritative regardless of any publication/display failure.
mod contract;
mod display;
pub mod publication;

pub use contract::{
    MlflowOptions, MlflowRouting, RoutingSettings, WandbOptions, WandbSettings, finite_parameters,
    mlflow_route, mlflow_route_with, parse_wandb_mirror, resolve, resolve_preparation,
    resolve_routes,
};
pub use display::{
    DISPLAY_VERSION, DefinitionSpec, Projection, SummaryPatch, curve_record, definition_specs,
    identity, number, summary_patch,
};

#[derive(Clone, Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid tracking contract: {0}")]
    Contract(&'static str),
    #[error("invalid metric display: {0}")]
    Display(&'static str),
    #[error(transparent)]
    Canonical(#[from] crate::canonical::CanonicalError),
}
pub type Result<T> = std::result::Result<T, Error>;

/// Only shorten managed Attempts. Observation scopes can have custom labels.
pub fn wandb_run_name(run: &str, attempt: &str) -> String {
    match crate::first_submission::native::retry::number(attempt) {
        Ok(1) => run.to_owned(),
        Ok(n) => format!("{run}/a{n}"),
        Err(_) => format!("{run}/{attempt}"),
    }
}

/// Audit payload and display coordinates are derived from the same accepted
/// event. Journal sequence remains transport order, never a training x-axis.
pub fn history_record(
    event: &serde_json::Value,
    display: &serde_json::Value,
) -> Result<serde_json::Value> {
    use serde_json::{Value, json};
    let mut record = curve_record(event, display)?
        .as_object()
        .cloned()
        .ok_or(Error::Display("curve mapping"))?;
    record.insert("ml_expd/sequence".into(), event["seq"].clone());
    record.insert("ml_expd/event_id".into(), event["event_id"].clone());
    record.insert("ml_expd/kind".into(), event["payload"]["kind"].clone());
    record.insert(
        "ml_expd/record".into(),
        json!(
            crate::records::encoded(&event["payload"])
                .map_err(|_| Error::Display("event encoding"))?
        ),
    );
    // A post-hoc row says so on W&B, beside the batch it came from.
    if event["payload"]["kind"] == crate::records::DERIVED_KIND {
        record.insert("ml_expd/source".into(), json!("derived"));
        record.insert(
            "ml_expd/derived_sha256".into(),
            event["payload"]["batch_sha256"].clone(),
        );
    }
    if event["payload"]["kind"] == "lifecycle" {
        for (key, value) in event["payload"]["data"]
            .as_object()
            .ok_or(Error::Display("lifecycle mapping"))?
        {
            record.insert(format!("ml_expd/{key}"), value.clone());
        }
    }
    Ok(Value::Object(record))
}
