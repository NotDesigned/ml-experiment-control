//! Read the state of a sync.
use super::*;

pub(super) async fn get_sync(
    State(state): State<Arc<AppState>>,
    path: Result<Path<String>, PathRejection>,
) -> http_effect::Reply {
    let Path(sync_id) = path.map_err(|_| invalid("invalid sync_id"))?;
    http_effect::execute_timeout(
        state,
        OnTimeout::NoEffect,
        Duration::from_secs(15),
        move |api_svc, _| {
            let st = read_sync_status(api_svc, &sync_id)?;
            Ok(serde_json::to_value(st).unwrap_or(Value::Null))
        },
    )
    .await
}
