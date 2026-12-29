//! The assembled application.
use super::*;

pub fn app(auth: Auth, api: Option<Arc<api::Api>>) -> Router {
    let state = Arc::new(AppState {
        auth,
        api,
        effect_slots: Arc::new(tokio::sync::Semaphore::new(12)),
        data_slots: Arc::new(tokio::sync::Semaphore::new(4)),
        download_slots: Arc::new(tokio::sync::Semaphore::new(16)),
        gateway_slots: Arc::new(tokio::sync::Semaphore::new(12)),
    });
    Router::new()
        .route("/api/health", get(health))
        .merge(api::feedback::routes())
        .route("/api/readiness", get(readiness))
        .route("/api/v2/openapi.json", get(schema))
        .merge(read_http::routes())
        .merge(projects::http::routes())
        .merge(sources::http::routes())
        .merge(submission_http::routes())
        .merge(dataset_http::routes())
        .merge(backends::cloud::service::routes())
        .merge(backends::cloud::service::build_routes())
        .merge(backends::cloud::service::debug_routes())
        .merge(administration_http::routes())
        .merge(preparation_http::routes())
        .merge(local_http::routes())
        .merge(capacity_http::routes())
        .route("/api/storage", get(storage_http::storage_inventory))
        .merge(data_delivery_http::routes())
        .merge(data_sync_http::routes())
        .merge(exec_http::routes())
        .method_not_allowed_fallback(|| async {
            (StatusCode::METHOD_NOT_ALLOWED,Json(json!({"code":"METHOD_NOT_ALLOWED","detail":"HTTP method is unavailable for this endpoint"})))
        })
        .fallback(unavailable)
        .layer(middleware::from_fn_with_state(state.clone(), guard))
        .with_state(state)
}
