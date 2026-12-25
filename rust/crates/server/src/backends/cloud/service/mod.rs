//! Public Run/Action composition for native cloud adapters. Configuration,
//! filesystem authority and external effects stay outside the pure compilers.
mod agent_http;
mod build_http;
mod config;
mod engine;
mod http;
mod observer;
pub(crate) use agent_http::is_agent_data_plane_route;
pub(crate) use build_http::routes as build_routes;
pub(crate) use config::{BACKEND_RETIRED, RUN_CREATION_REQUIRES_EXCHANGE};
pub use config::{Definition, Settings};
pub(crate) use http::Admitted;
pub(crate) fn routes() -> axum::Router<std::sync::Arc<crate::AppState>> {
    http::routes()
        .merge(agent_http::routes())
        .merge(sync_http::routes())
        .merge(derived_http::routes())
        .merge(rebuild_http::routes())
        .merge(purge_http::routes())
}
pub use engine::{Armed, Continue, EphemeralExecRequest, ExternalExecutors, PurgeMode, Service};

mod debug_http;
mod derived_http;
mod purge_http;
mod rebuild_http;
mod sync_http;
pub(crate) use debug_http::routes as debug_routes;
