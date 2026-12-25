//! Native first-submission service. Trusted configuration and authored files
//! provide execution authority. Client input is a budget/reason or an exact
//! Action confirmation; it cannot supply a script, source receipt or Run path.
pub mod config;
mod engine;
pub use engine::{Backend, Context, Error, RuntimeBuilder, Service, SlurmExecRequest};

#[cfg(test)]
pub(crate) fn set_delivery_limit_for_test(limit: Option<std::time::Duration>) {
    engine::delivery::set_delivery_limit_for_test(limit);
}

pub(crate) mod artifact_http;
