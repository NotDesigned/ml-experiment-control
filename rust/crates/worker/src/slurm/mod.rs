//! Scoped native Slurm metadata operations. No arbitrary shell RPC, data upload,
//! automatic retry or runtime staging. Observation/cancellation require exact
//! scheduler ownership as well as a durable native submission receipt.
#![forbid(unsafe_code)]
mod ledger;
pub use ledger::{Helper, HelperConfig, SchedulerTools};

use ml_exp_core::slurm::helper;
pub type Result<T> = std::result::Result<T, Error>;
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid trusted Slurm helper configuration")]
    Configuration,
    #[error("Slurm helper metadata storage is unavailable; do not replay")]
    Storage(#[from] std::io::Error),
    #[error("Slurm helper protocol is invalid")]
    Protocol(#[from] helper::Error),
    #[error("Slurm helper ledger metadata is invalid; do not replay")]
    Metadata,
    #[error("Slurm helper root must be initialized explicitly and only once")]
    Bootstrap,
}
impl From<serde_json::Error> for Error {
    fn from(_: serde_json::Error) -> Self {
        Self::Metadata
    }
}

#[cfg(test)]
mod tests;
