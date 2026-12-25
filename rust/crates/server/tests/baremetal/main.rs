//! End-to-end integration test for the bare-metal Docker + Huawei Ascend NPU backend:
//! config & catalogue -> live `npu-smi` capacity -> Run creation with prebuilt runtime
//! + delivered code -> Prepare (`baremetal::LaunchPlan`) -> Execute (worker+code delivery
//! + NPU lease + fake `docker run`) -> Observe (`RUNNING`) -> Cancel (`CANCELLED` + lease release).
#![cfg(unix)]

use flate2::{Compression, write::GzEncoder};
use ml_exp_core::{
    baremetal::{DEFAULT_ASCEND_RUNTIME_ENV, LAUNCH_FORMAT, LaunchPlan},
    first_submission::native::{self, Approval, BackendKind, Profile, Runtime, creation},
    slurm::{self, helper},
};
use ml_exp_server::{
    backends::slurm::{
        Budget, SshConfig,
        service::{Backend, Context, Error, Service},
    },
    read_config::{Project, Settings},
    sources,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

mod busy;
mod lifecycle;

fn write_exec(path: &Path, body: &str) {
    fs::write(path, body).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
}

fn worker_bin() -> PathBuf {
    let server_bin = std::env::current_exe().unwrap();
    let deps_dir = server_bin.parent().unwrap();
    let target_dir = deps_dir.parent().unwrap();
    let candidate = target_dir.join("ml-exp-worker-rs");
    if candidate.is_file() {
        return candidate;
    }
    // Fallback: locate in deps or workspace target
    panic!(
        "ml-exp-worker-rs binary not found at {}; build ml-exp-worker before running this test",
        candidate.display()
    );
}
