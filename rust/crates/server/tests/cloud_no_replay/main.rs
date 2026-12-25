//! Service-level no-replay proof for PAI. Real Run stores, Actions
//! and outboxes run against a fake provider that counts creates. Every scenario
//! ends by asserting how many creates the provider saw: an uncertain submission
//! must never be sent twice, whatever the service was asked to do next.
use ml_exp_core::{
    artifacts::FileReceipt,
    canonical,
    cloud::{Job, Request, action::Execution, pai, run::Runtime},
    datasets::{Definition, State},
    first_submission::native::{self, Approval, creation::Request as CreateRun},
    multipart::PartRecord,
    operations::FrozenFiles,
    slurm::{ExecutionConfig, JobSpec, Resources, SlurmConfig, Storage, helper},
    sources::Policy,
};
use ml_exp_io::directory::{Directory, FileLock, LockOptions};
use ml_exp_server::{
    administration,
    api::Api,
    backends::{
        cloud::{
            self,
            adapter::{Adapter, Profile, Transport},
            outbox::Outbox,
            service::{Continue, Service, Settings},
        },
        slurm::{Budget, SshConfig, service as slurm_service},
    },
    background::{Cycle, Polled},
    deletion::RunFence,
    error,
    operations::{ClaimContext, Store},
    read_config,
    runs::{self, Operation, Owner},
    sources,
};
use serde_json::{Value, json};
use std::{
    cell::Cell,
    collections::BTreeMap,
    fs,
    io::Cursor,
    ops::Range,
    os::unix::fs::PermissionsExt,
    path::Path,
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    time::Duration,
};

mod armed;
mod automatic_retry;
mod builders;
mod claims;
mod continuing;
mod copies;
mod data_syncs;
mod deletions;
mod direct_uploads;
mod ended_attempts;
mod exec_cancel;
mod execute_once;
mod gap_fills;
mod gateway_failures;
mod metric_gap;
mod observers;
mod oss_mounts;
mod other_backend;
mod purge_gate;
mod purges;
mod repeated_checkpoints;
mod routing;
mod run_views;
mod slurm_preparations;
mod strangers;
mod sync_jobs;
use builders::{DirectUpload, FakeOss};
use copies::dataset_setup;
use execute_once::{expired_gate, external, open_gate, renewal, retry_request};
use metric_gap::{MetricGap, PAGE};
use observers::slurm_parts;
use other_backend::{CopyFixture, CopyProvider, slurm_backend, slurm_open, slurm_side};
use routing::{refusal, routed, routing_api, routing_app};
use slurm_preparations::{
    PREPARATIONS, preparation_request, prepared_over_http, slurm_preparation,
    slurm_preparation_side,
};

const T_CREATE: &str = "2026-10-29T00:00:00Z";
const T_PREPARE: &str = "2026-10-29T00:01:00Z";
const T_EXECUTE: &str = "2026-10-29T00:03:00Z";
const T_RECONCILE: &str = "2026-10-29T00:04:00Z";
const GATE_EXPIRES: &str = "2026-10-29T01:01:00Z";
const T_GATE_EXPIRED: &str = "2026-10-29T02:00:00Z";
const RENEWED_GATE_EXPIRES: &str = "2026-10-29T03:00:00Z";
const PAI_JOB_ID: &str = "dlc-owned";
const REQUEST_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const REQUEST_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const REQUEST_C: &str = "cccccccccccccccccccccccccccccccc";

#[derive(Clone, Copy)]
enum Kind {
    Pai,
}
const KINDS: [Kind; 1] = [Kind::Pai];

/// What the provider holds and how it answers. The row is the one job a test
/// has bound; `exists` says whether that job reached the provider.
#[derive(Default)]
struct World {
    row: Value,
    calls: Vec<String>,
    /// The body of the last create request.
    created: Option<Value>,
    lose_create_reply: bool,
    exists: bool,
    foreign: bool,
    down: bool,
    /// Job reads that still succeed before the read path goes down.
    gets_left: Option<u32>,
    terminal: bool,
    status_override: Option<String>,
    stop_sequence: std::collections::VecDeque<String>,
}
struct FakeProvider {
    profile: Profile,
    world: Mutex<World>,
}
impl FakeProvider {
    fn world(&self) -> MutexGuard<'_, World> {
        self.world.lock().unwrap()
    }
    fn calls(&self) -> Vec<String> {
        self.world().calls.clone()
    }
    fn creates(&self) -> usize {
        self.world()
            .calls
            .iter()
            .filter(|action| matches!(action.as_str(), "CreateJob" | "CreateTrainingJob"))
            .count()
    }
    fn reads(&self) -> usize {
        self.world()
            .calls
            .iter()
            .filter(|action| matches!(action.as_str(), "GetJob" | "GetTrainingJob"))
            .count()
    }
    fn bind(&self, job: &Job) {
        let name = job.name().unwrap();
        let row = match &self.profile {
            Profile::Pai(p) => {
                json!({"JobId":PAI_JOB_ID,"WorkspaceId":p.workspace_id,"ResourceId":p.quota_id,
                "DisplayName":name,"Settings":{"Tags":job.tags(&p.scope().unwrap()).unwrap()},"Status":"Running"})
            }
            Profile::Agent(_) => unreachable!("PAI fixture only"),
        };
        self.world().row = row;
    }
    fn observed_row(&self, world: &World) -> Value {
        let mut row = world.row.clone();
        match &self.profile {
            Profile::Pai(_) => {
                if let Some(status) = &world.status_override {
                    row["Status"] = json!(status);
                }
                if world.terminal {
                    row["Status"] = json!("Failed");
                }
                if world.foreign {
                    row["Settings"]["Tags"]["ml-expd.attempt"] = json!("attempt-999");
                }
            }
            Profile::Agent(_) => unreachable!("PAI fixture only"),
        }
        row
    }
}
impl Transport for FakeProvider {
    fn request(&self, request: &Request, _: &AtomicBool) -> cloud::Result<Value> {
        request
            .validate()
            .map_err(|_| cloud::Error::configuration())?;
        let mut world = self.world();
        world.calls.push(request.action.clone());
        let action = request.action.as_str();
        if matches!(action, "CreateJob" | "CreateTrainingJob") {
            world.created = request.body.clone();
            if world.lose_create_reply {
                return Err(cloud::Error {
                    code: "REPLY_LOST".into(),
                    http_status: None,
                    uncertain: true,
                });
            }
            world.exists = true;
            return Ok(match &self.profile {
                Profile::Pai(_) => json!({"JobId":PAI_JOB_ID}),
                Profile::Agent(_) => unreachable!("PAI fixture only"),
            });
        }
        if action == "StopJob" {
            let next = world
                .stop_sequence
                .pop_front()
                .unwrap_or_else(|| "Stopped".into());
            world.status_override = Some(next);
            return Ok(json!({}));
        }
        let is_get = matches!(action, "GetJob" | "GetTrainingJob");
        if world.down || is_get && world.gets_left == Some(0) {
            return Err(cloud::Error {
                code: "PROVIDER_DOWN".into(),
                http_status: Some(503),
                uncertain: false,
            });
        }
        if is_get {
            world.gets_left = world.gets_left.map(|left| left - 1);
        }
        let row = self.observed_row(&world);
        if is_get {
            if let Some(next) = world.stop_sequence.pop_front() {
                world.status_override = Some(next);
            }
        }
        match action {
            "ListJobs" => Ok(if world.exists {
                json!({"Jobs":[row],"TotalCount":1})
            } else {
                json!({"Jobs":[],"TotalCount":0})
            }),
            "ListTrainingJobs" => Ok(if world.exists {
                json!({"training_jobs":[row],"next_page_token":""})
            } else {
                json!({"training_jobs":[],"next_page_token":""})
            }),
            "GetJob" | "GetTrainingJob" if world.exists => Ok(row),
            "GetJob" | "GetTrainingJob" => Err(cloud::Error {
                code: "PROVIDER_NOT_FOUND".into(),
                http_status: Some(404),
                uncertain: false,
            }),
            "GetJobEvents" => Ok(json!({"Events":["scheduled"]})),
            "ListQuotaWorkloads" => Ok(json!({"TotalCount":0,"Workloads":[]})),
            "ListWorkers" => Ok(json!({"workers":[]})),
            "ListTrainingJobEvents" => Ok(json!({"events":[]})),
            other => panic!("unexpected provider operation {other}"),
        }
    }
}

fn private(path: &Path, value: &Value) {
    ml_exp_io::write_atomic(path, &serde_json::to_vec(value).unwrap(), true).unwrap();
}
fn archive() -> Vec<u8> {
    let encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    let mut tar = tar::Builder::new(encoder);
    let mut header = tar::Header::new_gnu();
    let body = b"print('cloud fixture')\n";
    header.set_size(body.len() as u64);
    header.set_mode(0o500);
    header.set_cksum();
    tar.append_data(&mut header, "train.py", &body[..]).unwrap();
    tar.into_inner().unwrap().finish().unwrap()
}
fn provider_profile(kind: Kind) -> (Profile, &'static str, &'static str) {
    match kind {
        Kind::Pai => (
            Profile::Pai(pai::Profile {
                region: "us-southeast-1".into(),
                workspace_id: "253".into(),
                quota_id: "quota1".into(),
                max_gpus: 8,
                max_cpus: 200,
                max_memory_gb: 1600,
                gpu_type: None,
                storage: Some(pai::Storage {
                    cpfs_uri: "bmcpfs://cpfs-example.us-southeast-1.cpfs.aliyuncs.com/".into(),
                    workspace_user: "researcher".into(),
                    role_arn: "acs:ram::12345:role/pai-data-researcher".into(),
                }),
                vpc: None,
            }),
            "pai-h200",
            "/mnt/workspace/ml-expd/runs",
        ),
    }
}

struct Fixture {
    temp: tempfile::TempDir,
    settings: read_config::Settings,
    sources: Arc<sources::Service>,
    config: Vec<u8>,
    executor: &'static str,
    runtime: Runtime,
    provider: Arc<FakeProvider>,
    transitions: AtomicU32,
}
