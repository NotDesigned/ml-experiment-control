use super::*;
use crate::backends::cloud::adapter::Transport;
use ml_exp_core::cloud::{Request, pai};
use std::sync::{Arc, Mutex};

mod retained;

#[derive(Default)]
struct State {
    creates: u32,
    stops: u32,
    visible: bool,
    stopped: bool,
    foreign: bool,
}
struct Fake {
    state: Arc<Mutex<State>>,
    row: Value,
}
impl Transport for Fake {
    fn request(&self, request: &Request, _: &AtomicBool) -> Result<Value> {
        request.validate().map_err(|_| Error::configuration())?;
        let mut state = self.state.lock().unwrap();
        let mut row = self.row.clone();
        if state.stopped {
            row["Status"] = json!("Stopped");
        }
        if state.foreign {
            row["Settings"]["Tags"]["ml-expd.attempt"] = json!("attempt-999");
        }
        match request.action.as_str() {
            "CreateJob" => {
                state.creates += 1;
                Err(Error {
                    code: "REPLY_LOST".into(),
                    http_status: None,
                    uncertain: true,
                })
            }
            "ListJobs" => Ok(if state.visible {
                json!({"Jobs":[row],"TotalCount":1})
            } else {
                json!({"Jobs":[],"TotalCount":0})
            }),
            "GetJob" => Ok(row),
            "ListQuotaWorkloads" => Ok(json!({"TotalCount":0,"Workloads":[]})),
            "StopJob" => {
                state.stops += 1;
                state.stopped = true;
                Err(Error {
                    code: "STOP_REPLY_LOST".into(),
                    http_status: None,
                    uncertain: true,
                })
            }
            _ => panic!("unexpected operation"),
        }
    }
}
fn setup() -> (Job, Profile, Value) {
    let job = Job {
        project: "demo".into(),
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        submission_token: "a".repeat(32),
        source_id: format!("source.{}", "b".repeat(64)),
        image: format!("r.example/team/image@sha256:{}", "c".repeat(64)),
        command: vec!["train".into()],
        gpus: 1,
        cpus: 8,
        memory_gb: 64,
        max_time_seconds: 300,
        priority: 5,
        read_only_storage: false,
        oss_mounts: Default::default(),
    };
    let profile = pai::Profile {
        region: "us-southeast-1".into(),
        workspace_id: "253".into(),
        quota_id: "quota1".into(),
        max_gpus: 8,
        max_cpus: 200,
        max_memory_gb: 1600,
        gpu_type: None,
        storage: None,
        vpc: None,
    };
    let row = json!({"JobId":"dlc1","WorkspaceId":"253","ResourceId":"quota1","DisplayName":job.name().unwrap(),"Settings":{"Tags":job.tags(&profile.scope().unwrap()).unwrap()},"Status":"Running"});
    (job, Profile::Pai(profile), row)
}
#[test]
fn sync_recovery_lost_reply_keeps_failed_parent_and_cannot_create_a_second_child() {
    let temp = tempfile::tempdir().unwrap();
    Outbox::initialize(temp.path()).unwrap();
    let outbox = Outbox::open(temp.path()).unwrap();
    let (parent, profile, mut row) = setup();
    let allocation = Allocation::Guaranteed;
    let flag = AtomicBool::new(false);
    let request_id = "a".repeat(32);
    let action = "action-0123456789abcdef";
    let original = ml_exp_core::cloud::exchange::Sync {
        request_id: request_id.clone(),
        confirmation: format!("SYNC {action}"),
    }
    .job(&parent)
    .unwrap();
    outbox
        .prepare(&profile, &original, allocation, &|| Ok(()))
        .unwrap();
    let lock = outbox.lock("test").unwrap();
    let mut entry = outbox.load(&Outbox::slot(&original).unwrap()).unwrap();
    entry.started = true;
    entry.handle = Some(Handle {
        profile_sha256: profile.digest().unwrap(),
        request_sha256: job_digest(&original).unwrap(),
        job_id: "dlc-failed".into(),
        provider_uid: None,
    });
    entry.observation = Some(JobObservation {
        job_id: "dlc-failed".into(),
        provider_state: "Failed".into(),
        state: ml_exp_core::state::RunState::Failed,
        queue: None,
    });
    outbox.save(&entry, &lock).unwrap();
    drop(lock);
    let before = outbox
        .directory
        .read_regular(
            OsStr::new(&Outbox::slot(&original).unwrap()),
            2 * 1024 * 1024,
        )
        .unwrap();
    let retry = ml_exp_core::cloud::exchange::SyncRetry {
        expected_failed_job_id: "dlc-failed".into(),
        confirmation: format!("RETRY SYNC {action} {request_id} dlc-failed"),
    };
    let child = retry.job(action, &request_id, &parent).unwrap();
    row["DisplayName"] = json!(child.name().unwrap());
    row["Settings"]["Tags"] = json!(child.tags(&profile.pai().scope().unwrap()).unwrap());
    let state = Arc::new(Mutex::new(State::default()));
    let adapter = Adapter::new(
        profile.clone(),
        Fake {
            state: state.clone(),
            row,
        },
    )
    .unwrap();
    for _ in 0..2 {
        outbox
            .prepare(&profile, &child, allocation, &|| Ok(()))
            .unwrap();
        outbox
            .execute(&adapter, &child, allocation, &|| Ok(()), &flag)
            .unwrap();
    }
    assert_eq!(state.lock().unwrap().creates, 1);
    drop(outbox);
    let outbox = Outbox::open(temp.path()).unwrap();
    assert_eq!(
        outbox
            .reconcile(&adapter, &child, allocation, &|| Ok(()), &flag)
            .unwrap()["phase"],
        "RECONCILE_REQUIRED"
    );
    state.lock().unwrap().visible = true;
    assert_eq!(
        outbox
            .reconcile(&adapter, &child, allocation, &|| Ok(()), &flag)
            .unwrap()["phase"],
        "OWNED"
    );
    assert_eq!(state.lock().unwrap().creates, 1);
    assert_eq!(
        outbox
            .directory
            .read_regular(
                OsStr::new(&Outbox::slot(&original).unwrap()),
                2 * 1024 * 1024
            )
            .unwrap(),
        before
    );
}
#[test]
fn lost_create_and_stop_replies_restart_absence_and_foreign_identity_never_replay() {
    let temp = tempfile::tempdir().unwrap();
    Outbox::initialize(temp.path()).unwrap();
    assert!(Outbox::initialize(temp.path()).is_err());
    let outbox = Outbox::open(temp.path()).unwrap();
    let (job, profile, row) = setup();
    let state = Arc::new(Mutex::new(State::default()));
    let adapter = Adapter::new(
        profile.clone(),
        Fake {
            state: state.clone(),
            row,
        },
    )
    .unwrap();
    let flag = AtomicBool::new(false);
    let guard = || Ok(());
    let allocation = Allocation::Guaranteed;
    let prepared = outbox.prepare(&profile, &job, allocation, &guard).unwrap();
    assert_eq!(prepared["phase"], "PREPARED");
    assert_eq!(prepared["retry_safe"], true);
    let result = outbox
        .execute(&adapter, &job, allocation, &guard, &flag)
        .unwrap();
    assert_eq!(result["phase"], "RECONCILE_REQUIRED");
    assert_eq!(state.lock().unwrap().creates, 1);
    drop(outbox);
    let outbox = Outbox::open(temp.path()).unwrap();
    outbox
        .execute(&adapter, &job, allocation, &guard, &flag)
        .unwrap();
    assert_eq!(state.lock().unwrap().creates, 1);
    let absent = outbox
        .reconcile(&adapter, &job, allocation, &guard, &flag)
        .unwrap();
    assert_eq!(absent["retry_safe"], false);
    assert_eq!(absent["phase"], "RECONCILE_REQUIRED");
    {
        let mut s = state.lock().unwrap();
        s.visible = true;
        s.foreign = true;
    }
    let rejected = outbox
        .reconcile(&adapter, &job, allocation, &guard, &flag)
        .unwrap();
    assert_eq!(rejected["phase"], "RECONCILE_REQUIRED");
    assert_eq!(rejected["diagnostic"]["code"], "CLOUD_EVIDENCE_INVALID");
    state.lock().unwrap().foreign = false;
    let owned = outbox
        .reconcile(&adapter, &job, allocation, &guard, &flag)
        .unwrap();
    assert_eq!(owned["handle"]["job_id"], "dlc1");
    assert_eq!(owned["observation"]["state"], "RUNNING");
    let stopped = outbox
        .stop(&adapter, &job, allocation, &guard, &flag)
        .unwrap();
    assert_eq!(stopped["termination_verified"], false);
    assert_eq!(state.lock().unwrap().stops, 1);
    outbox
        .stop(&adapter, &job, allocation, &guard, &flag)
        .unwrap();
    assert_eq!(state.lock().unwrap().stops, 1);
    let verified = outbox
        .reconcile(&adapter, &job, allocation, &guard, &flag)
        .unwrap();
    assert_eq!(verified["termination_verified"], true);
    assert_eq!(verified["observation"]["state"], "CANCELLED");
    let mut changed = profile.pai().clone();
    changed.quota_id = "different-quota".into();
    assert!(
        outbox
            .prepare(&Profile::Pai(changed), &job, allocation, &guard)
            .is_err()
    );
    assert_eq!(state.lock().unwrap().creates, 1);
    assert_eq!(state.lock().unwrap().stops, 1);
}

/// What the record on disk says at the moment of each request.
struct Reading {
    entry: std::path::PathBuf,
    row: Value,
    seen: Mutex<Vec<(String, Value)>>,
}
impl Transport for Reading {
    fn request(&self, request: &Request, _: &AtomicBool) -> Result<Value> {
        let saved = serde_json::from_slice(&std::fs::read(&self.entry).unwrap()).unwrap();
        self.seen
            .lock()
            .unwrap()
            .push((request.action.clone(), saved));
        Ok(match request.action.as_str() {
            "CreateJob" => json!({"JobId":"dlc1"}),
            "GetJob" => self.row.clone(),
            "ListQuotaWorkloads" => json!({"TotalCount":0,"Workloads":[]}),
            _ => json!({}),
        })
    }
}

/// The server can stop at any moment of a request. What forbids to send it twice must be on
/// disk before it is sent.
#[test]
fn the_record_forbids_a_second_request_before_the_first_one_is_sent() {
    let temp = tempfile::tempdir().unwrap();
    Outbox::initialize(temp.path()).unwrap();
    let outbox = Outbox::open(temp.path()).unwrap();
    let (job, profile, row) = setup();
    let transport = Arc::new(Reading {
        entry: temp.path().join(Outbox::slot(&job).unwrap()),
        row,
        seen: Mutex::default(),
    });
    let shared: crate::backends::cloud::adapter::Shared = transport.clone();
    let adapter = Adapter::new(profile.clone(), shared).unwrap();
    let (flag, allocation) = (AtomicBool::new(false), Allocation::Guaranteed);
    let guard = || Ok(());
    outbox.prepare(&profile, &job, allocation, &guard).unwrap();
    outbox
        .execute(&adapter, &job, allocation, &guard, &flag)
        .unwrap();
    outbox
        .stop(&adapter, &job, allocation, &guard, &flag)
        .unwrap();
    let seen = transport.seen.lock().unwrap();
    let at = |action: &str| {
        let mut entries = seen.iter().filter(|(name, _)| name == action);
        let (_, saved) = entries.next().unwrap();
        assert!(entries.next().is_none(), "{action} was sent twice");
        saved.clone()
    };
    let create = at("CreateJob");
    assert_eq!(
        (&create["started"], &create["handle"]),
        (&json!(true), &Value::Null)
    );
    assert_eq!(at("StopJob")["cancellation_started"], true);
}
