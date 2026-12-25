//! Actions given to the wrong backend.
use super::*;

/// The Slurm service over the same registry with one real prepared Action.
pub(super) fn slurm_side(f: &Fixture) -> (slurm_service::Service, String, std::path::PathBuf) {
    let run = f.run_directory("train");
    fs::create_dir_all(run.join("attempts/attempt-001")).unwrap();
    let (target, runtime, profile) = slurm_parts(f);
    let source_id = runtime.source_id.clone();
    let image = runtime.image_id.clone();
    let mount = profile.mount_root.as_str();
    let spec = JobSpec {
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        image_id: image.clone(),
        backend: SlurmConfig {
            launcher: Default::default(),
            gpu_request: Default::default(),
            kind: "slurm".into(),
            ssh_alias: profile.ssh_alias.clone(),
            partition: profile.partition.clone(),
            account: profile.account.clone(),
            qos: profile.qos.clone(),
            gres: "gpu:h100:1".into(),
            time: "00:05:00".into(),
            source_dir: format!("{mount}/sources/{source_id}"),
            sif_path: runtime.sif_path.clone(),
            mount_root: mount.into(),
            oci_image: Some(runtime.oci_image.clone()),
            apptainer_cache_dir: None,
            apptainer_tmp_dir: None,
            apptainer_unsquash: false,
            image_stage_timeout_seconds: 1080,
        },
        storage: Storage {
            run_dir: format!("{mount}/runs/demo/train"),
            project_data_root: format!("{mount}/data/demo"),
        },
        resources: Resources {
            gpus: 1,
            cpus: 8,
            nodes: 1,
            memory_gb: Some(16),
        },
        execution: ExecutionConfig {
            source_mount: "/workspace".into(),
            workdir: "/workspace".into(),
            managed_io: true,
            env: Default::default(),
        },
        command: vec!["python".into(), "-u".into(), "/workspace/train.py".into()],
    };
    let manifest = json!({"schema_version":1,"project":"demo","run_id":"train","source_id":source_id,"image_id":image,"config_path":"config.json","seed":42,"campaign":"fixture",
        "backend":spec.backend,"storage":spec.storage,"resources":spec.resources,"execution":spec.execution,"command":spec.command,"container":{"runtime_id":runtime.runtime_id},"evaluation":{"protocol_id":"fixture"},"parameters":{},"inputs":[],"native_creation":{"format":"native-run-creation.v1"}});
    private(&run.join("manifest.json"), &manifest);
    let mut attempt = manifest;
    attempt["attempt_id"] = json!("attempt-001");
    private(&run.join("attempts/attempt-001/attempt.json"), &attempt);
    let status = json!({"project":"demo","run_id":"train","attempt_id":"attempt-001","state":"NOT_SUBMITTED"});
    private(&run.join("status.json"), &status);
    private(&run.join("attempts/attempt-001/status.json"), &status);
    let (service, calls) = slurm_open(f, target, runtime, profile);
    let prepared = service
        .prepare(
            "demo",
            "train",
            Approval {
                max_gpu_hours: 1.,
                reason: "owned test".into(),
            },
            open_gate(&f.transition()),
        )
        .unwrap();
    assert_eq!(prepared["status"], "PREPARED");
    let action = prepared["submission_id"].as_str().unwrap().to_owned();
    (service, action, calls)
}

/// The service, and an SSH program that only records that it was called.
pub(super) fn slurm_open(
    f: &Fixture,
    target: helper::Target,
    runtime: native::Runtime,
    profile: native::Profile,
) -> (slurm_service::Service, std::path::PathBuf) {
    let (backend, calls) = slurm_backend(f, target, runtime, profile);
    let service = slurm_service::Service::open(
        f.settings.clone(),
        f.sources.clone(),
        None,
        vec![backend],
        true,
    )
    .unwrap();
    (service, calls)
}

pub(super) fn slurm_backend(
    f: &Fixture,
    target: helper::Target,
    runtime: native::Runtime,
    profile: native::Profile,
) -> (slurm_service::Backend, std::path::PathBuf) {
    let root = f.temp.path();
    for name in ["ssh-config", "known-hosts"] {
        // A test may open this service more than once, and these refuse to be replaced.
        if !root.join(name).exists() {
            ml_exp_io::write_atomic(&root.join(name), b"synthetic test fixture\n", true).unwrap();
        }
    }
    let calls = root.join("ssh-calls");
    let script = root.join("fake-ssh");
    fs::write(
        &script,
        format!(
            "#!/bin/sh\nprintf 'call\\n' >> '{}'\nexit 1\n",
            calls.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o700)).unwrap();
    let backend = slurm_service::Backend {
        profile,
        ssh: SshConfig {
            target,
            ssh_binary: script,
            config_file: root.join("ssh-config"),
            known_hosts_file: root.join("known-hosts"),
            target_alias: "fake-gateway".into(),
            helper_path: "/opt/ml-expd/bin/ml-exp-worker-rs".into(),
            helper_config_path: "/etc/ml-expd/slurm-helper.json".into(),
            local_cwd: root.into(),
            agent_socket: Some(root.join("agent.sock")),
            budget: Budget {
                timeout: Duration::from_secs(5),
                connect_timeout_seconds: 1,
                termination_grace: Duration::from_millis(20),
                drain_grace: Duration::from_millis(100),
            },
        },
        runtimes: BTreeMap::from([(runtime.runtime_id.clone(), runtime)]),
        data_helper_config: None,
        script_preparation: false,
        delivery: None,
        worker_binary: None,
        worker_sha256: None,
        platform: None,
        accelerator: None,
        device_model: None,
        default_runtime: None,
        shared_datasets: Vec::new(),
    };
    (backend, calls)
}

pub(super) fn stops_at_slurm_load(result: Result<Value, slurm_service::Error>) {
    match result {
        Err(slurm_service::Error::Authority) => {}
        other => panic!("a cloud Action must stop at the Slurm load, got {other:?}"),
    }
}

pub(super) fn stops_at_cloud_load(result: cloud::Result<Value>) {
    match result {
        Err(error) if error.code == "CLOUD_SUBMISSION_NOT_FOUND" => {
            assert_eq!(error.http_status, Some(404));
        }
        other => panic!("a Slurm Action must stop at the cloud load, got {other:?}"),
    }
}

#[test]
fn an_action_given_to_the_other_backend_is_refused_with_no_provider_call() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let cloud_service = f.open();
        let (cloud_action, _) = f.ready(&cloud_service, "cloud-run");
        let (slurm, slurm_action, ssh_calls) = slurm_side(&f);
        let flag = AtomicBool::new(false);
        assert!(cloud_service.handles_action(&cloud_action).unwrap());
        assert!(!cloud_service.handles_action(&slurm_action).unwrap());

        let a = cloud_action.as_str();
        stops_at_slurm_load(slurm.get(a, T_EXECUTE));
        stops_at_slurm_load(slurm.execute(
            a,
            &format!("EXECUTE {a}"),
            "tester",
            open_gate(&f.transition()),
            &flag,
        ));
        stops_at_slurm_load(slurm.reconcile(a, T_EXECUTE, &flag));
        stops_at_slurm_load(slurm.refresh_scheduler(a, T_EXECUTE, &flag));
        stops_at_slurm_load(slurm.cancel(a, &format!("CANCEL {a}"), T_EXECUTE, &flag));
        stops_at_slurm_load(slurm.retry(a, retry_request("cloud-run"), T_EXECUTE, &flag));
        stops_at_slurm_load(slurm.renew(a, renewal(a), expired_gate(&f.transition())));
        assert_eq!(
            cloud_service.get(a, T_EXECUTE).unwrap()["status"],
            "PREPARED"
        );

        let a = slurm_action.as_str();
        stops_at_cloud_load(cloud_service.get(a, T_EXECUTE));
        stops_at_cloud_load(f.execute(&cloud_service, a));
        stops_at_cloud_load(cloud_service.reconcile(a, T_EXECUTE, &f.transition(), &flag));
        stops_at_cloud_load(cloud_service.refresh(a, T_EXECUTE, &flag));
        stops_at_cloud_load(cloud_service.cancel(a, &format!("CANCEL {a}"), T_EXECUTE, &flag));
        stops_at_cloud_load(cloud_service.retry(a, retry_request("train"), T_EXECUTE, &flag));
        stops_at_cloud_load(cloud_service.renew(a, renewal(a), expired_gate(&f.transition())));
        assert_eq!(slurm.get(a, T_EXECUTE).unwrap()["status"], "PREPARED");

        assert!(f.provider.calls().is_empty());
        assert!(!ssh_calls.exists());
    }
}

/// A provider that holds many jobs, as data copies need. Each create adds a row
/// built from the request it received, so every later read must find its own job.
#[derive(Default)]
pub(super) struct CopyWorld {
    pub(super) rows: Vec<Value>,
    pub(super) calls: Vec<String>,
    pub(super) lose_create_reply: bool,
    pub(super) reads_down: bool,
    /// What a pod's log read returns, by pod.
    pub(super) pod_logs: BTreeMap<String, Value>,
}

pub(super) struct CopyProvider {
    pub(super) kind: Kind,
    pub(super) world: Mutex<CopyWorld>,
}

impl CopyProvider {
    pub(super) fn world(&self) -> MutexGuard<'_, CopyWorld> {
        self.world.lock().unwrap()
    }
    pub(super) fn creates(&self) -> usize {
        self.world()
            .calls
            .iter()
            .filter(|action| matches!(action.as_str(), "CreateJob" | "CreateTrainingJob"))
            .count()
    }
    /// Set the newest job's state, given as the service names it.
    pub(super) fn set_state(&self, state: &str) {
        let (field, text) = match (self.kind, state) {
            (Kind::Pai, "FAILED") => ("Status", "Failed"),
            (Kind::Pai, "SUCCEEDED") => ("Status", "Succeeded"),
            (Kind::Pai, "CANCELLED") => ("Status", "Stopped"),
            (Kind::Pai, other) => panic!("no PAI state for {other}"),
        };
        self.world().rows.last_mut().unwrap()[field] = json!(text);
    }
    pub(super) fn row_for_create(&self, body: &Value, number: usize) -> (Value, Value) {
        match self.kind {
            Kind::Pai => {
                let id = format!("dlc-copy-{number}");
                (
                    json!({"JobId":id,"WorkspaceId":body["WorkspaceId"],"ResourceId":body["ResourceId"],
                        "DisplayName":body["DisplayName"],"Settings":{"Tags":body["Settings"]["Tags"]},"Status":"Running",
                        "Pods":[{"PodId":"pod-a"},{"PodId":"pod-b"}]}),
                    json!({"JobId":id}),
                )
            }
        }
    }
}

impl Transport for CopyProvider {
    fn request(&self, request: &Request, _: &AtomicBool) -> cloud::Result<Value> {
        request
            .validate()
            .map_err(|_| cloud::Error::configuration())?;
        let mut world = self.world();
        world.calls.push(request.action.clone());
        let named = |row: &&Value, field: &str, name: &str| row[field] == name;
        if world.reads_down && !request.action.starts_with("Create") {
            return Err(cloud::Error {
                code: "PROVIDER_DOWN".into(),
                http_status: Some(503),
                uncertain: false,
            });
        }
        match request.action.as_str() {
            "CreateJob" | "CreateTrainingJob" => {
                if world.lose_create_reply {
                    return Err(cloud::Error {
                        code: "REPLY_LOST".into(),
                        http_status: None,
                        uncertain: true,
                    });
                }
                let body = request.body.as_ref().unwrap();
                let (row, reply) = self.row_for_create(body, world.rows.len());
                world.rows.push(row);
                Ok(reply)
            }
            "GetJob" | "GetTrainingJob" => {
                let id = request.path.rsplit('/').next().unwrap();
                let field = match self.kind {
                    Kind::Pai => "JobId",
                };
                world
                    .rows
                    .iter()
                    .find(|row| named(row, field, id))
                    .cloned()
                    .ok_or_else(|| cloud::Error {
                        code: "PROVIDER_NOT_FOUND".into(),
                        http_status: Some(404),
                        uncertain: false,
                    })
            }
            "ListJobs" => {
                let name = &request.query["DisplayName"];
                let rows: Vec<_> = world
                    .rows
                    .iter()
                    .filter(|row| named(row, "DisplayName", name))
                    .collect();
                Ok(json!({"Jobs":rows,"TotalCount":rows.len()}))
            }
            "ListTrainingJobs" => {
                let name = &request.query["name"];
                let rows: Vec<_> = world
                    .rows
                    .iter()
                    .filter(|row| named(row, "name", name))
                    .collect();
                Ok(json!({"training_jobs":rows,"next_page_token":""}))
            }
            "GetPodLogs" => {
                let pod = request.path.rsplit('/').nth(1).unwrap();
                let logs = world.pod_logs.get(pod).cloned().unwrap_or(json!([]));
                Ok(json!({"Logs":logs}))
            }
            "StopJob" => {
                let id = request.path.rsplit('/').nth(1).unwrap();
                if let Some(row) = world.rows.iter_mut().find(|r| r["JobId"] == id) {
                    row["Status"] = json!("Stopped");
                }
                Ok(json!({}))
            }
            "GetJobEvents" => Ok(json!({"Events":["scheduled"]})),
            "ListQuotaWorkloads" => Ok(json!({"TotalCount":0,"Workloads":[]})),
            "ListWorkers" => Ok(json!({"workers":[]})),
            "ListTrainingJobEvents" => Ok(json!({"events":[]})),
            other => panic!("unexpected provider operation {other}"),
        }
    }
}

/// One verified dataset archive, waiting to be copied on the backend.
pub(super) struct CopyFixture {
    pub(super) f: Fixture,
    pub(super) config: Vec<u8>,
    pub(super) provider: Arc<CopyProvider>,
    pub(super) kind: Kind,
    pub(super) asset: String,
}
