//! Answers from Docker that say less than "gone" or "started", and the removal of old containers.
use super::*;

/// Each container is one file with the line that `docker inspect` prints. `run` holds the
/// state a new container gets and the exit status of `docker run`.
const DOCKER: &str = r#"#!/bin/sh
db="@DB@"
cmd="$1"
shift
for arg in "$@"; do last="$arg"; done
case "$cmd" in
  image) echo "@IMAGE@|" ;;
  run)
    labels=""
    while [ $# -gt 0 ]; do
      case "$1 $2" in
        "--name "*) name="$2" ;;
        "--label org.ml-expd.npu_ids="*) ;;
        "--label "*) labels="$labels|${2#*=}" ;;
      esac
      shift
    done
    read -r state code < "$db/run"
    if [ "$state" != absent ]; then
      echo "$state|0|false|2026-12-02T00:00:00Z|0001-01-01T00:00:00Z$labels" > "$db/$name"
    fi
    echo "cid-$name"
    exit "$code"
    ;;
  inspect)
    if [ -f "$db/down" ]; then
      echo "Cannot connect to the Docker daemon at unix:///var/run/docker.sock." >&2
      exit 1
    fi
    if [ ! -f "$db/$last" ]; then
      echo "Error: No such container: $last" >&2
      exit 1
    fi
    cat "$db/$last"
    ;;
  rm) echo "$last" >> "$db/removed"; rm -f "$db/$last" ;;
esac
"#;

struct Host {
    temporary: tempfile::TempDir,
    cfg: DriverConfig,
    plan: LaunchPlan,
}
impl Host {
    /// One NPU, so that a kept lease is one that no other job can get.
    fn new() -> Self {
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path();
        let db = root.join("docker");
        std::fs::create_dir(&db).unwrap();
        let image_id = format!("sha256:{}", "c".repeat(64));
        let script = DOCKER
            .replace("@DB@", db.to_str().unwrap())
            .replace("@IMAGE@", &image_id);
        let cfg = DriverConfig {
            state_root: root.join("state"),
            node_name: "hidevlab-bj".into(),
            partition: "ascend950dt".into(),
            docker_program: write_script(root, "fake-docker", &script),
            npu_smi_program: write_script(root, "fake-npu-smi", &fake_npu_smi_body(false)),
            allowed_npu_ids: Some(vec![0]),
            hbm_busy_threshold_mb: 16_384,
            privileged: true,
            network_mode: "host".into(),
            ipc_mode: "host".into(),
            shm_size: None,
            enforce_resource_limits: false,
            host_binds: vec![],
            extra_env: BTreeMap::new(),
        };
        initialize(&cfg).unwrap();
        let runs = "/mnt/share/ml-exp/runs/demo/r1";
        let plan = LaunchPlan {
            format: ml_exp_core::baremetal::LAUNCH_FORMAT.into(),
            job_name: "r1--attempt-001".into(),
            submission_marker: "ml-exp-sub-00000000000000000000000000000001".into(),
            image: "mindspeed-mm:v26.2.0".into(),
            image_id: image_id.clone(),
            npus: 1,
            cpus: 8,
            memory_gb: Some(32),
            walltime_seconds: 600,
            mount_root: "/mnt/share/ml-exp".into(),
            run_dir: runs.into(),
            attempt_dir: format!("{runs}/attempts/attempt-001"),
            attempt_sha256: image_id.clone(),
            worker_path: "/mnt/share/ml-exp/delivered/bin/workers/aaa".into(),
            worker_sha256: Some(image_id),
            workdir: "/mnt/share/ml-exp/delivered/code/source.0/code".into(),
            dataset_roots: vec![],
            command: vec!["/bin/true".into()],
        };
        Self {
            temporary,
            cfg,
            plan,
        }
    }
    fn file(&self, name: &str) -> PathBuf {
        self.temporary.path().join("docker").join(name)
    }
    fn submit(&self, run: &str) -> io::Result<String> {
        std::fs::write(self.file("run"), format!("{run}\n")).unwrap();
        submit(
            &self.cfg,
            &self.plan.job_name,
            &self.plan.submission_marker,
            self.plan.encode().unwrap().as_bytes(),
            &AtomicBool::new(false),
        )
    }
    fn state(&self, job: &str) -> io::Result<String> {
        let row = observe_sacct(&self.cfg, job, &AtomicBool::new(false))?;
        Ok(row.split('|').nth(4).unwrap_or_default().to_owned())
    }
    fn free(&self) -> Value {
        capacity(&self.cfg, &AtomicBool::new(false)).unwrap()["resources"]["gpus"]["unallocated"]
            .clone()
    }
}

#[test]
fn a_docker_that_does_not_answer_leaves_a_running_job_running_and_its_device_leased() {
    let host = Host::new();
    let job = host.submit("running 0").unwrap();
    std::fs::write(host.file("down"), b"").unwrap();
    assert!(host.state(&job).is_err());
    assert_eq!(host.free(), 0);
    assert!(cancel(&host.cfg, &job, &AtomicBool::new(false)).is_err());
    std::fs::remove_file(host.file("down")).unwrap();
    assert_eq!(host.state(&job).unwrap(), "RUNNING");
    assert_eq!(host.free(), 0);
    // Docker's own word that the container is gone still ends the job.
    std::fs::remove_file(host.file("ml-expd-job-100001")).unwrap();
    assert_eq!(host.state(&job).unwrap(), "CANCELLED");
    assert_eq!(host.free(), 1);
}

#[test]
fn a_container_that_started_although_docker_run_failed_is_a_job_like_any_other() {
    let host = Host::new();
    let job = host.submit("running 1").unwrap();
    assert_eq!(host.state(&job).unwrap(), "RUNNING");
    assert_eq!(host.free(), 0);
}

#[test]
fn a_failed_start_leaves_no_container_and_no_lease() {
    let host = Host::new();
    assert!(host.submit("created 125").is_err());
    assert!(!host.file("ml-expd-job-100001").exists());
    assert!(host.submit("absent 125").is_err());
    assert_eq!(host.free(), 1);
    assert_eq!(host.submit("running 0").unwrap(), "100003");
}

#[test]
fn a_new_job_removes_finished_containers_some_days_old_and_no_others() {
    for (days, removed) in [(1, false), (5, true), (30, false)] {
        let host = Host::new();
        let job = host.submit("exited 0").unwrap();
        assert_eq!(host.state(&job).unwrap(), "COMPLETED");
        {
            let (dir, _lock) = lock_state(&host.cfg, false).unwrap();
            let mut state = read_state(&dir).unwrap();
            let created = OffsetDateTime::now_utc() - Duration::from_secs(days * 86_400);
            state.jobs.get_mut(&job).unwrap().created_at = created.format(&Rfc3339).unwrap();
            write_state(&dir, &state).unwrap();
        }
        host.submit("running 0").unwrap();
        let container = host.file(&format!("ml-expd-job-{job}"));
        assert_eq!(!container.exists(), removed, "{days} days");
        assert_eq!(host.state(&job).unwrap(), "COMPLETED");
        assert!(host.file("ml-expd-job-100002").exists());
    }
}
