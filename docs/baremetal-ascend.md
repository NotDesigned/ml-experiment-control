# Bare-metal Docker + Huawei Ascend NPU backend

This backend connects `ml-expd` over SSH to a single bare-metal Linux host running
Docker and Huawei Ascend NPUs (such as an `aarch64` Kunpeng + 8× `Ascend950DT`
node) without requiring Slurm, Kubernetes, or Apptainer.

## How it works

1. **Control plane**: Configured via `baremetal_config` in `server.json` (see
   [baremetal-ascend.example.json](../rust/deploy/baremetal-ascend.example.json)).
   The server reuses the pinned SSH stdio transport, durable Action/Submission
   ledgers, code/worker delivery, dataset staging, metric/checkpoint/artifact
   collection, and background observer loop.
2. **Remote helper (`ml-exp-worker-rs`)**: Deployed on the bare-metal host as a
   static `aarch64` binary with a private `helper.json` containing a `"baremetal"`
   block (see [baremetal-helper.example.json](../rust/deploy/baremetal-helper.example.json)):
   - Parses live `npu-smi info` (detecting unhealthy cards, running external
     processes, and HBM above `hbm_busy_threshold_mb` — default `16384` MB to
     ignore the ~4.8 GB idle firmware reservation on Ascend 950DT).
   - Maintains durable flock-protected NPU leases in `baremetal.state_root`.
   - Reconciles leases against `docker inspect` before allocating NPUs, rejecting
     with `CapacityFull` before `START` if insufficient NPUs are free. The server asks for
     the free NPUs before it claims a submission: with too few it answers HTTP 503
     `EXECUTOR_CAPACITY_FULL`, and the Submission stays `PREPARED` and can be sent later.
   - Launches detached containers (`docker run -d`) with explicit ownership labels,
     `ASCEND_RT_VISIBLE_DEVICES`, host Ascend mounts, and runs
     `ml-exp-worker-rs managed-launch` inside the container.
   - Preserves Ascend/CANN/conda container environment variables (`ASCEND_*`,
     `ATB_HOME_PATH`, `TOOLCHAIN_HOME`, `LD_LIBRARY_PATH`, `PATH`, `PYTHONPATH`,
     `HCCL_*`, `CONDA_*`) while still blocking platform-reserved overrides.
3. **Zero-build prebuilt runtimes**: Bare-metal hosts with large pre-installed
   Ascend images (17–43 GB) register them under `runtimes` with `"prebuilt": true`.
   `ml-exp submit` uploads only the project code (`code_source_id`) and launches
   directly into the prebuilt container with no Dockerfile or image build.

## Operator setup (single Ascend host)

1. Build `ml-exp-worker-rs` for `aarch64-unknown-linux-musl` (or natively on the
   `aarch64` host), record its `sha256`, and copy it to the API server
   (`worker_binary`) and initial host path (`ssh.helper_path`).
2. On the bare-metal host, place `helper.json` (mode `0600`) under shared storage
   (e.g. `/mnt/share/ml-exp/helper.json`, avoiding `/` if disk is tight) and run:
   ```bash
   mkdir -p /mnt/share/ml-exp/runs /mnt/share/ml-exp/datasets /mnt/share/ml-exp/delivered
   chmod 0700 /mnt/share/ml-exp/helper-state /mnt/share/ml-exp/baremetal-state
   /mnt/share/ml-exp/bin/ml-exp-worker-rs slurm-helper --config /mnt/share/ml-exp/helper.json --initialize
   ```
3. On the API server, add `"baremetal_config": "/opt/ml-expd/state/baremetal.json"`
   to `server.json`. If the service has no Slurm backend yet,
   [initialize its store](operator-guide.md#add-a-backend-to-an-installed-service). Verify
   with `ml-expd-rs --config /opt/ml-expd/state/server.json --check`, and restart `ml-expd`.

## Containers on the host

- A job ends only when Docker reports its container as ended or says that it does not
  exist. While Docker does not answer, the job keeps its last state and its NPUs.
- A finished container keeps its log and its writable layer. Each new job removes up to
  two finished containers of jobs that are 3 to 14 days old. Older ones stay. To remove
  every stopped container of `ml-exp`, run
  `docker container prune --filter label=org.ml-expd.job_id`.

## Researcher usage

```bash
# Inspect live Ascend 950DT occupancy and free NPU IDs
ml-exp backend ascend-950dt --refresh

# Submit without a Dockerfile using the executor's default prebuilt Ascend image
ml-exp submit --executor ascend-950dt --npus 1 --time 2h -- python3 train.py

# Or select a specific prebuilt runtime alias
ml-exp submit --executor ascend-950dt --runtime mindspeed-mm --npus 4 --torchrun --time 4h -- train.py
```
