# Environment variables

Every `ML_EXP*` variable that the programs read or set. `tools/check_repo.py`
refuses a variable in the source that no document names.

## Set by a user of the client

| Variable | Effect |
|---|---|
| `ML_EXPD_CLIENT_CONFIG`, `ML_EXPD_API_URL`, `ML_EXPD_API_TOKEN`, `ML_EXPD_API_TOKEN_FILE`, `ML_EXPD_PROXY`, `ML_EXPD_USE_SYSTEM_PROXY` | Connection settings; see [configuration](configuration.md) for their order |
| `ML_EXPD_PIN_VERSION`, `ML_EXPD_AUTO_UPDATE`, `ML_EXPD_NO_UPDATE_CHECK` | Client updates; see [configuration](configuration.md) |
| `ML_EXPD_FEEDBACK` | `0` disables automatic reports |
| `ML_EXP_GROUP` | Default group of `submit` and `ps` |
| `ML_EXP_ALLOW_OFFLINE` | `1` lets `submit` continue when the executor's gateway is unreachable |
| `ML_EXP_ALLOW_LOW_STORAGE` | `1` lets `submit` continue when the executor's storage is almost full |

## Set for a submission or in a job

A job can read these. Set only `ML_EXP_AGENT_REQUIREMENTS` yourself, with `--env`.

On PAI and on agents the machine sets `CUDA_VISIBLE_DEVICES`, `NVIDIA_VISIBLE_DEVICES` and
`NVIDIA_DRIVER_CAPABILITIES`, so `--env` refuses them. `--env LD_LIBRARY_PATH=...` replaces
the value of the image.

| Variable | Meaning |
|---|---|
| `ML_EXP_MOUNT_<ALIAS>` | Path of a Run mounted with `--mount-run` |
| `ML_EXP_SHARED_<ALIAS>` | Path of a shared dataset or of a mounted OSS directory |
| `ML_EXP_PATH_PREPEND` | Directories the worker puts before `PATH` on a prebuilt runtime, from the `path_prepend` setting |
| `ML_EXP_AGENT_REQUIREMENTS` | Requirements file that an agent installs over its host environment, instead of `requirements-agent.txt` |
| `ML_EXP_HEARTBEAT_PATH` | File to touch so `--stall-timeout` sees progress |
| `ML_EXP_STALL_TIMEOUT_SECONDS` | The Run's stall timeout |
| `ML_EXP_DRAIN_GRACE_SECONDS`, `ML_EXP_WALLTIME_SECONDS` | The Run's drain grace and time limit, when a drain grace is set |
| `ML_EXP_METRICS_FILE`, `ML_EXP_METRICS_LOCK` | Files that the [Python SDK](metrics.md) writes and locks |
| `ML_EXP_EXECUTOR_KIND` | `agent` for a Run or `exec` command on an agent |
| `ML_EXP_AGENT_EXECUTOR` | The agent executor of a Run |
| `ML_EXP_SCRIPT` | Path of the script passed to `ml-exp exec` |

## Set on an agent machine

| Variable | Meaning |
|---|---|
| `ML_EXP_SERVER` | Server URL, like `--server` |
| `ML_EXP_AGENT_TOKEN` | The agent's token |
| `ML_EXP_AGENT_TPU_MODEL` | TPU model, like `--tpu-model` |

## Set by an operator

| Variable | Meaning |
|---|---|
| `ML_EXPD_HIDDEN_EXECUTORS` | Executors left out of default listings; see the [usage guide](../rust/README.md#client-configuration) |
| `ML_EXP_PAI_CONFIG` | Private PAI configuration; see [PAI](pai.md) |

## Internal

The programs set these for each other. Do not set them.

| Variable | Used by |
|---|---|
| `ML_EXPD_UPLOAD_TOKEN`, `ML_EXPD_BOOTSTRAP_TOKEN`, `ML_EXPD_WORKER_BOOTSTRAPPED` | Start of a cloud worker |
| `ML_EXP_PACKAGE_TOKEN`, `ML_EXP_AGENT_PACKAGE_TOKEN` | A worker process that fetches a package |
| `ML_EXP_USE_PROXY` | Workers that an agent starts with its proxy setting |
| `ML_EXP_AGENT_DEADLINE_UNIX` | An upgraded agent, which keeps the end of the session of its machine |
| `ML_EXP_AGENT_EPHEMERAL` | A job on an agent whose machine does not persist |
| `ML_EXPD_BAREMETAL_CONFIG` | The bare-metal scheduler commands |
| `ML_EXPD_BACKFILL` | A marker in the output of the Slurm queue query |
| `ML_EXP_AGENT_PATH_PREPEND` | Older Runs; hidden when a specification is shown |
| `ML_EXP_ATTACH_EVAL_ARGV_JSON`, `ML_EXP_ATTACH_EVAL_RUN`, `ML_EXP_ATTACH_EVAL_ATTEMPT`, `ML_EXP_ATTACH_EVAL_CKPT_HINT`, `ML_EXP_SLURM_EVAL_SOURCE` | The wrapper that `attach-eval` starts |
