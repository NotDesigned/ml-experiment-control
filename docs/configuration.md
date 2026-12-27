# Connection and backend configuration

## Client: connect to an existing service

Install the standalone `ml-exp` client on the researcher's computer; see the
[quickstart](api-quickstart.md#install-and-connect). It needs no Python, Docker,
SSH or cloud SDK. The operator supplies the API base URL and a private API token.

```sh
ml-exp --url https://api.example/ml-expd config set --token-file /private/client.token
ml-exp config show           # URL, token file path and whether auth is configured
ml-exp check
```

`config set` saves the URL and a reference to the token file; the token itself is
not copied or passed on a command line. `config show` never prints the token and
neither command contacts the API. On POSIX systems give the token file's directory
mode 0700 and the file mode 0600. Windows credential files must allow only the
current user, SYSTEM and local Administrators.

Settings are saved in `ml-exp/client.json` under `$XDG_CONFIG_HOME`, or under
`.config` in your home directory (`USERPROFILE` on Windows). Keep this file, token
files, client state and downloads outside uploaded source.

| Setting | Selected by | Precedence |
|---|---|---|
| Configuration file | `--config PATH`, `ML_EXPD_CLIENT_CONFIG` | Flag, then environment, then the default path |
| API URL | `--url`, `ML_EXPD_API_URL`, saved `url` | In that order |
| Token | `ML_EXPD_API_TOKEN` or `ML_EXPD_API_TOKEN_FILE`, saved token file | Environment overrides saved; setting both variables is an error |
| Outbound proxy | `--proxy`, `ML_EXPD_PROXY`, `ML_EXPD_USE_SYSTEM_PROXY`, saved `proxy` / `use_system_proxy` | Flag > env > saved; defaults to direct (`.no_proxy()`) |

Saved credentials are bound to their normalized URL: selecting a different URL
without explicit environment credentials fails before any request. A saved state
file binds recovery to its original server and contains no API token. URLs must be
HTTPS, or HTTP to loopback; embedded credentials, queries and fragments are
rejected. The client follows no redirects, ignores ambient proxy settings by
default, and does not retry requests automatically.

### Outbound proxy (opt-in)

By default, `ml-exp` ignores ambient `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY`
variables so an unintended shell proxy cannot intercept API tokens. When your host
needs a proxy to reach the control-plane API or GitHub releases (`ml-exp update`),
opt in explicitly:

```sh
# Persist an explicit HTTP/HTTPS/SOCKS5 proxy (password is redacted in `config show`)
ml-exp config set --proxy http://127.0.0.1:7897
# Or socks5h://127.0.0.1:7897

# Or opt in to standard shell proxy env vars (HTTPS_PROXY / HTTP_PROXY / ALL_PROXY / NO_PROXY)
ml-exp config set --use-system-proxy true
# Equivalent shortcut:
ml-exp config set --proxy system

# Per-command overrides (also via ML_EXPD_PROXY / ML_EXPD_USE_SYSTEM_PROXY=1)
ml-exp --proxy socks5h://127.0.0.1:7897 check
ml-exp --proxy direct check            # bypass saved proxy for one command
ml-exp config set --proxy direct       # clear saved proxy and return to direct mode
```

* **Traffic split**: Configured proxies apply to control-plane API calls and `ml-exp update` (including background release checks). Signed object-storage transfers (OSS dataset uploads and result archive downloads) **always connect directly** without proxy credentials so large transfers are never detoured through a proxy.

`ml-exp update --check` looks for a newer stable native release. `ml-exp update`
installs the highest one after checking hash, platform and version, and refuses an
automatic downgrade. `ml-exp update --version X.Y.Z` selects an exact version. An
update never changes connection defaults or a server installation.

## Agent sessions and feedback

Invoke `ml-exp session-start` only at SessionStart. Forward nonempty stdout to
the agent as additional context. With `--json`, forward the `context` field.
Successful checks are cached for 24 hours in the client configuration directory.
Concurrent checks share a lock. Updates use the existing release verification
and atomic replacement. The newly installed binary supplies `changelog --since`
for the previous version. Other commands can warn about server compatibility
without installing anything or replaying a command. Use separate installations
for concurrent experiments requiring independent version pins.

- Set `ML_EXPD_PIN_VERSION=1` to block both automatic installation and explicit
  `update` writes. Read-only `update --check` remains available.
- Set `auto_update = false` in ml-exp.toml or `ML_EXPD_AUTO_UPDATE=0` to skip
  session installs. `ML_EXPD_NO_UPDATE_CHECK=1` also suppresses release notices.
- The authenticated health response declares inclusive `client_versions.min`
  and `client_versions.max`. A client outside that range warns on the first response.
  `submit` stops before it sends anything only when the client is older than the minimum.
  A client newer than the server goes on, since the server refuses what it does not know.

```sh
ml-exp feedback "Resume needed a second manual lookup" --kind friction --run demo/train
ml-exp feedback "Add an executor filter" --kind suggestion
ml-exp feedback --list --json
```

Reports are visible to users of the same authenticated ml-expd API. A report
contains its kind, sanitized message, client version and optional command name,
executor and run. The server groups reports by kind, command and normalized
message, retaining the latest context, count and first/last Unix timestamps.
Use the returned `FB-` ID in the release notes when a fix ships. The private
registry file is capped at 4 MiB. Writes fail explicitly when full.

After the API advertises feedback support, the CLI makes at most one best-effort
report per invocation for nonzero exits, HTTP 5xx or structured BLOCKED results.
It sends only a command name and structured diagnostic codes with available
run context. A rejected command is reported by its cause or by the name of the option,
never by a value. Raw arguments, logs and error bodies are excluded. Failures before
an authenticated response and offline failures may go unreported. Set
`ML_EXPD_FEEDBACK=0` to disable automatic reports. Manual feedback still works.
Never include credentials or private data in free text.

## Repository configuration (`ml-exp.toml` / `pyproject.toml`)

Place an `ml-exp.toml` file (or `[tool.ml-exp]` section in `pyproject.toml`) at the repository root to share project, executor, image, tracking, scheduling, and dataset defaults across all commands (`submit`, `list`, `status`, `logs`, `metrics`, `results`, `data`, `env`, `backend`). `ml-exp` searches upward from the working directory (or `--dir` target) and resolves values in order: **CLI flags > `--file` > `ml-exp.toml` / `pyproject.toml` > `~/.config/ml-exp/client.json`**.

With `ml-exp submit --file` every setting is taken from the first of these that gives it, and
`env`, `data`, `display`, `mlflow` and `wandb` are joined entry by entry. A `[profiles.<name>]` or
`[executors.<name>]` section belongs to `ml-exp.toml`, so the file comes before it as well.
`submit` prints one line that names the settings of `ml-exp.toml` it did not use. Clients
before 0.45.46 took most of them from `ml-exp.toml` instead. There is one exception:
`keep_state = true` in `ml-exp.toml` also holds for a file that says `false`, because state
that was purged cannot be brought back. `args` of `ml-exp.toml` follow the command, wherever
that comes from.

```toml
project = "compute-namespace"      # ML-Expd Project (controls source.*, runtime.*, asset.* cache scope)
wandb_project = "r-gdn"            # Independent W&B project name (defaults to `project` only if unset)
mlflow_experiment = "r-gdn/main"   # Optional MLflow experiment override
executor = "pai-h200"
dockerfile = "Docker/Dockerfile.pai"
allocation = "auto"                # auto | guaranteed | allow_idle | idle_only (PAI; ignored with a note on Slurm)
retry_on_preempt = 5               # 0..20 automatic server-side retries on idle preemption (PAI; ignored with a note elsewhere)
keep_state = false                 # true exempts Runs from automatic CPFS state/ TTL purge
torchrun = false                   # true wraps command in `torch.distributed.run --nproc_per_node=$GPUS`
auto_update = false                # true auto-updates local `ml-exp` binary when newer release exists
gpus = 4
cpus = 32
memory = 128                       # GiB
time = "4h"
min_gpus = 2                       # optional elastic GPU step-down floor
queue_timeout = "5m"               # queue wait before stepping down to `min_gpus`
tracking = "mlflow,wandb"
path_prepend = ["/opt/venv/bin"]   # leads PATH in the job so `python` resolves cleanly
metrics = ["val/loss", "eval/acc"] # default metric keys for `ml-exp list` and `ml-exp metrics`

[env]
OMP_NUM_THREADS = "4"
PYTHONUNBUFFERED = "1"

[data]
fineweb = "@fineweb-edu"

# Optional per-executor overrides (`[executors.<name>]`, `[executors.<name>.env]`, `[executors.<name>.data]`)
[executors.pai-h200]
allocation = "auto"                # uses guaranteed when self-quota has headroom, auto-falls back to allow_idle

[executors.wyd-h200]
gpus = 8
time = "12h"

# Optional reusable task templates (`ml-exp submit my-run --profile train -- --lr 3e-4`)
[profiles.train]
gpus = 4
launcher = "torchrun"              # equivalent to `torchrun = true`
command = ["train.py", "--batch-size", "32"]

[profiles.train.env]
TOKENIZERS_PARALLELISM = "false"
```

Automatic feedback for `submit` distinguishes invalid JSON or a non-object root (`SUBMIT_FILE_INVALID_JSON_OBJECT`) from a file that fails schema validation (`SUBMIT_FILE_INVALID_SCHEMA`). When validation rejects a non-object `run.scheduling`, `run.mlflow` or `run.wandb`, it reports `SUBMIT_SCHEDULING_INVALID`, `SUBMIT_MLFLOW_INVALID` or `SUBMIT_WANDB_INVALID`, respectively. These categories contain no file contents or parser messages.

For Slurm, baremetal and agent executors, `submit` and `submit --preflight` accept an empty `run.scheduling` object in an experiment file. The request omits that object even on a zero-GPU agent with a PAI-only `allocation` inherited from `ml-exp.toml`. An explicit `run.scheduling.priority` still fails validation.

When targeting a Slurm executor, any PAI-only `allocation` (whether from `ml-exp.toml` or CLI `--allocation`) is ignored with a one-line `note:` on `stderr` rather than aborting submission. Only PAI executors retry, continue or enlarge a Run by themselves (Slurm only replaces a queued job with a smaller one, for `min_gpus`): elsewhere a note names `retry_on_preempt` and any `max_continuations`, `target_gpus` or `auto_upscale` from `ml-exp.toml`, and `submit`, `resume`, `retry` and `rescale` refuse `--max-continuations`, `--total-time`, `--target-gpus` and `--auto-upscale`, also from a batch or experiment file. Profiles compose cleanly with `[executors.<name>]` overrides; trailing CLI flags starting with `-` (e.g. `-- --lr 1e-4`) append to the `command` of the experiment file or, without one, of the profile, while an explicit program overrides it.

`ml-exp check` validates the authenticated connection and returns the
server's version, capabilities and source limits. `ml-exp backend` lists executors.
For per-backend submission availability read `ml-exp get /api/readiness`. It makes
no provider request and starts no job. `training=INCOMPLETE` there is acceptance
evidence, not a blocker; inspect `submission_available_backends`. If no backend is
available, the operator follows
[the setup checklist](operator-guide.md#enable-training-after-source-import).

Project/Run IDs, source, executor, resources, inputs, metrics and the GPU-hour
budget belong in the [experiment file](api-quickstart.md#each-step-separately).
`--seconds` bounds client waiting, `walltime_seconds` bounds the remote job. An
expired client wait does not stop a remote task.

W&B is optional and configured on the server; each experiment chooses whether and
where to publish. The service uses one shared API bearer and instance-wide W&B
credentials, without per-user or per-project RBAC. Distribute access accordingly;
see [W&B](wandb.md) and [administrative deletion](resource-deletion.md).

## Connection errors

Errors are one sanitized line on stderr with a nonzero exit code. They do not print
tokens, signed URLs or raw TLS or network exceptions.

| Message begins with | Action |
|---|---|
| `invalid API URL` | Use HTTPS, or HTTP to loopback, without userinfo, query or fragment |
| `invalid API token` | Check the token file's contents |
| `cannot read or write private client configuration` | Check the path, ownership and permissions of the settings or token file |
| `saved credentials belong to a different API URL` | Run `config set` for this URL, or supply explicit environment credentials |
| `HTTP request failed` | Check the address, DNS, certificate, routing and service with the operator. TLS, DNS, refused and timed-out connections all report this |
| `daemon did not provide a valid health document` | The address is not an ML-Expd API of this release, or a proxy altered it |

The client trusts the public WebPKI roots built into it. A certificate from a
private CA is not accepted, and there is no option to disable verification; give
the API a publicly trusted certificate.

A transport failure does not prove that a write was rejected, and it is not
permission to replay one. Inspect saved identities and reconcile uncertain
operations first; see [recovery](recovery.md).

## Server: common services

The service reads one private deployment file, which refers to independently
approved configuration files; see the
[native deployment guide](native-deployment.md) and the
[operator guide](operator-guide.md). A minimal API needs only a token, read
configuration and approved Projects, and can import source without a backend.

Training backend, image builder and storage are separate choices. A Slurm service
can use a local BuildKit publisher without PAI credentials. A DLC service can use
an image from the same builder without enabling DSW. Registry and object-store
credentials are required only for the configured repositories and transfer paths.

## Enable only the backends you use

| Backend | Deployment reference | Example | Provider notes |
|---|---|---|---|
| SSH Slurm/Apptainer | `submission_config` | [slurm.example.json](../rust/deploy/slurm.example.json) | [Slurm](slurm.md) |
| PAI DLC | `cloud_config` | [pai.example.json](../rust/deploy/pai.example.json) | [PAI](pai.md) |

Omitted backends stay disabled, and the examples start with `enabled`,
`allow_run_creation` and polling off. Several cloud backends go in one cloud
file's `backends` list. Executor IDs must be unique across Slurm
and cloud; they are operator-chosen names, not built-in cluster names. Removing an
entry stops offering it for new work, and existing frozen Runs and Attempts keep
their original definition. A cloud file that sets `allow_run_creation` must also set
`exchange`; `--check` refuses it otherwise. Credential file shapes and permissions
are in the [native deployment guide](native-deployment.md).

`ml-exp backend` shows what the service publishes without contacting a provider.
Capacity and quota do not guarantee an allocation.

Private images use Docker `auths` credentials, set per backend with
`registry_auth_file` on PAI and separately on the builder. Base64 in that format is
not encryption. Restrict it to exact registry hosts and keep values outside Git.

### Checkpoint copies and the state purge

A PAI cloud file with `artifacts` and `exchange` makes new Runs copy their registered
checkpoints to OSS and lets the server purge ended Attempts' `state/`
([recovery](recovery.md#checkpoint-copies-and-the-state-purge)). The optional
`checkpoint_archive` block tunes it:

```json
"checkpoint_archive": {"purge_delay_seconds": 900, "automatic_purge": true, "upload_bytes_per_second": 67108864}
```

| Key | Default | Meaning |
|---|---|---|
| `purge_delay_seconds` | `900` | Seconds from the moment every purge condition holds to the automatic purge. `0` purges at once. `run purge-state` never waits |
| `automatic_purge` | `true` | The server starts the purge job itself. `false` leaves only `ml-exp run purge-state`. Either needs the backend's `collector` and `enabled` |
| `upload_bytes_per_second` | `67108864` (64 MiB/s) | The most bytes a second one Attempt's worker sends to OSS, beside training and after. `0` is no limit |

Whether a Run copies checkpoints is frozen in the Run when it is created and does not
change with this file. Omitting `artifacts` stops copies for new Runs only. A Run also
copies only when the worker it freezes declares the capability, which the release's own
worker does; `deploy_native.py` pins `builds.worker_sha256` to that worker when it
installs the server, in the same step.

The bucket under `artifacts` must not have versioning enabled or suspended. Parts are
written with `x-oss-forbid-overwrite`, which OSS ignores on a versioned bucket, so a
copy could then be replaced after it was verified.

Rolling the server back to a release before this one is unsafe once Runs that copy
exist: that release refuses their packages, which carry `checkpoint_archive`, and
cannot purge them. `deploy_native.py --rollback` refuses it and names their
preparations.

Optional capabilities have independent configuration: [image builds](builds.md),
[W&B](wandb.md) and [temporary debug machines](debug-sessions.md). Enabling a
training executor does not enable a debug machine, builder or another backend.
