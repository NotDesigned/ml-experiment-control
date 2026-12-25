# Deploy and maintain the service

API users start with the [quickstart](api-quickstart.md). This page is for the
operator of a Linux x86_64 deployment and summarizes the order of work. The
[native deployment guide](native-deployment.md) has the
configuration shapes. Templates contain placeholders and disabled mutations;
copying them alone does not produce a runnable GPU service.

## Components and layout

| Component | Access it needs |
|---|---|
| `ml-expd-rs` daemon | Dedicated service account, writable registry and Run roots, API token; selected backend/store credentials for training |
| Reverse proxy | Terminates public HTTPS and forwards to the loopback daemon |
| Optional image builder | Private socket, registry push auth; a separately configured PAI CPU DSW or local Docker/BuildKit. Separate Python process; see [below](#image-builder) |
| Slurm | Pinned SSH to a networked gateway, `ml-exp-worker-rs` helper, Slurm/Apptainer, shared storage, registry pull auth |
| PAI DLC | Access key file, workspace/quota, personal CPFS/role, registry pull auth, private OSS prefix |
| Optional W&B | Separate interpreter with the official SDK, private API key file |

Keep one daemon writer per registry. The examples use this layout:

```text
/opt/ml-exp/          ROOT: bin/, deployment.json, the builder's Python environment
/etc/ml-exp/          private server, reads, backend and builder configuration, credentials
/var/lib/ml-exp/      registry/ and builder/
/srv/ml-exp/          approved Project files and Run roots
/run/ml-exp-builder/  the builder's private socket
```

Adjust the [API](../rust/deploy/ml-expd.service) and
[builder](../rust/deploy/ml-expd-builder.service) systemd examples so their binary,
writable and read-only paths match. They install nothing by themselves. The API runs
as the service account. The builder runs as root, because the daemon only accepts a
socket owned by `builds.peer_uid`, which is 0 in the examples. Do not relocate backend
datasets or checkpoints when rearranging program files.

## Install a native release

From the [latest release](https://github.com/NotDesigned/ml-experiment-control/releases/latest),
download `SHA256SUMS` and `ml-expd-native-X.Y.Z-x86_64-unknown-linux-gnu.tar.gz`,
verify the archive's hash, and extract it. The bundle contains `bin/` (`ml-exp`,
`ml-expd-rs`, `ml-exp-worker-rs`), `deploy/` examples and
the install tool, `python/` (the image bridge sources), `README.md`, `ACCEPTANCE-STATUS.md`,
`native-release.json` and `release-info.json` (source commit and bridge hashes). It
contains no secrets and creates no service. No compiler or Python is needed to run
these binaries.

The server and client target requires glibc 2.34 or newer. The worker is statically
linked with musl so it does not depend on the training image's glibc. Install
clients separately on client machines; see the [quickstart](api-quickstart.md).

## Configure

Copy [server.example.json](../rust/deploy/server.example.json),
[reads.example.json](../rust/deploy/reads.example.json) and
[project.example.json](../rust/deploy/project.example.json) to the configured
paths, and create the empty Run directory. All paths are absolute. Replace every
placeholder. This minimum serves the API and source import with no backend
credential, builder or object store.

Create the API token as a regular file owned by the service account, mode 0600 or
0400, with at least 32 non-whitespace random characters, without printing it to
shared output. Distribute it privately. There is no per-user or per-project RBAC.
All native credential files follow the same ownership and mode rule.

The daemon binds loopback only and refuses anything else. Terminate TLS in a
reverse proxy that preserves `Authorization` and the API prefix,
using a certificate the [client trusts](configuration.md#connection-errors).

Run these as the service account that will own the stores:

```sh
ml-expd-rs --config /etc/ml-exp/server.json --check
ml-expd-rs --config /etc/ml-exp/server.json --initialize
ml-expd-rs --config /etc/ml-exp/server.json
```

`--check` reads local configuration, credentials and Project definitions. It sends
no provider request, and `provider_connectivity_checked=false` is deliberate.
`--initialize` creates all selected stores in a completely new registry, with no
provider jobs. It refuses an existing or partial registry and never repairs, resets
or deletes one. **Never initialize a registry over existing state.** Ordinary
startup does not initialize missing stores.

`--initialize` also refuses a Project run root that is not empty, with
`project_run_root_not_empty`, because a new registry would discover what it holds.

## First install

On a new host, `deploy/deploy_native.py --first-install` does the commands above for
you. Create what it cannot, as above: the service account, its directories, the
configuration files, the API token, the Run directory and the installed API unit.
Then write `ROOT/deployment.json` ([example](../rust/deploy/deployment.example.json)).
`cloud_config` must name an existing file, because the tool pins the worker there.
`client_config` must name a file that tells the tool where the API answers and which file
holds its token, because the tool asks `/api/health` whether the release runs:

```json
{"url": "http://127.0.0.1:18765", "token_file": "/etc/ml-exp/api-token"}
```

An API-only host can use a `cloud_config` holding `{}`. With no `builds` block the tool
needs no builder: it neither runs `python` nor reads `builder_config` nor touches
`builder_unit`, so those three settings may name things that do not exist yet. It still
copies the bridge sources to `python_site_packages`. To add builds later, follow
[Image builder](#image-builder). With a `builds` block, set up the builder's
interpreter, configuration and unit first, because the tool checks `builder_config`
with the new bridge under `python` and refuses if that fails.

```sh
python3 deploy/deploy_native.py --root /opt/ml-exp --version X.Y.Z --first-install          # verify only
python3 deploy/deploy_native.py --root /opt/ml-exp --version X.Y.Z --first-install --apply
```

It refuses unless ROOT has no `bin/ml-expd-rs`, `previous/` or `DEPLOYED.json`. It
verifies every hash in the bundle, runs `--check`, and with `--apply` runs
`--initialize`, installs, sets `builds.worker_sha256` to the bundled worker, starts the
API unit (and the builder unit when `builds` is configured), waits for `/api/health` to
report the version and writes `ROOT/DEPLOYED.json`.
Started as root, it runs the server as the API unit's `User=`, so the stores belong to
the service account; it refuses if the unit names none.

A refused `--check` or `--initialize` leaves ROOT empty, so correct the cause and
repeat. There is nothing to roll back to, so a failed health check stops the units and
leaves the release installed and the registry initialized. Correct the cause and start
the units by hand, then run the ordinary `--apply` below to record the release.

## Upgrade a release

`deploy/deploy_native.py` in the bundle upgrades a server it installed. It needs only
the system Python and reads `ROOT/deployment.json`
([example](../rust/deploy/deployment.example.json)), which names the units, private
configuration files, builder state and publisher locks. It expects `ROOT/bin/` for
the executables and installs the bridge into the builder's `python_site_packages`.

```sh
python3 deploy/deploy_native.py --root /opt/ml-exp --version X.Y.Z          # verify only
python3 deploy/deploy_native.py --root /opt/ml-exp --version X.Y.Z --apply
python3 deploy/deploy_native.py --root /opt/ml-exp --rollback
```

Always run the copy from the bundle being installed.

Without `--apply` it changes nothing. It verifies every hash in the bundle, runs the
new `ml-expd-rs --check` against the live configuration, runs the new bridge's
`--check` against `builder_config` with the builder's interpreter when `builds` is
configured, and refuses a downgrade or an active build (a builder
holds `<identity>.lock` for the whole build). Also confirm that no transfer or
submission you care about is mid-request; the tool does not inspect those.

The builder refuses any configuration key it does not know, and `/api/health` does not
cover the builder, so this check is what stops a bad key before it stops builds. Run
the tool without `--apply` first and resolve anything it refuses.

**Before upgrading to a release without the ACR fallback:**

1. Add `builder_config` to `ROOT/deployment.json`, naming the file the builder unit
   loads with `--config`. The tool refuses a `deployment.json` without it.
2. Remove `acr_fallback`, with its `git_repository`, `wait_seconds` and `prefer`, from
   that file. No other key changes. Doing this first is safe: the installed release
   then publishes straight through the DSW. The builder reads the file when it starts,
   so the upgrade's restart applies the change.
3. If you set `prefer: true` to avoid an unavailable DSW Docker engine, make that engine
   work or set `publisher` to `buildkit`, because nothing falls back any more. An ACR
   registry remains usable as the configured `repository`. A leftover `.acr.json` in
   the builder state is never read.

With `--apply` it stops the API and requires exit status 0, looks for an active build once
more, stops the builder, takes the publisher locks that exist (a
missing one means no publisher has run, and is not created), keeps the installed files in
`ROOT/previous/`, replaces them, keeps the
new worker in `ROOT/workers/` under its hash, sets `builds.worker_sha256` to it and
`builds.worker_store` to that directory, and starts both services. If
the API does not report the new version on `/api/health`, it restores the previous
files and worker hash and restarts them. On success it writes `ROOT/DEPLOYED.json`
with the version, source commit and hashes; read that file to learn what is running.

`--rollback` brings back the release in `ROOT/previous/`, also when the installed one
crashes at every start. First it runs that release's `--check`, and the builder's, against
the configuration it will find, and changes nothing if they refuse, for example because a
key is new since then. `cloud_config` keeps every change made since the deploy, apart from
`builds.worker_sha256` and `builds.worker_store`, which return to what they were. The file as
it was before the deploy is `ROOT/previous/cloud_config.json`; copy it back yourself if you
want it. A running image build stops a rollback too, unless you add `--interrupt-builds`:
then that build is lost.

The tool replaces programs only. It does not touch registries, Runs, Attempts,
provider jobs or remote Slurm helpers, and rollback restores no database. A Slurm
backend with a [delivery root](slurm.md#delivered-worker-and-code) needs no helper
uploaded by hand: at its next submission or dataset upload the server places the new
worker under `delivery.root/bin/workers/` by its hash and makes `ssh.helper_path` that
worker. Without a delivery root, copy the bundle's `ml-exp-worker-rs` to `ssh.helper_path`
on the gateway yourself, as before. New builds
embed the new worker. On Slurm they get new Runtime identities. On PAI they
do not, so an environment is not rebuilt, and each new Run freezes the new worker and
downloads it when it starts ([details](builds.md#the-worker-and-upgrades)); the first release
with this still builds each environment once more. Existing Runtimes and images keep their
frozen worker. One deployment runs at a time (`ROOT/.deploy.lock`).

Never delete `ROOT/workers/`, nor a Slurm `delivery.root/bin/workers/` or `delivery.root/code/`:
a queued job or a retry fetches the worker its Run froze from there, and without it fails before training with `WORKER_BINARY_UNAVAILABLE`. It grows by one
worker, about 8 MiB, per release, and a damaged file is replaced at the next deployment of that
worker. An earlier server does not read a Runtime built on the new identity, or a preparation
frozen with it, so `--rollback` past this release refuses while any exist, and names the files
to remove. Runs on those Runtimes are then unreadable to it. Automatic rollback on failed health
is not affected: a release that never became healthy made none.

## Add a backend to an installed service

A start opens the store of each configured part and never makes one, and `--initialize`
refuses a registry that exists. Before you add `cloud_config`, the first of
`submission_config` and `baremetal_config`, or `administration: true` to the deployment file
of an installed service, make its store once, as the service account:

```sh
ml-expd-rs --read-config /etc/ml-exp/reads.json --initialize-cloud-submissions
ml-expd-rs --read-config /etc/ml-exp/reads.json --initialize-submissions      # Slurm and bare metal
ml-expd-rs --read-config /etc/ml-exp/reads.json --initialize-administration
```

Each creates only its own store and contacts no provider. Then add the setting, run
`--check`, which names a store that is still missing, and restart.

## Enable training after source import

A successful source import completes code registration. The **service operator**
prepares the rest in this order; researchers only need the API connection and an
experiment file.

1. **Choose one backend and its persistent storage.** Add it through
   [the matching example](configuration.md#enable-only-the-backends-you-use) and
   [make its store](#add-a-backend-to-an-installed-service), with
   credentials, shared data/Run paths and pull authorization. Follow its
   [Slurm](slurm.md) or [PAI](pai.md) preconditions.
   Confirm the compute nodes can access those paths; API access alone does not
   prove this. Slurm helpers must be installed and their stores initialized once on
   the gateway; enabling an executor installs nothing remote.
2. **Configure results and worker callbacks.** Cloud backends need `exchange` with
   a public HTTPS URL that workers can reach and a private signing key of at least
   32 random bytes, plus `artifacts` for the private object prefix. On PAI the same
   prefix also keeps new Runs' checkpoint copies, which are not temporary: do not put
   an expiry lifecycle rule on `PREFIX/checkpoints/`, and keep bucket versioning off
   (never enabled or suspended). A `collector` lets the server
   purge ended Attempts' `state/` from CPFS once those copies are verified; tune it with
   [`checkpoint_archive`](configuration.md#checkpoint-copies-and-the-state-purge).
3. **Prepare the image builder and registry.** See [image builder](#image-builder).
   Slurm may instead use an existing trusted Runtime receipt or the cloud builder's
   `slurm` materializer map. Verify that a bounded build reaches READY and that the
   selected backend can read its digest.
4. **Enable training deliberately.** Set finite resource limits, then `enabled` and
   `allow_run_creation`, and optionally `polling`. Cloud Run creation also needs
   `exchange`, because every worker fetches its launch package through it; `--check`
   refuses the combination without it. Run `--check` again, restart, and read
   `ml-exp get /api/readiness` from a client.
5. **Validate one bounded experiment.** The researcher uses the
   [experiment flow](api-quickstart.md#run-a-repository), then checks progress, a
   checkpoint restore and downloaded result hashes with the operator. Expand to
   larger or batch workloads after that acceptance.

Client users do not need backend SDKs, cloud credentials or server settings.

## Image builder

Builds are optional and run in a separate private process, the narrow Python bridge
kept in `server/src/ml_exp_server`. The bundle carries its sources, but its
interpreter and third-party dependencies are outside the bundle, and it is the only
part of this deployment that needs them. It is started as
`python -m ml_exp_server.image_builder --config CONFIG`; see the
[unit example](../rust/deploy/ml-expd-builder.service) and the
[bridge notes](acceptance-status.md#builder-and-worker-contracts).

Create the interpreter that `python` in `deployment.json` names, from the pinned list in
the bundle. The bridge cannot be imported without it. `python_site_packages` must be
that interpreter's own directory, so match the version in the path.

```sh
python3.11 -m venv /opt/ml-exp/image-effects
/opt/ml-exp/image-effects/bin/pip install -r deploy/image-bridge-requirements.txt
```

In the cloud configuration, `builds` sets the builder `socket`, its `peer_uid`, the
`worker_sha256` of the exact native worker, and `worker_store`, the directory of workers
named by their hash that jobs fetch from. Without `worker_store`, new Runtimes name their
worker and are rebuilt on each upgrade, as they were before. Configure the publisher itself
following [builds](builds.md). The default builds on a CPU PAI DSW and pushes to the
configured registry; local BuildKit is the alternative. The daemon has no Docker
socket access. Build push credentials are separate from training pull credentials:
a builder login does not authorize a backend to pull.

After changing the worker or bridge, exercise a real build through the running
daemon. Updating a source checkout does not update what the service loads.

## Optional W&B

Point `tracking_config` in the deployment file at a private JSON file with
`schema_version` 1, `python` (an interpreter that has the official `wandb` SDK),
`api_key_file`, and optional `entity`, `project` and `enabled`. Platform metrics
work without it. See [W&B](wandb.md).

An optional `mlflow` block in the same file publishes to an MLflow tracking server
as well, or instead when the W&B fields are left out. See [MLflow](mlflow.md).

## Verify

Verify as the service account and through the public HTTPS endpoint:

1. `--check`, then `ml-exp check` for health and authentication.
2. `ml-exp backend` for the published catalogue.
3. A bounded source build through READY and its remote digest.
4. Only with explicit resource authorization: a small real run, checkpoint restore
   and downloaded file hashes on each intended backend.

A CPU run, successful submit or queue entry does not validate GPU training. Do not
claim queue ETA or free cards without provider evidence. Current acceptance limits
are in the [acceptance status](acceptance-status.md).

`GET /api/readiness` reports `api`, `training`, `checks`, `backends`
and `submission_available_backends`. It sends no provider request. Configuration
permission, cached provider connectivity and recorded GPU acceptance are separate
fields. `training=INCOMPLETE` remains until acceptance evidence exists; that does
not by itself block submission. `GET /api/observer` reports local background observer
state.

## Clean start

This release shares nothing with earlier ones. It reads no earlier registry, Run,
image or client configuration, and it never deletes them: old files stay on disk
unread. To move to it:

1. **Stop what is still running first.** Stop old provider jobs, DSW builders, data
   copies and debug machines through the old service while it can still reach them.
   The new service does not know they exist and cannot stop them.
2. **Use fresh roots everywhere.** A new ROOT for `--first-install`, a new
   `registry_root` and Run roots, new provider `run_root` and `data_root` paths and
   artifact `prefix`, a new Slurm helper root, and a new builder `state_root`.
3. **Generate a new `exchange.signing_key_file`.** Workers launched by the old service
   hold capabilities from the old key, and they must not reach the new one.
4. **Convert Project files to JSON** before the first Run. A YAML Project file is not
   read. A Project file holds exactly `schema_version` (1), `project`, `title` and
   `run_roots`, so remove `controller`, `campaigns`, `metrics_schema` and `base_dir`.
   Runs get new W&B IDs, so they start new W&B runs.
5. **Rebuild Runtime images.** Every image needs the new worker, whose hash
   `--first-install` writes to `builds.worker_sha256`. Pin the same hash wherever you
   configure a Runtime by hand, such as a cloud backend's `worker_sha256`. A Slurm
   `runtimes` entry has no such field: it names the rebuilt image and SIF, and
   `worker.program` is the worker's path inside that image.
6. **Have users run the installer once.** An earlier client cannot read this release's
   manifest, so `ml-exp update` fails closed. Its configuration file is not read either,
   so they run `ml-exp config set` again, with a token file.

A `registry_root` holding the retired `.rust-preview-workspace.json` marker refuses
every command with `registry_predates_clean_restart`, and nothing in it is read or
changed. A deployment or tracking file with a key the release does not know is refused
by `--check` and at startup.

Before relying on a new shared filesystem, run the
[storage probe](../tools/storage_probe/README.md). It establishes whether locks exclude
across nodes, and other facts the code assumes and no test can show.

## Project registration and lifecycle

This is the operator registry for indexing and polling, not a prerequisite
research workflow. The daemon's workspace-local registry selects projects to index
and poll. Each record binds a stable identity to an absolute JSON Project file on the
daemon host (see the [example](../rust/deploy/project.example.json)), lifecycle,
source, timestamps and operator reason. A research question is not required or
loaded.

Set optional `"projects_root"` in `reads.json` (an existing private absolute directory
distinct from `registry_root`) to let authenticated clients create managed projects under
`<projects_root>/<project>/` via `POST /api/projects` (`ml-exp project create <PROJECT>`)
or automatically on `ml-exp submit`. Without `projects_root`, only operator-configured
entries in `reads.json` can be registered via `ml-exp project register <MANIFEST_PATH>`.
Source import uploads to an active Project.

The authored file holds exactly `schema_version` (1), `project`, `title` and `run_roots`;
any other key is refused. Registry removal does not delete that file, source, Runs,
Attempts, datasets or artifacts, and never stops scheduler jobs.

### States

| State | Live indexing/collection | Allowed next states |
|---|---|---|
| ACTIVE | Enabled, subject to policy | PAUSED, ARCHIVED |
| PAUSED | Disabled | ACTIVE, ARCHIVED |
| ARCHIVED | Disabled; retained as history | PAUSED |

Archive requires a reason. Restore first returns to PAUSED, then explicit resume
enables ACTIVE collection. Pausing/archiving does not cancel a running job; issue
an exact-Attempt cancel separately when intended. Each workspace has its own
registry; do not run two live collectors against the same project without a
controller designed for it.

### Routes

Send the normal auth header and use the installed OpenAPI request bodies:

```text
GET  /api/project-lifecycle
POST /api/project-lifecycle/register
POST /api/project-lifecycle/PROJECT/pause
POST /api/project-lifecycle/PROJECT/resume
POST /api/project-lifecycle/PROJECT/archive
POST /api/project-lifecycle/PROJECT/restore
POST /api/project-lifecycle/PROJECT/unregister
POST /api/project-lifecycle/unregister-all
```

These operations are separately policy-gated. Unregister only changes registry
membership; it is not asset cleanup. Registration checks configured allowed
roots, regular files and protected paths. Project imports and reviewed writes
have their own durable transaction/recovery rules; do not edit managed immutable
Run files to bypass them. Registration executes no project code.

See the [API resource reference](http_contract.md#discover-import-and-build) for
managed imports.

## Maintenance and recovery

The registry's SQLite stores include `actions/` and `tracking/outbox.sqlite`. Back
up live SQLite with its backup API, or take a stopped-service copy including WAL.
Verify backups in isolation and record the matching program version and
configuration digests. Never restore an old database over newer production state:
recovery must account for frozen worker contracts and state written by newer
versions, and an old release is not an automatic rollback target.

Registry images and backend datasets and state need explicit retention. There is no
global Docker prune or automatic backend storage cleanup. Reviewed removal of outputs, persistent
state or checkpoints uses [administrative maintenance](resource-deletion.md), enabled
with `administration: true`. Record exact versions and verification privately; these
docs are not a list of live jobs. Known defects and unimplemented recovery
capabilities are in [recovery](recovery.md).

Treat API disk, DSW build storage and Slurm shared storage as distinct
capacity domains, and check each one's actual write, quota and inode state. Freeing
an API-side transfer does not free backend training-state generations.

## Source storage

The native registry stores one sealed file per SHA-256 and executable mode in
`source-revisions/objects-v1/<prefix>/<sha256>.<r|x>.<replica>`. Extra replicas
are only needed at the filesystem hard-link limit. The project revision keeps
a derived `objects.json` listing and a read-only `tree/` of hard links. Directories
(including empty ones) are private to each revision. The original tree digest
still proves the whole source, including paths, bytes and executable bits.
Neither the builder nor workers need to interpret the object store. The index
is outside the build context. Receipts and Run bindings are unchanged.

Keep the entire source namespace on one filesystem supporting hard links,
and use a backup tool that preserves them. Count allocated space for the
namespace once with `du -sh`, without counting links multiple times. Never
modify an object or tree in place, including chmod. A shared inode affects
every referencing revision. Recover damaged data from verified backups.
Do not delete objects based on a scan of Run references or link counts while
imports are in flight.

Run the commands as the service account. Use the configured registry root,
not the source subdirectory. The first command is read-only. Check for adequate
free space for new directories and indexes alongside the original snapshots.
The migration uses Linux atomic directory exchange on the same filesystem.

```sh
ml-expd-rs migrate-sources --registry "$REGISTRY" --dry-run
ml-expd-rs migrate-sources --registry "$REGISTRY" --apply
ml-expd-rs migrate-sources --registry "$REGISTRY" --dry-run
```

Apply verifies each revision before and after linking, then exchanges the
sealed directories under the publication lock. It never rewrites an archive
receipt or changes a source ID. Existing readers can finish against the old
directory at the hidden sibling `.retired-v1-<source_id>`. An interrupted apply can be rerun and verified
revisions are skipped. Check that `legacy` is zero. The byte totals are logical
file sizes and exclude directory entries, metadata and block rounding.

After readers from before the exchange have drained, release the superseded
directories. Restarting the API and builder after migration also drains
those readers. Pruning verifies each active tree, its manifest and object links
before removing the corresponding retired copy. It does not remove any active
revision. A stopped prune can be rerun.

```sh
ml-expd-rs migrate-sources --registry "$REGISTRY" --prune-retired
ml-expd-rs migrate-sources --registry "$REGISTRY" --dry-run
```
