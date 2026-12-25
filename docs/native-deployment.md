# Deploying a native service

Linux x86_64 binaries (including WSL2) are packaged independently of Python.
The server/client release target requires glibc 2.34 or newer. Release workers
are statically linked with musl so a newer build machine does not make them
depend on a newer glibc in the training image. The installer requires
Bash, curl and GNU coreutils; it checks exact release hashes and binary version
before replacing the client. It installs no service and reads no API key.

```sh
bash install-native.sh --version X.Y.Z --prefix "$HOME/.local/bin"
ml-exp update --check
ml-exp update
```

Take the installer and `X.Y.Z` from the [latest release](https://github.com/NotDesigned/ml-experiment-control/releases/latest).
Backend acceptance limits are described in the
[acceptance status](acceptance-status.md).

Server bundles contain the server, client and worker executables,
a hash manifest and [deployment examples](../rust/deploy/server.example.json). Put private
configuration under `/etc/ml-exp/`; token and provider credentials stay
in separate files. A single deployment file refers to approved read, Slurm,
cloud and optional tracking configurations. Omitted backends stay disabled.

For private DLC images, set `registry_auth_file` on the PAI backend itself,
as shown in the PAI example. A builder's registry login authorizes its pushes;
the training transport needs its own reference to the approved pull credentials.
These credentials are injected only into the provider request and never frozen
in a Run, image build context or public status response.

```sh
ml-expd-rs --config /etc/ml-exp/server.json
```

Copy [the Project example](../rust/deploy/project.example.json) to the configured
Project path and create its empty Run directory. Run these commands as the
service account that will own the stores:

```sh
ml-expd-rs --config /etc/ml-exp/server.json --check
ml-expd-rs --config /etc/ml-exp/server.json --initialize
ml-expd-rs --config /etc/ml-exp/server.json
```

`--check` reads local configuration, credentials and approved Project definitions.
It sends no provider request, starts no SDK and initializes no store. Its
`provider_connectivity_checked=false` is deliberate: passing configuration
validation does not establish a working remote connection. `--initialize`
creates all stores selected by this one configuration, with no provider jobs.
It refuses an existing or partially initialized registry. It never repairs,
resets or deletes one. Ordinary startup does not initialize missing stores. A backend or
administration that is added later needs its
[own initialization](operator-guide.md#add-a-backend-to-an-installed-service). On a new host,
[`deploy_native.py --first-install`](operator-guide.md#first-install) runs these
commands as the service account, installs the bundle and starts the units.

Select only the backends needed for this installation:

| Backend | Deployment reference | Credentials and storage |
| --- | --- | --- |
| SSH Slurm | `submission_config`: [Slurm example](../rust/deploy/slurm.example.json) | Pinned SSH config/known_hosts; helper and data helper on the networked gateway; shared Run/data roots |
| PAI DLC | `cloud_config`: [PAI example](../rust/deploy/pai.example.json) | Private PAI access key file, approved quota/CPFS/user role, exact private registry auth, personal OSS prefix |

All IDs, hashes, resource limits, storage paths and accounts in these examples
are placeholders. Replace them with approved values. Backend `enabled`,
`allow_run_creation` and polling start disabled. The examples must not be used
as proof of available resources. Several PAI backends share one cloud file's
`backends` list, with a shared exchange and object store. Executor IDs must be
unique across Slurm and cloud. PAI profiles also require matching credential
`provider` values.

Credential files have these shapes; enter actual values privately, never in a
Project, source archive, experiment file or command argument:

```json
{"provider":"pai","access_key_id":"REPLACE","access_key_secret":"REPLACE"}
```

PAI may additionally specify
`security_token` for temporary credentials. The OSS file uses
`access_key_id`, `access_key_secret` and optional `security_token`, without
`provider`. The exchange signing key is a separate private file of at least
32 random bytes. Its public URL must reach this API over HTTPS from workers.
Native credential files must be owned by the service account with mode `0600`
(or `0400`).
Configuration preflight identifies provider credentials, registry auth, exchange,
object storage, debug and builder configuration failures separately.

Image builds use their own explicitly configured builder socket, native worker
SHA256 and source namespace. Slurm may also use an existing trusted Runtime
receipt, or the cloud builder's `slurm` materializer map to produce its SIF.
New materialization receipts retain the image's source directory; launch plans
use that directory rather than assuming `/workspace`. Private pulls pass the
configured Docker authentication file explicitly to Apptainer. A failed
conversion retains bounded, sanitized process evidence in `build_error`.
Unreported inode counts remain unknown; known byte or inode shortages still
block the operation. A successful preflight does not reserve disk space.
PAI also accepts `resources.gpus: 0` for bounded CPU Runs through the same
preparation, authorization, metric, checkpoint and result flow. Slurm GPU profiles
retain their positive-GPU rule. CPU Runs still require a walltime.

The worker creates its own private Run directories and dataset-cache parents beneath
the already mounted personal CPFS/NAS root, from a storage plan frozen into the Run.
It never creates the mount, changes its permissions or adopts an unmarked cache.
CPU data-copy jobs use the same plan.

The worker executable must run on the chosen image's Linux/libc version.
Slurm gateway helper configuration must use exactly the same `target` as its
server profile; initialize the helper/data stores once on the gateway. Neither
copying these examples nor enabling an executor installs remote helpers.
Choose a partition accepting `sbatch`; some debug partitions allow only direct
`srun`/`salloc`. A later parameter check cannot retroactively prove the outcome
of an earlier uncertain submission, which must retain its original identity.

The [API](../rust/deploy/ml-expd.service) and [builder](../rust/deploy/ml-expd-builder.service) systemd examples install no unit by themselves.
Adjust their approved writable and read-only paths to the actual configuration.
[builder.example.json](../rust/deploy/builder.example.json) configures the builder. Image building may use the separately configured Python effect adapter; its
interpreter/dependencies are outside this native bundle. W&B similarly uses the
optional official SDK process. Neither is required for basic API/client reads.

The tag workflow builds/checks native executables and creates `SHA256SUMS`,
`native-release.json`, individual binaries and a server bundle. A manual workflow
run only packages; publishing requires an exact stable `native-vX.Y.Z` tag.
Neither path restarts production.

## Automatic native releases

On the canonical repository, merge a higher workspace version with matching
Cargo.lock and CHANGELOG.md entries into main. After native-quality passes,
the release job creates an immutable version tag and dispatches native-release.
Unchanged versions skip publication. To retry a failed release, rerun the
failed workflow on its original tag.

On a provisioned host, install the three Python files of `rust/deploy` as root-owned
files in ROOT/tools and the ml-expd-auto-deploy service and timer in
/etc/systemd/system. The service names /opt/ml-expd as ROOT in three places: the hold file,
the path of the tool and `--root`. Change them to the ROOT of this host, which is
/opt/ml-exp in the other examples. Enable the timer with systemctl enable --now
ml-expd-auto-deploy.timer. It reads the public release feed, verifies the
tag, both workflow results, checksums and source commit, and invokes the
existing deployment and rollback tool. After a successful upgrade it replaces its own
files with those of the release. It does not pull source onto the host.
Create ROOT/.hold-auto-deploy to pause new attempts. After a rollback, automatic or not,
a successful manual deployment is required to resume unattended upgrades.
