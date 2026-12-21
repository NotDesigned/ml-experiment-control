# Development

The default client, server, worker and state machines are the Rust workspace in
`rust/`. Use Rust 1.85+; ordinary deployment hosts install verified native release
binaries and need no compiler. The optional image bridge uses Python 3.12 in CI.

## Native checks

```sh
cargo fmt --manifest-path rust/Cargo.toml --all -- --check
cargo clippy --locked --manifest-path rust/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --locked --manifest-path rust/Cargo.toml --workspace
cargo build --locked --manifest-path rust/Cargo.toml --workspace --bins
bash rust/tests/smoke.sh
```

The executable smoke test uses private temporary state and local fake providers.
Tests cover identities, state transitions, lost acknowledgements, concurrency,
process control, archives, checkpoint recovery and metric publication. They do
not prove that a cloud GPU or multi-node network is usable. Keep provider
acceptance separate and inspect the [recorded limits](acceptance-status.md).

The core receives values and returns decisions. Put filesystem, network, clock,
randomness and process effects in the outer packages. Never replace uncertain
submission evidence with a fresh submission identity or clear publication cursors.

## Optional Python image bridge

Install the small isolated dependency set, then exercise the bridge without
calling a provider:

```sh
python3 -m venv .ops/image-bridge-venv
.ops/image-bridge-venv/bin/pip install -r rust/deploy/image-bridge-requirements.txt
PYTHONPATH=server/src:src:worker/src .ops/image-bridge-venv/bin/python rust/tests/test_native_build_bridge.py
```

This source test does not validate the builder's installed module. Before a
builder rollout, verify a real daemon build and receipt. See the native guide.

## CI and publication

`native-quality` checks Rust formatting, Clippy, workspace tests, executable
smoke tests and the optional image bridge on Linux x86_64. Same-repository
PRs also run Linux ARM64 and Windows x86_64 client tests.

Both workflows run the [formal models](../formal/README.md) in parallel with
the Rust suites. The quality gate and release packaging require the current
models to pass and the historical controls to reproduce their expected failures.
The `formal-models` artifact contains the reports, charts and TLC logs.
All six models produce checked-in graphs, including Slurm backfill scheduling
and completion with a delayed worker receipt.
Both native suites must run their required Rust conformance and fault tests.
See [changing a flow](../formal/README.md#changing-a-flow) for regeneration
instructions and the scope of the checks.

The quality and release workflows run three Rust jobs in parallel. One runs
formatting and Clippy, one tests the server package and one tests the remaining
workspace packages, including any new members. Quality also builds every binary
and runs the SDK and CLI smoke tests. Each job caches dependencies separately.
The cache key follows third-party sources and checksums so a workspace version
bump can reuse dependencies. Cargo still checks the complete lockfile.

Successive pushes to `main` supersede older test jobs for the same platform.
Tag creation and release dispatch remain separate from cancellation.

On `main`, CI reuses a successful PR run only after verifying its exact Git
tree and matching run-attempt evidence for every required job, including the
formal models and both client platforms. Missing evidence, API errors and
direct pushes trigger full checks. The final `test` job fails if a required
job is skipped or unsuccessful without verified reuse evidence.

`native-release` builds and tests the exact release executables, including a
static musl worker. The Apple Silicon client is the only macOS build. It is optional
because macOS runners may be unavailable. A manual run packages candidates without publication. After
acceptance, an immutable `native-vX.Y.Z` tag publishes the binaries, manifest,
installer, deployment bundle and SHA256SUMS. Never replace an existing tag or
asset. Version changes update the workspace and its six owned lockfile entries;
third-party dependencies remain locked.

A tag's cache is readable only by that tag, so tag runs restore caches saved on
`main` and save none. Refresh them after a release with
`gh workflow run native-release.yml --ref main -f version=X.Y.Z`, which packages
without publishing. A stale cache costs only rebuild time.

Deploy with [the upgrade tool](operator-guide.md#upgrade-a-release), only after
checking active builds, submissions, transfers and publisher send boundaries. Preserve frozen definitions, private configuration, unknown
operations and existing worker hashes. A release does not require rebuilding old
experiment images or restarting training. Retain small verification records,
not duplicate build environments or unused installation archives.

The canonical client binary is `ml-exp` (`ml-exp.exe` on Windows). Release jobs
run client tests on each target OS, validate every platform binary, and require
all five client targets before assembling the manifest. Tag publication also
installs and self-updates the public client on all five runner platforms. Linux
ARM64 uses static musl; Windows uses the static MSVC runtime. Server and worker
packaging remains Linux x86_64. The former client name is not a second entrypoint.
