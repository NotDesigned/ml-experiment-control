# Development

The default client, server, worker and state machines are the Rust workspace in
`rust/`. Use Rust 1.85+; ordinary deployment hosts install verified native release
binaries and need no compiler. The optional image bridge uses Python 3.12 in CI.

## File length and documentation

Turn on the commit hook once for each clone. A Claude Code session does it by itself.

```sh
git config core.hooksPath .githooks
```

`python3 tools/check_repo.py` runs in that hook, in the Claude Code hooks of
`.claude/settings.json` and in the CI lint lane. It refuses:

| Refused | Fix |
|---|---|
| A file over 500 lines that is not configuration (JSON, TOML, YAML, systemd units, lock files) | Split it by responsibility |
| A `rust/CHANGELOG.md` over 500 lines | Run `python3 tools/rotate_changelog.py`; it archives the oldest entries, and `ml-exp changelog` still shows them |
| A dead link or heading in a document, or a dead code path in a document or comment | Correct it in the change that moved the target |
| An `ML_EXP*` variable in no document | Add it to [environment variables](environment-variables.md) |
| A version in a guide without "since" or "before" | Say when it applies, or link to the latest release |
| A workspace version without a first changelog entry | Write the entry |

The client tests also refuse a documented command that does not parse and a visible
command that is missing from [commands](commands.md).

## Native checks

```sh
cargo fmt --manifest-path rust/Cargo.toml --all -- --check
cargo clippy --locked --manifest-path rust/Cargo.toml --workspace --all-targets -- -D warnings
python3 tools/check_repo.py
python3 rust/tests/check_layers.py
cargo test --locked --manifest-path rust/Cargo.toml --workspace
cargo build --locked --manifest-path rust/Cargo.toml --workspace --bins
bash rust/tests/smoke.sh
```

The executable smoke test uses private temporary state and local fake providers.
Tests cover identities, state transitions, lost acknowledgements, concurrency,
process control, archives, checkpoint recovery and metric publication. They do
not prove that a cloud GPU or multi-node network is usable. Keep provider
acceptance separate and inspect the [recorded limits](acceptance-status.md).

Never replace uncertain submission evidence with a fresh submission identity
or clear publication cursors.

## Optional Python image bridge

Install the small isolated dependency set, then exercise the bridge without
calling a provider:

```sh
python3 -m venv .ops/image-bridge-venv
.ops/image-bridge-venv/bin/pip install -r rust/deploy/image-bridge-requirements.txt
PYTHONPATH=server/src:src:worker/src .ops/image-bridge-venv/bin/python rust/tests/test_native_build_bridge.py
PYTHONPATH=server/src:src:worker/src .ops/image-bridge-venv/bin/python rust/tests/test_native_dsw_bridge.py
```

This source test does not validate the builder's installed module. Before a
builder rollout, verify a real daemon build and receipt. See the native guide.

## CI and publication

Use the [quality workflow](../.github/workflows/rust-rewrite.yml),
[native checks](../.github/actions/native-checks/action.yml) and
[release matrix](../.github/workflows/native-release.yml) for the exact jobs and targets.
For a reused check, inspect the [evidence verifier](../tools/ci_evidence.py).
For model changes, follow [changing a flow](../formal/README.md#changing-a-flow)
and inspect the `formal-models` artifact.

Never replace a published tag or asset. For version bumps, keep third-party
dependencies locked and follow the [release procedure](native-deployment.md#automatic-native-releases).

A tag's cache is readable only by that tag, so tag runs restore caches saved on
`main` and save none. Refresh them after a release with
`gh workflow run native-release.yml --ref main -f version=X.Y.Z`, which packages
without publishing. A stale cache costs only rebuild time.

Deploy with [the upgrade tool](operator-guide.md#upgrade-a-release), only after
checking active builds, submissions, transfers and publisher send boundaries. Preserve frozen definitions, private configuration, unknown
operations and existing worker hashes. A release does not require rebuilding old
experiment images or restarting training. Retain small verification records,
not duplicate build environments or unused installation archives.
