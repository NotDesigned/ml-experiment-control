# Changelog

All notable changes to `ml-exp` / `ml-expd` are documented in this file.
Run `ml-exp changelog` (or `ml-exp changelog --since <VER>` / `ml-exp --json changelog`) to inspect release notes directly from the CLI.

## 0.23.1 (2026-12-04)

- **CLI `ml-exp changelog` (alias `whatsnew`)**: offline, zero-latency release notes viewer embedded in the binary (`--version`, `--since`, `--limit`, `--all`, and structured `--json` output).
- **`ml-exp update` changelog integration**: upgrading to a newer version automatically prints the release notes covering `old -> new` directly after installation.
- **Automated GitHub Release notes**: `native-release.yml` extracts the exact version section from `rust/CHANGELOG.md` into the published GitHub Release body.

## 0.23.0 (2026-12-04)

- **Walltime auto-continuation under the same Run ID (`--max-continuations N` / `--total-time 72h --time 24h`)**: automatically launches `attempt-(k+1)` on walltime expiry, pre-expiry drain (`exit 99` / `138` / `SIGUSR1`), or stall watchdog (`WATCHDOG:STALLED`); strictly stops on `exit 0` (`SUCCEEDED`), manual cancel, or ordinary crashes (`exit 1` / OOM / NaN).
- **Pre-Expiry Drain signal (`--drain-grace 4m`)**: worker sends `SIGUSR1` to the child process group `N` seconds before walltime on both PAI and Slurm, and exports `ML_EXP_DRAIN_GRACE_SECONDS` + `ML_EXP_WALLTIME_SECONDS`.
- **Provenance-aware `$RESUME_STATE_DIR`**: walks backward across same-Run attempts and cross-Run `resume_state_from` ancestors (up to 16 hops) to find the latest non-purged attempt with usable `state/` or checkpoints, fixing multi-attempt `retry` and chained `rescale A -> B (QUEUED) -> C`.
- **Training Stall Watchdog (`--stall-timeout 20m`)**: monitors stdout/stderr, `METRICS_PATH`, and `$ML_EXP_HEARTBEAT_PATH` (`$STATE_DIR/.heartbeat`); terminates hung jobs with `WATCHDOG:STALLED` so auto-continuation can self-heal.
- **Explicit code snapshot policy on `retry` / `rescale` (`--reupload-code [--dir PATH]`)**: freezes the parent's `code_source_id` by default, or packs and uploads fresh local source when `--reupload-code` is passed; also supports overriding `--max-continuations`, `--drain-grace`, and `--stall-timeout`.
- **PAI `cancel` terminal sync**: evicts cancelled slots from `settled_slots`, extends post-stop settle polling to 15s, and normalizes additional PAI terminal states (`Pending`, `Timeout`, `TimedOut`, `Canceled`, `Cancelled`, `UserStopped`, `Killed`, `Deleted`).

## 0.22.2 (2026-12-04)

- **10x faster `ml-exp storage`**: cached per-slot storage metadata in `storage_slot_cache` (~2.0s -> ~0.20s).
- **Workspace modularization & OpenAPI drift guard**: split `client/src/main.rs` into `cli_args.rs` + `cli_submit.rs`, split `server/src/api.rs` into `api/query.rs` + `api/listing.rs`, and added CI schema drift assertions.

## 0.22.1 (2026-12-04)

- **`ml-exp storage` & `GET /api/storage`**: inspect backend CPFS `state/` inventory across Projects and Attempts (`LIVE` / `ACTIVE` / `PENDING` / `PURGED`, worker-reported `state_bytes` & `state_files`, pins, and checkpoint policy).
- **Admission-time checkpoint governance (`checkpoint_archive.policy` & `--no-checkpoints`)**: optionally enforce explicit checkpoint lifecycle choices (`--checkpoint-glob`, `--keep-state`, or `--no-checkpoints`) for long GPU jobs and cap pinned `keep_state` Runs per Project.
- **Half-initialized attempt purge fix**: resolved a `storage-maintain` deadlock on partially initialized Attempts, plus workspace helper deduplication (`toml_lite`, `resolve_tracking_route`, `inject_mount_env`).

## 0.22.0 (2026-12-04)

- **Default `/tmp` Triton & TorchInductor cache isolation**: injects `TRITON_CACHE_DIR=/tmp/triton_cache` and `TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache` by default (overridable by user env) to prevent CPFS inode/quota `Errno 122`.
- **`--mount-run` / `--fork-state` dependency protection & deterministic mount paths**: blocks `purge` of `state/` still referenced by active Runs; exposes `/ml-exp/mounts/<alias>` and `$ML_EXP_MOUNT_<ALIAS>`.
- **Native W&B lineage continuation (`--wandb-resume-from` / `--lineage`)**: reuses the parent W&B run ID across `continue_run` / `rescale` chains aligned by `global_step`.
- **Singular `[executor.<name>]` TOML section alias** and **`settled_setups` cache** (7.7x faster `ml-exp list --active --all-projects`).

## 0.21.9 (2026-12-04)

- Unified pending preparation classification and eliminated historical zombie `PREPARING_IMAGE` entries and repeated auto-submit loops.

## 0.21.8 (2026-12-03)

- Sidecar OSS checkpoint scanner (`--checkpoint-glob`), flexible `$STATE_DIR` paths, rolling-delete handling, and zero-space purge hardening.

## 0.21.7 (2026-12-03)

- Added `ml-exp purge --force` (`PURGE DISCARD`) to reclaim CPFS quota on unsynced ended Runs.

## 0.21.6 (2026-12-03)

- Auto-truncate SQLite WAL at >= 4 MiB, promote worker-live runs to `RUNNING`, and cache settled Slurm attempts.

## 0.21.5 (2026-12-02)

- Eliminated observer discovery WAL-scan stalls and zombie retry loops.

## 0.21.4 (2026-12-02)

- Synchronized PAI `cancel`, `reconcile`, and `wait` terminal `CANCELLED` states.

## 0.21.3 (2026-12-02)

- Added `ml-exp cat --no-limit` / `-o` with a 4 MiB default limit, plus clear command-length validation on `submit`.

## 0.21.2 (2026-12-02)

- Promoted `STARTING` / `QUEUED` display state to `RUNNING` once live step metrics start streaming.

## 0.21.1 (2026-12-02)

- Merged `/releases/latest` into `ml-exp update` discovery.

## 0.21.0 (2026-12-02)

- Added `ml-exp ps` (all-project active Run overview), `--group` / `ML_EXP_GROUP`, and fixed Ascend cancel & empty log handling.
