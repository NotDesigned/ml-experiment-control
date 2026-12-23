"""Map production changes to models and require concrete libtest evidence."""
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys

from tools.model_cases import LINKED


@dataclass(frozen=True)
class Flow:
    paths: tuple[str, ...]
    server: tuple[str, ...]
    workspace: tuple[str, ...] = ()


ENGINE = "server/src/backends/slurm/service/engine"
SLURM = "backends::slurm::"
SERVICE = SLURM + "service::engine::"
PUBLISHER = "tracking::publisher::tests::"
FLOWS = {
    "Queue": Flow(
        (ENGINE + ".rs", ENGINE + "/checkpoint_sync", ENGINE + "/background.rs",
         ENGINE + "/delivery.rs", "server/src/background.rs", "server/src/checkpoints.rs",
         "worker/src/cloud_checkpoints/slurm_sync"),
        (SERVICE + "checkpoint_sync::model_tests::model_queue_decisions",
         SERVICE + "checkpoint_sync::model_tests::model_queue_parallel_backfill",
         SERVICE + "checkpoint_sync::model_tests::model_queue_restart",
         SERVICE + "checkpoint_sync::tests::independent_queues_restore_only_requested_backfills_and_never_double_dispatch"),
    ),
    "Completion": Flow(
        (ENGINE + ".rs", ENGINE + "/observation.rs", ENGINE + "/background",
         ENGINE + "/scheduler.rs", ENGINE + "/retention.rs", "core/src/managed/evidence.rs",
         "core/src/managed/remote.rs", "core/src/polling.rs", "server/src/read_model/remote.rs",
         "worker/src/managed/", "server/src/background.rs"),
        (SERVICE + "observation::completion_tests::model_completion_decisions",
         SERVICE + "background::model_tests::model_completion_budget_replay",
         SLURM + "tests::submission_tests::completion::model_completion_receipt_order",
         SLURM + "tests::submission_tests::worker_reports::exact_worker_refresh_survives_restart_and_never_changes_submission_or_retrains"),
    ),
    "Dispatch": Flow(
        ("core/src/preparation.rs", "core/src/operations.rs", "core/src/submission.rs",
         "core/src/first_submission",
         "core/src/slurm/action.rs", "server/src/preparation_http.rs", "server/src/operations/",
         "server/src/backends/cloud/outbox", "server/src/backends/cloud/adapter",
         "server/src/backends/cloud/service/engine/preparations.rs",
         "server/src/backends/slurm/action.rs", ENGINE + ".rs", ENGINE + "/creation.rs",
         ENGINE + "/preparation.rs",
         "worker/src/slurm/ledger"),
        ("preparation_http::auto_submit::model_dispatch_admission",
         SLURM + "tests::action_tests::frames::model_dispatch_replays",
         SLURM + "tests::submission_tests::claims::lost_response_reopens_same_slot_and_reconciles_without_second_sbatch"),
    ),
    "Publish": Flow(
        ("core/src/tracking/", "server/src/tracking/", "server/src/records/"),
        (PUBLISHER + "history::model_publish_decisions", PUBLISHER + "history::model_publish_replays",
         PUBLISHER + "history::accepted_batch_with_internal_loss_repairs_the_hole_and_keeps_the_suffix",
         PUBLISHER + "history::archive_metrics_after_provider_finish_resume_only_the_same_run_and_finish_again"),
    ),
    "Retention": Flow(
        (ENGINE + "/retention.rs", ENGINE + "/maintenance.rs", ENGINE + "/checkpoint_sync.rs",
         "core/src/maintenance.rs", "core/src/checkpoints", "server/src/objects.rs",
         "server/src/checkpoints.rs", "worker/src/maintenance.rs", "worker/src/cloud_checkpoints/slurm_sync"),
        (SLURM + "service::engine::retention::reclaim::model_retention_decisions",
         SLURM + "service::engine::retention::reclaim::model_retention_reader_restart"),
        ("maintenance::tests::model_retention_worker_replay",),
    ),
    "Restore": Flow(
        ("core/src/checkpoints", "core/src/slurm/staging.rs", "io/src/checkpoints.rs",
         "server/src/objects.rs", "server/src/checkpoints.rs", ENGINE + ".rs", ENGINE + "/creation.rs",
         ENGINE + "/delivery.rs", ENGINE + "/checkpoint_sync.rs",
         "worker/src/cloud_checkpoints", "worker/src/slurm/ledger/staging.rs"),
        (SLURM + "service::engine::checkpoint_sync::upload::model_restore_archive_restart",),
        ("slurm::tests::staging_tests::launches::model_restore_target_replay",
         "cloud_checkpoints::slurm_sync::tests::interrupted_put_retries_the_same_write_once_object"),
    ),
}


def affected(paths):
    # Path prefixes are advisory. Both native suites always require every replay.
    rust = [p.removeprefix("rust/crates/") for p in paths if p.startswith("rust/crates/")]
    return {name for name, flow in FLOWS.items() if any(p.startswith(flow.paths) for p in rust)}


def report(lines):
    text = "\n".join(lines) + "\n\n"
    print(text)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            summary.write(text)


def changes(base):
    if FLOWS.keys() != LINKED:
        raise ValueError("model and Rust adapter inventories differ")
    if not base:
        return
    paths = set(subprocess.check_output(
        ["git", "diff", "--no-renames", "--name-only", "-z", base, "HEAD"]
    ).decode(errors="replace").split("\0"))
    lines = ["## Affected model checks", "", "All adapters run even when no path matches.", ""]
    for name in sorted(affected(paths)):
        updated = paths.intersection({f"formal/{name}.tla", f"formal/{name}.cfg"})
        detail = "model changed" if updated else "model unchanged"
        lines.append(f"* **{name}** · {detail}")
        if not updated:
            print(f"::notice::{name} implementation changed. Review new behavior outside the modeled actions.")
            lines.append("  Review new branches outside the current model. Existing behavior must still pass.")
    report(lines)


def require(suite, output):
    if suite not in ("server", "workspace"):
        raise ValueError(suite)
    results = {}
    for name, result in re.findall(r"^test ([\w:]+) \.\.\. (.+)$", output, re.M):
        results.setdefault(name, []).append(result)
    lines = [f"## Rust conformance · {suite}", ""]
    for name, flow in FLOWS.items():
        required = getattr(flow, suite)
        for test in required:
            if results.get(test) != ["ok"]:
                raise ValueError(f"{name} requires one passing {test}, got {results.get(test)}")
        if required:
            lines.append(f"* **{name}** · passed {len(required)} of {len(required)} required checks")
    return lines


if __name__ == "__main__":
    if sys.argv[1] == "changes":
        changes(os.environ.get("PR_BASE"))
    else:
        report(require(sys.argv[1], Path(sys.argv[2]).read_text(errors="replace")))
