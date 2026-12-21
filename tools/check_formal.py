"""Check each statechart verdict, including the expected failures of old designs."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.model_cases import LINKED, capture, cases

SPECS = Path(__file__).resolve().parents[1] / "formal"
# Keep an independent list so that dropping a rule in a config fails CI.
RULES = {
    "Dispatch": "PermanentStopsRetry ReadyShownAccurately OneDispatch NoBadMount ReceiptBindsClaim",
    "Queue": "ManualCanStart OnlyWorkingOwns IntentSurvivesRestart DurableUntilDone",
    "Restore": "EvidenceOnlyForWrittenParts CompleteBeforeReceipt RestoreNeedsArchive StartNeedsExactRestore",
    "Completion": "SuccessRequiresBoth MissingStaysPending UnknownRemainsVisible FailurePreserved AwaitScheduler",
    "Retention": "NoReaderDuringClaim NoRemovalWithoutReceipt UnknownFileProtected OptOutNeverPurged",
    "Publish": "HistoryProven BatchCommitted PendingHasIdentity LateRowEligible",
}
CONTROLS = {
    "Legacy": ("Dispatch", {"PermanentStopsRetry", "ReadyShownAccurately"}),
    "Serial": ("Queue", {"ManualCanStart"}),
}
# Guard against making whole paths unreachable while leaving all rules green.
MIN_STATES = {"Dispatch": 9, "Queue": 10, "Restore": 23, "Completion": 17,
              "Retention": 12, "Publish": 152, "Legacy": 8, "Serial": 10}


def verify(config, code, report):
    model, expected = CONTROLS.get(config, (config, set()))
    if code != int(bool(expected)) or "## Rules not checked" in report:
        raise ValueError(f"unexpected exit {code} or incomplete verification")
    coverage = re.search(r"^TLC reached (\d+) states and (\d+) steps\.", report, re.M)
    if not coverage or int(coverage[1]) < MIN_STATES[config] or not int(coverage[2]):
        raise ValueError("missing or reduced state coverage")
    broken = re.findall(r"^## (\w+) breaks$", report, re.M)
    if set(broken) != expected:
        raise ValueError(f"expected {sorted(expected)} to break, got {broken}")
    passed = re.findall(r"^## Rules that hold\n([^\n]+)", report, re.M)
    required = RULES[model].split() + ["NoDeadlock"]
    if len(passed) != 1 or sorted(passed[0].split(", ") + broken) != sorted(required):
        raise ValueError(f"expected exactly {required}, got {passed} and {broken}")
    return coverage[1], coverage[2]


def check(config, out, update):
    model, expected = CONTROLS.get(config, (config, set()))
    renderer = os.environ.get("STATECHART", Path.home() / ".codex/skills/statechart/scripts/statechart")
    with capture(SPECS / f"{model}.mjs", config in LINKED) as (view, edges):
        result = subprocess.run([renderer, SPECS / f"{model}.tla", "--config", SPECS / f"{config}.cfg",
                                 "--view", view, "--out", out], timeout=60)
        if result.returncode not in (0, 1):
            raise ValueError(f"statechart failed with exit {result.returncode}")
        report = (out / "report.md").read_text()
        states, steps = verify(config, result.returncode, report)
        if edges is not None:
            generated = cases(config, edges, (states, steps))
            target = SPECS / "cases" / f"{config}.json"
            (out / target.name).write_text(generated)
            if update:
                target.parent.mkdir(exist_ok=True)
                target.write_text(generated)
            if not target.exists() or target.read_bytes() != generated.encode():
                raise ValueError(f"stale {target.name} · regenerate with --update-cases")
    if not (out / "chart.mmd").stat().st_size or not (out / "tlc.out").stat().st_size:
        raise ValueError("empty diagram or TLC log")
    verdict = "Reproduced " + ", ".join(sorted(expected)) if expected else "Passed"
    return f"| {config} | {states} | {steps} | {verdict} |"


def main(out, update=False):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("use an empty output directory")
    configs = list(RULES) + list(CONTROLS)
    for suffix, names in [("tla", RULES), ("cfg", configs)]:
        if {f.stem for f in SPECS.glob(f"*.{suffix}")} != set(names):
            raise ValueError(f"update the formal suite for the changed .{suffix} files")
    print(f"Writing reports to {out}", flush=True)
    lines = ["## TLA+ model checks", "", "| Config | States | Steps | Result |", "|---|---:|---:|---|"]
    failed = False
    for config in configs:
        try:
            lines.append(check(config, out / config, update))
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            failed = True
            print(f"{config}: {exc}", file=sys.stderr)
            lines.append(f"| {config} | — | — | Failed · {exc} |")
    lines += ["", "The formal-models artifact includes reports, Mermaid charts and TLC logs.", ""]
    summary = "\n".join(lines)
    print(summary)
    (out / "README.md").write_text(summary)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as stream:
            stream.write(summary)
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--update-cases", action="store_true")
    args = parser.parse_args()
    output = args.directory or Path(tempfile.mkdtemp(prefix="ml-exp-formal-"))
    sys.exit(main(output.resolve(), args.update_cases))
