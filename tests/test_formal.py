"""The model gate must distinguish a counterexample from a tooling failure."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.check_formal import verify
from tools.conformance import FLOWS, affected, require
from tools.model_cases import cases


QUEUE = """# Queue

TLC reached 10 states and 34 steps. The chart draws 7 states and 16 arrows.

## Rules that hold
ManualCanStart, OnlyWorkingOwns, IntentSurvivesRestart, DurableUntilDone, NoDeadlock
"""
SERIAL = QUEUE.replace("34 steps", "33 steps").replace("ManualCanStart, ", "").replace(
    "## Rules that hold", "## ManualCanStart breaks\nThe shortest path has 2 steps.\n\n## Rules that hold"
)


class FormalGate(unittest.TestCase):
    def test_replay_evidence_must_be_unique_and_complete(self):
        for suite in ("server", "workspace"):
            tests = [test for flow in FLOWS.values() for test in getattr(flow, suite)]
            lines = [f"test {test} ... ok" for test in tests]
            summary = require(suite, "\n".join(lines))
            self.assertIn(f"## Rust conformance · {suite}", summary)
            for i, line in enumerate(lines):
                for replacement in ([], [line, line], [line[:-2] + "ignored"]):
                    with self.subTest(test=tests[i], result=replacement), self.assertRaises(ValueError):
                        require(suite, "\n".join(lines[:i] + replacement + lines[i+1:]))

    def test_changes_reach_all_affected_flows(self):
        for path, expected in [
            ("server/src/tracking/publisher/delivery.rs", {"Publish"}),
            ("server/src/preparation_http.rs", {"Dispatch"}),
            ("server/src/backends/slurm/service/engine/checkpoint_sync.rs", {"Restore", "Retention", "Queue"}),
            ("worker/src/cloud_checkpoints/slurm_sync/reclaim.rs", {"Restore", "Retention", "Queue"}),
            ("server/src/backends/slurm/service/engine/background.rs", {"Completion", "Queue"}),
            ("server/src/backends/slurm/service/engine/observation.rs", {"Completion"}),
            ("core/src/managed/evidence.rs", {"Completion"}),
            ("worker/src/slurm/ledger/staging.rs", {"Restore", "Dispatch"}),
        ]:
            self.assertEqual(affected(["rust/crates/" + path]), expected)

    def test_projection_preserves_nondeterminism_and_checks_completeness(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "steps"
            a, b = {"x": 1}, {"x": 2}
            edges = [[b, "Reset", a], [a, "Choose", b], [a, "Choose", a]]
            file.write_text("\n".join(map(json.dumps, edges)))
            self.assertEqual(json.loads(cases("Dispatch", file, (2, 3)))[0]["next"]["Choose"], [0, 1])
            with self.assertRaises(ValueError):
                cases("Dispatch", file, (2, 4))
            wb = dict(mf=0, committed=0, transit=False, wb=0)
            file.write_text(json.dumps([wb, "Acknowledge", dict(wb, wb=1)]))
            with self.assertRaises(ValueError):
                cases("Publish", file, (2, 1))

    def test_expected_outcomes(self):
        self.assertEqual(verify("Queue", 0, QUEUE), ("10", "34"))
        self.assertEqual(verify("Serial", 1, SERIAL), ("10", "33"))

    def test_missing_or_unexpected_evidence(self):
        for config, code, report in [
            ("Queue", 1, SERIAL),
            ("Queue", 0, QUEUE.replace(", NoDeadlock", "")),
            ("Queue", 0, QUEUE.replace("ManualCanStart, ", "")),
            ("Queue", 0, QUEUE.replace("OnlyWorkingOwns", "ManualCanStart")),
            ("Queue", 0, QUEUE.replace("10 states", "1 states")),
            ("Serial", 0, QUEUE),
            ("Serial", 1, SERIAL.replace("ManualCanStart", "OtherRule")),
            ("Serial", 1, SERIAL + "\n## Rules not checked\nExtraRule\n"),
            ("Serial", 2, SERIAL),
            ("Serial", 1, ""),
        ]:
            with self.subTest(config=config, code=code, report=report), self.assertRaises(ValueError):
                verify(config, code, report)
