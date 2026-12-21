"""The model gate must distinguish a counterexample from a tooling failure."""
import unittest

from tools.check_formal import verify


QUEUE = """# Queue

TLC reached 9 states and 26 steps. The chart draws 7 states and 13 arrows.

## Rules that hold
ManualCanStart, OnlyWorkingOwns, IntentSurvivesRestart, NoDeadlock
"""
SERIAL = QUEUE.replace("ManualCanStart, ", "").replace(
    "## Rules that hold", "## ManualCanStart breaks\nThe shortest path has 2 steps.\n\n## Rules that hold"
)


class FormalGate(unittest.TestCase):
    def test_expected_outcomes(self):
        self.assertEqual(verify("Queue", 0, QUEUE), ("9", "26"))
        self.assertEqual(verify("Serial", 1, SERIAL), ("9", "26"))

    def test_missing_or_unexpected_evidence(self):
        for config, code, report in [
            ("Queue", 1, SERIAL),
            ("Queue", 0, QUEUE.replace(", NoDeadlock", "")),
            ("Queue", 0, QUEUE.replace("ManualCanStart, ", "")),
            ("Queue", 0, QUEUE.replace("OnlyWorkingOwns", "ManualCanStart")),
            ("Queue", 0, QUEUE.replace("9 states", "1 states")),
            ("Serial", 0, QUEUE),
            ("Serial", 1, SERIAL.replace("ManualCanStart", "OtherRule")),
            ("Serial", 1, SERIAL + "\n## Rules not checked\nExtraRule\n"),
            ("Serial", 2, SERIAL),
            ("Serial", 1, ""),
        ]:
            with self.subTest(config=config, code=code, report=report), self.assertRaises(ValueError):
                verify(config, code, report)
