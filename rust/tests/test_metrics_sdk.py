"""Run against the exact module exported by ml-exp sdk, or its source."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import ml_exp


class Scalar:
    def item(self):
        return 0.25


class Tests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"RANK": "0"}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name, "metrics.jsonl")
        self.addCleanup(ml_exp.finish)

    def test_history(self):
        with ml_exp.init(path=self.path, units={"loss": "nats/token"}, config={"lr": 0.01}) as run:
            ml_exp.log({"loss": Scalar(), "lr": 0.01}, step=28001)
            run.log({"loss": float("nan")})
            run.summary["best"] = 0.25
            lines = [json.loads(line) for line in self.path.read_text().splitlines()]
            self.assertEqual(lines[0]["config"], {"lr": 0.01})
            self.assertTrue(all(r["ml_exp"] == 1 for r in lines))
            self.assertEqual([r["step"] for r in lines[1:]], [28001, 28001, 28002, 28002])
            self.assertEqual(lines[1]["unit"], "nats/token")
            self.assertEqual(lines[2]["unit"], "1")
            self.assertIsNone(lines[3]["value"])
            self.assertEqual(lines[3]["status"], "FAILED")
            self.assertTrue(lines[4]["summary"])
        with self.assertRaises(FileExistsError):
            ml_exp.init(path=self.path)

    def test_nonzero_rank_never_writes(self):
        os.environ["RANK"] = "3"
        with ml_exp.init(path=self.path, config={"foo": 1}):
            ml_exp.log({"loss": 3})
        self.assertFalse(self.path.exists())

    def test_no_partial_batch(self):
        os.environ["ML_EXP_METRICS_FILE"] = str(self.path)
        with ml_exp.init():
            with self.assertRaises(TypeError):
                ml_exp.log({"loss": 1, "bad": True})
            with self.assertRaises(ValueError):
                ml_exp.log({"global_step": 1})
        self.assertFalse(self.path.read_bytes())


if __name__ == "__main__":
    unittest.main()
