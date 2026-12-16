"""Run against the exact module exported by ml-exp sdk, or its source."""
import json
import os
from pathlib import Path
import subprocess
import sys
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

    def test_sequential_workers(self):
        os.environ["ML_EXP_METRICS_FILE"] = str(self.path)
        os.environ["PYTHONPATH"] = str(Path(ml_exp.__file__).resolve().parent)
        child = [sys.executable, "-c", "import ml_exp; ml_exp.init(append=True); ml_exp.log({'loss': 1})"]
        with ml_exp.init(config={"lr": 1}, units={"loss": "nats"}) as run:
            run.log({"loss": 3}, step=42)
            run.summary["best"] = 3
            self.assertNotEqual(subprocess.run(child, stderr=subprocess.PIPE).returncode, 0)
        subprocess.run(child, check=True)
        with ml_exp.init(append=True) as run:
            self.assertEqual(run.config, {"lr": 1})
            self.assertEqual(run.summary["best"], 3)
            run.log({"acc": 0.8})
        rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        self.assertEqual([row.get("step") for row in rows], [None, 42, 42, 43, 44])
        self.assertEqual(rows[-2]["unit"], "nats")
        with self.assertRaises(ValueError):
            ml_exp.init(append=True, config={"lr": 2})

    def test_append_refuses_missing_or_damaged_history(self):
        with self.assertRaises(FileNotFoundError):
            ml_exp.init(path=self.path, append=True)
        with self.assertRaises(ValueError):
            ml_exp.init(append=True)
        for bad in [b'{"ml_exp":1}', b'{}\n', b'{"ml_exp":1,"config":{}}\n' * 2]:
            self.path.write_bytes(bad)
            with self.assertRaises(ValueError):
                ml_exp.init(path=self.path, append=True)
            self.assertEqual(self.path.read_bytes(), bad)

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
