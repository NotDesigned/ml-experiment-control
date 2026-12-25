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

    @unittest.skipUnless(os.name == "posix", "requires flock")
    def test_managed_metrics_yield_to_history_reader_then_flush_under_lock(self):
        import fcntl

        lock_path = self.path.with_name("metrics.lock")
        with lock_path.open("x+b") as reader, patch.dict(os.environ, {
                "ML_EXP_METRICS_FILE": str(self.path),
                "ML_EXP_METRICS_LOCK": str(lock_path)}):
            with ml_exp.init() as run:
                fcntl.flock(reader, fcntl.LOCK_SH)

                def release_reader(_delay):
                    self.assertEqual(self.path.read_bytes(), b"")
                    fcntl.flock(reader, fcntl.LOCK_UN)

                with patch.object(ml_exp.time, "sleep", side_effect=release_reader) as wait, \
                        patch.object(ml_exp.time, "monotonic", return_value=1):
                    run.log_train(step=42, loss=0.5)
                wait.assert_called_once()
                fcntl.flock(reader, fcntl.LOCK_SH | fcntl.LOCK_NB)
                self.assertEqual(json.loads(self.path.read_text())["step"], 42)
                with self.path.open("r+b") as other, self.assertRaises(BlockingIOError):
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)

    @unittest.skipUnless(os.name == "posix", "requires flock")
    def test_stuck_history_reader_never_stalls_training(self):
        import fcntl

        lock_path = self.path.with_name("metrics.lock")
        with lock_path.open("x+b") as reader, patch.dict(os.environ, {
                "ML_EXP_METRICS_FILE": str(self.path),
                "ML_EXP_METRICS_LOCK": str(lock_path)}):
            with ml_exp.init() as run:
                fcntl.flock(reader, fcntl.LOCK_SH)
                now = [0.0]

                def advance(_delay):
                    now[0] += 1

                with patch.object(ml_exp.time, "monotonic", side_effect=lambda: now[0]), \
                        patch.object(ml_exp.time, "sleep", side_effect=advance) as wait:
                    run.log_train(step=7, loss=0.5)
                self.assertEqual(wait.call_count, ml_exp._HISTORY_LOCK_SECONDS)
                self.assertEqual(json.loads(self.path.read_text())["step"], 7)

    @unittest.skipUnless(os.name == "posix", "requires flock")
    def test_slow_history_reader_advances_across_continuous_logging(self):
        import fcntl

        lock_path = self.path.with_name("metrics.lock")
        with lock_path.open("x+b") as reader, patch.dict(os.environ, {
                "ML_EXP_METRICS_FILE": str(self.path),
                "ML_EXP_METRICS_LOCK": str(lock_path)}):
            with ml_exp.init() as run:
                run.log_train(step=1, loss=1.0)
                cursor = 0
                now = 0.0
                for step in range(2, 6):
                    fcntl.flock(reader, fcntl.LOCK_SH)
                    snapshot = self.path.read_bytes()
                    started = now

                    def validate_chunk(_delay):
                        nonlocal now, cursor
                        now += 0.3
                        self.assertEqual(self.path.read_bytes(), snapshot)
                        if now - started > 0.5:
                            self.assertEqual(json.loads(snapshot[cursor:])["step"], step - 1)
                            cursor = len(snapshot)
                            fcntl.flock(reader, fcntl.LOCK_UN)

                    with patch.object(ml_exp.time, "monotonic", side_effect=lambda: now), \
                            patch.object(ml_exp.time, "sleep", side_effect=validate_chunk):
                        run.log_train(step=step, loss=0.5)
                    self.assertEqual(cursor, len(snapshot))
                    self.assertEqual(json.loads(self.path.read_bytes()[cursor:])["step"], step)

    def test_workspace_panels(self):
        import runpy
        bridge = Path(__file__).resolve().parents[1] / "crates/server/src/tracking/workspace.py"
        groups, pins = runpy.run_path(str(bridge))["panel_groups"]({
            "train/loss": {"kind": "line", "primary": True, "goal": "minimize"},
            "eval/f1": {"kind": "bar"}, "eval/repeated": {"kind": "line"},
            "tables/eval/sweep": {"kind": "table"}, "optim/grad_norm": {"kind": "diagnostic"}})
        self.assertEqual(pins, ["summary:train/loss"])
        self.assertEqual([len(panels) for _, panels in groups], [1, 2, 1, 1])
        self.assertEqual([p[1] for p in groups[1][1]], ["bar", "line"])

    def test_high_level_metrics_are_validated_before_emission(self):
        with ml_exp.init(path=self.path) as run:
            run.log_train(step=3000, loss=Scalar(), lr=1e-3, grad_norm=1, tokens_per_sec=5)
            ml_exp.log_val(step=3000, loss=1.5, units={"loss": "nat"})
            for bad in ([], [{"x": 1}, {"z": 2}], {"columns": ["x"], "rows": [[float("nan")]]}):
                with self.assertRaises(ValueError):
                    run.log_eval(scores={"never": 1}, tables={"bad": bad}, step=3000)
            with self.assertRaises(ValueError):
                run.log_eval(scores={"f1": 1, "eval/f1": 2}, step=3000)
            ml_exp.log_eval(step=1000, checkpoint_id="ck-1", scores={"f1": 0.7},
                            tables={"eval/sweep": [{"n": 8, "value": 1}, {"value": 0, "n": 16}]})
            run.log({"train/loss": 1})
        rows = [json.loads(x) for x in self.path.read_text().splitlines()]
        self.assertEqual([r.get("name") for r in rows], [
            "train/loss", "train/lr", "optim/grad_norm", "perf/tokens_per_sec",
            "val/loss", "eval/f1", None, "train/loss"])
        self.assertEqual(rows[4]["unit"], "nat")
        self.assertEqual(rows[6]["table"]["rows"], [[8, 1], [16, 0]])
        self.assertEqual(rows[6]["table"]["checkpoint_id"], "ck-1")
        self.assertEqual(rows[7]["step"], 3001)

    def test_checkpoint_table_is_atomic_and_does_not_move_the_step(self):
        with ml_exp.init(path=self.path) as run:
            run.log({"train/loss": 1}, step=3500)
            for rows in ([], [[float("nan")]], [[{}]], [[1, 2]], [["a" * 66000]]):
                with self.assertRaises(ValueError):
                    run.log_table("eval/example", ["x"], rows, step=2000)
            with self.assertRaises(ValueError):
                run.log_table("eval/../bad", ["x"], [[1]], step=2000)
            ml_exp.log_table("eval/passkey", ["length", "acc"], [[512, 0.6]], step=2000)
        with ml_exp.init(path=self.path, append=True) as run:
            run.log({"train/loss": 0.9})
        _, table, tail = map(json.loads, self.path.read_text().splitlines())
        self.assertEqual(table["table"]["rows"], [[512, 0.6]])
        self.assertEqual(tail["step"], 3501)

    def test_recon_adapter_preserves_checkpoint_and_separates_the_table(self):
        import runpy
        example = Path(__file__).resolve().parents[2] / "docs/examples/recon_periodic.py"
        publish = runpy.run_path(str(example))["publish"]
        report = {
            "eval/val_loss": 3.0, "eval/passkey_acc_len512": 0.8,
            "global_step": 9537, "eval/passkey_acc_mean": 0.6,
            "tables": {"eval/passkey": {"columns": ["length", "accuracy"], "rows": [[512, 0.8]]}},
        }
        with patch.dict(os.environ, {"ML_EXP_METRICS_FILE": str(self.path)}):
            with self.assertRaises(ValueError):
                publish(report, 10000, "checkpoint-x")
            publish(report, 9537, "checkpoint-x")
        loss, score, table = map(json.loads, self.path.read_text().splitlines())
        self.assertEqual(loss["unit"], "nats/token")
        self.assertEqual(score["name"], "eval/passkey_acc_mean")
        self.assertEqual(table["table"]["step"], 9537)
        self.assertEqual(table["table"]["checkpoint_id"], "checkpoint-x")

    def test_pai_exec_launcher_decodes_inline_script(self):
        import base64
        import runpy
        import zlib

        server = Path(__file__).resolve().parents[1] / "crates/server/src"
        source = server / "backends/cloud/service/engine/exec.rs"
        launcher = source.read_text().split("fn build_exec_launcher_python()", 1)[1]
        # Exercise only the configuration reader, before any workspace or job I/O.
        reader, marker, _ = launcher.split('r#"', 1)[1].partition("\nwork = ")
        self.assertTrue(marker)
        module = self.path.parent / "reader.py"
        module.write_text(reader, encoding="utf-8")
        script = "# 'λ'\n" * (85 * 1024 // 7)
        packed = base64.b64encode(zlib.compress(script.encode())).decode("ascii")
        for cfg in ({"script": None, "script_zlib": packed}, {"script": script}):
            with patch.object(sys, "argv", ["fixture", json.dumps(cfg)]):
                decoded = runpy.run_path(str(module))["cfg"]
            self.assertEqual(decoded, {"script": script})

    def slurm_exec(self, **cfg):
        import shlex

        server = Path(__file__).resolve().parents[1] / "crates/server/src"
        source = server / "backends/slurm/service/engine/exec.rs"
        launcher = source.read_text().split('const SLURM_EXEC_LAUNCHER: &str = r#"', 1)[1]
        command = shlex.split(launcher.split('"#;', 1)[0])
        self.assertEqual(command[:3], ["python3", "-u", "-c"])
        self.assertEqual(len(command), 4)
        return subprocess.run([sys.executable, *command[1:]], capture_output=True, timeout=60,
                              input=json.dumps({"exec_id": "fixture", **cfg}).encode())

    def test_slurm_eval_stages_and_cleans_on_the_configured_filesystem(self):
        root = self.path.parent.resolve()
        script = "import os, sys; print(os.getcwd(), *map(os.environ.get, ('TMPDIR', 'TMP', 'TEMP')), " \
                 "open(sys.argv[0]).readline().strip(), sep='\\n'); sys.exit(7)"
        done = self.slurm_exec(eval_root=str(root), script="# fixture\n" + script,
                               env={"TMPDIR": "/tmp"})
        cwd, tmpdir, tmp, temp, head, marker = done.stdout.decode().splitlines()
        self.assertEqual(Path(cwd).parent, root)
        self.assertEqual({tmpdir, tmp, temp}, {cwd})
        self.assertEqual(head, "# fixture")
        self.assertEqual((marker, done.returncode), ("ML_EXPD_EXEC_EXIT=7", 7))
        self.assertFalse(Path(cwd).exists())

    def test_slurm_exec_sends_the_end_of_a_long_output(self):
        """The server keeps the first MiB. The scores of an evaluation are in the last line."""
        done = self.slurm_exec(script="for i in range(60000): print(i, 'x' * 40)\nprint('SCORES')")
        self.assertLess(len(done.stdout), 1024 * 1024)
        lines = done.stdout.decode().splitlines()
        self.assertEqual(lines[0].split()[0], "0")
        self.assertEqual(lines[-3].split()[0], "59999")
        self.assertEqual(lines[-2:], ["SCORES", "ML_EXPD_EXEC_EXIT=0"])
        self.assertEqual(sum("bytes of output are left out here" in line for line in lines), 1)

    def test_slurm_exec_stops_the_whole_command_at_its_limit(self):
        script = "import subprocess, sys, time; print('started', flush=True); " \
                 "print(subprocess.Popen(['sleep', '50']).pid, flush=True); "
        # The command itself may have ended, and left a child that keeps its output open.
        for last in ("time.sleep(50)", "sys.exit(0)"):
            done = self.slurm_exec(script=script + last, max_time_seconds=1)
            started, child, _, marker = done.stdout.decode().splitlines()
            self.assertEqual((started, marker), ("started", "ML_EXPD_EXEC_EXIT=timeout"))
            state = Path("/proc") / child / "stat"
            self.assertTrue(not state.exists() or state.read_text().split()[2] == "Z")

    def test_pai_exec_pushes_the_last_lines_within_the_request_limit(self):
        import io
        import runpy
        import shutil
        import uuid
        from contextlib import redirect_stdout
        from unittest.mock import MagicMock

        server = Path(__file__).resolve().parents[1] / "crates/server/src"
        source = server / "backends/cloud/service/engine/exec.rs"
        launcher = source.read_text().split("fn build_exec_launcher_python()", 1)[1]
        script = self.path.parent / "launcher.py"
        script.write_text(launcher.split('r#"', 1)[1].split('"#', 1)[0], encoding="utf-8")
        cfg = {"exec_id": uuid.uuid4().hex, "output_url": "http://server.invalid", "output_token": "t"}
        self.addCleanup(shutil.rmtree, f"/tmp/ml-exp-exec-{cfg['exec_id']}", True)
        many = "for i in range(3000): print(i, 'x' * 1000)\nprint('SCORES')"
        for command, end, least in ((many, "SCORES", 1000), ("print('x' * 2000000)", "x" * 2000000, 1)):
            cfg["script"] = command
            pushed = MagicMock()
            with patch.object(sys, "argv", ["fixture", json.dumps(cfg)]), redirect_stdout(io.StringIO()), \
                    patch("urllib.request.urlopen", pushed), self.assertRaises(SystemExit) as exc:
                runpy.run_path(str(script))
            self.assertEqual(exc.exception.code, 0)
            bodies = [call.args[0].data for call in pushed.call_args_list]
            self.assertLess(max(map(len, bodies)), 2 * 1024 * 1024)
            last = json.loads(bodies[-1])
            self.assertTrue(last["lines"] and last["lines"][-1] == end)
            self.assertEqual((last["exit_code"], last["finished"]), (0, True))
            self.assertGreaterEqual(len(last["lines"]), least)

    def attach_eval(self, state, code, checkpoint=""):
        client = Path(__file__).resolve().parents[1] / "crates/client/src/attach_eval/wrapper.rs"
        wrapper = client.read_text().split("pub fn build_attach_eval_python_wrapper()", 1)[1]
        env = {**os.environ, "MOUNTED_RUNS_JSON": json.dumps({"r": str(state)}),
               "ML_EXP_ATTACH_EVAL_RUN": "r", "ML_EXP_ATTACH_EVAL_CKPT_HINT": checkpoint,
               "ML_EXP_ATTACH_EVAL_ARGV_JSON": json.dumps([sys.executable, "-c", code])}
        return subprocess.run([sys.executable, "-c", wrapper.split('r#"', 1)[1].split('"#', 1)[0]],
                              capture_output=True, encoding="utf-8", cwd=state, env=env, timeout=60)

    def test_attach_eval_keeps_the_scores_beside_a_nan_and_an_invalid_byte(self):
        code = "import os, sys; sys.stdout.buffer.write(b'\\xff\\nML_EXP_METRIC {\"inline\": -Infinity}\\n'); " \
               "open(os.environ['EVAL_RESULTS_PATH'], 'w').write('{\"acc\": 0.5, \"loss\": NaN, \"big\": 1e999}')"
        done = self.attach_eval(self.path.parent, code)
        self.assertEqual(done.returncode, 0, done.stderr)
        payload = done.stdout.split("ML_EXPD_ATTACH_EVAL_JSON=", 1)[1]
        self.assertEqual(json.loads(payload, parse_constant=self.fail),
                         [{"acc": 0.5, "loss": None, "big": None}, {"inline": None}])
        self.assertIn("NaN or Infinity: loss, big, inline", done.stdout)

    def test_attach_eval_never_replaces_the_checkpoint_that_was_named(self):
        state = self.path.parent
        for name in ("step_100.pt", "step_200.pt"):
            (state / name).touch()
        code = "import os; print('evaluated', os.environ['CHECKPOINT_PATH'])"
        for checkpoint, used in ((None, "step_200.pt"), ("step_100.pt", "step_100.pt"), ("step_100", "step_100.pt")):
            done = self.attach_eval(state, code, checkpoint or "")
            self.assertIn(f"evaluated {state / used}", done.stdout)
        for checkpoint in ("step_300", str(state / "step_300.pt")):
            done = self.attach_eval(state, code, checkpoint)
            self.assertEqual(done.returncode, 2)
            self.assertNotIn("evaluated /", done.stdout)
            self.assertIn("ERROR: nothing in state/ is named", done.stdout)
            self.assertIn("step_100.pt, step_200.pt", done.stdout)

    def test_attach_eval_collects_only_fresh_outputs(self):
        import io
        import runpy
        from contextlib import redirect_stdout
        from unittest.mock import Mock

        root = self.path.parent.resolve()
        source = root / "snapshot"
        (source / "scripts").mkdir(parents=True)
        (source / "scripts" / "fixture").write_text("ready")
        (source / "outputs").mkdir()
        stale = source / "outputs" / "eval_results.json"
        stale.write_text('{"stale_score": 900}')
        (source / "outputs" / "metrics.jsonl").write_text('{"stale_metric": 800}')
        (source / "scripts" / "config.json").write_text('{"private_config": 700}')
        (source / "summary.json").write_text('{"old_summary": 600}')

        client = Path(__file__).resolve().parents[1] / "crates/client/src/attach_eval/wrapper.rs"
        wrapper = client.read_text().split("pub fn build_attach_eval_python_wrapper()", 1)[1]
        script = root / "wrapper.py"
        script.write_text(wrapper.split('r#"', 1)[1].split('"#', 1)[0])

        state = root / "demo" / "created" / "attempts" / "attempt-001" / "state"
        state.mkdir(parents=True)
        os.environ.update(MOUNTED_RUNS_JSON=json.dumps({"created": str(state)}),
                          ML_EXP_ATTACH_EVAL_RUN="created",
                          ML_EXP_ATTACH_EVAL_ATTEMPT="attempt-001")

        def evaluate(argv, *, cwd, env, **kwargs):
            self.assertEqual(env["STATE_DIR"], str(state))
            self.assertEqual(env["MOUNT_STATE_DIR"], str(state))
            self.assertNotIn("ML_EXP_SLURM_EVAL_SOURCE", env)
            self.assertEqual(env["PYTHONPATH"], expected_path)
            self.assertEqual(Path(cwd), source)
            self.assertEqual((Path(cwd) / "scripts" / "fixture").read_text(), "ready")
            self.assertEqual(argv, [str(source)])
            self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[0], str(source))
            output = Path(env["OUTPUT_DIR"])
            self.assertFalse(output.is_relative_to(source))
            self.assertEqual(list(output.iterdir()), [])
            (output / "linked.json").symlink_to(stale)
            os.link(stale, output / "history.json")
            nested = output / "scores"
            nested.mkdir()
            (nested / "result.json").write_text('{"nested": 4}')
            Path(env["EVAL_RESULTS_PATH"]).write_text('{"fresh": 3}')
            Path(env["ML_EXP_METRICS_FILE"]).write_text('{"current": 2}')
            return Mock(stdout=['ML_EXP_METRIC {"inline": 1}\n'], wait=Mock(return_value=0))

        os.environ.update(SOURCE_DIR=str(source),
                          ML_EXP_ATTACH_EVAL_ARGV_JSON=json.dumps(["$SOURCE_DIR"]))
        for initial in (source, root):
            if initial == source:
                os.environ["PYTHONPATH"] = str(source)
            else:
                os.environ["ML_EXP_SLURM_EVAL_SOURCE"] = "1"
                os.environ["PYTHONPATH"] = "existing"
            expected_path = str(source) if initial == source else str(source) + os.pathsep + "existing"
            captured = io.StringIO()
            with patch.object(Path, "cwd", return_value=initial), redirect_stdout(captured), \
                    patch.object(subprocess, "Popen", side_effect=evaluate) as launch:
                runpy.run_path(str(script))
            launch.assert_called_once()
            logs = captured.getvalue()
            self.assertNotRegex(logs, "private_config|old_summary|stale_")
            payload = logs.split("ML_EXPD_ATTACH_EVAL_JSON=", 1)[1]
            self.assertEqual(json.loads(payload), [
                {"current": 2}, {"fresh": 3}, {"nested": 4}, {"inline": 1}
            ])
            self.assertFalse(Path(launch.call_args.kwargs["env"]["OUTPUT_DIR"]).exists())

        # A successful child with no new metrics must not reuse a previous result.
        def stale_only(argv, *, cwd, env, **kwargs):
            self.assertEqual(Path(cwd), source)
            output = Path(env["OUTPUT_DIR"])
            self.assertEqual(list(output.iterdir()), [])
            (output / "history").symlink_to(source / "outputs", target_is_directory=True)
            Path(env["ML_EXP_METRICS_FILE"]).symlink_to(source / "outputs" / "metrics.jsonl")
            return Mock(stdout=[], wait=Mock(return_value=0))

        captured = io.StringIO()
        with patch.object(Path, "cwd", return_value=root), redirect_stdout(captured), \
                patch.object(subprocess, "Popen", side_effect=stale_only) as launch:
            runpy.run_path(str(script))
        launch.assert_called_once()
        logs = captured.getvalue()
        self.assertNotRegex(logs, "private_config|old_summary|stale_")
        self.assertEqual(json.loads(logs.split("ML_EXPD_ATTACH_EVAL_JSON=", 1)[1]), [])
        self.assertEqual(stale.read_text(), '{"stale_score": 900}')

        # No code requested: keep the gateway workspace and original import path.
        del os.environ["SOURCE_DIR"]
        del os.environ["ML_EXP_SLURM_EVAL_SOURCE"]
        with patch.object(Path, "cwd", return_value=root), redirect_stdout(io.StringIO()), \
                patch.object(subprocess, "Popen", return_value=Mock(
                    stdout=[], wait=Mock(return_value=0))) as launch:
            runpy.run_path(str(script))
        launch.assert_called_once()
        options = launch.call_args.kwargs
        self.assertEqual(options["cwd"], str(root))
        self.assertNotIn("SOURCE_DIR", options["env"])
        self.assertEqual(options["env"]["PYTHONPATH"], "existing")
        self.assertEqual(options["env"]["STATE_DIR"], str(state))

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
