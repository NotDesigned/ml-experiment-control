"""Exercise the deployment tool with fake services; no real unit is touched."""
import fcntl
import json
import os
from pathlib import Path
import tarfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from support.native_deploy import DeployCase, TOOL, digest, program


class Upgrade(DeployCase):
    def test_verification_only_changes_nothing(self):
        result = self.deploy(self.bundle("1.1.0"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)["applied"])
        self.assertEqual(self.version(), "1.0.0")
        self.assertEqual(self.calls(), [])
        self.assertFalse((self.root / "previous").exists())

    def test_apply_installs_release_and_pins_only_new_builds(self):
        result = self.deploy(self.bundle("1.1.0"), "--apply")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.version(), "1.1.0")
        worker = "sha256:" + digest(self.root / "bin/ml-exp-worker-rs")
        pinned = json.loads(self.cloud.read_text())["builds"]
        self.assertEqual(pinned["worker_sha256"], worker)
        # Where a job fetches the worker its Run froze, from this release and the next.
        store = Path(pinned["worker_store"])
        self.assertEqual(store, self.root.resolve() / "workers")
        first = store / worker.removeprefix("sha256:")
        self.assertEqual(digest(first), worker.removeprefix("sha256:"))
        self.assertEqual(first.stat().st_mode & 0o777, 0o555)
        self.assertEqual(self.deploy(self.bundle("1.2.0"), "--apply").returncode, 0)
        self.assertTrue(first.exists())
        self.assertEqual(len(list(store.iterdir())), 2)
        self.assertEqual(self.cloud.stat().st_mode & 0o777, 0o600)
        self.assertEqual(json.loads((self.root / "DEPLOYED.json").read_text())["source_commit"], "c" * 40)
        self.assertTrue((self.site / "ml_exp_worker/new.py").exists())
        self.assertFalse((self.site / "ml_exp_worker/old.py").exists())
        self.assertEqual((self.site / "ml_exp_worker/extra.dat").read_text(), "kept\n")
        calls = self.calls()
        self.assertLess(calls.index("stop api.service"), calls.index("stop builder.service"))
        self.assertLess(calls.index("start builder.service"), calls.index("start api.service"))

    def test_unhealthy_release_restores_previous_files_and_pin(self):
        before = self.cloud.read_text()
        self.unhealthy.add("1.1.0")
        result = self.deploy(self.bundle("1.1.0"), "--apply")
        self.assertEqual(result.returncode, 1)
        self.assertIn("restored 1.0.0", result.stderr)
        self.assertEqual(self.version(), "1.0.0")
        self.assertEqual(self.cloud.read_text(), before)
        self.assertTrue((self.site / "ml_exp_worker/old.py").exists())
        self.assertFalse((self.site / "ml_exp_worker/new.py").exists())
        self.assertEqual(self.calls()[-1], "start api.service")

    def test_rollback_past_worker_bootstrap_names_what_to_remove_first(self):
        self.assertEqual(self.deploy(self.bundle("1.1.0"), "--apply").returncode, 0)
        slots = self.registry / "cloud-submissions/slots"
        definition = {"source_id": "source." + "2" * 64, "executor": "dlc",
                      "base_image": "registry.example/base@sha256:" + "3" * 64, "dockerfile": "Dockerfile"}
        # The identity Rust computes, pinned in its own tests.
        bootstrap = "runtime.cedceae7140394af7a554cc33f1e5c9320d090eadcdd8a3f1629113c53f83e4f"
        (slots / f"{bootstrap}.runtime.json").write_text(json.dumps(
            {"project": "demo", "runtime_id": bootstrap, "definition": definition}))
        older = "runtime." + "1" * 64
        (slots / f"{older}.runtime.json").write_text(json.dumps(
            {"project": "demo", "runtime_id": older, "definition": definition}))
        result = self.run_tool("--rollback")
        self.assertEqual(result.returncode, 1)
        self.assertIn(f"{bootstrap}.runtime.json", result.stderr)
        self.assertNotIn(f"{older}.runtime.json", result.stderr)
        self.assertEqual(self.version(), "1.1.0")
        (slots / f"{bootstrap}.runtime.json").unlink()
        (slots / "preparation-a.setup.json").write_text(json.dumps({"runtime_identity": "worker-bootstrap.v1"}))
        result = self.run_tool("--rollback")
        self.assertEqual(result.returncode, 1)
        self.assertIn("preparation-a.setup.json", result.stderr)
        (slots / "preparation-a.setup.json").unlink()
        self.assertEqual(self.run_tool("--rollback").returncode, 0)
        self.assertEqual(self.version(), "1.0.0")

    def test_rollback_past_checkpoint_archive_names_the_runs_that_copy(self):
        capability = "ml-expd-worker-capability:checkpoint-archive.v1"
        self.assertEqual(self.deploy(self.bundle("1.1.0", tag=capability), "--apply").returncode, 0)
        slots = self.registry / "cloud-submissions/slots"
        copying = slots / ("a" * 64 + ".json")
        copying.write_text('{"launch_package":{"checkpoint_archive":true}}')
        (slots / ("b" * 64 + ".json")).write_text('{"launch_package":{}}')
        result = self.run_tool("--rollback")
        self.assertEqual(result.returncode, 1)
        self.assertIn(copying.name, result.stderr)
        self.assertNotIn("b" * 64, result.stderr)
        self.assertEqual(self.version(), "1.1.0")
        copying.unlink()
        self.assertEqual(self.run_tool("--rollback").returncode, 0)
        self.assertEqual(self.version(), "1.0.0")

    def test_a_later_rollback_needs_no_such_check(self):
        self.assertEqual(self.deploy(self.bundle("1.1.0"), "--apply").returncode, 0)
        self.assertEqual(self.deploy(self.bundle("1.2.0"), "--apply").returncode, 0)
        (self.base / "reads.json").unlink()
        self.assertEqual(self.run_tool("--rollback").returncode, 0)
        self.assertEqual(self.version(), "1.1.0")

    def test_a_damaged_stored_worker_is_replaced(self):
        tool = self.tool()
        worker = digest(self.root / "bin/ml-exp-worker-rs")
        tool.retain_worker(self.root)
        stored = self.root / "workers" / worker
        self.assertEqual(digest(stored), worker)
        stored.unlink()
        stored.write_text("damaged")
        tool.retain_worker(self.root)
        self.assertEqual(digest(stored), worker)
        self.assertEqual(stored.stat().st_mode & 0o777, 0o555)

    def test_explicit_rollback_restores_previous_release(self):
        self.assertEqual(self.deploy(self.bundle("1.1.0"), "--apply").returncode, 0)
        result = self.run_tool("--rollback")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.version(), "1.0.0")
        self.assertEqual(json.loads(self.cloud.read_text())["builds"]["worker_sha256"], "sha256:old")

    def test_smaller_bridge_removes_nested_modules_and_rollback_restores_them(self):
        removed = [self.site / "experiment_control/backends/nested.py",
                   self.site / "ml_exp_server/builds/nested.py",
                   self.site / "ml_exp_worker/nested.py"]
        for path in removed:
            path.parent.mkdir(exist_ok=True)
            path.write_text("nested = 1\n")
        before = {path: path.read_text() for path in removed}
        self.assertEqual(self.deploy(self.bundle("1.1.0"), "--apply").returncode, 0)
        for path in removed:
            self.assertFalse(path.exists(), path)
            self.assertTrue((self.root / "previous/python" / path.relative_to(self.site)).is_file())
        result = self.run_tool("--rollback")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual({path: path.read_text() for path in removed}, before)
        self.assertFalse((self.site / "experiment_control/new.py").exists())

    def test_other_files_in_bin_are_left_alone(self):
        other = self.root / "bin/operator-tool"
        program(other, other.name, "1.0.0")
        before = other.read_bytes()
        self.assertEqual(self.deploy(self.bundle("1.1.0"), "--apply").returncode, 0)
        self.assertEqual(other.read_bytes(), before)
        self.assertFalse((self.root / "previous/bin" / other.name).exists())
        self.assertEqual(self.run_tool("--rollback").returncode, 0)
        self.assertEqual(other.read_bytes(), before)

    def test_missing_publisher_lock_needs_no_proof_and_is_not_created(self):
        self.lock.unlink()
        result = self.deploy(self.bundle("1.1.0"), "--apply")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.version(), "1.1.0")
        self.assertFalse(self.lock.exists())

    def test_held_publisher_lock_refuses_and_restarts_services(self):
        with open(self.lock, "a") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            result = self.deploy(self.bundle("1.1.0"), "--apply")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(self.version(), "1.0.0")
        self.assertEqual(self.calls()[-1], "start api.service")

    def test_rewriting_the_cloud_config_keeps_its_owner(self):
        tool = self.tool()
        before = self.cloud.stat()
        with patch.object(os, "chown") as chown:
            tool.pin_worker(self.root, {"cloud_config": str(self.cloud)}, "sha256:new")
        self.assertEqual(chown.call_args.args[1:], (before.st_uid, before.st_gid))
        self.assertEqual(self.cloud.stat().st_mode & 0o777, 0o600)
        self.assertEqual(json.loads(self.cloud.read_text())["builds"]["worker_sha256"], "sha256:new")

    def test_rollback_without_retained_install_refuses(self):
        result = self.run_tool("--rollback")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(self.calls(), [])

    def test_active_build_refuses_without_stopping_anything(self):
        lock = self.state / "build.lock"
        with open(lock, "a") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            result = self.deploy(self.bundle("1.1.0"), "--apply")
        self.assertEqual(result.returncode, 1)
        self.assertIn("build.lock", result.stderr)
        self.assertEqual(self.version(), "1.0.0")
        self.assertEqual(self.calls(), [])

    def test_abnormal_api_exit_restarts_services_without_installing(self):
        self.status.write_text("1\n")
        result = self.deploy(self.bundle("1.1.0"), "--apply")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(self.version(), "1.0.0")
        self.assertEqual(self.calls()[-1], "start api.service")

    def test_refused_upgrade_keeps_the_retained_release(self):
        self.assertEqual(self.deploy(self.bundle("1.1.0"), "--apply").returncode, 0)
        self.status.write_text("1\n")
        self.assertEqual(self.deploy(self.bundle("1.2.0"), "--apply").returncode, 1)
        self.assertEqual(self.version(), "1.1.0")
        self.assertEqual(self.version(self.root / "previous"), "1.0.0")

    def test_failed_upgrade_is_recorded_even_when_the_old_release_does_not_answer(self):
        self.assertEqual(self.deploy(self.bundle("1.1.0"), "--apply").returncode, 0)
        self.unhealthy.update(("1.1.0", "1.2.0"))
        self.assertEqual(self.deploy(self.bundle("1.2.0"), "--apply").returncode, 1)
        self.assertEqual(self.version(), "1.1.0")
        recorded = json.loads((self.root / "DEPLOYED.json").read_text())
        self.assertEqual((recorded["version"], recorded["action"]), ("1.1.0", "automatic rollback"))

    def test_build_that_begins_while_the_api_stops_is_not_interrupted(self):
        tool, archive = self.tool(), self.bundle("1.1.0")
        settings = json.loads((self.root / "deployment.json").read_text())
        args = SimpleNamespace(bundle=archive, sha256=digest(archive), version=None, apply=True, health_timeout=2)
        with patch.dict(os.environ, {"PATH": f"{self.fake}:{os.environ['PATH']}"}), \
                patch.object(tool, "active_builds", side_effect=[[], ["build.lock"]]):
            with self.assertRaisesRegex(tool.Refused, "build.lock"):
                tool.deploy(self.root, settings, args)
        self.assertEqual(self.version(), "1.0.0")
        self.assertNotIn("stop builder.service", self.calls())
        self.assertEqual(self.calls()[-1], "start api.service")

    def test_downgrade_refuses(self):
        result = self.deploy(self.bundle("0.9.0"), "--apply")
        self.assertEqual(result.returncode, 1)
        self.assertIn("downgrade", result.stderr)
        self.assertEqual(self.calls(), [])

    def test_changed_binary_or_checksum_refuses(self):
        archive = self.bundle("1.1.0")
        result = self.run_tool("--bundle", archive, "--sha256", "0" * 64, "--apply")
        self.assertEqual(result.returncode, 1)
        source = self.base / "bundle-1.1.0-new"
        (source / "bin/ml-expd-rs").write_text('#!/bin/sh\necho "ml-expd-rs 1.1.0"\n')
        tampered = self.base / "tampered.tar.gz"
        with tarfile.open(tampered, "w:gz") as tar:
            for path in sorted(source.rglob("*")):
                if path.is_file():
                    tar.add(path, arcname=str(path.relative_to(source)))
        result = self.deploy(tampered, "--apply")
        self.assertEqual(result.returncode, 1)
        self.assertIn("does not match", result.stderr)
        self.assertEqual(self.calls(), [])

    def test_escaping_bundle_member_refuses(self):
        archive = self.base / "escape.tar.gz"
        outside = self.base / "evil"
        outside.write_text("x")
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(outside, arcname="../../evil-copy")
        result = self.deploy(archive, "--apply")
        self.assertEqual(result.returncode, 1)
        self.assertIn("unsafe", result.stderr)
        self.assertFalse((self.root.parent / "evil-copy").exists())


class Rollback(DeployCase):
    def setUp(self):
        super().setUp()
        self.assertEqual(self.deploy(self.bundle("1.1.0"), "--apply").returncode, 0)
        self.log.unlink()

    def change(self, path, **values):
        path.write_text(json.dumps({**json.loads(path.read_text()), **values}))

    def test_a_release_that_crashes_at_every_start_can_be_left(self):
        self.status.write_text("1\n")
        result = self.run_tool("--rollback")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.version(), "1.0.0")
        self.assertEqual(json.loads((self.root / "DEPLOYED.json").read_text())["action"], "rollback")

    def test_changes_an_operator_made_since_the_deploy_stay(self):
        self.change(self.cloud, allow_run_creation=False)
        self.assertEqual(self.run_tool("--rollback").returncode, 0)
        self.assertEqual(json.loads(self.cloud.read_text()),
                         {"builds": {"worker_sha256": "sha256:old"}, "allow_run_creation": False})
        self.assertEqual(self.cloud.stat().st_mode & 0o777, 0o600)

    def test_builds_enabled_since_the_deploy_get_the_retained_worker(self):
        (self.root / "previous/cloud_config.json").write_text("{}")
        self.assertEqual(self.run_tool("--rollback").returncode, 0)
        self.assertEqual(json.loads(self.cloud.read_text())["builds"]["worker_sha256"],
                         "sha256:" + digest(self.root / "bin/ml-exp-worker-rs"))

    def test_configuration_the_retained_release_refuses_stops_nothing(self):
        for path in (self.cloud, self.base / "server.json"):
            before = path.read_text()
            self.change(path, added_later=True)
            result = self.run_tool("--rollback", unknown_key="added_later")
            self.assertEqual(result.returncode, 1)
            self.assertIn("unknown field added_later", result.stderr)
            self.assertIn("previous/cloud_config.json", result.stderr)
            self.assertTrue(json.loads(path.read_text())["added_later"])
            path.write_text(before)
        bridge = self.root / "previous/python/ml_exp_server/image_builder.py"
        before = bridge.read_text()
        bridge.write_text('raise SystemExit("unknown builder key")\n')
        self.assertIn("unknown builder key", self.run_tool("--rollback").stderr)
        self.assertEqual((self.version(), self.calls()), ("1.1.0", []))
        bridge.write_text(before)
        self.assertEqual(self.run_tool("--rollback").returncode, 0)

    def test_a_running_build_is_interrupted_only_on_request(self):
        with open(self.state / "build.lock", "a") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            result = self.run_tool("--rollback")
            self.assertEqual(result.returncode, 1)
            self.assertIn("build.lock", result.stderr)
            self.assertEqual((self.version(), self.calls()), ("1.1.0", []))
            self.assertEqual(self.run_tool("--rollback", "--interrupt-builds").returncode, 0)
        self.assertEqual(self.version(), "1.0.0")


if __name__ == "__main__":
    unittest.main()
