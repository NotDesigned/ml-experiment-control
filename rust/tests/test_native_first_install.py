"""First installation, host settings and service accounts of the deploy tool."""
import json
import os
from pathlib import Path
import pwd
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from support.native_deploy import DeployCase, TOOL, digest


class FirstInstall(DeployCase):
    def settings(self, **changes):
        path = self.root / "deployment.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))

    def test_first_install_initializes_starts_and_records_on_an_empty_host(self):
        self.empty_host()
        archive = self.bundle("1.1.0")
        result = self.deploy(archive, "--first-install")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)["applied"])
        self.assertEqual(self.server_calls(), ["--check"])
        self.assertFalse((self.root / "bin").exists())
        self.assertEqual(self.calls(), [])

        result = self.deploy(archive, "--first-install", "--apply")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.server_calls(), ["--check", "--check", "--initialize"])
        self.assertEqual(self.version(), "1.1.0")
        self.assertTrue((self.site / "ml_exp_server/image_builder.py").exists())
        worker = "sha256:" + digest(self.root / "bin/ml-exp-worker-rs")
        self.assertEqual(json.loads(self.cloud.read_text())["builds"]["worker_sha256"], worker)
        self.assertEqual(self.calls(), ["start builder.service", "start api.service"])
        recorded = json.loads((self.root / "DEPLOYED.json").read_text())
        self.assertEqual((recorded["version"], recorded["action"]), ("1.1.0", "first install"))
        self.assertFalse((self.root / "previous").exists())

    def test_api_only_host_needs_no_builder_python_or_unit(self):
        self.empty_host()
        self.cloud.write_text("{}")
        self.settings(python=str(self.base / "no-builder/bin/python"))
        archive = self.bundle("1.1.0")
        result = self.deploy(archive, "--first-install")
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.deploy(archive, "--first-install", "--apply")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.server_calls(), ["--check", "--check", "--initialize"])
        self.assertEqual(self.calls(), ["start api.service"])
        self.assertEqual(self.cloud.read_text(), "{}")
        result = self.deploy(self.bundle("1.2.0"), "--apply")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.version(), "1.2.0")
        result = self.run_tool("--rollback")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.version(), "1.1.0")
        self.assertFalse([call for call in self.calls() if "builder.service" in call])

    def test_configured_builds_refuse_a_builder_python_that_cannot_import_the_bridge(self):
        self.empty_host()
        archive = self.bundle("1.1.0")
        self.settings(python=str(self.base / "no-builder/bin/python"))
        result = self.deploy(archive, "--first-install", "--apply")
        self.assertEqual(result.returncode, 1)
        self.assertIn("deployment refused", result.stderr)
        self.assertNotIn("--initialize", self.server_calls())
        self.assertFalse((self.root / "bin/ml-expd-rs").exists())
        self.assertEqual(self.calls(), [])

    def test_refused_builder_configuration_stops_the_deploy_before_any_change(self):
        archive = self.bundle("1.1.0", bridge='import sys\nsys.exit("refused: " + " ".join(sys.argv[1:]))\n')
        for args in ((), ("--apply",)):
            result = self.deploy(archive, *args)
            self.assertEqual(result.returncode, 1)
            self.assertIn(f"refused: --config {self.base / 'builder.json'} --check", result.stderr)
            self.assertEqual(self.version(), "1.0.0")
            self.assertEqual(self.calls(), [])

    def test_deployment_settings_must_name_the_builder_configuration(self):
        path = self.root / "deployment.json"
        settings = json.loads(path.read_text())
        del settings["builder_config"]
        path.write_text(json.dumps(settings))
        result = self.deploy(self.bundle("1.1.0"))
        self.assertEqual(result.returncode, 1)
        self.assertIn("deployment.json lacks builder_config", result.stderr)

    def test_first_install_refuses_any_trace_of_an_earlier_install(self):
        archive = self.bundle("1.1.0")
        self.assertIn("bin/ml-expd-rs exists", self.deploy(archive, "--first-install", "--apply").stderr)
        (self.root / "bin/ml-expd-rs").unlink()
        for name, make in (("previous", Path.mkdir), ("DEPLOYED.json", Path.touch)):
            path = self.root / name
            make(path)
            result = self.deploy(archive, "--first-install", "--apply")
            self.assertEqual(result.returncode, 1)
            self.assertIn(f"{name} exists", result.stderr)
            path.rmdir() if name == "previous" else path.unlink()
        self.assertEqual(self.server_calls(), [])
        self.assertEqual(self.calls(), [])
        self.assertEqual(json.loads(self.cloud.read_text())["builds"]["worker_sha256"], "sha256:old")

    def test_refused_initialization_leaves_the_host_ready_to_repeat(self):
        self.empty_host()
        archive = self.bundle("1.1.0")
        result = self.deploy(archive, "--first-install", "--apply", refuses="--initialize")
        self.assertEqual(result.returncode, 1)
        self.assertFalse((self.root / "bin/ml-expd-rs").exists())
        self.assertEqual(self.calls(), [])
        self.assertEqual(json.loads(self.cloud.read_text())["builds"]["worker_sha256"], "sha256:old")
        result = self.deploy(archive, "--first-install", "--apply")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_failed_check_or_missing_cloud_config_installs_nothing(self):
        self.empty_host()
        archive = self.bundle("1.1.0")
        result = self.deploy(archive, "--first-install", "--apply", refuses="--check")
        self.assertEqual(result.returncode, 1)
        self.assertNotIn("--initialize", self.server_calls())
        self.cloud.unlink()
        result = self.deploy(archive, "--first-install", "--apply")
        self.assertEqual(result.returncode, 1)
        self.assertNotIn("--initialize", self.server_calls())
        self.assertFalse((self.root / "bin/ml-expd-rs").exists())

    def test_missing_client_config_or_token_is_refused_before_any_change(self):
        self.empty_host()
        archive = self.bundle("1.1.0")
        for name in ("token", "client.json"):
            (self.base / name).unlink()
            result = self.deploy(archive, "--first-install", "--apply")
            self.assertEqual(result.returncode, 1)
            self.assertIn(str(self.base / name), result.stderr)
            self.assertNotIn("--initialize", self.server_calls())
            self.assertEqual(self.calls(), [])

    def test_unhealthy_first_install_stops_units_and_an_ordinary_apply_records_it(self):
        self.empty_host()
        archive = self.bundle("1.1.0")
        self.unhealthy.add("1.1.0")
        result = self.deploy(archive, "--first-install", "--apply")
        self.assertEqual(result.returncode, 1)
        self.assertIn("stays installed", result.stderr)
        self.assertEqual(self.calls()[-2:], ["stop api.service", "stop builder.service"])
        self.assertFalse((self.root / "DEPLOYED.json").exists())
        self.assertFalse((self.root / "previous").exists())
        self.assertEqual(self.version(), "1.1.0")
        self.unhealthy.clear()
        result = self.deploy(archive, "--apply")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads((self.root / "DEPLOYED.json").read_text())["action"], "deploy")

    def test_ordinary_deploy_on_an_empty_host_names_first_install(self):
        self.empty_host()
        result = self.deploy(self.bundle("1.1.0"), "--apply")
        self.assertEqual(result.returncode, 1)
        self.assertIn("--first-install", result.stderr)
        self.assertEqual(self.calls(), [])

    def test_root_runs_the_server_as_the_units_account_and_refuses_without_one(self):
        tool = self.tool()
        settings = {"api_unit": "api.service"}
        with patch.object(os, "geteuid", return_value=1000), \
                patch.object(tool, "command", side_effect=AssertionError("not root")):
            self.assertEqual(tool.service_account(settings), {"cwd": "/"})
        account = SimpleNamespace(pw_uid=1234, pw_gid=5678)
        with patch.object(os, "geteuid", return_value=0), patch.object(tool, "command", return_value="svc"), \
                patch.object(pwd, "getpwnam", return_value=account) as lookup:
            become = tool.service_account(settings)["preexec_fn"]
            lookup.assert_called_once_with("svc")
            with patch.object(os, "setgroups") as groups, patch.object(os, "setgid") as gid, \
                    patch.object(os, "setuid") as uid, patch.object(os, "umask") as umask:
                become()
            groups.assert_called_once_with([])
            gid.assert_called_once_with(5678)
            uid.assert_called_once_with(1234)
            umask.assert_called_once_with(0o077)
        with patch.object(os, "geteuid", return_value=0), patch.object(tool, "command", return_value=""):
            with self.assertRaisesRegex(tool.Refused, "no service account"):
                tool.service_account(settings)

    def test_deployment_example_is_complete_and_locks_are_under_the_registry(self):
        tool = self.tool()
        deploy = TOOL.parent
        example = json.loads((deploy / "deployment.example.json").read_text())
        self.assertEqual(set(example), set(tool.SETTINGS))
        registry = json.loads((deploy / "reads.example.json").read_text())["registry_root"]
        self.assertEqual(example["publisher_locks"], [f"{registry}/submissions/.publisher.lock",
                                                      f"{registry}/cloud-submissions/.publisher.lock"])
        for name in ("ml-expd.service", "ml-expd-builder.service"):
            self.assertNotIn("ml-expd/", (deploy / name).read_text())


if __name__ == "__main__":
    unittest.main()
