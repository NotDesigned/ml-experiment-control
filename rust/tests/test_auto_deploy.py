"""What the unattended upgrade installs, and how it keeps its own files current. No network, no units."""
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
sys.path.insert(0, str(DEPLOY))
import auto_deploy

SHA = "a" * 40


class Gate(unittest.TestCase):
    """Release 1.1.0 is published and passed everything; the host runs 1.0.0."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.record("deploy")
        self.archive = self.root / "bundle.tar.gz"
        self.bundle()
        name = f"ml-expd-native-1.1.0-{auto_deploy.TARGET}.tar.gz"
        self.release = {"tag_name": "native-v1.1.0", "draft": False, "prerelease": False, "assets": [
            {"name": name, "digest": "sha256:" + auto_deploy.deploy.sha256(self.archive)}]}
        self.runs = {"rust-rewrite": [self.run_of("main", "push")],
                     "native-release": [self.run_of("native-v1.1.0", "workflow_dispatch")]}

    def record(self, action, version="1.0.0"):
        (self.root / "DEPLOYED.json").write_text(json.dumps({"action": action, "version": version}))

    def bundle(self, **changes):
        text = json.dumps({"source_commit": SHA, "version": "1.1.0", **changes}).encode()
        with tarfile.open(self.archive, "w:gz") as tar:
            info = tarfile.TarInfo("release-info.json")
            info.size = len(text)
            tar.addfile(info, io.BytesIO(text))

    @staticmethod
    def run_of(branch, event, **changes):
        return {"head_sha": SHA, "head_branch": branch, "event": event, "conclusion": "success",
                "head_repository": {"full_name": auto_deploy.REPO}, **changes}

    def api(self, path):
        if path == "releases/latest":
            return self.release
        if path == "git/ref/tags/native-v1.1.0":
            return {"object": {"type": "commit", "sha": SHA}}
        workflow = path.removeprefix("actions/workflows/").removesuffix(f".yml/runs?head_sha={SHA}")
        return {"workflow_runs": self.runs[workflow]}

    def installed(self):
        """What one timer run answers, and the deployments it starts."""
        checksum = auto_deploy.deploy.sha256(self.archive)
        with patch.object(auto_deploy, "api", self.api), \
                patch.object(auto_deploy.deploy, "fetch_bundle", return_value=(self.archive, checksum)), \
                patch.object(auto_deploy, "sync_tools"), \
                patch.object(auto_deploy.deploy, "command", return_value="installed") as command:
            try:
                answer = auto_deploy.check(self.root, None, True)
            except auto_deploy.deploy.Refused as error:
                answer = str(error)
        return answer, command.call_args_list

    def assert_waits(self, expected):
        answer, deployments = self.installed()
        self.assertIn(expected, answer)
        self.assertEqual(deployments, [])

    def test_a_release_that_passed_everything_is_installed_once(self):
        for action in ("deploy", "first install"):
            self.record(action)
            answer, deployments = self.installed()
            self.assertEqual(answer, "installed")
            self.assertEqual(len(deployments), 1)
            arguments = deployments[0].args
            self.assertEqual(arguments[arguments.index("--bundle") + 1], str(self.archive))
            self.assertEqual(arguments[-1], "--apply")

    def test_a_failed_deployment_has_time_to_bring_the_old_release_back(self):
        # Both services stop twice (120 and 90 s at most), and two releases get 120 s to answer.
        self.assertGreater(self.installed()[1][0].kwargs["timeout"], 2 * (120 + 90 + 120))

    def test_a_host_that_was_rolled_back_is_left_alone(self):
        for action in ("rollback", "automatic rollback"):
            self.record(action)
            self.assert_waits("Held after rollback")

    def test_only_a_newer_stable_release_is_considered(self):
        self.record("deploy", "1.1.0")
        self.assert_waits("No newer release")
        self.record("deploy", "1.2.0")
        self.assert_waits("No newer release")
        self.record("deploy")
        for change in ({"draft": True}, {"prerelease": True}, {"tag_name": "native-v1.1.0-rc1"}):
            with patch.dict(self.release, change):
                self.assert_waits("No stable release")

    def test_both_workflows_must_have_passed_for_exactly_this_commit(self):
        for workflow, runs in self.runs.items():
            for change in ({"conclusion": "failure"}, {"conclusion": None}, {"head_sha": "b" * 40},
                           {"head_branch": "other"}, {"event": "pull_request"},
                           {"head_repository": {"full_name": "someone/fork"}}):
                with self.subTest(workflow=workflow, change=change), \
                        patch.dict(self.runs, {workflow: [{**runs[0], **change}]}):
                    self.assert_waits("Waiting for successful main and release checks")
            with patch.dict(self.runs, {workflow: []}):
                self.assert_waits("Waiting for successful main and release checks")
            # GitHub lists the newest run first: a repeat that failed counts, not the older success.
            with patch.dict(self.runs, {workflow: [{**runs[0], "conclusion": "failure"}, runs[0]]}):
                self.assert_waits("Waiting for successful main and release checks")

    def test_an_archive_that_is_not_the_tested_release_is_refused(self):
        with patch.dict(self.release["assets"][0], {"digest": "sha256:" + "0" * 64}):
            self.assert_waits("checksum disagreement")
        for change in ({"source_commit": "b" * 40}, {"version": "1.1.1"}):
            self.bundle(**change)
            digest = "sha256:" + auto_deploy.deploy.sha256(self.archive)
            with patch.dict(self.release["assets"][0], {"digest": digest}):
                self.assert_waits("does not match tested source")


class SyncTools(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.tools = self.base / "tools"
        self.tools.mkdir()
        for path in DEPLOY.glob("*.py"):
            shutil.copy(path, self.tools)
        self.before = self.files()

    def files(self):
        return {path.name: path.read_text() for path in self.tools.iterdir()}

    def bundle(self, **changes):
        """A release whose tools are the present ones with `changes`."""
        archive = self.base / "bundle.tar.gz"
        files = {f"deploy/{name}": text for name, text in {**self.before, **changes}.items()}
        with tarfile.open(archive, "w:gz") as tar:
            for name, text in {**files, "deploy/server.example.json": "{}", "bin/ml-exp": "x"}.items():
                info = tarfile.TarInfo(name)
                info.size = len(text.encode())
                tar.addfile(info, io.BytesIO(text.encode()))
        return archive

    def test_a_release_brings_changed_tools_and_new_modules(self):
        changed = "import added\n" + self.before["release_bundle.py"]
        auto_deploy.sync_tools(self.bundle(**{"release_bundle.py": changed, "added.py": "A = 1\n"}), self.tools)
        self.assertEqual(self.files(), {**self.before, "release_bundle.py": changed, "added.py": "A = 1\n"})
        subprocess.run([sys.executable, "-B", str(self.tools / "auto_deploy.py"), "--help"],
                       check=True, capture_output=True)

    def test_tools_that_do_not_import_together_change_nothing(self):
        changed = "import missing_module\n" + self.before["release_bundle.py"]
        with self.assertRaises(subprocess.CalledProcessError):
            auto_deploy.sync_tools(self.bundle(**{"release_bundle.py": changed}), self.tools)
        self.assertEqual(self.files(), self.before)

    def test_unchanged_tools_are_not_rewritten(self):
        inodes = {path.name: path.stat().st_ino for path in self.tools.iterdir()}
        auto_deploy.sync_tools(self.bundle(), self.tools)
        self.assertEqual({path.name: path.stat().st_ino for path in self.tools.iterdir()}, inodes)


if __name__ == "__main__":
    unittest.main()
