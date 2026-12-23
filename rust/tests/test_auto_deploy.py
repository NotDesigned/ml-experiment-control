"""How the unattended upgrade keeps its own files current. No network, no units."""
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
sys.path.insert(0, str(DEPLOY))
import auto_deploy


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
