"""A disposable host, release bundles and fake units for tests of the deploy tool."""
import hashlib
import http.server
import importlib.util
import json
import os
from pathlib import Path
import pwd
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import threading

TOOL = Path(__file__).resolve().parents[2] / "deploy/deploy_native.py"
BINARIES = ("ml-exp", "ml-expd-rs", "ml-exp-worker-rs")
TARGET = "x86_64-unknown-linux-gnu"


def program(path, name, version, tag=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\n# {tag}\n[ "$1" = --version ] && echo "{name} {version}" && exit 0\n'
                    '[ -n "$FAKE_SERVER_LOG" ] && echo "$3" >> "$FAKE_SERVER_LOG"\n'
                    '[ "$3" = "$FAKE_SERVER_REFUSES" ] && exit 1\n'
                    # An unknown key in the server configuration or the cloud file it names.
                    'cloud=$(sed -n \'s/.*"cloud_config": "\([^"]*\)".*/\\1/p\' "$2")\n'
                    '[ -n "$FAKE_UNKNOWN_KEY" ] && grep -q "$FAKE_UNKNOWN_KEY" "$2" "$cloud" '
                    '&& echo "unknown field $FAKE_UNKNOWN_KEY" && exit 1\nexit 0\n')
    path.chmod(0o755)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class DeployCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.root = self.base / "root"
        self.site = self.base / "site"
        self.state = self.base / "builder"
        self.state.mkdir()
        for name in BINARIES:
            program(self.root / "bin" / name, name, "1.0.0")
        for package in ("experiment_control", "ml_exp_server", "ml_exp_worker"):
            (self.site / package).mkdir(parents=True)
            (self.site / package / "old.py").write_text("old = 1\n")
            (self.site / package / "extra.dat").write_text("kept\n")
        (self.site / "ml_exp_server/image_builder.py").write_text("old = 1\n")
        self.cloud = self.base / "cloud.json"
        self.cloud.write_text(json.dumps({"builds": {"worker_sha256": "sha256:old"}}))
        self.cloud.chmod(0o600)
        self.lock = self.base / "publisher.lock"
        self.lock.touch()
        self.server_log = self.base / "server.log"
        self.registry = self.base / "registry"
        (self.registry / "cloud-submissions/slots").mkdir(parents=True)
        (self.base / "reads.json").write_text(json.dumps({"registry_root": str(self.registry)}))
        (self.base / "server.json").write_text(json.dumps(
            {"read_config": str(self.base / "reads.json"), "cloud_config": str(self.cloud)}))
        token = self.base / "token"
        token.write_text("secret\n")

        root, test = self.root, self

        class Health(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                version = subprocess.check_output([str(root / "bin/ml-expd-rs"), "--version"],
                                                  text=True).split()[1]
                if version in test.unhealthy:
                    version = "broken"
                body = json.dumps({"status": "ok", "server_version": version}).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.unhealthy = set()
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Health)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        client = self.base / "client.json"
        client.write_text(json.dumps({"url": f"http://127.0.0.1:{server.server_port}",
                                      "token_file": str(token)}))
        (self.root / "deployment.json").write_text(json.dumps({
            "api_unit": "api.service", "builder_unit": "builder.service",
            "server_config": str(self.base / "server.json"), "client_config": str(client),
            "cloud_config": str(self.cloud), "builder_config": str(self.base / "builder.json"),
            "builder_state": str(self.state),
            "python": sys.executable, "python_site_packages": str(self.site),
            "publisher_locks": [str(self.lock)]}))
        self.fake = self.base / "fake-bin"
        self.fake.mkdir()
        self.log = self.base / "systemctl.log"
        self.status = self.base / "api-status"
        self.status.write_text("0\n")
        systemctl = self.fake / "systemctl"
        systemctl.write_text(
            f'#!/bin/sh\n[ "$4" = User ] && echo {pwd.getpwuid(os.geteuid()).pw_name} && exit 0\n'
            f'echo "$1 $2" >> {self.log}\n'
            f'[ "$1" = show ] && cat {self.status}\nexit 0\n')
        systemctl.chmod(0o755)

    def bundle(self, version, tag="new", bridge=""):
        source = self.base / f"bundle-{version}-{tag}"
        assets = []
        for name in BINARIES:
            program(source / "bin" / name, name, version, tag)
            assets.append({"executable": name, "target": TARGET,
                           "sha256": digest(source / "bin" / name)})
        (source / "native-release.json").write_text(json.dumps({"version": version, "assets": assets}))
        python = {}
        for name in ("experiment_control/new.py", "ml_exp_server/image_builder.py", "ml_exp_worker/new.py"):
            path = source / "python" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"tag = {tag!r}\n" + (bridge if name.endswith("image_builder.py") else ""))
            python[name] = digest(path)
        (source / "release-info.json").write_text(json.dumps(
            {"version": version, "source_commit": "c" * 40, "python": python}))
        archive = self.base / f"{source.name}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for path in sorted(source.rglob("*")):
                if path.is_file():
                    tar.add(path, arcname=str(path.relative_to(source)))
        return archive

    def run_tool(self, *args, refuses="", unknown_key=""):
        env = {**os.environ, "PATH": f"{self.fake}:{os.environ['PATH']}",
               "FAKE_SERVER_LOG": str(self.server_log), "FAKE_SERVER_REFUSES": refuses,
               "FAKE_UNKNOWN_KEY": unknown_key}
        return subprocess.run([sys.executable, str(TOOL), "--root", str(self.root),
                               "--health-timeout", "2", *map(str, args)],
                              env=env, capture_output=True, text=True, timeout=60)

    def deploy(self, archive, *args, **kwargs):
        return self.run_tool("--bundle", archive, "--sha256", digest(archive), *args, **kwargs)

    def empty_host(self):
        shutil.rmtree(self.root / "bin")
        shutil.rmtree(self.site)

    def server_calls(self):
        return self.server_log.read_text().splitlines() if self.server_log.exists() else []

    def version(self, installed=None):
        return subprocess.check_output([str((installed or self.root) / "bin/ml-expd-rs"), "--version"],
                                       text=True).split()[1]

    def calls(self):
        return self.log.read_text().splitlines() if self.log.exists() else []

    def tool(self):
        sys.path.insert(0, str(TOOL.parent))
        self.addCleanup(sys.path.remove, str(TOOL.parent))
        spec = importlib.util.spec_from_file_location("deploy_native_under_test", TOOL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
