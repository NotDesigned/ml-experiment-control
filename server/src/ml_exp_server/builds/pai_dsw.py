"""An opt-in CPU DSW publisher; existing source and OCI receipt contracts remain.

Control operations use the signed SDK. The PAI CLI supplies its supported MCP
file/command channel, isolated from the operator's CLI profile and credentials.
"""
from __future__ import annotations

from ml_exp_worker import source_path

import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import time
import uuid
import io
import shlex
from dockerfile_parse import DockerfileParser

from experiment_control.backends.pai_api import PaiAPI, PaiError, component
from experiment_control.redaction import redact_line
from experiment_control.runner import run_process

from .builder_client import BuildTransportError, IMAGE
from .image_build_context import BUILD_LOG, BUILD_PROGRESS
from ..data.registry_transport import Registry, MANIFEST, OCI_MANIFEST, digest, registry_auth
from ..runs.execution_progress import record_progress
from ..storage import atomic_json
from ..pai_storage import PaiStorage


# A DSW reports Running before its MCP gateway answers, so the first calls can meet
# "failed to reach paimcp ... HTTP 502". These cover a couple of minutes of that.
TRANSFER_DELAYS = (5, 10, 20, 40, 60)


def verify_network(expected, reported):
    """PAI can return an empty route for either requested interface."""
    actual = reported if isinstance(reported, dict) else {}
    mismatches = sorted(k for k, v in expected.items() if actual.get(k) != v)
    route = actual.get("DefaultRoute")
    if route not in ("", "eth0", "eth1"):
        mismatches.append("DefaultRoute")
    if mismatches:
        raise BuildTransportError("PAI_DSW_NETWORK_MISMATCH", {
            "publication_uncertain": True, "scheduler_submitted": False,
            "mismatched_fields": mismatches,
            "actual_route": route if route in ("", "eth0", "eth1") else "unknown"})


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1024**2):
            value.update(chunk)
    return value.hexdigest()


def durable_status(output):
    """The status is printed after the build's own output, which can contain anything."""
    lines = [line.removeprefix("ML_EXPD_DSW_STATUS_JSON=") for line in output.splitlines()
             if line.startswith("ML_EXPD_DSW_STATUS_JSON=")]
    if not lines:
        raise ValueError("DSW durable build status is unavailable")
    return json.loads(lines[-1])


class DswPublisher:
    def __init__(self, builder):
        self.builder, self.config = builder, builder.config["pai_dsw"]
        self.timeout = builder.config.get("timeout_seconds", 600)
        if type(self.timeout) is not int or not 0 < self.timeout <= 14400:
            raise ValueError("DSW build timeout_seconds must be a positive integer of at most 4 hours")
        self.api = PaiAPI.from_environment()
        self.instance = None
        self.identity = None
        self.name = None
        self.secrets = []

    def datasets(self):
        return PaiStorage(self.config, self.api).datasets()

    def role(self):
        return PaiStorage(self.config, self.api).role()

    def repeatable(self, args, private, **options):
        """Only for a call with the same result however often it reaches DSW."""
        for number, delay in enumerate(TRANSFER_DELAYS, 1):
            try:
                return self.cli(args, private, **options)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                self.log_output("DSW transfer retry " + str(number) + ": " + type(error).__name__)
                time.sleep(delay)
        return self.cli(args, private, **options)

    def upload(self, source, target, private):
        """Use small parts below MCP's practical request size, then verify SHA256."""
        source = Path(source)
        if source.stat().st_size <= 512 * 1024:
            self.repeatable(["dsw", "instance", "cp", str(source), "dsw:" + target,
                             "--instance", self.instance], private, timeout=180, quiet=True)
            return
        parts = []
        with tempfile.TemporaryDirectory(prefix="dsw-parts-", dir=self.builder.root) as directory:
            with source.open("rb") as stream:
                while chunk := stream.read(512 * 1024):
                    suffix = ".part-" + str(len(parts))
                    path = Path(directory) / ("payload" + suffix)
                    path.write_bytes(chunk)
                    self.repeatable(["dsw", "instance", "cp", str(path), "dsw:" + target + suffix,
                                     "--instance", self.instance], private, timeout=180, quiet=True)
                    parts.append(target + suffix)
                    path.unlink()
        # A lost reply may hide a success, or a first run still going, so each run assembles
        # its own copy, publishes it whole, and finds its work done if the target is right.
        code = ("from pathlib import Path; import hashlib, os\n"
                "parts=" + repr(parts) + "; target=Path(" + repr(target) + "); "
                "expected=" + repr(file_sha(source)) + "\n"
                "def sha(path):\n"
                "    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()\n"
                "if not (target.exists() and sha(target) == expected):\n"
                "    stage=target.with_name(target.name + '.' + str(os.getpid()))\n"
                "    with stage.open('wb') as f:\n"
                "        for p in parts: f.write(Path(p).read_bytes())\n"
                "    if sha(stage) != expected: raise ValueError('DSW transfer SHA256 differs')\n"
                "    os.replace(stage, target)\n"
                "for p in parts: Path(p).unlink(missing_ok=True)")
        self.repeatable(["dsw", "instance", "exec", self.instance, "--code", code], private, quiet=True)

    def shutdown_timer(self):
        """Cloud-side stop budget survives a lost CLI or API-host process."""
        budget_ms = min(self.timeout + 1200, 14400) * 1000
        path = "/api/v2/instances/" + self.instance + "/shutdowntimer"
        self.api.request("pai-dsw", "CreateInstanceShutdownTimer", path,
                         method="POST", body={"RemainingTimeInMs": budget_ms})
        value = self.api.request("pai-dsw", "GetInstanceShutdownTimer", path)
        if (value.get("InstanceId") != self.instance or value.get("Success") is not True
                or type(value.get("RemainingTimeInMs")) is not int
                or not 0 < value["RemainingTimeInMs"] <= budget_ms):
            raise ValueError("DSW cloud shutdown timer could not be verified")

    def build(self, remote, private):
        # MCP's HTTPS gateway cannot hold a long build open. Start once, then
        # observe durable status and bounded log deltas using short requests.
        code = ("from pathlib import Path; import subprocess; root=Path(" + repr(remote) + "); "
                "(root/'started').open('x').close(); "
                "subprocess.Popen(['python3',str(root/'worker.py'),str(root)], "
                "stdin=subprocess.DEVNULL,stdout=(root/'build.log').open('wb'), "
                "stderr=subprocess.STDOUT,start_new_session=True)")
        deadline, offset = time.monotonic() + self.timeout, 0
        failures = 0
        try:
            self.cli(["dsw", "instance", "exec", self.instance, "--code", code], private, timeout=45)
        except (OSError, ValueError, subprocess.SubprocessError):
            # The start may have reached DSW. Observe its durable state instead
            # of replaying Popen or deleting a possibly running build.
            self.phase("WAITING_DSW_OBSERVATION", "Start acknowledgement unavailable; observing the same CPU build")
        while True:
            code = ("from pathlib import Path; import json; root=Path(" + repr(remote) + "); "
                    "p=root/'build.log'; f=p.open('rb'); f.seek(" + str(offset) + "); chunk=f.read(65536); "
                    "offset=f.tell(); f.close(); print(chunk.decode('utf-8',errors='replace'),end=''); "
                    "s=root/'status.json'; state=json.loads(s.read_text()) if s.exists() else {'status':'RUNNING'}; "
                    "state['log_offset']=offset; print('\\nML_EXPD_DSW_STATUS_JSON='+json.dumps(state))")
            try:
                output = self.cli(["dsw", "instance", "exec", self.instance, "--code", code], private, timeout=45,
                                  quiet=True)
                self.write_log("\n".join(line for line in output.splitlines()
                                         if not line.startswith("ML_EXPD_DSW_STATUS_JSON=")))
                state = durable_status(output)
                if not isinstance(state, dict):
                    raise ValueError("DSW durable build status is not an object")
                position = state["log_offset"]
                if type(position) is not int or position < offset or state.get("status") not in {"RUNNING", "SUCCEEDED", "FAILED"}:
                    raise ValueError("DSW build status or log position is invalid")
                offset = position
            except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
                failures += 1
                details = {"instance_id": self.instance, "phase": "BUILDING_ON_DSW",
                           "reason": "DSW_OBSERVATION_UNAVAILABLE", "error_class": type(error).__name__,
                           "log_offset": offset, "poll_failures": failures, "timeout_seconds": self.timeout,
                           "publication_uncertain": True, "scheduler_submitted": False}
                if time.monotonic() >= deadline:
                    raise BuildTransportError("PAI_DSW_BUILD_TIMEOUT", details) from None
                self.phase("WAITING_DSW_OBSERVATION", "Build status unavailable; retrying observation of the same CPU build")
                self.log_output("DSW observation retry " + str(failures) + ": " + type(error).__name__)
                time.sleep(3)
                continue
            if state["status"] == "SUCCEEDED":
                return state["receipt"]
            if state["status"] != "RUNNING" or time.monotonic() > deadline:
                raise BuildTransportError("PAI_DSW_BUILD_FAILED" if state["status"] == "FAILED" else "PAI_DSW_BUILD_TIMEOUT", {
                    "instance_id": self.instance, "phase": "BUILDING_ON_DSW", "log_offset": offset,
                    "reason": "DSW_WORKER_FAILED" if state["status"] == "FAILED" else "DSW_BUILD_BUDGET_EXHAUSTED",
                    "error_class": state.get("error_class", "ValueError"), "poll_failures": failures,
                    "timeout_seconds": self.timeout, "publication_uncertain": True, "scheduler_submitted": False})
            self.phase("BUILDING_ON_DSW", "Docker build running; observed " + str(offset) + " log bytes")
            time.sleep(3)

    def phase(self, phase, message):
        path = BUILD_PROGRESS.get()
        if path:
            record_progress(path, phase, message,
                            timeout_seconds=self.timeout if phase == "BUILDING_ON_DSW" else None)

    def record(self, phase, **details):
        previous = json.loads(self.lease.read_text()) if self.lease.exists() else {}
        value = {**previous, "bundle_id": self.identity, "instance_id": self.instance, "name": self.name,
                 "region": self.api.config["region"], "workspace_id": self.config["workspace_id"],
                 "quota_id": self.config["quota_id"], "repository": self.builder.config["repository"],
                 "datasets": self.datasets(), "phase": phase, "gpu": 0, **details}
        atomic_json(self.lease, value)

    def checked_instance(self):
        value = self.api.request("pai-dsw", "GetInstance", "/api/v2/instances/" + component(self.instance))
        if (value.get("InstanceId") != self.instance or value.get("InstanceName") != self.name
                or str(value.get("WorkspaceId")) != str(self.config["workspace_id"])
                or value.get("ResourceId") != self.config["quota_id"]
                or value.get("RequestedResource", {}).get("GPU") != "0"
                or value.get("RequestedResource", {}).get("CPU") != "4"
                or value.get("RequestedResource", {}).get("Memory") != "8Gi"
                or {"Key": "ml-expd.bundle", "Value": self.identity} not in value.get("Labels", [])):
            raise ValueError("DSW builder ownership or zero-GPU identity differs")
        return value

    def cli(self, args, private, *, timeout=120, quiet=False):
        """A quiet call is logged only if it fails; its caller decides what a person sees."""
        env = {**os.environ, "PAI_CONFIG_DIR": str(private)}
        result = run_process([self.config.get("pai_bin", "/usr/local/bin/pai"),
                              "--profile", "ml-expd", "--region", self.api.config["region"], *args],
                             env=env, text=True, timeout=timeout)
        text = self.redacted(result.stdout + "\n" + result.stderr)
        if not quiet or result.returncode:
            self.write_log(text)
        if result.returncode:
            raise ValueError("DSW transfer or remote build failed; inspect bounded builder logs")
        return text

    def redacted(self, text):
        for key in ("access_key_id", "access_key_secret", "security_token"):
            if self.api.config.get(key):
                text = text.replace(self.api.config[key], "[redacted]")
        for secret in self.secrets:
            text = text.replace(secret, "[redacted]")
        text = re.sub(r"(https?://[^\s?]+)\?[^\s]+", r"\1?[redacted]", text)
        return "\n".join(redact_line(line)[:8192] for line in text.splitlines())[-2*1024**2:]

    def log_output(self, text):
        text = self.redacted(text)
        self.write_log(text)
        return text

    def write_log(self, text):
        text = "\n".join(line for line in text.splitlines() if line.strip())
        log = BUILD_LOG.get() if text else None
        if log:
            with Path(log).open("a") as f:
                f.write(text + "\n")
        return text

    def startup_failure(self, value):
        details = {"instance_id": self.instance, "status": value.get("Status"),
                   "publication_uncertain": True, "scheduler_submitted": False}
        try:
            lifecycle = self.api.request("pai-dsw", "GetLifecycle",
                                         "/api/v2/instances/" + self.instance + "/lifecycle", query={"Limit": 1})
            rows = [row for session in lifecycle.get("Lifecycle", []) for row in session]
        except PaiError as error:
            rows = []
            details["diagnostic_query_error"] = error.code
        reason = next((row.get("ReasonMessage") for row in reversed(rows) if row.get("ReasonMessage")),
                      value.get("ReasonMessage"))
        if reason:
            details["reason"] = self.log_output(str(reason))[-4096:]
        self.record("STARTUP_FAILED", startup_diagnostic=details)
        raise BuildTransportError("PAI_DSW_STARTUP_FAILED", details)

    def cleanup(self):
        value = self.checked_instance()
        if value.get("Status") not in {"Stopped", "Failed", "Deleted", "Stopping"}:
            self.api.request("pai-dsw", "StopInstance", "/api/v2/instances/" + self.instance + "/stop", method="PUT")
        deadline = time.monotonic() + 180
        while self.checked_instance().get("Status") not in {"Stopped", "Failed", "Deleted"}:
            if time.monotonic() > deadline:
                raise ValueError("owned DSW stop remains uncertain")
            time.sleep(3)
        self.api.request("pai-dsw", "DeleteInstance", "/api/v2/instances/" + self.instance, method="DELETE")
        self.record("DELETE_REQUESTED")

    def publish(self, tag, context):
        match = re.fullmatch(re.escape(self.builder.config["repository"]) + r":bundle-([0-9a-f]{64})", tag)
        if not match or any(not self.config.get(k) for k in ("workspace_id", "quota_id", "image_id")):
            raise ValueError("DSW publisher requires fixed scope and a Docker-enabled image")
        datasets = self.datasets()
        role = self.role()
        route = self.config.get('default_route', 'eth0')
        if route not in ('eth0', 'eth1') or route == 'eth1' and not self.config.get('user_vpc'):
            raise ValueError('DSW default_route requires eth0 or an explicitly configured eth1 VPC')
        self.identity = match[1]
        self.lease = self.builder.root / (self.identity + ".dsw.json")
        if self.lease.exists():
            from .pai_build_recovery import preserve_deleted_lease
            preserve_deleted_lease(self.builder, self.identity)
        host = tag.split("/", 1)[0]
        auths = json.loads(Path(self.builder.config["registry_auth_file"]).read_text())["auths"]
        auth = registry_auth(auths, host)
        if not isinstance(auth, dict) or not isinstance(auth.get("auth"), str) or b":" not in base64.b64decode(auth["auth"], validate=True):
            raise ValueError("DSW target registry authentication is unavailable")
        self.secrets = [auth["auth"], base64.b64decode(auth["auth"]).decode().split(":", 1)[1]]
        self.secrets = [secret for secret in self.secrets if secret]
        nonce = uuid.uuid4().hex
        self.name = "ml_exp_build_" + nonce[:12]
        body = {"WorkspaceId": self.config["workspace_id"], "ResourceId": self.config["quota_id"],
                "InstanceName": self.name, "ImageId": self.config["image_id"], "Accessibility": "PRIVATE",
                "RequestedResource": {"CPU": "4", "Memory": "8Gi", "GPU": "0"},
                "DockerConfig": {"Enable": True, "ContainersLimit": 2}, "OversoldType": "ForbiddenQuotaOverSold",
                "Labels": [{"Key": "ml-expd.bundle", "Value": self.identity}]}
        if datasets:
            body["Datasets"] = datasets
        if self.config.get("cpfs_uri"):
            body["WorkspaceSource"] = "/mnt/ml-expd-personal"
        if "user_vpc" in self.config:
            body["UserVpc"] = {**self.config["user_vpc"], "DefaultRoute": route}
        if role is not None:
            body["CredentialConfig"] = {"Enable": True, "AliyunEnvRoleKey": "0", "Configs": [
                {"Key": "0", "Type": "Role", "Roles": [
                    {"RoleArn": role[0], "RoleType": "service", "AssumeRoleFor": role[1]}]}]}
        self.record("CREATE_INTENT")
        self.phase("STARTING_DSW_BUILDER", "Starting a private 4CPU/8GiB/0GPU DSW in the fixed resource quota")
        try:
            created = self.api.request("pai-dsw", "CreateInstance", "/api/v2/instances", method="POST", body=body)
            self.instance = component(created.get("InstanceId"))
            self.record("CREATED")
            self.checked_instance()
            self.shutdown_timer()
            end = time.monotonic() + 600
            while True:
                value = self.checked_instance()
                if value.get("Status") == "Running":
                    break
                if value.get("Status") in {"Failed", "Stopped", "Deleted"} or time.monotonic() > end:
                    self.startup_failure(value)
                time.sleep(5)
            if 'user_vpc' in self.config:
                verify_network(self.config["user_vpc"], value.get("UserVpc"))
            with tempfile.TemporaryDirectory(prefix="dsw-context-", dir=self.builder.root) as directory:
                local = Path(directory)
                private = local / "cli"
                private.mkdir(mode=0o700)
                cli_config = {k: self.api.config[k] for k in ("access_key_id", "access_key_secret", "security_token", "region", "workspace_id") if k in self.api.config}
                cli_config["workspace_id"] = self.config["workspace_id"]
                atomic_json(private / "config.json", {"profiles": {"ml-expd": cli_config}, "defaults": {"profile": "ml-expd"}})
                archive = local / "context.tar"
                with tarfile.open(archive, "w") as tar:
                    for path in sorted(context.rglob("*")):
                        tar.add(path, arcname=str(path.relative_to(context)), recursive=False)
                if archive.stat().st_size > 300 * 1024**2:
                    raise ValueError("DSW source context exceeds 300 MiB")
                remote = "/tmp/ml-expd-build-" + nonce
                self.phase("TRANSFERRING_DSW_CONTEXT", "Copying the sealed source context over PAI MCP")
                # The first call after the DSW starts, and the likeliest to meet its gateway
                # not yet up. The path is this build's own, so finding it already made is fine.
                self.repeatable(["dsw", "instance", "exec", self.instance, "--code",
                                 "from pathlib import Path; p=Path(" + repr(remote) + "); p.mkdir(mode=0o700,exist_ok=True); (p/'auth').mkdir(mode=0o700,exist_ok=True); (p/'tools').mkdir(mode=0o700,exist_ok=True)"], private)
                bases = []
                for row in DockerfileParser(fileobj=io.BytesIO((context / "Dockerfile").read_bytes())).structure:
                    if row["instruction"] == "FROM":
                        parts = shlex.split(row["value"])
                        image = parts[1] if parts[0].startswith("--platform=") else parts[0]
                        if IMAGE.fullmatch(image) and image not in bases:
                            bases.append(image)
                request = {"context_sha256": file_sha(archive), "tag": tag, "base_images": bases,
                           "timeout_seconds": self.timeout}
                atomic_json(local / "request.json", request)
                # Only credentials for the target and pinned private bases enter
                # the owned instance; unrelated registry logins remain on host.
                hosts = {host, *(image.split('/', 1)[0] for image in bases)}
                selected = {h: registry_auth(auths, h) for h in hosts}
                selected = {h: value for h, value in selected.items() if value is not None}
                for item in selected.values():
                    self.secrets.extend([item['auth'], base64.b64decode(item['auth'], validate=True).decode().split(':', 1)[1]])
                self.secrets = [value for value in self.secrets if value]
                atomic_json(local / "config.json", {"auths": selected})
                worker = source_path("dsw_build_worker.py")
                files = [(archive, "context.tar"), (local / "request.json", "request.json"), (local / "config.json", "auth/config.json"),
                         (worker, "worker.py")]
                for source, target in files:
                    self.upload(source, remote + "/" + target, private)
                self.phase("BUILDING_ON_DSW", "Building and pushing the runtime using the DSW Docker engine")
                receipt = self.build(remote, private)
                image = receipt.get("image", "")
                if (not IMAGE.fullmatch(image) or not image.startswith(tag.rsplit(":", 1)[0] + "@")
                        or receipt.get("context_sha256") != request["context_sha256"]):
                    raise ValueError("DSW publication identity differs")
                registry = Registry.from_config(self.builder.config)
                _, _, raw = registry.request("GET", registry.prefix + "/manifests/" + tag.rsplit(":", 1)[1],
                                             headers={"Accept": MANIFEST + ", " + OCI_MANIFEST})
                if image.rsplit("@", 1)[1] != digest(raw):
                    raise ValueError("independent registry manifest differs from DSW receipt")
                self.record("PUBLICATION_VERIFIED", image=image, context_sha256=request["context_sha256"])
                return image
        except BuildTransportError as error:
            self.record("BUILD_FAILED", build_diagnostic={"code": error.code, **error.details})
            raise
        except (PaiError, OSError, ValueError, subprocess.SubprocessError) as error:
            details = {"instance_id": self.instance, "error_class": type(error).__name__,
                       "publication_uncertain": True, "scheduler_submitted": False}
            self.record("CREATE_INTENT" if self.instance is None else "BUILD_FAILED",
                        build_diagnostic={"code": "PAI_DSW_BUILD_UNCERTAIN", **details})
            raise BuildTransportError("PAI_DSW_BUILD_UNCERTAIN", details) from None
        finally:
            if self.instance is not None:
                self.phase("STOPPING_DSW_BUILDER", "Stopping and deleting only this build's CPU DSW instance")
                try:
                    self.cleanup()
                except (PaiError, OSError, ValueError) as error:
                    self.record("CLEANUP_REQUIRED", cleanup_error_class=type(error).__name__)
                    raise BuildTransportError("PAI_DSW_CLEANUP_REQUIRED", {
                        "instance_id": self.instance, "error_class": type(error).__name__,
                        "publication_uncertain": True, "scheduler_submitted": False,
                        "cleanup_required": True}) from None
