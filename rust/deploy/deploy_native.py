#!/usr/bin/env python3
"""Install one verified native release bundle on the server, or roll it back.

Without --apply this only verifies the bundle and reports what would change.
Standard library only; it runs on the host's system Python. Settings are read
from ROOT/deployment.json (see deployment.example.json). It never touches
Runs, Attempts, provider jobs or already-published Runtimes. Only
--first-install creates a registry, by running the server's own --initialize.
"""
import argparse
import contextlib
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pwd
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from release_bundle import (BINARIES, Refused, command, extract, fetch_bundle, parsed, replace_file,
                            sha256, verify_bundle, version_of)

PACKAGES = ("experiment_control", "ml_exp_server", "ml_exp_worker")
SETTINGS = ("api_unit", "builder_unit", "server_config", "client_config", "cloud_config",
            "builder_config", "builder_state", "python", "python_site_packages", "publisher_locks")


def builder_configured(settings):
    """Builds are optional. A host whose cloud configuration has no `builds` runs no builder."""
    return bool(json.loads(Path(settings["cloud_config"]).read_text()).get("builds"))


def service_account(settings):
    """Root must not own the stores: run the server the way its unit does."""
    if os.geteuid() != 0:
        return {"cwd": "/"}
    name = command("systemctl", "show", settings["api_unit"], "-p", "User", "--value")
    if not name:
        raise Refused(f"{settings['api_unit']} names no service account; install the unit first")
    account = pwd.getpwnam(name)

    def become():
        os.setgroups([])
        os.setgid(account.pw_gid)
        os.setuid(account.pw_uid)
        os.umask(0o077)
    return {"cwd": "/", "preexec_fn": become}


def active_builds(state):
    """A builder holds <identity>.lock exclusively for the whole of a build."""
    active = []
    for path in sorted(Path(state).glob("*.lock")):
        with open(path, "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                active.append(path.name)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)
    return active


def refuse_active_builds(settings):
    active = active_builds(settings["builder_state"])
    if active:
        raise Refused(f"builds are active: {', '.join(active)}; a rollback ends them with --interrupt-builds")


def connection(settings):
    client = json.loads(Path(settings["client_config"]).read_text())
    return client["url"], Path(client["token_file"]).read_text().strip()


def health(settings):
    url, token = connection(settings)
    request = urllib.request.Request(url + "/api/health", headers={"Authorization": "Bearer " + token})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def wait_healthy(settings, version, timeout):
    deadline = time.monotonic() + timeout
    last = "no response"
    while time.monotonic() < deadline:
        try:
            value = health(settings)
            if value.get("status") == "ok" and value.get("server_version") == version:
                return
            last = f"status={value.get('status')} version={value.get('server_version')}"
        except (OSError, ValueError, urllib.error.URLError) as error:
            last = type(error).__name__
        time.sleep(1)
    raise Refused(f"API did not report healthy {version}: {last}")


@contextlib.contextmanager
def publishers_stopped(settings, clean_exit=True, interrupt_builds=False):
    """Stop both services and prove the API released its publisher locks.

    A failure inside the block leaves the services running again; the block
    itself restores any file it had already replaced.
    """
    locks = []
    try:
        command("systemctl", "stop", settings["api_unit"])
        status = command("systemctl", "show", settings["api_unit"], "-p", "ExecMainStatus", "--value")
        if clean_exit and status != "0":
            raise Refused(f"API exited with status {status}; investigate before installing")
        if builder_configured(settings):
            if not interrupt_builds:
                # The API took requests until now, so a build may have begun since the first look.
                refuse_active_builds(settings)
            command("systemctl", "stop", settings["builder_unit"])
        for path in settings["publisher_locks"]:
            try:
                descriptor = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
            except FileNotFoundError:
                continue  # No publisher has run here, so none can still hold it.
            locks.append(descriptor)
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    except BaseException:
        start(settings)
        raise
    finally:
        for descriptor in locks:
            os.close(descriptor)


def start(settings):
    if builder_configured(settings):
        command("systemctl", "start", settings["builder_unit"])
    command("systemctl", "start", settings["api_unit"])


def install_tree(source, destination):
    """Overwrite this release's files; other installed package data remains."""
    destination.mkdir(parents=True, exist_ok=True)
    wanted = set()
    for path in sorted(source.rglob("*")):
        if path.is_file():
            relative = path.relative_to(source)
            wanted.add(relative)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            replace_file(path, target, 0o644)
    for path in destination.rglob("*.py"):
        if path.relative_to(destination) not in wanted:
            path.unlink()


def retain_worker(root):
    """A queued job or a retry asks for the worker its Run froze, even after an upgrade."""
    store = root / "workers"
    store.mkdir(exist_ok=True)
    store.chmod(0o755)
    worker = root / "bin/ml-exp-worker-rs"
    digest = sha256(worker)
    target = store / digest
    # The server refuses a stored file that is not what its name says, so one is replaced.
    if not target.is_file() or target.is_symlink() or sha256(target) != digest:
        replace_file(worker, target, 0o555)


def install(root, settings, source):
    for name in BINARIES:
        replace_file(source / "bin" / name, root / "bin" / name, 0o755)
    retain_worker(root)
    site = Path(settings["python_site_packages"])
    for package in PACKAGES:
        install_tree(source / "python" / package, site / package)


def same_access(path, original):
    """The service account refuses a private file it does not own, so keep the owner."""
    before = os.stat(original)
    os.chown(path, before.st_uid, before.st_gid)
    path.chmod(before.st_mode & 0o777)


def replace_config(temporary, path):
    same_access(temporary, path)
    os.replace(temporary, path)


def pin_worker(root, settings, digest):
    """New builds embed this worker and new Runs freeze it; existing Runtimes and Runs keep theirs."""
    path = Path(settings["cloud_config"])
    config = json.loads(path.read_text())
    builds = config.get("builds") or {}
    store = str(root / "workers")
    if builds.get("worker_sha256") is None or (builds["worker_sha256"] == digest and builds.get("worker_store") == store):
        return
    config["builds"]["worker_sha256"] = digest
    config["builds"]["worker_store"] = store
    temporary = path.with_name(f".{path.name}.deploy")
    temporary.write_text(json.dumps(config, indent=2) + "\n")
    replace_config(temporary, path)


def save_previous(root, settings):
    previous = root / "previous"
    temporary = root / ".previous.deploy"
    shutil.rmtree(temporary, ignore_errors=True)
    (temporary / "bin").mkdir(parents=True)
    for name in BINARIES:
        shutil.copy2(root / "bin" / name, temporary / "bin" / name)
    site = Path(settings["python_site_packages"])
    ignore = shutil.ignore_patterns("__pycache__")
    for package in PACKAGES:
        shutil.copytree(site / package, temporary / "python" / package, ignore=ignore)
    shutil.copy2(settings["cloud_config"], temporary / "cloud_config.json")
    shutil.rmtree(previous, ignore_errors=True)
    os.replace(temporary, previous)


def restore_previous(root, settings, cloud=None):
    """Without `cloud`, the cloud configuration saved beside the retained release returns."""
    previous = root / "previous"
    install(root, settings, previous)
    path = Path(settings["cloud_config"])
    temporary = path.with_name(f".{path.name}.deploy")
    shutil.copyfile(cloud or previous / "cloud_config.json", temporary)
    replace_config(temporary, path)
    return version_of(root / "bin/ml-expd-rs")


def record(root, version, commit, action):
    value = {"version": version, "source_commit": commit, "action": action,
             "at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
             "sha256": {n: sha256(root / "bin" / n) for n in BINARIES}}
    temporary = root / ".DEPLOYED.json.deploy"
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, root / "DEPLOYED.json")
    return value


def bootstrap_state(settings):
    """Files in the cloud state that a release without worker bootstrap cannot read."""
    reads = json.loads(Path(settings["server_config"]).read_text())["read_config"]
    registry = json.loads(Path(reads).read_text())["registry_root"]
    found = []
    for path in sorted((Path(registry) / "cloud-submissions/slots").glob("*.json")):
        if path.name.endswith(".runtime.json"):
            value = json.loads(path.read_text())
            text = json.dumps(["native-image-recipe.v1", value["project"], value["definition"],
                               "worker-bootstrap.v1"],
                              sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            if value["runtime_id"] == "runtime." + hashlib.sha256(text.encode()).hexdigest():
                found.append(path)
        elif path.name.endswith(".setup.json") and "runtime_identity" in json.loads(path.read_text()):
            found.append(path)
    return found


# The bytes a worker build that copies checkpoints to the object store holds; the server
# freezes that copy in a new Run only with such a worker.
ARCHIVE_CAPABILITY = b"ml-expd-worker-capability:checkpoint-archive.v1"


def archive_state(root, settings):
    """Preparations of Runs that copy checkpoints, when the retained release predates that.

    Its server and worker refuse such a package (an unknown field), and it never purges.
    """
    current = (root / "bin/ml-exp-worker-rs").read_bytes()
    previous = (root / "previous/bin/ml-exp-worker-rs").read_bytes()
    if ARCHIVE_CAPABILITY not in current or ARCHIVE_CAPABILITY in previous:
        return []
    reads = json.loads(Path(settings["server_config"]).read_text())["read_config"]
    registry = json.loads(Path(reads).read_text())["registry_root"]
    return [path for path in sorted((Path(registry) / "cloud-submissions/slots").glob("*.json"))
            if b'"checkpoint_archive":true' in path.read_bytes()]


def check_retained(root, settings, work):
    """Prove that the retained release starts with the configuration a rollback leaves it.

    That is the present one with the worker the retained release pinned: an operator may
    have changed anything else since the deploy. Returns its cloud configuration file.
    """
    config = json.loads(Path(settings["cloud_config"]).read_text())
    saved = root / "previous/cloud_config.json"
    if config.get("builds"):
        worker = "sha256:" + sha256(root / "previous/bin/ml-exp-worker-rs")
        pinned = json.loads(saved.read_text()).get("builds") or {**config["builds"], "worker_sha256": worker}
        for key in ("worker_sha256", "worker_store"):
            config["builds"].pop(key, None)
            if key in pinned:
                config["builds"][key] = pinned[key]
    cloud, server = work / "cloud.json", work / "server.json"
    deployment = json.loads(Path(settings["server_config"]).read_text())
    if deployment.get("cloud_config") == settings["cloud_config"]:
        deployment["cloud_config"] = str(cloud)
    for path, value, original in ((cloud, config, settings["cloud_config"]),
                                  (server, deployment, settings["server_config"])):
        path.write_text(json.dumps(value, indent=2) + "\n")
        same_access(path, original)
    try:
        preflight({**settings, "server_config": str(server)}, root / "previous", work)
    except subprocess.CalledProcessError as error:
        raise Refused(
            "the retained release would not start with the present configuration, and nothing was "
            f"changed. Correct what it names and repeat; {saved} is {settings['cloud_config']} as it "
            f"was before the last deploy.\n{error.stdout}") from error
    return cloud


def rollback(root, settings, args):
    if not (root / "previous/bin/ml-expd-rs").is_file():
        raise Refused("no previous installation is retained")
    previous = json.loads((root / "previous/cloud_config.json").read_text())
    if not (previous.get("builds") or {}).get("worker_store"):
        found = bootstrap_state(settings)
        if found:
            raise Refused(
                "the retained release cannot read Runtimes or preparations made with worker "
                "bootstrap. Remove these files first, and know that Runs on those Runtimes "
                "will not be readable by it either: " + ", ".join(str(path) for path in found))
    found = archive_state(root, settings)
    if found:
        raise Refused(
            "the retained release cannot read Runs that copy checkpoints to the object store; "
            "their Attempts would fail to read and to purge. Keep this release, or finish and "
            "remove these first: " + ", ".join(str(path) for path in found))
    with tempfile.TemporaryDirectory(dir=root, prefix=".deploy-") as temporary:
        cloud = check_retained(root, settings, Path(temporary))
        if not args.interrupt_builds:
            refuse_active_builds(settings)
        # A release that crashes at every start never exits with 0, and this is the way out of it.
        with publishers_stopped(settings, clean_exit=False, interrupt_builds=args.interrupt_builds):
            version = restore_previous(root, settings, cloud)
    start(settings)
    wait_healthy(settings, version, args.health_timeout)
    return record(root, version, None, "rollback")


def verified(args, work):
    """Unpack a bundle and check every hash; returns (unpacked, version, commit)."""
    if args.bundle:
        bundle, expected = args.bundle, args.sha256
    else:
        bundle, expected = fetch_bundle(args.version, work)
    if sha256(bundle) != expected:
        raise Refused("bundle checksum differs")
    unpacked = work / "bundle"
    extract(bundle, unpacked)
    version, commit = verify_bundle(unpacked)
    if args.version and version != args.version:
        raise Refused(f"bundle contains {version}, not {args.version}")
    return unpacked, version, commit


def preflight(settings, unpacked, work):
    """Run the new programs against the live configuration; returns the worker's hash."""
    for directory in (work, unpacked, unpacked / "bin"):
        directory.chmod(0o755)  # The service account runs the unpacked server.
    connection(settings)  # The health check needs it once the services run.
    command(str(unpacked / "bin/ml-expd-rs"), "--config", settings["server_config"], "--check",
            **service_account(settings))
    if builder_configured(settings):
        # /api/health does not cover the builder, so its refusal must surface here.
        command(settings["python"], "-B", "-m", "ml_exp_server.image_builder",
                "--config", settings["builder_config"], "--check",
                cwd=str(work), env={**os.environ, "PYTHONPATH": str(unpacked / "python")})
    return "sha256:" + sha256(unpacked / "bin/ml-exp-worker-rs")


def first_install(root, settings, args):
    """Install into a ROOT that has never held a release; there is nothing to roll back to."""
    for name in ("bin/ml-expd-rs", "previous", "DEPLOYED.json"):
        if (root / name).exists():
            raise Refused(f"{root / name} exists; --first-install needs a fresh ROOT")
    with tempfile.TemporaryDirectory(dir=root, prefix=".deploy-") as temporary:
        work = Path(temporary)
        unpacked, version, commit = verified(args, work)
        worker = preflight(settings, unpacked, work)
        plan = {"current": None, "version": version, "source_commit": commit, "worker_sha256": worker}
        if not args.apply:
            return {**plan, "applied": False}
        # Initialize first: a refusal such as an occupied Run root leaves ROOT
        # empty, so correcting the cause and repeating this command is enough.
        command(str(unpacked / "bin/ml-expd-rs"), "--config", settings["server_config"], "--initialize",
                **service_account(settings))
        (root / "bin").mkdir(exist_ok=True)
        (root / "bin").chmod(0o755)
        install(root, settings, unpacked)
        pin_worker(root, settings, worker)
    try:
        start(settings)
        wait_healthy(settings, version, args.health_timeout)
    except (Refused, subprocess.SubprocessError) as error:
        for unit in (settings["api_unit"], settings["builder_unit"]):
            with contextlib.suppress(subprocess.SubprocessError):
                command("systemctl", "stop", unit)
        raise Refused(f"{error}; {version} stays installed and its registry initialized, the units "
                      "are stopped. Correct the cause, start the units, then repeat with --apply "
                      "and without --first-install to record it") from error
    return {**plan, **record(root, version, commit, "first install"), "applied": True}


def deploy(root, settings, args):
    with tempfile.TemporaryDirectory(dir=root, prefix=".deploy-") as temporary:
        work = Path(temporary)
        unpacked, version, commit = verified(args, work)
        if not (root / "bin/ml-expd-rs").exists():
            raise Refused(f"{root} holds no installed server; a fresh host uses --first-install")
        current = version_of(root / "bin/ml-expd-rs")
        if parsed(version) < parsed(current):
            raise Refused(f"refusing downgrade from {current}; use --rollback")
        worker = preflight(settings, unpacked, work)
        refuse_active_builds(settings)
        plan = {"current": current, "version": version, "source_commit": commit,
                "worker_sha256": worker}
        if not args.apply:
            return {**plan, "applied": False}
        with publishers_stopped(settings):
            # After every refusal, so that a refused upgrade keeps the retained release.
            save_previous(root, settings)
            try:
                install(root, settings, unpacked)
                pin_worker(root, settings, plan["worker_sha256"])
            except OSError:
                restore_previous(root, settings)
                raise
        try:
            start(settings)
            wait_healthy(settings, version, args.health_timeout)
        except (Refused, subprocess.SubprocessError) as error:
            with contextlib.suppress(subprocess.SubprocessError):
                command("systemctl", "stop", settings["api_unit"])
            with contextlib.suppress(subprocess.SubprocessError):
                command("systemctl", "stop", settings["builder_unit"])
            restored = restore_previous(root, settings)
            # Before the wait, which can fail too: without this record the next automatic
            # run would install the failed release again.
            record(root, restored, None, "automatic rollback")
            start(settings)
            wait_healthy(settings, restored, args.health_timeout)
            raise Refused(f"{error}; restored {restored}") from error
        return {**plan, **record(root, version, commit, "deploy"), "applied": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--version", help="download this published release")
    parser.add_argument("--bundle", type=Path, help="local bundle; requires --sha256")
    parser.add_argument("--sha256")
    parser.add_argument("--apply", action="store_true", help="install instead of only verifying")
    parser.add_argument("--rollback", action="store_true", help="restore the retained previous install")
    parser.add_argument("--interrupt-builds", action="store_true",
                        help="with --rollback: stop the builder although an image build is running")
    parser.add_argument("--first-install", action="store_true",
                        help="install into a fresh ROOT and initialize a new registry")
    parser.add_argument("--health-timeout", type=int, default=120)
    args = parser.parse_args()
    if args.rollback == bool(args.version or args.bundle) or bool(args.bundle) != bool(args.sha256):
        parser.error("use --version, --bundle with --sha256, or --rollback")
    if args.rollback and args.first_install:
        parser.error("--first-install installs a release; it has nothing to roll back")
    if args.interrupt_builds and not args.rollback:
        parser.error("--interrupt-builds is only for --rollback")
    root = args.root.resolve()
    try:
        settings = json.loads((root / "deployment.json").read_text())
        missing = [key for key in SETTINGS if key not in settings]
        if missing:
            raise Refused(f"deployment.json lacks {', '.join(missing)}")
        with open(root / ".deploy.lock", "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Refused("another deployment is running") from None
            if args.rollback:
                result = rollback(root, settings, args)
            elif args.first_install:
                result = first_install(root, settings, args)
            else:
                result = deploy(root, settings, args)
    except (Refused, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        output = getattr(error, "stdout", None)
        print(f"deployment refused: {error}" + (f"\n{output}" if output else ""), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
