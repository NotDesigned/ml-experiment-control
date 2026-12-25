"""Fetch, unpack and verify one server release bundle, and replace files durably.

Standard library only. `deploy_native.py` and `auto_deploy.py` import this file, so
install all three together.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request

RELEASES = "https://github.com/NotDesigned/ml-experiment-control/releases/download"
TARGET = "x86_64-unknown-linux-gnu"
# Only these are copied, verified and restored. Any other file in bin/ is left as it is.
BINARIES = ("ml-exp", "ml-expd-rs", "ml-exp-worker-rs")


class Refused(Exception):
    """Nothing was changed, or the previous installation was restored."""


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command(*argv, timeout=300, **kwargs):
    return subprocess.run(argv, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True, timeout=timeout, **kwargs).stdout.strip()


def version_of(path):
    name, _, version = command(str(path), "--version").partition(" ")
    if name != Path(path).name:
        raise Refused(f"{path} reports another program: {name}")
    return version


def parsed(version):
    return tuple(int(part) for part in version.split("."))


def fsync_path(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def replace_file(source, destination, mode):
    temporary = destination.with_name(f".{destination.name}.deploy")
    shutil.copyfile(source, temporary)
    temporary.chmod(mode)
    fsync_path(temporary)
    os.replace(temporary, destination)
    fsync_path(destination.parent)


def download(url, destination):
    with urllib.request.urlopen(url, timeout=120) as response, open(destination, "wb") as stream:
        shutil.copyfileobj(response, stream)


def fetch_bundle(version, directory):
    base = f"{RELEASES}/native-v{version}"
    name = f"ml-expd-native-{version}-{TARGET}.tar.gz"
    download(f"{base}/SHA256SUMS", directory / "SHA256SUMS")
    expected = {}
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        value, _, asset = line.partition("  ")
        expected[asset] = value
    if name not in expected:
        raise Refused("release checksums do not list the server bundle")
    download(f"{base}/{name}", directory / name)
    return directory / name, expected[name]


def extract(bundle, destination):
    """Unpack regular files only; a bundle cannot escape or plant links."""
    with tarfile.open(bundle, "r:gz") as tar:
        for member in tar.getmembers():
            target = destination.joinpath(member.name).resolve()
            if not member.isfile() or destination.resolve() not in target.parents:
                raise Refused(f"unsafe bundle member: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, open(target, "wb") as stream:
                shutil.copyfileobj(source, stream)
            target.chmod(0o755 if member.mode & 0o100 else 0o644)


def verify_bundle(root):
    """Return (version, source commit) after checking every hash in the bundle."""
    try:
        manifest = json.loads((root / "native-release.json").read_text())
        info = json.loads((root / "release-info.json").read_text())
    except (OSError, ValueError) as error:
        raise Refused("bundle lacks server deployment metadata") from error
    version = manifest["version"]
    if info["version"] != version:
        raise Refused("bundle metadata versions differ")
    assets = {a["executable"]: a["sha256"] for a in manifest["assets"] if a["target"] == TARGET}
    for name in BINARIES:
        path = root / "bin" / name
        if sha256(path) != assets.get(name) or version_of(path) != version:
            raise Refused(f"bundled {name} does not match its release manifest")
    python = root / "python"
    found = {str(p.relative_to(python)) for p in python.rglob("*") if p.is_file()}
    if found != set(info["python"]):
        raise Refused("bundled Python files differ from release metadata")
    for name, value in info["python"].items():
        if sha256(python / name) != value:
            raise Refused(f"bundled Python file changed: {name}")
    return version, info["source_commit"]
