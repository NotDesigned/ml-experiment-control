#!/usr/bin/env python3
"""Pull a newer stable release after both exact-commit workflows have passed."""
import argparse
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import deploy_native as deploy
from release_bundle import TARGET

REPO = "NotDesigned/ml-experiment-control"
# A failed release can take two service stops of 120 s, two of 90 s for the builder and two
# health waits of 120 s before the old one is back. A kill before that leaves no API.
# The unit allows 15 minutes for the whole run.
DEPLOY_TIMEOUT = 13 * 60


def api(path):
    request = urllib.request.Request("https://api.github.com/repos/" + REPO + "/" + path,
                                     headers={"User-Agent": "ml-expd-deployment"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def passed(workflow, sha, branch, events):
    runs = api(f"actions/workflows/{workflow}.yml/runs?head_sha={sha}")["workflow_runs"]
    candidates = [r for r in runs if r["head_sha"] == sha and r["head_branch"] == branch
                  and r["event"] in events and r["head_repository"]["full_name"] == REPO]
    return bool(candidates and candidates[0]["conclusion"] == "success")


def sync_client(root, destination):
    if destination:
        source = root / "bin/ml-exp"
        if not destination.exists() or deploy.sha256(destination) != deploy.sha256(source):
            deploy.replace_file(source, destination, 0o755)


def sync_tools(bundle, directory):
    """Replace this host's deploy tools with those of the release it now runs."""
    with tempfile.TemporaryDirectory(dir=directory, prefix=".tools-") as tmp:
        deploy.extract(bundle, Path(tmp))
        source = Path(tmp) / "deploy"
        # Files that do not import together would stop every later upgrade.
        deploy.command(sys.executable, "-B", "-c", "import auto_deploy", cwd=source)
        # A module that another file starts to import has to be there first.
        for path in sorted(source.glob("*.py"), key=lambda path: (directory / path.name).exists()):
            target = directory / path.name
            if not target.exists() or deploy.sha256(target) != deploy.sha256(path):
                deploy.replace_file(path, target, 0o755)


def check(root, client, apply):
    current = json.loads((root / "DEPLOYED.json").read_text())
    if current["action"] not in ("deploy", "first install"):
        return "Held after rollback or manual intervention"
    release = api("releases/latest")
    tag = release["tag_name"]
    if release["draft"] or release["prerelease"] or not re.fullmatch(r"native-v[0-9]+\.[0-9]+\.[0-9]+", tag):
        return "No stable release"
    version = tag[len("native-v"):]
    if deploy.parsed(version) <= deploy.parsed(current["version"]):
        if apply and version == current["version"]:
            sync_client(root, client)
        return "No newer release"
    ref = api("git/ref/tags/" + tag)["object"]
    sha = ref["sha"]
    if ref["type"] != "commit" or not re.fullmatch("[0-9a-f]{40}", sha):
        raise deploy.Refused("expected a lightweight tag pointing to a commit")
    if not passed("rust-rewrite", sha, "main", {"push"}) or not passed(
            "native-release", sha, tag, {"workflow_dispatch", "push"}):
        return f"Waiting for successful main and release checks for {tag}"
    name = f"ml-expd-native-{version}-{TARGET}.tar.gz"
    digest = next(a["digest"] for a in release["assets"] if a["name"] == name)
    if not re.fullmatch("sha256:[a-f0-9]{64}", digest):
        raise deploy.Refused("missing release asset digest")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        bundle, expected = deploy.fetch_bundle(version, Path(tmp))
        if digest != "sha256:" + expected or deploy.sha256(bundle) != expected:
            raise deploy.Refused("release checksum disagreement")
        # Inspect provenance before any executable in the downloaded archive runs.
        with tarfile.open(bundle, "r:gz") as archive:
            info = json.load(archive.extractfile("release-info.json"))
        if info["source_commit"] != sha or info["version"] != version:
            raise deploy.Refused("release does not match tested source")
        args = ["python3", str(Path(deploy.__file__).resolve()), "--root", str(root),
                "--bundle", str(bundle), "--sha256", expected]
        if apply:
            args.append("--apply")
        result = deploy.command(*args, timeout=DEPLOY_TIMEOUT)
        if apply:
            sync_client(root, client)
            directory = Path(deploy.__file__).resolve().parent
            try:
                sync_tools(bundle, directory)
            except (deploy.Refused, OSError, subprocess.SubprocessError) as error:
                result += f"\nThe release runs, but the tools in {directory} were not updated: {error}"
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--client", type=Path)
    parser.add_argument("--apply", action="store_true")
    options = parser.parse_args()
    try:
        print(check(options.root.resolve(), options.client, options.apply))
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.stdout) from error
