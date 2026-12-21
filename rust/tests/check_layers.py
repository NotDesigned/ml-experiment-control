"""Reject production dependency edges that cross the native crate boundaries."""
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
# Libraries may depend only on the layers below them. The three programs
# can share libraries but may not link one another into their deployed code.
LAYERS = (
    {"experiment-redact"},
    {"ml-exp-core"},
    {"ml-exp-io"},
    {"ml-exp-client", "ml-exp-server", "ml-exp-worker"},
)


def violations(packages):
    ranks = {name: i for i, layer in enumerate(LAYERS) for name in layer}
    for package in packages:
        src = package["name"]
        if src not in ranks:
            continue
        for dep in package["dependencies"]:
            dst = dep["name"]
            if dep["kind"] == "dev" or dst not in ranks:
                continue
            if ranks[src] <= ranks[dst]:
                yield (f"{src} cannot link {dst} in production. Move shared decisions to "
                       "ml-exp-core or pass effects in from the calling crate.")


def check_core_lints():
    # Compile a throwaway example under the actual core manifest. A toolchain
    # that ignores the crate-local Clippy config would otherwise pass silently.
    examples = ROOT / "crates/core/examples"
    examples.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="effects_", dir=examples) as directory:
        path = Path(directory)
        (path / "main.rs").write_text(
            'fn main() { let _: Option<std::process::Command> = None; '
            'let _ = std::env::var("HOME"); }\n'
        )
        result = subprocess.run([
            "cargo", "clippy", "--locked", "--manifest-path", str(ROOT / "Cargo.toml"),
            "-p", "ml-exp-core", "--example", path.name, "--",
            "-D", "clippy::disallowed_methods", "-D", "clippy::disallowed_types",
        ], stderr=subprocess.PIPE, text=True)
    if result.returncode == 0 or not all(reason in result.stderr for reason in (
        "Run processes outside core", "Pass settings into core explicitly"
    )):
        raise SystemExit("Core effect controls did not trigger both lints\n" + result.stderr)


if __name__ == "__main__":
    metadata = json.loads(subprocess.check_output([
        "cargo", "metadata", "--format-version=1", "--locked", "--no-deps",
        "--manifest-path", str(ROOT / "Cargo.toml")
    ]))
    packages = metadata["packages"]
    missing = {p["name"] for p in packages} - set().union(*LAYERS)
    if missing:
        raise SystemExit(f"Assign new crates to LAYERS in {__file__}: {sorted(missing)}")
    invalid = list(violations(packages))
    if invalid:
        raise SystemExit("\n".join(invalid))
    # A dependency used by server integration tests must stay out of production.
    edge = {"name": "ml-exp-client", "kind": "dev"}
    probe = {"name": "ml-exp-server", "dependencies": [edge]}
    if list(violations([probe])):
        raise SystemExit("server integration tests may use the client")
    edge["kind"] = None
    if not list(violations([probe])):
        raise SystemExit("production link from server to client went undetected")
    check_core_lints()
