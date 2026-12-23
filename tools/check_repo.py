#!/usr/bin/env python3
"""Check file length and documentation. CI, the Git hook and the Claude Code hook run this.

Standard library only, Python 3.9 or newer.
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

LIMIT = 500
CONFIG = {".json", ".toml", ".lock", ".yml", ".yaml", ".cfg", ".ini", ".service", ".timer"}
CODE = {".rs", ".py", ".sh", ".ps1"}
# A code path in a document may leave out the crate directory.
CRATES = ("client", "core", "io", "server", "worker")
ROOTS = CRATES + (".github", "docs", "formal", "rust", "src", "tests", "tools")
CHANGELOG = "rust/CHANGELOG.md"
VARIABLE = re.compile(r'"(ML_EXPD?_[A-Z0-9_]+)"')
# A version in a guide goes stale unless the sentence says since when or until when.
VERSION = re.compile(r"(?<![\w.=-])0\.\d+\.\d+(?!\w|\.\d)")
DATED = re.compile(r"\b(since|start(?:s|ing)?|from|before|until|earlier|later|newer|older)\b", re.I)


def tracked(root):
    if not (root / ".git").exists():
        return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root, text=True)
    return sorted({n for n in names.split("\0") if n and (root / n).is_file()})


def text_of(path):
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def too_long(name, text):
    lines = len(text.splitlines())
    if Path(name).suffix in CONFIG or lines <= LIMIT:
        return []
    hint = "run tools/rotate_changelog.py" if name == CHANGELOG else "split it by responsibility"
    return [f"{name}: {lines} lines, the limit is {LIMIT}; {hint}"]


def prose(text):
    """The text with fenced code blanked, so that line numbers stay."""
    return re.sub(r"^```.*?^```", lambda m: "\n" * m[0].count("\n"), text, flags=re.S | re.M)


def anchors(text):
    found, seen = set(), {}
    for line in prose(text).splitlines():
        heading = re.match(r"#+\s+(.*)", line)
        if heading:
            title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading[1]).lower()
            slug = re.sub(r"[^\w\- ]", "", title).strip().replace(" ", "-")
            count = seen.get(slug, 0)
            seen[slug] = count + 1
            found.add(f"{slug}-{count}" if count else slug)
    return found


def expanded(path):
    parts = re.split(r"\{([^{}]*)\}", path)
    choices = [part.split(",") if i % 2 else [part] for i, part in enumerate(parts)]
    return ["".join(c) for c in itertools.product(*choices)]


def exists(root, name, path):
    crate, _, rest = path.partition("/")
    places = [root / path, root / "rust" / path, root / Path(name).parent / path]
    if name.startswith("rust/crates/"):
        places.append(root / Path(*Path(name).parts[:3]) / path)
    if crate in CRATES:
        places += [root / "rust/crates" / path, root / "rust/crates" / crate / "src" / rest]
    return any(place.exists() for place in places)


def code_paths(root, name, number, line):
    return [f"{name}:{number}: no file {path}"
            for quoted in re.findall(r"`([\w./{},-]+\.(?:rs|py|sh|ps1|md|yml))`", line)
            if quoted.split("/")[0] in ROOTS and "/" in quoted
            for path in expanded(quoted) if not exists(root, name, path)]


def comments(root, name, text):
    mark = "//" if name.endswith(".rs") else "#"
    return [error for number, line in enumerate(text.splitlines(), 1) if line.lstrip().startswith(mark)
            for error in code_paths(root, name, number, line)]


def document(root, name, text):
    errors = []
    for number, line in enumerate(prose(text).splitlines(), 1):
        where = f"{name}:{number}"
        for link in re.findall(r"\]\(([^)\s]+)\)", line):
            if re.match(r"[a-z][a-z0-9+.-]*:", link):
                continue
            path, _, anchor = link.partition("#")
            target = root / os.path.normpath(Path(name).parent / path) if path else root / name
            if not target.exists():
                errors.append(f"{where}: dead link {link}")
            elif anchor and target.suffix == ".md" and anchor not in anchors(target.read_text(encoding="utf-8")):
                errors.append(f"{where}: no heading for {link}")
        errors += code_paths(root, name, number, line)
    for sentence in re.split(r"(?<=[.:;])\s+|\n\s*\n|\n(?=[|#-])", prose(text)):
        version = VERSION.search(sentence)
        if version and not DATED.search(sentence):
            errors.append(f"{name}: {version[0]} has no \"since\" or \"before\"; "
                          f"say when it applies, or link to the latest release")
    return errors


def is_history(name):
    return name == CHANGELOG or name.startswith("rust/changelog/")


def is_test(name):
    return bool(re.search(r"(^|/|_)tests?(/|_|\.)", name))


def variables(texts):
    documented = "\n".join(t for n, t in texts.items() if n.endswith(".md") and not is_history(n))
    named = set(re.findall(r"ML_EXPD?_[A-Z0-9_]+", documented))
    errors = []
    for name, text in texts.items():
        if Path(name).suffix not in CODE or is_test(name) or name.startswith("tools/"):
            continue
        source = re.split(r"#\[cfg\(test\)\]\s*mod \w+ \{", text)[0]
        errors += [f"{name}: {variable} is in no document; add it to docs/environment-variables.md"
                   for variable in sorted(set(VARIABLE.findall(source)) - named)]
    return errors


def release(texts):
    manifest, changelog = texts.get("rust/Cargo.toml"), texts.get(CHANGELOG)
    if manifest is None or changelog is None:
        return []
    version = re.search(r'^version = "([^"]+)"', manifest, re.M)[1]
    top = re.search(r"^## (\S+)", changelog, re.M)
    if top and top[1] == version:
        return []
    return [f"{CHANGELOG}: the first entry must describe {version}, the version in rust/Cargo.toml"]


def check(root, only=None):
    names = tracked(root)
    texts = {n: t for n in names if (t := text_of(root / n)) is not None}
    errors = []
    for name, text in texts.items():
        if only and name not in only:
            continue
        errors += too_long(name, text)
        if name.endswith(".md") and not is_history(name):
            errors += document(root, name, text)
        elif Path(name).suffix in CODE:
            errors += comments(root, name, text)
    if only is None:
        errors += variables(texts) + release(texts)
    return errors


def edited(root, event):
    """The file that a Claude Code tool call changed, relative to the repository."""
    path = (event.get("tool_input") or {}).get("file_path")
    try:
        return str(Path(path).resolve().relative_to(root)) if path else None
    except ValueError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--staged", action="store_true", help="check what Git would commit")
    parser.add_argument("--hook", choices=["edit", "stop"], help="read a Claude Code hook event from stdin")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.hook:
        event = json.load(sys.stdin)
        if args.hook == "stop" and event.get("stop_hook_active"):
            return 0
        name = edited(root, event) if args.hook == "edit" else None
        if args.hook == "edit" and name is None:
            return 0
        errors = check(root, {name} if name else None)
    elif args.staged:
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(["git", "checkout-index", "--all", f"--prefix={directory}/"], cwd=root, check=True)
            errors = check(Path(directory))
    else:
        errors = check(root)
    for error in errors:
        print(error, file=sys.stderr)
    # Claude Code shows stderr to the agent only for exit code 2.
    return (2 if args.hook else 1) if errors else 0


if __name__ == "__main__":
    sys.exit(main())
