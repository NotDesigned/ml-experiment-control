#!/usr/bin/env python3
"""Move the oldest entries of rust/CHANGELOG.md to an archive that the client also embeds.

Does nothing while the changelog is short. The feedback bot calls `rotate` when it
prepares a release; a person runs this file when tools/check_repo.py asks for it.
"""
from pathlib import Path
import re

CHANGELOG = "rust/CHANGELOG.md"
VIEWER = "rust/crates/client/src/changelog.rs"
# Rotate well before the limit of tools/check_repo.py, so no release has to wait for it.
FULL, KEPT = 400, 150
FIRST = '    include_str!("../../../CHANGELOG.md"),\n'


def rotate(changelog, viewer):
    """The new text of each changed file, by path. Empty when nothing has to move."""
    if len(changelog.splitlines()) <= FULL:
        return {}
    head, *entries = re.split(r"(?m)^(?=## )", changelog)
    kept, lines = 0, len(head.splitlines())
    while lines < KEPT:
        lines += len(entries[kept].splitlines())
        kept += 1
    old = entries[kept:]
    newest, oldest = (re.match(r"## (\d+\.\d+\.\d+)", entry)[1] for entry in (old[0], old[-1]))
    name = f"{oldest}-{newest}.md"
    if viewer.count(FIRST) != 1:
        raise ValueError(f"{VIEWER} no longer embeds {CHANGELOG} on its own line")
    return {CHANGELOG: head + "".join(entries[:kept]).rstrip() + "\n",
            f"rust/changelog/{name}": "".join(old).rstrip() + "\n",
            VIEWER: viewer.replace(FIRST, FIRST + f'    include_str!("../../../changelog/{name}"),\n')}


def main():
    root = Path(__file__).resolve().parents[1]
    changed = rotate((root / CHANGELOG).read_text(encoding="utf-8"), (root / VIEWER).read_text(encoding="utf-8"))
    for name, text in changed.items():
        (root / name).write_text(text, encoding="utf-8")
        print(name)


if __name__ == "__main__":
    main()
