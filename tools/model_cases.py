"""Capture TLC edges before statechart groups states for the human view."""
from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile

LINKED = {"Dispatch", "Publish", "Restore", "Retention", "Queue", "Completion"}


@contextmanager
def capture(view, enabled):
    if not enabled:
        yield view, None
        return
    with tempfile.TemporaryDirectory() as tmp:
        wrapper = Path(tmp) / "capture.mjs"
        edges = Path(tmp) / "edges.jsonl"
        source = json.dumps(view.as_uri())
        wrapper.write_text(f"""
import {{ appendFileSync }} from "node:fs"
import * as view from {source}
export * from {source}
export function step(action, before, after) {{
  appendFileSync({json.dumps(str(edges))}, JSON.stringify([before, action, after]) + "\\n")
  return view.step(action, before, after)
}}
""")
        yield wrapper, edges


def cases(model, edges, coverage):
    """Keep one deterministic index per state, including non-deterministic successors."""
    raw = [json.loads(line) for line in edges.read_text().splitlines()]
    states = {key(s) for a, _, b in raw for s in (a, b)}
    if (len(states), len(raw)) != tuple(map(int, coverage)):
        raise ValueError("incomplete TLC edge capture")
    graph = defaultdict(lambda: defaultdict(set))
    for before, action, after in raw:
        if model == "Publish":
            # Quotient out the independent MLflow cursor. Never drop a W&B effect.
            for state in (before, after):
                for field in ("mf", "committed", "transit"):
                    del state[field]
            if action in ("SendBatch", "Acknowledge", "LoseReply"):
                if before != after:
                    raise ValueError(f"MLflow action {action} changed W&B state")
                continue
        if model == "Restore":
            for state in (before, after):
                for field in ("parts", "confirmed"):
                    state[field].sort()
        graph[key(before)][action].add(key(after))
    ids = {state: i for i, state in enumerate(sorted(graph))}
    rows = []
    for state in ids:
        actions = {a: sorted(ids[t] for t in targets) for a, targets in graph[state].items()}
        rows.append(key({"state": json.loads(state), "next": actions}))
    return "[\n" + ",\n".join(rows) + "\n]\n"


def key(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))
