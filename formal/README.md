# State machines checked in CI

Each TLA+ module describes one bounded scenario. A configuration selects the
invariants. The matching JavaScript view labels states and transitions in the
Mermaid chart. Grouping states in the chart preserves the underlying TLC checks.

| Model | Scenario | Safety property |
|---|---|---|
| Dispatch | One prepared request, a busy scheduler or a lost reply | A permanent rejection stops submission. A lost reply cannot cause a second send. |
| Queue | One automatic upload and one durable backfill | A busy automatic upload leaves the requested upload eligible. A restart preserves the request. |
| Restore | A checkpoint with two parts, interruption and a target copy | The receipt requires all checks. Launch requires a verified restore. |
| Completion | A Slurm batch job that can report completion, with the worker receipt arriving in either order | Success requires both reports. Missing evidence stays visible after collection expires. |
| Retention | Automatic Slurm state removal, one possible reader | Preserve unknown files and require an exclusive claim and archive recheck. |
| Publish | One training row and one late evaluation, separate W&B and MLflow cursors | W&B advances after matching history. MLflow advances after acknowledgement. A late row remains eligible. |

TLC also checks for deadlocks. Terminal states have explicit self-loops.
These finite models abstract provider responses, storage and time. They do
not establish eventual delivery, real-world throughput or equivalence to all
implementation paths. For instance, Queue tests whether a request **can**
start while another upload runs. Scheduling fairness is outside its scope.

## Reading a run

Open the **formal-models** job summary in GitHub Actions. Download its artifact
for the per-configuration `report.md`, `chart.mmd` and `tlc.out`. A report
includes the shortest path to each violation. The chart may combine states,
so use the TLC state count in the summary for coverage.

Two controls deliberately model earlier failures. They pass the gate only
when the tool reports exactly the expected violations and checks every other
rule successfully.

* `Legacy.cfg` exercises Dispatch with a ready image still shown as building
  and a permanent mount error still eligible for retry.
* `Serial.cfg` exercises Queue with backfills waiting behind automatic uploads.

The [gate](../tools/check_formal.py) keeps the rule inventory and minimum
reachable state count for each case. Review changes to those expectations
with the corresponding model change. A smaller reachable set needs an
explanation of which paths disappeared. Keep new models and configs in this
directory and register them in the gate.

## How TLC reaches the implementation

For all six flows, [the generator](../tools/model_cases.py) records
each transition supplied to the statechart view before rendering. It checks
the raw state and edge counts against TLC, then writes a deterministic graph.
Each entry in [cases](cases) contains an input state and the indexes of its
permitted successors by action. Multiple successors stay distinct. Publish
combines states that differ only in MLflow progress and rejects any MLflow
action that changes a W&B field.

The Rust suites read these graphs directly. CI independently regenerates
them and requires byte equality. This lets the native suites start immediately
and keeps Java and Node out of the Rust build. A missing or stale graph blocks
both quality and packaging. Unknown fields and actions fail in the
[Rust adapter](../rust/tests/support/model.rs).

| Model | Decisions compared with the graph | Isolated replay |
|---|---|---|
| Queue | Route an authorized backfill, suppress duplicates and skip completed uploads | Hold an unrelated automatic upload in the actual worker loop while a manual request starts. Reopen the attempt after an upload error and recover the request by discovery or a repeated call. |
| Completion | Project a running or completed batch job using the worker evidence, exit code, logs and polling budget | Run successful and failing local workers in both receipt orders. Reopen the observer between probes, exclude busy and history errors, exhaust five post-success misses and accept a late receipt. |
| Publish | Plan a window, verify event identity, advance the cursor, repair a proven gap | Fake SDK and a real journal encounter read failure, lost visibility, conflict, session restart and late metrics. Check log counts and event identities. |
| Retention | Check readers, delay, results, archive availability and deletion claims | Reopen serialized state with an active reader. A worker inspects a temporary tree, preserves unknown files and repeats a completed cleanup. |
| Restore | Check file digests and part evidence, persist a receipt and select across storage scopes | Reopen the checkpoint registry after interrupted verification. The worker rechecks staged files, including same-length corrupt bytes, before a fake scheduler accepts work. |
| Dispatch | Reject permanent errors, keep transient errors eligible and bind the original job | Exercise the SQLite action store and real helper with fake SSH and scheduler programs. Drop a reply, restart, repeat the request and count actual fake sbatch calls. |

The adapters test selected decisions and fault paths. One Rust call can cover
several model actions, such as matching history and advancing the cursor.
The counts in the report measure the model graph. They do not measure Rust
branch coverage or verify the behavior of live providers. Queue starts after
backfill authorization, abstracts retry delays and supplies a completed
upload in place of OSS. Completion covers a running job followed by scheduler
success. The graph distinguishes training failure, timeout, cancellation,
invalid evidence and an absent receipt.

## Changing a flow

1. Check the affected flows in the PR summary. [The mapping](../tools/conformance.py)
   reports changes by path prefix. Review new branches that have no modeled action.
   All six flows run even for unmatched paths. Each required Rust test must
   produce exactly one passing result in its own suite.
2. When the intended behavior stays the same, keep the model and generated
   graphs unchanged. For intentional changes, edit the model, its view and
   its Rust adapter together. Run `python3 tools/check_formal.py --update-cases`
   with the dependencies below, review the generated diff and commit it.
   The workflow artifact also contains the regenerated files on a mismatch.
3. Inspect the failing test's captured transitions and the model report.
   Add a regression case for any newly exposed decision or effect.

## Other implementation checks

The workspace tests compare the [attempt matrix](../rust/crates/core/tests/fixtures/attempts.csv)
with both `RunState::allows` and `transition` for all 144 ordered pairs.
Rows are current states, columns are observations, and 1 means allowed.
A retry creates a new attempt. The [Slurm receipt tests](../rust/crates/server/src/backends/slurm/service/engine/observation.rs)
exercise the production completion decision, including timeout and cancellation.
When changing a modeled flow, update its model and the corresponding Rust tests together.

## Reproduce the checks

On a development machine with Python 3, Node 22.18 or newer in the 22.x series,
Java 21, pstack statechart and TLC 1.7.4, run from the repository root.

```sh
export STATECHART=/path/to/pstack/skills/statechart/scripts/statechart
export TLA2TOOLS=/path/to/tla2tools.jar
python3 tools/check_formal.py
```

The command prints a fresh output directory. The [CI action](../.github/actions/formal-models/action.yml)
pins the statechart revision and verifies the TLC download by SHA-256.
No scheduler access, cloud credentials or experiment data are required.
