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

## Implementation checks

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
