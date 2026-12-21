# Client changes

Use [the development checks](docs/development.md) when a change affects one of these decisions.

| Rule | Enforcement in `rust/crates/client` |
| --- | --- |
| Decide which settings belong to the same input layer before combining checkpoint defaults. Preserve state pins. | `submit::CheckpointSettings::overlay`, spec validation and profile, file and batch tests |
| Pick the condition the caller needs. Downloads need a verified archive for the same Attempt. Keep watching peers unless the caller chose `--any`. | `wait::WaitUntil`, `evaluate_run`, `decide_batch` and the two-Attempt CLI test in `tests/cli.rs` |
| For a new ambiguous response, identify what the original submission can prove before allowing recovery. | `submissions::observe_ledger` receives only an exact read. Recovery tests check write counts, identity, revision and time bounds. |
| Group validation feedback by the originating command. Use stable categories that omit user arguments. | `feedback::validation_label` and command attribution and privacy tests |
