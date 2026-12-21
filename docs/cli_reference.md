# Native client commands

Use the installed CLI for the commands and flags in your release.

```sh
ml-exp --help
ml-exp --help-all
ml-exp submit --help
ml-exp run --help
```

Start with the [quickstart](api-quickstart.md). Use `PROJECT/RUN` to name a
Run outside the default project. For automation, pass `--json` and keep the
returned identities for recovery.

| Task | Guide |
| --- | --- |
| Connect, choose project defaults or configure a proxy | [Configuration](configuration.md) |
| Build a Runtime or reconcile a lost build reply | [Builds](builds.md) |
| Stage or reuse datasets | [Data](data.md) |
| Compare training curves and final results | [Metrics](metrics.md) |
| Cancel, retry, recover a sync or download results | [Recovery](recovery.md) |
| Restore state or request a final archive | [Checkpoints](persistent-checkpoints.md) |
| Remove state or retire a Run | [Administrative maintenance](resource-deletion.md) |

Options resolve in strict precedence from highest to lowest:
1. Explicit CLI flags (`--project`, `--executor`, `--gpus`, `--env`, `--wandb-project`, ...)
2. `--file experiment.json` (on `submit`)
3. Repository config (`ml-exp.toml` or `pyproject.toml` `[tool.ml-exp]` discovered from current/parent directories)
4. User client config (`~/.config/ml-exp/client.json` via `ml-exp config set`)
