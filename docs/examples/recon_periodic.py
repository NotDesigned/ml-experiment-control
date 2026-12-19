"""Run one ReCon checkpoint evaluation from the repo root and publish its report."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import ml_exp


def publish(result, step, checkpoint_id):
    """Preserve the complete original report in OUTPUT_DIR for later analysis."""
    if type(result.get("global_step")) is not int or result["global_step"] != step:
        raise ValueError("evaluation and restored checkpoint steps differ")
    units = {
        "eval/val_loss": "nats/token",
        "eval/val_bpb": "bits/byte",
        "eval/passkey_acc_mean": "1",
        "eval/recall6_f1_mean": "1",
    }
    scores = {key: result[key] for key in units if key in result}
    if not scores or any(type(x) not in (float, int) or not math.isfinite(x) for x in scores.values()):
        raise ValueError("expected finite evaluation scores")
    with ml_exp.init(units=units) as run:
        tables = {}
        for key, table in result.get("tables", {}).items():
            if key.startswith("eval/"):
                rows = [[None if isinstance(x, float) and not math.isfinite(x) else x
                         for x in row] for row in table["rows"]]
                tables[key] = {"columns": table["columns"], "rows": rows}
        run.log_eval(scores=scores, step=step, checkpoint_id=checkpoint_id, tables=tables)


def main():
    step = int(os.environ["RESUME_STEP"])
    checkpoint_id = os.environ["RESUME_CHECKPOINT_ID"]
    report = Path(os.environ["OUTPUT_DIR"]) / "eval_results.json"
    if report.exists():
        raise FileExistsError("use a fresh evaluation output directory")
    # This wrapper owns the SDK stream. The nested evaluator writes its native report.
    env = os.environ.copy()
    for key in ("ML_EXP_METRICS_FILE", "METRICS_PATH"):
        env.pop(key, None)
    subprocess.run(["bash", "scripts/polaris/eval_restore.sh", *sys.argv[1:]], env=env, check=True)
    result, = json.loads(report.read_text(encoding="utf-8"))
    publish(result, step, checkpoint_id)


if __name__ == "__main__":
    main()
