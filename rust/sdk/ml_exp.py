"""ML-Exp scalar SDK. Standalone Python 3.8+, no network or dependencies."""
import atexit
import json
import math
import os
from pathlib import Path
import threading
import time

__version__ = "0.39.0"
_active = None
_lock = threading.RLock()
_context = {"epoch", "timestamp", "dataset_id", "variant_id", "checkpoint_id",
            "protocol_id", "numerator", "denominator", "error", "status"}


def _label(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 128 or not value.isprintable():
        raise ValueError("metric names and units need 1-128 printable characters")
    return value


def _scalar(value):
    # Torch and NumPy expose item() for a scalar. Do not import either package.
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("expected a numeric scalar")
    return value


def _encode(obj, limit=65536):
    line = (json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    if len(line) > limit:
        raise ValueError("ML-Exp record exceeds %d bytes" % limit)
    return line


def _rank():
    for key in ("RANK", "OMPI_COMM_WORLD_RANK", "PMI_RANK", "SLURM_PROCID", "LOCAL_RANK"):
        if key in os.environ:
            return int(os.environ[key])
    return 0


class _Summary(dict):
    def __init__(self, run):
        super().__init__()
        self._run = run

    def __setitem__(self, name, value):
        self.update({name: value})

    def update(self, *args, **kwargs):
        values = dict(*args, **kwargs)
        self._run.log(values, summary=True)
        super().update(values)


class Run:
    def __init__(self, config, units, path):
        self.config = dict(config or {})
        self.units = dict(units or {})
        self.summary = _Summary(self)
        self._pid = os.getpid()
        self._rank = _rank()
        self._next = 0
        self._last = 0
        self._closed = False
        self._file = None
        managed = os.environ.get("ML_EXP_METRICS_FILE")
        if managed and path is not None:
            raise ValueError("the worker sets the metrics destination")
        self.path = Path(managed or path or "metrics.jsonl")
        if self._rank != 0:
            return
        header = _encode({"ml_exp": 1, "config": self.config}, 16384) if self.config else None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # One stream per execution. Never truncate or mix independent experiments.
        self._file = self.path.open("xb")
        if header:
            self._file.write(header)
            self._file.flush()

    def log(self, data, *, step=None, units=None, summary=False, **context):
        with _lock:
            if self._rank != 0 or self._pid != os.getpid():
                return
            if self._closed:
                raise RuntimeError("run has already finished")
            if not isinstance(data, dict) or not data:
                raise TypeError("log expects a nonempty dict of named scalars")
            if not isinstance(summary, bool) or context.keys() - _context:
                raise ValueError("invalid summary or unknown metric context")
            if step is None:
                step = self._last if summary else self._next
            step = _scalar(step)
            if not isinstance(step, int) or not 0 <= step < 2**63:
                raise ValueError("step must be a nonnegative integer")
            context.setdefault("timestamp", time.time())
            lines = []
            for key, value in data.items():
                name = _label(key)
                if name in ("global_step", "global_epoch", "_step") or name.startswith("ml_expd/"):
                    raise ValueError("reserved metric name: " + name)
                unit = _label((units or {}).get(name, self.units.get(name, "1")))
                record = dict(context, ml_exp=1, name=name, step=step, unit=unit)
                if summary:
                    record["summary"] = True
                if value is None and context.get("status") in ("FAILED", "MISSING"):
                    record["value"] = None
                else:
                    value = _scalar(value)
                    if math.isfinite(value):
                        record["value"] = value
                    else:
                        record.update(value=None, status="FAILED", error="NONFINITE_OR_MISSING_VALUE")
                lines.append(_encode(record))
            self._file.writelines(lines)
            self._file.flush()
            if not summary:
                self._last, self._next = step, max(self._next, step + 1)

    def finish(self):
        global _active
        with _lock:
            if self._file is not None and self._pid == os.getpid():
                self._file.close()
            self._closed = True
            if _active is self:
                _active = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.finish()


def init(*, config=None, units=None, path=None):
    """Start a fresh run. Config is public experiment metadata, never credentials."""
    global _active, summary
    with _lock:
        if _active is not None:
            raise RuntimeError("finish the current ML-Exp run before starting another")
        _active = Run(config, units, path)
        summary = _active.summary
        return _active


def log(data, *, step=None, **options):
    if _active is None:
        raise RuntimeError("call ml_exp.init() before log()")
    _active.log(data, step=step, **options)


def finish():
    if _active is not None:
        _active.finish()


atexit.register(finish)
