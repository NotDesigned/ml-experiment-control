"""ML-Exp scalar and table SDK. Standalone Python 3.8+, no network or dependencies."""
import atexit
import json
import math
import os
import re
import stat
from pathlib import Path
import threading
import time

__version__ = "0.45.45"
_HISTORY_LOCK_SECONDS = 5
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


def _table(name, columns, rows, step, checkpoint_id=None):
    if (not isinstance(name, str) or len(name) > 128 or
            not re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", name)):
        raise ValueError("table name must be a relative slash-separated identifier")
    if type(step) is not int or not 0 <= step < 2**63:
        raise ValueError("table requires an absolute nonnegative step")
    if isinstance(columns, str) or not isinstance(columns, (tuple, list)):
        raise ValueError("expected column names")
    columns = [_label(c) for c in columns]
    if not 1 <= len(columns) <= 64 or len(set(columns)) != len(columns):
        raise ValueError("expected 1-64 unique column names")
    data = []
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != len(columns) or len(data) >= 1024:
            raise ValueError("invalid table width or more than 1024 rows")
        if any(v is not None and type(v) not in (int, float, str, bool) for v in row):
            raise ValueError("table cells must be JSON scalars")
        data.append(list(row))
    if not data:
        raise ValueError("empty table")
    result = dict(name=name, columns=columns, rows=data, step=step)
    if checkpoint_id is not None:
        result["checkpoint_id"] = _label(checkpoint_id)
    return result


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


def _qualified(name, prefix):
    name = _label(name)
    if name.startswith(prefix + "/"):
        return name
    if prefix == "train":
        if name in ("grad_norm", "weight_norm", "loss_scale", "clip_fraction"):
            prefix = "optim"
        elif name in ("tokens_per_sec", "samples_per_sec", "peak_mem_gb", "step_time"):
            prefix = "perf"
        elif name.startswith(("optim/", "perf/")):
            return name
    return _label(prefix + "/" + name)


def _names(data, prefix):
    result = {}
    for key, value in data.items():
        name = _qualified(key, prefix)
        if name in result:
            raise ValueError("duplicate metric name: " + name)
        result[name] = value
    return result


def _table_data(value):
    if isinstance(value, dict) and "columns" in value and "rows" in value:
        return value["columns"], value["rows"]
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], dict):
        columns = list(value[0])
        if all(isinstance(row, dict) and row.keys() == value[0].keys() for row in value):
            return columns, [[row[k] for k in columns] for row in value]
    raise ValueError("expected a columns/rows table or a list of records with matching keys")


class Run:
    def __init__(self, config, units, path, append=False):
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
        self._history_lock = None
        if managed and path is not None:
            raise ValueError("the worker sets the metrics destination")
        self.path = Path(managed or path or "metrics.jsonl")
        if self._rank != 0:
            return
        header = _encode({"ml_exp": 1, "config": self.config}, 16384) if self.config else None
        if not isinstance(append, bool) or (append and not managed and path is None):
            raise ValueError("append needs the current worker destination or an explicit local path")
        if not append:
            self.path.parent.mkdir(parents=True, exist_ok=True)

        def opener(name, flags):
            if append:
                flags &= ~os.O_CREAT
            return os.open(name, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0), 0o600)

        stream = open(self.path, "a+b" if append else "x+b", opener=opener)
        try:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("metrics destination must be a regular file")
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                lock_path = os.environ.get("ML_EXP_METRICS_LOCK") if managed else None
                if lock_path:
                    self._history_lock = open(lock_path, "r+b", opener=opener)
                    if not stat.S_ISREG(os.fstat(self._history_lock.fileno()).st_mode):
                        raise ValueError("metrics lock must be a regular file")
            if append:
                self._restore(stream, config is not None)
            elif header:
                self._append(stream, [header])
            self._file = stream
        except BaseException:
            if self._history_lock is not None:
                self._history_lock.close()
            stream.close()
            raise

    def _append(self, stream, lines):
        # A history reader may need longer than one polling interval to
        # hash the prefix. Give it a few seconds, then write anyway: a stuck
        # reader may retry its read, but it must never stall training.
        if self._history_lock is not None:
            import fcntl
            deadline = time.monotonic() + _HISTORY_LOCK_SECONDS
            while True:
                try:
                    fcntl.flock(self._history_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.005)
        try:
            stream.writelines(lines)
            stream.flush()
        finally:
            if self._history_lock is not None:
                fcntl.flock(self._history_lock, fcntl.LOCK_UN)

    def _restore(self, stream, supplied_config):
        stream.seek(0)
        previous = {}
        first = True
        units = {}
        while True:
            line = stream.readline(65537)
            if not line:
                break
            if len(line) > 65536 or not line.endswith(b"\n"):
                raise ValueError("incomplete or oversized metric record")
            row = json.loads(line)
            if not isinstance(row, dict) or type(row.get("ml_exp")) is not int or row["ml_exp"] != 1:
                raise ValueError("expected an ML-Exp SDK stream")
            if "config" in row:
                if not first or len(line) > 16384 or set(row) != {"ml_exp", "config"} or not isinstance(row["config"], dict):
                    raise ValueError("invalid or duplicate config header")
                previous = row["config"]
            elif "table" in row:
                if set(row) != {"ml_exp", "table"} or not isinstance(row["table"], dict):
                    raise ValueError("invalid table record")
                _encode({"ml_exp": 1, "table": _table(**row["table"])})
            else:
                name, step, value = _label(row.get("name")), row.get("step"), row.get("value")
                units[name] = _label(row.get("unit"))
                if type(step) is not int or not 0 <= step < 2**63 or type(row.get("summary", False)) is not bool:
                    raise ValueError("invalid metric step or summary")
                if "value" not in row or (value is None and row.get("status") not in ("FAILED", "MISSING")):
                    raise ValueError("missing metric value")
                if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                    raise ValueError("invalid metric value")
                if row.get("summary"):
                    dict.__setitem__(self.summary, name, value)
                else:
                    self._last, self._next = step, max(self._next, step + 1)
            first = False
        if supplied_config and self.config != previous:
            raise ValueError("cannot change config when continuing an existing stream")
        self.config = previous
        self.units = {**units, **self.units}
        stream.seek(0, os.SEEK_END)

    def log_train(self, *, step, units=None, **metrics):
        """Record an absolute optimizer step, routing common optimizer and performance keys."""
        self.log(_names(metrics, "train"), step=step, units=_names(units or {}, "train"))

    def log_val(self, *, step, units=None, checkpoint_id=None, **metrics):
        """Record validation curves at the measured training step."""
        context = {} if checkpoint_id is None else {"checkpoint_id": _label(checkpoint_id)}
        self.log(_names(metrics, "val"), step=step, units=_names(units or {}, "val"), **context)

    def log_eval(self, *, step, scores, tables=None, checkpoint_id=None, units=None, **context):
        """Validate all scores and bounded tables before appending any part of the evaluation."""
        with _lock:
            if self._rank != 0 or self._pid != os.getpid():
                return
            if self._closed:
                raise RuntimeError("run has already finished")
            if context.keys() - _context:
                raise ValueError("unknown evaluation context")
            step = _scalar(step)
            if checkpoint_id is not None:
                context["checkpoint_id"] = _label(checkpoint_id)
            lines = []
            for name, table in _names(tables or {}, "eval").items():
                columns, rows = _table_data(table)
                lines.append(_encode({"ml_exp": 1, "table": _table(
                    name, columns, rows, step, checkpoint_id)}))
            self.log(_names(scores, "eval"), step=step, units=_names(units or {}, "eval"), **context)
            self._append(self._file, lines)

    def log_table(self, name, columns, rows, *, step, checkpoint_id=None):
        """Send a bounded public result table without advancing the training step."""
        with _lock:
            if self._rank != 0 or self._pid != os.getpid():
                return
            if self._closed:
                raise RuntimeError("run has already finished")
            table = _table(name, columns, rows, step, checkpoint_id)
            self._append(self._file, [_encode({"ml_exp": 1, "table": table})])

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
            self._append(self._file, lines)
            if not summary:
                self._last, self._next = step, max(self._next, step + 1)

    def finish(self):
        global _active
        with _lock:
            if self._file is not None and self._pid == os.getpid():
                try:
                    self._file.close()
                finally:
                    if self._history_lock is not None:
                        self._history_lock.close()
            self._closed = True
            if _active is self:
                _active = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.finish()


def init(*, config=None, units=None, path=None, append=False):
    """Use append=True only for sequential processes in this attempt. Config is public experiment metadata, never credentials."""
    global _active, summary
    with _lock:
        if _active is not None:
            raise RuntimeError("finish the current ML-Exp run before starting another")
        _active = Run(config, units, path, append)
        summary = _active.summary
        return _active


def log(data, *, step=None, **options):
    if _active is None:
        raise RuntimeError("call ml_exp.init() before log()")
    _active.log(data, step=step, **options)


def _current():
    if _active is None:
        raise RuntimeError("call ml_exp.init() before logging")
    return _active


def log_train(**kwargs):
    _current().log_train(**kwargs)


def log_val(**kwargs):
    _current().log_val(**kwargs)


def log_eval(**kwargs):
    _current().log_eval(**kwargs)


def log_table(name, columns, rows, *, step, checkpoint_id=None):
    if _active is None:
        raise RuntimeError("call ml_exp.init() before log_table()")
    _active.log_table(name, columns, rows, step=step, checkpoint_id=checkpoint_id)


def finish():
    if _active is not None:
        _active.finish()


atexit.register(finish)
