"""Offline test double for SDK transport; never contacts W&B.

A logged row lands in the Run's history at once; a row logged below the Run's
next step is dropped, as W&B drops it. `fail_logs` lists the log calls (by the
total count of calls so far) that raise once, and `finish_failures` is how
many calls that end a Run raise. Like the real SDK, a session opened with
`x_update_finish_state=False` flushes on finish and leaves the Run's state alone. `resume_step_lag` makes a resumed handle report a
`step` that many rows behind its history until its first accepted row, as the
real SDK can after a resume; the public API's `lastHistoryStep` stays exact.
"""
import json
import os


def read():
    with open(os.environ["TEST_CLOUD"]) as stream:
        return json.load(stream)


def write(value):
    with open(os.environ["TEST_CLOUD"], "w") as stream:
        json.dump(value, stream)


class Settings:
    model_fields = () if read().get("old_sdk") else ("x_file_stream_no_gzip",)

    def __init__(self, x_update_finish_state=True, **kwargs):
        self.ends = x_update_finish_state
        self.plain = kwargs.pop("x_file_stream_no_gzip", None)
        if self.plain is not None and not self.model_fields:
            raise ValueError("unknown setting")


class Summary:
    def __init__(self, identity):
        self.identity = identity

    def __getitem__(self, key):
        return read()["runs"][self.identity]["summary"][key]

    def __setitem__(self, key, value):
        data = read()
        if data.pop("fail_summary", False):
            write(data)
            raise RuntimeError("summary failed")
        data["runs"][self.identity]["summary"][key] = value
        write(data)

    def __delitem__(self, key):
        data = read()
        del data["runs"][self.identity]["summary"][key]
        write(data)

    def get(self, key, default=None):
        return read()["runs"][self.identity]["summary"].get(key, default)

    def keys(self):
        return read()["runs"][self.identity]["summary"].keys()


class Handle:
    def __init__(self, identity, lag=0, ends=False):
        self.id = identity
        self.ends = ends
        self.summary = Summary(identity)
        self.lag = lag

    @property
    def entity(self):
        return read()["runs"][self.id]["entity"]

    @property
    def project(self):
        return read()["runs"][self.id]["project"]

    @property
    def history_line_count(self):
        return len(read()["runs"][self.id]["history"])

    def _exec(self, query, *, specs):
        assert "sampledHistory" in query and "historyLineCount" in query
        data = read()
        if data.get("read_failure"):
            raise RuntimeError("sensitive diagnostic must not be transported")
        rows = data["runs"][self.id]["history"]
        spec = json.loads(specs[0])
        count = len(rows)
        page = [{k: r[k] for k in spec["keys"]}
                for r in rows if spec["minStep"] <= r["_step"] < spec["maxStep"]]
        if data.get("short_page"):
            page = page[:-1]
        last = self.lastHistoryStep - int(data.get("index_lag", 0))
        return {"project": {"run": {"name": self.id, "historyLineCount": count,
                "historyKeys": {"lastStep": last}, "sampledHistory": [page]}}}

    @property
    def lastHistoryStep(self):
        return max((row["_step"] for row in read()["runs"][self.id]["history"]), default=-1)

    @property
    def step(self):
        return max(self.lastHistoryStep + 1 - self.lag, 0)

    def define_metric(self, name, **options):
        if "*" in name[:-1]:
            raise RuntimeError("glob suffixes only")
        data = read()
        data["runs"][self.id]["definitions"][name] = options
        write(data)

    def log(self, record, step, commit):
        assert commit is True
        data = read()
        run = data["runs"][self.id]
        data["logs"] += 1
        if data["logs"] in data.get("fail_logs", []):
            data["fail_logs"].remove(data["logs"])
            write(data)
            raise RuntimeError("log failed")
        if step <= self.lastHistoryStep:
            data["dropped"] = data.get("dropped", 0) + 1
        else:
            run["history"].append({**record, "_step": step})
            self.lag = 0
        write(data)

    def finish(self, exit_code):
        if not self.ends:
            return
        data = read()
        if data.get("finish_failures"):
            data["finish_failures"] -= 1
            write(data)
            raise RuntimeError("finish failed")
        data["runs"][self.id]["state"] = "finished" if exit_code == 0 else "failed"
        data["finishes"] += 1
        write(data)


class Table(dict):
    """A column holds one kind of value, as in the real SDK, unless mixed types are allowed."""

    def __init__(self, columns, data, allow_mixed_types=False):
        kinds = [{isinstance(value, str) for value in column if value is not None} for column in zip(*data)]
        if not allow_mixed_types and any(len(kind) > 1 for kind in kinds):
            raise TypeError("Data row contained incompatible types")
        super().__init__(columns=columns, data=data, mixed=allow_mixed_types)


class Api:
    default_entity = "fixture"

    def __init__(self, **kwargs):
        pass

    def run(self, path):
        entity, project, identity = path.split("/")
        if identity not in read()["runs"]:
            raise CommError('Could not find run; sensitive diagnostic must not be transported')
        return Handle(identity)


class CommError(Exception):
    pass


def init(**kwargs):
    data = read()
    identity = kwargs["id"]
    if kwargs["resume"] == "must":
        assert identity in data["runs"]
    data["inits"] += 1
    def visible(value):
        if type(value) is float and value == 3.4976104655686546:
            return 3.497610465568654
        if type(value) is float and value.is_integer():
            return int(value)
        if isinstance(value, list):
            return [visible(item) for item in value]
        if not isinstance(value, dict):
            return value
        return {key: item for key, value in value.items()
                if (item := visible(value)) != {}}
    data["runs"].setdefault(identity, {"entity": kwargs["entity"], "name": kwargs["name"],
        "project": kwargs["project"], "config": visible(kwargs["config"]),
        "history": [], "definitions": {}, "summary": {}})
    if kwargs["name"] is not None:
        data["runs"][identity]["name"] = kwargs["name"]
    data["runs"][identity]["state"] = "running"
    data["gzip"] = kwargs["settings"].plain is False
    write(data)
    lag = data.get("resume_step_lag", 0) if kwargs["resume"] == "must" else 0
    return Handle(identity, lag, kwargs["settings"].ends)
