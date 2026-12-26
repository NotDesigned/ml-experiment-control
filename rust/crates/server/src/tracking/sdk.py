"""Official W&B SDK effects only. Rust owns routing, records and decisions.

Private bounded frames use stdin/stdout; credentials never enter argv/logs.
No imports from the Python server or user experiment are needed.
"""
import contextlib
import json
import struct
import sys
import tempfile

BOUND = 8 * 1024 * 1024
# Each open W&B Run is a stream inside wandb-core on a small shared host.
SESSION_LIMIT = 16
sessions = {}
# Known next physical step and row count. They can differ after a gap.
# A resumed handle's step can lag behind the actual W&B history.
heads = {}


class RequestFailed(Exception):
    def __init__(self, code):
        self.code = code


def request(stage, operation):
    try:
        return operation()
    except (RequestFailed, ImportError):
        raise
    except Exception as exc:
        # Never transport provider messages, URLs, credentials or tracebacks.
        status = getattr(getattr(exc, 'response', None), 'status_code', None)
        if status == 401 or type(exc).__name__ == 'AuthenticationError':
            code = 'WANDB_AUTHENTICATION_FAILED'
        elif status == 403 or type(exc).__name__ == 'PermissionError':
            code = 'WANDB_PERMISSION_DENIED'
        elif stage == 'REMOTE_READ' and type(exc).__name__ == 'CommError' and 'Could not find run' in str(exc):
            code = 'WANDB_REMOTE_RUN_MISSING'
        else:
            code = 'WANDB_' + stage + '_FAILED'
        raise RequestFailed(code) from None


def exact(stream, length):
    chunks = bytearray()
    while len(chunks) < length:
        chunk = stream.read(length - len(chunks))
        if not chunk:
            raise EOFError()
        chunks.extend(chunk)
    return bytes(chunks)


def close(identity):
    """Flush and end one session. It is forgotten even if the SDK fails."""
    handle, directory = sessions.pop(identity)
    heads.pop(identity, None)
    try:
        handle.finish(exit_code=0)
    finally:
        directory.cleanup()


def session(sdk, api, job, ends=False):
    """The open handle of a Run. Only one opened with `ends` tells W&B how the Run ended.

    Any other session closes without a final state, because a restart, an eviction or a
    retry closes it while the job still runs. W&B then waits for the next heartbeat.
    """
    identity = job["wandb_id"]
    if identity in sessions:
        sessions[identity] = sessions.pop(identity)
        return sessions[identity][0]
    if len(sessions) >= SESSION_LIMIT:
        # Finishing flushes, so the least recently used Run only resumes later.
        with contextlib.suppress(Exception):
            close(next(iter(sessions)))
    route = job["route"]
    scope = job["scope"]
    lineage_resume = bool(job.get("lineage_resume"))
    floor = count = 0
    remote_exists = False
    if job["resume"] == "must" or lineage_resume:
        # Never recreate a previously opened Run. For a lineage
        # continuation on its first open (resume == "allow"), tolerate a parent
        # Run that has not flushed its first row to W&B yet.
        try:
            remote = request('REMOTE_READ', lambda: remote_run(api, job))
        except RequestFailed as exc:
            if lineage_resume and job["resume"] == "allow" and exc.code == 'WANDB_REMOTE_RUN_MISSING':
                remote = None
            else:
                raise
        if remote is not None:
            remote_exists = True
            last = request("REMOTE_READ", lambda: remote.lastHistoryStep)
            count = request("REMOTE_READ", lambda: remote.history_line_count)
            if type(last) is not int or type(count) is not int or last + 1 < count or count < 0:
                raise RequestFailed("WANDB_HISTORY_NOT_READY")
            floor = last + 1
    cfg_ml_expd = (job.get("config") or {}).get("ml_expd") if isinstance(job.get("config"), dict) else None
    wandb_group = (
        cfg_ml_expd.get("group")
        if isinstance(cfg_ml_expd, dict) and isinstance(cfg_ml_expd.get("group"), str) and cfg_ml_expd.get("group")
        else scope["project"] + "/" + scope["run"]
    )
    preserve_config = lineage_resume and remote_exists
    # Off unless asked for, and an older SDK refuses a setting that it does not know. The SDK
    # itself asks W&B whether it takes gzip.
    known = getattr(sdk.Settings, "model_fields", ())
    gzip = {"x_file_stream_no_gzip": False} if "x_file_stream_no_gzip" in known else {}
    directory = tempfile.TemporaryDirectory(prefix="ml-exp-wandb-")
    try:
        handle = request('INIT', lambda: sdk.init(
            entity=route["entity"], project=route["project"], id=identity,
            # Reopening for a retry, continuation or late metrics must keep user edits.
            name=None if remote_exists else job["run_name"],
            group=wandb_group,
            job_type="attempt", resume=job["resume"], reinit="create_new",
            config=None if preserve_config else job["config"], settings=sdk.Settings(
                api_key=job["api_key"], base_url="https://api.wandb.ai",
                root_dir=directory.name, disable_git=True, disable_code=True,
                x_disable_stats=True, x_disable_meta=True,
                x_disable_machine_info=True, console="off", quiet=True,
                init_timeout=30, x_file_stream_transmit_interval=5,
                x_update_finish_state=ends, **gzip)))
        if (handle.id, handle.entity, handle.project) != (
                identity, route["entity"], route["project"]):
            raise ValueError("SDK identity differs")
    except Exception:
        directory.cleanup()
        raise
    sessions[identity] = (handle, directory)
    heads[identity] = (floor, count)
    return handle


def result_table(sdk, table):
    """W&B refuses a column that mixes numbers and text, so such a table goes untyped."""
    try:
        return sdk.Table(columns=table["columns"], data=table["rows"])
    except TypeError:
        return sdk.Table(columns=table["columns"], data=table["rows"], allow_mixed_types=True)


def dispatch(job):
    operation = job["operation"]
    if operation == "workspace":
        return save_workspace(job)
    if operation == "shutdown":
        # One failure must not cost the other Runs their flush.
        for identity in list(sessions):
            with contextlib.suppress(Exception):
                close(identity)
        return {"shutdown": True}
    if operation == "close":
        if job["wandb_id"] in sessions:
            request('WRITE', lambda: close(job["wandb_id"]))
        return {"closed": True}
    import wandb as sdk
    api = sdk.Api(api_key=job["api_key"],
                  overrides={"base_url": "https://api.wandb.ai"}, timeout=15)
    if operation == "default_entity":
        return {"entity": request('DEFAULT_ENTITY', lambda: api.default_entity)}
    if operation == "history":
        remote = request("REMOTE_READ", lambda: remote_run(api, job))
        page = request("REMOTE_READ", lambda: history_page(
            remote, job["physical"], job["lines"], job["scope_id"]))
        if remote.id in heads and page.get("more") is False and page["physical"] >= heads[remote.id][0]:
            heads[remote.id] = (page["physical"], page["lines"])
        return page
    if operation == "begin":
        handle = session(sdk, api, job)
        floor, lines = heads[job["wandb_id"]]
        if handle.step > floor:
            # A sibling scope or an interrupted writer has unverified rows.
            raise RequestFailed("WANDB_HISTORY_NOT_READY")
        return {"physical": floor, "lines": lines}
    if operation == "apply":
        handle = session(sdk, api, job)
        for definition in job["definitions"]:
            # In a metric name `*` is a character. W&B reads it as a prefix at the end and
            # refuses it anywhere else. Such a metric is logged without a definition.
            if "*" not in definition["name"] or definition["name"] == "ml_expd/*":
                handle.define_metric(definition["name"], **definition["options"])
        if "sdk_config" in job:
            handle.config.update({"sdk": job["sdk_config"]}, allow_val_change=True)
        transition_note = job.get("transition_note")
        if isinstance(transition_note, str) and transition_note:
            handle.summary["ml_expd/last_transition"] = transition_note
        step = start = max(handle.step, heads[job["wandb_id"]][0])
        if job["history"] and job.get("physical") != start:
            raise RequestFailed("WANDB_HISTORY_NOT_READY")
        note_pending = transition_note if isinstance(transition_note, str) and transition_note else None
        for raw_record in job["history"]:
            record = dict(raw_record)
            record["ml_expd/scope"] = job["scope"]["id"]
            if record.get("ml_expd/kind") == "metric_table":
                table = json.loads(record["ml_expd/record"])["table"]
                record["global_step"] = table["step"]
                record["tables/" + table["name"]] = result_table(sdk, table)
            if note_pending is not None:
                record.setdefault("ml_expd/transition", note_pending)
                note_pending = None
            request('WRITE', lambda rec=record, st=step: handle.log(rec, step=st, commit=True))
            step += 1
        if job.get("display") is not None:
            patch = job["display"]
            for key in patch["delete"]:
                if key in handle.summary.keys():
                    del handle.summary[key]
            for key, value in patch["set"].items():
                handle.summary[key] = value
        # Transport receipt only. The publisher checks the remote history
        # independently, including after timeouts and partial writes.
        if job["history"] and handle.step != step:
            raise RequestFailed('WANDB_WRITE_FAILED')
        return {"applied": True, "rows": step - start}
    if operation == "finish":
        if job["wandb_id"] in sessions:
            request('WRITE', lambda: close(job["wandb_id"]))
        handle = session(sdk, api, job, ends=True)
        # Forget it first: a failed finish must not leave a dead handle that
        # every later request for this Run would be sent to.
        _, directory = sessions.pop(job["wandb_id"])
        heads.pop(job["wandb_id"], None)
        try:
            request('WRITE', lambda: handle.finish(exit_code=job["exit_code"]))
        finally:
            directory.cleanup()
        return {"finished": True}
    raise ValueError("unknown SDK request")


def main():
    incoming, outgoing = sys.stdin.buffer, sys.stdout.buffer
    while True:
        try:
            header = exact(incoming, 4)
        except EOFError:
            break
        length, = struct.unpack(">I", header)
        if not 0 < length <= BOUND:
            raise ValueError("frame bound")
        raw = exact(incoming, length)
        try:
            job = json.loads(raw)
            with contextlib.redirect_stdout(sys.stderr):
                stage = 'WRITE' if job.get('operation') in ('apply', 'finish') else 'REMOTE_READ'
                result = request(stage, lambda: dispatch(job))
        except ImportError:
            result = {"error": "WANDB_SDK_NOT_INSTALLED"}
        except RequestFailed as exc:
            result = {"error": exc.code}
        except Exception:
            result = {"error": "WANDB_REQUEST_FAILED"}
        encoded = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
        if not 0 < len(encoded) <= BOUND:
            raise ValueError("response bound")
        outgoing.write(struct.pack(">I", len(encoded)) + encoded)
        outgoing.flush()


if __name__ == "__main__":
    main()
