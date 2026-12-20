"""Small, fresh history reads through the public SDK's GraphQL transport.

Only request the identity columns. A sampled result is evidence only when
every physical step in the requested interval is present exactly once.
"""

PAGE = 8192
HISTORY = """
query PublicationHistory($entity: String!, $project: String!, $name: String!, $specs: [JSONString!]!) {
  project(entityName: $entity, name: $project) {
    run(name: $name) {
      name historyLineCount historyKeys sampledHistory(specs: $specs)
    }
  }
}
"""


def remote_run(api, job):
    route, identity = job["route"], job["wandb_id"]
    run = api.run(f'{route["entity"]}/{route["project"]}/{identity}')
    if (run.id, run.entity, run.project) != (identity, route["entity"], route["project"]):
        raise ValueError("remote identity differs")
    return run


def history_page(run, start, scope):
    spec = {"keys": ["_step", "ml_expd/scope", "ml_expd/sequence", "ml_expd/event_id"],
            "minStep": start, "maxStep": start + PAGE, "samples": PAGE + 2}
    data = run._exec(HISTORY, specs=[json.dumps(spec)])["project"]["run"]
    if data["name"] != run.id:
        raise ValueError("unexpected run")
    count = data["historyLineCount"]
    last = (data["historyKeys"] or {}).get("lastStep", -1)
    if type(count) is not int or type(last) is not int or count < start or last + 1 != count:
        return {"index_pending": True}
    end = min(start + PAGE, count)
    page, = data["sampledHistory"]
    # Some W&B backends include the upper boundary as an extra sample.
    if page and page[-1]["_step"] == end and end < count:
        page = page[:-1]
    if len(page) != end - start:
        return {"index_pending": True}
    records = []
    for step, row in enumerate(page, start):
        if row["_step"] != step or not isinstance(row["ml_expd/scope"], str):
            raise ValueError("history coverage")
        if row["ml_expd/scope"] == scope:
            records.append([row["ml_expd/sequence"], row["ml_expd/event_id"]])
    return {"physical": end, "more": end < count, "records": records}
