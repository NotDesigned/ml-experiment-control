"""Small, fresh history reads through the public SDK's GraphQL transport.

Only request identity columns. Prove coverage against the physical step
interval or, for a sparse tail, the independently reported row count.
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


def history_page(run, start, lines, scope):
    spec = {"keys": ["_step", "ml_expd/scope", "ml_expd/sequence", "ml_expd/event_id"],
            "minStep": start, "maxStep": start + PAGE, "samples": PAGE + 2}
    data = run._exec(HISTORY, specs=[json.dumps(spec)])["project"]["run"]
    if data["name"] != run.id:
        raise ValueError("unexpected run")
    count = data["historyLineCount"]
    last = (data["historyKeys"] or {}).get("lastStep", -1)
    if (type(count) is not int or type(last) is not int or count < lines
            or last + 1 - start < count - lines):
        return {"index_pending": True}
    end = min(start + PAGE, last + 1)
    more = end <= last
    page, = data["sampledHistory"]
    # Some W&B backends include the upper boundary as an extra sample.
    if page and page[-1]["_step"] == end and more:
        page = page[:-1]
    # A producer can skip a step. The entire tail must account for exactly
    # the increase in historyLineCount, including rows from sibling scopes.
    expected = end - start if more else count - lines
    if len(page) != expected or lines + expected > count:
        return {"index_pending": True}
    records = []
    previous = start - 1
    for row in page:
        step = row["_step"]
        if type(step) is not int or not previous < step < end or not isinstance(row["ml_expd/scope"], str):
            raise ValueError("history coverage")
        previous = step
        if row["ml_expd/scope"] == scope:
            records.append([row["ml_expd/sequence"], row["ml_expd/event_id"]])
    if previous != end - 1:
        return {"index_pending": True}
    return {"physical": end, "lines": lines + len(page), "more": more, "records": records}
