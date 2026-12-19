"""Optional view writer loaded into the isolated server SDK process."""


def panel_groups(layout):
    sections = {}
    pinned = []
    ordered = sorted(layout.items(), key=lambda pair: (not pair[1].get("primary"), pair[0]))
    for key, spec in ordered:
        kind = spec["kind"]
        if spec.get("primary"):
            pinned.append("summary:" + key)
        if kind == "table":
            section = "03  Evaluation details"
        elif kind == "diagnostic":
            section = "04  Optimization and performance"
        elif kind == "bar" or key.startswith("eval/"):
            section = "02  Evaluation"
        else:
            section = "01  Training and validation"
        label = key.replace("_", " ")
        if spec.get("goal"):
            label += "  " + ("↓" if spec["goal"] == "minimize" else "↑")
        sections.setdefault(section, []).append((key, kind, label))
    return sorted(sections.items()), pinned[:8]


def save_workspace(job):
    import os
    os.environ["WANDB_API_KEY"] = job["api_key"]
    os.environ["WANDB_SILENT"] = "true"
    from wandb_workspaces import workspaces as ws
    import wandb_workspaces.reports.v2 as wr

    group = job["group"]
    token = job["token"]
    entity, project = job["entity"], job["project"]
    url = f"https://wandb.ai/{entity}/{project}?nw={token}"
    previous = job["previous"]
    groups, pinned = panel_groups(job["layout"])
    try:
        view = ws.Workspace.from_url(url)
    except ValueError as exc:
        # SDK 0.5.0 distinguishes an absent view from missing project access.
        if previous or str(exc) != f"Workspace `{token}` not found in project `{project}`":
            raise
        view = ws.Workspace(
            entity=entity, project=project, name="ml-exp · " + group, auto_generate_panels=False,
            runset_settings=ws.RunsetSettings(filters=[ws.Metric("Group") == group]),
            settings=ws.WorkspaceSettings(x_axis="global_step", smoothing_type="none",
                                          sort_panels_alphabetically=False))
        # Reserve this view name before the first write so a lost receipt never
        # results in a second saved view.
        view._internal_name = f"nw-{token}-v"
    else:
        if not previous or (view._internal_id, view._internal_updated_at, view.url) != (
                previous["id"], previous["updated"], previous["url"]):
            return {"edited": True}

    def panel(key, kind, label):
        if kind == "table":
            return wr.WeavePanelSummaryTable(table_name=key)
        if kind == "bar":
            return wr.BarPlot(title=label, metrics=[key], orientation="h", aggregate=False)
        return wr.LinePlot(title=label, x="global_step", y=[key], title_x="Training step",
                           smoothing_type="none", aggregate=False)

    sections = []
    for title, entries in groups:
        cols = 1 if title.startswith("03") else 2
        sections.append(ws.Section(
            name=title, panels=[panel(*entry) for entry in entries],
            is_open=not title.startswith("04"),
            layout_settings=ws.SectionLayoutSettings(columns=cols, rows=(len(entries)+cols-1)//cols),
            panel_settings=ws.SectionPanelSettings(x_axis="global_step")))
    view.sections = sections
    view.runset_settings.pinned_columns = pinned
    view.save()
    if view.url != url:
        raise ValueError("workspace identity changed")
    return {"url": view.url, "id": view._internal_id, "updated": view._internal_updated_at}
