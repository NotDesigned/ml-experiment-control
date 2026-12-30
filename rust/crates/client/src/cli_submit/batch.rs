//! Submit every Run of a batch file.
use super::*;

pub(super) fn handle(
    args: &SubmitArgs,
    inputs: &Inputs<'_>,
    batch_path: &Path,
) -> Result<Output, Box<dyn std::error::Error>> {
    let raw_text = std::fs::read_to_string(batch_path)
        .map_err(|_| format!("cannot read batch spec {}", batch_path.display()))?;
    let batch = ml_exp_client::batch_submit::BatchSpec::parse(&raw_text)?;
    // Validate all specs up front before submitting any Run.
    let specs = batch
        .runs
        .iter()
        .map(|item| resolving::spec(args, inputs, Some(&item.name), item, &batch.defaults))
        .collect::<Result<Vec<_>, _>>()?;
    let Inputs {
        client,
        config,
        json_output,
        ..
    } = *inputs;
    let (preflight, wait) = (args.preflight, args.wait);
    let state_dir = submissions_directory(config);
    let mut rows_json = Vec::with_capacity(specs.len());
    let mut rows_text = Vec::with_capacity(specs.len());
    let mut had_error = false;
    for (spec, outcome) in submit::batch_outcomes(&specs, |spec| {
        if preflight {
            submit::preflight(client, spec)
        } else {
            submit::run(
                client,
                spec,
                &state_dir,
                hooks(
                    &mut |summary| confirm(summary, !args.confirm),
                    &mut printed,
                    wait,
                ),
            )
        }
    }) {
        let rname = spec.run_id.as_deref().unwrap_or("-");
        match outcome {
            Ok(val) => {
                let st = if preflight {
                    match val["preflight"].as_str() {
                        Some("OK") => "PREFLIGHT_OK",
                        Some("WARNING") => "PREFLIGHT_WARN",
                        _ if val["ok"] == true => "PREFLIGHT_OK",
                        _ => "PREFLIGHT_ERR",
                    }
                } else {
                    val["job_state"]
                        .as_str()
                        .or_else(|| val["status"].as_str())
                        .unwrap_or("SUBMITTED")
                };
                let sub = val["submission_id"].as_str().unwrap_or("-");
                rows_text.push((
                    rname.to_owned(),
                    st.to_owned(),
                    spec.executor.clone(),
                    format!("{}g", spec.gpus),
                    sub.to_owned(),
                ));
                rows_json.push(val);
            }
            Err(err) => {
                had_error = true;
                let mut row = serde_json::json!({
                    "run_id": rname,
                    "executor": spec.executor,
                    "gpus": spec.gpus,
                    "error": err.to_string(),
                });
                let status =
                    if let ml_exp_client::Error::SubmissionUnconfirmed { submission, .. }
                    | ml_exp_client::Error::SubmissionReprepare { submission, .. } = &err
                    {
                        row["submission_id"] = submission.clone().into();
                        let diagnostic = ml_exp_client::error_document(&err);
                        for key in ["code", "http_code", "http_status", "retry_after_seconds"] {
                            if let Some(value) = diagnostic["error"].get(key) {
                                row[key] = value.clone();
                            }
                        }
                        if let Some(action) = diagnostic["error"].get("next_action") {
                            row["next_action"] = action.clone();
                            "PREPARED"
                        } else {
                            "UNCONFIRMED"
                        }
                    } else {
                        "ERROR"
                    };
                row["status"] = status.into();
                rows_text.push((
                    rname.to_owned(),
                    status.into(),
                    spec.executor.clone(),
                    format!("{}g", spec.gpus),
                    err.to_string(),
                ));
                rows_json.push(row);
            }
        }
    }
    if json_output {
        let doc = serde_json::json!({
            "batch_count": rows_json.len(),
            "ok": !had_error,
            "runs": rows_json,
        });
        if had_error {
            write_stdout_line(&serde_json::to_string_pretty(&doc)?)?;
            return Err(Box::new(Reported(
                "one or more batch Runs failed to submit".into(),
            )));
        }
        Ok(Output::Json(doc))
    } else {
        let mut w = [3usize, 5, 8, 4];
        for (r, s, e, g, _) in &rows_text {
            w[0] = w[0].max(r.len());
            w[1] = w[1].max(s.len());
            w[2] = w[2].max(e.len());
            w[3] = w[3].max(g.len());
        }
        let mut out = vec![format!(
            "{:<w0$}  {:<w1$}  {:<w2$}  {:<w3$}  SUBMISSION",
            "RUN",
            "STATE",
            "EXECUTOR",
            "GPUS",
            w0 = w[0],
            w1 = w[1],
            w2 = w[2],
            w3 = w[3]
        )];
        for (r, s, e, g, sub) in &rows_text {
            out.push(format!(
                "{:<w0$}  {:<w1$}  {:<w2$}  {:<w3$}  {sub}",
                r,
                s,
                e,
                g,
                w0 = w[0],
                w1 = w[1],
                w2 = w[2],
                w3 = w[3]
            ));
        }
        let rendered = out.join("\n");
        if had_error {
            write_stdout_line(&rendered)?;
            return Err(Box::new(Reported(
                "one or more batch Runs failed to submit".into(),
            )));
        }
        Ok(Output::Text(rendered))
    }
}
