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
                let mut row = error_row(&err);
                let rname = row["run_id"].as_str().unwrap_or(rname).to_owned();
                row["run_id"] = rname.clone().into();
                row["executor"] = spec.executor.clone().into();
                row["gpus"] = spec.gpus.into();
                let status = row["status"].as_str().unwrap_or("ERROR");
                rows_text.push((
                    rname,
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

fn error_row(err: &ml_exp_client::Error) -> serde_json::Value {
    let document = ml_exp_client::error_document(err);
    let diagnostic = &document["error"];
    let mut row = serde_json::json!({"error": diagnostic["message"], "status": "ERROR"});
    if diagnostic.get("status").is_some() {
        for key in [
            "status",
            "submission_id",
            "project",
            "run_id",
            "code",
            "http_code",
            "http_status",
            "retry_after_seconds",
        ] {
            if let Some(value) = diagnostic.get(key) {
                row[key] = value.clone();
            }
        }
    }
    row
}

#[cfg(test)]
mod tests {
    use super::error_row;
    use ml_exp_client::Error;

    #[test]
    fn unknown_submission_keeps_http_diagnostics_without_inventing_an_id() {
        let failure = ml_exp_core::diagnostic::HttpFailure::from_response(
            503,
            Some("SERVICE_BUSY"),
            Some("17"),
            b"{}",
            "",
            0,
        );
        let err = Error::SubmissionOutcomeUnknown(Box::new(Error::Http(Box::new(failure))));
        let row = error_row(&err);
        assert_eq!(row["status"], "UNCONFIRMED");
        assert_eq!(row["error"], err.to_string());
        assert_eq!(row["code"], "SUBMISSION_OUTCOME_UNKNOWN");
        assert_eq!(row["http_code"], "SERVICE_BUSY");
        assert_eq!(row["http_status"], 503);
        assert_eq!(row["retry_after_seconds"], 17);
        assert!(row.get("submission_id").is_none());
    }
}
