//! Hints for an empty log and the plain log summary.
use super::*;

/// Diagnostic line shown by `ml-exp logs` when human text output would otherwise be blank.
pub fn empty_logs_hint(value: &Value, stream: &str, grep: Option<&str>) -> String {
    if value["availability"] == "NO_ATTEMPT"
        && matches!(value["state"].as_str(), Some("FAILED" | "CANCELLED"))
    {
        return format!(
            "{} before submission: {}. No training logs available.",
            show(&value["state"]),
            truncate_cell(value["reason"].as_str().unwrap_or("preparation ended"), 240)
        );
    }
    if value["availability"] == "NO_ATTEMPT" && value["state"] == "NOT_SUBMITTED" {
        return "NOT_SUBMITTED: no training Attempt yet; training logs are unavailable.".into();
    }
    if value["availability"] == "NO_ATTEMPT" && value["state"] == "AWAITING_SUBMISSION" {
        return "AWAITING_SUBMISSION: runtime ready, no scheduler submission or training logs yet."
            .into();
    }
    if value["availability"] == "NO_ATTEMPT" && value["state"] == "PREPARING_IMAGE" {
        return "PREPARING_IMAGE: no training Attempt yet; training logs are unavailable.".into();
    }
    if let Some(pat) = grep {
        return format!("(no log lines matched --grep {pat:?})");
    }
    let streams = if value["streams"].is_object() {
        &value["streams"]
    } else {
        &value["data"]["streams"]
    };
    let out_avail = streams["stdout"]["available_lines"].as_u64().unwrap_or(0);
    let err_avail = streams["stderr"]["available_lines"].as_u64().unwrap_or(0);
    let mode = streams["stdout"]["mode"]
        .as_str()
        .or_else(|| streams["stderr"]["mode"].as_str())
        .unwrap_or("unknown");
    if stream == "stdout" && err_avail > 0 {
        return format!(
            "(no stdout lines yet; stderr has {err_avail} line(s) — omit --no-stderr or pass --stream stderr)"
        );
    }
    if stream == "stderr" && out_avail > 0 {
        return format!(
            "(no stderr lines yet; stdout has {out_avail} line(s) — pass --stream stdout)"
        );
    }
    let launch_err = if value["launch_error"].is_object() {
        &value["launch_error"]
    } else {
        &value["data"]["launch_error"]
    };
    let launch_cmd = value["launch_command"]
        .as_str()
        .or_else(|| value["data"]["launch_command"].as_str());
    if let Some(msg) = format_launch_error(launch_err, launch_cmd) {
        return format!("(no stdout/stderr captured — process failed before starting — {msg})");
    }
    format!("(no log output yet; mode={mode}, stdout={out_avail} lines, stderr={err_avail} lines)")
}

/// Fixed ~12-line (<200 tokens) digest of a Run's logs and structured metrics.
pub fn logs_summary(run_id: &str, logs_val: &Value, metrics_val: Option<&Value>) -> String {
    logs_summary_structured(run_id, None, logs_val, metrics_val, &[])["summary"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}
