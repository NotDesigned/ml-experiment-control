//! `ml-exp run purge-state`: remove one ended Attempt's `state/` on backend storage
//! now, under the conditions of the automatic purge. One POST and no automatic retry;
//! repeating it observes the same purge job, so a lost response is safe to repeat.
//! A blocked purge changes nothing and the answer says what blocks it.
use crate::{Client, Error, observation};
use serde_json::{Value, json};

pub fn purge(
    client: &Client,
    project: &str,
    run: &str,
    attempt: Option<&str>,
    confirmation: &str,
) -> Result<Value, Error> {
    let project_segment = observation::segment(project)?;
    let run_segment = observation::segment(run)?;
    let attempt = match attempt {
        Some(attempt) => attempt.to_owned(),
        None => {
            client.get(&format!("/api/runs/{project_segment}/{run_segment}"))?["current_attempt_id"]
                .as_str()
                .ok_or(Error::Observation("this Run has no current Attempt"))?
                .to_owned()
        }
    };
    let expected = format!("PURGE {project}/{run}/{attempt}");
    let unfinished = format!("PURGE UNFINISHED {project}/{run}/{attempt}");
    let discard = format!("PURGE DISCARD {project}/{run}/{attempt}");
    if confirmation != expected && confirmation != unfinished && confirmation != discard {
        return Err(Error::Submit(format!(
            "confirm with --confirmation '{expected}'; nothing was sent. For an Attempt whose \
             worker never reported its end, '{unfinished}' accepts a synced unfinished Attempt, \
             and '{discard}' force-discards unsynced state/ of an ended Attempt"
        )));
    }
    client.post(
        &format!(
            "/api/runs/{project_segment}/{run_segment}/attempts/{}/purge-state",
            observation::segment(&attempt)?
        ),
        &json!({"confirmation": confirmation}),
    )
}

pub fn purge_auto(
    client: &Client,
    project: &str,
    run: &str,
    attempt: Option<&str>,
    unfinished: bool,
    force: bool,
) -> Result<Value, Error> {
    let project_segment = observation::segment(project)?;
    let run_segment = observation::segment(run)?;
    let attempt = match attempt {
        Some(attempt) => attempt.to_owned(),
        None => {
            client.get(&format!("/api/runs/{project_segment}/{run_segment}"))?["current_attempt_id"]
                .as_str()
                .ok_or(Error::Observation("this Run has no current Attempt"))?
                .to_owned()
        }
    };
    let confirmation = if force {
        format!("PURGE DISCARD {project}/{run}/{attempt}")
    } else if unfinished {
        format!("PURGE UNFINISHED {project}/{run}/{attempt}")
    } else {
        format!("PURGE {project}/{run}/{attempt}")
    };
    purge(client, project, run, Some(&attempt), &confirmation)
}

pub fn set_keep_state(
    client: &Client,
    project: &str,
    run: &str,
    attempt: Option<&str>,
    keep_state: bool,
) -> Result<Value, Error> {
    let project_segment = observation::segment(project)?;
    let run_segment = observation::segment(run)?;
    let attempt = match attempt {
        Some(attempt) => attempt.to_owned(),
        None => {
            client.get(&format!("/api/runs/{project_segment}/{run_segment}"))?["current_attempt_id"]
                .as_str()
                .ok_or(Error::Observation("this Run has no current Attempt"))?
                .to_owned()
        }
    };
    client.post(
        &format!(
            "/api/runs/{project_segment}/{run_segment}/attempts/{}/keep-state",
            observation::segment(&attempt)?
        ),
        &json!({"keep_state": keep_state}),
    )
}

pub fn set_keep_state_for_submission(
    client: &Client,
    submission: &str,
    keep_state: bool,
) -> Result<Value, Error> {
    let sub = client.get(&format!(
        "/api/submissions/{}",
        observation::segment(submission)?
    ))?;
    let project = sub["project"]
        .as_str()
        .ok_or(Error::Observation("submission has no project"))?;
    let run = sub["run_id"]
        .as_str()
        .ok_or(Error::Observation("submission has no run_id"))?;
    let attempt = sub["attempt_id"]
        .as_str()
        .ok_or(Error::Observation("submission has no attempt_id"))?;
    client.post(
        &format!(
            "/api/runs/{}/{}/attempts/{}/keep-state",
            observation::segment(project)?,
            observation::segment(run)?,
            observation::segment(attempt)?
        ),
        &json!({"keep_state": keep_state}),
    )
}

pub fn storage(client: &Client, project: Option<&str>, live_only: bool) -> Result<Value, Error> {
    let mut qs = Vec::new();
    if let Some(p) = project {
        qs.push(format!("project={}", observation::segment(p)?));
    }
    if live_only {
        qs.push("live=true".into());
    }
    let path = if qs.is_empty() {
        "/api/storage".to_owned()
    } else {
        format!("/api/storage?{}", qs.join("&"))
    };
    client.get(&path)
}

fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

pub fn render_storage(doc: &Value, show_all: bool) -> String {
    let mut lines = Vec::new();
    let projects = doc["projects"].as_array().cloned().unwrap_or_default();
    let incomplete = doc["incomplete"] == true;
    if incomplete {
        lines.push("Incomplete inventory: some Slurm records could not be read.".into());
    }
    if projects.is_empty() {
        if !incomplete {
            lines.push("No Attempts recorded.".into());
        }
    } else {
        lines.push(format!(
            "{:<30} {:>6} {:>6} {:>8} {:>7} {:>6} {:>12}",
            "PROJECT", "ACTIVE", "LIVE", "PENDING", "PURGED", "PINNED", "KNOWN_SIZE"
        ));
        for p in &projects {
            let proj = p["project"].as_str().unwrap_or("-");
            let active = p["active"].as_u64().unwrap_or(0);
            let live = p["live"].as_u64().unwrap_or(0);
            let pending = p["purge_pending"].as_u64().unwrap_or(0);
            let purged = p["purged"].as_u64().unwrap_or(0);
            let pinned = p["pinned"].as_u64().unwrap_or(0);
            let known = p["known_state_bytes"].as_u64().unwrap_or(0);
            let size_col = if known > 0 {
                format_bytes(known)
            } else {
                "-".into()
            };
            lines.push(format!(
                "{:<30} {:>6} {:>6} {:>8} {:>7} {:>6} {:>12}",
                proj, active, live, pending, purged, pinned, size_col
            ));
        }
    }

    let attempts = doc["attempts"].as_array().cloned().unwrap_or_default();
    if !attempts.is_empty() {
        lines.push(String::new());
        lines.push(format!(
            "Attempts ({}):",
            if show_all {
                "all"
            } else {
                "unpurged only; pass --all to include PURGED"
            }
        ));
        lines.push(format!(
            "{:<22} {:<38} {:<11} {:<18} {:<14} {:>10} {:>14} {:<16} {}",
            "PROJECT",
            "RUN",
            "ATTEMPT",
            "EXECUTOR",
            "STORAGE",
            "SIZE",
            "VERIFIED_OSS",
            "PIN/DEP",
            "CKPT_GLOB"
        ));
        for a in &attempts {
            let proj = a["project"].as_str().unwrap_or("-");
            let run = a["run_id"].as_str().unwrap_or("-");
            let att = a["attempt_id"].as_str().unwrap_or("-");
            let st = a["state_storage"].as_str().unwrap_or("-");
            let deps: Vec<&str> = a["active_dependents"]
                .as_array()
                .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
                .unwrap_or_default();
            let st_label = if st == "PURGE_PENDING" {
                a["purge_attempts"]
                    .as_u64()
                    .map(|tries| format!("PENDING(#{tries})"))
                    .unwrap_or_else(|| "PENDING".into())
            } else if st == "LIVE"
                && !a["purge_waiting_since"].is_null()
                && a["keep_state"].as_bool() != Some(true)
                && deps.is_empty()
            {
                "LIVE(wait)".into()
            } else {
                st.to_owned()
            };
            let size = a["state_bytes"]
                .as_u64()
                .map(format_bytes)
                .unwrap_or_else(|| "-".into());
            let pin = if !deps.is_empty() {
                format!("dep:{}", deps.len())
            } else if a["keep_state"].as_bool() == Some(true) {
                "keep_state".into()
            } else {
                "-".into()
            };
            let glob = a["checkpoint_glob"].as_str().unwrap_or("-");
            let archive = a["verified_archive_bytes"]
                .as_u64()
                .map(format_bytes)
                .unwrap_or_else(|| "unknown".into());
            lines.push(format!(
                "{:<22} {:<38} {:<11} {:<18} {:<14} {:>10} {:>14} {:<16} {}",
                proj,
                run,
                att,
                a["executor"].as_str().unwrap_or("-"),
                st_label,
                size,
                archive,
                pin,
                glob
            ));
        }
    }

    if let Some(arch) = doc.get("archive") {
        let auto = arch["automatic_purge"].as_bool().unwrap_or(false);
        let delay_h = arch["purge_delay_seconds"].as_u64().unwrap_or(0) / 3600;
        let enforced = arch["policy"]["enforce"].as_bool().unwrap_or(false);
        lines.push(String::new());
        lines.push(format!(
            "Cloud policy: automatic_purge={auto} (delay={delay_h}h), enforce_checkpoint_management={enforced}"
        ));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_shows_the_executor_and_does_not_invent_slurm_job_counts() {
        let text = render_storage(
            &json!({"incomplete":true,"attempts":[
                {"executor":"slurm-test","state_storage":"PURGE_PENDING"}
            ]}),
            true,
        );
        assert!(text.contains("Incomplete inventory"));
        assert!(text.contains("slurm-test"));
        assert!(!text.contains("PENDING(#0)"));
    }

    #[test]
    fn usage_distinguishes_verified_copies_from_workspace_and_missing_evidence() {
        let output = render_storage(
            &json!({"attempts":[
                {"run_id":"sample","state_bytes":13,"verified_archive_bytes":2048},
                {"run_id":"empty","verified_archive_bytes":0},
                {"run_id":"legacy"}
            ]}),
            false,
        );
        assert!(output.contains("VERIFIED_OSS"));
        assert!(output.lines().any(|line| line.contains("sample")
            && line.contains("13 B")
            && line.contains("2.0 KiB")));
        assert!(
            output
                .lines()
                .any(|line| line.contains("empty") && line.contains("0 B"))
        );
        assert!(
            output
                .lines()
                .any(|line| line.contains("legacy") && line.contains("unknown"))
        );
    }
}
