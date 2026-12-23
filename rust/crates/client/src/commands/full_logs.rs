//! Join log tails with the archived log.
use super::*;

pub(crate) fn stitch_log_segments(acc: &mut Vec<String>, next: Vec<String>) {
    if next.is_empty() {
        return;
    }
    if acc.is_empty() {
        *acc = next;
        return;
    }
    if next.starts_with(acc.as_slice())
        || (acc.len() >= 3
            && acc.len() <= next.len()
            && next.windows(acc.len()).any(|w| w == acc.as_slice()))
    {
        *acc = next;
        return;
    }
    let max_k = acc.len().min(next.len()).min(500);
    let mut overlap = 0usize;
    for k in (1..=max_k).rev() {
        if acc[acc.len() - k..] == next[..k] {
            overlap = k;
            break;
        }
    }
    acc.extend_from_slice(&next[overlap..]);
}

pub(crate) struct LogScan {
    pub(crate) full: bool,
    pub(crate) verified_submission: Option<String>,
}

impl LogScan {
    pub(crate) fn archive_submission(
        &self,
        lookup: impl FnOnce() -> Option<String>,
    ) -> Option<String> {
        self.verified_submission.clone().or_else(lookup)
    }

    pub(crate) fn allows_provider_refresh(&self) -> bool {
        self.full && self.verified_submission.is_none()
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn enrich_full_logs(
    client: &Client,
    health: &serde_json::Value,
    config: &std::path::Path,
    saved: Option<&serde_json::Value>,
    target: &Target,
    stream: &str,
    scan: LogScan,
    value: &mut serde_json::Value,
) {
    let want_streams: &[(&str, &str)] = match stream {
        "stdout" => &[("stdout", "stdout.log")],
        "stderr" => &[("stderr", "stderr.log")],
        _ => &[("stdout", "stdout.log"), ("stderr", "stderr.log")],
    };
    let mut archived_done = [false; 2];

    // A local tail can start at byte zero and still omit lines or lag the final archive.
    for (idx, (name, _)) in want_streams.iter().enumerate() {
        let st = &value["streams"][*name];
        archived_done[idx] = st["mode"] == "local_file"
            && st["truncated"] == false
            && st["offset_bytes"] == 0
            && st["lines"]
                .as_array()
                .is_some_and(|ls| st["available_lines"] == ls.len())
            && st["sampled_bytes"]
                .as_u64()
                .is_some_and(|bytes| st["archive_bytes"] == bytes);
    }
    if scan.full
        && saved.is_none()
        && value["archive_ready"] != false
        && !archived_done.iter().take(want_streams.len()).all(|v| *v)
    {
        let proj = value["project"].as_str().or(target.project.as_deref());
        let run_id = value["run_id"].as_str().or(target.run.as_deref());
        if let (Some(p), Some(r)) = (proj, run_id) {
            let archive = scan.archive_submission(|| {
                let state_dir = submissions_directory(config);
                let attempt = value["attempt_id"].as_str().or(target.attempt.as_deref());
                ml_exp_client::submit::result_submission(
                    client,
                    &state_dir,
                    Some(p),
                    None,
                    r,
                    attempt,
                )
                .ok()?
                .submission_id
            });
            if let Some(sub_id) = archive {
                let names: Vec<_> = want_streams
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !archived_done[*i])
                    .map(|(_, (_, file))| *file)
                    .collect();
                if let Ok(logs) = artifacts::verified_logs(client, &sub_id, &names, health) {
                    for (idx, (sname, fname)) in want_streams.iter().enumerate() {
                        if let Some(bytes) = logs.get(*fname) {
                            let text = String::from_utf8_lossy(bytes);
                            let all_lines: Vec<serde_json::Value> = text
                                .lines()
                                .map(|l| {
                                    serde_json::Value::String(l.trim_end_matches('\r').to_owned())
                                })
                                .collect();
                            let count = all_lines.len();
                            if let Some(st_obj) = value
                                .get_mut("streams")
                                .and_then(|s| s.get_mut(*sname))
                                .and_then(|s| s.as_object_mut())
                            {
                                st_obj.insert("lines".into(), serde_json::Value::Array(all_lines));
                                st_obj.insert("available_lines".into(), serde_json::json!(count));
                                st_obj.insert("truncated".into(), serde_json::json!(false));
                                st_obj.insert(
                                    "mode".into(),
                                    serde_json::json!("verified_result_archive"),
                                );
                                archived_done[idx] = true;
                            }
                        }
                    }
                }
            }
        }
    }

    if archived_done.iter().take(want_streams.len()).all(|&d| d) {
        return;
    }

    // 2. For active or unarchived Runs, stitch byte-0 startup head + optional provider pod logs + live tail.
    let head_doc = read::observe(
        client,
        saved,
        target.selection(),
        read::View::Logs {
            stream: stream.to_owned(),
            lines: 500,
            head: true,
        },
    )
    .ok();

    let need_provider = scan.allows_provider_refresh()
        && want_streams.iter().enumerate().any(|(idx, (sname, _))| {
            !archived_done[idx]
                && (value["streams"][*sname]["truncated"] == true
                    || value["streams"][*sname]["lines"]
                        .as_array()
                        .is_none_or(Vec::is_empty))
        });
    let pod_lines: Vec<String> = if need_provider {
        read::provider_diagnostics(client, saved, target.selection(), 10_000)
            .ok()
            .and_then(|diag| {
                diag["provider"]["pods"]
                    .as_array()
                    .and_then(|pods| pods.first())
                    .and_then(|pod| pod["logs"].as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(str::to_owned))
                            .collect::<Vec<_>>()
                    })
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    for (idx, (sname, _)) in want_streams.iter().enumerate() {
        if archived_done[idx] {
            continue;
        }
        let tail_vec: Vec<String> = value["streams"][*sname]["lines"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let head_vec: Vec<String> = head_doc
            .as_ref()
            .and_then(|h| h["streams"][*sname]["lines"].as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();

        let mut merged = Vec::new();
        stitch_log_segments(&mut merged, head_vec);
        if *sname == "stdout" && !pod_lines.is_empty() {
            stitch_log_segments(&mut merged, pod_lines.clone());
        }
        stitch_log_segments(&mut merged, tail_vec);

        if !merged.is_empty() {
            if let Some(st_obj) = value
                .get_mut("streams")
                .and_then(|s| s.get_mut(*sname))
                .and_then(|s| s.as_object_mut())
            {
                let count = merged.len();
                let json_lines: Vec<serde_json::Value> =
                    merged.into_iter().map(serde_json::Value::String).collect();
                st_obj.insert("lines".into(), serde_json::Value::Array(json_lines));
                let prev_avail = st_obj
                    .get("available_lines")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                st_obj.insert(
                    "available_lines".into(),
                    serde_json::json!(prev_avail.max(count)),
                );
            }
        }
    }
}

#[cfg(test)]
mod submission_log_tests {
    use super::LogScan;

    #[test]
    fn full_logs_skip_attempt_lookup_for_a_verified_submission() {
        let rows = ["action-aaaaaaaaaaaaaaaa", "action-bbbbbbbbbbbbbbbb"].map(|id| {
            serde_json::json!({
                "project": "demo", "run_id": "continue-synthetic",
                "attempt_id": "attempt-002", "submission_id": id
            })
        });
        let selected = &rows[1];
        let scan = LogScan {
            full: true,
            verified_submission: selected["submission_id"].as_str().map(str::to_owned),
        };
        let mut looked_up = false;
        let archive = scan.archive_submission(|| {
            looked_up = true;
            rows.iter().find(|row| {
                ["project", "run_id", "attempt_id"]
                    .iter()
                    .all(|&key| row[key] == selected[key])
            })?["submission_id"]
                .as_str()
                .map(str::to_owned)
        });
        assert_eq!(archive.as_deref(), Some("action-bbbbbbbbbbbbbbbb"));
        assert!(!looked_up);
    }

    #[test]
    fn missing_submission_logs_never_authorize_provider_refresh() {
        let mut scan = LogScan {
            full: true,
            verified_submission: Some("action-bbbbbbbbbbbbbbbb".into()),
        };
        assert!(!scan.allows_provider_refresh());
        scan.verified_submission = None;
        assert!(scan.allows_provider_refresh());
        scan.full = false;
        assert!(!scan.allows_provider_refresh());
    }
}
