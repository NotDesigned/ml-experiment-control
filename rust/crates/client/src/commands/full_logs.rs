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

fn archived_window(
    bytes: &[u8],
    window: Option<(usize, bool)>,
) -> (Vec<serde_json::Value>, usize, bool) {
    // Structured evidence may span physical lines across either window boundary.
    let (clean, stopped) =
        ml_exp_core::diagnostic::redact_archive_lines(&String::from_utf8_lossy(bytes));
    let count = clean.lines().count();
    let (limit, head) = window.unwrap_or((count, true));
    let skip = if head { 0 } else { count.saturating_sub(limit) };
    let lines = clean
        .lines()
        .skip(skip)
        .take(limit)
        .map(|line| serde_json::Value::String(line.to_owned()))
        .collect();
    (lines, count, stopped)
}

pub(crate) struct LogScan {
    pub(crate) window: Option<(usize, bool)>,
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
    merge_logs(
        target,
        stream,
        &scan,
        value,
        |p, r, attempt, names| {
            if saved.is_some() {
                return None;
            }
            let sub_id = scan.archive_submission(|| {
                let state_dir = submissions_directory(config);
                ml_exp_client::submit::result_submission(
                    client,
                    &state_dir,
                    Some(p),
                    None,
                    r,
                    Some(attempt),
                )
                .ok()?
                .submission_id
            })?;
            let read_logs = if scan.window.is_some() {
                artifacts::bounded_logs
            } else {
                artifacts::verified_logs
            };
            read_logs(client, &sub_id, names, health).ok()
        },
        || {
            read::observe(
                client,
                saved,
                target.selection(),
                read::View::Logs {
                    stream: stream.to_owned(),
                    lines: 500,
                    head: true,
                },
            )
            .ok()
        },
        || read::provider_diagnostics(client, saved, target.selection(), 10_000).ok(),
    );
}

fn merge_logs(
    target: &Target,
    stream: &str,
    scan: &LogScan,
    value: &mut serde_json::Value,
    read_archive: impl FnOnce(
        &str,
        &str,
        &str,
        &[&str],
    ) -> Option<std::collections::BTreeMap<String, Vec<u8>>>,
    read_head: impl FnOnce() -> Option<serde_json::Value>,
    refresh_provider: impl FnOnce() -> Option<serde_json::Value>,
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
    let bounded = scan.window.is_some();
    if (scan.full || (bounded && value["archive_ready"] == true))
        && value["archive_ready"] != false
        && !archived_done.iter().take(want_streams.len()).all(|v| *v)
        && !(bounded
            && want_streams.iter().enumerate().any(|(idx, (name, _))| {
                !archived_done[idx]
                    && value["streams"][*name]["archive_bytes"]
                        .as_u64()
                        .is_some_and(|size| size > artifacts::BOUNDED_LOG_BYTES)
            }))
    {
        let exact = |key: &str, requested: Option<&str>| {
            value[key]
                .as_str()
                .filter(|id| requested.is_none_or(|r| r == *id))
        };
        if let (Some(p), Some(r), Some(attempt)) = (
            exact("project", target.project.as_deref()),
            exact("run_id", target.run.as_deref()),
            exact("attempt_id", target.attempt.as_deref()),
        ) {
            let names: Vec<_> = want_streams
                .iter()
                .enumerate()
                .filter(|(i, _)| !archived_done[*i])
                .map(|(_, (_, file))| *file)
                .collect();
            if let Some(logs) = read_archive(p, r, attempt, &names) {
                for (idx, (sname, fname)) in want_streams.iter().enumerate() {
                    if let Some(bytes) = logs.get(*fname) {
                        let (all_lines, count, stopped) = archived_window(bytes, scan.window);
                        let truncated = stopped || all_lines.len() < count;
                        if let Some(stream_value) = value
                            .get_mut("streams")
                            .and_then(|s| s.get_mut(*sname))
                            .filter(|s| s.is_object())
                        {
                            *stream_value = serde_json::json!({
                                "source": "verified_result_archive",
                                "mode": "verified_result_archive",
                                "archive_bytes": bytes.len(),
                                "available_lines": count,
                                "truncated": truncated,
                            });
                            stream_value["lines"] = serde_json::Value::Array(all_lines);
                            // Never stitch an unredacted continuation onto a suppressed suffix.
                            archived_done[idx] = true;
                            if stopped {
                                value["possibly_incomplete"] = serde_json::json!(true);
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
    if value["archive_ready"].is_boolean() {
        value["possibly_incomplete"] = serde_json::json!(true);
    }
    // A bounded read must not refresh provider diagnostics or prepend a startup head.
    if bounded {
        return;
    }

    // 2. For active or unarchived Runs, stitch byte-0 startup head + optional provider pod logs + live tail.
    let head_doc = read_head();

    let need_provider = scan.allows_provider_refresh()
        && want_streams.iter().enumerate().any(|(idx, (sname, _))| {
            !archived_done[idx]
                && (value["streams"][*sname]["truncated"] == true
                    || value["streams"][*sname]["lines"]
                        .as_array()
                        .is_none_or(Vec::is_empty))
        });
    let pod_lines: Vec<String> = if need_provider {
        refresh_provider()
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
        let rows = |doc: &serde_json::Value| {
            doc["streams"][*sname]["lines"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect::<Vec<_>>()
        };
        let tail_vec = rows(value);
        let head_vec = head_doc.as_ref().map(rows).unwrap_or_default();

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
                let count = merged.len() as u64;
                let previous = st_obj
                    .get("available_lines")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                st_obj.insert("lines".into(), merged.into());
                st_obj.insert("available_lines".into(), previous.max(count).into());
            }
        }
    }
}

#[cfg(test)]
mod submission_log_tests {
    use super::{LogScan, Target, archived_window, merge_logs};
    use serde_json::{Value, json};

    fn snapshot() -> (Target, Value) {
        let target = Target {
            project: Some("demo".into()),
            run: Some("sample".into()),
            attempt: Some("attempt-001".into()),
            state: None,
        };
        let value = json!({
            "project":"demo", "run_id":"sample", "attempt_id":"attempt-001",
            "archive_ready":true, "streams":{"stdout":{
                "mode":"local_file", "source":"old-snapshot",
                "offset_bytes":17, "sampled_bytes":4, "file_modified_at_unix":123,
                "lines":["old"], "available_lines":1, "truncated":true,
                "archive_bytes":12, "diagnostics":["snapshot only"]
            }}
        });
        (target, value)
    }

    fn archived_stdout(window: Option<(usize, bool)>, bytes: &[u8]) -> Value {
        let (target, mut value) = snapshot();
        let scan = LogScan {
            window,
            full: window.is_none(),
            verified_submission: None,
        };
        merge_logs(
            &target,
            "stdout",
            &scan,
            &mut value,
            |project, run, attempt, names| {
                assert_eq!((project, run, attempt), ("demo", "sample", "attempt-001"));
                assert_eq!(names, &["stdout.log"]);
                Some([("stdout.log".to_owned(), bytes.to_vec())].into())
            },
            || panic!("unexpected head"),
            || panic!("unexpected provider refresh"),
        );
        value
    }

    #[test]
    fn stopped_redaction_marks_even_a_short_archive_incomplete() {
        let log = b"first\nEXPERIMENT_EVIDENCE_JSON={bad\nsynthetic-hidden\nnormal tail\n";
        for window in [None, Some((80, false)), Some((1, true))] {
            let value = archived_stdout(window, log);
            let stream = &value["streams"]["stdout"];
            assert_eq!(value["possibly_incomplete"], true);
            assert_eq!(stream["truncated"], true);
            assert_eq!(stream["available_lines"], 2);
            assert_eq!(stream["lines"][0], "first");
            assert!(!value.to_string().contains("synthetic-hidden"));
            assert!(!value.to_string().contains("normal tail"));
        }
    }

    #[test]
    fn verified_archive_replaces_the_entire_snapshot_stream() {
        for window in [None, Some((1, false))] {
            let value = archived_stdout(window, b"first\nfinal\n");
            let lines = if window.is_some() {
                vec!["final"]
            } else {
                vec!["first", "final"]
            };
            assert_eq!(
                value,
                json!({
                    "project":"demo", "run_id":"sample", "attempt_id":"attempt-001",
                    "archive_ready":true, "streams":{"stdout":{
                        "mode":"verified_result_archive", "source":"verified_result_archive",
                        "archive_bytes":12, "lines":lines, "available_lines":2,
                        "truncated":window.is_some()
                    }}
                })
            );
        }
    }

    #[test]
    fn ordinary_reads_keep_incomplete_snapshots_without_provider_posts() {
        for (ready, size, reads) in [
            (false, 12, 0),
            (true, super::artifacts::BOUNDED_LOG_BYTES + 1, 0),
            (true, 12, 1),
        ] {
            let (target, mut value) = snapshot();
            value["archive_ready"] = json!(ready);
            value["streams"]["stdout"]["archive_bytes"] = json!(size);
            let mut expected = value.clone();
            expected["possibly_incomplete"] = json!(true);
            let mut archive_reads = 0;
            let mut refresh_posts = 0;
            let scan = LogScan {
                window: Some((80, false)),
                full: false,
                verified_submission: None,
            };
            merge_logs(
                &target,
                "stdout",
                &scan,
                &mut value,
                |_, _, _, _| {
                    archive_reads += 1;
                    // The receipt may exceed the archive limit even for a small stream.
                    Some(Default::default())
                },
                || panic!("ordinary reads must not stitch a head"),
                || {
                    refresh_posts += 1;
                    None
                },
            );
            assert_eq!((archive_reads, refresh_posts), (reads, 0));
            assert_eq!(value, expected);
        }
    }

    #[test]
    fn redact_complete_evidence_before_selecting_archive_lines() {
        let log = b"first\nEXPERIMENT_EVIDENCE_JSON={\"submission_token\":\n\"synthetic-hidden\",\"loss\":3}\nlast\n";
        for window in [None, Some((2, true)), Some((2, false))] {
            let (lines, count, stopped) = archived_window(log, window);
            assert!(!stopped);
            assert_eq!(count, 3);
            let output = serde_json::Value::Array(lines).to_string();
            assert!(!output.contains("synthetic-hidden"));
            assert!(output.contains("<redacted>") && output.contains("loss"));
            assert_eq!(output.contains("first"), window != Some((2, false)));
            assert_eq!(output.contains("last"), window != Some((2, true)));
        }
    }

    #[test]
    fn bounded_archive_tail_includes_the_final_lines() {
        let log = (1..=570)
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        let (lines, count, stopped) = archived_window(log.as_bytes(), Some((80, false)));
        assert!(!stopped);
        assert_eq!((count, lines.len()), (570, 80));
        assert_eq!(lines[0], "491");
        assert_eq!(lines[79], "570");
    }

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
            window: None,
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
            window: None,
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
