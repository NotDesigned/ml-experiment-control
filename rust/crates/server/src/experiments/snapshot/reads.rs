//! Read bounded logs, metrics and evidence.
use super::*;

pub(super) fn missing_log(not_loaded: bool) -> LogTail {
    LogTail {
        source: None,
        lines: Vec::new(),
        head_lines: Vec::new(),
        available_lines: 0,
        truncated: false,
        offset_bytes: 0,
        sampled_bytes: 0,
        modified_at_unix: None,
        diagnostics: if not_loaded {
            vec![diagnostic("attempt", EvidenceProblem::NotLoaded, 1)]
        } else {
            Vec::new()
        },
    }
}

pub(in super::super) fn unloaded(attempt: &str) -> (LogTail, LogTail, MetricTail) {
    (
        missing_log(true),
        missing_log(true),
        MetricTail {
            source: None,
            records: Vec::new(),
            source_attempt_id: Some(attempt.into()),
            truncated: false,
            diagnostics: vec![diagnostic("attempt", EvidenceProblem::NotLoaded, 1)],
        },
    )
}

pub(super) fn log(directory: &Directory, stream: &str, prefix: &str) -> Result<LogTail, Error> {
    let filename = format!("{stream}.log");
    if !directory.entry_exists(OsStr::new(&filename))? {
        return Ok(missing_log(false));
    }
    let source = format!("{prefix}/{filename}");
    Ok(match tail_bytes(directory, &filename, true) {
        Err(code) => LogTail {
            source: Some(source.clone()),
            diagnostics: vec![diagnostic(&source, code, 1)],
            ..missing_log(false)
        },
        Ok(tail) => {
            let mut diagnostics = Vec::new();
            if tail.truncated {
                diagnostics.push(diagnostic(&source, EvidenceProblem::Truncated, 1));
            }
            if std::str::from_utf8(&tail.bytes).is_err() {
                diagnostics.push(diagnostic(&source, EvidenceProblem::InvalidUtf8, 1));
            }
            let text = String::from_utf8_lossy(&tail.bytes);
            let mut lines = text_lines(&text)
                .into_iter()
                .map(str::to_owned)
                .collect::<Vec<_>>();
            let available_lines = lines.len();
            let line_truncated = available_lines > MAX_TAIL_LINES;
            let head_lines = if tail.truncated {
                head_lines_from_file(directory, &filename)
            } else if line_truncated {
                lines.iter().take(500).cloned().collect()
            } else {
                Vec::new()
            };
            if line_truncated {
                lines.drain(..available_lines - MAX_TAIL_LINES);
            }
            LogTail {
                source: Some(source),
                lines,
                head_lines,
                available_lines,
                truncated: tail.truncated || line_truncated,
                offset_bytes: tail.offset,
                sampled_bytes: tail.sampled,
                modified_at_unix: tail.modified,
                diagnostics,
            }
        }
    })
}

pub(super) fn metrics(
    directory: &Directory,
    project: &str,
    run: &str,
    attempt: &str,
    prefix: &str,
) -> Result<MetricTail, Error> {
    for filename in ["train_metrics.jsonl", "metrics.jsonl"] {
        if !directory.entry_exists(OsStr::new(filename))? {
            continue;
        }
        let source = format!("{prefix}/{filename}");
        let mut result = MetricTail {
            source: Some(source.clone()),
            records: Vec::new(),
            source_attempt_id: Some(attempt.into()),
            truncated: false,
            diagnostics: Vec::new(),
        };
        let tail = match tail_bytes(directory, filename, false) {
            Ok(tail) => tail,
            Err(code) => {
                result.diagnostics.push(diagnostic(&source, code, 1));
                return Ok(result);
            }
        };
        result.truncated = tail.truncated;
        if tail.truncated {
            result
                .diagnostics
                .push(diagnostic(&source, EvidenceProblem::Truncated, 1));
        }
        let mut lines = tail.bytes.split(|b| *b == b'\n').collect::<Vec<_>>();
        if tail.bytes.ends_with(b"\n") {
            // split includes a terminal empty slice, not another
            // record. Do not charge it against the history budget.
            lines.pop();
        } else if !tail.bytes.is_empty() {
            lines.pop();
            result
                .diagnostics
                .push(diagnostic(&source, EvidenceProblem::PartialFinalLine, 1));
        }
        if lines.len() > MAX_TAIL_LINES {
            let drop = lines.len() - MAX_TAIL_LINES;
            lines.drain(..drop);
            result.truncated = true;
        }
        for line in lines
            .into_iter()
            .filter(|line| !line.iter().all(u8::is_ascii_whitespace))
        {
            let map = match ml_exp_core::json::mapping(line) {
                Ok(map) => map,
                Err(_) => {
                    result.diagnostics.push(diagnostic(
                        &source,
                        EvidenceProblem::MalformedRecord,
                        1,
                    ));
                    continue;
                }
            };
            if ml_exp_core::records::sdk_envelope(&map) {
                continue;
            }
            if identity_conflict(&map, project, run, Some(attempt)) {
                result
                    .diagnostics
                    .push(diagnostic(&source, EvidenceProblem::ForeignRecord, 1));
                continue;
            }
            result.records.push(Value::Object(map));
        }
        return Ok(result);
    }
    Ok(MetricTail {
        source: None,
        records: Vec::new(),
        source_attempt_id: Some(attempt.into()),
        truncated: false,
        diagnostics: Vec::new(),
    })
}

pub(in super::super) fn heavy(
    directory: &Directory,
    project: &str,
    run: &str,
    attempt: &str,
) -> Result<(LogTail, LogTail, MetricTail), Error> {
    let prefix = format!("attempts/{attempt}");
    Ok((
        log(directory, "stdout", &prefix)?,
        log(directory, "stderr", &prefix)?,
        metrics(directory, project, run, attempt, &prefix)?,
    ))
}
