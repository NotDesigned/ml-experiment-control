//! Multi-run condition waiting (`ml-exp wait <RUN>... --until running|terminal|step>=N`).
//! Pure read-only polling using `status::observe` and `read::observe`; never mutates or retries.
use crate::{Client, Error, observation::Selection, presentation, read, status, submissions};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitUntil {
    Running,
    Terminal,
    Succeeded,
    StepAtLeast(i64),
}

impl WaitUntil {
    pub fn parse(raw: &str) -> Result<Self, Error> {
        let s = raw.trim().to_ascii_lowercase();
        match s.as_str() {
            "running" => Ok(Self::Running),
            "terminal" | "done" | "finished" => Ok(Self::Terminal),
            "succeeded" | "success" | "ok" => Ok(Self::Succeeded),
            _ => {
                if let Some(rest) = s
                    .strip_prefix("step>=")
                    .or_else(|| s.strip_prefix("step:"))
                    .or_else(|| s.strip_prefix("step="))
                {
                    let n: i64 = rest.trim().parse().map_err(|_| {
                        Error::Submit(format!(
                            "invalid --until '{raw}': expected running, terminal, succeeded, or step>=N"
                        ))
                    })?;
                    if n < 0 {
                        return Err(Error::Submit(format!(
                            "invalid --until '{raw}': step must be >= 0"
                        )));
                    }
                    Ok(Self::StepAtLeast(n))
                } else {
                    Err(Error::Submit(format!(
                        "invalid --until '{raw}': expected running, terminal, succeeded, or step>=N"
                    )))
                }
            }
        }
    }

    pub fn label(self) -> String {
        match self {
            Self::Running => "running".into(),
            Self::Terminal => "terminal".into(),
            Self::Succeeded => "succeeded".into(),
            Self::StepAtLeast(n) => format!("step>={n}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaitTarget {
    pub project: String,
    pub run_id: String,
    pub attempt: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunOutcome {
    Pending,
    Satisfied,
    FailedEarly,
}

fn scheduler_state(val: &Value) -> &str {
    val["scheduler"]["state"]
        .as_str()
        .or_else(|| val["status"].as_str())
        .unwrap_or("UNKNOWN")
}

fn current_step(val: &Value) -> Option<i64> {
    let step = val
        .pointer("/model/step")
        .or_else(|| val.pointer("/model/detail/step"))?;
    step.as_i64()
        .or_else(|| step.as_u64().and_then(|u| i64::try_from(u).ok()))
        .or_else(|| step.as_f64().map(|f| f.floor() as i64))
}

fn is_terminal(state: &str) -> bool {
    matches!(
        state,
        "SUCCEEDED" | "FAILED" | "CANCELLED" | "PREEMPTED" | "TIMEOUT"
    )
}

fn is_failure(state: &str) -> bool {
    matches!(state, "FAILED" | "CANCELLED" | "PREEMPTED" | "TIMEOUT")
}

pub fn evaluate_run(val: &Value, until: WaitUntil) -> RunOutcome {
    let state = scheduler_state(val);
    match until {
        WaitUntil::Running => {
            if state == "RUNNING" || state == "SUCCEEDED" {
                RunOutcome::Satisfied
            } else if is_failure(state) {
                RunOutcome::FailedEarly
            } else {
                RunOutcome::Pending
            }
        }
        WaitUntil::Terminal => {
            if is_terminal(state) {
                if state == "FAILED" {
                    RunOutcome::FailedEarly
                } else {
                    RunOutcome::Satisfied
                }
            } else {
                RunOutcome::Pending
            }
        }
        WaitUntil::Succeeded => {
            if state == "SUCCEEDED" {
                RunOutcome::Satisfied
            } else if is_failure(state) {
                RunOutcome::FailedEarly
            } else {
                RunOutcome::Pending
            }
        }
        WaitUntil::StepAtLeast(target) => {
            if current_step(val).is_some_and(|s| s >= target) || state == "SUCCEEDED" {
                RunOutcome::Satisfied
            } else if is_failure(state) {
                RunOutcome::FailedEarly
            } else {
                RunOutcome::Pending
            }
        }
    }
}

pub struct Options {
    pub until: WaitUntil,
    pub any: bool,
    pub timeout: Duration,
    pub interval: Duration,
    pub tail_lines: i64,
}

#[derive(Debug)]
pub struct WaitResult {
    pub value: Value,
    pub exit_ok: bool,
}

pub fn run(
    client: &Client,
    health: &Value,
    targets: &[WaitTarget],
    options: &Options,
    mut on_event: impl FnMut(&str),
) -> Result<WaitResult, Error> {
    if targets.is_empty() {
        return Err(Error::Submit(
            "specify at least one Run: `ml-exp wait <RUN>...`".into(),
        ));
    }
    let started = Instant::now();
    let interval = options.interval.max(Duration::from_secs(2));
    let mut last_line: Vec<String> = vec![String::new(); targets.len()];
    let mut latest_status: Vec<Value> = vec![Value::Null; targets.len()];
    let mut outcomes: Vec<RunOutcome> = vec![RunOutcome::Pending; targets.len()];

    let can_refresh = health
        .get("capabilities")
        .and_then(Value::as_array)
        .is_some_and(|caps| caps.iter().any(|v| v == "native-scheduler-observation.v1"));
    let mut submission_ids: Vec<Option<Option<String>>> = vec![None; targets.len()];
    let mut poll_round: u64 = 0;

    let mut refresh_target = |idx: usize, target: &WaitTarget| -> bool {
        if !can_refresh {
            return false;
        }
        let sub_id = match &submission_ids[idx] {
            Some(cached) => cached.clone(),
            None => {
                let path = format!("/api/runs/{}/{}/submission", target.project, target.run_id);
                let found = client
                    .get(&path)
                    .ok()
                    .and_then(|v| v["submission_id"].as_str().map(str::to_owned));
                submission_ids[idx] = Some(found.clone());
                found
            }
        };
        let Some(id) = sub_id else {
            return false;
        };
        let Ok(plan) = submissions::plan(submissions::Command::Refresh { submission: &id }) else {
            return false;
        };
        submissions::execute(client, &plan, health).is_ok()
    };

    loop {
        for (idx, target) in targets.iter().enumerate() {
            if outcomes[idx] != RunOutcome::Pending {
                continue;
            }
            if poll_round > 0 {
                let _ = refresh_target(idx, target);
            }
            let sel = Selection {
                project: Some(target.project.as_str()),
                run: Some(target.run_id.as_str()),
                attempt: target.attempt.as_deref(),
            };
            let mut val = status::observe(client, health, None, sel, false)?;
            // If cached status is UNKNOWN on the first poll (e.g. immediately
            // after cancel while the backend was still Stopping), trigger one
            // read-only scheduler refresh and re-read before printing/waiting.
            if poll_round == 0 && scheduler_state(&val) == "UNKNOWN" && refresh_target(idx, target)
            {
                let sel_again = Selection {
                    project: Some(target.project.as_str()),
                    run: Some(target.run_id.as_str()),
                    attempt: target.attempt.as_deref(),
                };
                if let Ok(refreshed) = status::observe(client, health, None, sel_again, false) {
                    val = refreshed;
                }
            }
            let state = scheduler_state(&val);
            let step_str = current_step(&val)
                .map(|s| format!(" step={s}"))
                .unwrap_or_default();
            let summary_line = format!("[wait] {} -> {state}{step_str}", target.run_id);
            if summary_line != last_line[idx] {
                on_event(&summary_line);
                last_line[idx] = summary_line;
            }
            outcomes[idx] = evaluate_run(&val, options.until);
            latest_status[idx] = val;
        }
        poll_round = poll_round.saturating_add(1);

        let satisfied_count = outcomes
            .iter()
            .filter(|&&o| o == RunOutcome::Satisfied)
            .count();
        let failed_indices: Vec<usize> = outcomes
            .iter()
            .enumerate()
            .filter_map(|(i, &o)| (o == RunOutcome::FailedEarly).then_some(i))
            .collect();
        let all_done = outcomes.iter().all(|&o| o != RunOutcome::Pending);

        let done_ok = if options.any {
            satisfied_count > 0
        } else {
            satisfied_count == targets.len()
        };
        let done_fail = if options.any {
            !done_ok && all_done && !failed_indices.is_empty()
        } else {
            !failed_indices.is_empty()
        };

        if done_ok
            || done_fail
            || (options.timeout > Duration::ZERO && started.elapsed() >= options.timeout)
        {
            let mut rows = Vec::with_capacity(targets.len());
            for (idx, target) in targets.iter().enumerate() {
                let st = &latest_status[idx];
                let state = scheduler_state(st);
                let mut row = json!({
                    "project": target.project,
                    "run_id": target.run_id,
                    "attempt_id": st["attempt_id"],
                    "state": state,
                    "step": current_step(st),
                    "outcome": match outcomes[idx] {
                        RunOutcome::Satisfied => "SATISFIED",
                        RunOutcome::FailedEarly => "FAILED",
                        RunOutcome::Pending => "TIMEOUT",
                    },
                });
                if outcomes[idx] == RunOutcome::FailedEarly && options.tail_lines > 0 {
                    let sel = Selection {
                        project: Some(target.project.as_str()),
                        run: Some(target.run_id.as_str()),
                        attempt: target.attempt.as_deref(),
                    };
                    if let Ok(logs) = read::observe(
                        client,
                        None,
                        sel,
                        read::View::Logs {
                            stream: "both".into(),
                            lines: options.tail_lines,
                            head: false,
                        },
                    ) {
                        let rendered = presentation::logs(&logs, "both");
                        if !rendered.trim().is_empty() {
                            on_event(&format!(
                                "[wait] {} failed ({state}); tail logs:\n{rendered}",
                                target.run_id
                            ));
                            row["tail_logs"] = json!(rendered);
                        }
                    }
                }
                rows.push(row);
            }
            let reason = if done_ok {
                "SATISFIED"
            } else if done_fail {
                "FAILED"
            } else {
                "TIMEOUT"
            };
            return Ok(WaitResult {
                value: json!({
                    "until": options.until.label(),
                    "any": options.any,
                    "status": reason,
                    "elapsed_seconds": started.elapsed().as_secs(),
                    "runs": rows,
                }),
                exit_ok: done_ok,
            });
        }

        let sleep_for = if options.timeout > Duration::ZERO {
            options
                .timeout
                .saturating_sub(started.elapsed())
                .min(interval)
        } else {
            interval
        };
        std::thread::sleep(sleep_for);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_until_conditions() {
        assert_eq!(WaitUntil::parse("running").unwrap(), WaitUntil::Running);
        assert_eq!(WaitUntil::parse("terminal").unwrap(), WaitUntil::Terminal);
        assert_eq!(
            WaitUntil::parse("step>=500").unwrap(),
            WaitUntil::StepAtLeast(500)
        );
        assert_eq!(
            WaitUntil::parse("step>=0").unwrap(),
            WaitUntil::StepAtLeast(0)
        );
        assert!(WaitUntil::parse("step>=-1").is_err());
        assert!(WaitUntil::parse("bogus").is_err());
    }

    #[test]
    fn evaluates_run_outcomes_correctly() {
        let queued = json!({"scheduler": {"state": "QUEUED"}, "model": {"step": null}});
        let running_100 = json!({"scheduler": {"state": "RUNNING"}, "model": {"step": 100}});
        let running_500 = json!({"scheduler": {"state": "RUNNING"}, "model": {"step": 500}});
        let failed = json!({"scheduler": {"state": "FAILED"}, "model": {"step": 120}});
        let succeeded = json!({"scheduler": {"state": "SUCCEEDED"}, "model": {"step": 1000}});

        assert_eq!(
            evaluate_run(&queued, WaitUntil::Running),
            RunOutcome::Pending
        );
        assert_eq!(
            evaluate_run(&running_100, WaitUntil::Running),
            RunOutcome::Satisfied
        );
        assert_eq!(
            evaluate_run(&failed, WaitUntil::Running),
            RunOutcome::FailedEarly
        );

        assert_eq!(
            evaluate_run(&running_100, WaitUntil::StepAtLeast(500)),
            RunOutcome::Pending
        );
        assert_eq!(
            evaluate_run(&running_500, WaitUntil::StepAtLeast(500)),
            RunOutcome::Satisfied
        );
        assert_eq!(
            evaluate_run(&failed, WaitUntil::StepAtLeast(500)),
            RunOutcome::FailedEarly
        );

        assert_eq!(
            evaluate_run(&running_500, WaitUntil::Terminal),
            RunOutcome::Pending
        );
        assert_eq!(
            evaluate_run(&succeeded, WaitUntil::Terminal),
            RunOutcome::Satisfied
        );
        assert_eq!(
            evaluate_run(&failed, WaitUntil::Terminal),
            RunOutcome::FailedEarly
        );
    }
}
