//! Follow a diagnostic job to its end: show each line once, give it its whole run time, and
//! say what is left of a job that outlasts it.
use crate::{Client, Error, submit::new_lines, transport::is_transient_poll_error};
use serde_json::Value;
use std::time::{Duration, Instant};

/// A reply holds at most this many lines, the last ones that the job wrote.
const KEPT_LINES: usize = 4000;
const MAX_READ_FAILURES: u64 = 8;

pub fn ended(exec: &Value) -> bool {
    matches!(
        exec["state"].as_str(),
        Some("SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT" | "PREEMPTED")
    )
}

fn show_new(shown: &mut Vec<String>, exec: &Value, show: &mut dyn FnMut(&str)) {
    let rows = exec["logs"].as_array().into_iter().flatten();
    let lines: Vec<String> = rows
        .filter_map(|line| line.as_str().map(str::to_owned))
        .collect();
    // A read can miss the output for a moment. What was shown stays shown.
    if lines.is_empty() {
        return;
    }
    let new = new_lines(shown, &lines);
    let cut = lines.len() >= KEPT_LINES && exec["kind"] != "slurm-ssh";
    if cut && new.len() == lines.len() {
        show("[ml-exp] output may be missing here: the server keeps only the last 4000 lines");
    }
    new.iter().for_each(|line| show(line));
    *shown = lines;
}

/// Show the output of a started job until it ends, and return its last reply. `allowed` is
/// how long it may wait for a machine, and again how long it may run after that. Without it
/// nothing is awaited. A job that still waits when its time is up is stopped, which is an
/// error; one that runs is left alone.
pub fn follow(
    client: &Client,
    started: Value,
    allowed: Option<Duration>,
    show: &mut dyn FnMut(&str),
) -> Result<Value, Error> {
    let mut exec = started;
    let mut shown = Vec::new();
    show_new(&mut shown, &exec, show);
    let pause = match exec["kind"].as_str() {
        None | Some("pai-dlc") => Duration::from_secs(2),
        Some("agent") => Duration::from_millis(500),
        // A command on a Slurm gateway is over when its first reply comes.
        Some(_) => return Ok(exec),
    };
    let Some(allowed) = allowed else {
        return Ok(exec);
    };
    let path = format!(
        "/api/exec/{}?lines={KEPT_LINES}",
        exec["exec_id"].as_str().unwrap_or_default()
    );
    let mut deadline = Instant::now() + allowed;
    let mut running = false;
    let mut failures = 0;
    while !ended(&exec) {
        if !running && exec["state"] == "RUNNING" {
            running = true;
            deadline = Instant::now() + allowed;
        }
        // After a failed read the job may have started since, so it is read once more.
        let late = Instant::now() >= deadline;
        if late && failures == 0 {
            break;
        }
        std::thread::sleep(pause);
        match client.get(&path) {
            Ok(next) => {
                failures = 0;
                exec = next;
                show_new(&mut shown, &exec, show);
            }
            Err(_) if late => break,
            Err(error) if failures < MAX_READ_FAILURES && is_transient_poll_error(&error) => {
                failures += 1;
                std::thread::sleep(Duration::from_secs(failures));
            }
            Err(error) => return Err(error),
        }
    }
    match client.abandon_exec(&exec) {
        Some(error) => Err(error),
        None => Ok(exec),
    }
}

/// What to tell about a job that is not over although nobody waits for it any more.
pub fn still_going(exec: &Value) -> Option<String> {
    if ended(exec) {
        return None;
    }
    let id = exec["exec_id"].as_str().unwrap_or("?");
    let state = exec["state"].as_str().unwrap_or("UNKNOWN");
    let stop = if exec["kind"] == "agent" {
        String::new()
    } else {
        format!(" `ml-exp exec --cancel {id}` stops it.")
    };
    Some(format!(
        "stopped waiting for exec {id}, which is still {state} and was not stopped. `ml-exp get /api/exec/{id}` reads its output.{stop}"
    ))
}
