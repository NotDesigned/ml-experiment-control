//! One reviewed configuration, a deterministic recovery URL, and private state.
//! A lost response never causes an automatic execute or new Run ID.
use crate::{Client, Error};
use ml_exp_core::preparation::Request;
use serde_json::{Value, json};
use std::{io::Read, path::Path};
fn invalid() -> Error {
    Error::Observation("invalid experiment preparation configuration or saved identity")
}
pub fn load(project: &str, path: &Path) -> Result<Request, Error> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .map_err(|_| invalid())?
        .take(131073)
        .read_to_end(&mut bytes)
        .map_err(|_| invalid())?;
    if bytes.len() > 131072 {
        return Err(invalid());
    }
    let request: Request = serde_json::from_value(Value::Object(
        ml_exp_core::json::mapping(&bytes).map_err(|_| invalid())?,
    ))
    .map_err(|_| invalid())?;
    request.validate(project).map_err(|_| invalid())?;
    Ok(request)
}
fn is_transient_busy(err: &Error) -> bool {
    matches!(
        err,
        Error::Http(f)
            if (f.status == 503
                && matches!(
                    f.error_code.as_str(),
                    "RUN_CREATION_BUSY" | "CLOUD_RUN_BUSY"
                ))
                || (f.status == 429
                    && matches!(
                        f.error_code.as_str(),
                        "LOCAL_OPERATION_BUSY" | "READ_BUSY"
                    ))
    )
}

/// The server answers busy before it acts, so the same request may be sent again.
pub(crate) fn post_with_busy_retry(
    client: &Client,
    path: &str,
    body: &Value,
) -> Result<Value, Error> {
    let mut attempt = 0u32;
    loop {
        match client.post(path, body) {
            Ok(val) => return Ok(val),
            Err(err) if is_transient_busy(&err) && attempt < 4 => {
                let backoff_secs = 1u64 << attempt;
                attempt += 1;
                eprintln!("note: server busy on {path} (retry {attempt}/4 in {backoff_secs}s)");
                std::thread::sleep(std::time::Duration::from_secs(backoff_secs));
            }
            Err(err) => return Err(err),
        }
    }
}

pub fn prepare(
    client: &Client,
    project: &str,
    request: &Request,
    state: &Path,
    health: &Value,
) -> Result<Value, Error> {
    prepare_inner(client, project, request, state, health, Recovery::Disabled)
}

pub(crate) enum Recovery<'a> {
    Disabled,
    Submit { allocation: Option<&'a str> },
}

fn uncertain(error: &Error) -> bool {
    match error {
        Error::Transport | Error::Response => true,
        Error::Http(failure) => {
            matches!(failure.status, 408 | 502 | 504)
                || (failure.status == 500 && failure.error_code == "OPERATION_UNCERTAIN")
        }
        _ => false,
    }
}

// Only resume a pending preparation with the exact resources the user approved.
// A concurrent submitter may already own a later stage.
fn matches_pending(view: &Value, seed: &Value, allocation: Option<&str>) -> bool {
    let id = &seed["preparation"]["preparation_id"];
    let run = &seed["request"]["run"];
    let frozen = &view["frozen"];
    view["project"] == seed["project"]
        && view["preparation_id"] == *id
        && view["run_id"] == run["run_id"]
        && view["confirmation"] == format!("PREPARE {}", id.as_str().unwrap_or_default())
        && matches!(view["status"].as_str(), Some("PREPARED" | "PREPARING"))
        && view["phase"] == "ENVIRONMENT_PREPARATION"
        && view.get("submission") == Some(&Value::Null)
        && view["attempt_id"].is_null()
        && view["scheduler_submitted"] == false
        && view["training_authorized"] == false
        && ["abandoned", "cancelled", "auto_submit", "auto_submitted"]
            .iter()
            .all(|key| view[*key].is_null() || view[*key] == false)
        && frozen["executor"] == run["executor"]
        && frozen["code_source_id"] == run["code_source_id"]
        && frozen["allocation"] == json!(allocation)
        && frozen["max_gpu_hours"] == seed["request"]["approval"]["max_gpu_hours"]
        && ["gpus", "cpus", "memory_gb"]
            .iter()
            .all(|key| frozen[*key] == run["resources"][*key])
        && (run["runtime_id"].is_null() || view["runtime"]["runtime_id"] == run["runtime_id"])
}

fn recover_pending(
    seed: &Value,
    allocation: Option<&str>,
    cause: Error,
    mut read: impl FnMut() -> Result<Value, Error>,
    mut wait: impl FnMut(std::time::Duration),
) -> Result<Value, Error> {
    for delay in [0, 1, 2, 4] {
        if delay > 0 {
            wait(std::time::Duration::from_secs(delay));
        }
        match read() {
            Ok(view) if matches_pending(&view, seed, allocation) => return Ok(view),
            Err(error)
                if crate::transport::is_transient_poll_error(&error)
                    || matches!(error, Error::Http(ref failure) if failure.status == 404) => {}
            _ => break,
        }
    }
    Err(Error::SubmissionOutcomeUnknown(Box::new(cause)))
}

pub(crate) fn prepare_inner(
    client: &Client,
    project: &str,
    request: &Request,
    state: &Path,
    health: &Value,
    recovery_policy: Recovery<'_>,
) -> Result<Value, Error> {
    crate::session::require(
        health,
        "native-experiment-preparations.v1",
        "server has not configured experiment preparations",
    )?;
    let id = request.id(project).map_err(|_| invalid())?;
    let recovery = format!("/api/projects/{project}/experiment-preparations/{id}");
    let seed = json!({"server":client.base_url(),"config_sha256":ml_exp_core::canonical::protocol_identity(&json!(request)).map_err(|_|invalid())?,"project":project,"run_id":request.run.get("run_id"),"preparation":{"preparation_id":id},"request":request,"recovery_path":recovery});
    if state.exists() {
        let existing: Value = serde_json::from_slice(
            &ml_exp_io::read_private(state, 256 * 1024, true).map_err(|_| invalid())?,
        )
        .map_err(|_| invalid())?;
        if existing["server"] != seed["server"]
            || existing["project"] != seed["project"]
            || existing["request"] != seed["request"]
        {
            return Err(invalid());
        }
    } else {
        ml_exp_io::write_atomic(
            state,
            &serde_json::to_vec(&seed).map_err(|_| invalid())?,
            true,
        )
        .map_err(|_| invalid())?;
    }
    let response = post_with_busy_retry(
        client,
        &format!("/api/projects/{project}/experiment-preparations"),
        &json!(request),
    );
    let value = match (response, recovery_policy) {
        (Err(cause), Recovery::Submit { allocation }) if uncertain(&cause) => recover_pending(
            &seed,
            allocation,
            cause,
            || client.get_timeout(&recovery, std::time::Duration::from_secs(5)),
            std::thread::sleep,
        )?,
        (result, _) => result?,
    };
    if value["project"] != project || value["preparation_id"] != id {
        return Err(Error::Response);
    }
    let mut saved = seed;
    saved["preparation"] = value.clone();
    ml_exp_io::write_atomic(
        state,
        &serde_json::to_vec(&saved).map_err(|_| invalid())?,
        false,
    )
    .map_err(|_| invalid())?;
    Ok(value)
}
pub fn advance(
    client: &Client,
    project: &str,
    id: &str,
    confirmation: &str,
) -> Result<Value, Error> {
    ml_exp_core::identity::validate_id(project).map_err(|_| invalid())?;
    if !id.strip_prefix("preparation-").is_some_and(|s| {
        s.len() == 32
            && s.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    }) || confirmation != format!("PREPARE {id}")
    {
        return Err(invalid());
    }
    let value = post_with_busy_retry(
        client,
        &format!("/api/projects/{project}/experiment-preparations/{id}/continue"),
        &json!({"confirmation":confirmation}),
    )?;
    if value["project"] != project || value["preparation_id"] != id {
        return Err(Error::Response);
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{Read, Write},
        net::TcpListener,
    };

    fn accepted(listener: &TcpListener) -> Option<std::net::TcpStream> {
        listener.set_nonblocking(true).unwrap();
        for _ in 0..1000 {
            if let Ok((socket, _)) = listener.accept() {
                socket.set_nonblocking(false).unwrap();
                return Some(socket);
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        None
    }

    /// Answers one request with each status and code, and returns the request bodies.
    fn exchange(replies: &'static [(u16, &'static str)]) -> (Result<Value, Error>, Vec<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut bodies = Vec::new();
            for (status, code) in replies {
                let Some(mut socket) = accepted(&listener) else {
                    break;
                };
                let mut request = Vec::new();
                while !request.ends_with(b"}") {
                    let mut byte = [0];
                    socket.read_exact(&mut byte).unwrap();
                    request.push(byte[0]);
                }
                let request = String::from_utf8(request).unwrap();
                bodies.push(request.split("\r\n\r\n").nth(1).unwrap().to_owned());
                let reply = format!(r#"{{"status":"{code}"}}"#);
                write!(
                    socket,
                    "HTTP/1.1 {status} X\r\nX-ML-Expd-Error-Code: {code}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()
                )
                .unwrap();
            }
            bodies
        });
        let client = Client::new(&format!("http://{address}"), "synthetic-token".into()).unwrap();
        let result =
            post_with_busy_retry(&client, "/api/cancel", &json!({"confirmation":"CANCEL x"}));
        (result, server.join().unwrap())
    }

    #[test]
    fn recovery_waits_only_for_the_original_pending_preparation() {
        let id = format!("preparation-{}", "a".repeat(32));
        let seed = json!({
            "project":"demo", "preparation":{"preparation_id":id},
            "request":{
                "run":{"run_id":"train","executor":"compute",
                    "resources":{"gpus":2,"cpus":8,"memory_gb":32}},
                "approval":{"max_gpu_hours":8.0}
            }
        });
        let view = json!({
            "project":"demo","run_id":"train","preparation_id":id,
            "status":"PREPARED","phase":"ENVIRONMENT_PREPARATION",
            "confirmation":format!("PREPARE {id}"),"submission":null,
            "scheduler_submitted":false,"training_authorized":false,
            "frozen":{"executor":"compute","gpus":2,"cpus":8,"memory_gb":32,
                "allocation":"guaranteed","max_gpu_hours":8.0}
        });
        let poll = |mut replies: Vec<Result<Value, Error>>, expected: &[u64]| {
            let mut waits = Vec::new();
            let outcome = recover_pending(
                &seed,
                Some("guaranteed"),
                Error::Transport,
                || replies.remove(0),
                |delay| waits.push(delay.as_secs()),
            );
            assert!(replies.is_empty());
            assert_eq!(waits, expected);
            outcome
        };
        let http = |status, code| {
            Error::Http(Box::new(
                ml_exp_core::diagnostic::HttpFailure::from_response(
                    status,
                    Some(code),
                    None,
                    b"{}",
                    "",
                    0,
                ),
            ))
        };
        assert!(uncertain(&http(500, "OPERATION_UNCERTAIN")));
        assert!(!uncertain(&http(409, "CLOUD_EVIDENCE_INVALID")));
        let missing = http(404, "CLOUD_SUBMISSION_NOT_FOUND");
        assert_eq!(
            poll(
                vec![Err(missing), Err(Error::Transport), Ok(view.clone())],
                &[1, 2]
            )
            .unwrap(),
            view
        );
        assert!(poll(vec![Err(http(403, "FORBIDDEN"))], &[]).is_err());
        let exhausted = poll((0..4).map(|_| Err(Error::Transport)).collect(), &[1, 2, 4]);
        assert!(
            matches!(exhausted, Err(Error::SubmissionOutcomeUnknown(cause))
            if matches!(*cause, Error::Transport))
        );
        for (field, other) in [
            ("/project", json!("other")),
            ("/run_id", json!("other")),
            ("/preparation_id", json!("other")),
            ("/confirmation", json!("other")),
            ("/status", json!("ABANDONED")),
            ("/submission", json!({})),
            ("/frozen/gpus", json!(3)),
            ("/frozen/max_gpu_hours", json!(9.0)),
            ("/frozen/allocation", json!("other")),
        ] {
            let mut wrong = view.clone();
            *wrong.pointer_mut(field).unwrap() = other;
            assert!(poll(vec![Ok(wrong)], &[]).is_err(), "{field}");
        }
        for key in ["attempt_id", "auto_submit", "cancelled", "abandoned"] {
            let mut wrong = view.clone();
            wrong[key] = if key == "attempt_id" {
                json!("attempt-002")
            } else {
                json!(true)
            };
            assert!(poll(vec![Ok(wrong)], &[]).is_err(), "{key}");
        }
    }

    #[test]
    fn a_busy_server_gets_the_same_request_again() {
        let (result, bodies) = exchange(&[(503, "CLOUD_RUN_BUSY"), (200, "CANCELLED")]);
        assert_eq!(result.unwrap()["status"], "CANCELLED");
        assert_eq!(bodies.len(), 2);
        assert_eq!(bodies[0], bodies[1]);
    }

    #[test]
    fn an_unclear_failure_is_not_sent_again() {
        let (result, bodies) = exchange(&[(503, "API_ERROR")]);
        assert!(result.is_err());
        assert_eq!(bodies.len(), 1);
    }
}
