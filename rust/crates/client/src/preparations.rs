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

fn busy_notice(err: &Error, attempt: u32, seconds: u64) -> String {
    use ml_exp_core::diagnostic::{RUN_CREATION_DATA, RUN_CREATION_LOCK};

    let wait = format!("retry {attempt}/4 in {seconds}s");
    match err {
        Error::Http(f) if f.status == 503 && f.error_code == "RUN_CREATION_BUSY" => {
            let advice = match f.details.as_ref().and_then(Value::as_str) {
                Some(RUN_CREATION_LOCK) => RUN_CREATION_LOCK,
                Some(RUN_CREATION_DATA) => RUN_CREATION_DATA,
                _ => "Query the same Project/Run before retrying",
            };
            format!(
                "note: HTTP 503 RUN_CREATION_BUSY (automatic {wait}). Wait for the final result. {advice}"
            )
        }
        _ => format!("note: server busy ({wait})"),
    }
}

/// Only the existing allowlist of busy responses permits repeating this request.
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
                eprintln!("{}", busy_notice(&err, attempt, backoff_secs));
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
    let value = post_with_busy_retry(
        client,
        &format!("/api/projects/{project}/experiment-preparations"),
        &json!(request),
    )?;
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

    #[test]
    fn run_creation_busy_explains_the_wait_without_echoing_unknown_details() {
        use ml_exp_core::diagnostic::{HttpFailure, RUN_CREATION_DATA, RUN_CREATION_LOCK};

        for (detail, hint) in [
            (RUN_CREATION_LOCK, "lock"),
            (RUN_CREATION_DATA, "dataset"),
            ("synthetic-private-input", "Query"),
        ] {
            let body = json!({"detail": detail}).to_string();
            let failure = HttpFailure::from_response(
                503,
                Some("RUN_CREATION_BUSY"),
                None,
                body.as_bytes(),
                "",
                0,
            );
            let err = Error::Http(Box::new(failure));
            assert!(is_transient_busy(&err));
            let notice = busy_notice(&err, 2, 2);
            assert!(notice.contains("HTTP 503 RUN_CREATION_BUSY"));
            assert!(notice.contains("automatic retry 2/4 in 2s"));
            assert!(notice.contains(hint));
            assert!(notice.contains("same Project/Run before retrying"));
            assert!(!notice.contains("synthetic-private-input"));
        }
    }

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
