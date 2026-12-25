use ml_exp_client::Client;
use serde_json::json;
use std::{
    io::{Read, Write},
    net::TcpListener,
};

/// The caller gives up on a job in this state. Returns what it tells, and what was asked.
fn abandoned(state: &str, reply: &'static str) -> (Option<String>, Option<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let served = (state == "QUEUED").then(|| {
        std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n{}") {
                let mut byte = [0];
                socket.read_exact(&mut byte).unwrap();
                request.push(byte[0]);
            }
            write!(socket, "{reply}").unwrap();
            let request = String::from_utf8(request).unwrap();
            request.lines().next().unwrap().to_owned()
        })
    });
    let client = Client::new(&origin, "synthetic-token".into()).unwrap();
    let told = client.abandon_exec(&json!({"exec_id":"a".repeat(32),"state":state}));
    (
        told.map(|error| error.to_string()),
        served.map(|served| served.join().unwrap()),
    )
}

#[test]
fn a_job_that_still_waits_is_stopped_and_one_that_runs_is_not() {
    let stopped = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 41\r\nConnection: close\r\n\r\n{\"state\":\"CANCELLED\",\"diagnostic\":null}  ";
    let (told, asked) = abandoned("QUEUED", stopped);
    assert!(told.unwrap().contains("was stopped and nothing ran"));
    let id = "a".repeat(32);
    assert_eq!(
        asked.unwrap(),
        format!("POST /api/exec/{id}/cancel HTTP/1.1")
    );

    let refused = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    let (told, _) = abandoned("QUEUED", refused);
    let told = told.unwrap();
    assert!(told.contains("could not be stopped") && told.contains("ml-exp exec --cancel"));

    for state in ["RUNNING", "SUCCEEDED", "FAILED"] {
        assert_eq!(abandoned(state, ""), (None, None));
    }
}
