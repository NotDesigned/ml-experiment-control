use ml_exp_client::{Client, Error, datasets, presentation};
use serde_json::{Value, json};
use std::{
    io::{Read, Write},
    net::TcpListener,
};

fn page() -> Value {
    json!({"contract":"oss-listing.v1","bucket":"data","prefix":"public/datasets/corpus/",
        "roots":["public/datasets/","users/alice/datasets/"],"directories":["part a/"],
        "files":[{"name":"README.md","bytes":2048,"modified":"2026-10-23T01:07:53.000Z"}],"next":"T-1"})
}
/// Lists `target` against a server that answers `reply` once. Returns the request line too.
fn listed(target: &str, after: Option<&str>, reply: Value) -> (Result<Value, Error>, String) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let served = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut header = Vec::new();
        while !header.ends_with(b"\r\n\r\n") {
            let mut byte = [0];
            socket.read_exact(&mut byte).unwrap();
            header.push(byte[0]);
        }
        let body = reply.to_string();
        write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
        let header = String::from_utf8(header).unwrap();
        header.lines().next().unwrap().to_owned()
    });
    let client = Client::new(&origin, "synthetic-token".into()).unwrap();
    let health = json!({"capabilities":["oss-listing.v1"]});
    let result = datasets::list_oss(&client, target, after, &health);
    (result, served.join().unwrap())
}

#[test]
fn a_directory_is_named_by_its_address_or_its_path_and_the_reply_must_match() {
    for (target, after, request) in [
        (
            "oss://data/public/datasets/corpus/",
            None,
            "GET /api/oss-datasets?prefix=public%2Fdatasets%2Fcorpus%2F HTTP/1.1",
        ),
        (
            "public/datasets/corpus",
            Some("T-0"),
            "GET /api/oss-datasets?prefix=public%2Fdatasets%2Fcorpus%2F&page=T-0 HTTP/1.1",
        ),
        ("", None, "GET /api/oss-datasets? HTTP/1.1"),
    ] {
        let (result, sent) = listed(target, after, page());
        assert_eq!(result.unwrap(), page());
        assert_eq!(sent, request);
    }
    let (elsewhere, _) = listed("oss://other/public/datasets/corpus/", None, page());
    assert!(elsewhere.unwrap_err().to_string().contains("oss://data/"));
    assert!(listed("public/datasets/x/", None, page()).0.is_err());
    assert!(listed("", None, json!({"bucket":"data"})).0.is_err());
}

#[test]
fn an_older_server_is_asked_nothing() {
    let client = Client::new("http://127.0.0.1:1", "synthetic-token".into()).unwrap();
    let refused = datasets::list_oss(&client, "", None, &json!({"capabilities":[]}));
    assert!(refused.unwrap_err().to_string().contains("cannot list OSS"));
}

#[test]
fn the_text_shows_sizes_the_next_page_and_the_other_root() {
    let text = presentation::oss_listing(&page());
    for part in [
        "oss://data/public/datasets/corpus/ (1 directories, 1 files)",
        "part a/",
        "README.md",
        "2.0 KiB",
        "--page T-1",
        "Look inside: ml-exp data ls --oss 'oss://data/public/datasets/corpus/part a/'",
        "Also: oss://data/users/alice/datasets/",
    ] {
        assert!(text.contains(part), "{part}\n{text}");
    }
    assert!(!text.contains("Also: oss://data/public/"));

    // A shortened name or token would name something else.
    let mut long = page();
    long["directories"] = json!(["two  spaces/", "plain/"]);
    long["next"] = json!("T".repeat(500));
    let text = presentation::oss_listing(&long);
    assert!(
        text.contains(
            "Look inside: ml-exp data ls --oss oss://data/public/datasets/corpus/plain/\n"
        )
    );
    assert!(text.contains(&format!("--page {}", "T".repeat(500))));
}

#[test]
fn an_exec_opens_a_dataset_only_on_a_server_that_knows_the_field() {
    let body = json!({"command":["ls"],"max_time_seconds":30,"shared_data":["corpus"]});
    for (capability, posts) in [("exec-shared-data.v1", true), ("oss-listing.v1", false)] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let served = std::thread::spawn(move || {
            let mut lines = Vec::new();
            for reply in [
                json!({"status":"ok","capabilities":[capability]}),
                json!({"exec_id":"e".repeat(32),"executor":"pai-h200","kind":"pai-dlc",
                    "state":"QUEUED","job_id":null,"logs":[],"exit_code":null}),
            ]
            .into_iter()
            .take(if posts { 2 } else { 1 })
            {
                let (mut socket, _) = listener.accept().unwrap();
                let mut header = Vec::new();
                while !header.ends_with(b"\r\n\r\n") {
                    let mut byte = [0];
                    socket.read_exact(&mut byte).unwrap();
                    header.push(byte[0]);
                }
                let header = String::from_utf8(header).unwrap().to_lowercase();
                let length = header
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length: "))
                    .map_or(0, |length| length.parse().unwrap());
                socket.read_exact(&mut vec![0; length]).unwrap();
                let body = reply.to_string();
                write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
                lines.push(header.lines().next().unwrap().to_owned());
            }
            lines
        });
        let client = Client::new(&origin, "synthetic-token".into()).unwrap();
        assert_eq!(client.start_exec(&body).is_ok(), posts);
        assert_eq!(served.join().unwrap().len(), if posts { 2 } else { 1 });
    }
}
