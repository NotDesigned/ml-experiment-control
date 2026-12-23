//! Exact bytes, authentication and response limits.
use super::*;

#[test]
fn range_requires_unique_valid_bounds_and_hides_credentials() {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert("x-ml-exp-client-min", "1.0.0".parse().unwrap());
    assert!(version_warning(&headers, "3.0.0", "").is_none());
    for invalid in ["0.9.0", "2.0.0 extra"] {
        headers.insert("x-ml-exp-client-max", invalid.parse().unwrap());
        assert!(version_warning(&headers, "3.0.0", "").is_none());
    }
    headers.insert("x-ml-exp-client-max", "2.0.0".parse().unwrap());
    for version in ["1.0.0", "2.0.0"] {
        assert!(version_warning(&headers, version, "").is_none());
    }
    assert!(version_warning(&headers, "3.0.0", "2.0.0").is_none());
    assert!(version_warning(&headers, "3.0.0", "").is_some());
    headers.append("x-ml-exp-client-max", "2.0.0".parse().unwrap());
    assert!(version_warning(&headers, "3.0.0", "").is_none());
}

#[test]
fn a_part_is_checked_against_the_crc_its_ticket_names() {
    let crc = ml_exp_core::checkpoints::archive::crc64(b"part");
    assert!(crc64_matches(&serde_json::json!({"crc64": crc}), crc));
    // A corrupted part, or a ticket naming a value that is not a CRC.
    assert!(!crc64_matches(&serde_json::json!({"crc64": crc}), crc ^ 1));
    assert!(!crc64_matches(&serde_json::json!({"crc64": "x"}), crc));
    // An older server, or a part recorded before CRCs were kept.
    assert!(crc64_matches(&serde_json::json!({}), crc));
}

pub(super) fn read_request(socket: &mut std::net::TcpStream) -> String {
    socket
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut request = Vec::new();
    while !request.ends_with(b"\r\n\r\n") {
        let mut byte = [0];
        socket.read_exact(&mut byte).unwrap();
        request.extend_from_slice(&byte);
        assert!(request.len() < 8192);
    }
    String::from_utf8(request).unwrap().to_lowercase()
}

#[test]
fn blocked_report_is_bounded_and_a_failed_feedback_post_is_not_replayed() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let thread = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        read_request(&mut socket);
        let body = r#"{"status":"BLOCKED","blocked_by":["SYNC_REQUIRED"],"detail":"do-not-copy","run_id":"r","project":"p","executor":"cpu"}"#;
        write!(socket,"HTTP/1.1 200 OK\r\nX-ML-Exp-Feedback: 1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
        drop(socket);
        listener.set_nonblocking(true).unwrap();
        for _ in 0..500 {
            if let Ok((mut socket, _)) = listener.accept() {
                socket.set_nonblocking(false).unwrap();
                let headers = read_request(&mut socket);
                assert!(headers.starts_with("post /api/feedback "));
                let length = headers
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length: "))
                    .unwrap()
                    .parse::<usize>()
                    .unwrap();
                let mut data = vec![0; length];
                socket.read_exact(&mut data).unwrap();
                let text = String::from_utf8(data).unwrap();
                assert!(text.contains("BLOCKED SYNC_REQUIRED") && text.contains("p/r"));
                assert!(!text.contains("do-not-copy") && !text.contains("native-test"));
                socket.write_all(b"HTTP/1.1 503 Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("no feedback received");
    });
    let client = Client::new(&base, "native-test".into()).unwrap();
    let result = client.get("/api/test").unwrap();
    client.report_exit("purge", None, None, None);
    assert_eq!(result["status"], "BLOCKED");
    thread.join().unwrap();
}

#[test]
fn a_signed_put_carries_its_bytes_and_no_override_but_not_the_api_token() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let thread = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let request = read_request(&mut socket);
        assert!(request.starts_with("put /key?signature=secret http/1.1"));
        assert!(request.contains("x-oss-forbid-overwrite: true\r\n"));
        assert!(request.contains("content-length: 5\r\n"));
        assert!(!request.contains("authorization"));
        assert!(!request.contains("native-test"));
        let mut body = [0; 5];
        socket.read_exact(&mut body).unwrap();
        assert_eq!(&body, b"bytes");
        socket
                .write_all(b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/leak\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .unwrap();
    });
    let client = Client::new("http://127.0.0.1:9", "native-test".into()).unwrap();
    let uri = url::Url::parse(&format!("http://{address}/key?signature=secret")).unwrap();
    let part = crate::datasets::Part::new(b"bytes".to_vec());
    assert_eq!(client.put_object(&uri, &part), Ok(302));
    thread.join().unwrap();
    // Nothing listens now, and the failure does not repeat the signed URL.
    let failure = client.put_object(&uri, &part).unwrap_err();
    assert!(!failure.contains("secret"), "{failure}");
}

#[test]
fn sends_exact_prefix_and_auth_once_and_refuses_redirect() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/ml-expd", listener.local_addr().unwrap());
    let thread = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let request = read_request(&mut socket);
        assert!(request.starts_with("get /ml-expd/api/health http/1.1"));
        assert_eq!(
            request
                .matches("authorization: bearer native-test\r\n")
                .count(),
            1
        );
        socket.write_all(b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/leak\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
    });
    let client = Client::new(&base, "native-test".into()).unwrap();
    assert!(matches!(client.get("/api/health"), Err(Error::Http(value)) if value.status == 302));
    assert!(matches!(client.get("/api/../../outside"), Err(Error::Path)));
    thread.join().unwrap();
}

#[test]
fn successful_json_is_returned_and_invalid_json_is_suppressed() {
    for (body, valid) in [
        (br#"{"value":42}"#.as_slice(), true),
        (b"secret-error-body", false),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let thread = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let request = read_request(&mut socket);
            assert!(request.starts_with("get /api/metrics?limit=1 http/1.1"));
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .unwrap();
            socket.write_all(body).unwrap();
        });
        let result = Client::new(&base, "native-test".into())
            .unwrap()
            .get("/api/metrics?limit=1");
        if valid {
            assert_eq!(result.unwrap(), serde_json::json!({"value":42}));
        } else {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::Response));
            assert!(!error.to_string().contains("secret-error-body"));
        }
        thread.join().unwrap();
    }
}

#[test]
fn response_body_is_bounded_even_when_the_server_sends_valid_json() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let thread = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        read_request(&mut socket);
        let mut body = vec![b' '; RESPONSE_LIMIT as usize];
        body.extend_from_slice(b"{}");
        write!(
            socket,
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .unwrap();
        // The client may close after reading the bound plus one byte.
        let _ = socket.write_all(&body);
    });
    let client = Client::new(&base, "native-test".into()).unwrap();
    assert!(matches!(client.get("/api/health"), Err(Error::Response)));
    thread.join().unwrap();
}

#[test]
fn explicit_proxy_routes_api_traffic_while_object_transfers_stay_direct() {
    let proxy_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy_addr = proxy_listener.local_addr().unwrap();
    let proxy_thread = std::thread::spawn(move || {
        let (mut socket, _) = proxy_listener.accept().unwrap();
        let request = read_request(&mut socket);
        assert!(
            request.starts_with("get http://127.0.0.1:9/api/health http/1.1"),
            "expected proxied absolute-form request, got: {request}"
        );
        let body = br#"{"capabilities":[]}"#;
        write!(
            socket,
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .unwrap();
        socket.write_all(body).unwrap();
    });

    let direct_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let direct_addr = direct_listener.local_addr().unwrap();
    let direct_thread = std::thread::spawn(move || {
        let (mut socket, _) = direct_listener.accept().unwrap();
        let request = read_request(&mut socket);
        assert!(
            request.starts_with("put /signed-part http/1.1"),
            "expected direct origin-form PUT, got: {request}"
        );
        let mut body = [0u8; 9];
        socket.read_exact(&mut body).unwrap();
        assert_eq!(&body, b"hello-oss");
        socket
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .unwrap();
    });

    let client = Client::new_with_proxy(
        "http://127.0.0.1:9",
        "native-test".into(),
        &ProxyPolicy::Explicit(format!("http://{proxy_addr}")),
    )
    .unwrap();
    let health = client.health().unwrap();
    assert_eq!(health, serde_json::json!({"capabilities": []}));
    proxy_thread.join().unwrap();

    let part = crate::datasets::Part::new(b"hello-oss".to_vec());
    let uri = url::Url::parse(&format!("http://{direct_addr}/signed-part")).unwrap();
    let status = client.put_object(&uri, &part).unwrap();
    assert_eq!(status, 200);
    direct_thread.join().unwrap();
}

#[test]
fn read_only_get_retries_transient_transport_and_503_but_post_never_retries() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let thread = std::thread::spawn(move || {
        // Attempt 1: abrupt connection drop (transport error)
        let (socket1, _) = listener.accept().unwrap();
        drop(socket1);
        // Attempt 2: 503 Service Unavailable
        let (mut socket2, _) = listener.accept().unwrap();
        let _ = read_request(&mut socket2);
        socket2
                .write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .unwrap();
        // Attempt 3: 200 OK
        let (mut socket3, _) = listener.accept().unwrap();
        let req = read_request(&mut socket3);
        assert!(req.starts_with("get /api/metrics?limit=5 http/1.1"));
        let body = br#"{"ok":true}"#;
        write!(
            socket3,
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .unwrap();
        socket3.write_all(body).unwrap();
        // POST must NOT retry even on 503
        let (mut socket4, _) = listener.accept().unwrap();
        let req4 = read_request(&mut socket4);
        assert!(req4.starts_with("post /api/test-mut http/1.1"));
        let mut body_buf = [0u8; 16];
        let _ = socket4.read(&mut body_buf);
        socket4
                .write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .unwrap();
        let _ = socket4.flush();
        let _ = socket4.shutdown(std::net::Shutdown::Write);
    });
    let client = Client::new(&base, "native-test".into()).unwrap();
    let val = client.get("/api/metrics?limit=5").unwrap();
    assert_eq!(val, serde_json::json!({"ok": true}));
    let post_err = client
        .post("/api/test-mut", &serde_json::json!({}))
        .unwrap_err();
    assert!(matches!(post_err, Error::Http(f) if f.status == 503));
    thread.join().unwrap();
}
