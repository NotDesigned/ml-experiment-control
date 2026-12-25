use super::*;

#[test]
fn mlexpignore_and_extra_excludes_filter_dirs_globs_and_report_top_dirs() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::create_dir_all(root.join("scratch/big")).unwrap();
    std::fs::create_dir_all(root.join("paper/figs")).unwrap();
    std::fs::write(root.join("src/train.py"), vec![b'a'; 2048]).unwrap();
    std::fs::write(root.join("scratch/big/dump.bin"), vec![b'x'; 8192]).unwrap();
    std::fs::write(root.join("paper/figs/plot.png"), vec![b'p'; 4096]).unwrap();
    std::fs::write(root.join("paper/keep.png"), vec![b'k'; 512]).unwrap();
    std::fs::write(root.join("paper/notes.md"), b"# notes\n").unwrap();
    std::fs::write(
        root.join(".mlexpignore"),
        "# comment\nscratch/\n*.png\n!paper/keep.png\n",
    )
    .unwrap();

    let packed = pack_directory(root).unwrap();
    assert!(packed.paths.contains(&"src/train.py".to_owned()));
    assert!(packed.paths.contains(&"paper/keep.png".to_owned()));
    assert!(packed.paths.contains(&"paper/notes.md".to_owned()));
    assert!(!packed.paths.iter().any(|p| p.starts_with("scratch/")));
    assert!(!packed.paths.contains(&"paper/figs/plot.png".to_owned()));
    assert_eq!(packed.top_dirs[0].0, "src/");

    let warn = packed.large_bundle_warning(1024).unwrap();
    assert!(warn.contains("src/"));
    assert!(warn.contains(".mlexpignore"));

    let packed2 = pack_directory_with_excludes(root, &["paper/".to_owned()]).unwrap();
    assert!(!packed2.paths.iter().any(|p| p.starts_with("paper/")));
}

#[test]
fn an_ignore_file_that_cannot_be_used_stops_the_upload_and_a_byte_order_mark_does_not() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    std::fs::write(root.join("train.py"), b"x").unwrap();
    std::fs::write(root.join("secret.txt"), b"x").unwrap();
    let ignore = root.join(".mlexpignore");
    std::fs::write(&ignore, "\u{feff}secret.txt\n").unwrap();
    assert!(
        !pack_directory(root)
            .unwrap()
            .paths
            .contains(&"secret.txt".to_owned())
    );
    let refused = || match pack_directory(root) {
        Err(error) => error.to_string(),
        Ok(packed) => panic!("packed {:?}", packed.paths),
    };
    // PowerShell 5.1 writes UTF-16 by default.
    let utf16: Vec<u8> = "\u{feff}secret.txt\n"
        .encode_utf16()
        .flat_map(u16::to_le_bytes)
        .collect();
    std::fs::write(&ignore, utf16).unwrap();
    assert!(refused().contains("save it as UTF-8"), "{}", refused());
    std::fs::write(&ignore, "# x\n".repeat(80 * 1024)).unwrap();
    assert!(refused().contains("larger than 256 KiB"));
    #[cfg(unix)]
    {
        std::fs::remove_file(&ignore).unwrap();
        std::os::unix::fs::symlink(root.join("train.py"), &ignore).unwrap();
        assert!(refused().contains("regular file"));
    }
}

#[test]
fn a_plain_exclude_name_reports_the_nested_paths_it_also_removes() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    for dir in ["data", "src/data", "src/nested/only"] {
        std::fs::create_dir_all(root.join(dir)).unwrap();
        std::fs::write(root.join(dir).join("file"), b"x").unwrap();
    }
    let pack = |name: &str| pack_directory_with_excludes(root, &[name.to_owned()]).unwrap();

    let plain = pack("data");
    assert_eq!(plain.paths, ["src/nested/only/file"]);
    let warning = plain.nested_exclude_warning().unwrap();
    assert!(warning.contains("src/data") && warning.contains("`/data`"));

    let anchored = pack("/data");
    assert!(anchored.paths.contains(&"src/data/file".to_owned()));
    assert!(!anchored.paths.contains(&"data/file".to_owned()));
    assert!(anchored.nested_exclude_warning().is_none());
    // Nothing at the top level has this name, so the nested one was meant.
    assert!(pack("only").nested_exclude_warning().is_none());
}

#[test]
fn ensure_published_directory_parses_top_level_source_id_on_upload_and_reuse() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("train.py"), b"print('v2')\n").unwrap();
    let expected_archive = pack_directory_with_excludes(tmp.path(), &[]).unwrap();
    let archive_sha = expected_archive.sha256.clone();
    let tree_hex = "a".repeat(64);
    let expected_sid = format!("source.{tree_hex}");
    let receipt_body = serde_json::json!({
        "project": "demo",
        "source_id": expected_sid,
        "tree_digest": format!("sha256:{tree_hex}"),
        "observation": {
            "kind": "archive",
            "sha256": archive_sha,
        },
        "registration": {
            "existing": true,
        }
    })
    .to_string();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let receipt_clone = receipt_body.clone();
    let server = std::thread::spawn(move || {
        let drain_req = |sock: &mut std::net::TcpStream| -> String {
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let mut header_end = None;
            let mut content_len = 0usize;
            loop {
                let n = sock.read(&mut chunk).unwrap_or(0);
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = Some(pos + 4);
                        let hdr = String::from_utf8_lossy(&buf[..pos]);
                        for line in hdr.lines() {
                            if let Some(v) =
                                line.to_ascii_lowercase().strip_prefix("content-length:")
                            {
                                content_len = v.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                }
                if let Some(hend) = header_end {
                    if buf.len() >= hend + content_len {
                        break;
                    }
                }
            }
            String::from_utf8_lossy(&buf[..header_end.unwrap_or(buf.len())]).into_owned()
        };
        let reply = |sock: &mut std::net::TcpStream, status: &str, body: &str| {
            write!(
                    sock,
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            let _ = sock.flush();
        };

        // 1. Fresh upload path: lookup_archive -> 404, read(predicted) -> 404, upload -> 200
        let (mut s1, _) = listener.accept().unwrap();
        let h1 = drain_req(&mut s1);
        assert!(
            h1.starts_with("GET /api/projects/demo/source-imports/"),
            "{h1}"
        );
        reply(&mut s1, "404 Not Found", r#"{"error_code":"NOT_FOUND"}"#);

        let (mut s2, _) = listener.accept().unwrap();
        let h2 = drain_req(&mut s2);
        assert!(
            h2.starts_with("GET /api/projects/demo/sources/source."),
            "{h2}"
        );
        reply(&mut s2, "404 Not Found", r#"{"error_code":"NOT_FOUND"}"#);

        let (mut s3, _) = listener.accept().unwrap();
        let h3 = drain_req(&mut s3);
        assert!(
            h3.starts_with("POST /api/source-imports/archive?project=demo&sha256="),
            "{h3}"
        );
        reply(&mut s3, "200 OK", &receipt_clone);

        // 2. Reused path: lookup_archive -> 200 immediately (zero upload!)
        let (mut s4, _) = listener.accept().unwrap();
        let h4 = drain_req(&mut s4);
        assert!(
            h4.starts_with("GET /api/projects/demo/source-imports/"),
            "{h4}"
        );
        reply(&mut s4, "200 OK", &receipt_clone);
    });

    let client = Client::new(&base, "test-token".into()).unwrap();
    let health = serde_json::json!({
        "status": "ok",
        "capabilities": ["bearer-auth.v1", "source-archive.v1"],
    });

    let (sid1, reused1, _) =
        ensure_published_directory(&client, "demo", tmp.path(), &[], &health).unwrap();
    assert_eq!(sid1, expected_sid);
    assert!(!reused1);

    let (sid2, reused2, _) =
        ensure_published_directory(&client, "demo", tmp.path(), &[], &health).unwrap();
    assert_eq!(sid2, expected_sid);
    assert!(reused2);

    server.join().unwrap();
}
