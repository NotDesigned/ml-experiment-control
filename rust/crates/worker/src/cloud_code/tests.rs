use super::*;
use ml_exp_core::cloud::{
    exchange::Channel,
    launch::{self, StorageLayout},
};
use std::{collections::BTreeMap, fs, net::TcpListener};

mod launches;

/// A manifest with its real identity, and what the server sends for it.
fn source(files: &[(&str, &[u8], bool)]) -> (CodeManifest, Vec<u8>) {
    let mut listed = Vec::new();
    let mut directories = BTreeSet::new();
    let mut content = Vec::new();
    let mut files = files.to_vec();
    files.sort_by_key(|file| file.0);
    for (path, body, executable) in &files {
        let mut parent = *path;
        while let Some((above, _)) = parent.rsplit_once('/') {
            directories.insert(above.to_owned());
            parent = above;
        }
        let (sha256, bytes) = ml_exp_io::artifacts::hash(&mut &body[..]).unwrap();
        listed.push(CodeFile {
            path: (*path).into(),
            bytes,
            sha256,
            executable: *executable,
        });
        content.extend_from_slice(body);
    }
    let mut manifest = CodeManifest {
        source_id: String::new(),
        directories: directories.into_iter().collect(),
        files: listed,
    };
    let by_path: BTreeMap<_, _> = files.iter().map(|f| (f.0, f.1)).collect();
    manifest.source_id = sources::tree_source_id(manifest.plan().unwrap(), |path, offset, len| {
        let offset = offset as usize;
        Ok(by_path[path][offset..offset + len].to_vec())
    })
    .unwrap();
    (manifest, content)
}
/// One real HTTP reply per request, in order, on a real socket.
fn server(replies: Vec<(u16, Vec<u8>)>) -> (String, std::thread::JoinHandle<Vec<String>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let thread = std::thread::spawn(move || {
        let mut seen = Vec::new();
        for (status, body) in replies {
            let (mut socket, _) = listener.accept().unwrap();
            let mut head = Vec::new();
            while !head.ends_with(b"\r\n\r\n") {
                let mut byte = [0];
                socket.read_exact(&mut byte).unwrap();
                head.push(byte[0]);
            }
            let head = String::from_utf8(head).unwrap();
            seen.push(head.split_whitespace().nth(1).unwrap().to_owned());
            assert!(
                head.to_lowercase()
                    .contains("authorization: bearer fixture-token")
            );
            write!(
                socket,
                "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .unwrap();
            socket.write_all(&body).unwrap();
        }
        seen
    });
    (url, thread)
}
fn deliver_with(url: &str, attempt: &Path, source: &str) -> Result<()> {
    deliver_from(
        url,
        "fixture-token",
        attempt,
        source,
        &AtomicBool::new(false),
    )
}
fn train() -> (CodeManifest, Vec<u8>) {
    source(&[
        ("train.py", &b"print('one')\n"[..], false),
        ("src/model/net.py", &b"layers = 2\n"[..], false),
        ("run.sh", &b"#!/bin/sh\n"[..], true),
    ])
}
fn delivered(temp: &tempfile::TempDir) -> (std::path::PathBuf, CodeManifest, Vec<u8>) {
    let attempt = temp.path().join("attempt");
    fs::create_dir(&attempt).unwrap();
    let (manifest, content) = train();
    let (url, thread) = server(vec![
        (200, serde_json::to_vec(&manifest).unwrap()),
        (200, content.clone()),
    ]);
    deliver_with(&url, &attempt, &manifest.source_id).unwrap();
    assert_eq!(thread.join().unwrap(), ["/code", "/code-content"]);
    (attempt, manifest, content)
}
fn message(error: Error) -> String {
    error.to_string()
}
/// What the server sends the gateway for one source.
fn frame(manifest: &CodeManifest, content: &[u8]) -> Vec<u8> {
    let listing = serde_json::to_vec(manifest).unwrap();
    let mut frame = (listing.len() as u32).to_be_bytes().to_vec();
    frame.extend_from_slice(&listing);
    frame.extend_from_slice(content);
    frame
}
#[test]
fn shared_code_is_received_once_proven_and_reused_by_every_job() {
    let temp = tempfile::tempdir().unwrap();
    let parent = temp.path().join("delivered/code");
    let (manifest, content) = train();
    let source = manifest.source_id.clone();
    assert!(!check_shared(&parent, &source).unwrap());
    let reused = receive_shared(&parent, &source, &mut &frame(&manifest, &content)[..]).unwrap();
    assert!(!reused);
    assert!(check_shared(&parent, &source).unwrap());
    let workdir = parent.join(&source).join(CODE);
    assert_eq!(
        fs::read(workdir.join("train.py")).unwrap(),
        b"print('one')\n"
    );
    let mode = |path: &str| {
        fs::metadata(workdir.join(path))
            .unwrap()
            .permissions()
            .mode()
            & 0o777
    };
    assert_eq!(mode("train.py"), 0o400);
    assert_eq!(mode("."), 0o500);
    require_shared(&workdir, &source, true).unwrap();
    require_shared(&workdir, &source, false).unwrap();
    // A second receipt proves the copy and writes nothing, whatever it is sent.
    assert!(receive_shared(&parent, &source, &mut &b"anything"[..]).unwrap());
    // A working directory that is not this source's tree is no delivered code.
    assert!(require_shared(&parent.join(&source), &source, true).is_err());
    let (other, _) = source_of_one();
    assert!(require_shared(&workdir, &other.source_id, true).is_err());
}
fn source_of_one() -> (CodeManifest, Vec<u8>) {
    source(&[("one.py", &b"1\n"[..], false)])
}
#[test]
fn a_tampered_shared_file_is_named_and_refused_and_never_overwritten() {
    let temp = tempfile::tempdir().unwrap();
    let parent = temp.path().join("code");
    let (manifest, content) = train();
    let source = manifest.source_id.clone();
    // Changed on the way: nothing is proven, and the next receipt starts over.
    let mut tampered = content.clone();
    tampered["#!/bin/sh\n".len()] ^= 1;
    let refused = message(
        receive_shared(&parent, &source, &mut &frame(&manifest, &tampered)[..]).unwrap_err(),
    );
    assert!(refused.contains("code file src/model/net.py"), "{refused}");
    assert!(!check_shared(&parent, &source).unwrap());
    receive_shared(&parent, &source, &mut &frame(&manifest, &content)[..]).unwrap();
    // Changed after it was proven, keeping its size: every check that hashes refuses
    // it by name, and receiving it again does not repair it.
    let workdir = parent.join(&source).join(CODE);
    let file = workdir.join("train.py");
    fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(&file, b"print('two')\n").unwrap();
    fs::set_permissions(&file, fs::Permissions::from_mode(0o400)).unwrap();
    let refused = message(check_shared(&parent, &source).unwrap_err());
    assert!(refused.contains("code file train.py"), "{refused}");
    let refused = message(require_shared(&workdir, &source, true).unwrap_err());
    assert!(refused.contains("code file train.py"), "{refused}");
    assert!(refused.contains("training was not started"), "{refused}");
    require_shared(&workdir, &source, false).unwrap();
    assert!(receive_shared(&parent, &source, &mut &frame(&manifest, &content)[..]).is_err());
    assert_eq!(fs::read(&file).unwrap(), b"print('two')\n");
    // A short or a long content is refused as well.
    let other = temp.path().join("other");
    let short = frame(&manifest, &content[..content.len() - 1]);
    assert!(receive_shared(&other, &source, &mut &short[..]).is_err());
    let mut long = frame(&manifest, &content);
    long.push(b'x');
    assert!(receive_shared(&other, &source, &mut &long[..]).is_err());
    assert!(!check_shared(&other, &source).unwrap());
}
#[test]
fn a_delivered_tree_is_exact_sealed_and_reused_without_asking_again() {
    let temp = tempfile::tempdir().unwrap();
    let (attempt, manifest, _) = delivered(&temp);
    let code = attempt.join("code");
    assert_eq!(
        fs::read(code.join("src/model/net.py")).unwrap(),
        b"layers = 2\n"
    );
    let mode = |path: &str| fs::metadata(code.join(path)).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode("train.py"), 0o400);
    assert_eq!(mode("run.sh"), 0o500);
    assert_eq!(mode("src/model"), 0o500);
    assert_eq!(mode("."), 0o500);
    // Nothing listens here, so a repeat that needed the server would fail.
    deliver_with("http://127.0.0.1:1", &attempt, &manifest.source_id).unwrap();
}
#[test]
fn a_file_changed_in_transit_is_named_and_leaves_nothing_proven() {
    let temp = tempfile::tempdir().unwrap();
    let attempt = temp.path().join("attempt");
    fs::create_dir(&attempt).unwrap();
    let (manifest, content) = train();
    let mut tampered = content.clone();
    // run.sh, then src/model/net.py, then train.py: the listing's order.
    let at = "#!/bin/sh\n".len();
    tampered[at] ^= 1;
    let (url, thread) = server(vec![
        (200, serde_json::to_vec(&manifest).unwrap()),
        (200, tampered),
    ]);
    let refused = message(deliver_with(&url, &attempt, &manifest.source_id).unwrap_err());
    assert!(refused.contains("code file src/model/net.py"), "{refused}");
    assert!(refused.contains("training was not started"), "{refused}");
    assert_eq!(thread.join().unwrap().len(), 2);
    assert!(!attempt.join(MANIFEST).exists());
    // Nothing was proven, so the next run of this Attempt may fetch it again.
    let (url, thread) = server(vec![
        (200, serde_json::to_vec(&manifest).unwrap()),
        (200, content),
    ]);
    deliver_with(&url, &attempt, &manifest.source_id).unwrap();
    thread.join().unwrap();
    assert!(attempt.join(MANIFEST).exists());
}
#[test]
fn a_proven_tree_changed_later_is_refused_by_name_and_never_overwritten() {
    let temp = tempfile::tempdir().unwrap();
    let (attempt, manifest, _) = delivered(&temp);
    let file = attempt.join("code/train.py");
    fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(&file, b"print('two')\n").unwrap();
    let refused =
        message(deliver_with("http://127.0.0.1:1", &attempt, &manifest.source_id).unwrap_err());
    assert!(refused.contains("code file train.py"), "{refused}");
    fs::set_permissions(&file, fs::Permissions::from_mode(0o400)).unwrap();
    let refused =
        message(deliver_with("http://127.0.0.1:1", &attempt, &manifest.source_id).unwrap_err());
    assert!(refused.contains("code file train.py"), "{refused}");
    assert_eq!(fs::read(&file).unwrap(), b"print('two')\n");
}
#[test]
fn an_added_file_or_a_writable_directory_is_refused_by_name() {
    let temp = tempfile::tempdir().unwrap();
    let (attempt, manifest, _) = delivered(&temp);
    let code = attempt.join("code");
    let mode = |bits| fs::set_permissions(&code, fs::Permissions::from_mode(bits)).unwrap();
    mode(0o700);
    let refused =
        message(deliver_with("http://127.0.0.1:1", &attempt, &manifest.source_id).unwrap_err());
    assert!(refused.contains("code directory code"), "{refused}");
    fs::write(code.join("extra.py"), b"").unwrap();
    mode(0o500);
    let refused =
        message(deliver_with("http://127.0.0.1:1", &attempt, &manifest.source_id).unwrap_err());
    assert!(refused.contains("code file extra.py"), "{refused}");
}
#[test]
fn a_listing_altered_with_its_files_still_fails_the_source_identity() {
    let temp = tempfile::tempdir().unwrap();
    let attempt = temp.path().join("attempt");
    fs::create_dir(&attempt).unwrap();
    let (frozen, _) = train();
    let (other, content) = source(&[("train.py", &b"print('forged')\n"[..], false)]);
    let mut forged = other.clone();
    forged.source_id = frozen.source_id.clone();
    let (url, thread) = server(vec![
        (200, serde_json::to_vec(&forged).unwrap()),
        (200, content),
    ]);
    let refused = message(deliver_with(&url, &attempt, &frozen.source_id).unwrap_err());
    assert!(refused.contains(&other.source_id), "{refused}");
    assert!(refused.contains(&frozen.source_id), "{refused}");
    thread.join().unwrap();
    assert!(!attempt.join(MANIFEST).exists());
}
#[test]
fn a_passing_failure_is_tried_again_and_a_refusal_is_not() {
    let temp = tempfile::tempdir().unwrap();
    let attempt = temp.path().join("attempt");
    fs::create_dir(&attempt).unwrap();
    let (manifest, content) = train();
    let (url, thread) = server(vec![(401, Vec::new())]);
    let refused = message(deliver_with(&url, &attempt, &manifest.source_id).unwrap_err());
    assert!(refused.contains("HTTP 401"), "{refused}");
    assert_eq!(thread.join().unwrap(), ["/code"]);
    // A short body and a busy server each cost one more read, and nothing partial stays.
    let (url, thread) = server(vec![
        (503, Vec::new()),
        (200, serde_json::to_vec(&manifest).unwrap()),
        (200, content[..3].to_vec()),
        (200, content),
    ]);
    deliver_with(&url, &attempt, &manifest.source_id).unwrap();
    assert_eq!(
        thread.join().unwrap(),
        ["/code", "/code", "/code-content", "/code-content"]
    );
}
