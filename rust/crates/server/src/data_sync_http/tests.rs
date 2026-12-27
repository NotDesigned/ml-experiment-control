//! Which destinations a sync may replace.
use super::*;

/// Runs the start of the download script, which decides before it fetches anything.
fn check(dst: &std::path::Path, replace: bool) -> std::process::Output {
    let config = json!({"dst_path": dst, "replace": replace, "get_urls": {}, "check_only": true});
    std::process::Command::new("python3")
        .args(["-c", DOWNLOAD_TAR_CHUNKS_PY, &config.to_string()])
        .output()
        .unwrap()
}

#[test]
fn a_directory_with_files_is_replaced_only_when_it_is_the_datasets_own() {
    let temp = tempfile::tempdir().unwrap();
    let other = temp.path().join("other");
    assert!(check(&other, false).status.success());
    std::fs::create_dir(&other).unwrap();
    assert!(check(&other, false).status.success());
    std::fs::write(other.join("mine.txt"), "x").unwrap();
    let refused = check(&other, false);
    assert!(!refused.status.success());
    let text = String::from_utf8_lossy(&refused.stderr);
    assert!(text.contains("already holds files"), "{text}");
    assert!(check(&other, true).status.success());
    assert!(other.join("mine.txt").is_file());
}

#[test]
fn a_destination_is_absolute_and_never_climbs() {
    for (path, good) in [
        ("/mnt/data/set", true),
        ("/", false),
        ("data/set", false),
        ("/mnt/../etc", false),
        ("", false),
    ] {
        assert_eq!(plain_absolute(path), good, "{path}");
    }
}

#[test]
fn pai_sync_requires_a_directory_inside_the_download_jobs_writable_mount() {
    let mounts = [
        json!({"MountPath":"/volume", "MountAccess":"RW"}),
        json!({"MountPath":"/reference", "MountAccess":"RO"}),
        json!({"MountPath":"/volume/catalog", "MountAccess":"RO"}),
    ];
    for dst in [
        "/unmounted/datasets/sample",
        "/reference/sample",
        "/volume/catalog/sample",
        "/volume-copy/sample",
        "/volume",
        "/volume/",
        "/volume/.",
        "/volume/../outside",
        "//volume/sample",
    ] {
        let error = pai_destination_mount(dst, &mounts).unwrap_err();
        assert_eq!(error.status, 422, "{dst}");
        assert_eq!(error.code, "INVALID_DATA_SYNC_REQUEST");
    }
    let dst = "/volume/datasets/sample";
    assert!(pai_destination_mount(dst, &[]).is_err());
    assert_eq!(pai_destination_mount(dst, &mounts).unwrap(), "/volume");
}

/// Writes a tree with a dangling link as one tar part with its manifest.
const PACK_PY: &str = r#"
import hashlib, json, os, pathlib, sys, tarfile
top = pathlib.Path(sys.argv[1]); src = top / "src"; (src / "logs").mkdir(parents=True)
(src / "logs" / "model.bin").write_bytes(bytes(range(256)) * 400)
os.symlink("/only/on/the/other/cluster", src / "latest")
with tarfile.open(top / "part_000", "w") as tf:
    for entry in sorted(src.iterdir()): tf.add(entry, arcname=entry.name)
part = (top / "part_000").read_bytes()
(top / "manifest.json").write_text(json.dumps({"parts": [
    {"name": "part_000", "bytes": len(part), "sha256": hashlib.sha256(part).hexdigest()}]}))
print(sys.executable)
"#;

/// Serves the files of `top`. The first answer for a part breaks off in the middle.
fn serve(top: std::path::PathBuf, requests: usize) -> (u16, std::thread::JoinHandle<Vec<String>>) {
    use std::io::{BufRead, BufReader, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let worker = std::thread::spawn(move || {
        let mut seen = Vec::new();
        for _ in 0..requests {
            let (mut socket, _) = listener.accept().unwrap();
            let head: Vec<_> = BufReader::new(socket.try_clone().unwrap())
                .lines()
                .map(Result::unwrap)
                .take_while(|line| !line.is_empty())
                .collect();
            let name = head[0].split_whitespace().nth(1).unwrap()[1..].to_owned();
            let from = head.iter().find_map(|line| {
                let line = line.to_ascii_lowercase();
                let range = line.strip_prefix("range: bytes=")?;
                Some(range.trim_end_matches('-').parse::<usize>().unwrap())
            });
            let bytes = std::fs::read(top.join(&name)).unwrap();
            let body = &bytes[from.unwrap_or(0)..];
            let status = if from.is_some() { 206 } else { 200 };
            write!(
                socket,
                "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .unwrap();
            let broken = name.starts_with("part") && from.is_none();
            let sent = if broken { body.len() / 2 } else { body.len() };
            socket.write_all(&body[..sent]).unwrap();
            seen.push(format!("{name} {}", from.is_some()));
        }
        seen
    });
    (port, worker)
}

#[test]
fn a_download_needs_only_python_resumes_a_broken_part_and_keeps_links() {
    let temp = tempfile::tempdir().unwrap();
    let packed = std::process::Command::new("python3")
        .args(["-c", PACK_PY, temp.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert!(packed.status.success());
    let python = String::from_utf8(packed.stdout).unwrap();
    let (port, server) = serve(temp.path().to_owned(), 3);
    let url = |name: &str| format!("http://127.0.0.1:{port}/{name}");
    let dst = temp.path().join("out/set");
    let config = json!({"dst_path": dst, "replace": false, "sync_id": "0123456789abcdef",
        "get_urls": {"manifest.json": url("manifest.json"), "part_000": url("part_000")}});
    // An image for Python programs often has no curl and nothing else on its PATH.
    let output = std::process::Command::new(python.trim())
        .args(["-c", DOWNLOAD_TAR_CHUNKS_PY, &config.to_string()])
        .env_clear()
        .env("PATH", "")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{text}");
    let requests = server.join().unwrap();
    assert_eq!(
        requests,
        ["manifest.json false", "part_000 false", "part_000 true"]
    );
    let model = std::fs::read(dst.join("logs/model.bin")).unwrap();
    assert_eq!(
        model,
        std::fs::read(temp.path().join("src/logs/model.bin")).unwrap()
    );
    assert!(
        std::fs::symlink_metadata(dst.join("latest"))
            .unwrap()
            .is_symlink()
    );
    let left: Vec<_> = std::fs::read_dir(dst.parent().unwrap()).unwrap().collect();
    assert_eq!(left.len(), 1, "no staging directory stays");
}
