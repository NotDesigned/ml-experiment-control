//! A builder that records its requests.
use super::*;

/// A builder that publishes whatever it is asked to, as the real one's reply says, and
/// counts the builds. What a real publisher does with the image only a real build proves.
pub(super) fn fake_builder(socket: &std::path::Path) -> Arc<std::sync::Mutex<Vec<Value>>> {
    use std::io::{BufRead, Read, Write};
    let listener = std::os::unix::net::UnixListener::bind(socket).unwrap();
    let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = requests.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut reader = std::io::BufReader::new(stream.unwrap());
            let mut length = 0;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" {
                    break;
                }
                if let Some(value) = line.strip_prefix("Content-Length: ") {
                    length = value.trim().parse::<usize>().unwrap();
                }
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            let request: Value = serde_json::from_slice(&body).unwrap();
            let reply = json!({"project":request["project"],"runtime_id":request["runtime_id"],
                "available":request["operation"]=="native-verify",
                "source_id":request["source_id"],"recipe":ml_exp_core::cloud::build::CONTRACT,
                "runtime":{"runtime_id":request["runtime_id"],"source_id":request["source_id"],
                    "image":request["base_image"],"source_dir":"/workspace",
                    "worker_path":"/usr/local/bin/ml-exp-worker-rs",
                    "worker_sha256":request["worker_sha256"]}})
            .to_string();
            seen.lock().unwrap().push(request);
            write!(
                reader.get_mut(),
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{}",
                reply.len(),
                reply
            )
            .unwrap();
        }
    });
    requests
}

pub(super) fn digest_of(bytes: &[u8]) -> String {
    ml_exp_core::slurm::helper::sha256_bytes(bytes)
}

/// An upgrade through the real store, identities, Runs and server executable: no rebuild,
/// the Run freezes the new worker, and only its own Attempt can fetch it.
/// A Runtime whose image cannot fetch another worker.
pub(super) fn runtime_built_before(source_id: String, worker_sha256: String) -> Runtime {
    Runtime {
        runtime_id: format!("runtime.{}", "1".repeat(64)),
        source_id,
        image: format!("registry.example/team/code@sha256:{}", "2".repeat(64)),
        source_dir: "/workspace".into(),
        worker_path: "/usr/local/bin/ml-exp-worker-rs".into(),
        worker_sha256,
        prebuilt: false,
        name: None,
        default: false,
    }
}
