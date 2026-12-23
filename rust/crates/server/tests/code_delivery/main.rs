//! Code delivered apart from the image, through the real store, Action and server
//! executable. Credentials and images are synthetic; no provider call is made.
use ml_exp_core::{
    cloud::{action::Execution, pai, run::Runtime},
    first_submission::native::{Approval, attempt_slot, creation::Request},
    sources::{CodeManifest, MAX_CODE_BYTES, Policy, tree_source_id},
};
use ml_exp_server::{
    backends::cloud::service::{Service, Settings},
    read_config, sources,
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, io::Cursor, os::unix::fs::PermissionsExt, sync::Arc};

mod builder;
mod frozen_code;
mod repair;
mod upgrades;
use builder::{digest_of, fake_builder, runtime_built_before};

const NOW: &str = "2026-10-29T00:00:00Z";

fn private(path: &std::path::Path, value: &Value) {
    ml_exp_io::write_atomic(path, &serde_json::to_vec(value).unwrap(), true).unwrap();
}
fn archive_of(files: &[(&str, &[u8])]) -> Vec<u8> {
    let encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    let mut tar = tar::Builder::new(encoder);
    for (path, body) in files {
        let mut header = tar::Header::new_gnu();
        header.set_size(body.len() as u64);
        header.set_mode(0o400);
        header.set_cksum();
        tar.append_data(&mut header, path, *body).unwrap();
    }
    tar.into_inner().unwrap().finish().unwrap()
}
struct World {
    temp: tempfile::TempDir,
    settings: read_config::Settings,
    sources: Arc<sources::Service>,
}
fn world() -> World {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let registry = temp.path().join("registry");
    read_config::initialize(&registry).unwrap();
    let project = temp.path().join("project.json");
    let runs = temp.path().join("runs");
    fs::create_dir(&runs).unwrap();
    private(
        &project,
        &json!({"schema_version":1,"project":"demo","title":"Fixture","run_roots":["runs"]}),
    );
    let settings = read_config::Settings {
        schema_version: 1,
        registry_root: registry,
        projects_root: None,
        projects: vec![read_config::Project {
            project: "demo".into(),
            project_file: project,
            run_roots: vec![runs],
            runs: Vec::new(),
            discover_runs: None,
        }],
        source_policy: Some(Policy::default()),
    };
    sources::Service::initialize(&settings).unwrap();
    let sources = Arc::new(sources::Service::open(&settings, None).unwrap());
    World {
        temp,
        settings,
        sources,
    }
}
impl World {
    fn publish(&self, files: &[(&str, &[u8])]) -> String {
        let bytes = archive_of(files);
        self.sources
            .publish(
                "demo",
                &mut Cursor::new(&bytes),
                &ml_exp_core::slurm::helper::sha256_bytes(&bytes)[7..],
                NOW,
            )
            .unwrap()["source_id"]
            .as_str()
            .unwrap()
            .to_owned()
    }
    fn runs(&self) -> std::path::PathBuf {
        self.temp.path().join("runs")
    }
}
struct Server(std::process::Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
/// The client's local identity is what the real store computes for its archive, or
/// the question about reuse would be wrong without anyone noticing.
#[test]
fn the_environment_identity_the_client_computes_is_the_one_the_server_publishes() {
    let world = world();
    let directory = world.temp.path().join("repo");
    fs::create_dir_all(directory.join("deps/nested")).unwrap();
    fs::write(directory.join("Dockerfile"), "FROM x\n").unwrap();
    fs::write(directory.join("deps/nested/lock"), "a\n").unwrap();
    fs::write(directory.join("deps/run.sh"), vec![7; 3 * 1024 * 1024]).unwrap();
    fs::set_permissions(
        directory.join("deps/run.sh"),
        fs::Permissions::from_mode(0o755),
    )
    .unwrap();
    fs::write(directory.join("train.py"), "code\n").unwrap();
    let files = vec![
        "Dockerfile".to_owned(),
        "deps/nested/lock".to_owned(),
        "deps/run.sh".to_owned(),
    ];
    let whole = ml_exp_client::sources::pack_directory(&directory).unwrap();
    let packed =
        ml_exp_client::sources::pack_subset(&whole, &files, ("Dockerfile", "FROM x\n")).unwrap();
    assert_eq!(packed.paths, files);
    let mut bytes = Vec::new();
    std::io::Read::read_to_end(&mut &packed.file, &mut bytes).unwrap();
    let published = world
        .sources
        .publish("demo", &mut Cursor::new(&bytes), &packed.sha256, NOW)
        .unwrap();
    assert_eq!(
        published["source_id"],
        ml_exp_client::sources::local_source_id(&directory, &files).unwrap()
    );
}
