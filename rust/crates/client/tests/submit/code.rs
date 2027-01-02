//! Code delivered apart from the image.
use super::*;

impl Files {
    pub(super) fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("source");
        std::fs::create_dir(&source).unwrap();
        std::fs::write(source.join("Dockerfile"), format!("FROM {IMAGE}\n")).unwrap();
        std::fs::write(source.join("train.py"), "print('train')\n").unwrap();
        Self { root }
    }
    pub(super) fn spec(&self) -> Spec {
        Spec {
            project: "demo".into(),
            executor: "pai".into(),
            directory: self.root.path().join("source"),
            dockerfile: "Dockerfile".into(),
            command: vec!["python3".into(), "train.py".into()],
            gpus: 1,
            cpus: None,
            memory_gb: None,
            walltime_seconds: 600,
            seed: 0,
            ..Spec::default()
        }
    }
    pub(super) fn run(
        &self,
        fake: &Fake,
        answer: bool,
        asked: &mut Vec<String>,
    ) -> Result<Value, Error> {
        self.drive(fake, answer, asked, false, &mut Vec::new())
    }
    pub(super) fn drive(
        &self,
        fake: &Fake,
        answer: bool,
        asked: &mut Vec<String>,
        follow: bool,
        shown: &mut Vec<String>,
    ) -> Result<Value, Error> {
        submit::run(
            &fake.client(),
            &self.spec(),
            &self.root.path().join("states"),
            Hooks {
                confirm: &mut |summary| {
                    asked.push(summary.to_owned());
                    Ok(answer)
                },
                progress: &mut |line| shown.push(line.to_owned()),
                poll: Duration::from_millis(1),
                deadline: Duration::from_secs(5),
                follow,
                silence: Duration::from_millis(30),
                follow_poll: Duration::from_millis(1),
            },
        )
    }
}

#[test]
fn submit_rejects_an_older_client_before_any_write() {
    let files = Files::new();
    let mut world = World::new();
    world.client_versions = Some(json!({"min":"999.0.0","max":"999.0.0"}));
    let fake = Fake::start(world);
    let mut asked = Vec::new();
    for attempt in 1..=2 {
        let error = files.run(&fake, true, &mut asked).unwrap_err();
        let message = error.to_string();
        assert!(message.starts_with("Client "));
        assert!(message.contains("outside server range 999.0.0..=999.0.0"));
        assert!(message.contains("ml-exp update --version 999.0.0"));
        let doc = ml_exp_client::error_document(&error);
        assert_eq!(doc["error"]["code"], "INCOMPATIBLE_CLIENT_VERSION");
        assert_eq!(doc["error"]["message"], message);
        assert!(doc["error"]["http_status"].is_null());
        assert!(asked.is_empty());
        assert_eq!(fake.count("GET", "/api/health"), attempt);
        assert_eq!(fake.mutations(), 0);
        assert_eq!(fake.requests.lock().unwrap().len(), attempt);
    }
}

/// An update at session start can come before the server's own, and a rollback leaves the
/// client newer for longer.
#[test]
fn a_client_newer_than_the_server_still_submits() {
    let files = Files::new();
    let mut world = World::new();
    world.client_versions = Some(json!({"min":"0.1.0","max":"0.1.1"}));
    let fake = Fake::start(world);
    let value = files.run(&fake, true, &mut Vec::new()).unwrap();
    assert_eq!(value["status"], "VERIFIED");
    assert_eq!(fake.count("POST", "/execute"), 1);
}

#[test]
fn one_command_confirms_once_and_sends_one_job() {
    let files = Files::new();
    let fake = Fake::start(World::new());
    let mut asked = Vec::new();
    let value = files.run(&fake, true, &mut asked).unwrap();
    assert_eq!(value["status"], "VERIFIED");
    assert_eq!(value["submission_id"], ID);
    assert_eq!(value["already_submitted"], false);
    assert_eq!(asked.len(), 1);
    for shown in [
        "pai",
        "python3 train.py",
        "1 GPU",
        "600 seconds",
        "0.17 GPU hours",
        IMAGE,
    ] {
        assert!(asked[0].contains(shown), "{shown}");
    }
    assert_eq!(fake.count("POST", "/execute"), 1);
    assert_eq!(
        fake.execute_request(),
        json!({"confirmation":format!("EXECUTE {ID}"),"reason":"ml-exp submit"})
    );
    let request = fake.prepared_request();
    assert_eq!(request["runtime"]["base_image"], IMAGE);
    assert_eq!(
        request["run"]["resources"],
        json!({"gpus":1,"cpus":8,"memory_gb":32})
    );
    assert_eq!(request["approval"]["max_gpu_hours"], 0.17);
}

impl Files {
    /// A Dockerfile that takes only its dependency file from the directory.
    pub(super) fn dependencies_only(&self) {
        let source = self.root.path().join("source");
        std::fs::write(
            source.join("Dockerfile"),
            format!("FROM {IMAGE}\nCOPY uv.lock /w/\nRUN true\n"),
        )
        .unwrap();
        std::fs::write(source.join("uv.lock"), "locked\n").unwrap();
    }
    pub(super) fn change_the_code(&self) {
        let path = self.root.path().join("source/train.py");
        std::fs::write(path, "print('changed')\n").unwrap();
    }
}

pub(super) fn delivering() -> Fake {
    let mut world = World::new();
    world.code_delivery = true;
    Fake::start(world)
}

pub(super) const ARCHIVE: &str = "/api/source-imports/archive";

#[test]
fn reused_archives_and_lost_preparation_report_no_submission_request() {
    let files = Files::new();
    files.dependencies_only();
    let mut spec = files.spec();
    spec.run_id = Some("train".into());
    let mut world = World::new();
    world.code_delivery = true;
    world.reuse_archives = true;
    world.prepare_never_arrives = true;
    let fake = Fake::start(world);
    let mut shown = Vec::new();
    let result = submit::run(
        &fake.client(),
        &spec,
        &files.root.path().join("states"),
        Hooks {
            progress: &mut |line| shown.push(line.to_owned()),
            ..quiet(&mut |_| Ok(true))
        },
    );
    assert!(result.is_err());
    let error = result.unwrap_err();
    let doc = ml_exp_client::error_document(&error);
    assert_eq!(doc["error"]["status"], "NOT_REQUESTED");
    assert_eq!(doc["error"]["code"], "HTTP_TRANSPORT_FAILED");
    assert_eq!(doc["error"]["project"], "demo");
    assert_eq!(doc["error"]["run_id"], "train");
    assert!(error.to_string().contains("did not request job submission"));
    assert!(error.to_string().contains(&Error::Transport.to_string()));
    assert_eq!(fake.count("POST", "/experiment-preparations"), 1);
    assert!(!fake.world.lock().unwrap().prepared);
    assert_eq!(fake.count("POST", "/auto-submit"), 0);
    assert_eq!(fake.count("POST", "/continue"), 0);
    assert_eq!(fake.count("POST", ARCHIVE), 0);
    assert_eq!(fake.count("POST", "/execute"), 0);
    let hint = shown
        .iter()
        .position(|line| line.contains("ml-exp status demo/train"))
        .unwrap();
    for label in [
        "Code: reused existing",
        "Dockerfile context: reused existing",
    ] {
        assert!(
            shown
                .iter()
                .skip(hint + 1)
                .any(|line| line.starts_with(label))
        );
    }
    assert!(
        !shown
            .iter()
            .any(|line| line.starts_with("Submission verified"))
    );
}

#[test]
fn verification_progress_precedes_job_watching_and_survives_recovery() {
    let files = Files::new();
    let mut spec = files.spec();
    spec.run_id = Some("train".into());
    let states = files.root.path().join("states");
    let delivery = ml_exp_core::slurm::delivery::DispatchPhase::DeliveringCode.label();
    let receipt = format!("Submission verified for demo/train ({ID}).");
    for background in [false, true] {
        let mut world = World::new();
        world.cloud = !background;
        world.delivers_first = background;
        let fake = Fake::start(world);
        for existing in [false, true] {
            let mut shown = Vec::new();
            let value = submit::run(
                &fake.client(),
                &spec,
                &states,
                Hooks {
                    follow: background && !existing,
                    progress: &mut |line| {
                        shown.push(line.to_owned());
                        if line == delivery {
                            let mut world = fake.world.lock().unwrap();
                            world.status = "VERIFIED";
                            world.next_action = "NONE";
                        }
                    },
                    ..quiet(&mut |_| Ok(true))
                },
            )
            .unwrap();
            assert_eq!(value["status"], "VERIFIED");
            assert_eq!(value["already_submitted"], existing);
            assert_eq!(fake.count("POST", "/execute"), 1);
            assert_eq!(shown.iter().filter(|line| *line == &receipt).count(), 1);
            if background && !existing {
                let verified = shown.iter().position(|line| line == &receipt).unwrap();
                assert!(shown[..verified].iter().any(|line| line == delivery));
                assert!(
                    shown[verified + 1..]
                        .iter()
                        .any(|line| line.starts_with("Ctrl-C"))
                );
            }
        }
    }
}

#[test]
fn code_travels_apart_from_what_the_dockerfile_uses() {
    let files = Files::new();
    files.dependencies_only();
    let fake = delivering();
    let mut asked = Vec::new();
    let value = files.run(&fake, true, &mut asked).unwrap();
    assert_eq!(value["status"], "VERIFIED");
    assert!(
        asked[0].contains("will be built if needed from 2 files; 3 code files go with the job"),
        "{}",
        asked[0]
    );
    assert_eq!(fake.count("POST", ARCHIVE), 2);
    let request = fake.prepared_request();
    let code = request["run"]["code_source_id"].as_str().unwrap();
    assert_ne!(request["runtime"]["source_id"], code);
    // The same command again is the same job, and uploads and asks nothing.
    let mutations = fake.mutations();
    let again = files.run(&fake, true, &mut asked).unwrap();
    assert_eq!(again["already_submitted"], true);
    assert_eq!(again["run_id"], value["run_id"]);
    assert_eq!(fake.mutations(), mutations);
    assert_eq!(asked.len(), 1);
}

#[test]
fn changing_only_code_is_a_new_run_of_the_same_environment() {
    let files = Files::new();
    files.dependencies_only();
    let source = files.root.path().join("source");
    let environment = |source: &std::path::Path| {
        let paths = ml_exp_client::sources::pack_directory(source)
            .unwrap()
            .paths;
        let dockerfile = std::fs::read_to_string(source.join("Dockerfile")).unwrap();
        let ml_exp_client::dockerfile::Split::Files(paths) =
            ml_exp_client::dockerfile::split(&dockerfile, "Dockerfile", &paths)
        else {
            panic!("expected only the dependency file")
        };
        ml_exp_client::sources::local_source_id(source, &paths).unwrap()
    };
    let before = environment(&source);
    let first = delivering();
    let one = files.run(&first, true, &mut Vec::new()).unwrap();
    let one_request = first.prepared_request();

    files.change_the_code();
    assert_eq!(environment(&source), before, "the real tree identity");
    let second = delivering();
    let two = files.run(&second, true, &mut Vec::new()).unwrap();
    let two_request = second.prepared_request();

    assert_ne!(one["run_id"], two["run_id"]);
    assert_ne!(one_request["request_id"], two_request["request_id"]);
    assert_ne!(
        one_request["run"]["code_source_id"],
        two_request["run"]["code_source_id"]
    );
    // The Runtime is computed from exactly this, on the client and on the server.
    assert_eq!(one_request["runtime"], two_request["runtime"]);
}

#[test]
fn a_built_environment_is_reported_as_reused_with_nothing_new_to_ask_for() {
    let files = Files::new();
    files.dependencies_only();
    let mut world = World::new();
    world.code_delivery = true;
    world.runtime_ready = true;
    let fake = Fake::start(world);
    let mut asked = Vec::new();
    files.run(&fake, true, &mut asked).unwrap();
    assert!(
        asked[0].contains("environment reused; 3 code files go with the job"),
        "{}",
        asked[0]
    );
    // The same one request as a build: the server sees the Runtime is READY.
    assert_eq!(fake.count("POST", "/experiment-preparations"), 1);
    let path = fake
        .requests
        .lock()
        .unwrap()
        .iter()
        .find(|(_, path, _)| path.contains("/runtimes/"))
        .map(|(_, path, _)| path.clone())
        .unwrap();
    let id = ml_exp_core::cloud::build::Definition {
        source_id: ml_exp_client::sources::local_source_id(
            &files.root.path().join("source"),
            &["Dockerfile".to_owned(), "uv.lock".to_owned()],
        )
        .unwrap(),
        executor: "pai".into(),
        base_image: IMAGE.into(),
        dockerfile: "Dockerfile".into(),
    }
    .id("demo", &format!("sha256:{}", "9".repeat(64)))
    .unwrap();
    assert_eq!(path, format!("/api/projects/demo/runtimes/{id}"));
}

#[test]
fn without_delivery_on_the_executor_the_code_stays_in_the_image() {
    let files = Files::new();
    files.dependencies_only();
    let fake = Fake::start(World::new());
    let mut asked = Vec::new();
    files.run(&fake, true, &mut asked).unwrap();
    assert_eq!(fake.count("POST", ARCHIVE), 1);
    assert!(
        fake.prepared_request()["run"]
            .get("code_source_id")
            .is_none()
    );
    assert!(asked[0].contains("keeps code in the image"), "{}", asked[0]);
    assert!(
        fake.requests
            .lock()
            .unwrap()
            .iter()
            .all(|(_, path, _)| !path.contains("/runtimes/") || path.ends_with("/progress")),
        "with no worker digest there is no Runtime to ask about"
    );
}

#[test]
fn a_dockerfile_that_copies_everything_delivers_nothing_and_says_why() {
    let files = Files::new();
    std::fs::write(
        files.root.path().join("source/Dockerfile"),
        format!("FROM {IMAGE}\nCOPY . /w\n"),
    )
    .unwrap();
    let fake = delivering();
    let mut asked = Vec::new();
    files.run(&fake, true, &mut asked).unwrap();
    assert_eq!(fake.count("POST", ARCHIVE), 1);
    assert!(
        fake.prepared_request()["run"]
            .get("code_source_id")
            .is_none()
    );
    assert!(
        asked[0].contains("copies the whole directory"),
        "{}",
        asked[0]
    );
}

#[test]
fn data_preparation_keeps_its_code_in_the_image() {
    let files = Files::new();
    files.dependencies_only();
    let fake = delivering();
    let mut spec = files.spec();
    spec.extra
        .insert("data_preparation".into(), json!({"script":"train.py"}));
    submit::run(
        &fake.client(),
        &spec,
        &files.root.path().join("states"),
        Hooks {
            confirm: &mut |_| Ok(true),
            progress: &mut |_| {},
            poll: Duration::from_millis(1),
            deadline: Duration::from_secs(5),
            follow: false,
            silence: Duration::from_millis(30),
            follow_poll: Duration::from_millis(1),
        },
    )
    .unwrap();
    assert!(
        fake.prepared_request()["run"]
            .get("code_source_id")
            .is_none()
    );
    assert_eq!(fake.count("POST", ARCHIVE), 1);
}

#[test]
fn the_environment_is_the_same_snapshot_as_the_code() {
    let files = Files::new();
    files.dependencies_only();
    let source = files.root.path().join("source");
    let dockerfile = std::fs::read_to_string(source.join("Dockerfile")).unwrap();
    let whole = ml_exp_client::sources::pack_directory(&source).unwrap();
    let chosen = ["Dockerfile".to_owned(), "uv.lock".to_owned()];
    // An edit after packing cannot reach what the image is built from.
    std::fs::write(source.join("uv.lock"), "edited\n").unwrap();
    let subset =
        ml_exp_client::sources::pack_subset(&whole, &chosen, ("Dockerfile", dockerfile.as_str()))
            .unwrap();
    assert_eq!(subset.paths, chosen);
    let mut found = BTreeMap::new();
    let decoder = flate2::read::GzDecoder::new(&subset.file);
    for entry in tar::Archive::new(decoder).entries().unwrap() {
        let mut entry = entry.unwrap();
        let mut body = String::new();
        entry.read_to_string(&mut body).unwrap();
        found.insert(entry.path().unwrap().to_str().unwrap().to_owned(), body);
    }
    assert_eq!(found["uv.lock"], "locked\n");
    // The same bytes make the same archive as a direct pack, so the upload is reused.
    let direct = files.root.path().join("direct");
    std::fs::create_dir(&direct).unwrap();
    std::fs::write(direct.join("Dockerfile"), &dockerfile).unwrap();
    std::fs::write(direct.join("uv.lock"), "locked\n").unwrap();
    let direct = ml_exp_client::sources::pack_directory(&direct).unwrap();
    assert_eq!(subset.content_sha256, direct.content_sha256);
    assert_eq!(subset.sha256, direct.sha256);
    // A Dockerfile that is not the text it was read as stops the job.
    let refused =
        ml_exp_client::sources::pack_subset(&whole, &chosen, ("Dockerfile", "FROM other\n"))
            .err()
            .unwrap()
            .to_string();
    assert!(refused.contains("changed while preparing"), "{refused}");
}
