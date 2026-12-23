//! Bindings of the project service.
use super::*;

#[test]
fn publication_failure_after_head_replace_is_uncertain_and_explicitly_recoverable() {
    const CHILD_ROOT: &str = "ML_EXPD_SYNTHETIC_REGISTRY_LIMIT_CHILD";
    const TEST: &str =
        "service::publication_failure_after_head_replace_is_uncertain_and_explicitly_recoverable";
    if let Some(root) = std::env::var_os(CHILD_ROOT) {
        // The parent execs this same native Rust test under a small per-file
        // limit. The already-large journal remains readable; the small atomic
        // head write succeeds, and the following append must fail with EFBIG.
        let store = Store::open(Path::new(&root)).unwrap();
        assert!(matches!(
            execute(&store, &action("pause"), 101, 1),
            Err(Error::EffectUncertain)
        ));
        return;
    }
    let (fixture, store) = Fixture::seeded();
    let mut events = store.snapshot(100).unwrap().events;
    events.extend((0..32).map(|n| json!({"event":"NOTE","n":n,"detail":"x".repeat(2048)})));
    let original_journal = journal(&events);
    assert!(original_journal.len() > 64 * 1024);
    write(&fixture.root.join(EVENTS), &original_journal);
    assert!(fs::metadata(fixture.root.join(HEAD)).unwrap().len() < 4096);
    // Constant shell text only establishes a Unix resource limit and signal
    // disposition. The binary and fixture path are separate argv/environment
    // inputs; no test value is interpolated into shell source.
    let output = Command::new("/bin/sh")
        .env_clear()
        .env(CHILD_ROOT, &fixture.root)
        .args([
            "-c",
            "trap '' XFSZ; ulimit -f 16 || exit 90; exec \"$1\" --exact \"$2\" --nocapture",
            "isolated-registry-test",
        ])
        .arg(std::env::current_exe().unwrap())
        .arg(TEST)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let pending_head = fs::read(fixture.root.join(HEAD)).unwrap();
    let head: Value = serde_json::from_slice(&pending_head).unwrap();
    assert_eq!(head["_durability"]["revision"], 2);
    assert_eq!(
        head["_durability"]["last_transition"]["transition_id"],
        transition_id(101)
    );
    assert_eq!(head["projects"][0]["state"], "PAUSED");
    assert_eq!(
        fs::read(fixture.root.join(EVENTS)).unwrap(),
        original_journal
    );
    let pending = Store::open(&fixture.root).unwrap().snapshot(100).unwrap();
    assert_eq!(pending.revision, 2);
    assert!(pending.journal_pending);
    assert_eq!(pending.events, events);
    assert_eq!(fixture.bytes(), (pending_head, original_journal.clone()));
    // The parent did not inherit the child's file limit. An explicit distinct
    // resume transition repairs only the missing audit event, then advances to
    // revision 3. The original PAUSE business transition is never re-executed.
    execute(&store, &action("resume"), 102, 2).unwrap();
    let recovered = Store::open(&fixture.root).unwrap().snapshot(100).unwrap();
    assert_eq!(recovered.revision, 3);
    assert!(!recovered.journal_pending);
    assert_eq!(recovered.projects[0].state, LifecycleState::Active);
    assert_eq!(recovered.events.len(), events.len() + 2);
    assert_eq!(
        recovered.events[events.len()],
        head["_durability"]["last_transition"]
    );
    assert_eq!(
        recovered.events[events.len() + 1]["transition_id"],
        transition_id(102)
    );
    assert_eq!(
        recovered
            .events
            .iter()
            .filter(|event| event["transition_id"] == transition_id(101))
            .count(),
        1
    );
    assert!(
        fs::read(fixture.root.join(EVENTS))
            .unwrap()
            .starts_with(&original_journal)
    );
}

pub(super) struct ServiceFixture {
    pub(super) _temporary: tempfile::TempDir,
    pub(super) registry: PathBuf,
    pub(super) a: PathBuf,
    pub(super) b: PathBuf,
}

impl ServiceFixture {
    pub(super) fn new() -> Self {
        let temporary = tempfile::tempdir().unwrap();
        let registry = temporary.path().join("registry");
        read_config::initialize(&registry).unwrap();
        let a = temporary.path().join("a");
        let b = temporary.path().join("b");
        for path in [&a, &b] {
            private_directory(&path.join("runs"));
            write(
                &path.join("project.json"),
                &encoded(
                    &json!({"schema_version":1,"project":"demo","title":"Synthetic project","run_roots":["runs"]}),
                ),
            );
        }
        Self {
            _temporary: temporary,
            registry,
            a,
            b,
        }
    }
    pub(super) fn settings(&self, project: Option<&Path>) -> read_config::Settings {
        let projects = project.map(|path| json!({"project":"demo","project_file":path.join("project.json"),"run_roots":[path.join("runs")],"runs":[],"discover_runs":false})).into_iter().collect::<Vec<_>>();
        read_config::Settings::from_json(
            &serde_json::to_vec(
                &json!({"schema_version":1,"registry_root":self.registry,"projects":projects}),
            )
            .unwrap(),
        )
        .unwrap()
    }
    pub(super) fn store(&self) -> Store {
        Store::open(&self.registry.join("projects")).unwrap()
    }
    pub(super) fn bytes(&self) -> (Vec<u8>, Vec<u8>) {
        (
            fs::read(self.registry.join("projects").join(HEAD)).unwrap(),
            fs::read(self.registry.join("projects").join(EVENTS)).unwrap(),
        )
    }
}

#[test]
fn restart_cannot_rebind_an_active_name_to_a_different_configured_manifest() {
    let fixture = ServiceFixture::new();
    let settings = fixture.settings(Some(&fixture.a));
    Service::initialize(&settings, NOW, &transition_id(100)).unwrap();
    let service = Service::open(&settings).unwrap();
    assert_eq!(
        service
            .active_projects()
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        ["demo"]
    );
    drop(service);
    let before = fixture.bytes();
    assert!(matches!(
        Service::open(&fixture.settings(Some(&fixture.b))),
        Err(Error::Binding)
    ));
    assert_eq!(fixture.bytes(), before);
    assert!(Service::open(&settings).is_ok());
    let no_longer_approved = Service::open(&fixture.settings(None)).unwrap();
    assert!(no_longer_approved.active_projects().unwrap().is_empty());
    assert_eq!(no_longer_approved.snapshot().unwrap().projects.len(), 1);
}

#[test]
fn unregister_survives_restart_and_configuration_does_not_resurrect_it() {
    let fixture = ServiceFixture::new();
    let settings = fixture.settings(Some(&fixture.a));
    Service::initialize(&settings, NOW, &transition_id(100)).unwrap();
    let service = Service::open(&settings).unwrap();
    let manifest = fixture.a.join("project.json");
    let authored = fs::read(&manifest).unwrap();
    service
        .execute(
            Operation::Unregister {
                project: "demo".into(),
                reason: "operator request".into(),
            },
            NOW,
            &transition_id(101),
            Some(1),
        )
        .unwrap();
    drop(service);
    let before = fixture.bytes();
    let reopened = Service::open(&settings).unwrap();
    assert!(reopened.snapshot().unwrap().projects.is_empty());
    assert!(reopened.active_projects().unwrap().is_empty());
    assert_eq!(reopened.snapshot().unwrap().revision, 2);
    assert!(Service::initialize(&settings, NOW, &transition_id(102)).is_err());
    assert_eq!(fixture.bytes(), before);
    assert_eq!(fs::read(&manifest).unwrap(), authored);
    // Reactivation is a distinct explicit mutation, never an open-time seed.
    reopened
        .register(
            manifest.to_str().unwrap(),
            NOW,
            &transition_id(102),
            Some(2),
        )
        .unwrap();
    assert_eq!(reopened.snapshot().unwrap().revision, 3);
    assert_eq!(
        reopened.snapshot().unwrap().projects[0].project_file,
        manifest.to_str().unwrap()
    );
}

#[test]
fn service_checks_approved_binding_under_the_mutation_lock_and_rejects_register_bypass() {
    let fixture = ServiceFixture::new();
    let settings = fixture.settings(Some(&fixture.a));
    Service::initialize(&settings, NOW, &transition_id(100)).unwrap();
    let service = Service::open(&settings).unwrap();
    let before = fixture.bytes();
    assert!(
        service
            .execute(
                register(&fixture.b.join("project.json")),
                NOW,
                &transition_id(101),
                Some(1)
            )
            .is_err()
    );
    assert_eq!(fixture.bytes(), before);
    let store = fixture.store();
    execute(
        &store,
        &Operation::Unregister {
            project: "demo".into(),
            reason: "explicit test rebind".into(),
        },
        101,
        1,
    )
    .unwrap();
    execute(&store, &register(&fixture.b.join("project.json")), 102, 2).unwrap();
    let before = fixture.bytes();
    assert!(matches!(service.snapshot(), Err(Error::Binding)));
    assert!(matches!(
        service.execute(action("pause"), NOW, &transition_id(103), Some(3)),
        Err(Error::Binding)
    ));
    assert_eq!(fixture.bytes(), before);
    assert_eq!(
        store.snapshot(100).unwrap().projects[0].state,
        LifecycleState::Active
    );
}
