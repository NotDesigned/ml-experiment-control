//! Attempts that a crash left half done.
use super::*;

impl ModelAttempt {
    /// The server stopped right after it claimed the submission, this many hours ago. With
    /// `sent` the scheduler has the job.
    pub(crate) fn cut_off(hours: u64, sent: bool) -> Self {
        let fixture = managed_fixture("exit 0");
        let service = fixture.service("ledger", true);
        let text = |at: time::OffsetDateTime| {
            at.format(&time::format_description::well_known::Rfc3339)
                .unwrap()
        };
        let claimed = time::OffsetDateTime::now_utc() - Duration::from_secs(hours * 3600);
        let (now, expires) = (text(claimed), text(claimed + Duration::from_secs(3600)));
        let context = Context {
            now: &now,
            expires: &expires,
            transition_id: "00000000000000000000000000000001",
        };
        service
            .prepare("demo", "train", approval(), context)
            .unwrap();
        let prepared = fixture.prepared();
        fixture.tools(&prepared);
        let id = prepared.plan["action_id"].as_str().unwrap();
        crate::operations::Store::open_existing(fixture.settings.registry_root.join("actions"))
            .unwrap()
            .claim(
                id,
                &format!("EXECUTE {id}"),
                &FrozenFiles {
                    execution_campaign_sha256: Some(prepared.binding.run_sha256.clone()),
                    execution_manifest_sha256: Some(
                        prepared.request.intent().manifest_sha256.clone(),
                    ),
                },
                crate::operations::ClaimContext {
                    now: &now,
                    transition_id: "00000000000000000000000000000002",
                    pid: 123,
                    reason: "",
                },
            )
            .unwrap();
        if sent {
            let ssh = config(fixture.root.path(), "ledger");
            let submit = Request::submit(prepared.request.intent().clone()).unwrap();
            for request in [&prepared.request, &submit] {
                let outcome = call(&ssh, request, &AtomicBool::new(false)).unwrap();
                assert!(matches!(outcome, CallOutcome::Receipt { .. }));
            }
        }
        Self { fixture, prepared }
    }

    /// Prepare another Run, then lose its Action, or let a later release write its slot.
    pub(crate) fn break_another(&self, unreadable: bool) {
        let service = self
            .fixture
            .service("ledger", true)
            .with_run_creation(true)
            .unwrap();
        service
            .create_run("demo", creation_request(&self.fixture), NOW)
            .unwrap();
        let other = service
            .prepare("demo", "created", approval(), context(2))
            .unwrap();
        let registry = &self.fixture.settings.registry_root;
        if unreadable {
            let slot = native::attempt_slot("demo", "created", "attempt-001").unwrap();
            let slots = registry.join("submissions/slots");
            fs::write(slots.join(format!("{slot}.json")), b"{\"later\":1}").unwrap();
        } else {
            let id = other["submission_id"].as_str().unwrap();
            fs::remove_dir_all(registry.join("actions").join(id)).unwrap();
        }
    }

    pub(crate) fn sbatch_calls(&self) -> usize {
        fs::read_to_string(self.fixture.root.path().join("sbatch-calls"))
            .unwrap_or_default()
            .lines()
            .count()
    }
}
