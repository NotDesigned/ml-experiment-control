//! What a drain and a stop do to the processes behind the first one.
use super::*;

/// The end of each script, so that a failed test leaves nothing behind for long.
const WORK: &str = "\ni=0; while [ $i -lt 1000 ]; do sleep 0.02; i=$((i+1)); done; exit 1\n";

enum Ask {
    Drain,
    Stop,
}

/// Run `argv`, and ask once the script says that it is ready.
fn asked(root: &Path, argv: &[&str], ask: Ask, termination_grace: Duration) -> Outcome {
    let argv: Vec<String> = argv.iter().map(|word| word.to_string()).collect();
    let drain = Arc::new(AtomicBool::new(false));
    let cancelled = AtomicBool::new(false);
    let deadline = Instant::now() + Duration::from_secs(20);
    thread::scope(|scope| {
        scope.spawn(|| {
            while !root.join("ready").exists() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(2));
            }
            match ask {
                Ask::Drain => drain.store(true, Ordering::Relaxed),
                Ask::Stop => cancelled.store(true, Ordering::Relaxed),
            }
        });
        execute_with_hooks(
            Request {
                argv: &argv,
                cwd: root,
                environment: Environment::Replace(&BTreeMap::from([(
                    "PATH".into(),
                    "/usr/bin:/bin".into(),
                )])),
                stdin: Input::Null,
                stdout: Capture::Memory { limit: 1024 },
                stderr: Capture::Memory { limit: 1024 },
                deadline,
                termination_grace,
                drain_grace: Duration::from_secs(5),
                cancelled: &cancelled,
            },
            ExecutionHooks {
                drain_requested: Some(Arc::clone(&drain)),
                ..Default::default()
            },
        )
        .unwrap()
    })
}

/// Saves on SIGUSR1, and records whether the process that started it was still there then.
fn trainer(root: &Path) {
    let script = "parent=$PPID\n\
        trap 'sleep 0.3; read -r a b c now rest < /proc/$$/stat; echo $parent $now > saved; exit 99' USR1\n\
        echo ready > ready";
    fs::write(root.join("trainer.sh"), format!("{script}{WORK}")).unwrap();
}

#[test]
fn a_drain_waits_for_the_trainer_behind_a_shell_and_runs_no_further_command() {
    let root = tempfile::tempdir().unwrap();
    trainer(root.path());
    let result = asked(
        root.path(),
        &["/bin/sh", "-c", "sh trainer.sh; echo next > next"],
        Ask::Drain,
        Duration::from_millis(50),
    );
    assert!(root.path().join("saved").exists(), "{result:?}");
    assert!(!root.path().join("next").exists());
    // A continuation is decided from this end.
    assert_eq!(result.termination_signal, Some(libc::SIGUSR1));
    assert!(!result.timed_out && result.failure.is_none(), "{result:?}");
}

#[test]
fn a_drain_reaches_a_rank_in_its_own_session_and_keeps_its_launcher_until_it_has_saved() {
    let root = tempfile::tempdir().unwrap();
    trainer(root.path());
    let result = asked(
        root.path(),
        &["timeout", "60", "setsid", "sh", "trainer.sh"],
        Ask::Drain,
        Duration::from_millis(50),
    );
    let saved = fs::read_to_string(root.path().join("saved")).unwrap();
    let (parent, while_saving) = saved.trim().split_once(' ').unwrap();
    assert_eq!(parent, while_saving);
    assert!(
        result.exit_code == Some(99) || result.termination_signal == Some(libc::SIGUSR1),
        "{result:?}"
    );
    assert!(!result.timed_out && result.failure.is_none(), "{result:?}");
}

#[test]
fn a_program_that_does_not_know_the_signal_dies_of_it_only_after_asking_for_a_drain_grace() {
    let root = tempfile::tempdir().unwrap();
    for (lead, exit_code, signal) in [
        (None, Some(0), None),
        (Some(Duration::from_millis(1)), None, Some(libc::SIGUSR1)),
    ] {
        let result = execute_with_hooks(
            Request {
                argv: &shell("exec sleep 0.3"),
                cwd: root.path(),
                environment: Environment::Inherit(&BTreeMap::new()),
                stdin: Input::Null,
                stdout: Capture::Memory { limit: 10 },
                stderr: Capture::Memory { limit: 10 },
                deadline: Instant::now() + Duration::from_secs(20),
                termination_grace: Duration::from_millis(50),
                drain_grace: Duration::from_millis(50),
                cancelled: &AtomicBool::new(false),
            },
            ExecutionHooks {
                pre_expiry_signal_lead: lead,
                drain_requested: Some(Arc::new(AtomicBool::new(true))),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(result.exit_code, exit_code);
        assert_eq!(result.termination_signal, signal);
    }
}

#[test]
fn a_stop_gives_the_whole_command_its_grace_and_not_only_the_shell_in_front() {
    let root = tempfile::tempdir().unwrap();
    let script = "trap 'sleep 0.3; echo saved > saved; exit 0' TERM\necho ready > ready";
    fs::write(root.path().join("saver.sh"), format!("{script}{WORK}")).unwrap();
    let result = asked(
        root.path(),
        &["/bin/sh", "-c", "sh saver.sh; echo next > next"],
        Ask::Stop,
        Duration::from_secs(10),
    );
    assert!(result.cancelled);
    assert!(root.path().join("saved").exists(), "{result:?}");
    assert!(!root.path().join("next").exists());
}

#[test]
fn a_stop_ends_a_process_that_moved_to_a_session_of_its_own() {
    let root = tempfile::tempdir().unwrap();
    let script = "trap '' TERM\necho $$ > pid\nmv pid ready";
    fs::write(root.path().join("rank.sh"), format!("{script}{WORK}")).unwrap();
    let result = asked(
        root.path(),
        &["timeout", "60", "setsid", "sh", "rank.sh"],
        Ask::Stop,
        Duration::from_millis(200),
    );
    assert!(result.cancelled);
    assert!(result.stdout.complete, "{result:?}");
    let pid = fs::read_to_string(root.path().join("ready")).unwrap();
    let ended = || {
        fs::read_to_string(format!("/proc/{}/stat", pid.trim())).map_or(true, |stat| {
            stat.rsplit_once(')')
                .is_some_and(|(_, fields)| fields.trim_start().starts_with(['Z', 'X']))
        })
    };
    let until = Instant::now() + Duration::from_secs(5);
    while !ended() && Instant::now() < until {
        thread::sleep(Duration::from_millis(5));
    }
    assert!(ended());
}

#[test]
fn a_process_knows_how_long_it_has_been_running() {
    let first = age().unwrap();
    thread::sleep(Duration::from_millis(30));
    let second = age().unwrap();
    assert!(second > first && second < Duration::from_secs(3600));
}
