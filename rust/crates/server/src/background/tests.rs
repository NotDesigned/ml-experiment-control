use super::*;
use ml_exp_io::directory::{Directory, LockOptions};
use std::{cell::Cell, collections::VecDeque, ffi::OsStr, io::ErrorKind};

#[derive(Default)]
struct Script {
    discoveries: u32,
    answers: VecDeque<Option<BTreeSet<String>>>,
    samples: Vec<(String, Phase)>,
    busy: bool,
    hold_until_stopped: bool,
    saw_stop: bool,
    started: bool,
    stopped: bool,
}
#[derive(Clone, Default)]
struct Fake(Arc<Mutex<Script>>);
impl Fake {
    fn script(&self) -> std::sync::MutexGuard<'_, Script> {
        self.0.lock().unwrap()
    }
    fn answering(answers: Vec<Option<BTreeSet<String>>>) -> Self {
        let fake = Self::default();
        fake.script().answers = answers.into();
        fake
    }
}
impl Polled for Fake {
    fn discover(&self) -> Option<BTreeSet<String>> {
        let mut script = self.script();
        script.discoveries += 1;
        script.answers.pop_front().flatten()
    }
    fn sample(&self, action: &str, phase: Phase, stop: &AtomicBool) -> Sample {
        let (busy, hold) = {
            let mut script = self.script();
            script.samples.push((action.into(), phase));
            (script.busy, script.hold_until_stopped)
        };
        let deadline = Instant::now() + Duration::from_secs(30);
        while hold && !stop.load(Ordering::Relaxed) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        self.script().saw_stop = stop.load(Ordering::Relaxed);
        if busy { Sample::Busy } else { Sample::Done }
    }
    fn started(&self) {
        self.script().started = true;
    }
    fn stopped(&self) {
        self.script().stopped = true;
    }
}

fn policy() -> Policy {
    Policy {
        enabled: true,
        ..Default::default()
    }
}
fn one(action: &str) -> BTreeSet<String> {
    BTreeSet::from([action.to_owned()])
}
/// Steps once per simulated second, over `seconds`, as the thread would.
fn walk(cycle: &mut Cycle, fake: &Fake, seconds: std::ops::Range<u64>) {
    let clock = Cell::new(0);
    for second in seconds {
        clock.set(second);
        cycle.step(fake, &|| clock.get(), &AtomicBool::new(false));
    }
}
fn wait_for(fake: &Fake, reached: impl Fn(&Script) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !reached(&fake.script()) {
        assert!(
            Instant::now() < deadline,
            "the observer thread never got there"
        );
        thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn candidates_are_discovered_again_every_30_seconds() {
    let fake = Fake::default();
    let mut cycle = Cycle::new(policy());
    walk(&mut cycle, &fake, 0..30);
    assert_eq!(fake.script().discoveries, 1);
    walk(&mut cycle, &fake, 30..60);
    assert_eq!(fake.script().discoveries, 2);
    walk(&mut cycle, &fake, 60..61);
    assert_eq!(fake.script().discoveries, 3);
}

#[test]
fn slow_discovery_waits_full_interval_after_completion_before_rediscovering() {
    struct SlowDiscover(
        Arc<std::sync::atomic::AtomicU64>,
        Arc<std::sync::atomic::AtomicU64>,
    );
    impl Polled for SlowDiscover {
        fn discover(&self) -> Option<BTreeSet<String>> {
            self.1.fetch_add(1, Ordering::Relaxed);
            // Simulate a 45s discovery (> REDISCOVER_SECONDS = 30s).
            self.0.fetch_add(45, Ordering::Relaxed);
            Some(one("a"))
        }
        fn sample(&self, _: &str, _: Phase, _: &AtomicBool) -> Sample {
            Sample::Done
        }
    }
    let clock = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let discoveries = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let polled = SlowDiscover(clock.clone(), discoveries.clone());
    let mut cycle = Cycle::new(policy());
    let stop = AtomicBool::new(false);
    // Step at t=0: discover runs (clock becomes 45), next discover_at = 75.
    cycle.step(&polled, &|| clock.load(Ordering::Relaxed), &stop);
    assert_eq!(discoveries.load(Ordering::Relaxed), 1);
    assert_eq!(clock.load(Ordering::Relaxed), 45);
    // Stepping through t=46..74 must NOT rediscover.
    for t in 46..75 {
        clock.store(t, Ordering::Relaxed);
        cycle.step(&polled, &|| clock.load(Ordering::Relaxed), &stop);
    }
    assert_eq!(discoveries.load(Ordering::Relaxed), 1);
    // At t=75, rediscovery fires.
    clock.store(75, Ordering::Relaxed);
    cycle.step(&polled, &|| clock.load(Ordering::Relaxed), &stop);
    assert_eq!(discoveries.load(Ordering::Relaxed), 2);
}

#[test]
fn a_failed_discovery_keeps_the_old_candidates_and_a_good_one_replaces_them() {
    let fake = Fake::answering(vec![Some(one("a")), None, Some(BTreeSet::new())]);
    let mut cycle = Cycle::new(policy());
    walk(&mut cycle, &fake, 0..30);
    let before = fake.script().samples.len();
    assert!(before > 0);
    walk(&mut cycle, &fake, 30..60);
    let during = fake.script().samples.len();
    assert_eq!(fake.script().discoveries, 2);
    assert!(during > before, "None must not drop the known candidate");
    walk(&mut cycle, &fake, 60..120);
    assert_eq!(fake.script().samples.len(), during);
}

#[test]
fn worker_follow_up_precedes_the_next_job_without_starving_it() {
    struct Terminal(Mutex<Vec<(String, Phase)>>);
    impl Polled for Terminal {
        fn discover(&self) -> Option<BTreeSet<String>> {
            Some(BTreeSet::from(["a".into(), "b".into()]))
        }
        fn sample(&self, action: &str, phase: Phase, _: &AtomicBool) -> Sample {
            self.0.lock().unwrap().push((action.into(), phase));
            if phase == Phase::Scheduler {
                Sample::WorkerNext
            } else {
                Sample::Done
            }
        }
    }
    let backend = Terminal(Mutex::default());
    let mut cycle = Cycle::new(policy());
    for t in 0..3 {
        cycle.step(&backend, &|| t, &AtomicBool::new(false));
    }
    assert_eq!(
        backend.0.into_inner().unwrap(),
        vec![
            ("a".into(), Phase::Scheduler),
            ("a".into(), Phase::Worker),
            ("b".into(), Phase::Scheduler)
        ]
    );
}

#[test]
fn phases_rotate_on_a_result_and_stay_put_while_busy() {
    let fake = Fake::answering(vec![Some(one("a"))]);
    let mut cycle = Cycle::new(policy());
    fake.script().busy = true;
    walk(&mut cycle, &fake, 0..3);
    fake.script().busy = false;
    walk(&mut cycle, &fake, 3..6);
    let phases: Vec<Phase> = fake.script().samples.iter().map(|s| s.1).collect();
    assert_eq!(
        phases,
        [
            Phase::Scheduler,
            Phase::Scheduler,
            Phase::Scheduler,
            Phase::Scheduler,
            Phase::Worker,
            Phase::History
        ]
    );
}

#[test]
fn a_disabled_policy_still_discovers_but_never_samples() {
    let fake = Fake::answering(vec![Some(one("a"))]);
    let mut cycle = Cycle::new(Policy::default());
    walk(&mut cycle, &fake, 0..31);
    assert_eq!(fake.script().discoveries, 2);
    assert!(fake.script().samples.is_empty());
}

#[test]
fn dropping_the_worker_stops_a_held_sample_and_only_then_frees_the_leader() {
    let temp = tempfile::tempdir().unwrap();
    let directory = Directory::open(temp.path(), false).unwrap();
    let name = OsStr::new(".observer.lock");
    let lock = || {
        directory.lock(
            name,
            LockOptions {
                create: true,
                ..Default::default()
            },
        )
    };
    let fake = Fake::answering(vec![Some(one("a"))]);
    fake.script().hold_until_stopped = true;
    let worker = observe("test-observer", fake.clone(), policy(), lock().unwrap()).unwrap();
    wait_for(&fake, |script| !script.samples.is_empty());
    assert!(fake.script().started);
    assert!(!fake.script().stopped);
    assert_eq!(lock().unwrap_err().kind(), ErrorKind::WouldBlock);
    drop(worker);
    assert!(fake.script().saw_stop);
    assert!(fake.script().stopped);
    lock().unwrap();
}

/// Without the wake, each drop would wait out most of a one-second pause.
#[test]
fn dropping_a_worker_wakes_it_instead_of_waiting_out_its_pause() {
    let begun = Instant::now();
    for _ in 0..5 {
        let (sender, receiver) = std::sync::mpsc::channel();
        let worker = Worker::spawn("test-worker", move |stop| {
            sender.send(stop.requested()).unwrap();
            while stop.pause() {}
            sender.send(stop.requested()).unwrap();
        })
        .unwrap();
        assert!(!receiver.recv().unwrap());
        thread::sleep(Duration::from_millis(50));
        drop(worker);
        assert!(receiver.recv().unwrap());
    }
    assert!(begun.elapsed() < Duration::from_secs(3));
}
