use super::*;
use serde_json::json;
use std::sync::mpsc::{Sender, channel};

fn fleet(most: u32) -> Fleet {
    Fleet::new("test", &["pool".into()], most, 0, &Arc::default())
}

/// Rent a machine that lasts until the returned sender is dropped.
fn start(fleet: &mut Fleet, name: &str) -> Sender<()> {
    let (end, ended) = channel();
    fleet.start(name.into(), "pool".into(), move |_, _| {
        let _ = ended.recv();
        Ok(())
    });
    end
}

fn job(id: &str, gpus: u32) -> Value {
    json!({"job_id":id,"run":format!("demo/{id}"),"gpus":gpus,"cpus":8,"memory_gb":32})
}

fn session(machine: &str, jobs: &[&str]) -> Value {
    json!({"labels":{"machine":machine},"sdk_ready":true,"active_jobs":jobs})
}

fn agents(queue: &[Value], sessions: &[Value]) -> Value {
    json!({"agents":[
        {"executor_id":"another","queue":[job("foreign", 1)],"sessions":[]},
        {"executor_id":"pool","max_sessions":4,"draining":false,"queue":queue,"sessions":sessions},
    ]})
}

/// Poll until the fleet has noticed that every machine ended.
fn settle(fleet: &mut Fleet, reply: &Value) {
    let end = Instant::now() + Duration::from_secs(10);
    while fleet.active() > 0 {
        assert!(Instant::now() < end, "the machine did not end");
        fleet.wanted(reply);
        thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn a_job_gets_one_machine_however_long_that_takes_to_start() {
    let mut fleet = fleet(4);
    let waiting = agents(&[job("a", 1)], &[]);
    assert_eq!(fleet.wanted(&waiting), ["pool"]);
    let _one = start(&mut fleet, "one");
    assert!(fleet.wanted(&waiting).is_empty());
    let connected = agents(&[job("a", 1)], &[session("one", &[])]);
    assert!(fleet.wanted(&connected).is_empty());

    // It took the job, so the next job is worth a machine of its own.
    let busy = [session("one", &["demo/a"])];
    assert!(fleet.wanted(&agents(&[], &busy)).is_empty());
    let mut next = agents(&[job("b", 1)], &busy);
    assert_eq!(fleet.wanted(&next), ["pool"]);
    next["agents"][1]["draining"] = json!(true);
    assert!(fleet.wanted(&next).is_empty());
    next["agents"][1]["draining"] = json!(false);
    next["agents"][1]["max_sessions"] = json!(1);
    assert!(fleet.wanted(&next).is_empty());
}

#[test]
fn a_job_that_an_idle_machine_left_in_the_queue_rents_no_other() {
    let mut fleet = fleet(4);
    let large = [job("large", 1)];
    let one = start(&mut fleet, "one");
    fleet.wanted(&agents(&large, &[session("one", &[])]));
    drop(one);
    settle(&mut fleet, &agents(&large, &[]));
    assert!(fleet.wanted(&agents(&large, &[])).is_empty());
    let both = [job("large", 1), job("small", 1)];
    assert_eq!(fleet.wanted(&agents(&both, &[])), ["pool"]);
}

#[test]
fn a_drained_machine_says_nothing_about_the_job_that_waits() {
    let mut fleet = fleet(4);
    let one = start(&mut fleet, "one");
    let mut drained = agents(&[job("a", 1)], &[session("one", &[])]);
    drained["agents"][1]["draining"] = json!(true);
    fleet.wanted(&drained);
    drop(one);
    settle(&mut fleet, &drained);
    assert_eq!(fleet.wanted(&agents(&[job("a", 1)], &[])), ["pool"]);
}

#[test]
fn a_job_for_two_gpus_rents_nothing_and_does_not_block_a_smaller_one() {
    let mut fleet = fleet(4);
    assert!(fleet.wanted(&agents(&[job("a", 2)], &[])).is_empty());
    let both = agents(&[job("a", 2), job("b", 1)], &[]);
    assert_eq!(fleet.wanted(&both), ["pool"]);
    let _one = start(&mut fleet, "one");
    assert!(fleet.wanted(&both).is_empty());
}

#[test]
fn a_machine_that_never_connected_is_not_replaced_at_once() {
    let mut fleet = fleet(4);
    let waiting = agents(&[job("a", 1)], &[]);
    drop(start(&mut fleet, "one"));
    settle(&mut fleet, &waiting);
    assert!(fleet.wanted(&waiting).is_empty());
}

#[test]
fn an_older_server_that_sends_only_the_number_of_jobs_still_scales() {
    let mut fleet = fleet(2);
    let row = json!({"executor_id":"pool","queued_jobs":2,"session_count":0});
    let reply = json!({"agents":[row]});
    let mut running = Vec::new();
    for name in ["one", "two"] {
        assert_eq!(fleet.wanted(&reply), ["pool"]);
        assert!(!fleet.full());
        running.push(start(&mut fleet, name));
    }
    assert!(fleet.wanted(&reply).is_empty());
    assert!(fleet.full());
}

#[test]
fn every_machine_is_given_back_before_the_fleet_is_gone() {
    let stop = Arc::new(AtomicBool::new(false));
    let mut fleet = Fleet::new("test", &["pool".into()], 2, 5, &stop);
    let given_back = Arc::new(AtomicBool::new(false));
    let (interrupted, done) = (Arc::clone(&stop), Arc::clone(&given_back));
    fleet.start("one".into(), "pool".into(), move |_, _| {
        while pause(&interrupted, Duration::from_secs(60)) {}
        done.store(true, Ordering::Relaxed);
        Ok(())
    });
    drop(fleet);
    assert!(given_back.load(Ordering::Relaxed));
}

#[test]
fn an_agent_is_lost_only_after_the_server_stopped_listing_it() {
    let start = Instant::now();
    let at = |minutes: u64| start + Duration::from_secs(minutes * 60);
    let mut contact = Contact::new(None);
    assert!(!contact.lost(Some(false), at(0)));
    assert!(!contact.lost(Some(false), at(600)), "it may still connect");
    assert!(!contact.lost(Some(true), at(601)));
    assert!(!contact.lost(Some(false), at(602)));
    assert!(!contact.lost(None, at(610)), "the server did not answer");
    assert!(!contact.lost(Some(false), at(611)));
    assert!(contact.lost(Some(false), at(614)));

    let mut contact = Contact::new(Some(Duration::from_secs(3600)));
    assert!(!contact.lost(Some(false), at(0)));
    assert!(!contact.lost(Some(false), at(59)));
    assert!(contact.lost(Some(false), at(60)));

    let reply = agents(&[], &[session("one", &[])]);
    assert!(listed(&reply, "one"));
    assert!(!listed(&reply, "two"));
}
