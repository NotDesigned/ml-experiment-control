//! Test-only access to the checked TLC graph. Never calculate the expected
//! transition in Rust. A new model field or action needs a reviewed adapter.
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub state: Value,
    pub next: BTreeMap<String, Vec<usize>>,
}

impl Case {
    pub fn allows(&self, action: &str) -> bool {
        self.next.contains_key(action)
    }

    pub fn step<'a>(&self, graph: &'a [Case], action: &str) -> &'a Case {
        let Some([id]) = self.next.get(action).map(Vec::as_slice) else {
            panic!("expected one {action} edge from {self:?}");
        };
        let target = &graph[*id];
        // libtest retains the trace only on failure.
        eprintln!("{} --{action}--> {}", self.state, target.state);
        target
    }
}

pub fn graph(name: &str) -> Vec<Case> {
    let (text, fields, actions) = match name {
        "Queue" => (
            include_str!("../../../formal/cases/Queue.json"),
            "auto durable manual owned",
            "AutoBusy Release Request Take Repeat Restart Discover Finish Retry End",
        ),
        "Completion" => (
            include_str!("../../../formal/cases/Completion.json"),
            "display misses schedulerOK worker",
            "JobCompleted Receive WorkerMiss Busy HistoryError End",
        ),
        "Dispatch" => (
            include_str!("../../../formal/cases/Dispatch.json"),
            "armed claim invalid job phase ready sends",
            "PreflightReject ImageReady Busy BadSource Acquire Send LostReply Confirmed WaitEvidence End",
        ),
        "Publish" => (
            include_str!("../../../formal/cases/Publish.json"),
            "last seen state wb",
            "Reserve Send Unreadable ReadMatching Conflict Advance Flush StableMissing LateEval Stay",
        ),
        "Retention" => (
            include_str!("../../../formal/cases/Retention.json"),
            "checked eligible phase reader removed",
            "OpenReader CloseReader Ready WaitElapsed Claim OSSFail OSSOK RemoveExact UnknownFile Observe",
        ),
        "Restore" => (
            include_str!("../../../formal/cases/Restore.json"),
            "confirmed fileOK parts phase receipt selected started targetOK",
            "Register Begin Write Interrupt Check ComparePart CompareFile Seal Choose RestoreOK Corrupt Launch End",
        ),
        _ => panic!("unmapped model {name}"),
    };
    let cases: Vec<Case> = serde_json::from_str(text).unwrap();
    let mut observed = BTreeSet::new();
    for case in &cases {
        let keys: BTreeSet<_> = case
            .state
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, fields.split_whitespace().collect(), "{name}");
        assert!(!case.next.is_empty(), "{case:?}");
        for (action, targets) in &case.next {
            observed.insert(action.as_str());
            assert!(
                !targets.is_empty() && targets.iter().all(|&id| id < cases.len()),
                "{case:?}"
            );
        }
    }
    assert_eq!(observed, actions.split_whitespace().collect(), "{name}");
    cases
}
