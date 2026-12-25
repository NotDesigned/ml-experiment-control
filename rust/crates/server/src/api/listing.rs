//! Project and cross-project Run listing and aggregation (`project_runs`, `active_runs`).
use super::*;

mod active;
mod hydrate;
mod page;
use active::{extract_total_steps, is_throughput_metric, list_metrics};

// Visibility only. An old claim never authorizes a retry, cancellation or deletion.
// Use the claim time, not the Run creation time or the last reconciliation read.
const UNCONFIRMED_TTL_SECONDS: i64 = 24 * 60 * 60;

fn expired_unconfirmed(state: &str, started: Option<i64>, now: i64) -> bool {
    state == "UNCONFIRMED"
        && started.is_some_and(|at| now.saturating_sub(at) >= UNCONFIRMED_TTL_SECONDS)
}

#[test]
fn expiration_requires_an_old_unconfirmed_claim() {
    assert!(!expired_unconfirmed("UNCONFIRMED", None, 100_000));
    assert!(!expired_unconfirmed("UNCONFIRMED", Some(100_001), 100_000));
    assert!(!expired_unconfirmed("RUNNING", Some(0), 100_000));
    assert!(!expired_unconfirmed("PREPARING_IMAGE", Some(0), 100_000));
    assert!(expired_unconfirmed("UNCONFIRMED", Some(0), 100_000));
}

type HydratedRow = (CachedRunListRow, Option<crate::experiments::Snapshot>);

enum Candidate<'a> {
    Cached(Box<HydratedRow>, &'a RunRef),
    Deferred(i64, u128, &'a RunRef),
    PendingPrep(i64, String, Box<Value>),
}
impl Candidate<'_> {
    fn sort_key(&self) -> (i64, &str) {
        match self {
            Self::Cached(boxed, r) => (boxed.0.created_unix, r.run_id.as_str()),
            Self::Deferred(ts, _, r) => (*ts, r.run_id.as_str()),
            Self::PendingPrep(ts, run_id, _) => (*ts, run_id.as_str()),
        }
    }
}

/// Runs and GPUs of each executor.
#[derive(Default)]
struct Usage {
    gpus: u64,
    by_executor: BTreeMap<String, (u64, u64, BTreeMap<String, u64>)>,
}
impl Usage {
    /// A `Deferred` Run was not read, because nothing filtered it, so it adds nothing.
    fn count(&mut self, candidates: &[Candidate<'_>]) {
        for candidate in candidates {
            match candidate {
                Candidate::Cached(boxed, _) => {
                    let row = &boxed.0;
                    self.add(
                        &row.state,
                        row.executor.as_deref(),
                        row.allocation.as_deref(),
                        row.gpus,
                    );
                }
                Candidate::PendingPrep(_, _, row) => self.add(
                    row["state"].as_str().unwrap_or(""),
                    row["executor"].as_str(),
                    row["allocation"].as_str(),
                    row["gpus"].as_u64(),
                ),
                Candidate::Deferred(..) => {}
            }
        }
    }
    fn add(
        &mut self,
        state: &str,
        executor: Option<&str>,
        allocation: Option<&str>,
        gpus: Option<u64>,
    ) {
        let gpus = gpus.filter(|_| state != "UNCONFIRMED").unwrap_or(0);
        self.gpus = self.gpus.saturating_add(gpus);
        let entry = self
            .by_executor
            .entry(executor.unwrap_or("unknown").to_owned())
            .or_default();
        entry.0 += 1;
        entry.1 = entry.1.saturating_add(gpus);
        if gpus > 0 {
            *entry
                .2
                .entry(allocation.unwrap_or("default").to_owned())
                .or_default() += gpus;
        }
    }
    fn json(self, total_runs: u64) -> Value {
        let by_executor: serde_json::Map<String, Value> = self
            .by_executor
            .into_iter()
            .map(|(executor, (runs, gpus, by_allocation))| {
                let row = serde_json::json!({
                    "runs": runs, "gpus": gpus, "by_allocation": by_allocation,
                });
                (executor, row)
            })
            .collect();
        serde_json::json!({
            "total_runs": total_runs, "total_gpus": self.gpus, "by_executor": by_executor,
        })
    }
}

/// When a cloud job started, or when it was sent, if the provider gives no start.
fn cloud_start(meta: &Value) -> Option<String> {
    meta["running_at"]
        .as_str()
        .or_else(|| meta["started_at"].as_str())
        .map(str::to_owned)
}

fn parse_ts(s: Option<&str>) -> Option<i64> {
    let s = s?;
    time::OffsetDateTime::parse(s, &time::format_description::well_known::Rfc3339)
        .ok()
        .map(|t| t.unix_timestamp())
}

/// The page to return: active Runs first when asked, otherwise the newest.
fn select_candidates(
    mut candidates: Vec<Candidate<'_>>,
    active_first: bool,
    limit: usize,
) -> Vec<Candidate<'_>> {
    if active_first {
        let state_rank = |state: &str| -> u8 {
            match state {
                "RUNNING" | "FINALIZING" => 0,
                "STARTING" => 1,
                "PREPARING_IMAGE" | "AWAITING_SUBMISSION" | "SUBMITTING" => 2,
                "BUILDING" => 3,
                "QUEUED" | "UNCONFIRMED" => 4,
                _ => 5,
            }
        };
        let cand_rank = |c: &Candidate<'_>| -> u8 {
            match c {
                Candidate::Cached(boxed, _) => state_rank(&boxed.0.state),
                Candidate::PendingPrep(_, _, row) => {
                    state_rank(row["state"].as_str().unwrap_or(""))
                }
                Candidate::Deferred(_, _, _) => 5,
            }
        };
        let mut active_cands = Vec::new();
        let mut terminal_cands = Vec::new();
        for c in candidates {
            if cand_rank(&c) < 5 {
                active_cands.push(c);
            } else {
                terminal_cands.push(c);
            }
        }
        active_cands.sort_by(|a, b| {
            cand_rank(a)
                .cmp(&cand_rank(b))
                .then_with(|| b.sort_key().0.cmp(&a.sort_key().0))
                .then_with(|| b.sort_key().1.cmp(a.sort_key().1))
        });
        terminal_cands.sort_by(|a, b| {
            b.sort_key()
                .0
                .cmp(&a.sort_key().0)
                .then_with(|| b.sort_key().1.cmp(a.sort_key().1))
        });
        let term_cap = 5usize;
        let active_cap = limit.max(active_cands.len()).min(200);
        active_cands.truncate(active_cap);
        terminal_cands.truncate(term_cap);
        active_cands.extend(terminal_cands);
        active_cands
    } else {
        candidates.sort_by(|a, b| {
            let ka = a.sort_key();
            let kb = b.sort_key();
            kb.0.cmp(&ka.0).then_with(|| kb.1.cmp(ka.1))
        });
        candidates.into_iter().take(limit).collect()
    }
}

impl Api {
    pub fn project_runs(
        &self,
        project: &str,
        query: &ProjectRunsQuery,
        now_unix: f64,
    ) -> Result<Value, Error> {
        self.project_runs_with_reader(project, query, now_unix, |snapshot, attempt, mode| {
            self.journal_metrics(snapshot, attempt, mode).ok()
        })
    }
    fn project_runs_with_reader(
        &self,
        project: &str,
        query: &ProjectRunsQuery,
        now_unix: f64,
        read: impl FnMut(&Snapshot, Option<&str>, MetricRead) -> Option<Vec<Value>>,
    ) -> Result<Value, Error> {
        self.project_page(project, query, now_unix, &mut Usage::default(), read)
    }
    /// The cached row of an ended Run came from a scan that does not read its start.
    fn keep_start(&self, project: &str, run: &str, row: &CachedRunListRow) {
        if let Ok(mut cache) = self.run_list_cache.write() {
            if let Some(saved) = cache
                .get_mut(&(project.to_owned(), run.to_owned()))
                .filter(|saved| saved.fingerprint == row.fingerprint)
            {
                saved.started_at = row.started_at.clone();
            }
        }
    }
}

#[cfg(test)]
mod list_metric_tests;
