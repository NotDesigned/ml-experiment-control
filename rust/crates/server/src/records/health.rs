//! Bounded per-Attempt diagnostics. Updated in the same transaction as newly
//! accepted events, after ID and content deduplication. No provider calls.
use super::*;
use serde::{Deserialize, Serialize};

#[derive(Default, Serialize, Deserialize)]
struct Health {
    records: u64,
    invalid: u64,
    latest_step: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    training: Option<Value>,
    last_received_at: Option<String>,
    issues: Vec<Issue>,
}
#[derive(Serialize, Deserialize)]
struct Issue {
    name: String,
    reason: String,
    count: u64,
}

impl Health {
    fn problem(&mut self, name: &str, reason: &str) {
        self.invalid += 1;
        if let Some(issue) = self
            .issues
            .iter_mut()
            .find(|i| i.name == name && i.reason == reason)
        {
            issue.count += 1;
        } else if self.issues.len() < 12 {
            self.issues.push(Issue {
                name: name.chars().take(128).collect(),
                reason: reason.chars().take(128).collect(),
                count: 1,
            });
        }
    }

    fn add(&mut self, payload: &Value, received: Option<&str>) {
        if payload["kind"] == "diagnostic" {
            if let Some(reason @ ("INVALID_METRIC_JSONL" | "ML_EXP_SDK_REQUIRED")) =
                payload["data"]["diagnostic"].as_str()
            {
                self.problem("metrics.jsonl", reason);
                self.last_received_at = received.map(str::to_owned);
            }
        }
        if payload["kind"] != "metrics" {
            return;
        }
        for item in payload["observations"].as_array().into_iter().flatten() {
            self.records += 1;
            self.last_received_at = received.map(str::to_owned);
            if ml_exp_core::metric_view::training_observation(item)
                && self.training.as_ref().is_none_or(|old| {
                    (item["step"].as_u64(), item["name"] == "train/loss")
                        >= (old["step"].as_u64(), old["name"] == "train/loss")
                })
            {
                self.training = Some(item.clone());
            }
            if item["step"].is_number() && item["summary"] != true {
                let row = if ml_exp_core::metric_view::is_evaluation(item) {
                    self.training.as_ref().unwrap_or(item)
                } else {
                    item
                };
                self.latest_step = Some(row["step"].clone());
            }
            if !matches!(item["status"].as_str(), Some("VALID" | "PARTIAL"))
                || !item["value"].as_f64().is_some_and(f64::is_finite)
            {
                let reason = item["errors"]
                    .as_array()
                    .and_then(|e| e.first())
                    .and_then(Value::as_str)
                    .or_else(|| item["error"].as_str())
                    .unwrap_or_else(|| item["status"].as_str().unwrap_or("INVALID_METRIC"));
                self.problem(item["name"].as_str().unwrap_or("?"), reason);
            }
        }
    }
}

fn load(db: &rusqlite::Connection, key: &ScopeRow, through: i64, cached: bool) -> Result<Health> {
    let saved: Option<(i64, String)> = if cached {
        db.query_row(
            "SELECT through_seq,body FROM metric_health WHERE scope_key=? AND through_seq<=?",
            params![key.key, through],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?
    } else {
        None
    };
    let (after, mut health) = match saved {
        Some((n, body)) => (n, serde_json::from_str(&body)?),
        None => (0, Health::default()),
    };
    // Old rows have no reliable server receipt time. Never invent one.
    if after < through {
        let mut stmt = db.prepare(
            "SELECT form,payload FROM events WHERE scope_key=? AND seq>? AND seq<=? ORDER BY seq",
        )?;
        let mut rows = stmt.query(params![key.key, after, through])?;
        while let Some(row) = rows.next()? {
            let text = key.text(row.get(1)?, row.get(0)?)?;
            health.add(&serde_json::from_str(&text)?, None);
        }
    }
    Ok(health)
}

pub(super) fn advance(
    tx: &rusqlite::Transaction<'_>,
    key: &ScopeRow,
    before: i64,
    through: i64,
    events: &[&Value],
) -> Result<()> {
    if before == through {
        return Ok(());
    }
    let mut health = load(tx, key, before, true)?;
    let now: String = tx.query_row("SELECT strftime('%Y-%m-%dT%H:%M:%fZ','now')", [], |row| {
        row.get(0)
    })?;
    for payload in events {
        health.add(payload, Some(&now));
    }
    tx.execute(
        "INSERT OR REPLACE INTO metric_health(scope_key,through_seq,body) VALUES (?,?,?)",
        params![key.key, through, serde_json::to_string(&health)?],
    )?;
    Ok(())
}

impl Store {
    /// One indexed lookup, even when a checkpoint produces thousands of
    /// observations. Older health rows have no cached training point.
    pub(crate) fn cached_training(
        &self,
        guard: &RecordGuard<'_>,
        scope: &str,
    ) -> Result<Option<Value>> {
        self.require_scope(guard, scope)?;
        if !self.has_table("metric_health")? {
            return Ok(None);
        }
        self.database.read_only(|db| -> Result<_> {
            let key = ScopeRow::find(db, scope)?;
            let body: Option<String> = db
                .query_row(
                    "SELECT body FROM metric_health WHERE scope_key=?",
                    [key.key],
                    |r| r.get(0),
                )
                .optional()?;
            Ok(body
                .as_deref()
                .map(serde_json::from_str::<Health>)
                .transpose()?
                .and_then(|h| h.training))
        })
    }
    /// Kept out of run_scopes: background publishers poll all scopes frequently.
    pub fn tracking_scopes(&self, guard: &RecordGuard<'_>) -> Result<Vec<Value>> {
        let mut scopes = self.run_scopes(guard)?;
        let cached = self.has_table("metric_health")?;
        self.database.read_only(|db| -> Result<()> {
            for scope in &mut scopes {
                let id = scope["id"].as_str().ok_or(Error::Scope)?;
                let through = scope["total"].as_i64().ok_or(Error::Scope)?;
                let mut health = if through == 0 {
                    Health::default()
                } else {
                    let key = ScopeRow::find(db, id)?;
                    load(db, &key, through, cached)?
                };
                health.training = None;
                scope["metrics"] = json!(health);
            }
            Ok(())
        })?;
        self.require_guard(guard)?;
        Ok(scopes)
    }
}
