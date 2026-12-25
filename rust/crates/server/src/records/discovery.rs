//! Scheduling hints for the two publishers. Never load an event payload,
//! change a cursor or use a hint as authority to publish.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

impl Store {
    pub(crate) fn wandb_candidates(&self) -> Result<BTreeSet<String>> {
        self.candidates(
            "LEFT JOIN native_publications w ON w.scope=s.id
             WHERE json_extract(r.route,'$.enabled')=1
               AND json_extract(w.state,'$.remote_missing') IS NOT 1
               AND (json_extract(w.state,'$.remote_finished') IS NOT 1
                 OR (json_extract(w.state,'$.skipped_through') IS NOT NULL
                     AND EXISTS(SELECT 1 FROM events WHERE scope_key=k.scope_key
                         AND seq>json_extract(w.state,'$.skipped_through')))
                 OR (json_extract(w.state,'$.finished_through') IS NOT NULL
                     AND EXISTS(SELECT 1 FROM events WHERE scope_key=k.scope_key
                         AND seq>json_extract(w.state,'$.finished_through')))
                 OR (s.status!='SKIPPED_NO_METRICS' AND s.confirmed=0
                     AND json_extract(w.state,'$.ever_opened') IS NOT 1)
                 OR EXISTS(SELECT 1 FROM derived_events
                    WHERE scope_key=k.scope_key AND seq>s.confirmed))",
        )
    }

    pub(crate) fn mlflow_candidates(&self) -> Result<BTreeSet<String>> {
        self.candidates(
            "LEFT JOIN mlflow_publications m ON m.scope=s.id
             WHERE json_extract(r.route,'$.mlflow.enabled')=1
               AND json_extract(m.state,'$.status') IS NOT 'MLFLOW_STOPPED'
               AND (json_extract(m.state,'$.finished') IS NOT 1
                 OR EXISTS(SELECT 1 FROM events WHERE scope_key=k.scope_key
                    AND seq>COALESCE(json_extract(m.state,'$.confirmed'),0))
                 OR EXISTS(SELECT 1 FROM derived_events WHERE scope_key=k.scope_key
                    AND seq>COALESCE(json_extract(m.state,'$.confirmed'),0)))",
        )
    }

    // Both publishers hold a writable, initialized journal. Only candidates
    // need binding and deletion checks. The real visit rechecks all authority.
    fn candidates(&self, filter: &'static str) -> Result<BTreeSet<String>> {
        let sql = format!(
            "SELECT s.project,s.run,s.id FROM scopes s
             JOIN runs r ON r.project=s.project AND r.run=s.run
             LEFT JOIN scope_keys k ON k.scope=s.id {filter}"
        );
        let rows = self.database.read_only(|db| -> Result<_> {
            let mut query = db.prepare(&sql)?;
            let rows = query.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                ))
            })?;
            Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
        })?;
        let mut scopes = BTreeSet::new();
        for (project, run, id) in rows {
            let Ok(guard) = self.guard(&project, &run) else {
                continue;
            };
            self.require_scope(&guard, &id)?;
            scopes.insert(id);
        }
        Ok(scopes)
    }

    /// Probe just the heads of already discovered idle journals with one
    /// connection and indexed lookups. A W&B rebuild may change the destination
    /// without appending anything. The high water mark includes late evaluations.
    pub(crate) fn publication_heads<'a>(
        &self,
        scopes: impl Iterator<Item = &'a String>,
    ) -> Result<BTreeMap<String, (String, i64)>> {
        let held = self.fence.shared_existing()?;
        let sql = format!(
            "SELECT s.project,s.run,r.config,s.wandb_id,{} FROM scopes s
             JOIN runs r ON r.project=s.project AND r.run=s.run
             LEFT JOIN scope_keys k ON k.scope=s.id WHERE s.id=?",
            PUBLISHED_TOTAL.replace("KEY", "k.scope_key"),
        );
        self.database.read_only(|db| -> Result<_> {
            let mut query = db.prepare(&sql)?;
            let mut heads = BTreeMap::new();
            for scope in scopes {
                let mut rows = query.query([scope])?;
                let Some(row) = rows.next()? else { continue };
                let project: String = row.get(0)?;
                let run: String = row.get(1)?;
                let config: String = row.get(2)?;
                let names = records::fence_names(&run, &serde_json::from_str(&config)?)?;
                if names
                    .iter()
                    .all(|name| held.require_observed_live(&project, name).is_ok())
                {
                    heads.insert(scope.clone(), (row.get(3)?, row.get(4)?));
                }
            }
            Ok(heads)
        })
    }
}
