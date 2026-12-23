//! Append, import and read events.
use super::*;

impl Store {
    pub fn append(&self, guard: &RecordGuard<'_>, scope: &str, events: &[Event]) -> Result<i64> {
        if self.read_only {
            return Err(Error::ReadOnly);
        }
        self.require_scope(guard, scope)?;
        let prepared = events
            .iter()
            .map(records::prepare_event)
            .collect::<records::Result<Vec<_>>>()?;
        self.database.transaction(||self.require_guard(guard), |tx| {
        self.require_guard(guard)?;
        let bound:bool=tx.query_row("SELECT EXISTS(SELECT 1 FROM scopes s JOIN runs r ON r.project=s.project AND r.run=s.run WHERE s.id=? AND s.project=? AND s.run=?)",params![scope,guard.project,guard.run],|row|row.get(0))?;
        if !bound {
            return Err(Error::Scope);
        }
        let mut keyed = ScopeRow::claim(tx, scope)?;
        let mut seq: i64 =
            tx.query_row(&format!("SELECT {}", self.total_sql("?1")), [scope], |row| {
                row.get(0)
            })?;
        let before = seq;
        let mut accepted = Vec::new();
        // Identity, idempotency and dedup are those of the full canonical
        // payload, whatever form the row is stored in.
        for (event, prepared) in events.iter().zip(prepared) {
            let checksum = layout::digest_bytes(&prepared.checksum)?;
            let old: Option<Vec<u8>> = tx
                .query_row(
                    "SELECT digest FROM event_ids WHERE scope_key=? AND event_id=?",
                    params![keyed.key, prepared.event_id],
                    |row| row.get(0),
                )
                .optional()?;
            if let Some(old) = old {
                if old != checksum {
                    return Err(Error::EventConflict);
                }
                continue;
            }
            tx.execute(
                "INSERT INTO event_ids VALUES (?,?,?)",
                params![keyed.key, prepared.event_id, checksum],
            )?;
            let dedup = prepared.dedup.as_deref().map(layout::digest_bytes).transpose()?;
            if let Some(dedup) = &dedup {
                let duplicate: bool = tx.query_row(
                    "SELECT EXISTS(SELECT 1 FROM events WHERE scope_key=? AND dedup=?)",
                    params![keyed.key, dedup],
                    |row| row.get(0),
                )?;
                if duplicate {
                    continue;
                }
            }
            seq = seq
                .checked_add(1)
                .ok_or(Error::Invalid("record sequence overflow"))?;
            accepted.push(&event.payload);
            let (form, body) = keyed.stored(tx, &event.payload, prepared.body)?;
            tx.execute(
                "INSERT INTO events VALUES (?,?,?,?,?,?)",
                params![keyed.key, seq, prepared.event_id, form, body, dedup],
            )?;
        }
        health::advance(tx, &keyed, before, seq, &accepted)?;
        // A pre-upgrade Run has no finish watermark. Only a new append to a
        // previously complete Run arms it. Never replay old unresolved tails
        // on upgrade, or wake a Run for an idempotent append.
        if seq > before {
            tx.execute(
                "UPDATE native_publications SET state=json_set(state,'$.finished_through',?2)
                 WHERE scope=?1 AND json_extract(state,'$.remote_finished')=1
                 AND json_extract(state,'$.ever_opened')=1
                 AND json_extract(state,'$.finished_through') IS NULL
                 AND EXISTS(SELECT 1 FROM scopes WHERE id=?1 AND confirmed=?2)",
                params![scope, before],
            )?;
        }
        tx.execute("UPDATE scopes SET status='PENDING' WHERE confirmed<? AND error IS NULL AND status NOT IN ('LOCAL_ONLY','PENDING') AND id=?",params![seq,scope])?;
        self.require_guard(guard)?;
            Ok(seq)
        })
    }

    /// The scope and frozen config an import writes under. The Run must already
    /// be bound, so an import can neither choose nor change a route or schema.
    pub fn import_scope(&self, guard: &RecordGuard<'_>, attempt: &str) -> Result<(String, Value)> {
        if self.read_only {
            return Err(Error::ReadOnly);
        }
        self.require_guard(guard)?;
        let binding = self
            .binding_raw(&guard.project, &guard.run)?
            .ok_or(Error::Unbound)?;
        let scope = self.scope(guard, attempt)?;
        self.require_scope(guard, &scope)?;
        Ok((scope, binding["config"].clone()))
    }

    pub fn append_import(
        &self,
        guard: &RecordGuard<'_>,
        scope: &str,
        emission: &ImportEmission,
    ) -> Result<ImportSummary> {
        if self.read_only {
            return Err(Error::ReadOnly);
        }
        self.require_scope(guard, scope)?;
        for batch in emission.events.chunks(64) {
            self.append(guard, scope, batch)?;
        }
        self.require_scope(guard, scope)?;
        Ok(ImportSummary {
            records: emission.counts.records,
            invalid_lines: emission.counts.invalid_lines,
        })
    }

    /// The rows as W&B shows them, in sequence: the training journal and derived
    /// batches, without any observation a W&B rebuild of this scope excludes.
    pub fn events(
        &self,
        guard: &RecordGuard<'_>,
        scope: &str,
        after: i64,
        limit: i64,
    ) -> Result<Vec<EventRow>> {
        self.require_scope(guard, scope)?;
        let sql = self.rows_sql();
        let mut result = self.database.read_only(|connection| -> Result<_> {
            let keyed = ScopeRow::find(connection, scope)?;
            let mut statement = connection.prepare(&sql)?;
            let mut query = statement.query(params![keyed.key, after, limit])?;
            let mut rows = Vec::new();
            while let Some(row) = query.next()? {
                let payload = keyed.text(row.get(3)?, row.get(2)?)?;
                rows.push(EventRow {
                    seq: row.get(0)?,
                    event_id: row.get(1)?,
                    payload: serde_json::from_str(&payload)?,
                });
            }
            Ok(rows)
        })?;
        self.as_published(scope, &mut result)?;
        self.require_scope(guard, scope)?;
        Ok(result)
    }

    /// Like `events`, but stops once `max_bytes` of payload are loaded, always
    /// returning at least one row so one large record cannot block a scope.
    /// A compact row counts the bytes of the text it restores.
    pub fn events_bounded(
        &self,
        guard: &RecordGuard<'_>,
        scope: &str,
        after: i64,
        limit: i64,
        max_bytes: usize,
    ) -> Result<Vec<EventRow>> {
        self.require_scope(guard, scope)?;
        let sql = self.rows_sql();
        let mut result = self.database.read_only(|connection| -> Result<_> {
            let keyed = ScopeRow::find(connection, scope)?;
            let mut statement = connection.prepare(&sql)?;
            let mut query = statement.query(params![keyed.key, after, limit])?;
            let mut rows = Vec::new();
            let mut bytes = 0;
            while let Some(row) = query.next()? {
                let payload = keyed.text(row.get(3)?, row.get(2)?)?;
                bytes += payload.len();
                if bytes > max_bytes && !rows.is_empty() {
                    break;
                }
                rows.push(EventRow {
                    seq: row.get(0)?,
                    event_id: row.get(1)?,
                    payload: serde_json::from_str(&payload)?,
                });
            }
            Ok(rows)
        })?;
        self.as_published(scope, &mut result)?;
        self.require_scope(guard, scope)?;
        Ok(result)
    }

    pub fn total(&self, guard: &RecordGuard<'_>, scope: &str) -> Result<i64> {
        self.require_scope(guard, scope)?;
        let value = self.database.read_only(|connection| -> Result<_> {
            Ok(connection.query_row(
                &format!("SELECT {}", self.total_sql("?1")),
                [scope],
                |row| row.get(0),
            )?)
        })?;
        self.require_scope(guard, scope)?;
        Ok(value)
    }

    /// Identity-only read-back check, including derived rows. No decoding of
    /// metric payloads and no second projection while verifying a window.
    pub(crate) fn publication_ids(
        &self,
        guard: &RecordGuard<'_>,
        scope: &str,
        after: i64,
        through: i64,
    ) -> Result<Vec<(i64, String)>> {
        self.require_scope(guard, scope)?;
        let sql = format!(
            "SELECT seq,event_id FROM {} WHERE scope_key=? AND seq>? AND seq<=? ORDER BY seq",
            self.published()
        );
        let ids = self.database.read_only(|connection| -> Result<_> {
            let keyed = ScopeRow::find(connection, scope)?;
            let mut statement = connection.prepare(&sql)?;
            let rows = statement.query_map(params![keyed.key, after, through], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })?;
            Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
        })?;
        self.require_scope(guard, scope)?;
        Ok(ids)
    }

    pub fn event_id(
        &self,
        guard: &RecordGuard<'_>,
        scope: &str,
        sequence: i64,
    ) -> Result<Option<String>> {
        self.require_scope(guard, scope)?;
        let sql = format!(
            "SELECT event_id FROM {} WHERE scope_key=? AND seq=?",
            self.published()
        );
        let value = self.database.read_only(|connection| -> Result<_> {
            let keyed = ScopeRow::find(connection, scope)?;
            let mut statement = connection.prepare(&sql)?;
            let value = statement
                .query_row(params![keyed.key, sequence], |row| row.get(0))
                .optional()?;
            Ok(value)
        })?;
        self.require_scope(guard, scope)?;
        Ok(value)
    }

    pub fn metric_records(&self, guard: &RecordGuard<'_>, attempt: &str) -> Result<Vec<Value>> {
        self.require_guard(guard)?;
        let scope = Scope::new(&guard.project, &guard.run, attempt).encoded()?;
        let rows = self.database.read_only(|connection| -> Result<_> {
            let keyed = ScopeRow::find(connection, &scope)?;
            let mut statement = connection.prepare(METRIC_ROWS)?;
            let mut query = statement.query([keyed.key])?;
            let mut rows = Vec::new();
            while let Some(row) = query.next()? {
                rows.push(keyed.text(row.get(1)?, row.get(0)?)?);
            }
            Ok(rows)
        })?;
        let mut items = Vec::new();
        for row in rows {
            let row: Value = serde_json::from_str(&row)?;
            items.extend(
                row["observations"]
                    .as_array()
                    .ok_or(Error::Invalid("metric observations array"))?
                    .iter()
                    .cloned(),
            );
        }
        self.require_guard(guard)?;
        Ok(items)
    }

    /// Read a complete history only if it fits explicit HTTP-boundary budgets.
    /// Hitting a limit is an error, never a silently incomplete science result.
    /// SQL checks each stored row length before allocating its payload string;
    /// a compact row is never longer than the text it restores, which counts.
    pub fn metric_records_bounded(
        &self,
        guard: &RecordGuard<'_>,
        attempt: &str,
        maximum_bytes: usize,
        maximum_records: usize,
    ) -> Result<Vec<Value>> {
        self.require_guard(guard)?;
        let scope = Scope::new(&guard.project, &guard.run, attempt).encoded()?;
        let result = self.database.read_only(|connection| -> Result<_> {
            let keyed = ScopeRow::find(connection, &scope)?;
            let mut statement = connection.prepare(METRIC_SIZES)?;
            let mut rows = statement.query([keyed.key])?;
            let mut bytes = 0usize;
            let mut items = Vec::new();
            while let Some(row) = rows.next()? {
                let size: i64 = row.get(0)?;
                let size = usize::try_from(size)
                    .map_err(why!(Error::Invalid("metric history exceeds read budget")))?;
                if bytes
                    .checked_add(size)
                    .is_none_or(|size| size > maximum_bytes)
                {
                    return Err(Error::Invalid("metric history exceeds read budget"));
                }
                let raw = keyed.text(row.get(2)?, row.get(1)?)?;
                bytes = bytes
                    .checked_add(raw.len())
                    .filter(|size| *size <= maximum_bytes)
                    .ok_or(Error::Invalid("metric history exceeds read budget"))?;
                let value: Value = serde_json::from_str(&raw)?;
                let observations = value["observations"]
                    .as_array()
                    .ok_or(Error::Invalid("metric observations array"))?;
                if items
                    .len()
                    .checked_add(observations.len())
                    .is_none_or(|size| size > maximum_records)
                {
                    return Err(Error::Invalid("metric history exceeds read budget"));
                }
                items.extend(observations.iter().cloned());
            }
            Ok(items)
        })?;
        self.require_guard(guard)?;
        Ok(result)
    }

    pub(crate) fn metric_tables(
        &self,
        guard: &RecordGuard<'_>,
        attempt: &str,
    ) -> Result<Vec<Value>> {
        self.require_guard(guard)?;
        let scope = Scope::new(&guard.project, &guard.run, attempt).encoded()?;
        self.database.read_only(|connection| -> Result<_> {
            let keyed=ScopeRow::find(connection,&scope)?;
            let mut q=connection.prepare("SELECT form,payload FROM events WHERE scope_key=? AND json_extract(payload,'$.kind')='metric_table' ORDER BY seq LIMIT 129")?;
            let mut rows=q.query([keyed.key])?;
            let mut out=Vec::new();
            let mut bytes=0usize;
            while let Some(row)=rows.next()? {
                let raw=keyed.text(row.get(1)?,row.get(0)?)?;
                bytes=bytes.saturating_add(raw.len());
                if bytes>2*1024*1024 || out.len()>=128 {return Err(Error::Invalid("evaluation tables exceed read budget"))}
                out.push(serde_json::from_str::<Value>(&raw)?["table"].take());
            }
            Ok(out)
        })
    }

    /// Read post-hoc derived metric observations (`derived_events`, e.g. from
    /// `ml-exp attach-eval` or `append-derived`) for `attempt` within explicit
    /// HTTP-boundary budgets, while keeping `metric_records` strictly limited
    /// to training-time journal events.
    pub fn derived_metric_records_bounded(
        &self,
        guard: &RecordGuard<'_>,
        attempt: &str,
        maximum_bytes: usize,
        maximum_records: usize,
    ) -> Result<Vec<Value>> {
        let (items, complete) =
            self.derived_window(guard, attempt, maximum_bytes, maximum_records)?;
        if !complete {
            return Err(Error::Invalid("metric history exceeds read budget"));
        }
        Ok(items)
    }
}
