//! Latest metrics, lifecycle and saved settings.
use super::*;

impl Store {
    pub(crate) fn derived_window(
        &self,
        guard: &RecordGuard<'_>,
        attempt: &str,
        maximum_bytes: usize,
        maximum_records: usize,
    ) -> Result<(Vec<Value>, bool)> {
        self.require_guard(guard)?;
        let scope = Scope::new(&guard.project, &guard.run, attempt).encoded()?;
        let result = self.database.read_only(|connection| -> Result<_> {
            let keyed = ScopeRow::find(connection, &scope)?;
            let mut statement = connection.prepare(DERIVED_METRIC_SIZES)?;
            let mut rows = statement.query([keyed.key])?;
            let mut bytes = 0usize;
            let mut items = Vec::new();
            let mut complete = true;
            while let Some(row) = rows.next()? {
                let size: i64 = row.get(0)?;
                let size = usize::try_from(size)
                    .map_err(why!(Error::Invalid("metric history exceeds read budget")))?;
                if bytes
                    .checked_add(size)
                    .is_none_or(|size| size > maximum_bytes)
                {
                    complete = false;
                    break;
                }
                let raw: String = row.get(1)?;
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
                    complete = false;
                    break;
                }
                items.extend(observations.iter().rev().cloned());
            }
            items.reverse();
            Ok((items, complete))
        })?;
        self.require_guard(guard)?;
        Ok(result)
    }

    pub fn latest_lifecycle(&self, guard: &RecordGuard<'_>, scope: &str) -> Result<Value> {
        self.require_scope(guard, scope)?;
        let payload = self.database.read_only(|connection| -> Result<_> {
            let payload = lifecycle_text(connection, scope)?;
            Ok(payload)
        })?;
        let result = match payload {
            Some(payload) => serde_json::from_str::<Value>(&payload)?
                .get("data")
                .cloned()
                .ok_or(Error::Invalid("lifecycle data"))?,
            None => json!({}),
        };
        self.require_scope(guard, scope)?;
        Ok(result)
    }

    pub fn latest_worker_lifecycle(
        &self,
        guard: &RecordGuard<'_>,
        scope: &str,
    ) -> Result<Option<Value>> {
        self.require_scope(guard, scope)?;
        let row:Option<(i64,String,String)>=self.database.read_only(|connection| -> Result<_> {let keyed=ScopeRow::find(connection,scope)?;let row:Option<(i64,String,Option<i64>,String)>=connection.query_row("SELECT seq,event_id,form,payload FROM events WHERE scope_key=? AND event_id GLOB 'worker.*' AND json_extract(payload,'$.kind')='lifecycle' AND json_extract(payload,'$.data.phase') IN ('PREPARING_DATA','DATA_FAILED','TRAINING','TRAINING_COMPLETED','UPLOADING_RESULTS','RESULTS_UPLOADED','RESULTS_UPLOAD_FAILED') ORDER BY seq DESC LIMIT 1",[keyed.key],|row|Ok((row.get(0)?,row.get(1)?,row.get(2)?,row.get(3)?))).optional()?;row.map(|(seq,event_id,form,payload)|Ok((seq,event_id,keyed.text(payload,form)?))).transpose()})?;
        self.require_scope(guard, scope)?;
        row.map(|(seq,event_id,payload)|{let payload:Value=serde_json::from_str(&payload)?;let data=&payload["data"];Ok(json!({"phase":data["phase"],"timestamp":data["timestamp"],"event_id":event_id,"sequence":seq}))}).transpose()
    }

    pub fn latest_metric_observation(
        &self,
        guard: &RecordGuard<'_>,
        scope: &str,
    ) -> Result<Option<Value>> {
        self.require_scope(guard, scope)?;
        let row:Option<(i64,String,Value)>=self.database.read_only(|connection| -> Result<_> {let keyed=ScopeRow::find(connection,scope)?;let row:Option<(i64,String,Option<i64>,String,String)>=connection.query_row("SELECT seq,event_id,form,payload,json_extract(payload,'$.observations[#-1]') FROM events WHERE scope_key=? AND json_extract(payload,'$.kind')='metrics' AND json_type(payload,'$.observations[#-1]')='object' ORDER BY seq DESC LIMIT 1",[keyed.key],|row|Ok((row.get(0)?,row.get(1)?,row.get(2)?,row.get(3)?,row.get(4)?))).optional()?;row.map(|(seq,event_id,form,payload,last)|Ok((seq,event_id,last_observation(&keyed,form,payload,&last)?))).transpose()})?;
        self.require_scope(guard, scope)?;
        row.map(|(seq,event_id,mut observation)|{if observation.get("timestamp").is_none(){observation["timestamp"]=Value::Null;}Ok(json!({"observation":observation,"event_id":event_id,"sequence":seq,"source":"record-journal"}))}).transpose()
    }

    /// A short window for live throughput, independent of the length of a run.
    pub(crate) fn recent_metric_observations(
        &self,
        guard: &RecordGuard<'_>,
        scope: &str,
    ) -> Result<Vec<Value>> {
        self.require_scope(guard, scope)?;
        let result=self.database.read_only(|connection| -> Result<_> {
            let keyed=ScopeRow::find(connection,scope)?;
            let mut stmt=connection.prepare("SELECT form,payload FROM events WHERE scope_key=? AND json_extract(payload,'$.kind')='metrics' ORDER BY seq DESC LIMIT 16")?;
            let mut rows=stmt.query([keyed.key])?;
            let mut items=Vec::new();
            let mut remaining=512*1024usize;
            while let Some(row)=rows.next()? {
                let raw=keyed.text(row.get(1)?,row.get(0)?)?;
                let Some(left)=remaining.checked_sub(raw.len()) else { break; };
                remaining=left;
                let event:Value=serde_json::from_str(&raw)?;
                let metrics=event["observations"].as_array().ok_or(Error::Invalid("metric observations array"))?;
                items.extend(metrics.iter().rev().cloned());
            }
            items.reverse();
            Ok(items)
        })?;
        self.require_scope(guard, scope)?;
        Ok(result)
    }

    /// Return `true` once `scope` has recorded at least one `metrics` or post-hoc
    /// `derived_events` row (used by `wandb_mirror = "on_metric"` to avoid creating
    /// empty W&B shell runs for failed/diagnostic jobs that never logged a step).
    pub fn has_metric_or_derived_events(
        &self,
        guard: &RecordGuard<'_>,
        scope: &str,
    ) -> Result<bool> {
        self.require_scope(guard, scope)?;
        let found = self.database.read_only(|connection| -> Result<bool> {
            let keyed = ScopeRow::find(connection, scope)?;
            let exists: i64 = connection.query_row(
                "SELECT EXISTS(\
                    SELECT 1 FROM events \
                    WHERE scope_key=?1 AND json_extract(payload,'$.kind')='metrics' \
                    LIMIT 1\
                 ) OR EXISTS(\
                    SELECT 1 FROM derived_events WHERE scope_key=?1 LIMIT 1\
                 )",
                [keyed.key],
                |row| row.get(0),
            )?;
            Ok(exists != 0)
        })?;
        self.require_scope(guard, scope)?;
        Ok(found)
    }
}

/// The latest lifecycle row of `scope`, as it was appended.
pub(super) fn lifecycle_text(
    connection: &rusqlite::Connection,
    scope: &str,
) -> Result<Option<String>> {
    let keyed = ScopeRow::find(connection, scope)?;
    let mut statement = connection.prepare(LATEST_LIFECYCLE)?;
    let row: Option<(Option<i64>, String)> = statement
        .query_row([keyed.key], |row| Ok((row.get(0)?, row.get(1)?)))
        .optional()?;
    match row {
        Some((form, payload)) => Ok(Some(keyed.text(payload, form)?)),
        None => Ok(None),
    }
}

/// The last observation of a metric row. A full row keeps SQL's own text of
/// it, as before; a compact row takes it from the text it restores.
pub(super) fn last_observation(
    keyed: &ScopeRow,
    form: Option<i64>,
    payload: String,
    last: &str,
) -> Result<Value> {
    if form.is_none() {
        return Ok(serde_json::from_str(last)?);
    }
    let row: Value = serde_json::from_str(&keyed.text(payload, form)?)?;
    let observations = row["observations"].as_array();
    let last = observations.and_then(|items| items.last());
    last.cloned().ok_or(Error::Invalid("metric observation"))
}

pub(super) fn initialize_schema(
    transaction: &rusqlite::Transaction<'_>,
    workspace_seed: &str,
) -> Result<()> {
    // An old-layout journal is refused, never migrated or mixed in place.
    if layout::layout(transaction)? == Layout::Legacy {
        return Err(Error::LegacyLayout);
    }
    transaction.execute_batch(layout::TABLES)?;
    transaction.execute_batch(layout::INDEXES)?;
    transaction.execute(layout::MARK_LAYOUT, [])?;
    let workspace: Option<String> = transaction
        .query_row("SELECT value FROM meta WHERE key='workspace'", [], |row| {
            row.get(0)
        })
        .optional()?;
    if workspace.is_none() {
        if workspace_seed.len() != 32
            || !workspace_seed
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return Err(Error::Invalid("explicit workspace seed"));
        }
        let count:i64=transaction.query_row("SELECT (SELECT COUNT(*) FROM runs)+(SELECT COUNT(*) FROM scopes)+(SELECT COUNT(*) FROM events)",[],|row|row.get(0))?;
        if count != 0 {
            return Err(Error::Invalid("missing existing workspace identity"));
        }
        transaction.execute("INSERT INTO meta VALUES ('workspace',?)", [workspace_seed])?;
    }
    Ok(())
}

pub(super) fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::String(value) => !value.is_empty(),
        Value::Number(value) => value.as_f64() != Some(0.0),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
    }
}

pub(super) fn row_document(row: &rusqlite::Row<'_>) -> rusqlite::Result<Value> {
    use rusqlite::types::ValueRef;
    let mut result = Map::new();
    for index in 0..row.as_ref().column_count() {
        let value = match row.get_ref(index)? {
            ValueRef::Null => Value::Null,
            ValueRef::Integer(value) => json!(value),
            ValueRef::Real(value) => serde_json::Number::from_f64(value)
                .map(Value::Number)
                .ok_or_else(|| {
                    rusqlite::Error::InvalidColumnType(
                        index,
                        row.as_ref().column_name(index).unwrap_or("").into(),
                        rusqlite::types::Type::Real,
                    )
                })?,
            ValueRef::Text(value) => json!(std::str::from_utf8(value).map_err(|error| {
                rusqlite::Error::FromSqlConversionFailure(
                    index,
                    rusqlite::types::Type::Text,
                    Box::new(error),
                )
            })?),
            ValueRef::Blob(_) => {
                return Err(rusqlite::Error::InvalidColumnType(
                    index,
                    row.as_ref().column_name(index)?.into(),
                    rusqlite::types::Type::Blob,
                ));
            }
        };
        result.insert(row.as_ref().column_name(index)?.into(), value);
    }
    Ok(Value::Object(result))
}

impl Store {
    pub fn scope_status(&self, guard: &RecordGuard<'_>, scope: &str) -> Result<Option<Value>> {
        self.require_scope(guard, scope)?;
        let query = format!(
            "SELECT s.*,{} AS total FROM scopes s WHERE id=?",
            self.total_sql("s.id")
        );
        let value = self.database.read_only(|connection| -> Result<_> {
            Ok(connection
                .query_row(&query, [scope], row_document)
                .optional()?)
        })?;
        self.require_scope(guard, scope)?;
        Ok(value)
    }
    pub(super) fn has_table(&self, name: &str) -> Result<bool> {
        self.database.read_only(|db| -> Result<_> {
            Ok(db.query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name=?)",
                [name],
                |row| row.get(0),
            )?)
        })
    }
    pub fn run_scopes(&self, guard: &RecordGuard<'_>) -> Result<Vec<Value>> {
        self.require_guard(guard)?;
        let total = if self.read_only && self.has_table("derived_events")? {
            PUBLISHED_TOTAL.replace("KEY", KEY).replace("SCOPE", "s.id")
        } else {
            self.total_sql("s.id")
        };
        let mut value: Vec<Value> = self.database.read_only(|connection| -> Result<_> {
            let mut statement = connection.prepare(&format!(
                "SELECT s.*,{total} AS total FROM scopes s WHERE project=? AND run=?"
            ))?;
            let value = statement
                .query_map(params![guard.project, guard.run], row_document)?
                .collect::<std::result::Result<_, _>>()?;
            Ok(value)
        })?;
        self.attach_mlflow(guard, &mut value)?;
        self.require_guard(guard)?;
        Ok(value)
    }
    pub fn pending(&self, guard: &RecordGuard<'_>) -> Result<Vec<Value>> {
        self.require_guard(guard)?;
        let rows=self.database.read_only(|connection| -> Result<_> {
        let mut statement=connection.prepare(&format!("SELECT s.* FROM scopes s JOIN runs r ON r.project=s.project AND r.run=s.run WHERE s.project=? AND s.run=? AND json_extract(r.route,'$.enabled')=1 AND (confirmed < {} OR (confirmed>0 AND (display_version<4 OR display_confirmed<confirmed))) ORDER BY COALESCE(last_attempt_at,'')",self.total_sql("s.id")))?;
        let rows = statement
            .query_map(params![guard.project, guard.run], row_document)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
        })?;
        self.require_guard(guard)?;
        Ok(rows)
    }
    pub fn publication_failure(
        &self,
        guard: &RecordGuard<'_>,
        scope: &str,
        error: &str,
        at: &str,
    ) -> Result<()> {
        if self.read_only {
            return Err(Error::ReadOnly);
        }
        self.require_scope(guard, scope)?;
        self.database.transaction(||self.require_guard(guard), |tx| {
        self.require_guard(guard)?;
        let changed=tx.execute("UPDATE scopes SET status=CASE WHEN status='LOCAL_ONLY' THEN 'LOCAL_ONLY' ELSE 'RETRY_PENDING' END,error=?,last_attempt_at=?,failures=failures+1 WHERE id=? AND project=? AND run=?",params![error,at,scope,guard.project,guard.run])?;
        if changed != 1 {
            return Err(Error::Scope);
        }
        self.require_guard(guard)?;
            Ok(())
        })
    }

    /// Advance the trusted publisher's verified prefix. The display has a
    /// separate watermark because a summary write can fail after history landed.
    pub fn advance_publication(
        &self,
        guard: &RecordGuard<'_>,
        scope: &str,
        wandb_id: &str,
        through: i64,
        display: bool,
        at: &str,
    ) -> Result<()> {
        if self.read_only {
            return Err(Error::ReadOnly);
        }
        self.require_scope(guard, scope)?;
        self.database.transaction(||self.require_guard(guard), |tx| {
        self.require_guard(guard)?;
        let state=tx.query_row(&format!("SELECT s.*,{} AS total FROM scopes s WHERE id=? AND project=? AND run=?",self.total_sql("s.id")),params![scope,guard.project,guard.run],row_document).optional()?.ok_or(Error::Scope)?;
        let route: String = tx.query_row(
            "SELECT route FROM runs WHERE project=? AND run=?",
            params![guard.project, guard.run],
            |row| row.get(0),
        )?;
        let route: Value = serde_json::from_str(&route)?;
        let plan = records::cursor_advance(&state, &route, wandb_id, through, display)
            .map_err(why!(Error::Confirmation))?;
        tx.execute(
            "UPDATE scopes SET confirmed=MAX(confirmed,?),last_confirmed_at=CASE WHEN ?>confirmed THEN ? ELSE last_confirmed_at END WHERE id=?",
            params![plan.confirmed, plan.confirmed, at, scope],
        )?;
        if let Some(version) = plan.display_version {
            tx.execute("UPDATE scopes SET display_version=?,display_confirmed=? WHERE id=?",params![version,plan.confirmed,scope])?;
        }
        let total = state["total"].as_i64().ok_or(Error::Invalid("journal total"))?;
        tx.execute("UPDATE scopes SET status=CASE WHEN confirmed>=? THEN 'SYNCED' ELSE 'PENDING' END,error=NULL,last_attempt_at=?,failures=0 WHERE id=?",params![total,at,scope])?;
        self.require_guard(guard)?;
            Ok(())
        })
    }

    pub fn binding(&self, guard: &RecordGuard<'_>) -> Result<Option<Value>> {
        self.require_guard(guard)?;
        let value = self.binding_raw(&guard.project, &guard.run)?;
        self.require_guard(guard)?;
        Ok(value)
    }
}

/// Resolved W&B lineage destination for `--wandb-resume-from` / `--lineage`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LineageTarget {
    pub wandb_id: String,
    pub entity: Option<String>,
    pub project: Option<String>,
}
