//! Copy rows and compare both journals.
use super::*;

pub(super) fn build(
    source: &Connection,
    building: &Path,
    old: &fs::Metadata,
    progress: &mut dyn FnMut(&str),
) -> Result<Counts> {
    create_like(building, old)?;
    let target = open(building, false)?;
    // A crash discards this file, so it needs no journal until it is finished.
    target.execute_batch("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF")?;
    source.execute_batch("BEGIN")?;
    target.execute_batch("BEGIN")?;
    target.execute_batch(layout::TABLES)?;
    for (table, columns, order) in PLAIN {
        copy_plain(source, &target, table, columns, order)?;
    }
    target.execute(layout::MARK_LAYOUT, [])?;
    let scopes = journal_scopes(source)?;
    progress(&format!("{} scopes", scopes.len()));
    let mut keys = Vec::with_capacity(scopes.len());
    for (index, scope) in scopes.iter().enumerate() {
        let key = i64::try_from(index + 1).map_err(|_| Error::Invalid("scope count"))?;
        target.execute(ADD_KEY, params![key, scope])?;
        keys.push(ScopeRow::claim(&target, scope)?);
    }
    let mut batches = Batches::new(&target, "events", count(source, "events")?);
    {
        let mut select = source.prepare(OLD_EVENTS)?;
        let mut insert = target.prepare("INSERT INTO events VALUES (?,?,?,?,?,?)")?;
        for (scope, keyed) in scopes.iter().zip(keys.iter_mut()) {
            let mut rows = select.query([scope])?;
            while let Some(row) = rows.next()? {
                let seq: i64 = row.get(0)?;
                let event_id: String = row.get(1)?;
                let payload: String = row.get(2)?;
                let dedup: Option<String> = row.get(3)?;
                let dedup = dedup.as_deref().map(layout::digest_bytes).transpose()?;
                // Text that is not JSON stays exactly as it was.
                let (form, stored) = match serde_json::from_str::<Value>(&payload) {
                    Ok(value) => keyed.stored(&target, &value, payload)?,
                    Err(_) => (None, payload),
                };
                insert.execute(params![keyed.key, seq, event_id, form, stored, dedup])?;
                batches.row(progress)?;
            }
        }
    }
    let events = batches.done;
    let mut batches = Batches::new(&target, "event_ids", count(source, "event_ids")?);
    {
        let mut select = source.prepare(OLD_IDS)?;
        let mut insert = target.prepare("INSERT INTO event_ids VALUES (?,?,?)")?;
        for (scope, keyed) in scopes.iter().zip(&keys) {
            let mut rows = select.query([scope])?;
            while let Some(row) = rows.next()? {
                let event_id: String = row.get(0)?;
                let digest: String = row.get(1)?;
                let digest = layout::digest_bytes(&digest)?;
                insert.execute(params![keyed.key, event_id, digest])?;
                batches.row(progress)?;
            }
        }
    }
    let event_ids = batches.done;
    let total = count(source, "derived_events")?;
    let mut batches = Batches::new(&target, "derived_events", total);
    if total > 0 {
        let mut select = source.prepare(OLD_DERIVED)?;
        let mut insert = target.prepare("INSERT INTO derived_events VALUES (?,?,?,?,?)")?;
        for (scope, keyed) in scopes.iter().zip(&keys) {
            let mut rows = select.query([scope])?;
            while let Some(row) = rows.next()? {
                let seq: i64 = row.get(0)?;
                let event_id: String = row.get(1)?;
                let payload: String = row.get(2)?;
                let batch: String = row.get(3)?;
                insert.execute(params![keyed.key, seq, event_id, payload, batch])?;
                batches.row(progress)?;
            }
        }
    }
    let derived = batches.done;
    progress("building unique indexes");
    target.execute_batch(layout::INDEXES)?;
    target.execute_batch("COMMIT")?;
    source.execute_batch("COMMIT")?;
    progress("checking the new file's integrity");
    let integrity: String = target.query_row("PRAGMA integrity_check", [], |row| row.get(0))?;
    if integrity != "ok" {
        return Err(Error::Refused(format!("new file integrity: {integrity}")));
    }
    target.execute_batch("PRAGMA journal_mode=DELETE")?;
    target.close().map_err(|(_, error)| Error::Sqlite(error))?;
    fs::File::open(building)?.sync_all()?;
    Ok(Counts {
        scopes: scopes.len() as u64,
        events,
        event_ids,
        derived,
    })
}

pub(super) fn copy_plain(
    source: &Connection,
    target: &Connection,
    table: &str,
    columns: &str,
    order: &str,
) -> Result<()> {
    if !exists(source, table)? {
        return Ok(());
    }
    let width = columns.split(',').count();
    let marks = vec!["?"; width].join(",");
    let sql = format!("INSERT INTO {table}({columns}) VALUES ({marks})");
    let mut insert = target.prepare(&sql)?;
    let sql = format!("SELECT {columns} FROM {table} ORDER BY {order}");
    let mut select = source.prepare(&sql)?;
    let mut rows = select.query([])?;
    while let Some(row) = rows.next()? {
        let mut values = Vec::with_capacity(width);
        for index in 0..width {
            values.push(row.get::<_, rusqlite::types::Value>(index)?);
        }
        insert.execute(rusqlite::params_from_iter(values))?;
    }
    Ok(())
}

/// Row count, highest sequence and SHA256 of some rows.
pub(super) struct Tally {
    pub(super) rows: u64,
    pub(super) highest: i64,
    pub(super) hasher: Sha256,
}

pub(super) type Summary = (u64, i64, String);

impl Tally {
    pub(super) fn new() -> Self {
        Self {
            rows: 0,
            highest: 0,
            hasher: Sha256::new(),
        }
    }
    pub(super) fn add(&mut self, sequence: Option<i64>, fields: &[Option<&[u8]>]) {
        self.rows += 1;
        if let Some(sequence) = sequence {
            self.highest = self.highest.max(sequence);
            self.hasher.update(sequence.to_le_bytes());
        }
        for field in fields {
            match field {
                None => self.hasher.update([0u8]),
                Some(bytes) => {
                    self.hasher.update([1u8]);
                    self.hasher.update((bytes.len() as u64).to_le_bytes());
                    self.hasher.update(bytes);
                }
            }
        }
    }
    pub(super) fn finish(self) -> Summary {
        let digest = layout::digest_hex(&self.hasher.finalize());
        (self.rows, self.highest, digest)
    }
}

pub(super) fn mismatch(table: &str, scope: &str) -> Error {
    Error::Refused(format!(
        "verification failed: {table} of scope {scope} differ"
    ))
}

/// Compare the file at `path` with the old journal, as every reader sees both.
pub(super) fn verify(
    source: &Connection,
    path: &Path,
    progress: &mut dyn FnMut(&str),
) -> Result<Counts> {
    let target = open(path, true)?;
    if layout::layout(&target)? != Layout::Keyed {
        return Err(refused("the new file lacks the keyed layout"));
    }
    source.execute_batch("BEGIN")?;
    target.execute_batch("BEGIN")?;
    let result = compare(source, &target, progress);
    source.execute_batch("COMMIT")?;
    target.execute_batch("COMMIT")?;
    result
}

pub(super) fn compare(
    source: &Connection,
    target: &Connection,
    progress: &mut dyn FnMut(&str),
) -> Result<Counts> {
    for (table, columns, order) in PLAIN {
        let sql = format!("SELECT {columns} FROM {table} ORDER BY {order}");
        let old = match exists(source, table)? {
            true => plain_tally(source, &sql)?,
            false => Tally::new().finish(),
        };
        let filter = match table {
            "meta" => " WHERE key<>'journal_layout'",
            _ => "",
        };
        let sql = format!("SELECT {columns} FROM {table}{filter} ORDER BY {order}");
        if plain_tally(target, &sql)? != old {
            return Err(mismatch(table, "(all)"));
        }
    }
    let scopes = journal_scopes(source)?;
    if count(target, "scope_keys")? != scopes.len() as u64 {
        return Err(refused("verification failed: scope keys differ"));
    }
    let mut old_events = source.prepare(OLD_EVENTS)?;
    let mut new_events = target.prepare(NEW_EVENTS)?;
    let mut old_ids = source.prepare(OLD_IDS)?;
    let mut new_ids = target.prepare(NEW_IDS)?;
    let mut old_derived = match exists(source, "derived_events")? {
        true => Some(source.prepare(OLD_DERIVED)?),
        false => None,
    };
    let mut new_derived = target.prepare(NEW_DERIVED)?;
    let mut counts = Counts {
        scopes: scopes.len() as u64,
        events: 0,
        event_ids: 0,
        derived: 0,
    };
    for (index, scope) in scopes.iter().enumerate() {
        let keyed = ScopeRow::find(target, scope)?;
        if keyed.key.is_none() {
            return Err(mismatch("keys", scope));
        }
        // Events: the text every reader sees, with its dedup key.
        let mut old = Tally::new();
        let mut rows = old_events.query([scope])?;
        while let Some(row) = rows.next()? {
            let event_id: String = row.get(1)?;
            let payload: String = row.get(2)?;
            let dedup: Option<String> = row.get(3)?;
            let fields = [
                Some(event_id.as_bytes()),
                Some(payload.as_bytes()),
                dedup.as_deref().map(str::as_bytes),
            ];
            old.add(Some(row.get(0)?), &fields);
        }
        let mut new = Tally::new();
        let mut rows = new_events.query([keyed.key])?;
        while let Some(row) = rows.next()? {
            let event_id: String = row.get(1)?;
            let payload = keyed.text(row.get(3)?, row.get(2)?)?;
            let dedup: Option<Vec<u8>> = row.get(4)?;
            let dedup = dedup.as_deref().map(layout::digest_hex);
            let fields = [
                Some(event_id.as_bytes()),
                Some(payload.as_bytes()),
                dedup.as_deref().map(str::as_bytes),
            ];
            new.add(Some(row.get(0)?), &fields);
        }
        let old = old.finish();
        if new.finish() != old {
            return Err(mismatch("events", scope));
        }
        counts.events += old.0;
        // Event IDs and the digest each one is bound to.
        let mut old = Tally::new();
        let mut rows = old_ids.query([scope])?;
        while let Some(row) = rows.next()? {
            let event_id: String = row.get(0)?;
            let digest: String = row.get(1)?;
            let fields = [Some(event_id.as_bytes()), Some(digest.as_bytes())];
            old.add(None, &fields);
        }
        let mut new = Tally::new();
        let mut rows = new_ids.query([keyed.key])?;
        while let Some(row) = rows.next()? {
            let event_id: String = row.get(0)?;
            let digest: Vec<u8> = row.get(1)?;
            let digest = layout::digest_hex(&digest);
            let fields = [Some(event_id.as_bytes()), Some(digest.as_bytes())];
            new.add(None, &fields);
        }
        let old = old.finish();
        if new.finish() != old {
            return Err(mismatch("event_ids", scope));
        }
        counts.event_ids += old.0;
        // Derived rows are copied unchanged.
        let old = match old_derived.as_mut() {
            Some(statement) => derived_tally(statement, [scope])?,
            None => Tally::new().finish(),
        };
        if derived_tally(&mut new_derived, [keyed.key])? != old {
            return Err(mismatch("derived_events", scope));
        }
        counts.derived += old.0;
        if (index + 1) % 1000 == 0 {
            let (done, total) = (index + 1, scopes.len());
            progress(&format!("verified {done}/{total} scopes"));
        }
    }
    // No row may sit under a key that names no scope, or be left out.
    for (table, rows) in [
        ("events", counts.events),
        ("event_ids", counts.event_ids),
        ("derived_events", counts.derived),
    ] {
        if count(target, table)? != rows || count(source, table)? != rows {
            return Err(mismatch(table, "(all)"));
        }
    }
    progress(&format!("verified {} scopes", scopes.len()));
    Ok(counts)
}

pub(super) fn plain_tally(connection: &Connection, sql: &str) -> Result<Summary> {
    let mut statement = connection.prepare(sql)?;
    let width = statement.column_count();
    let mut tally = Tally::new();
    let mut rows = statement.query([])?;
    while let Some(row) = rows.next()? {
        let mut fields = Vec::with_capacity(width);
        for index in 0..width {
            fields.push(typed(row.get_ref(index)?));
        }
        let fields: Vec<Option<&[u8]>> = fields.iter().map(|value| value.as_deref()).collect();
        tally.add(None, &fields);
    }
    Ok(tally.finish())
}

/// One SQLite value as typed bytes; NULL is none.
pub(super) fn typed(value: rusqlite::types::ValueRef<'_>) -> Option<Vec<u8>> {
    use rusqlite::types::ValueRef;
    let (tag, bytes) = match value {
        ValueRef::Null => return None,
        ValueRef::Integer(value) => (b'i', value.to_le_bytes().to_vec()),
        ValueRef::Real(value) => (b'r', value.to_bits().to_le_bytes().to_vec()),
        ValueRef::Text(value) => (b't', value.to_vec()),
        ValueRef::Blob(value) => (b'b', value.to_vec()),
    };
    let mut typed = vec![tag];
    typed.extend(bytes);
    Some(typed)
}

pub(super) fn derived_tally<P: rusqlite::Params>(
    statement: &mut Statement<'_>,
    scope: P,
) -> Result<Summary> {
    let mut tally = Tally::new();
    let mut rows = statement.query(scope)?;
    while let Some(row) = rows.next()? {
        let event_id: String = row.get(1)?;
        let payload: String = row.get(2)?;
        let batch: String = row.get(3)?;
        let fields = [
            Some(event_id.as_bytes()),
            Some(payload.as_bytes()),
            Some(batch.as_bytes()),
        ];
        tally.add(Some(row.get(0)?), &fields);
    }
    Ok(tally.finish())
}
