//! Bounded reads for metric columns and named queries. Scan the same sources
//! in reverse presentation order so a listing can stop at the newest match.
use super::*;
use std::collections::BTreeSet;

const LIMIT: Error = Error::Invalid("metric history exceeds read budget");
const TRAINING: &str = "SELECT form,payload FROM events
    WHERE scope_key=? AND json_extract(payload,'$.kind')='metrics' ORDER BY seq DESC";
const DERIVED: &str = "SELECT NULL,payload FROM derived_events
    WHERE scope_key=? AND json_extract(payload,'$.kind')!='metric_table' ORDER BY seq DESC";

pub(crate) enum Selection<'a> {
    History(&'a [String]),
    Columns {
        names: &'a [String],
        throughput: Option<fn(&str) -> bool>,
    },
}

impl Store {
    pub(crate) fn selected_metrics(
        &self,
        guard: &RecordGuard<'_>,
        attempt: &str,
        selection: Selection<'_>,
    ) -> Result<Vec<Value>> {
        self.selected_within(guard, attempt, selection, 500_000)
    }

    /// Read at most `scan_rows` journal rows. A history that needs more is refused. A
    /// listing keeps the columns it has found: one that no row holds must not hide them.
    pub(in crate::records) fn selected_within(
        &self,
        guard: &RecordGuard<'_>,
        attempt: &str,
        selection: Selection<'_>,
        mut scan_rows: usize,
    ) -> Result<Vec<Value>> {
        self.require_guard(guard)?;
        let scope = Scope::new(&guard.project, &guard.run, attempt).encoded()?;
        let (names, latest, mut throughput) = match selection {
            Selection::History(names) => (names, false, None),
            Selection::Columns { names, throughput } => (names, true, throughput),
        };
        let mut wanted: BTreeSet<_> = names.iter().map(String::as_str).collect();
        if wanted.is_empty() {
            return Err(Error::Invalid("missing metric selection"));
        }
        let items = self.database.read_only(|connection| -> Result<_> {
            let keyed = ScopeRow::find(connection, &scope)?;
            let mut out = Vec::new();
            let mut scan_bytes = 64 * 1024 * 1024usize;
            let mut recent = 16usize;
            // Derived evaluations follow training in the public history. Keep
            // the existing expanded output budgets independently for each.
            'sources: for (sql, mut bytes, mut count) in [
                (DERIVED, 2 * 1024 * 1024usize, 10_000usize),
                (TRAINING, 8 * 1024 * 1024usize, 100_000usize),
            ] {
                let mut stmt = connection.prepare(sql)?;
                let mut rows = stmt.query([keyed.key])?;
                while let Some(row) = rows.next()? {
                    // Optional throughput must not turn an active row with
                    // all its requested columns into a full history scan.
                    if recent == 0 {
                        throughput = None;
                        if wanted.is_empty() {
                            break;
                        }
                    }
                    recent = recent.saturating_sub(1);
                    let rusqlite::types::ValueRef::Text(raw) = row.get_ref(1)? else {
                        return Err(Error::Invalid("metric payload"));
                    };
                    let (Some(rows_left), Some(bytes_left)) =
                        (scan_rows.checked_sub(1), scan_bytes.checked_sub(raw.len()))
                    else {
                        if latest {
                            break 'sources;
                        }
                        return Err(LIMIT);
                    };
                    scan_rows = rows_left;
                    scan_bytes = bytes_left;
                    let payload =
                        std::str::from_utf8(raw).map_err(|_| Error::Invalid("metric text"))?;
                    // The name is never templated. Escaped strings require
                    // decoding before we can rule out a match.
                    if throughput.is_none()
                        && !payload.contains('\\')
                        && !wanted.iter().any(|name| payload.contains(*name))
                    {
                        continue;
                    }
                    let mut event: Value = serde_json::from_str(payload)?;
                    let observations = event["observations"]
                        .as_array_mut()
                        .ok_or(Error::Invalid("metric observations array"))?;
                    for mut item in observations.drain(..).rev() {
                        let name = item["name"]
                            .as_str()
                            .ok_or(Error::Invalid("metric observation name"))?;
                        let rate = throughput.is_some_and(|is_rate| is_rate(name))
                            && item["value"].as_f64().is_some();
                        if !wanted.contains(name) && !rate {
                            continue;
                        }
                        if latest {
                            wanted.remove(name);
                        }
                        if rate {
                            throughput = None;
                        }
                        keyed.restore_observation(row.get(0)?, &mut item)?;
                        bytes = bytes
                            .checked_sub(serde_json::to_vec(&item)?.len())
                            .ok_or(LIMIT)?;
                        count = count.checked_sub(1).ok_or(LIMIT)?;
                        if out.len() >= 100_000 {
                            return Err(LIMIT);
                        }
                        out.push(item);
                        if wanted.is_empty() && throughput.is_none() {
                            out.reverse();
                            return Ok(out);
                        }
                    }
                }
            }
            out.reverse();
            Ok(out)
        })?;
        self.require_guard(guard)?;
        Ok(items)
    }
}
