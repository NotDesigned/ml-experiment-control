//! Bounded reads for metric columns and named queries. Scan the same sources
//! in reverse presentation order so a listing can stop at the newest match.
use super::*;
use std::collections::BTreeSet;

const LIMIT: Error = Error::Invalid("metric history exceeds read budget");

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
            let mut scan_rows = 500_000usize;
            // Derived evaluations follow training in the public history. Keep
            // the existing expanded output budgets independently for each.
            for (sql, mut bytes, mut count) in [
                ("SELECT length(CAST(payload AS BLOB)),NULL,payload FROM derived_events WHERE scope_key=? AND json_extract(payload,'$.kind')!='metric_table' ORDER BY seq DESC", 2 * 1024 * 1024usize, 10_000usize),
                ("SELECT length(CAST(payload AS BLOB)),form,payload FROM events WHERE scope_key=? AND json_extract(payload,'$.kind')='metrics' ORDER BY seq DESC", 8 * 1024 * 1024usize, 100_000usize),
            ] {
                let mut stmt = connection.prepare(sql)?;
                let mut rows = stmt.query([keyed.key])?;
                while let Some(row) = rows.next()? {
                    scan_rows = scan_rows.checked_sub(1).ok_or(LIMIT)?;
                    let length=usize::try_from(row.get::<_,i64>(0)?).map_err(|_| LIMIT)?;
                    scan_bytes = scan_bytes.checked_sub(length).ok_or(LIMIT)?;
                    let payload: String = row.get(2)?;
                    // The name is never templated. Escaped strings require
                    // decoding before we can rule out a match.
                    if throughput.is_none() && !payload.contains('\\')
                        && !wanted.iter().any(|name| payload.contains(*name)) {
                        continue;
                    }
                    let mut event:Value = serde_json::from_str(&payload)?;
                    let observations = event["observations"].as_array_mut()
                        .ok_or(Error::Invalid("metric observations array"))?;
                    for mut item in observations.drain(..).rev() {
                        let name = item["name"].as_str().ok_or(Error::Invalid("metric observation name"))?;
                        let rate = throughput.is_some_and(|is_rate| is_rate(name)) && item["value"].as_f64().is_some();
                        if !wanted.contains(name) && !rate {
                            continue;
                        }
                        if latest { wanted.remove(name); }
                        if rate { throughput = None; }
                        keyed.restore_observation(row.get(1)?, &mut item)?;
                        bytes = bytes.checked_sub(serde_json::to_vec(&item)?.len()).ok_or(LIMIT)?;
                        count = count.checked_sub(1).ok_or(LIMIT)?;
                        if out.len() >= 100_000 { return Err(LIMIT); }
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
