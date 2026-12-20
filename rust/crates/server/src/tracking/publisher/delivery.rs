//! A single durable, bounded window per Attempt. Its physical range can
//! include other Attempts which deliberately share this W&B Run.
use super::*;
use std::time::{SystemTime, UNIX_EPOCH};

const DRAIN_AFTER: u64 = 120;
const SETTLE_FOR: u64 = 60;

pub(super) fn now() -> Result<u64> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(why!(Error::Storage))?
        .as_secs())
}

#[derive(Serialize, Deserialize)]
pub(super) struct Window {
    wandb_id: String,
    after: i64,
    pub(super) through: i64,
    // The first physical step we have not completely checked. Saved in the
    // same document as seen, so losing either update just repeats a read.
    physical: i64,
    lines: i64,
    pub(super) seen: BTreeSet<i64>,
    pub(super) issued: u64,
    drained: Option<u64>,
    display_sent: bool,
}

#[derive(Deserialize)]
struct Page {
    physical: i64,
    lines: i64,
    more: bool,
    records: Vec<(i64, String)>,
}

pub(super) struct Delivery<'a, 'v, 'g> {
    pub(super) visit: &'a Visit<'v, 'g>,
    pub(super) session: &'a mut Session,
    pub(super) runtime: &'a Runtime,
    pub(super) cancelled: &'a AtomicBool,
}

impl Delivery<'_, '_, '_> {
    fn call(&mut self, request: &Value) -> Result<Value> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Err(Error::Transport);
        }
        self.session.call(self.runtime, request, self.cancelled)
    }

    /// None authorizes a repair of just the proven gaps. An incomplete
    /// physical page, a stale index or a read error never authorizes a log.
    pub(super) fn check(
        &mut self,
        job: &Value,
        saved: &mut Saved,
        confirmed: i64,
    ) -> Result<Option<Next>> {
        let visit = self.visit;
        let w = saved.pending.as_mut().ok_or(Error::Identity)?;
        if w.wandb_id != visit.wandb_id
            || w.after != confirmed
            || w.through <= confirmed
            || w.through > visit.total
            || w.through - confirmed > session::BATCH
            || !(0..=w.physical).contains(&w.lines)
            || w.seen.iter().any(|s| *s <= confirmed || *s > w.through)
        {
            return Err(Error::Identity);
        }
        let reply = self.call(&json!({
            "operation":"history", "api_key":job["api_key"], "route":job["route"],
            "wandb_id":visit.wandb_id, "scope_id":visit.scope, "physical":w.physical, "lines":w.lines
        }))?;
        if reply["index_pending"] == true {
            if now()?.saturating_sub(w.issued) >= DRAIN_AFTER {
                // Expose persistent coverage problems and use normal failure
                // backoff without ever interpreting a short page as a gap.
                return Err(Error::Publication("WANDB_HISTORY_NOT_READY"));
            }
            return Ok(Some(Next::Verify));
        }
        let page: Page = serde_json::from_value(reply).map_err(why!(Error::Transport))?;
        if page.physical < w.physical
            || page.physical - w.physical > session::BATCH
            || page.lines < w.lines
            || page.lines - w.lines > page.physical - w.physical
            || page.records.len() as i64 > page.lines - w.lines
        {
            return Err(Error::Transport);
        }
        if !page.records.is_empty() {
            let events = visit
                .store
                .publication_ids(visit.guard, visit.scope, confirmed, w.through)
                .map_err(why!(Error::Storage))?;
            for (seq, id) in page.records {
                if seq <= confirmed
                    || seq > w.through
                    || events.get((seq - confirmed - 1) as usize) != Some(&(seq, id))
                    || !w.seen.insert(seq)
                {
                    return Err(Error::Publication("WANDB_HISTORY_CONFLICT"));
                }
            }
        }
        let changed = page.physical != w.physical;
        w.physical = page.physical;
        w.lines = page.lines;
        if w.seen.len() as i64 == w.through - confirmed {
            let through = w.through;
            advance(visit, through, w.display_sent)?;
            let current = w.display_sent && through == visit.total;
            saved.pending = None;
            save(
                visit,
                saved,
                if current { "SYNCED" } else { "PENDING" },
                None,
            )?;
            return Ok(Some(Next::More));
        }

        let at = now()?;
        let mut persist = changed;
        if changed && w.drained.is_some() {
            w.drained = Some(at);
        }
        if !page.more {
            if let Some(drained) = w.drained {
                if at.saturating_sub(drained) >= SETTLE_FOR {
                    return Ok(None);
                }
            } else if at.saturating_sub(w.issued) >= DRAIN_AFTER {
                // Flush the writer before deciding a missing row was lost.
                // Require another, stable, complete read after this flush.
                let closed = self.call(&json!({"operation":"close","wandb_id":visit.wandb_id}))?;
                if closed["closed"] != true {
                    return Err(Error::Transport);
                }
                w.drained = Some(now()?);
                persist = true;
            }
        }
        if persist {
            save(visit, saved, "PENDING", None)?;
        }
        Ok(Some(if page.more { Next::More } else { Next::Verify }))
    }

    pub(super) fn write(
        &mut self,
        job: &Value,
        saved: &mut Saved,
        confirmed: i64,
        through: i64,
        frames: Vec<Value>,
    ) -> Result<Next> {
        let visit = self.visit;
        let mut physical = 0;
        if through > confirmed {
            let mut open = job.clone();
            open["operation"] = json!("begin");
            let start = self.call(&open)?;
            physical = start["physical"]
                .as_i64()
                .filter(|i| *i >= 0)
                .ok_or(Error::Transport)?;
            let lines = start["lines"]
                .as_i64()
                .filter(|i| (0..=physical).contains(i))
                .ok_or(Error::Transport)?;
            let w = saved.pending.get_or_insert_with(|| Window {
                wandb_id: visit.wandb_id.into(),
                after: confirmed,
                through,
                physical,
                lines,
                seen: BTreeSet::new(),
                issued: 0,
                drained: None,
                display_sent: false,
            });
            if w.through != through || through > visit.total {
                return Err(Error::Identity);
            }
            if w.physical != physical || w.lines != lines {
                // A shared Run grew between the read and the new session.
                return Ok(Next::Verify);
            }
            w.issued = now()?;
            w.drained = None;
            w.display_sent = false;
            saved.ever_opened = true;
            save(visit, saved, "PENDING", None)?;
        }
        for mut frame in frames {
            let rows = frame["history"].as_array().ok_or(Error::Identity)?.len();
            if saved.ever_opened {
                frame["resume"] = json!("must");
            }
            if rows > 0 {
                frame["physical"] = json!(physical);
            }
            let applied = self.call(&frame)?;
            if applied["applied"] != true || applied["rows"] != rows {
                return Err(Error::Transport);
            }
            physical = physical.checked_add(rows as i64).ok_or(Error::Identity)?;
        }
        if let Some(w) = saved.pending.as_mut() {
            w.display_sent = true;
            save(visit, saved, "PENDING", None)?;
            return self.check(job, saved, confirmed)?.ok_or(Error::Identity);
        }
        // Summary-only catch-up after an interrupted write.
        saved.ever_opened = true;
        advance(visit, confirmed, true)?;
        save(visit, saved, "SYNCED", None)?;
        Ok(Next::More)
    }
}
