//! Checkpoint-driven evaluation. The durable queue never holds a transaction
//! across scheduler I/O. Child Run and action identities survive any restart.
use crate::{
    api::{Api, Query, View},
    records::{Error, Result},
    runs,
    storage::SqliteDatabase,
};
use ml_exp_core::{
    canonical,
    checkpoints::{Context, Reference},
    first_submission::native::{Approval, creation::Request},
    periodic::Plan,
    records::Scope,
};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{path::Path, sync::Arc};
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

const SCHEMA: &str = "CREATE TABLE IF NOT EXISTS jobs(
 id TEXT PRIMARY KEY, project TEXT NOT NULL, parent TEXT NOT NULL, attempt TEXT NOT NULL,
 checkpoint TEXT NOT NULL, step INTEGER NOT NULL, payload TEXT NOT NULL,
 state TEXT NOT NULL, action TEXT, done INTEGER NOT NULL DEFAULT 0,
 touched INTEGER NOT NULL DEFAULT 0, failures INTEGER NOT NULL DEFAULT 0,
 UNIQUE(project,parent,attempt,step));
 CREATE INDEX IF NOT EXISTS eval_ready ON jobs(done,touched);";
fn db(root: &Path) -> SqliteDatabase {
    SqliteDatabase::new(root.join("periodic-eval.sqlite"))
}

#[derive(Serialize, Deserialize)]
struct Job {
    ctx: Context,
    reference: Reference,
    plan: Plan,
    parent_sha: String,
    step: u64,
    request: Request,
}
struct Pending {
    job: Job,
    action: Option<String>,
    failures: u32,
}
impl Job {
    fn id(&self) -> &str {
        &self.request.run_id
    }
    fn build(
        parent: &Request,
        ctx: &Context,
        parent_sha: &str,
        document: &Value,
    ) -> Result<Option<Self>> {
        let Some(plan) = parent.periodic_eval.as_ref() else {
            return Ok(None);
        };
        let step = document["step"]
            .as_u64()
            .ok_or(Error::Invalid("checkpoint step"))?;
        if !plan.due(step) {
            return Ok(None);
        }
        let reference = Reference {
            run_id: ctx.run_id.clone(),
            attempt_id: ctx.attempt_id.clone(),
            checkpoint_id: document["checkpoint_id"]
                .as_str()
                .ok_or(Error::Invalid("checkpoint identity"))?
                .into(),
        };
        let hash = canonical::digest(&json!([
            "periodic.v1",
            ctx.project,
            parent_sha,
            reference,
            plan
        ]))
        .map_err(|_| Error::Invalid("evaluation identity"))?;
        let id = format!("eval-{}-{step}-{}", plan.label, &hash[..24]);
        let request = plan
            .child(parent, &ctx.source_id, &reference, &id)
            .map_err(Error::Invalid)?;
        Ok(Some(Self {
            ctx: ctx.clone(),
            reference,
            plan: plan.clone(),
            parent_sha: parent_sha.into(),
            step,
            request,
        }))
    }
}

/// Reserve before publishing the receipt. Dispatch independently reopens and
/// validates that receipt. Bounded across retries of the same training Run.
pub(crate) fn enqueue(
    root: &Path,
    parent: &Request,
    context: &Context,
    parent_sha: &str,
    document: &Value,
) -> Result<()> {
    let Some(job) = Job::build(parent, context, parent_sha, document)? else {
        return Ok(());
    };
    db(root).initialize(||Ok(()),|tx| -> Result<()> {
        tx.execute_batch(SCHEMA)?;
        let n:u32=tx.query_row("SELECT COUNT(*) FROM jobs WHERE project=? AND parent=?",
            params![context.project,context.run_id],|row|row.get(0))?;
        if n<job.plan.max_jobs {
            tx.execute("INSERT INTO jobs(id,project,parent,attempt,checkpoint,step,payload,state) VALUES (?,?,?,?,?,?,?,'WAITING_ARCHIVE') ON CONFLICT DO NOTHING",
                params![job.id(),context.project,context.run_id,context.attempt_id,job.reference.checkpoint_id,i64::try_from(job.step).map_err(|_|Error::Invalid("checkpoint step"))?,serde_json::to_string(&job)?])?;
        }
        Ok(())
    })
}
pub(crate) fn pinned(root: &Path, c: &Context, id: &str) -> Result<bool> {
    let db = db(root);
    if !db.path().try_exists()? {
        return Ok(false);
    }
    db.read_only(|conn|Ok(conn.query_row("SELECT EXISTS(SELECT 1 FROM jobs WHERE project=? AND parent=? AND attempt=? AND checkpoint=? AND done=0)",
        params![c.project,c.run_id,c.attempt_id,id],|row|row.get(0))?))
}
pub(crate) fn report(
    root: &Path,
    project: &str,
    parent: &str,
    attempt: &str,
) -> Result<Vec<Value>> {
    let db = db(root);
    if !db.path().try_exists()? {
        return Ok(vec![]);
    }
    db.read_only(|conn|{
        let mut q=conn.prepare("SELECT id,step,checkpoint,state,action,done FROM jobs WHERE project=? AND parent=? AND attempt=? ORDER BY step")?;
        let mut rows=q.query(params![project,parent,attempt])?;
        let mut out=vec![];
        while let Some(r)=rows.next()?{
            out.push(json!({"run_id":r.get::<_,String>(0)?,"step":r.get::<_,i64>(1)?,"checkpoint_id":r.get::<_,String>(2)?,"state":r.get::<_,String>(3)?,"submission_id":r.get::<_,Option<String>>(4)?,"protected":!r.get::<_,bool>(5)?}));
        }
        Ok(out)
    })
}
fn pending(db: &SqliteDatabase) -> Result<Vec<Pending>> {
    db.read_only(|conn| {
        let mut q = conn.prepare(
            "SELECT payload,action,failures FROM jobs WHERE done=0 ORDER BY touched,rowid LIMIT 8",
        )?;
        let mut rows = q.query([])?;
        let mut out = vec![];
        while let Some(r) = rows.next()? {
            out.push(Pending {
                job: serde_json::from_str(&r.get::<_, String>(0)?)?,
                action: r.get(1)?,
                failures: r.get(2)?,
            });
        }
        Ok(out)
    })
}
fn update(
    db: &SqliteDatabase,
    id: &str,
    state: &str,
    action: Option<&str>,
    done: bool,
    failure: bool,
) -> Result<()> {
    db.transaction(||Ok(()),|tx| -> Result<()> {
        tx.execute("UPDATE jobs SET state=?,action=COALESCE(?,action),done=?,touched=unixepoch(),failures=CASE WHEN ? THEN failures+1 ELSE 0 END WHERE id=? AND done=0",
            params![state,action,done,failure,id])?;
        Ok(())
    })
}
type Drive<T> = std::result::Result<T, crate::error::Error>;
fn evidence() -> crate::error::Error {
    crate::error::error(
        503,
        "EVAL_EVIDENCE_PENDING",
        "evaluation evidence unavailable",
    )
}
fn missing_receipt() -> crate::error::Error {
    crate::error::error(
        503,
        "EVAL_RECEIPT_PENDING",
        "evaluator has no complete training receipt",
    )
}
fn invalid() -> crate::error::Error {
    crate::error::error(422, "EVAL_INVALID_OUTPUT", "evaluation output invalid")
}
enum Next {
    Wait(&'static str),
    Bound(String),
    End(&'static str),
}

impl Job {
    fn submit(&self, api: &Api, context: runs::Context<'_>) -> Drive<Next> {
        let project = &self.ctx.project;
        self.request.validate(project).map_err(|_| {
            crate::error::error(422, "EVAL_INVALID_REQUEST", "invalid evaluation job")
        })?;
        let cloud = api.cloud_only()?;
        let approval = Approval {
            max_gpu_hours: f64::from(self.plan.gpus) * self.plan.walltime_seconds as f64 / 3600.0,
            reason: format!(
                "periodic evaluation of {} at step {}",
                self.ctx.run_id, self.step
            ),
        };
        let child = self.id();
        let view = if cloud.accepts(&self.request.executor) {
            cloud.create_run(project, self.request.clone(), context.now)?;
            cloud.prepare(
                project,
                child,
                approval,
                context.now,
                context.expires,
                context.transition_id,
            )?
        } else {
            let slurm = api.slurm_only()?;
            slurm.create_run(project, self.request.clone(), context.now)?;
            slurm.prepare(project, child, approval, context)?
        };
        if view["run_id"] != child || view["attempt_id"] != "attempt-001" {
            return Ok(Next::End("IDENTITY_CONFLICT"));
        }
        Ok(Next::Bound(
            view["submission_id"].as_str().ok_or_else(evidence)?.into(),
        ))
    }
    fn drive(&self, api: &Api, action: Option<&str>) -> Drive<Next> {
        let c = &self.ctx;
        let (now, transition) = crate::projects::transition_context()?;
        let ts = OffsetDateTime::parse(&now, &Rfc3339).map_err(|_| evidence())?;
        let expires = (ts + time::Duration::hours(1))
            .format(&Rfc3339)
            .map_err(|_| evidence())?;
        let unix = ts.unix_timestamp() as f64;
        let context = runs::Context {
            now: &now,
            expires: &expires,
            transition_id: &transition,
        };
        let registry = crate::checkpoints::Store::open_existing(api.periodic_root())
            .map_err(|_| evidence())?;
        let Some((doc, Some(_))) = registry
            .archived(c, &self.reference.checkpoint_id)
            .map_err(|_| evidence())?
        else {
            return Err(evidence());
        };
        if doc["step"].as_u64() != Some(self.step) {
            return Ok(Next::End("CHECKPOINT_MISMATCH"));
        }
        let store = crate::records::Store::read_only(api.periodic_root());
        {
            let guard = store.guard(&c.project, &c.run_id).map_err(|_| evidence())?;
            let binding = store
                .binding(&guard)
                .map_err(|_| evidence())?
                .ok_or_else(evidence)?;
            if binding["config"]["ml_expd"]["native_run_sha256"] != self.parent_sha {
                return Ok(Next::End("PARENT_CHANGED"));
            }
        }
        let Some(action) = action else {
            return self.submit(api, context);
        };
        let sub = api.submission(action, unix)?;
        if sub["project"] != c.project
            || sub["run_id"] != self.id()
            || sub["attempt_id"] != "attempt-001"
        {
            return Ok(Next::End("SUBMISSION_MISMATCH"));
        }
        match sub["status"].as_str() {
            Some("PREPARED") => {
                if sub["next_action"] == "REPREPARE" {
                    return Ok(Next::End("GATE_EXPIRED"));
                }
                let op = runs::Operation::Execute {
                    confirmation: format!("EXECUTE {action}"),
                    reason: "Authorized periodic checkpoint evaluation".into(),
                };
                runs::apply(api.action_owner(action)?, action, op, context)?;
                return Ok(Next::Wait("SUBMITTED"));
            }
            Some("EXECUTING") => return Ok(Next::Wait("SUBMITTING")),
            Some("RECONCILE_REQUIRED") => {
                runs::apply(
                    api.action_owner(action)?,
                    action,
                    runs::Operation::Reconcile,
                    context,
                )?;
                return Ok(Next::Wait("RECONCILING"));
            }
            Some("VERIFIED") => {}
            _ => return Ok(Next::End("SUBMISSION_BLOCKED")),
        }
        let run = api.query(
            Query {
                project: c.project.clone(),
                run: self.id().into(),
                view: View::Run,
            },
            unix,
        )?;
        if run["current_attempt_id"] != "attempt-001" {
            return Ok(Next::End("CHILD_CHANGED"));
        }
        match run["scheduler_state"].as_str() {
            Some("SUCCEEDED") => {}
            Some("FAILED" | "PREEMPTED" | "TIMEOUT" | "CANCELLED") => {
                return Ok(Next::End("EVALUATION_FAILED"));
            }
            Some("RUNNING") => return Ok(Next::Wait("RUNNING")),
            _ => return Ok(Next::Wait("QUEUED")),
        }
        let history = runs::apply(
            api.action_owner(action)?,
            action,
            runs::Operation::History,
            context,
        )?;
        if history["status"] != "COMPLETE" {
            return Err(missing_receipt());
        }
        if history["invalid_lines"].as_u64().unwrap_or(0) > 0 {
            return Err(invalid());
        }
        let scope = Scope::new(&c.project, self.id(), "attempt-001")
            .encoded()
            .map_err(|_| evidence())?;
        let observations = {
            let guard = store.guard(&c.project, self.id()).map_err(|_| evidence())?;
            let receipt = store
                .latest_lifecycle(&guard, &scope)
                .map_err(|_| evidence())?;
            if !ml_exp_core::records::ended(&receipt) {
                return Err(missing_receipt());
            }
            if receipt["state"] != "SUCCEEDED" {
                return Ok(Next::End("EVALUATOR_UNSUCCESSFUL"));
            }
            let rows = store
                .metric_records_bounded(&guard, "attempt-001", 2 * 1024 * 1024, 5000)
                .map_err(|_| invalid())?;
            let mut results = self
                .plan
                .results(&rows, self.step, &self.reference.checkpoint_id)
                .map_err(|_| invalid())?;
            let mut names = std::collections::BTreeSet::new();
            for table in store
                .metric_tables(&guard, "attempt-001")
                .map_err(|_| invalid())?
            {
                let item = self
                    .plan
                    .table(table, self.step, &self.reference.checkpoint_id)
                    .map_err(|_| invalid())?;
                if !names.insert(item["name"].as_str().ok_or_else(invalid)?.to_owned()) {
                    return Err(invalid());
                }
                results.push(item);
            }
            if results.len() > ml_exp_core::records::DERIVED_MAX_RECORDS {
                return Err(invalid());
            }
            results
        };
        let parent = api.run_owner(&c.project, &c.run_id)?;
        let (_fence, records) = match &parent {
            runs::Owner::Cloud(parent) => {
                parent.derived_journal(&c.project, &c.run_id, &c.attempt_id)?
            }
            runs::Owner::Slurm(parent) => {
                parent.derived_journal(&c.project, &c.run_id, &c.attempt_id)?
            }
        };
        let guard = records
            .guard(&c.project, &c.run_id)
            .map_err(|_| evidence())?;
        let bound = records
            .binding(&guard)
            .map_err(|_| evidence())?
            .ok_or_else(evidence)?;
        let config = &bound["config"]["ml_expd"];
        if config["native_run_sha256"] != self.parent_sha {
            return Ok(Next::End("PARENT_CHANGED"));
        }
        let mut observations = observations;
        for obs in &mut observations {
            obs["protocol_id"] = config["evaluation"]["protocol_id"].clone();
            if obs.get("table").is_none() {
                crate::read_model::validate_journal_observations(
                    std::slice::from_ref(obs),
                    &config["evaluation"],
                )
                .map_err(|_| invalid())?;
            }
        }
        let scope = Scope::new(&c.project, &c.run_id, &c.attempt_id)
            .encoded()
            .map_err(|_| evidence())?;
        let digest = canonical::digest(&json!([self.id(), self.reference, &observations]))
            .map_err(|_| invalid())?;
        records
            .append_periodic(&guard, &scope, &digest, &now, &observations)
            .map_err(|e| match e {
                Error::DerivedNameConflict => invalid(),
                _ => evidence(),
            })?;
        api.invalidate_run_list_cache(&c.project, &c.run_id);
        Ok(Next::End("PUBLISHED"))
    }
}

fn tick(api: &Api, stop: &crate::background::Stop) -> Result<()> {
    let db = db(api.periodic_root());
    if !db.path().try_exists()? {
        return Ok(());
    }
    for row in pending(&db)? {
        if stop.requested() {
            break;
        }
        let id = row.job.id();
        match row.job.drive(api, row.action.as_deref()) {
            Ok(Next::Bound(id_action)) => {
                update(&db, id, "PREPARED", Some(&id_action), false, false)?
            }
            Ok(Next::Wait(s)) => update(&db, id, s, None, false, false)?,
            Ok(Next::End(s)) => update(&db, id, s, None, true, false)?,
            Err(e) => {
                if e.code == "EVAL_RECEIPT_PENDING" && row.failures >= 119 {
                    update(&db, id, "EVAL_RECEIPT_MISSING", None, true, true)?;
                    continue;
                }
                let settled = matches!(e.status, 400 | 403 | 422)
                    || (row.failures >= 89 && row.action.is_none());
                update(&db, id, e.code, None, settled, true)?;
            }
        }
    }
    Ok(())
}
pub fn start(api: Arc<Api>) -> std::io::Result<crate::background::Worker> {
    crate::background::Worker::spawn("periodic-eval", move |stop| {
        while !stop.requested() {
            if tick(&api, stop).is_err() {
                eprintln!("periodic evaluation queue unavailable, retrying");
            }
            for _ in 0..15 {
                if !stop.pause() {
                    return;
                }
            }
        }
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> Request {
        serde_json::from_value(json!({"run_id":"train","command":["python","train.py"],"executor":"pai",
          "runtime_id":format!("runtime.{}","1".repeat(64)),"resources":{"gpus":2,"memory_gb":32},"seed":0,
          "checkpoint_glob":"state/*.pt","checkpoint_archive":"all","walltime_seconds":4000,"env":{"TRAIN_ONLY":"private"},
          "periodic_eval":{"label":"short","every_steps":2000,"max_jobs":1,"executor":"polaris","runtime_id":format!("runtime.{}","2".repeat(64)),
          "command":["bash","evaluate.sh"],"gpus":1,"cpus":4,"memory_gb":16,"walltime_seconds":900}})).unwrap()
    }
    #[test]
    fn reservation_is_idempotent_capped_and_protects_the_exact_archive() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let req = request();
        req.validate("demo").unwrap();
        let ctx = Context {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
            source_id: format!("source.{}", "1".repeat(64)),
            image_id: "image".into(),
            storage_scope: "scope".into(),
            state_root: "state".into(),
        };
        let id = format!("checkpoint.{}", "3".repeat(64));
        let document = |step: u64| json!({"step":step,"checkpoint_id":id});
        for step in [0, 500, 2000, 2000, 4000] {
            enqueue(root, &req, &ctx, "parent", &document(step)).unwrap();
        }
        let jobs = pending(&db(root)).unwrap();
        assert_eq!(jobs.len(), 1);
        let job = &jobs[0].job;
        job.request.validate("demo").unwrap();
        assert_eq!(job.step, 2000);
        assert_eq!(job.request.executor, "polaris");
        assert_eq!(
            job.request.code_source_id.as_deref(),
            Some(ctx.source_id.as_str())
        );
        assert!(
            job.request.env.is_empty()
                && job.request.periodic_eval.is_none()
                && job.request.no_checkpoints
        );
        assert!(pinned(root, &ctx, &id).unwrap());
        update(
            &db(root),
            job.id(),
            "PREPARED",
            Some("action"),
            false,
            false,
        )
        .unwrap();
        assert_eq!(
            pending(&db(root)).unwrap()[0].action.as_deref(),
            Some("action")
        );
        update(&db(root), job.id(), "PUBLISHED", None, true, false).unwrap();
        assert!(!pinned(root, &ctx, &id).unwrap());
        assert_eq!(
            report(root, "demo", "train", "attempt-001").unwrap()[0]["state"],
            "PUBLISHED"
        );
        assert!(pending(&db(root)).unwrap().is_empty());
    }
    #[test]
    fn late_evaluations_cannot_write_the_current_step_or_overwrite_training_keys() {
        let plan = request().periodic_eval.unwrap();
        let table = json!({"name":"eval/lengths","columns":["x"],"rows":[[1]],"step":2000});
        assert!(plan.table(table.clone(), 3500, "ckpt").is_err());
        assert_eq!(
            plan.table(table, 2000, "ckpt").unwrap()["table"]["name"],
            "eval/short/lengths"
        );
        let score =
            json!({"name":"eval/recall","step":2000,"status":"VALID","value":0.3,"unit":"1"});
        let rows = [score.clone(), json!({"name":"train/loss"})];
        let result = plan.results(&rows, 2000, "ckpt").unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0]["name"], "eval/short/recall");
        let mut scored = result[0].clone();
        scored["protocol_id"] = json!("parent");
        crate::read_model::validate_journal_observations(
            &[scored],
            &json!({"protocol_id":"parent"}),
        )
        .unwrap();
        assert!(plan.results(&rows, 3500, "ckpt").is_err());
        assert!(plan.results(&[score.clone(), score], 2000, "ckpt").is_err());
    }
}
