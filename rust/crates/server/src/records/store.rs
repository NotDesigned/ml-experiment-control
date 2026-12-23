use std::path::Path;

use ml_exp_core::records::{self, Event, ImportEmission, Scope};
use rusqlite::{OptionalExtension, params};
use serde_json::{Map, Value, json};

use super::{Error, Result};
use crate::{
    deletion::{Guard, RunFence},
    storage::SqliteDatabase,
};

use super::layout::{self, Layout, ScopeRow};

mod events;
mod lineage;
mod observations;
pub use lineage::{resolve_tracking_route, resolve_wandb_lineage};
pub use observations::LineageTarget;
use observations::{initialize_schema, lifecycle_text, truthy};

/// Training-time records and post-hoc derived batches share one sequence, so the
/// publisher proves both the same way; only publication reads them together.
/// Derived rows are always stored as full text.
const PUBLISHED: &str = "(SELECT scope_key,seq,event_id,form,payload FROM events UNION ALL SELECT scope_key,seq,event_id,NULL,payload FROM derived_events)";
const TRAINING_TOTAL: &str = "(SELECT COALESCE(MAX(seq),0) FROM events WHERE scope_key=KEY)";
const PUBLISHED_TOTAL: &str = "MAX((SELECT COALESCE(MAX(seq),0) FROM events WHERE scope_key=KEY),(SELECT COALESCE(MAX(seq),0) FROM derived_events WHERE scope_key=KEY))";
/// The key of the scope `SCOPE`, inside a total.
const KEY: &str = "(SELECT scope_key FROM scope_keys WHERE scope=SCOPE)";
const METRIC_ROWS: &str = "SELECT form,payload FROM events WHERE scope_key=? AND json_extract(payload,'$.kind')='metrics' ORDER BY seq";
const METRIC_SIZES: &str = "SELECT length(CAST(payload AS BLOB)),form,payload FROM events WHERE scope_key=? AND json_extract(payload,'$.kind')='metrics' ORDER BY seq";
const DERIVED_METRIC_SIZES: &str = "SELECT length(CAST(payload AS BLOB)),payload FROM derived_events WHERE scope_key=? AND json_extract(payload,'$.kind')!='metric_table' ORDER BY seq DESC";
const LATEST_LIFECYCLE: &str = "SELECT form,payload FROM events WHERE scope_key=? AND json_extract(payload,'$.kind')='lifecycle' ORDER BY seq DESC LIMIT 1";

pub struct Store {
    database: SqliteDatabase,
    read_only: bool,
    fence: RunFence,
}

/// All normal journal reads and writes require this same-Store guard.
/// Its shared deletion lock remains held through each SQLite commit.
pub struct RecordGuard<'a> {
    store: &'a Store,
    held: Guard<'a>,
    project: String,
    run: String,
    // Frozen binding-derived parents, proven while the global shared fence
    // is held. No normal writer can delete a parent until this guard drops.
    names: Vec<String>,
}
impl RecordGuard<'_> {
    pub fn project(&self) -> &str {
        &self.project
    }
    pub fn run(&self) -> &str {
        &self.run
    }
}

/// One post-hoc file accepted for an Attempt, identified by its SHA256.
#[derive(Clone, Debug, PartialEq)]
pub struct DerivedBatch {
    pub sha256: String,
    pub submitted_at: String,
    pub first: i64,
    pub last: i64,
    pub records: i64,
}
impl DerivedBatch {
    pub fn document(&self) -> Value {
        json!({"sha256":self.sha256,"submitted_at":self.submitted_at,"records":self.records,
            "first_sequence":self.first,"last_sequence":self.last,"source":"derived"})
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EventRow {
    pub seq: i64,
    pub event_id: String,
    pub payload: Value,
}
impl EventRow {
    pub fn document(&self) -> Value {
        json!({"seq":self.seq,"event_id":self.event_id,"payload":self.payload})
    }
}

/// Cumulative parsed input counts, independent of journal metric deduplication.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImportSummary {
    pub records: u64,
    pub invalid_lines: u64,
}
impl ImportSummary {
    pub fn document(&self) -> Value {
        json!({"status":"COMPLETE","records":self.records,"invalid_lines":self.invalid_lines})
    }
}

impl Store {
    /// New workspaces receive an explicit seed from the outer bootstrap shell.
    /// Existing workspace bytes, table paths and row sequences never change.
    pub fn open(registry_root: &Path, workspace_seed: &str) -> Result<Self> {
        let store = Self::read_only(registry_root);
        let store = Self {
            read_only: false,
            ..store
        };
        let bootstrap = store.fence.shared()?;
        store.database.initialize(
            || Ok(()),
            |transaction| initialize_schema(transaction, workspace_seed),
        )?;
        drop(bootstrap);
        Ok(store)
    }
    pub fn read_only(registry_root: &Path) -> Self {
        let database = SqliteDatabase::new(registry_root.join("tracking/outbox.sqlite"));
        Self {
            database,
            read_only: true,
            fence: RunFence::new(registry_root),
        }
    }
    pub fn path(&self) -> &Path {
        self.database.path()
    }
    fn workspace(&self) -> Result<String> {
        self.database.read_only(|connection| -> Result<_> {
            Ok(
                connection.query_row(
                    "SELECT value FROM meta WHERE key='workspace'",
                    [],
                    |row| row.get(0),
                )?,
            )
        })
    }

    pub fn workspace_id(&self, guard: &RecordGuard<'_>) -> Result<String> {
        self.require_guard(guard)?;
        let value = self.workspace()?;
        self.require_guard(guard)?;
        Ok(value)
    }

    fn binding_raw(&self, project: &str, run: &str) -> Result<Option<Value>> {
        self.database.read_only(|connection| -> Result<_> {
            let row:Option<(String,String)>=connection.query_row("SELECT route,config FROM runs WHERE project=? AND run=?",params![project,run],|row|Ok((row.get(0)?,row.get(1)?))).optional()?;
            row.map(|(route,config)|Ok(json!({"route":serde_json::from_str::<Value>(&route)?,"config":serde_json::from_str::<Value>(&config)?}))).transpose()
        })
    }

    pub fn guard(&self, project: &str, run: &str) -> Result<RecordGuard<'_>> {
        let held = self.fence.existing_observation_guard(project, run)?;
        let names = match self.binding_raw(project, run)? {
            Some(binding) => records::fence_names(run, &binding["config"])?,
            None => vec![run.to_owned()],
        };
        for name in &names {
            held.require_observed_live(project, name)?;
        }
        Ok(RecordGuard {
            store: self,
            held,
            project: project.into(),
            run: run.into(),
            names,
        })
    }
    fn require_guard(&self, guard: &RecordGuard<'_>) -> Result<()> {
        if !std::ptr::eq(self, guard.store) {
            return Err(Error::Guard);
        }
        for name in &guard.names {
            guard.held.require_observed_live(&guard.project, name)?;
        }
        Ok(())
    }
    fn require_scope(&self, guard: &RecordGuard<'_>, scope: &str) -> Result<()> {
        self.require_guard(guard)?;
        let parsed = Scope::parse(scope)?;
        if parsed.project != guard.project || parsed.run != guard.run {
            return Err(Error::Scope);
        }
        let bound:bool=self.database.read_only(|connection| -> Result<_> {Ok(connection.query_row("SELECT EXISTS(SELECT 1 FROM scopes s JOIN runs r ON r.project=s.project AND r.run=s.run WHERE s.id=? AND s.project=? AND s.run=?)",params![scope,guard.project,guard.run],|row|row.get(0))?)})?;
        if !bound {
            return Err(Error::Scope);
        }
        Ok(())
    }
    /// Every writable open creates the derived tables. A read-only Store may
    /// predate them, and sees only the training journal, as an older server did.
    fn published(&self) -> &'static str {
        if self.read_only { "events" } else { PUBLISHED }
    }
    /// The highest sequence of `scope`, an SQL term such as `?1` or `s.id`.
    fn total_sql(&self, scope: &str) -> String {
        let total = if self.read_only {
            TRAINING_TOTAL
        } else {
            PUBLISHED_TOTAL
        };
        total.replace("KEY", KEY).replace("SCOPE", scope)
    }
    /// Rows of a scope for publication, as stored.
    fn rows_sql(&self) -> String {
        format!(
            "SELECT seq,event_id,form,payload FROM {} WHERE scope_key=? AND seq>? ORDER BY seq LIMIT ?",
            self.published()
        )
    }
    pub fn bind(&self, guard: &RecordGuard<'_>, route: &Value, config: &Value) -> Result<()> {
        if self.read_only {
            return Err(Error::ReadOnly);
        }
        self.require_guard(guard)?;
        let bind_fence_names = records::fence_names(&guard.run, config)?;
        for name in &bind_fence_names {
            guard.held.require_observed_live(&guard.project, name)?;
        }
        let route = records::encoded(route)?;
        let config = records::encoded(config)?;
        self.database.transaction(
            || self.require_guard(guard),
            |tx| {
                self.require_guard(guard)?;
                tx.execute(
                    "INSERT OR IGNORE INTO runs VALUES (?,?,?,?)",
                    params![guard.project, guard.run, route, config],
                )?;
                let frozen: (String, String) = tx.query_row(
                    "SELECT route,config FROM runs WHERE project=? AND run=?",
                    params![guard.project, guard.run],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )?;
                if frozen != (route, config) {
                    return Err(Error::FrozenIdentity);
                }
                for name in &bind_fence_names {
                    guard.held.require_observed_live(&guard.project, name)?;
                }
                self.require_guard(guard)?;
                Ok(())
            },
        )
    }

    pub fn scope(&self, guard: &RecordGuard<'_>, attempt: &str) -> Result<String> {
        if self.read_only {
            return Err(Error::ReadOnly);
        }
        self.require_guard(guard)?;
        let binding = self
            .binding_raw(&guard.project, &guard.run)?
            .ok_or(Error::Unbound)?;
        let route = binding["route"]
            .as_object()
            .ok_or(Error::Invalid("frozen route object"))?;
        let scope = Scope::new(&guard.project, &guard.run, attempt).encoded()?;
        let wandb_id = records::wandb_id(&self.workspace()?, &scope, &binding["route"])?;
        self.database.transaction(
            || self.require_guard(guard),
            |tx| {
                self.require_guard(guard)?;
                tx.execute(
            "INSERT OR IGNORE INTO scopes(id,project,run,attempt,wandb_id) VALUES (?,?,?,?,?)",
            params![scope, guard.project, guard.run, attempt, wandb_id],
        )?;
                let frozen: (String, String, String) = tx.query_row(
                    "SELECT project,run,wandb_id FROM scopes WHERE id=?",
                    [&scope],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )?;
                // A W&B rebuild moved the scope to the id it published again.
                let rebuilt: Option<String> = tx
                    .query_row(rebuild::CURRENT_ID, [&scope], |row| row.get(0))
                    .optional()?;
                let wandb_id = rebuilt.unwrap_or(wandb_id);
                if frozen != (guard.project.clone(), guard.run.clone(), wandb_id) {
                    return Err(Error::Scope);
                }
                if !route.get("enabled").is_some_and(truthy) {
                    tx.execute(
                        "UPDATE scopes SET status='LOCAL_ONLY' WHERE id=? AND status!='LOCAL_ONLY'",
                        [&scope],
                    )?;
                }
                self.require_guard(guard)?;
                Ok(scope)
            },
        )
    }
}

#[path = "derived.rs"]
mod derived;
#[path = "health.rs"]
mod health;
#[path = "selection.rs"]
mod selection;
pub(crate) use selection::Selection;
#[path = "rebuild.rs"]
mod rebuild;
pub use rebuild::WandbRebuild;
#[path = "discovery.rs"]
mod discovery;
#[path = "mlflow.rs"]
mod mlflow;
#[path = "publication.rs"]
mod publication;
