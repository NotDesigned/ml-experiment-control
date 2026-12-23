//! Offline migration of a record journal from the old layout, which repeats the
//! scope text in every row, to the keyed and compact layout. An operator runs
//! it during a maintenance window with the service stopped.
//!
//! 1. It holds the service's fence and leader locks: a running service makes it
//!    refuse, and a service started meanwhile waits until it ends.
//! 2. It reads the old file without changing it and writes a new file beside
//!    it, streaming rows in key order and committing in bounded batches. Unique
//!    indexes are built after the rows, so the file needs no VACUUM.
//! 3. It verifies the new file against the old one: per scope the row count,
//!    the highest sequence and a SHA256 over every row as readers see it, and
//!    every other table row by row.
//! 4. Only then does it keep the old file under a `pre-compact-<UTC>` name (a
//!    hard link, never deleted) and rename the new file over `outbox.sqlite`,
//!    so that name holds one complete journal at every moment.
//!
//! A rerun after a crash is safe: an unfinished build is discarded and built
//! again, and a verified one is verified again before the swap completes.
use std::{
    ffi::OsStr,
    fs, io,
    os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
    time::Instant,
};

use ml_exp_io::directory::{Directory, FileLock, LockOptions};
use rusqlite::{Connection, OpenFlags, Statement, params};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{Error, Result};

use super::layout::{self, Layout, ScopeRow};

mod compare;
mod swap;
use compare::{build, verify};
use swap::swap;

const JOURNAL: &str = "outbox.sqlite";
const BUILDING: &str = "outbox.sqlite.compact-building";
const VERIFIED: &str = "outbox.sqlite.compact-verified";
const BACKUP: &str = "outbox.sqlite.pre-compact-";
/// Rows written between two commits of the new file.
const BATCH: u64 = 20_000;
/// Rows between two progress lines.
const REPORT_EVERY: u64 = 250_000;
/// Page cache of each connection: 64 MiB.
const CACHE: &str = "PRAGMA cache_size=-65536";
/// Locks the service holds while it runs, in the registry root or one of its
/// directories. Each is taken exclusively without waiting.
const SERVICE_LOCKS: [&str; 5] = [
    ".run-deletion.lock",
    ".local-publisher.lock",
    ".publisher.lock",
    ".observer.lock",
    ".mlflow-publisher.lock",
];
/// Tables whose rows keep their layout: name, columns, key order.
const PLAIN: [(&str, &str, &str); 7] = [
    ("meta", "key,value", "key"),
    ("runs", "project,run,route,config", "project,run"),
    (
        "scopes",
        "id,project,run,attempt,wandb_id,confirmed,status,error,last_attempt_at,last_confirmed_at,failures,display_version,display_confirmed",
        "id",
    ),
    ("native_publications", "scope,state", "scope"),
    (
        "derived_batches",
        "scope,sha256,submitted_at,first,last,records",
        "scope,sha256",
    ),
    (
        "wandb_rebuilds",
        "scope,ordinal,sha256,names,audit,old_wandb_id,new_wandb_id,requested_at,finished_at,previous_state",
        "scope,ordinal",
    ),
    ("mlflow_publications", "scope,state", "scope"),
];
const TABLE_EXISTS: &str =
    "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name=?)";
const OLD_EVENTS: &str = "SELECT seq,event_id,payload,dedup FROM events WHERE scope=? ORDER BY seq";
const NEW_EVENTS: &str =
    "SELECT seq,event_id,form,payload,dedup FROM events WHERE scope_key=? ORDER BY seq";
const OLD_IDS: &str = "SELECT event_id,digest FROM event_ids WHERE scope=? ORDER BY event_id";
const NEW_IDS: &str = "SELECT event_id,digest FROM event_ids WHERE scope_key=? ORDER BY event_id";
const OLD_DERIVED: &str =
    "SELECT seq,event_id,payload,batch FROM derived_events WHERE scope=? ORDER BY seq";
const NEW_DERIVED: &str =
    "SELECT seq,event_id,payload,batch FROM derived_events WHERE scope_key=? ORDER BY seq";
const ADD_KEY: &str = "INSERT INTO scope_keys(scope_key,scope) VALUES (?,?)";

pub struct Options {
    /// The `registry_root` of the read configuration.
    pub registry_root: PathBuf,
    /// Build and verify the new file, then remove it without a swap.
    pub dry_run: bool,
}

#[derive(Debug)]
pub struct Report {
    /// The journal already had the keyed layout; nothing was done.
    pub already_migrated: bool,
    pub scopes: u64,
    pub events: u64,
    pub old_bytes: u64,
    pub new_bytes: u64,
    /// The old file's new name, after a swap.
    pub backup: Option<PathBuf>,
}

fn refused(message: &str) -> Error {
    Error::Refused(message.into())
}

struct Paths {
    directory: Directory,
    journal: PathBuf,
    building: PathBuf,
    verified: PathBuf,
}

impl Paths {
    fn new(registry_root: &Path) -> Result<Self> {
        let tracking = registry_root.join("tracking");
        Ok(Self {
            directory: Directory::open(&tracking, false)?,
            journal: tracking.join(JOURNAL),
            building: tracking.join(BUILDING),
            verified: tracking.join(VERIFIED),
        })
    }
    fn exists(&self, name: &str) -> Result<bool> {
        Ok(self.directory.entry_exists(OsStr::new(name))?)
    }
    /// Remove one of this tool's own unfinished files and its rollback journal.
    fn discard(&self, name: &str) -> Result<()> {
        for leaf in [name.to_owned(), format!("{name}-journal")] {
            if self.exists(&leaf)? {
                self.directory.remove_staged_regular(OsStr::new(&leaf))?;
            }
        }
        Ok(())
    }
    /// A hot rollback journal or WAL beside a file needs SQLite's own recovery.
    fn require_quiet(&self, name: &str) -> Result<()> {
        for suffix in ["-journal", "-wal", "-shm"] {
            if self.exists(&format!("{name}{suffix}"))? {
                let message = format!(
                    "{name}{suffix} exists; start and stop the service once so SQLite \
                     recovers it, then run the migration again"
                );
                return Err(Error::Refused(message));
            }
        }
        Ok(())
    }
}

/// Migrate the journal of `options.registry_root`, printing progress lines.
pub fn run(options: &Options, progress: &mut dyn FnMut(&str)) -> Result<Report> {
    run_until(options, progress, false)
}

/// `run`, which stops before the swap when `stop_before_swap` is set, as a
/// crash there would.
pub(super) fn run_until(
    options: &Options,
    progress: &mut dyn FnMut(&str),
    stop_before_swap: bool,
) -> Result<Report> {
    let _locks = hold_service_locks(&options.registry_root)?;
    let paths = Paths::new(&options.registry_root)?;
    paths.require_quiet(JOURNAL)?;
    let old = fs::symlink_metadata(&paths.journal)?;
    let source = open(&paths.journal, true)?;
    match layout::layout(&source)? {
        Layout::Legacy => {}
        Layout::Keyed => {
            progress("the journal already has the keyed layout; nothing to do");
            return Ok(Report {
                already_migrated: true,
                scopes: 0,
                events: 0,
                old_bytes: old.len(),
                new_bytes: old.len(),
                backup: None,
            });
        }
        Layout::Empty => return Err(refused("the journal has no tables")),
    }
    // A verified file from an interrupted run is used only if it verifies again.
    if !options.dry_run && paths.exists(VERIFIED)? {
        progress("verifying the new file an interrupted run left");
        match verify(&source, &paths.verified, progress) {
            Ok(counts) => return swap(&paths, &old, counts, progress),
            Err(error) => {
                progress(&format!("it does not verify ({error}); building again"));
                paths.discard(VERIFIED)?;
            }
        }
    }
    paths.discard(BUILDING)?;
    let available = paths.directory.capacity()?.available_bytes;
    let needed = old.len().saturating_mul(6) / 5;
    if available < needed {
        let message = format!("{available} bytes are free; the migration needs {needed}");
        return Err(Error::Refused(message));
    }
    let counts = build(&source, &paths.building, &old, progress)?;
    progress("verifying the new file against the old one");
    if verify(&source, &paths.building, progress)? != counts {
        return Err(refused("verification counted other rows"));
    }
    let new_bytes = fs::metadata(&paths.building)?.len();
    let report = Report {
        already_migrated: false,
        scopes: counts.scopes,
        events: counts.events,
        old_bytes: old.len(),
        new_bytes,
        backup: None,
    };
    if options.dry_run {
        paths.discard(BUILDING)?;
        progress("dry run: the new file verified and was removed; nothing was swapped");
        return Ok(report);
    }
    fs::rename(&paths.building, &paths.verified)?;
    paths.directory.sync()?;
    if stop_before_swap {
        return Ok(report);
    }
    swap(&paths, &old, counts, progress)
}

/// Take every service lock that exists, exclusively and without waiting.
fn hold_service_locks(registry_root: &Path) -> Result<Vec<FileLock>> {
    let mut directories = vec![registry_root.to_path_buf()];
    for entry in fs::read_dir(registry_root)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            directories.push(entry.path());
        }
    }
    let mut held = Vec::new();
    for path in directories {
        let directory = Directory::open(&path, false)?;
        for name in SERVICE_LOCKS {
            if !directory.entry_exists(OsStr::new(name))? {
                continue;
            }
            match directory.lock(OsStr::new(name), LockOptions::default()) {
                Ok(lock) => held.push(lock),
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    let path = path.join(name).display().to_string();
                    let message = format!("{path} is held: stop the service first");
                    return Err(Error::Refused(message));
                }
                Err(error) => return Err(error.into()),
            }
        }
    }
    Ok(held)
}

fn open(path: &Path, read_only: bool) -> Result<Connection> {
    let mode = if read_only {
        OpenFlags::SQLITE_OPEN_READ_ONLY
    } else {
        OpenFlags::SQLITE_OPEN_READ_WRITE
    };
    let flags = mode | OpenFlags::SQLITE_OPEN_NO_MUTEX | OpenFlags::SQLITE_OPEN_NOFOLLOW;
    let connection = Connection::open_with_flags(path, flags)?;
    connection.execute_batch(CACHE)?;
    Ok(connection)
}

/// Create `path` empty, private and owned as `like`, before SQLite opens it.
fn create_like(path: &Path, like: &fs::Metadata) -> Result<()> {
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    std::os::unix::fs::fchown(&file, Some(like.uid()), Some(like.gid()))?;
    file.set_permissions(fs::Permissions::from_mode(0o600))?;
    file.sync_all()?;
    Ok(())
}

fn exists(connection: &Connection, table: &str) -> Result<bool> {
    let mut statement = connection.prepare(TABLE_EXISTS)?;
    let found = statement.query_row([table], |row| row.get(0))?;
    Ok(found)
}

/// Every scope with a journal row, in text order, which is also key order.
fn journal_scopes(source: &Connection) -> Result<Vec<String>> {
    let mut parts = vec!["SELECT scope FROM events", "SELECT scope FROM event_ids"];
    if exists(source, "derived_events")? {
        parts.push("SELECT scope FROM derived_events");
    }
    let sql = format!("{} ORDER BY 1", parts.join(" UNION "));
    let mut statement = source.prepare(&sql)?;
    let scopes = statement
        .query_map([], |row| row.get(0))?
        .collect::<std::result::Result<_, _>>()?;
    Ok(scopes)
}

fn count(connection: &Connection, table: &str) -> Result<u64> {
    if !exists(connection, table)? {
        return Ok(0);
    }
    let sql = format!("SELECT COUNT(*) FROM {table}");
    let rows: i64 = connection.query_row(&sql, [], |row| row.get(0))?;
    u64::try_from(rows).map_err(|_| Error::Invalid("row count"))
}

#[derive(Debug, PartialEq, Eq)]
struct Counts {
    scopes: u64,
    events: u64,
    event_ids: u64,
    derived: u64,
}

/// Commits the new file every `BATCH` rows and reports now and then.
struct Batches<'a> {
    target: &'a Connection,
    table: &'static str,
    total: u64,
    done: u64,
    commit_at: u64,
    report_at: u64,
    started: Instant,
}

impl<'a> Batches<'a> {
    fn new(target: &'a Connection, table: &'static str, total: u64) -> Self {
        Self {
            target,
            table,
            total,
            done: 0,
            commit_at: BATCH,
            report_at: REPORT_EVERY,
            started: Instant::now(),
        }
    }
    fn row(&mut self, progress: &mut dyn FnMut(&str)) -> Result<()> {
        self.done += 1;
        if self.done >= self.commit_at {
            self.target.execute_batch("COMMIT; BEGIN")?;
            self.commit_at += BATCH;
        }
        if self.done >= self.report_at || self.done == self.total {
            self.report_at += REPORT_EVERY;
            let (table, done, total) = (self.table, self.done, self.total);
            let seconds = self.started.elapsed().as_secs();
            progress(&format!("{table}: {done}/{total} rows, {seconds} s"));
        }
        Ok(())
    }
}
