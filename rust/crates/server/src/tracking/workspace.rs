//! Durable, optional W&B group views. Only panel descriptions enter this queue.
//! No network calls under a journal guard, a SQLite transaction or a publisher cursor.
use super::{Runtime, transport::Sdk};
use crate::{
    background::{Stop, Worker},
    records::{Error, EventRow, Result, Store},
    storage::SqliteDatabase,
};
use ml_exp_core::metric_view::{self, Rules};
use rusqlite::{OptionalExtension, params};
use serde_json::{Value, json};
use std::collections::BTreeMap;

const SCHEMA: &str = "CREATE TABLE IF NOT EXISTS views(
 target TEXT PRIMARY KEY, token TEXT NOT NULL, layout TEXT NOT NULL,
 revision INTEGER NOT NULL DEFAULT 1, state TEXT NOT NULL, due INTEGER NOT NULL,
 receipt TEXT, failures INTEGER NOT NULL DEFAULT 0)";
type Layout = BTreeMap<String, Value>;
fn database(store: &Store) -> SqliteDatabase {
    SqliteDatabase::new(store.path().with_file_name("views.sqlite"))
}
fn target(binding: &Value) -> Result<String> {
    let route = &binding["route"];
    let cfg = &binding["config"]["ml_expd"];
    if route["enabled"] != true {
        return Err(Error::Unbound);
    }
    let text = |v: &Value| {
        v.as_str()
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .ok_or(Error::Unbound)
    };
    let group = match cfg["group"].as_str() {
        Some(g) if !g.is_empty() => g.to_owned(),
        _ => format!("{}/{}", text(&cfg["project"])?, text(&cfg["run_id"])?),
    };
    Ok(
        json!({"entity":text(&route["entity"])?,"project":text(&route["project"])?,"group":group})
            .to_string(),
    )
}
fn describe(data: &mut Layout, rules: &Rules, name: &str, repeated: bool) {
    let rule = metric_view::resolve(rules, name);
    if rule.publish == Some(false)
        || (rule.visible != Some(true)
            && rule.primary != Some(true)
            && rule.kind.as_deref() != Some("diagnostic"))
    {
        return;
    }
    if rule.kind.as_deref() == Some("diagnostic")
        && rules.iter().any(|(k, r)| {
            r.visible == Some(false)
                && (k == name || k.strip_suffix('*').is_some_and(|p| name.starts_with(p)))
        })
        && rule.visible == Some(false)
    {
        return;
    }
    let kind = match rule.kind.as_deref() {
        Some("diagnostic") => "diagnostic",
        Some("score") if !repeated => "bar",
        _ => "line",
    };
    if data.len() < 128 || data.contains_key(name) {
        merge_panel(
            data,
            name.to_owned(),
            json!({"kind":kind,"primary":rule.primary==Some(true),"goal":rule.goal,"group":rule.group}),
        );
    }
}
fn merge_panel(data: &mut Layout, name: String, panel: Value) {
    if let Some(prev) = data.get_mut(&name) {
        if prev["kind"] == "bar" && panel["kind"] == "line" {
            prev["kind"] = json!("line");
        }
        if panel["primary"] == true {
            prev["primary"] = json!(true);
        }
    } else if data.len() < 128 {
        data.insert(name, panel);
    }
}
fn add_tables(layout: &mut Layout, events: &[EventRow]) {
    for row in events {
        if row.payload["kind"] == "metric_table" {
            if let Some(name) = row.payload["table"]["name"].as_str() {
                merge_panel(layout, format!("tables/{name}"), json!({"kind":"table"}));
            }
        }
    }
}
pub(super) fn automatic(
    store: &Store,
    binding: &Value,
    rules: &Rules,
    display: &Value,
    events: &[EventRow],
) -> Result<()> {
    if binding["config"]["ml_expd"]["workspace"]["auto_create"] != true {
        return Ok(());
    }
    let mut layout = Layout::new();
    for row in display["series"]
        .as_object()
        .into_iter()
        .flat_map(|s| s.values())
    {
        let Some(name) = row["name"].as_str() else {
            continue;
        };
        let points = row["positions"]["step"].as_array().map_or(0, Vec::len);
        if points > 0 {
            describe(&mut layout, rules, name, points > 1);
        }
    }
    add_tables(&mut layout, events);
    if !layout.is_empty() {
        enqueue(&database(store), &target(binding)?, layout, false)?;
    }
    Ok(())
}
fn enqueue(db: &SqliteDatabase, target: &str, layout: Layout, manual: bool) -> Result<()> {
    db.initialize(||Ok(()),|tx|->Result<()>{
        tx.execute_batch(SCHEMA)?;
        let old=tx.query_row("SELECT layout FROM views WHERE target=?",[target],|row|row.get::<_,String>(0)).optional()?;
        let mut combined:Layout=old.as_deref().map(serde_json::from_str).transpose()?.unwrap_or_default();
        for (name,panel) in layout{merge_panel(&mut combined,name,panel);}
        let encoded=serde_json::to_string(&combined)?;
        if old.as_ref()!=Some(&encoded) || manual {
            tx.execute("INSERT INTO views(target,token,layout,state,due) VALUES (?,substr(lower(hex(randomblob(12))),1,11),?,'PENDING',unixepoch()+5)
            ON CONFLICT(target) DO UPDATE SET layout=excluded.layout,revision=revision+1,
            state='PENDING',failures=0,due=excluded.due WHERE state!='EDITED'",params![target,encoded])?;
        }
        Ok(())
    })
}
pub(crate) fn status(store: &Store, binding: &Value) -> Result<Option<Value>> {
    let db = database(store);
    if !db.path().try_exists()? || binding["route"]["enabled"] != true {
        return Ok(None);
    }
    let target = target(binding)?;
    db.read_only(|conn|->Result<_>{
        Ok(conn.query_row("SELECT state, json_extract(receipt,'$.url'),(SELECT count(*) FROM json_each(layout)),failures
            FROM views WHERE target=?",
            [&target],|row|Ok(json!({"state":row.get::<_,String>(0)?,"url":row.get::<_,Option<String>>(1)?,
                "panels":row.get::<_,u32>(2)?,"failures":row.get::<_,u32>(3)?}))).optional()?)
    })
}
/// Sample only the published tail for a legacy Run. Never replay an unbounded
/// historical journal while handling an HTTP request.
pub(crate) fn sync(store: &Store, project: &str, run: &str) -> Result<Value> {
    let guard = store.guard(project, run)?;
    let binding = store.binding(&guard)?.ok_or(Error::Unbound)?;
    let target = target(&binding)?;
    let rules = super::publication_rules(&binding)?;
    let mut layout = Layout::new();
    let mut partial = false;
    let mut scopes = store.run_scopes(&guard)?;
    scopes.sort_by(|a, b| b["attempt"].as_str().cmp(&a["attempt"].as_str()));
    for scope in scopes.iter().take(4) {
        let id = scope["id"].as_str().ok_or(Error::Scope)?;
        let through = scope["confirmed"].as_i64().ok_or(Error::Scope)?;
        if through == 0 {
            continue;
        }
        let start = (through - 4096).max(0);
        partial |= start > 0 || scopes.len() > 4;
        let events = store.events_bounded(&guard, id, start, through - start, 4 * 1024 * 1024)?;
        partial |= events.last().is_none_or(|e| e.seq < through);
        add_tables(&mut layout, &events);
        let mut first = BTreeMap::new();
        for row in &events {
            for item in row.payload["observations"].as_array().into_iter().flatten() {
                if item["summary"] == true || item["status"] != "VALID" {
                    continue;
                }
                if let (Some(name), Some(step)) = (item["name"].as_str(), item["step"].as_u64()) {
                    let repeated = *first.entry(name).or_insert(step) != step;
                    describe(&mut layout, &rules, name, repeated);
                }
            }
        }
    }
    if layout.is_empty() {
        return Err(Error::Scope);
    }
    enqueue(&database(store), &target, layout, true)?;
    let mut result = status(store, &binding)?.ok_or(Error::Scope)?;
    result["partial"] = json!(partial);
    Ok(result)
}
fn tick(db: &SqliteDatabase, runtime: &Runtime, stop: &Stop) -> Result<()> {
    if !db.path().try_exists()? {
        return Ok(());
    }
    let job=db.read_only(|conn|->Result<_>{
        Ok(conn.query_row("SELECT target,token,layout,revision,receipt FROM views WHERE state IN ('PENDING','RETRY') AND due<=unixepoch() ORDER BY due,rowid LIMIT 1",[],|row|
            Ok((row.get::<_,String>(0)?,row.get::<_,String>(1)?,row.get::<_,String>(2)?,row.get::<_,i64>(3)?,row.get::<_,Option<String>>(4)?))).optional()?)
    })?;
    let Some((target, token, data, rev, previous)) = job else {
        return Ok(());
    };
    let mut request: Value = serde_json::from_str(&target)?;
    request["layout"] = serde_json::from_str(&data)?;
    request["previous"] = previous
        .as_deref()
        .map(serde_json::from_str)
        .transpose()?
        .unwrap_or(Value::Null);
    request["token"] = json!(token);
    request["operation"] = json!("workspace");
    request["api_key"] = json!(runtime.key);
    let reply =
        Sdk::open(&runtime.config.python).and_then(|mut sdk| sdk.call(&request, stop.flag()));
    if stop.requested() {
        return Ok(());
    }
    db.transaction(||Ok(()),|tx|->Result<()>{
        match reply {
            Ok(value) if value["edited"]==true=>{
                tx.execute("UPDATE views SET state='EDITED' WHERE target=?",[&target])?;
            }
            Ok(value) if value["url"].as_str().is_some_and(|u|u.starts_with("https://wandb.ai/")) && value["id"].is_string() && value["updated"].is_string()=>{
                tx.execute("UPDATE views SET state=CASE WHEN revision=? THEN 'SYNCED' ELSE 'PENDING' END,receipt=?,failures=0 WHERE target=?",params![rev,value.to_string(),target])?;
            }
            _=>{
                tx.execute("UPDATE views SET state=CASE WHEN failures>=4 THEN 'FAILED' ELSE 'RETRY' END,failures=failures+1,due=unixepoch()+(15<<failures) WHERE target=? AND revision=?",params![target,rev])?;
            }
        }
        Ok(())
    })
}
pub(super) fn start(store: &Store, runtime: Runtime) -> std::io::Result<Worker> {
    let db = database(store);
    Worker::spawn("wandb-workspace", move |stop| {
        while !stop.requested() {
            if tick(&db, &runtime, stop).is_err() {
                eprintln!("W&B workspace queue unavailable");
            }
            for _ in 0..5 {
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
    #[test]
    fn grows_once_across_steps_and_preserves_the_group_token() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Store::open(tmp.path(), "0123456789abcdef0123456789abcdef").unwrap();
        let binding = json!({"route":{"enabled":true,"entity":"team","project":"lab"},"config":{"ml_expd":{"group":"sweep","workspace":{"auto_create":true}}}});
        let rules: Rules =
            serde_json::from_value(json!({"eval/*":{"kind":"score"},"eval/raw":{"publish":false}}))
                .unwrap();
        let db = database(&store);
        let read = || {
            db.read_only(|c| -> Result<_> {
                Ok(
                    c.query_row("SELECT revision,token,layout FROM views", [], |r| {
                        Ok((
                            r.get::<_, i64>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, String>(2)?,
                        ))
                    })?,
                )
            })
            .unwrap()
        };
        let submit = |steps: Value| {
            automatic(&store,&binding,&rules,&json!({"series":{"a":{"name":"eval/f1","positions":{"step":steps}},"b":{"name":"eval/raw","positions":{"step":[1]}}}}),&[]).unwrap()
        };
        submit(json!([1]));
        let (rev, token, layout) = read();
        assert!(layout.contains("bar") && !layout.contains("/raw"));
        submit(json!([2]));
        assert_eq!(read().0, rev);
        submit(json!([2, 1]));
        let updated = read();
        assert_eq!(updated.1, token);
        assert!(updated.2.contains("line"));
        assert_eq!(status(&store, &binding).unwrap().unwrap()["panels"], 1);
    }
}
