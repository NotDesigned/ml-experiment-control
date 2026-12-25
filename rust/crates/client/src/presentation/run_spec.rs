//! The frozen specification of a Run and its reproduction command.
use super::*;

/// Extract a structured submission specification and copy-pasteable reproduction command
/// from `status_doc` (`status::observe`) + `run_doc` (`GET /api/runs/{project}/{run}`).
pub fn run_spec_structured(status_doc: &Value, run_doc: &Value) -> Value {
    let meta = run_doc
        .pointer("/manifest/metadata")
        .filter(|v| v.is_object())
        .unwrap_or(run_doc);
    let project = status_doc["project"]
        .as_str()
        .or_else(|| run_doc["project"].as_str())
        .or_else(|| meta["project"].as_str())
        .unwrap_or("-");
    let run_id = status_doc["run_id"]
        .as_str()
        .or_else(|| run_doc["run_id"].as_str())
        .or_else(|| meta["run_id"].as_str())
        .unwrap_or("-");
    let attempt_id = status_doc["attempt_id"]
        .as_str()
        .or_else(|| run_doc["current_attempt_id"].as_str())
        .unwrap_or("attempt-001");
    let state = Some(displayed_status(status_doc, ""))
        .filter(|state| !state.is_empty())
        .or_else(|| run_doc["scheduler_state"].as_str())
        .unwrap_or("UNKNOWN");
    let created_at = meta["created_at"].as_str();
    let group = meta["group"]
        .as_str()
        .or_else(|| run_doc["campaign"].as_str());
    let executor = meta
        .pointer("/backend/executor")
        .and_then(Value::as_str)
        .or_else(|| {
            status_doc
                .pointer("/scheduler/backend")
                .and_then(Value::as_str)
        })
        .unwrap_or("-");
    let gpus = meta.pointer("/resources/gpus").and_then(Value::as_u64);
    let cpus = meta.pointer("/resources/cpus").and_then(Value::as_u64);
    let memory_gb = meta.pointer("/resources/memory_gb").and_then(Value::as_u64);
    let walltime_seconds = meta
        .pointer("/native_cloud/walltime_seconds")
        .and_then(Value::as_u64)
        .or_else(|| meta["walltime_seconds"].as_u64())
        .or_else(|| ml_exp_core::slurm::walltime_seconds(meta["backend"]["time"].as_str()?).ok());
    // Slurm and bare-metal Runs keep these options in another section, under other names.
    let option = |cloud: &str, other: &str| {
        let value = &meta["native_cloud"][cloud];
        if value.is_null() {
            &meta["native_creation"][other]
        } else {
            value
        }
    };
    let allocation = meta
        .pointer("/native_cloud/scheduling/allocation")
        .and_then(Value::as_str);
    let priority = meta
        .pointer("/native_cloud/scheduling/priority")
        .and_then(Value::as_u64);
    let seed = meta["seed"].as_i64();
    let torchrun = option("torchrun", "torchrun") == true;
    let code_source_id = meta["code_source_id"].as_str().or_else(|| {
        meta.pointer("/evaluation/protocol/code_source_id")
            .and_then(Value::as_str)
    });
    let base_source_id = meta["source_id"].as_str();
    let runtime_id = meta
        .pointer("/container/runtime_id")
        .and_then(Value::as_str);
    let image_id = meta["image_id"].as_str();
    let checkpoint_glob = option("checkpoint_glob", "checkpoint_glob").as_str();
    let checkpoint_archive_mode = option("checkpoint_archive_mode", "checkpoint_archive").as_str();

    let command: Vec<String> = meta["command"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let cli_overrides: Vec<String> = command
        .iter()
        .skip(1)
        .filter(|arg| {
            !arg.starts_with('-')
                && arg.contains('=')
                && !arg.starts_with("http://")
                && !arg.starts_with("https://")
        })
        .cloned()
        .collect();

    let datasets: Vec<(String, String)> = meta
        .pointer("/evaluation/protocol/data")
        .and_then(Value::as_array)
        .or_else(|| meta["native_datasets"].as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|d| {
                    let name = d["name"].as_str()?;
                    let asset = d["asset_id"].as_str().unwrap_or("-");
                    Some((name.to_owned(), asset.to_owned()))
                })
                .collect()
        })
        .unwrap_or_default();

    let shared_datasets: Vec<String> = meta
        .pointer("/evaluation/protocol/shared_datasets")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .or_else(|| {
            meta.pointer("/native_cloud/shared_datasets")
                .and_then(Value::as_object)
                .map(|m| m.keys().cloned().collect())
        })
        .unwrap_or_default();

    let resume_from = meta.get("resume_from").filter(|v| v.is_object()).map(|r| {
        let rr = r["run_id"].as_str().unwrap_or("?");
        match r["checkpoint_id"].as_str() {
            Some(cid) => format!("{rr}:{cid}"),
            None => rr.to_owned(),
        }
    });

    let mut user_env = serde_json::Map::new();
    let env = meta["env"]
        .as_object()
        .or_else(|| meta["execution"]["env"].as_object());
    if let Some(env_obj) = env {
        for (k, v) in env_obj {
            if matches!(
                k.as_str(),
                "SOURCE_DIR" | "PYTHONDONTWRITEBYTECODE" | "ML_EXP_AGENT_PATH_PREPEND"
            ) {
                continue;
            }
            user_env.insert(k.clone(), v.clone());
        }
    }

    // Synthesize copy-pasteable `ml-exp submit` reproduction command.
    let mut repro = vec![
        "ml-exp".to_owned(),
        "submit".to_owned(),
        shell_quote_arg(&format!("{run_id}-repro")),
        "--project".to_owned(),
        shell_quote_arg(project),
        "--executor".to_owned(),
        shell_quote_arg(executor),
    ];
    if let Some(g) = gpus {
        repro.push("--gpus".into());
        repro.push(g.to_string());
    }
    if let Some(c) = cpus {
        repro.push("--cpus".into());
        repro.push(c.to_string());
    }
    if let Some(m) = memory_gb {
        repro.push("--memory".into());
        repro.push(m.to_string());
    }
    if let Some(w) = walltime_seconds {
        repro.push("--time".into());
        repro.push(fmt_human_walltime(w));
    }
    if let Some(alloc) = allocation {
        repro.push("--allocation".into());
        repro.push(shell_quote_arg(alloc));
    }
    if let Some(grp) = group {
        if grp != format!("run-{run_id}") {
            repro.push("--group".into());
            repro.push(shell_quote_arg(grp));
        }
    }
    if let Some(s) = seed.filter(|&s| s != 0) {
        repro.push("--seed".into());
        repro.push(s.to_string());
    }
    if torchrun {
        repro.push("--torchrun".into());
    }
    if let Some(glob) = checkpoint_glob {
        repro.push("--checkpoint-glob".into());
        repro.push(shell_quote_arg(glob));
    }
    if let Some(cam) = checkpoint_archive_mode {
        repro.push("--checkpoint-archive".into());
        repro.push(shell_quote_arg(cam));
    }
    for (name, asset) in &datasets {
        repro.push("--data".into());
        repro.push(shell_quote_arg(&format!("{name}={asset}")));
    }
    for sd in &shared_datasets {
        repro.push("--shared-data".into());
        repro.push(shell_quote_arg(sd));
    }
    if let Some(rf) = &resume_from {
        repro.push("--resume-from".into());
        repro.push(shell_quote_arg(rf));
    }
    for (k, v) in &user_env {
        if let Some(vs) = v.as_str() {
            repro.push("--env".into());
            repro.push(shell_quote_arg(&format!("{k}={vs}")));
        }
    }
    if !command.is_empty() {
        repro.push("--".into());
        for arg in &command {
            repro.push(shell_quote_arg(arg));
        }
    }
    let reproduce_command = repro.join(" ");

    json!({
        "project": project,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "state": state,
        "created_at": created_at,
        "group": group,
        "executor": executor,
        "resources": {
            "gpus": gpus,
            "cpus": cpus,
            "memory_gb": memory_gb,
            "walltime_seconds": walltime_seconds,
            "allocation": allocation,
            "priority": priority,
        },
        "source": {
            "code_source_id": code_source_id,
            "base_source_id": base_source_id,
            "runtime_id": runtime_id,
            "image_id": image_id,
        },
        "seed": seed,
        "torchrun": torchrun,
        "checkpoint_glob": checkpoint_glob,
        "checkpoint_archive": checkpoint_archive_mode,
        "datasets": datasets.iter().map(|(n, a)| json!({"name": n, "asset_id": a})).collect::<Vec<_>>(),
        "shared_datasets": shared_datasets,
        "resume_from": resume_from,
        "env": user_env,
        "command": command,
        "overrides": cli_overrides,
        "reproduce_command": reproduce_command,
    })
}

pub fn format_run_spec(spec: &Value) -> String {
    let project = spec["project"].as_str().unwrap_or("-");
    let run_id = spec["run_id"].as_str().unwrap_or("-");
    let attempt_id = spec["attempt_id"].as_str().unwrap_or("-");
    let state = spec["state"].as_str().unwrap_or("UNKNOWN");
    let executor = spec["executor"].as_str().unwrap_or("-");
    let mut lines = vec![format!(
        "Run: {project}/{run_id} ({attempt_id})  [State: {state}]"
    )];
    if let Some(ts) = spec["created_at"].as_str() {
        let grp = spec["group"]
            .as_str()
            .map(|g| format!("  group={g}"))
            .unwrap_or_default();
        lines.push(format!("Created:   {ts}{grp}"));
    }
    let gpus = spec.pointer("/resources/gpus").and_then(Value::as_u64);
    let cpus = spec.pointer("/resources/cpus").and_then(Value::as_u64);
    let mem = spec.pointer("/resources/memory_gb").and_then(Value::as_u64);
    let wall = spec
        .pointer("/resources/walltime_seconds")
        .and_then(Value::as_u64);
    let alloc = spec
        .pointer("/resources/allocation")
        .and_then(Value::as_str);
    let mut res_parts = vec![format!("executor={executor}")];
    if let Some(g) = gpus {
        res_parts.push(format!("gpus={g}"));
    }
    if let Some(c) = cpus {
        res_parts.push(format!("cpus={c}"));
    }
    if let Some(m) = mem {
        res_parts.push(format!("memory={m}G"));
    }
    if let Some(w) = wall {
        res_parts.push(format!("time={}", fmt_human_walltime(w)));
    }
    if let Some(a) = alloc {
        res_parts.push(format!("allocation={a}"));
    }
    lines.push(format!("Resources: {}", res_parts.join("  ")));

    let code_src = spec
        .pointer("/source/code_source_id")
        .and_then(Value::as_str)
        .or_else(|| {
            spec.pointer("/source/base_source_id")
                .and_then(Value::as_str)
        });
    let rt = spec.pointer("/source/runtime_id").and_then(Value::as_str);
    let img = spec.pointer("/source/image_id").and_then(Value::as_str);
    if code_src.is_some() || rt.is_some() {
        lines.push(format!(
            "Code/Env:  source={}  runtime={}",
            code_src.unwrap_or("-"),
            rt.unwrap_or("-")
        ));
    }
    if let Some(image) = img {
        lines.push(format!("Image:     {image}"));
    }
    if let Some(rf) = spec["resume_from"].as_str() {
        lines.push(format!("Lineage:   resume_from={rf}"));
    }
    let mut ds_items = Vec::new();
    if let Some(arr) = spec["datasets"].as_array() {
        for d in arr {
            if let (Some(n), Some(a)) = (d["name"].as_str(), d["asset_id"].as_str()) {
                ds_items.push(format!("{n}={a}"));
            }
        }
    }
    if let Some(arr) = spec["shared_datasets"].as_array() {
        for s in arr.iter().filter_map(Value::as_str) {
            ds_items.push(format!("shared:{s}"));
        }
    }
    if !ds_items.is_empty() {
        lines.push(format!("Datasets:  {}", ds_items.join(", ")));
    }
    if let Some(glob) = spec["checkpoint_glob"].as_str() {
        let cam = spec["checkpoint_archive"].as_str().unwrap_or("all");
        lines.push(format!("Ckpts:     glob={glob}  archive={cam}"));
    }
    if let Some(env_obj) = spec["env"].as_object().filter(|m| !m.is_empty()) {
        let kvs: Vec<String> = env_obj
            .iter()
            .map(|(k, v)| clean_log_line(&format!("{k}={}", v.as_str().unwrap_or("?"))))
            .collect();
        lines.push(format!("Env:       {}", kvs.join("  ")));
    }
    if let Some(ovs) = spec["overrides"].as_array().filter(|a| !a.is_empty()) {
        let list: Vec<&str> = ovs.iter().filter_map(Value::as_str).collect();
        lines.push(format!("Overrides: {}", clean_log_line(&list.join(" "))));
    }
    if let Some(cmd) = spec["command"].as_array().filter(|a| !a.is_empty()) {
        let joined: Vec<String> = cmd
            .iter()
            .filter_map(Value::as_str)
            .map(shell_quote_arg)
            .collect();
        let prefix = if spec["torchrun"].as_bool() == Some(true) {
            "[torchrun] "
        } else {
            ""
        };
        lines.push(format!(
            "Command:   {prefix}{}",
            clean_log_line(&joined.join(" "))
        ));
    }
    if let Some(repro) = spec["reproduce_command"].as_str() {
        // Another person wrote these values. A terminal obeys a control character in them, and
        // without it the command would be another one.
        let exact = |c: char| terminal_safe(c) || matches!(c, '\n' | '\t');
        lines.push(if repro.chars().all(exact) {
            format!("\nReproduce:\n  {repro}")
        } else {
            "\nReproduce: not shown, because a value holds control characters; `--json` has the exact command".into()
        });
    }
    lines.join("\n")
}
