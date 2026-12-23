//! Manage datasets.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: Data) -> CommandResult {
    let Context {
        client, settings, ..
    } = *ctx;

    let health = client.health()?;
    let default_p = || {
        ctx.repo
                            .project
                            .clone()
                            .or_else(|| settings.project.clone())
                            .ok_or(
                                "pass --project, set `project` in ml-exp.toml, or run `ml-exp config set --project P`",
                            )
    };
    let default_e = || {
        ctx.repo
                            .executor
                            .clone()
                            .or_else(|| settings.executor.clone())
                            .ok_or(
                                "pass --executor, set `executor` in ml-exp.toml, or run `ml-exp config set --executor E`",
                            )
    };
    Ok(match command {
                        Data::Diagnose { project,executor,asset,request_id,provider:true,lines,.. } => {
                            if !(1..=2000).contains(&lines) {
                                return Err(ml_exp_client::Error::Observation("diagnose requires 1..2000 lines").into());
                            }
                            Output::Json(client.post(&format!("/api/projects/{project}/datasets/{executor}/{asset}/publications/{request_id}/provider-diagnostics/refresh?lines={lines}"),&serde_json::json!({}))?)
                        },
                        Data::Diagnose { project,executor,asset,request_id,status,.. } => {
                            let path=format!("/api/projects/{project}/datasets/{executor}/{asset}/publications/{request_id}/diagnostic");
                            let value=if status { client.get(&path)? } else { client.post(&path,&serde_json::json!({}))? };
                            Output::Json(ml_exp_client::submissions::diagnostic_response(value,&serde_json::json!({"project":project,"executor":executor,"asset_id":asset,"request_id":request_id}))?)
                        },
                        Data::ImportOss { project, executor, object_key, sha256, archive_bytes, alias } => {
                            let project = match project { Some(p) => p, None => default_p()? };
                            let executor = match executor { Some(e) => e, None => default_e()? };
                            let mut value = datasets::import_oss(
                                client,
                                &project,
                                &executor,
                                ml_exp_core::datasets::oss::Import { object_key, sha256, archive_bytes },
                                &health,
                            )?;
                            if let Some(alias_name) = alias.as_deref() {
                                if let Some(asset_id) = value["asset_id"].as_str().map(str::to_owned) {
                                    datasets::set_alias(client, &project, alias_name, Some(&asset_id))?;
                                    if let Some(obj) = value.as_object_mut() {
                                        obj.insert("alias".into(), serde_json::json!(alias_name));
                                    }
                                }
                            }
                            if ctx.json {
                                Output::Json(value)
                            } else {
                                Output::Text(presentation::dataset_upload(&value))
                            }
                        }
                        Data::List { project, executor, shared } => {
                            if shared {
                                let execs = client.get("/api/executors")?;
                                if let Some(ref ex) = executor {
                                    ml_exp_core::identity::validate_id(ex)?;
                                }
                                if ctx.json {
                                    let rows: Vec<serde_json::Value> = execs["executors"]
                                        .as_array()
                                        .into_iter()
                                        .flatten()
                                        .filter(|e| {
                                            executor.as_deref().is_none_or(|want| e["executor_id"] == want)
                                        })
                                        .flat_map(|e| {
                                            let eid = e["executor_id"].as_str().unwrap_or("-").to_owned();
                                            e.pointer("/capabilities/shared_datasets")
                                                .and_then(|v| v.as_array())
                                                .into_iter()
                                                .flatten()
                                                .map(move |d| {
                                                    serde_json::json!({
                                                        "executor": eid,
                                                        "name": d["name"],
                                                        "path": d["path"],
                                                        "description": d["description"],
                                                    })
                                                })
                                                .collect::<Vec<_>>()
                                        })
                                        .collect();
                                    Output::Json(serde_json::json!({"shared_datasets": rows}))
                                } else {
                                    Output::Text(presentation::shared_datasets_table(
                                        &execs,
                                        executor.as_deref(),
                                    ))
                                }
                            } else {
                                let project = match project { Some(p) => p, None => default_p()? };
                                let executor = match executor { Some(e) => e, None => default_e()? };
                                datasets::validate(&project, &executor, None)?;
                                let mut list_val = datasets::list(client, &project, &executor, &health)?;
                                if let Ok(aliases_doc) = datasets::aliases(client, &project) {
                                    if let Some(obj) = list_val.as_object_mut() {
                                        obj.insert("aliases".into(), aliases_doc["aliases"].clone());
                                    }
                                }
                                if ctx.json {
                                    Output::Json(list_val)
                                } else {
                                    Output::Text(presentation::dataset_list(&list_val))
                                }
                            }
                        }
                        Data::Alias {
                            alias,
                            asset,
                            delete,
                            project,
                        } => {
                            let project = match project { Some(p) => p, None => default_p()? };
                            let target = if delete { None } else { asset.as_deref() };
                            let value = datasets::set_alias(client, &project, &alias, target)?;
                            if ctx.json {
                                Output::Json(value)
                            } else if delete {
                                Output::Text(format!("Deleted alias @{alias} in project {project}."))
                            } else {
                                Output::Text(format!(
                                    "Bound @{alias} -> {} in project {project}.",
                                    asset.as_deref().unwrap_or("-")
                                ))
                            }
                        }
                        Data::Aliases { project } => {
                            let project = match project { Some(p) => p, None => default_p()? };
                            let value = datasets::aliases(client, &project)?;
                            if ctx.json {
                                Output::Json(value)
                            } else {
                                Output::Text(presentation::dataset_aliases(&value))
                            }
                        }
                        Data::Sync {
                            name,
                            from_executor,
                            to_executor,
                            src_path,
                            dst_path,
                            description,
                            status,
                            detach,
                        } => {
                            let mut doc = if let Some(sync_id) = status {
                                client.get(&format!("/api/data/sync/{sync_id}"))?
                            } else {
                                let name = name.ok_or("specify dataset name")?;
                                let from_ex = from_executor.ok_or("specify --from <executor>")?;
                                let to_ex = to_executor.ok_or("specify --to <executor>")?;
                                client.post(
                                    "/api/data/sync",
                                    &serde_json::json!({
                                        "name": name,
                                        "from_executor": from_ex,
                                        "to_executor": to_ex,
                                        "src_path": src_path,
                                        "dst_path": dst_path,
                                        "description": description,
                                    }),
                                )?
                            };
                            let sync_id = doc["sync_id"].as_str().unwrap_or("").to_owned();
                            let mut last_phase = doc["phase"].as_str().unwrap_or("").to_owned();
                            if !ctx.json {
                                eprintln!(
                                    "[ml-exp data sync] {} ({} -> {}, mode={}, phase={})",
                                    sync_id,
                                    doc["from_executor"].as_str().unwrap_or("?"),
                                    doc["to_executor"].as_str().unwrap_or("?"),
                                    doc["mode"].as_str().unwrap_or("?"),
                                    last_phase,
                                );
                            }
                            if !detach {
                                while !matches!(
                                    doc["state"].as_str().unwrap_or(""),
                                    "SUCCEEDED" | "FAILED"
                                ) {
                                    std::thread::sleep(std::time::Duration::from_secs(3));
                                    doc = client.get(&format!("/api/data/sync/{sync_id}"))?;
                                    let phase = doc["phase"].as_str().unwrap_or("");
                                    if !ctx.json && phase != last_phase {
                                        last_phase = phase.to_owned();
                                        eprintln!(
                                            "[ml-exp data sync] {} phase={} ({})",
                                            sync_id,
                                            last_phase,
                                            doc["detail"].as_str().unwrap_or(""),
                                        );
                                    }
                                }
                            }
                            if ctx.json {
                                Output::Json(doc)
                            } else {
                                let st = doc["state"].as_str().unwrap_or("UNKNOWN");
                                let detail = doc["detail"].as_str().unwrap_or("");
                                let dst = doc["dst_path"].as_str().unwrap_or("-");
                                let regs: Vec<&str> = doc["registered_executors"]
                                    .as_array()
                                    .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
                                    .unwrap_or_default();
                                if st == "FAILED" {
                                    return Err(ml_exp_client::Error::Submit(format!(
                                        "data sync {sync_id} failed ({detail})"
                                    ))
                                    .into());
                                }
                                let reg_str = if regs.is_empty() {
                                    String::new()
                                } else {
                                    format!(" | registered on: {}", regs.join(", "))
                                };
                                Output::Text(format!(
                                    "Data sync {sync_id}: {st} ({}) -> {dst}{reg_str}",
                                    doc["mode"].as_str().unwrap_or("?")
                                ))
                            }
                        }
                        Data::Download { asset_pos, asset, output, project, executor } => {
                            let asset = asset_pos.or(asset).ok_or("specify `<ASSET>`")?;
                            let project = match project { Some(p) => p, None => default_p()? };
                            let executor = match executor { Some(e) => e, None => default_e()? };
                            let value = datasets::download(client, &project, &executor, &asset, &output, &health)?;
                            if ctx.json {
                                Output::Json(value)
                            } else {
                                Output::Text(format!("Downloaded {asset} to {}.", output.display()))
                            }
                        }
                        Data::Publish{project,executor,asset,request_id,confirmation,runtime}=>Output::Json(client.post(&format!("/api/projects/{project}/datasets/{executor}/{asset}/publish"),&serde_json::json!({"request_id":request_id,"confirmation":confirmation,"runtime_id":runtime}))?),
                        Data::Upload {
                            dir_pos,
                            directory,
                            project,
                            executor,
                            via_server,
                            alias,
                        } => {
                            let directory = dir_pos.or(directory).ok_or("specify directory to upload")?;
                            let project = match project { Some(p) => p, None => default_p()? };
                            let executor = match executor { Some(e) => e, None => default_e()? };
                            let catalogue = client.get("/api/executors")?;
                            if catalogue["executors"].as_array().is_some_and(|rows| {
                                rows.iter().any(|row| row["executor_id"] == executor
                                    && row["capabilities"]["dataset_upload"] == false)
                            }) {
                                return Err(format!("{executor} does not support dataset upload. Check --executor before packing this directory").into());
                            }
                            let mut value = datasets::upload(
                                client,
                                &project,
                                &executor,
                                &directory,
                                &health,
                                via_server,
                            )?;
                            if let Some(alias_name) = alias.as_deref() {
                                if let Some(asset_id) = value["asset_id"].as_str().map(str::to_owned) {
                                    datasets::set_alias(client, &project, alias_name, Some(&asset_id))?;
                                    if let Some(obj) = value.as_object_mut() {
                                        obj.insert("alias".into(), serde_json::json!(alias_name));
                                    }
                                }
                            }
                            if ctx.json {
                                Output::Json(value)
                            } else {
                                Output::Text(presentation::dataset_upload(&value))
                            }
                        }
                        Data::Show {
                            asset_pos,
                            asset,
                            project,
                            executor,
                        } => {
                            let asset = asset_pos.or(asset).ok_or("specify `<ASSET>`")?;
                            let project = match project { Some(p) => p, None => default_p()? };
                            let executor = match executor { Some(e) => e, None => default_e()? };
                            Output::Json(datasets::show(client, &project, &executor, &asset, &health)?)
                        }
                    })
}
