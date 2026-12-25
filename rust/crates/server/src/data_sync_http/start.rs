//! Start one dataset sync.
use super::*;

pub(super) async fn start_sync(
    State(state): State<Arc<AppState>>,
    body: Result<Bytes, BytesRejection>,
) -> http_effect::Reply {
    let bytes = body.map_err(|_| invalid("invalid data sync request body"))?;
    let req: SyncRequest = serde_json::from_slice(&bytes)
        .map_err(|_| invalid("invalid JSON body for /api/data/sync"))?;
    validate_dataset_name(&req.name)?;
    if req
        .dst_path
        .as_deref()
        .is_some_and(|path| !plain_absolute(path))
    {
        return Err(invalid("dst_path must be an absolute path without .."));
    }
    if req.from_executor == req.to_executor {
        return Err(invalid("from_executor and to_executor must differ"));
    }

    http_effect::execute_timeout(
        state,
        OnTimeout::Effect,
        Duration::from_secs(45),
        move |api_svc, _| {
            let cloud = api_svc.cloud();
            let slurm = api_svc.submissions();

            let from_is_cloud = cloud
                .as_ref()
                .is_some_and(|c| c.accepts(&req.from_executor));
            let from_is_slurm = slurm
                .as_ref()
                .is_some_and(|s| s.accepts(&req.from_executor));
            let to_is_cloud = cloud
                .as_ref()
                .is_some_and(|c| c.accepts(&req.to_executor));
            let to_is_slurm = slurm
                .as_ref()
                .is_some_and(|s| s.accepts(&req.to_executor));

            if !from_is_cloud && !from_is_slurm {
                return Err(error(
                    404,
                    "SOURCE_EXECUTOR_NOT_FOUND",
                    "source executor is not configured",
                ));
            }
            if !to_is_cloud && !to_is_slurm {
                return Err(error(
                    404,
                    "DEST_EXECUTOR_NOT_FOUND",
                    "destination executor is not configured",
                ));
            }

            // A registered dataset wins over an OSS directory of the same name, so the next
            // continuation of a Run that mounts the directory would read this copy.
            if cloud
                .as_ref()
                .is_some_and(|c| c.offers_public_directory(&req.to_executor, &req.name))
            {
                return Err(error(
                    409,
                    "SHARED_DATASET_NAME_TAKEN",
                    "the destination already offers an OSS directory of this name; choose another name and pass --src-path",
                ));
            }

            let src_path = req
                .src_path
                .clone()
                .or_else(|| {
                    if from_is_cloud {
                        cloud
                            .as_ref()
                            .and_then(|c| c.shared_dataset_path(&req.from_executor, &req.name))
                    } else {
                        slurm
                            .as_ref()
                            .and_then(|s| s.slurm_shared_dataset_path(&req.from_executor, &req.name))
                    }
                })
                .ok_or_else(|| {
                    error(
                        404,
                        "SHARED_DATASET_NOT_FOUND",
                        "no dataset of this name lies on the source executor's own storage, and an OSS directory is only mounted, not synced; pass --src-path to sync another path",
                    )
                })?;

            let (_, nonce) = crate::projects::transition_context()
                .map_err(|_| error(500, "SYNC_ID_ERROR", "failed to allocate sync id"))?;
            let sync_id = ml_exp_core::canonical::digest(&json!([
                "data-sync.v1",
                req.name,
                req.from_executor,
                req.to_executor,
                nonce
            ]))
            .map_err(|_| error(500, "SYNC_ID_ERROR", "failed to hash sync id"))?[..32]
                .to_owned();

            // Fast path: Slurm <-> Slurm sharing the exact same mount_root => zero-copy alias registration!
            if from_is_slurm && to_is_slurm {
                let s = slurm.as_ref().unwrap();
                let m_from = s.slurm_mount_root(&req.from_executor);
                let m_to = s.slurm_mount_root(&req.to_executor);
                if m_from.is_some() && m_from == m_to {
                    let dst_path = req.dst_path.clone().unwrap_or_else(|| src_path.clone());
                    let (rc, _, stderr) = s
                        .run_ssh_python(
                            &req.to_executor,
                            "import json,os,sys; p=json.load(sys.stdin)['path']; sys.exit(0 if os.path.exists(p) else 1)",
                            serde_json::to_string(&json!({"path": dst_path}))
                                .unwrap()
                                .as_bytes(),
                            20,
                        )
                        .map_err(|_| {
                            error(
                                502,
                                "SLURM_VERIFY_FAILED",
                                "failed to verify shared dataset path on destination Slurm host",
                            )
                        })?;
                    if rc != 0 {
                        let _ = stderr;
                        return Err(error(
                            404,
                            "SHARED_PATH_MISSING",
                            "source dataset path does not exist on shared Slurm storage",
                        ));
                    }
                    let siblings = s.slurm_sibling_executors_by_mount_root(m_to.as_deref().unwrap());
                    let ds = SharedDataset {
                        name: req.name.clone(),
                        path: dst_path.clone(),
                        description: Some(req.description.clone().unwrap_or_else(|| {
                            format!("Synced (zero-copy) from {}", req.from_executor)
                        })),
                    };
                    for exec_id in &siblings {
                        let _ = s.register_shared_dataset(exec_id, ds.clone());
                    }
                    let st = SyncStatus {
                        sync_id,
                        name: req.name,
                        from_executor: req.from_executor,
                        to_executor: req.to_executor,
                        mode: "zero_copy_alias".into(),
                        state: "SUCCEEDED".into(),
                        phase: "COMPLETED".into(),
                        src_path,
                        dst_path,
                        detail: Some("shared mount_root detected; registered zero-copy alias".into()),
                        registered_executors: siblings,
                        updated_at: now_rfc3339(),
                    };
                    write_sync_status(api_svc, &st);
                    return Ok(serde_json::to_value(st).unwrap_or(Value::Null));
                }
            }

            // Cross-cluster OSS relay path (PAI <-> Slurm)
            let Some(cloud_svc) = cloud.clone() else {
                return Err(error(
                    501,
                    "DATA_SYNC_UNAVAILABLE",
                    "cross-cluster data sync requires configured cloud + OSS store",
                ));
            };
            let Some(objects) = cloud_svc.objects_store() else {
                return Err(error(
                    501,
                    "OSS_NOT_CONFIGURED",
                    "cross-cluster data sync requires OSS object storage",
                ));
            };

            let default_path = {
                if to_is_slurm {
                    let mr = slurm
                        .as_ref()
                        .and_then(|s| s.slurm_mount_root(&req.to_executor))
                        .unwrap_or_else(|| "/tmp".into());
                    format!(
                        "{}/shared-data/datasets/{}",
                        mr.trim_end_matches('/'),
                        req.name
                    )
                } else {
                    format!("/mnt/workspace/datasets/{}", req.name)
                }
            };
            let registered = if to_is_cloud {
                cloud_svc.shared_dataset_path(&req.to_executor, &req.name)
            } else {
                slurm
                    .as_ref()
                    .and_then(|s| s.slurm_shared_dataset_path(&req.to_executor, &req.name))
            };
            let dst_path = req.dst_path.clone().unwrap_or_else(|| default_path.clone());
            // Anything else at the destination belongs to somebody, and is never deleted.
            let replace = dst_path == default_path || registered.as_ref() == Some(&dst_path);

            let expires = time::OffsetDateTime::now_utc().unix_timestamp() + 4 * 3600;
            let prefix = format!("ml-expd-data-sync/{sync_id}");
            let mut put_urls = serde_json::Map::new();
            let mut get_urls = serde_json::Map::new();
            let mut staging_keys = Vec::with_capacity(MAX_CHUNKS + 1);
            let m_key = format!("{prefix}/manifest.json");
            put_urls.insert(
                "manifest.json".into(),
                json!(objects
                    .presign_transfer("PUT", &m_key, expires)
                    .map_err(|_| error(500, "OSS_SIGN_FAILED", "failed to sign staging manifest PUT"))?),
            );
            get_urls.insert(
                "manifest.json".into(),
                json!(objects
                    .presign_transfer("GET", &m_key, expires)
                    .map_err(|_| error(500, "OSS_SIGN_FAILED", "failed to sign staging manifest GET"))?),
            );
            staging_keys.push(m_key);
            for i in 0..MAX_CHUNKS {
                let pname = format!("part_{i:03}");
                let pkey = format!("{prefix}/{pname}");
                put_urls.insert(
                    pname.clone(),
                    json!(objects
                        .presign_transfer("PUT", &pkey, expires)
                        .map_err(|_| error(500, "OSS_SIGN_FAILED", "failed to sign part PUT"))?),
                );
                get_urls.insert(
                    pname,
                    json!(objects
                        .presign_transfer("GET", &pkey, expires)
                        .map_err(|_| error(500, "OSS_SIGN_FAILED", "failed to sign part GET"))?),
                );
                staging_keys.push(pkey);
            }

            let initial = SyncStatus {
                sync_id: sync_id.clone(),
                name: req.name.clone(),
                from_executor: req.from_executor.clone(),
                to_executor: req.to_executor.clone(),
                mode: "oss_relay".into(),
                state: "RUNNING".into(),
                phase: "STAGING_TO_OSS".into(),
                src_path: src_path.clone(),
                dst_path: dst_path.clone(),
                detail: Some("streaming source dataset to OSS staging".into()),
                registered_executors: Vec::new(),
                updated_at: now_rfc3339(),
            };
            write_sync_status(api_svc, &initial);

            let bg_status = initial.clone();
            let slurm_bg = slurm.clone();
            let desc_bg = req.description.clone();
            let slots_bg = cloud_svc.slots_dir().clone();

            std::thread::spawn(move || {
                let save = |st: &SyncStatus| {
                    if let (Ok(fname), Ok(bytes)) =
                        (sync_file_name(&st.sync_id), serde_json::to_vec_pretty(st))
                    {
                        let _ = slots_bg.replace_regular(OsStr::new(&fname), &bytes);
                    }
                };
                let mut st = bg_status;
                let cancelled = AtomicBool::new(false);

                if let (false, Some(s)) = (to_is_cloud, slurm_bg.as_ref()) {
                    let check = json!({"dst_path": st.dst_path, "replace": replace,
                        "get_urls": {}, "check_only": true})
                    .to_string();
                    let refused = match s.run_ssh_python(
                        &st.to_executor,
                        DOWNLOAD_TAR_CHUNKS_PY,
                        check.as_bytes(),
                        60,
                    ) {
                        Ok((0, _, _)) => None,
                        Ok((_, _, err)) => Some(err.trim().to_owned()),
                        Err(e) => Some(e),
                    };
                    if let Some(reason) = refused {
                        st.state = "FAILED".into();
                        st.phase = "DESTINATION_REFUSED".into();
                        st.detail = Some(reason);
                        st.updated_at = now_rfc3339();
                        save(&st);
                        return;
                    }
                }

                // Stage 1: Source -> OSS
                let upload_cfg = serde_json::to_string(&json!({
                    "src_path": st.src_path,
                    "put_urls": put_urls,
                }))
                .unwrap_or_default();

                let stage1_res: std::result::Result<(), String> = if from_is_cloud {
                    match cloud_svc.run_data_sync_job(
                        &st.from_executor,
                        &st.sync_id,
                        "up",
                        true,
                        UPLOAD_TAR_CHUNKS_PY,
                        &upload_cfg,
                        &cancelled,
                    ) {
                        Ok((_, state, _)) if state == "SUCCEEDED" => Ok(()),
                        Ok((jid, state, said)) => {
                            Err(format!("PAI upload job {jid} ended with state {state}{said}"))
                        }
                        Err(e) => Err(format!("PAI upload job failed: {}", e.code)),
                    }
                } else if let Some(s) = slurm_bg.as_ref() {
                    match s.run_ssh_python(
                        &st.from_executor,
                        UPLOAD_TAR_CHUNKS_PY,
                        upload_cfg.as_bytes(),
                        7200,
                    ) {
                        Ok((0, _, _)) => Ok(()),
                        Ok((rc, _, err)) => {
                            Err(format!("Slurm upload exited {rc}: {}", err.trim()))
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    Err("source executor unavailable".into())
                };

                if let Err(err_msg) = stage1_res {
                    st.state = "FAILED".into();
                    st.phase = "STAGING_FAILED".into();
                    st.detail = Some(err_msg);
                    st.updated_at = now_rfc3339();
                    save(&st);
                    if let Some(obj) = cloud_svc.objects_store() {
                        for k in &staging_keys {
                            let _ = obj.delete_transfer_key(k);
                        }
                    }
                    return;
                }

                // Stage 2: OSS -> Destination
                st.phase = "DOWNLOADING_TO_DEST".into();
                st.detail = Some("downloading and verifying SHA256 on destination executor".into());
                st.updated_at = now_rfc3339();
                save(&st);

                let dl_cfg = serde_json::to_string(&json!({
                    "sync_id": st.sync_id,
                    "dst_path": st.dst_path,
                    "replace": replace,
                    "get_urls": get_urls,
                }))
                .unwrap_or_default();

                let stage2_res: std::result::Result<(), String> = if to_is_cloud {
                    match cloud_svc.run_data_sync_job(
                        &st.to_executor,
                        &st.sync_id,
                        "dl",
                        false,
                        DOWNLOAD_TAR_CHUNKS_PY,
                        &dl_cfg,
                        &cancelled,
                    ) {
                        Ok((_, state, _)) if state == "SUCCEEDED" => Ok(()),
                        Ok((jid, state, said)) => {
                            Err(format!("PAI download job {jid} ended with state {state}{said}"))
                        }
                        Err(e) => Err(format!("PAI download job failed: {}", e.code)),
                    }
                } else if let Some(s) = slurm_bg.as_ref() {
                    match s.run_ssh_python(
                        &st.to_executor,
                        DOWNLOAD_TAR_CHUNKS_PY,
                        dl_cfg.as_bytes(),
                        7200,
                    ) {
                        Ok((0, _, _)) => Ok(()),
                        Ok((rc, _, err)) => {
                            Err(format!("Slurm download exited {rc}: {}", err.trim()))
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    Err("destination executor unavailable".into())
                };

                // Always clean up temporary OSS staging objects
                if let Some(obj) = cloud_svc.objects_store() {
                    for k in &staging_keys {
                        let _ = obj.delete_transfer_key(k);
                    }
                }

                if let Err(err_msg) = stage2_res {
                    st.state = "FAILED".into();
                    st.phase = "DOWNLOAD_FAILED".into();
                    st.detail = Some(err_msg);
                    st.updated_at = now_rfc3339();
                    save(&st);
                    return;
                }

                // Stage 3: Auto-register shared_dataset on destination (and sibling shared-FS Slurm backends)
                let ds = SharedDataset {
                    name: st.name.clone(),
                    path: st.dst_path.clone(),
                    description: Some(desc_bg.unwrap_or_else(|| {
                        format!("Synced from {} via ml-exp data sync", st.from_executor)
                    })),
                };
                let mut registered = Vec::new();
                if to_is_cloud {
                    if cloud_svc
                        .register_shared_dataset(&st.to_executor, ds.clone())
                        .is_ok()
                    {
                        registered.push(st.to_executor.clone());
                    }
                } else if let Some(s) = slurm_bg.as_ref() {
                    let targets = s
                        .slurm_mount_root(&st.to_executor)
                        .map(|mr| s.slurm_sibling_executors_by_mount_root(&mr))
                        .unwrap_or_else(|| vec![st.to_executor.clone()]);
                    for exec_id in targets {
                        if s.register_shared_dataset(&exec_id, ds.clone()).is_ok() {
                            registered.push(exec_id);
                        }
                    }
                }

                st.state = "SUCCEEDED".into();
                st.phase = "COMPLETED".into();
                st.registered_executors = registered;
                st.detail = Some("dataset synced, SHA256 verified, registered, and OSS staging cleaned".into());
                st.updated_at = now_rfc3339();
                save(&st);
            });

            Ok(serde_json::to_value(initial).unwrap_or(Value::Null))
        },
    )
    .await
}
