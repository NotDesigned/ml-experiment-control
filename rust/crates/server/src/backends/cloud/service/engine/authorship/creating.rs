//! Create a Run once.
use super::*;

impl Service {
    /// Only when this is about to create the Run: one that exists keeps its worker.
    pub(in super::super) fn check_new_code_run(
        &self,
        project: &str,
        run: &str,
        runtime: &run::Runtime,
    ) -> cloud::Result<()> {
        if self
            .authority(project, run)?
            .entry_exists(OsStr::new(run))
            .map_err(io)?
        {
            return Ok(());
        }
        self.check_code_worker(project, runtime)
    }

    pub(in super::super) fn author_run(
        &self,
        project: &str,
        request: run::Create,
        now: &str,
    ) -> cloud::Result<Value> {
        self.author_run_with_note(project, request, now, None)
    }

    pub(super) fn author_run_with_note(
        &self,
        project: &str,
        mut request: run::Create,
        now: &str,
        transition_note: Option<String>,
    ) -> cloud::Result<Value> {
        let _admission = crate::administration::authorship_guard(&self.settings.registry_root)
            .map_err(why!(cloud::Error::evidence()))?;
        // The Run freezes the reference with its Attempt, whether or not it was given.
        let resolved = match request.resume_from.as_mut() {
            Some(reference) => {
                crate::checkpoints::resolve(&self.settings.registry_root, project, reference)
                    .map_err(why!(cloud::Error::evidence()))?
            }
            None => true,
        };
        if !resolved {
            return Err(missing());
        }
        if !self.creation {
            return Err(cloud::Error {
                code: "CLOUD_RUN_CREATION_DISABLED".into(),
                http_status: Some(403),
                uncertain: false,
            });
        }
        let _lock = self.lock("authorship.author_run")?;
        let root = self.authority(project, &request.run_id)?;
        let exists = root.entry_exists(OsStr::new(&request.run_id)).map_err(io)?;
        if !exists {
            self.enforce_checkpoint_policy(project, &request)?;
        }
        // `submit --fork-state <PARENT>` defaults to continuing `<PARENT>`'s W&B curve
        // (within the same project, when `<PARENT>` had W&B enabled) unless `--new-wandb-run`
        // (`fork_new_run`) or an explicit `resume_from` W&B target was specified.
        let can_auto_inherit_wandb = request
            .wandb
            .as_ref()
            .is_none_or(|w| w.enabled && !w.fork_new_run && w.resume_from.is_none());
        if can_auto_inherit_wandb {
            if let Some(ref src) = request.resume_state_from {
                let same_proj = src.project.as_deref().is_none_or(|p| p == project);
                if same_proj {
                    let parent_wb_on = root
                        .entry_exists(OsStr::new(&src.run_id))
                        .ok()
                        .filter(|&ok| ok)
                        .and_then(|_| root.child(OsStr::new(&src.run_id), false).ok())
                        .and_then(|d| read(&d, "manifest.json").ok())
                        .is_some_and(|m| m["tracking_route"]["enabled"] == true);
                    if parent_wb_on {
                        request
                            .wandb
                            .get_or_insert_with(Default::default)
                            .resume_from = Some(src.run_id.clone());
                    }
                }
            }
        }
        let route = if exists {
            read(
                &root.child(OsStr::new(&request.run_id), false).map_err(io)?,
                "manifest.json",
            )?["tracking_route"]
                .clone()
        } else {
            let mut resolved_route = crate::records::resolve_tracking_route(
                &self.settings.registry_root,
                &self.tracking,
                project,
                request.wandb.as_ref(),
                request.mlflow.as_ref(),
                |parent_run| {
                    root.entry_exists(OsStr::new(parent_run))
                        .ok()
                        .filter(|&found| found)
                        .and_then(|_| root.child(OsStr::new(parent_run), false).ok())
                        .and_then(|dir| read(&dir, "manifest.json").ok())
                },
            )
            .map_err(why!(cloud::Error::evidence()))?
            .ok_or_else(|| cloud::Error {
                code: "WANDB_LINEAGE_UNAVAILABLE".into(),
                http_status: Some(404),
                uncertain: false,
            })?;
            if resolved_route["enabled"] == true {
                if let Some(note) = transition_note {
                    resolved_route["transition_note"] = json!(note);
                }
            }
            resolved_route
        };
        let docs = self.documents(project, &request, &route, now)?;
        let checked = |directory: &Directory, reused: bool| -> cloud::Result<Value> {
            let run = read(directory, "manifest.json")?;
            let original = read(directory, "request.json")?;
            let attempt = read(
                &directory
                    .child(OsStr::new("attempts"), false)
                    .map_err(io)?
                    .child(OsStr::new("attempt-001"), false)
                    .map_err(io)?,
                "attempt.json",
            )?;
            if !creation::same_creation(&docs, &run, &attempt, &original) {
                if reused {
                    return Err(cloud::Error {
                        code: "RUN_ALREADY_EXISTS".into(),
                        http_status: Some(409),
                        uncertain: false,
                    });
                }
                return Err(cloud::Error::evidence());
            }
            creation::receipt(project, &request, &run, &attempt, reused)
                .map_err(why!(cloud::Error::evidence()))
        };
        if exists {
            return checked(
                &root.child(OsStr::new(&request.run_id), false).map_err(io)?,
                true,
            );
        }
        let (_, random) =
            projects::transition_context().map_err(why!(cloud::Error::configuration()))?;
        let stage = self
            .slots
            .create_new_child(OsStr::new(&format!("run-{random}")))
            .map_err(io)?;
        write(&stage, "manifest.json", &docs.run)?;
        write(&stage, "request.json", &docs.request)?;
        write(&stage, "status.json", &docs.status)?;
        let attempts = stage.create_new_child(OsStr::new("attempts")).map_err(io)?;
        let attempt = attempts
            .create_new_child(OsStr::new("attempt-001"))
            .map_err(io)?;
        write(&attempt, "attempt.json", &docs.attempt)?;
        write(&attempt, "status.json", &docs.status)?;
        self.authority(project, &request.run_id)?;
        let current = self.documents(project, &request, &route, now)?;
        if current.run != docs.run || current.attempt != docs.attempt {
            return Err(cloud::Error::evidence());
        }
        let published = stage
            .publish_directory(&root, OsStr::new(&request.run_id))
            .map_err(why!(cloud::Error {
                code: "CLOUD_RUN_CREATION_UNCERTAIN".into(),
                http_status: None,
                uncertain: true,
            }))?;
        checked(&published, false)
    }
}
