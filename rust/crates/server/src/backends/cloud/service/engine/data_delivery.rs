//! Dataset delivery: upload channels, the READY callback, and publication, which on
//! PAI materializes the uploaded archive through the collector. Copy intents survive
//! response loss; GET never creates a resource.
use super::*;
use ml_exp_core::datasets::{Receipt, import::DataChannel};
impl Service {
    pub(super) fn data_channel(
        &self,
        project: &str,
        executor: &str,
        asset: &str,
    ) -> cloud::Result<DataChannel> {
        self.exchange
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?
            .dataset_channel(&self.workspace, project, executor, asset, "download")
    }
    fn data_auth(
        &self,
        project: &str,
        executor: &str,
        asset: &str,
        token: &str,
        access: &str,
    ) -> cloud::Result<datasets::Saved> {
        use subtle::ConstantTimeEq;
        let expected = self
            .exchange
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?
            .dataset_channel(&self.workspace, project, executor, asset, access)?;
        if !bool::from(expected.token.as_bytes().ct_eq(token.as_bytes())) {
            return Err(cloud::Error {
                code: "DATASET_AUTH_REQUIRED".into(),
                http_status: Some(401),
                uncertain: false,
            });
        }
        self.data_saved(project, executor, asset)?
            .filter(|s| s.archive_verified)
            .ok_or_else(missing)
    }
    pub fn data_download_ticket(
        &self,
        project: &str,
        executor: &str,
        asset: &str,
        token: &str,
        part: u64,
    ) -> cloud::Result<Value> {
        let saved = self.data_auth(project, executor, asset, token, "download")?;
        self.objects
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?
            .data_ticket(project, executor, &saved.state.definition, part)
            .map_err(io)
    }
    pub fn data_ready(
        &self,
        project: &str,
        executor: &str,
        asset: &str,
        token: &str,
        receipt: Receipt,
    ) -> cloud::Result<Value> {
        let _lock = self.lock("data_delivery.data_ready")?;
        let mut saved = self.data_auth(project, executor, asset, token, "ready")?;
        let backend = self.backend(executor)?;
        let definition = &backend.definition;
        receipt
            .bind(project, &definition.target()?, &definition.data_root()?)
            .map_err(why!(cloud::Error::evidence()))?;
        if saved.copy_request_id.is_none()
            || saved.copy_runtime.is_none() && (!saved.image_started || saved.image.is_none())
        {
            return Err(cloud::Error::evidence());
        }
        saved.state = saved
            .state
            .publish(receipt)
            .map_err(why!(cloud::Error::evidence()))?;
        saved.diagnostic = None;
        self.slots
            .replace_regular(
                OsStr::new(&Self::data_name(project, executor, asset)?),
                &encode(&saved)?,
            )
            .map_err(io)?;
        Ok(json!({"asset_id":asset,"status":"READY"}))
    }
    /// Only one caller at a time drives the delivery of a dataset. Another one waits a
    /// little and is then told to repeat the same request; nothing was decided for it.
    fn delivering(&self, project: &str, executor: &str, asset: &str) -> cloud::Result<FileLock> {
        self.slots
            .lock(
                OsStr::new(&format!(
                    "{}.delivery.lock",
                    Self::data_name(project, executor, asset)?
                )),
                LockOptions {
                    create: true,
                    wait: Wait::Until {
                        deadline: std::time::Instant::now() + LOCK_WAIT,
                        cancelled: None,
                    },
                    ..Default::default()
                },
            )
            .map_err(why_lock!(
                cloud::Error {
                    code: "CLOUD_RUN_BUSY".into(),
                    http_status: Some(503),
                    uncertain: false,
                },
                cloud::Error::evidence()
            ))
    }
    pub fn publish_dataset(
        self: &Arc<Self>,
        project: &str,
        executor: &str,
        asset: &str,
        request_id: &str,
        runtime_id: Option<&str>,
    ) -> cloud::Result<Value> {
        let _effect = self.delivering(project, executor, asset)?;
        ml_exp_core::submission::validate_submission_token(request_id)
            .map_err(why!(cloud::Error::configuration()))?;
        if !self.enabled {
            return Err(cloud::Error::configuration());
        }
        self.backend(executor)?;
        let saved = self
            .data_saved(project, executor, asset)?
            .filter(|s| s.archive_verified)
            .ok_or_else(missing)?;
        if saved.state.ready.is_some() {
            return Ok(Self::data_view(saved));
        }
        self.materialize_pai(project, executor, asset, request_id, runtime_id)
    }
    /// Coalescing entry point used by `experiment_continue`: concurrent Runs that
    /// reference the same unmaterialized immutable `asset.<hash>` share any active
    /// in-flight copy job instead of colliding with `DATA_COPY_IDENTITY_CONFLICT`,
    /// and once READY return immediately without touching the copy-job state machine.
    /// A copy that is proven to have failed is started again, a few times in all.
    pub(super) fn ensure_dataset_materialized(
        self: &Arc<Self>,
        project: &str,
        executor: &str,
        asset: &str,
        preparation: &str,
        runtime_id: Option<&str>,
    ) -> cloud::Result<Value> {
        let _effect = self.delivering(project, executor, asset)?;
        if !self.enabled {
            return Err(cloud::Error::configuration());
        }
        self.backend(executor)?;
        let saved = self
            .data_saved(project, executor, asset)?
            .filter(|s| s.archive_verified)
            .ok_or_else(missing)?;
        if saved.state.ready.is_some() {
            return Ok(Self::data_view(saved));
        }
        let (chosen_req, chosen_runtime) = match saved.copy_request_id.as_deref() {
            Some(existing_req)
                if !saved
                    .copy_status
                    .as_ref()
                    .is_some_and(data_copies::allows_new_request) =>
            {
                (
                    existing_req.to_owned(),
                    saved.copy_runtime.as_ref().map(|r| r.runtime_id.clone()),
                )
            }
            current => (
                self.next_copy_request(project, executor, asset, preparation, current)?,
                runtime_id.map(str::to_owned),
            ),
        };
        self.materialize_pai(
            project,
            executor,
            asset,
            &chosen_req,
            chosen_runtime.as_deref(),
        )
    }
}
