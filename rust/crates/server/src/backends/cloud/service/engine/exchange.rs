//! Scope-limited ingress. Authentication never grants ordinary API access.
//! Journal/checkpoint commits precede the stream cursor; replay is idempotent.
use super::*;
use hmac::{Hmac, Mac};
use ml_exp_core::{
    cloud::exchange::{Ack, Channel, Packet},
    managed::{history::Cursor, remote::Evidence},
    records::{ImportCounts, JsonlImporter},
};
use sha2::Sha256;
use subtle::ConstantTimeEq;

mod grants;
mod history;
mod receive;

pub(super) struct Authority {
    url: String,
    key: Vec<u8>,
}
impl Authority {
    pub(super) fn dataset_channel(
        &self,
        workspace: &str,
        project: &str,
        executor: &str,
        asset: &str,
        access: &str,
    ) -> cloud::Result<ml_exp_core::datasets::import::DataChannel> {
        let mut mac = Hmac::<Sha256>::new_from_slice(&self.key).map_err(why!(
            cloud::Error::configuration(),
            "exchange signing key rejected"
        ))?;
        mac.update(&encode(&json!([
            "native-dataset-exchange.v1",
            workspace,
            project,
            executor,
            asset,
            access
        ]))?);
        Ok(ml_exp_core::datasets::import::DataChannel {
            url: format!(
                "{}/api/dataset-exchange/{project}/{executor}/{asset}",
                self.url
            ),
            token: format!("{:x}", mac.finalize().into_bytes()),
        })
    }
    pub(super) fn load(config: super::super::config::ExchangeSettings) -> cloud::Result<Self> {
        let key = ml_exp_io::read_private(&config.signing_key_file, 4096, true).map_err(io)?;
        if key.len() < 32 || config.public_url.ends_with('/') {
            return Err(cloud::Error::configuration());
        }
        let result = Self {
            url: config.public_url,
            key,
        };
        let dummy = Channel {
            url: format!("{}/api/worker-exchange/check/check/attempt-001", result.url),
            token: "0".repeat(64),
        };
        dummy
            .validate(&ml_exp_core::launch::Identity {
                project: "check".into(),
                run_id: "check".into(),
                attempt_id: "attempt-001".into(),
            })
            .map_err(why!(cloud::Error::configuration()))?;
        Ok(result)
    }
    pub(super) fn channel(&self, workspace: &str, execution: &Execution) -> cloud::Result<Channel> {
        self.channel_for(
            workspace,
            &execution.binding,
            &execution.job.submission_token,
        )
    }
    pub(super) fn channel_for(
        &self,
        workspace: &str,
        binding: &Binding,
        submission_token: &str,
    ) -> cloud::Result<Channel> {
        let mut mac = Hmac::<Sha256>::new_from_slice(&self.key).map_err(why!(
            cloud::Error::configuration(),
            "exchange signing key rejected"
        ))?;
        mac.update(&encode(&json!([
            "native-cloud-exchange.v1",
            workspace,
            binding,
            submission_token
        ]))?);
        let token = format!("{:x}", mac.finalize().into_bytes());
        Ok(Channel {
            url: format!(
                "{}/api/worker-exchange/{}/{}/{}",
                self.url, binding.project, binding.run_id, binding.attempt_id
            ),
            token,
        })
    }

    pub(super) fn exec_code_channel(
        &self,
        workspace: &str,
        project: &str,
        exec_id: &str,
        source_id: &str,
    ) -> cloud::Result<Channel> {
        let mut mac = Hmac::<Sha256>::new_from_slice(&self.key).map_err(why!(
            cloud::Error::configuration(),
            "exchange signing key rejected"
        ))?;
        mac.update(&encode(&json!([
            "native-exec-code-exchange.v1",
            workspace,
            project,
            exec_id,
            source_id
        ]))?);
        let token = format!("{:x}", mac.finalize().into_bytes());
        Ok(Channel {
            url: format!(
                "{}/api/worker-exchange/{project}/exec-{exec_id}/attempt-001",
                self.url
            ),
            token,
        })
    }

    pub(super) fn exec_output_channel(
        &self,
        workspace: &str,
        project: &str,
        exec_id: &str,
    ) -> cloud::Result<Channel> {
        let mut mac = Hmac::<Sha256>::new_from_slice(&self.key).map_err(why!(
            cloud::Error::configuration(),
            "exchange signing key rejected"
        ))?;
        mac.update(&encode(&json!([
            "native-exec-output-exchange.v1",
            workspace,
            project,
            exec_id
        ]))?);
        let token = format!("{:x}", mac.finalize().into_bytes());
        Ok(Channel {
            url: format!(
                "{}/api/worker-exchange/{project}/exec-{exec_id}/attempt-001/exec-output",
                self.url
            ),
            token,
        })
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Saved {
    pub sequence: u64,
    pub packet_sha256: String,
    pub package_sha256: String,
    pub observed_at: String,
    pub evidence: Evidence,
    pub cursor: Option<Cursor>,
    pub importer: Option<JsonlImporter>,
    pub counts: ImportCounts,
    pub complete: bool,
    pub inputs: Vec<ml_exp_core::input_progress::Record>,
    pub checkpoint_error: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stdout_head: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stderr_head: Vec<String>,
}
/// The journal's lifecycle state for what the worker's sealed receipt says.
pub(super) fn training_state(worker: &ml_exp_core::managed::evidence::Observation) -> &'static str {
    use ml_exp_core::managed::evidence::Training;
    worker
        .receipt
        .as_ref()
        .map(|r| match r.training {
            Training::Completed => "SUCCEEDED",
            Training::Cancelled => "CANCELLED",
            Training::TimedOut => "TIMEOUT",
            Training::Failed => "FAILED",
            _ => "UNKNOWN",
        })
        .unwrap_or("RUNNING")
}
pub struct CodeGrant {
    project: String,
    source: String,
}
pub struct WorkerGrant {
    worker: String,
}
/// An open file of the store whose hash has been proven, read through that same handle.
pub struct WorkerContent {
    pub bytes: u64,
    file: std::fs::File,
}
impl WorkerContent {
    /// The proven file itself, for a transfer that reads it by offset.
    pub fn into_file(self) -> std::fs::File {
        self.file
    }
    pub fn each_chunk(
        self,
        mut send: impl FnMut(Vec<u8>) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        use std::io::Read;
        let mut file = self.file.take(self.bytes);
        let mut sent = 0;
        loop {
            let mut chunk = vec![0; 256 * 1024];
            let count = file.read(&mut chunk)?;
            if count == 0 {
                break;
            }
            chunk.truncate(count);
            send(chunk)?;
            sent += count as u64;
        }
        if sent != self.bytes {
            return Err(std::io::Error::other("the worker file became shorter"));
        }
        Ok(())
    }
}
impl Service {
    pub fn synchronize(
        &self,
        action: &str,
        request: &ml_exp_core::cloud::exchange::Sync,
        now: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<Value> {
        request
            .validate(action)
            .map_err(why!(cloud::Error::configuration()))?;
        if !self.enabled || self.exchange.is_none() {
            return Err(cloud::Error {
                code: "CLOUD_SYNC_DISABLED".into(),
                http_status: Some(403),
                uncertain: false,
            });
        }
        if let Some(retry) = self.sync_recovery_request(action, &request.request_id)? {
            return self.retry_sync(action, &request.request_id, &retry, now, cancelled);
        }
        let _lock = self.lock("exchange.synchronize")?;
        let prepared = self.load(action)?;
        if self.actions.observe(action).map_err(op)?["execution"]["status"] != "VERIFIED" {
            return Err(cloud::Error::evidence());
        }
        let execution = &prepared.execution;
        let guard = self
            .fence
            .existing_observation_guard(&execution.job.project, &execution.job.run_id)
            .map_err(why!(cloud::Error::evidence()))?;
        let backend = self.backend(&execution.backend_id)?;
        let collector = backend
            .collector
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?;
        let job = request
            .job(&execution.job)
            .map_err(why!(cloud::Error::configuration()))?;
        let job = self.with_result_limits(&execution.backend_id, job)?;
        // Before the job exists, so a purge sees a sync that may still copy checkpoints.
        self.record_sync_job(&prepared, &job)?;
        let check = || self.still_live(&guard, &execution.job.project, &execution.job.run_id);
        let status = self.submit_once_or_reconcile(
            collector,
            &job,
            ml_exp_core::cloud::pai::Allocation::Guaranteed,
            &check,
            cancelled,
        )?;
        let mut view = self.get(action, now)?;
        view["synchronization"] = json!({"request_id":request.request_id,"resources":{"gpus":job.gpus,"cpus":job.cpus,"memory_gb":job.memory_gb},"max_time_seconds":job.max_time_seconds,"job":status,"training_replayed":false});
        Ok(view)
    }
    pub(super) fn restore_reference(
        &self,
        project: &str,
        executor: &str,
        reference: &ml_exp_core::checkpoints::Reference,
    ) -> cloud::Result<Value> {
        Ok(self
            .restore_reference_with_scope(project, executor, reference)?
            .0)
    }
    /// Validate a `--resume-from` reference, returning the registered checkpoint document
    /// and (when restoring across executors via a verified OSS archive receipt) the source
    /// Attempt's verified `(storage_scope, state_root)`.
    pub(super) fn restore_reference_with_scope(
        &self,
        project: &str,
        executor: &str,
        reference: &ml_exp_core::checkpoints::Reference,
    ) -> cloud::Result<(Value, Option<(String, String)>)> {
        reference
            .validate()
            .map_err(why!(cloud::Error::evidence()))?;
        let Some(prepared) =
            self.saved_attempt(project, &reference.run_id, &reference.attempt_id)?
        else {
            // A Slurm source has no cloud slot. Reopen the exact live Attempt through its
            // owning service and require a verified archive, never a foreign mount path.
            let document = self
                .registration_source
                .get()
                .and_then(std::sync::Weak::upgrade)
                .and_then(|owner| owner.registration(project, reference))
                .ok_or_else(missing)?;
            let (context, _) = ml_exp_core::checkpoints::validate_document(
                &document,
                None,
                Some(&reference.checkpoint_id),
            )
            .map_err(|_| cloud::Error::evidence())?;
            let store = crate::checkpoints::Store::open_existing(&self.settings.registry_root)
                .map_err(|_| cloud::Error::evidence())?;
            if !self.has_artifacts()
                || !matches!(store.archived(&context,&reference.checkpoint_id),Ok(Some((current,Some(_)))) if current==document)
            {
                return Err(cloud::Error {
                    code: "CROSS_EXECUTOR_CHECKPOINT_NOT_ARCHIVED".into(),
                    http_status: Some(409),
                    uncertain: false,
                });
            }
            return Ok((document, Some((context.storage_scope, context.state_root))));
        };
        if prepared.execution.job.attempt_id != reference.attempt_id {
            return Err(cloud::Error::evidence());
        }
        let cross_executor = prepared.execution.backend_id != executor;
        let b = &prepared.execution.binding;
        let root = self
            .authority(project, &reference.run_id)?
            .child(OsStr::new(&reference.run_id), false)
            .map_err(io)?;
        if helper::sha256_bytes(&encode(&read(&root, "manifest.json")?)?) != b.run_sha256 {
            return Err(cloud::Error::evidence());
        }
        let context = self.checkpoint_context(&prepared)?;
        let store = crate::checkpoints::Store::open_existing(&self.settings.registry_root)
            .map_err(why!(cloud::Error::evidence()))?;
        let (document, archive_receipt) = store
            .archived(&context, &reference.checkpoint_id)
            .map_err(why!(cloud::Error::evidence()))?
            .ok_or_else(missing)?;
        if cross_executor && (!self.has_artifacts() || archive_receipt.is_none()) {
            return Err(cloud::Error {
                code: "CROSS_EXECUTOR_CHECKPOINT_NOT_ARCHIVED".into(),
                http_status: Some(409),
                uncertain: false,
            });
        }
        let cross_scope = cross_executor.then_some((context.storage_scope, context.state_root));
        Ok((document, cross_scope))
    }
}
