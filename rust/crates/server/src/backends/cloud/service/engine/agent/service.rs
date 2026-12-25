//! Agent operations of the cloud service.
use super::*;

// ---- Service Facade Methods for Agent Broker ----

impl Service {
    pub fn agent_broker(&self) -> &Arc<AgentBroker> {
        &self.agent_broker
    }

    /// Whether the executor exists and is not an agent.
    fn other_backend(&self, executor: &str) -> bool {
        self.try_backend(executor)
            .is_some_and(|b| !b.adapter.profile.is_agent())
    }

    pub(in super::super) fn register_dynamic_agent_backend(
        &self,
        profile: &agent::Profile,
    ) -> cloud::Result<()> {
        let worker_sha = self.builds.as_ref().map(|b| b.worker_sha256.as_str());
        let def = definition_for_profile(profile, worker_sha)?;
        let adapter = Adapter::new(def.profile.clone(), self.agent_broker.clone() as Shared)?;
        let mut guard = self
            .backends
            .write()
            .map_err(|_| cloud::Error::evidence())?;
        guard.entry(def.executor.clone()).or_insert_with(|| {
            Arc::new(Backend {
                definition: def,
                adapter,
                collector: None,
            })
        });
        Ok(())
    }

    /// An executor can be saved without a backend, when a later step of the request that
    /// created it was refused.
    fn ensure_agent_backend(&self, profile: &agent::Profile) -> cloud::Result<()> {
        if self.try_backend(&profile.executor).is_some() {
            return Ok(());
        }
        self.register_dynamic_agent_backend(profile)
    }

    pub fn agent_create_token(&self, req: CreateAgentTokenRequest) -> cloud::Result<Value> {
        let (view, maybe_profile) = self
            .agent_broker
            .create_token(req, |ex| self.other_backend(ex))?;
        if let Some(profile) = maybe_profile {
            self.register_dynamic_agent_backend(&profile)?;
        }
        Ok(view)
    }

    pub fn agent_request_upgrade(&self, executor: &str) -> cloud::Result<Value> {
        let expected_worker = self.builds.as_ref().map(|b| b.worker_sha256.clone());
        self.agent_broker
            .request_executor_upgrade(executor, expected_worker)
    }

    pub fn agent_provisioner_heartbeat(
        &self,
        req: ProvisionerHeartbeatRequest,
    ) -> cloud::Result<ProvisionerHeartbeatResponse> {
        let (resp, profiles) = self
            .agent_broker
            .provisioner_heartbeat(req, |ex| self.other_backend(ex))?;
        for profile in &profiles {
            self.ensure_agent_backend(profile)?;
        }
        Ok(resp)
    }

    pub fn agent_register(
        &self,
        auth: &AuthorizedToken,
        req: RegisterRequest,
    ) -> cloud::Result<RegisterResponse> {
        let expected_worker = self.builds.as_ref().map(|b| b.worker_sha256.clone());
        let (resp, profile) = self
            .agent_broker
            .register(auth, req, expected_worker, |ex| self.other_backend(ex))?;
        self.ensure_agent_backend(&profile)?;
        Ok(resp)
    }

    pub fn agent_heartbeat(
        &self,
        auth: &AuthorizedToken,
        req: HeartbeatRequest,
    ) -> cloud::Result<HeartbeatResponse> {
        let expected_worker = self.builds.as_ref().map(|b| b.worker_sha256.clone());
        self.agent_broker.heartbeat(auth, req, expected_worker)
    }

    pub fn agent_claim_once(
        &self,
        auth: &AuthorizedToken,
        req: &ClaimRequest,
    ) -> cloud::Result<Option<ClaimedJob>> {
        self.agent_broker.try_claim(auth, req, |job| {
            let prepared = self
                .saved_attempt(&job.project, &job.run_id, &job.attempt_id)?
                .ok_or_else(cloud::Error::evidence)?;
            let pkg = prepared
                .execution
                .package()
                .map_err(why!(cloud::Error::evidence()))?;
            let package_bytes = serde_json::to_vec(
                &serde_json::to_value(&pkg).map_err(why!(cloud::Error::evidence()))?,
            )
            .map_err(why!(cloud::Error::evidence()))?;
            let package_sha256 = helper::sha256_bytes(&package_bytes);
            let drain_grace_seconds = pkg
                .manifest
                .environment
                .get("ML_EXP_DRAIN_GRACE_SECONDS")
                .and_then(|s| s.parse::<u64>().ok());
            // Derive runtime name from sentinel image `agent/<name>@sha256:...` or default "host".
            let runtime_name = prepared
                .execution
                .job
                .image
                .strip_prefix("agent/")
                .and_then(|rest| rest.split_once('@'))
                .map(|(n, _)| n.to_owned())
                .unwrap_or_else(|| "host".into());
            Ok(ClaimPackageInfo {
                runtime_name,
                drain_grace_seconds,
                package_url: format!("{}/package", pkg.channel.url),
                package_token: pkg.channel.token,
                package_sha256,
            })
        })
    }

    pub fn agent_claim_next(
        &self,
        auth: &AuthorizedToken,
        req: &ClaimRequest,
    ) -> cloud::Result<ClaimResponse> {
        if let Some(exec) = self.agent_broker.try_claim_exec(auth, req)? {
            return Ok(ClaimResponse {
                job: None,
                exec: Some(exec),
            });
        }
        let job = self.agent_claim_once(auth, req)?;
        Ok(ClaimResponse { job, exec: None })
    }

    pub fn agent_worker_binary(&self) -> cloud::Result<(String, exchange::WorkerContent)> {
        let builds = self
            .builds
            .as_ref()
            .ok_or_else(|| agent_err(404, "AGENT_WORKER_BINARY_UNAVAILABLE"))?;
        let content = self.stored_worker(&builds.worker_sha256)?;
        Ok((builds.worker_sha256.clone(), content))
    }
}
