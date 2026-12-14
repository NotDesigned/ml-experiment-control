use super::*;
use ml_exp_core::maintenance::{Plan, Selection};
impl Service {
    pub fn maintenance_plan(
        &self,
        action: &str,
        selection: Selection,
        request_id: String,
        now: &str,
    ) -> cloud::Result<Plan> {
        self.refresh(action, now, &AtomicBool::new(false))?;
        let prepared = self.load(action)?;
        let state = self.outbox.status(&prepared.execution.job)?;
        if !state["observation"]["state"].as_str().is_some_and(|s| {
            matches!(
                s,
                "SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT" | "PREEMPTED"
            )
        }) {
            return Err(cloud::Error::evidence());
        }
        let package = prepared
            .execution
            .package()
            .map_err(why!(cloud::Error::evidence()))?;
        let plan = Plan {
            contract: "native-storage-maintenance.v1".into(),
            config: package.config,
            selection,
            request_id,
        };
        plan.validate().map_err(why!(cloud::Error::evidence()))?;
        Ok(plan)
    }
    fn maintenance_original(&self, action: &str, plan: &Plan) -> cloud::Result<Prepared> {
        let snapshot = self.actions.observe(action).map_err(op)?;
        let scope = &plan
            .config
            .binding()
            .map_err(why!(cloud::Error::evidence()))?
            .identity;
        let prepared = self
            .saved_attempt(&scope.project, &scope.run_id, &scope.attempt_id)?
            .ok_or_else(missing)?;
        if snapshot["action_id"] != prepared.plan["action_id"]
            || snapshot["action_id"] != action
            || prepared
                .execution
                .package()
                .map_err(why!(cloud::Error::evidence()))?
                .config
                != plan.config
        {
            return Err(cloud::Error::evidence());
        }
        self.require_live(&scope.project, &scope.run_id)?;
        Ok(prepared)
    }
    pub fn maintenance_execute(&self, action: &str, plan: &Plan) -> cloud::Result<Value> {
        self.maintenance_execute_attempt(action, plan, 0)
    }
    pub(super) fn agent_maintenance_exec_id(plan: &Plan, attempt: u32) -> cloud::Result<String> {
        let id = plan.id().map_err(why!(cloud::Error::evidence()))?;
        if attempt == 0 {
            Ok(id[..32].to_owned())
        } else {
            Ok(
                canonical::digest(&json!(["agent-maintenance-attempt", id, attempt]))
                    .map_err(why!(cloud::Error::evidence()))?[..32]
                    .to_owned(),
            )
        }
    }

    /// The plan's job, or with `attempt` above 0 a further job running the same plan:
    /// the worker resumes its retained targets, or returns the receipt it already has.
    pub(super) fn maintenance_execute_attempt(
        &self,
        action: &str,
        plan: &Plan,
        attempt: u32,
    ) -> cloud::Result<Value> {
        if !self.enabled {
            return Err(cloud::Error::configuration());
        }
        let original = self.maintenance_original(action, plan)?;
        let execution = &original.execution;
        let backend = self.backend(&execution.backend_id)?;
        if let Some(collector) = backend.collector.as_ref() {
            let (job, _) = self.maintenance_job_resolved(execution, plan, attempt)?;
            let check = || self.maintenance_original(action, plan).map(|_| ());
            return self.submit_once_or_reconcile(
                collector,
                &job,
                ml_exp_core::cloud::pai::Allocation::Guaranteed,
                &check,
                &AtomicBool::new(false),
            );
        }
        if backend.adapter.profile.is_agent() {
            let exec_id = Self::agent_maintenance_exec_id(plan, attempt)?;
            if let Some(existing) = self.agent_broker.get_exec(&exec_id, 100) {
                return Ok(existing);
            }
            let (any_online, any_exec) =
                self.agent_broker.exec_online_status(&execution.backend_id);
            if !any_online || !any_exec {
                return Err(cloud::Error {
                    code: "AGENT_OFFLINE".into(),
                    http_status: Some(503),
                    uncertain: false,
                });
            }
            let (_, channel, plan_json, channel_json) =
                self.maintenance_job_base(execution, plan, attempt)?;
            let fallback_worker = execution
                .job
                .command
                .first()
                .cloned()
                .unwrap_or_else(|| "ml-exp-worker-rs".into());
            const AGENT_MAINT_SCRIPT: &str = "set -eu; w=\"/tmp/ml-exp-worker-maint-$$\"; \
                trap 'rm -f \"$w\"' EXIT; \
                if command -v curl >/dev/null 2>&1; then \
                  curl -fsSL --noproxy '*' --retry 2 --connect-timeout 15 --max-time 180 \
                    -H \"Authorization: Bearer $2\" \
                    -H \"X-ML-Exp-Worker-Role: maintenance\" \
                    \"$1/worker\" -o \"$w\" && chmod 700 \"$w\" && \
                    \"$w\" storage-maintain --plan-json \"$3\" --channel-json \"$4\"; \
                elif command -v ml-exp-worker-rs >/dev/null 2>&1; then \
                  ml-exp-worker-rs storage-maintain --plan-json \"$3\" --channel-json \"$4\"; \
                else \
                  \"$5\" storage-maintain --plan-json \"$3\" --channel-json \"$4\"; \
                fi";
            let cmd = vec![
                "/bin/sh".into(),
                "-c".into(),
                AGENT_MAINT_SCRIPT.into(),
                "ml-exp-agent-maint".into(),
                channel.url,
                channel.token,
                plan_json,
                channel_json,
                fallback_worker,
            ];
            self.agent_broker.enqueue_exec(
                exec_id.clone(),
                execution.backend_id.clone(),
                "host".into(),
                0,
                1,
                1,
                600,
                cmd,
                None,
                std::collections::BTreeMap::new(),
                std::collections::BTreeMap::new(),
                None,
            )?;
            return Ok(json!({
                "exec_id": exec_id,
                "executor": execution.backend_id,
                "kind": "agent",
                "state": "QUEUED",
            }));
        }
        Err(cloud::Error::configuration())
    }
    /// Resolves the maintenance job for `attempt`, preferring the current-worker bootstrap
    /// when a worker store is configured while preserving compatibility with pre-existing
    /// legacy outbox slots created before bootstrap was introduced. Returns `(job, is_legacy)`.
    pub(super) fn maintenance_job_resolved(
        &self,
        execution: &Execution,
        plan: &Plan,
        attempt: u32,
    ) -> cloud::Result<(ml_exp_core::cloud::Job, bool)> {
        let has_worker_store = self
            .builds
            .as_ref()
            .and_then(|b| b.worker_store.as_ref())
            .is_some();
        if !has_worker_store {
            return Ok((self.maintenance_job_legacy(execution, plan, attempt)?, true));
        }
        let bootstrapped = self.maintenance_job_bootstrapped(execution, plan, attempt)?;
        match self.sync_outbox.optional_status(&bootstrapped) {
            Ok(_) => Ok((bootstrapped, false)),
            Err(_) => Ok((self.maintenance_job_legacy(execution, plan, attempt)?, true)),
        }
    }
    fn maintenance_job_base(
        &self,
        execution: &Execution,
        plan: &Plan,
        attempt: u32,
    ) -> cloud::Result<(
        ml_exp_core::cloud::Job,
        ml_exp_core::cloud::exchange::Channel,
        String,
        String,
    )> {
        let package = execution
            .package()
            .map_err(why!(cloud::Error::evidence()))?;
        let channel = package.channel;
        let mut job = execution.job.clone();
        let id = plan.id().map_err(why!(cloud::Error::evidence()))?;
        // The run name decides the outbox slot, so each plan is one job of its own and
        // a finished plan cannot close the way to the next. The plan names the Attempt.
        if attempt == 0 {
            job.run_id = format!("maintenance-{}", &id[..32]);
            job.submission_token = id[..32].into();
        } else {
            job.run_id = format!("maintenance-{}-{attempt}", &id[..24]);
            job.submission_token = canonical::digest(&json!(["maintenance-attempt", id, attempt]))
                .map_err(why!(cloud::Error::evidence()))?[..32]
                .into();
        }
        job.gpus = 0;
        job.priority = 5;
        let plan_json = String::from_utf8(encode(plan)?).map_err(why!(cloud::Error::evidence()))?;
        let channel_json =
            String::from_utf8(encode(&channel)?).map_err(why!(cloud::Error::evidence()))?;
        Ok((job, channel, plan_json, channel_json))
    }
    /// Legacy CPU job invoking the image's baked-in worker binary directly.
    pub(super) fn maintenance_job_legacy(
        &self,
        execution: &Execution,
        plan: &Plan,
        attempt: u32,
    ) -> cloud::Result<ml_exp_core::cloud::Job> {
        let (mut job, _, plan_json, channel_json) =
            self.maintenance_job_base(execution, plan, attempt)?;
        let worker = execution
            .job
            .command
            .first()
            .ok_or_else(cloud::Error::evidence)?;
        job.command = vec![
            worker.into(),
            "storage-maintain".into(),
            "--plan-json".into(),
            plan_json,
            "--channel-json".into(),
            channel_json,
        ];
        self.with_result_limits(&execution.backend_id, job)
    }
    /// Bootstrapped CPU job that fetches the current server worker into container-local
    /// `/tmp` (requiring zero CPFS bytes) before running `storage-maintain`. The command
    /// stays deterministic across server upgrades because no mutable hash is embedded.
    fn maintenance_job_bootstrapped(
        &self,
        execution: &Execution,
        plan: &Plan,
        attempt: u32,
    ) -> cloud::Result<ml_exp_core::cloud::Job> {
        let (mut job, channel, plan_json, channel_json) =
            self.maintenance_job_base(execution, plan, attempt)?;
        let fallback_worker = execution
            .job
            .command
            .first()
            .ok_or_else(cloud::Error::evidence)?
            .clone();
        const SCRIPT: &str = "set -eu; w=/tmp/ml-exp-worker-maint; \
            if command -v curl >/dev/null 2>&1; then \
              curl -fsSL --noproxy '*' --retry 2 --connect-timeout 15 --max-time 180 \
                -H \"Authorization: Bearer $2\" \
                -H \"X-ML-Exp-Worker-Role: maintenance\" \
                \"$1/worker\" -o \"$w\"; \
            elif command -v python3 >/dev/null 2>&1; then \
              python3 -c 'import sys,urllib.request; op=urllib.request.build_opener(urllib.request.ProxyHandler({})); r=urllib.request.Request(sys.argv[1]+\"/worker\",headers={\"Authorization\":\"Bearer \"+sys.argv[2],\"X-ML-Exp-Worker-Role\":\"maintenance\"}); open(sys.argv[3],\"wb\").write(op.open(r,timeout=180).read())' \"$1\" \"$2\" \"$w\"; \
            else \
              exec \"$5\" storage-maintain --plan-json \"$3\" --channel-json \"$4\"; \
            fi; \
            chmod 700 \"$w\"; \
            exec \"$w\" storage-maintain --plan-json \"$3\" --channel-json \"$4\"";
        job.command = vec![
            "/bin/sh".into(),
            "-c".into(),
            SCRIPT.into(),
            "ml-exp-maint-bootstrap".into(),
            channel.url,
            channel.token,
            plan_json,
            channel_json,
            fallback_worker,
        ];
        self.with_result_limits(&execution.backend_id, job)
    }
    /// The CPU job that runs one plan with the Attempt's own worker and capability.
    pub(super) fn maintenance_job(
        &self,
        execution: &Execution,
        plan: &Plan,
        attempt: u32,
    ) -> cloud::Result<ml_exp_core::cloud::Job> {
        self.maintenance_job_resolved(execution, plan, attempt)
            .map(|(job, _)| job)
    }
    pub fn maintenance_auth(&self, action: &str, plan: &Plan, token: &str) -> cloud::Result<()> {
        use subtle::ConstantTimeEq;
        let prepared = self.maintenance_original(action, plan)?;
        let channel = self
            .exchange
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?
            .channel(&self.workspace, &prepared.execution)?;
        if !bool::from(channel.token.as_bytes().ct_eq(token.as_bytes())) {
            return Err(cloud::Error {
                code: "WORKER_AUTH_REQUIRED".into(),
                http_status: Some(401),
                uncertain: false,
            });
        }
        Ok(())
    }
    pub fn maintenance_release_object(
        &self,
        action: &str,
        plan: &Plan,
        cursor: u64,
    ) -> cloud::Result<(bool, u64)> {
        let _lock = self.lock("maintenance.maintenance_release_object")?;
        let prepared = self.maintenance_original(action, plan)?;
        let Some(mut saved) = self.artifact_saved(&prepared)? else {
            return Ok((true, 0));
        };
        let id = plan.id().map_err(why!(cloud::Error::evidence()))?;
        if !matches!(plan.selection, Selection::Outputs)
            || saved
                .administrative_release
                .as_ref()
                .is_some_and(|old| old != &id)
            || cursor > saved.released_parts
        {
            return Err(cloud::Error::evidence());
        }
        // Administrative deletion is separate from verified download receipts.
        saved.administrative_release = Some(id);
        self.artifact_save(&prepared, &saved)?;
        let count = crate::objects::parts(&saved.bundle.archive).map_err(io)?;
        if saved.released_parts >= count {
            return Ok((true, saved.released_parts));
        }
        self.objects
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?
            .release(&saved.bundle.archive, saved.released_parts)
            .map_err(io)?;
        saved.released_parts += 1;
        self.artifact_save(&prepared, &saved)?;
        Ok((saved.released_parts == count, saved.released_parts))
    }
}

impl Service {
    pub fn for_attempt_admin(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        now: &str,
    ) -> cloud::Result<Value> {
        let prepared = self
            .saved_attempt(project, run, attempt)?
            .ok_or_else(missing)?;
        self.get(
            prepared.plan["action_id"]
                .as_str()
                .ok_or_else(cloud::Error::evidence)?,
            now,
        )
    }
}
