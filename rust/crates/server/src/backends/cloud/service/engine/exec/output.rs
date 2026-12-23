//! Accept the output of a diagnostic command.
use super::*;

impl Service {
    /// Receive streamed stdout/stderr lines + optional exit code from an ephemeral
    /// PAI `ml-exp exec` launcher before the short-lived Kubernetes pod is torn down.
    pub fn receive_exec_output(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        token: &str,
        body: &Value,
    ) -> cloud::Result<Value> {
        use subtle::ConstantTimeEq;
        let denied = || cloud::Error {
            code: "WORKER_AUTH_DENIED".into(),
            http_status: Some(403),
            uncertain: false,
        };
        if attempt != "attempt-001" {
            return Err(denied());
        }
        let Some(exec_id) = run.strip_prefix("exec-") else {
            return Err(denied());
        };
        let slot_name = exec_slot_name(exec_id).map_err(|_| denied())?;
        let expected = self
            .exchange
            .as_ref()
            .ok_or_else(denied)?
            .exec_output_channel(&self.workspace, project, exec_id)?;
        if !bool::from(expected.token.as_bytes().ct_eq(token.as_bytes())) {
            return Err(denied());
        }
        if !self
            .slots
            .entry_exists(OsStr::new(&slot_name))
            .map_err(io)?
        {
            return Err(denied());
        }
        let saved: SavedExec = serde_json::from_value(read(&self.slots, &slot_name)?)
            .map_err(why!(cloud::Error::evidence()))?;
        if !saved.project.is_empty() && saved.project != project {
            return Err(denied());
        }
        let out_doc = SavedExecOutput::from_payload(body)?;
        let out_slot = exec_output_slot_name(exec_id)?;
        self.slots
            .replace_regular(OsStr::new(&out_slot), &encode(&out_doc)?)
            .map_err(io)?;
        Ok(json!({"recorded": true}))
    }
}
