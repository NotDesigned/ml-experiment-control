//! Opt-in evaluation of exact, archived checkpoints. A child is a normal,
//! independently budgeted submission; only its accepted metrics can be relayed.
use crate::{checkpoints::Reference, first_submission::native::creation::Request};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub label: String,
    pub every_steps: u64,
    pub max_jobs: u32,
    pub gpus: u32,
    pub cpus: u32,
    pub memory_gb: u32,
    pub walltime_seconds: u64,
    pub command: Vec<String>,
    #[serde(default)]
    pub executor: Option<String>,
    #[serde(default)]
    pub runtime_id: Option<String>,
}
impl Plan {
    pub fn validate(&self) -> bool {
        crate::identity::validate_id(&self.label).is_ok()
            && self.label.len() <= 24
            && self.every_steps > 0
            && (1..=256).contains(&self.max_jobs)
            && self.gpus <= 64
            && (1..=2048).contains(&self.cpus)
            && (1..=16384).contains(&self.memory_gb)
            && (1..=86400).contains(&self.walltime_seconds)
            && !self.command.is_empty()
            && !self.command[0].trim().is_empty()
            && self.command.len() <= 128
            && self
                .command
                .iter()
                .all(|a| a.len() <= 8192 && !a.contains('\0'))
            && self.executor.is_some() == self.runtime_id.is_some()
            && self
                .executor
                .as_deref()
                .is_none_or(|e| crate::identity::validate_id(e).is_ok())
            && self.runtime_id.as_deref().is_none_or(|r| {
                r.strip_prefix("runtime.")
                    .is_some_and(crate::canonical::valid_hex_sha256)
            })
    }
    pub fn due(&self, step: u64) -> bool {
        step > 0 && self.every_steps > 0 && step % self.every_steps == 0
    }
    pub fn child(
        &self,
        parent: &Request,
        source: &str,
        reference: &Reference,
        child: &str,
    ) -> Result<Request, &'static str> {
        let target = self.executor.as_ref().unwrap_or(&parent.executor);
        let cross = target != &parent.executor;
        // Don't copy trainer arguments, mounts, arbitrary env, credentials, retry,
        // purge or evaluation policies to an independent job.
        let mut req = json!({"run_id":child,"executor":target,"runtime_id":self.runtime_id.as_ref().unwrap_or(&parent.runtime_id),
            "command":self.command,"seed":parent.seed,"resume_from":reference,"no_checkpoints":true,
            "resources":{"gpus":self.gpus,"cpus":self.cpus,"memory_gb":self.memory_gb},
            "walltime_seconds":self.walltime_seconds,"wandb":{"enabled":false},"mlflow":{"enabled":false},
            "group":"periodic-eval","parameters":{"eval_parent":parent.run_id,"eval_label":self.label}});
        if cross || self.runtime_id.is_some() {
            req["code_source_id"] = json!(parent.code_source_id.as_deref().unwrap_or(source));
        } else {
            req["code_source_id"] = json!(parent.code_source_id);
            req["data"] = json!(parent.data);
            req["shared_data"] = json!(parent.shared_data);
            if self.gpus > 0 {
                req["scheduling"] = json!(parent.scheduling);
            }
        }
        serde_json::from_value(req).map_err(|_| "invalid evaluation job")
    }
    /// Apply the same checkpoint provenance and namespace as a scalar result.
    pub fn table(&self, mut table: Value, step: u64, id: &str) -> Result<Value, &'static str> {
        let tail = table["name"]
            .as_str()
            .and_then(|n| n.strip_prefix("eval/"))
            .ok_or("invalid evaluation table")?;
        if table["step"].as_u64() != Some(step)
            || table["checkpoint_id"].as_str().is_some_and(|v| v != id)
        {
            return Err("off-step evaluation table");
        }
        let name = format!("eval/{}/{tail}", self.label);
        table["name"] = json!(name);
        table["checkpoint_id"] = json!(id);
        if !crate::records::valid_table(&table) {
            return Err("invalid evaluation table");
        }
        Ok(json!({"source":"periodic-evaluation","name":name,"checkpoint_id":id,"table":table}))
    }
    /// Normalize only complete scalar results. No arrival timestamps, worker
    /// identities or retry counters enter the stable result of one checkpoint.
    pub fn results(&self, rows: &[Value], step: u64, id: &str) -> Result<Vec<Value>, &'static str> {
        let mut names = BTreeSet::new();
        let mut out = Vec::new();
        for r in rows {
            let Some(key) = r["name"].as_str().and_then(|n| n.strip_prefix("eval/")) else {
                continue;
            };
            let name = format!("eval/{}/{key}", self.label);
            if key.is_empty()
                || name.len() > 128
                || r["status"] != "VALID"
                || r["step"].as_u64() != Some(step)
                || !r["value"].is_number()
                || !r["unit"].is_string()
                || !names.insert(name.clone())
                || r["checkpoint_id"].as_str().is_some_and(|v| v != id)
            {
                return Err("invalid, duplicate or off-step evaluation");
            }
            let mut item = json!({"name":name,"value":r["value"],"step":step,"checkpoint_id":id,"unit":r["unit"],"status":"VALID","source":"periodic-evaluation"});
            for k in ["variant_id", "dataset_id", "numerator", "denominator"] {
                if !r[k].is_null() {
                    item[k] = r[k].clone();
                }
            }
            out.push(item);
        }
        if out.is_empty() || out.len() > crate::records::DERIVED_MAX_RECORDS {
            return Err("missing or oversized evaluation");
        }
        out.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
        Ok(out)
    }
}
