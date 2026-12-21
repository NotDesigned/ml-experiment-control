//! A single experiment configuration and stable recovery identity. These
//! decisions neither build an image nor dispatch a training job.
use crate::{
    canonical,
    cloud::build,
    first_submission::native::{Approval, creation},
    submission,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub request_id: String,
    pub run: Map<String, Value>,
    pub runtime: Option<build::Definition>,
    #[serde(default)]
    pub approval: Approval,
}
impl Request {
    pub fn validate(&self, project: &str) -> Result<(), &'static str> {
        submission::validate_submission_token(&self.request_id)
            .map_err(|_| "preparation request identity")?;
        self.resolve(project, &format!("sha256:{}", "0".repeat(64)))?;
        Ok(())
    }
    /// `frozen` is what `build::Definition::id` builds the Runtime's identity from.
    pub fn resolve(&self, project: &str, frozen: &str) -> Result<creation::Request, &'static str> {
        let mut run = self.run.clone();
        if let Some(definition) = &self.runtime {
            let id = definition
                .id(project, frozen)
                .map_err(|_| "preparation environment")?;
            if run.get("executor").and_then(Value::as_str) != Some(&definition.executor)
                || run.contains_key("runtime_id")
            {
                return Err("preparation environment scope");
            }
            run.insert("runtime_id".into(), json!(id));
        }
        let run: creation::Request = serde_json::from_value(Value::Object(run))
            .map_err(|_| "preparation Run configuration")?;
        run.validate(project).map_err(|e| e.0)?;
        Ok(run)
    }
    pub fn id(&self, project: &str) -> Result<String, &'static str> {
        self.validate(project)?;
        id(project, &self.request_id)
    }
}
/// The recovery identity of a request, known before its source has been uploaded.
pub fn id(project: &str, request_id: &str) -> Result<String, &'static str> {
    Ok(format!(
        "preparation-{}",
        &canonical::digest(&json!([
            "native-experiment-preparation.v1",
            project,
            request_id
        ]))
        .map_err(|_| "preparation identity")?[..32]
    ))
}

/// A bounded Cartesian product. Expanding a batch never submits work and does
/// not choose a winning metric or merge different evaluation protocols.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Batch {
    pub request_id: String,
    pub experiment: Request,
    #[serde(default)]
    pub parameters: std::collections::BTreeMap<String, Vec<Value>>,
    #[serde(default)]
    pub seeds: Vec<i64>,
}
pub const MAX_BATCH: usize = 256;
/// Unknown submissions consume capacity. Only exact terminal scheduler
/// evidence releases a slot; process completion and result publication do not.
pub fn occupied(row: &Value) -> bool {
    if row["status"] == "UNKNOWN" {
        return true;
    }
    let submission = &row["submission"];
    if submission.is_null() {
        return false;
    }
    if submission["status"] == "PREPARED" {
        return submission["next_action"] == "WAIT";
    }
    let state = submission
        .pointer("/cloud_observation/observation/state")
        .or_else(|| submission.pointer("/execution/result/observation/status/state"));
    !state.and_then(Value::as_str).is_some_and(|s| {
        matches!(
            s,
            "SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT" | "PREEMPTED"
        )
    })
}
impl Batch {
    pub fn expand(&self, project: &str) -> Result<Vec<Request>, &'static str> {
        submission::validate_submission_token(&self.request_id)
            .map_err(|_| "batch request identity")?;
        self.experiment.validate(project)?;
        let base = self
            .experiment
            .run
            .get("run_id")
            .and_then(Value::as_str)
            .ok_or("batch run identity")?;
        if base.len() > 100 || self.parameters.len() > 32 || self.seeds.len() > MAX_BATCH {
            return Err("batch bounds");
        }
        let mut choices = vec![Map::new()];
        for (key, values) in &self.parameters {
            if key.is_empty()
                || key.len() > 128
                || values.is_empty()
                || choices
                    .len()
                    .checked_mul(values.len())
                    .is_none_or(|n| n > MAX_BATCH)
            {
                return Err("batch parameter bounds");
            }
            let mut unique = std::collections::BTreeSet::new();
            for value in values {
                if !unique.insert(canonical::digest(value).map_err(|_| "batch parameter value")?) {
                    return Err("duplicate batch parameter");
                }
            }
            choices = choices
                .into_iter()
                .flat_map(|row| {
                    values.iter().map(move |value| {
                        let mut next = row.clone();
                        next.insert(key.clone(), value.clone());
                        next
                    })
                })
                .collect();
        }
        let seeds = if self.seeds.is_empty() {
            vec![
                self.experiment
                    .run
                    .get("seed")
                    .and_then(Value::as_i64)
                    .ok_or("batch seed")?,
            ]
        } else {
            self.seeds.clone()
        };
        if seeds
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            != seeds.len()
            || choices
                .len()
                .checked_mul(seeds.len())
                .is_none_or(|n| n > MAX_BATCH)
        {
            return Err("batch seed or size bounds");
        }
        let mut requests = Vec::new();
        for row in choices {
            for seed in &seeds {
                let digest = canonical::digest(&json!([
                    "native-experiment-batch.v1",
                    project,
                    self.request_id,
                    self.experiment.request_id,
                    &row,
                    seed
                ]))
                .map_err(|_| "batch child identity")?;
                let mut request = self.experiment.clone();
                request.request_id = digest[..32].into();
                request
                    .run
                    .insert("run_id".into(), json!(format!("{base}-{}", &digest[..16])));
                request.run.insert("seed".into(), json!(seed));
                let parameters = request
                    .run
                    .entry("parameters")
                    .or_insert_with(|| json!({}))
                    .as_object_mut()
                    .ok_or("batch parameters object")?;
                parameters.extend(row.clone());
                request.validate(project)?;
                requests.push(request);
            }
        }
        Ok(requests)
    }
}
/// Age threshold (5 minutes) after which an idle client-driven preparation
/// (`auto_submit == false`, no active build/conversion) is classified as `NOT_SUBMITTED`
/// instead of `PREPARING_IMAGE` so abandoned historical preparations never pollute
/// `ml-exp list --active` or GPU resource totals.
pub const IDLE_PREPARATION_GRACE_SECONDS: i64 = 300;

/// Single source of truth for classifying an unsubmitted preparation (`submission == null`)
/// across both `ml-exp list` (`server/src/api.rs`) and `ml-exp status` (`client/src/presentation.rs`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingStatus {
    pub state: &'static str,
    pub note: String,
    pub phase_label: Option<&'static str>,
    pub image_error_code: Option<String>,
    pub image_error_detail: Option<String>,
}

/// Classify a preparation view (`setup_view`) when no scheduler submission exists yet.
/// `age_seconds` is `Some(now - mtime)` when known (e.g. from `.setup.json` on disk).
pub fn classify_pending(prep: &Value, age_seconds: Option<i64>) -> PendingStatus {
    if prep["abandoned"] == true || prep["status"] == "ABANDONED" {
        if prep["cancelled"] == true {
            return PendingStatus {
                state: "CANCELLED",
                note: "cancelled before submission".into(),
                phase_label: Some("cancelled before submission"),
                image_error_code: None,
                image_error_detail: None,
            };
        }
        let reason = prep["abandoned_reason"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or("preparation failed or cancelled");
        return PendingStatus {
            state: "FAILED",
            note: reason.to_owned(),
            phase_label: Some("abandoned"),
            image_error_code: Some("PREPARATION_ABANDONED".into()),
            image_error_detail: Some(reason.to_owned()),
        };
    }
    let runtime = &prep["runtime"];
    let rt_status = runtime["status"].as_str().unwrap_or("");
    let rt_phase = runtime["phase"]
        .as_str()
        .or_else(|| runtime["progress"]["phase"].as_str());
    let build_error = &runtime["build_error"];
    let err_code = build_error["code"].as_str();
    let build_failure = &build_error["build_failure"];
    let err_phase = build_error["phase"]
        .as_str()
        .or_else(|| build_failure["details"]["phase"].as_str())
        .or(rt_phase);
    let is_executing = rt_status == "EXECUTING"
        || matches!(err_code, Some("OCI_TO_SIF_EXECUTING" | "BUILD_EXECUTING"));
    if is_executing {
        let phase_label =
            if err_phase == Some("OCI_TO_SIF") || err_code == Some("OCI_TO_SIF_EXECUTING") {
                "converting OCI -> SIF"
            } else {
                "building image on DSW"
            };
        return PendingStatus {
            state: "PREPARING_IMAGE",
            note: phase_label.to_owned(),
            phase_label: Some(phase_label),
            image_error_code: None,
            image_error_detail: None,
        };
    }

    let is_not_dispatched = err_code == Some("NATIVE_BUILD_NOT_DISPATCHED");
    let has_terminal_failure = !is_not_dispatched
        && ((rt_status == "RECONCILE_REQUIRED" && err_code.is_some())
            || build_failure.is_object()
            || matches!(
                err_code,
                Some(
                    "BUILD_RECEIPT_MISSING"
                        | "PAI_DSW_BUILD_FAILED"
                        | "OCI_TO_SIF_FAILED"
                        | "OCI_TO_SIF_UNCONFIRMED"
                )
            ));
    if has_terminal_failure {
        let effective_code = if err_code == Some("BUILD_RECEIPT_MISSING") {
            build_failure["code"].as_str().or(err_code)
        } else {
            err_code.or_else(|| build_failure["code"].as_str())
        };
        let reason = build_error["stderr"]
            .as_str()
            .filter(|s| !s.is_empty())
            .or_else(|| {
                build_error["details"]["reason"]
                    .as_str()
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| {
                build_failure["details"]["reason"]
                    .as_str()
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| build_failure["stderr"].as_str().filter(|s| !s.is_empty()));
        let phase_label = if err_phase == Some("OCI_TO_SIF") {
            "OCI -> SIF failed"
        } else {
            "image build failed"
        };
        let detail = reason.or(effective_code).unwrap_or("image error");
        return PendingStatus {
            state: "FAILED",
            note: format!("{phase_label}: {detail}"),
            phase_label: Some(phase_label),
            image_error_code: effective_code.map(str::to_owned),
            image_error_detail: reason.map(str::to_owned),
        };
    }

    if prep["phase"] == "DATA_PREPARATION" {
        return PendingStatus {
            state: "PREPARING_IMAGE",
            note: "materializing dataset".to_owned(),
            phase_label: Some("materializing dataset"),
            image_error_code: None,
            image_error_detail: None,
        };
    }

    if prep["auto_submit"] == true
        && prep["auto_submitted"] != true
        && matches!(rt_status, "READY" | "EXISTING")
    {
        return PendingStatus {
            state: "AWAITING_SUBMISSION",
            note: "awaiting auto-submit".to_owned(),
            phase_label: Some("awaiting auto-submit"),
            image_error_code: None,
            image_error_detail: None,
        };
    }

    if (prep["auto_submit"] == true && prep["auto_submitted"] != true)
        || age_seconds.is_some_and(|age| age <= IDLE_PREPARATION_GRACE_SECONDS)
    {
        return PendingStatus {
            state: "PREPARING_IMAGE",
            note: "preparing environment".to_owned(),
            phase_label: None,
            image_error_code: None,
            image_error_detail: None,
        };
    }

    let idle_note = if is_not_dispatched {
        "build not dispatched"
    } else if matches!(rt_status, "READY" | "EXISTING") {
        "prepared; not submitted"
    } else {
        "preparation incomplete"
    };
    PendingStatus {
        state: "NOT_SUBMITTED",
        note: idle_note.to_owned(),
        phase_label: Some(idle_note),
        image_error_code: None,
        image_error_detail: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> Request {
        serde_json::from_value(json!({"request_id":"a".repeat(32),"run":{"run_id":"trial","runtime_id":format!("runtime.{}","1".repeat(64)),"executor":"dlc","command":["train"],"resources":{"gpus":1,"cpus":2,"memory_gb":4},"walltime_seconds":300,"seed":42},"approval":{"max_gpu_hours":1.0,"reason":"test"}})).unwrap()
    }
    #[test]
    fn prepare_allows_optional_cost_metadata_and_refuses_runtime_ambiguity() {
        let mut a = request();
        assert!(a.validate("demo").is_ok());
        a.approval.max_gpu_hours = 0.;
        assert!(a.validate("demo").is_ok());
        a = request();
        let id = a.id("demo").unwrap();
        a.run.insert("seed".into(), json!(43));
        assert_eq!(id, a.id("demo").unwrap()); // same recovery slot, shell detects payload conflict
        assert_ne!(id, a.id("other").unwrap());
        a.runtime = Some(crate::cloud::build::Definition {
            source_id: format!("source.{}", "2".repeat(64)),
            executor: "dlc".into(),
            base_image: format!("registry.example/base@sha256:{}", "3".repeat(64)),
            dockerfile: "Dockerfile".into(),
        });
        assert!(a.validate("demo").is_err());
        a.run.remove("runtime_id");
        assert!(a.validate("demo").is_ok());
    }
    #[test]
    fn matrix_has_stable_independent_children_and_rejects_unbounded_or_duplicate_choices() {
        let mut b = Batch {
            request_id: "b".repeat(32),
            experiment: request(),
            parameters: std::collections::BTreeMap::from([(
                "lr".into(),
                vec![json!(0.01), json!(0.02)],
            )]),
            seeds: vec![42, 43],
        };
        let children = b.expand("demo").unwrap();
        assert_eq!(children.len(), 4);
        assert_eq!(json!(children), json!(b.expand("demo").unwrap()));
        assert_eq!(
            children
                .iter()
                .map(|c| c.id("demo").unwrap())
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            4
        );
        assert_eq!(children[0].run["parameters"]["lr"], 0.01);
        assert_eq!(children[1].run["seed"], 43);
        b.seeds = vec![42, 42];
        assert!(b.expand("demo").is_err());
        b.seeds = vec![42];
        b.parameters.insert("lr".into(), vec![json!(1), json!(1)]);
        assert!(b.expand("demo").is_err());
        b.parameters
            .insert("lr".into(), (0..257).map(|n| json!(n)).collect());
        assert!(b.expand("demo").is_err());
    }
    #[test]
    fn scheduling_slots_follow_scheduler_evidence_and_reserve_unknown_effects() {
        assert!(!occupied(&json!({"status":"PREPARING","submission":null})));
        assert!(occupied(&json!({"status":"UNKNOWN"})));
        assert!(!occupied(&json!({"submission":{"status":"PREPARED"}})));
        assert!(occupied(
            &json!({"submission":{"status":"RECONCILE_REQUIRED"}})
        ));
        assert!(occupied(
            &json!({"submission":{"status":"VERIFIED","training":"COMPLETED","execution":{"result":{"observation":{"status":{"state":"RUNNING"}}}}}})
        ));
        for terminal in ["SUCCEEDED", "FAILED", "CANCELLED", "TIMEOUT", "PREEMPTED"] {
            assert!(!occupied(
                &json!({"submission":{"status":"VERIFIED","cloud_observation":{"observation":{"state":terminal}}}})
            ));
            assert!(!occupied(
                &json!({"submission":{"status":"VERIFIED","execution":{"result":{"observation":{"status":{"state":terminal}}}}}})
            ));
        }
    }

    #[test]
    fn classify_pending_separates_active_builds_failures_and_abandoned_preparations() {
        // Active OCI -> SIF conversion stays PREPARING_IMAGE regardless of age.
        let converting = json!({
            "status": "PREPARING",
            "phase": "ENVIRONMENT_PREPARATION",
            "auto_submit": false,
            "runtime": {
                "status": "EXECUTING",
                "build_error": {"code": "OCI_TO_SIF_EXECUTING", "phase": "OCI_TO_SIF"}
            }
        });
        let s = classify_pending(&converting, Some(3600));
        assert_eq!(s.state, "PREPARING_IMAGE");
        assert_eq!(s.note, "converting OCI -> SIF");

        // Reconciled-back-to-PREPARED DSW failure (like df-step-v1) is FAILED, never PREPARING_IMAGE.
        let reconciled_fail = json!({
            "status": "PREPARING",
            "phase": "ENVIRONMENT_PREPARATION",
            "auto_submit": false,
            "runtime": {
                "status": "PREPARED",
                "phase": "PREPARED",
                "build_error": {
                    "code": "BUILD_RECEIPT_MISSING",
                    "retry_safe": true,
                    "build_failure": {
                        "code": "PAI_DSW_BUILD_FAILED",
                        "details": {"phase": "BUILDING_ON_DSW", "reason": "DSW_WORKER_FAILED"}
                    }
                }
            }
        });
        let s = classify_pending(&reconciled_fail, Some(500_000));
        assert_eq!(s.state, "FAILED");
        assert_eq!(s.note, "image build failed: DSW_WORKER_FAILED");
        assert_eq!(s.image_error_code.as_deref(), Some("PAI_DSW_BUILD_FAILED"));

        // Ready image whose client abandoned before execute is NOT_SUBMITTED after grace window.
        let ready_abandoned = json!({
            "status": "PREPARING",
            "phase": "ENVIRONMENT_PREPARATION",
            "auto_submit": false,
            "runtime": {"status": "READY", "phase": "READY", "build_error": null}
        });
        assert_eq!(
            classify_pending(&ready_abandoned, Some(60)).state,
            "PREPARING_IMAGE"
        );
        let stale = classify_pending(&ready_abandoned, Some(3600));
        assert_eq!(stale.state, "NOT_SUBMITTED");
        assert_eq!(stale.note, "prepared; not submitted");

        // Never-dispatched build without auto_submit is NOT_SUBMITTED after grace window.
        let not_dispatched = json!({
            "status": "PREPARING",
            "phase": "ENVIRONMENT_PREPARATION",
            "auto_submit": false,
            "runtime": {
                "status": "PREPARED",
                "build_error": {"code": "NATIVE_BUILD_NOT_DISPATCHED"}
            }
        });
        let nd = classify_pending(&not_dispatched, Some(900));
        assert_eq!(nd.state, "NOT_SUBMITTED");
        assert_eq!(nd.note, "build not dispatched");

        // A ready runtime waiting for submission is not an image build.
        let armed = json!({
            "status": "PREPARING",
            "phase": "ENVIRONMENT_PREPARATION",
            "auto_submit": true,
            "auto_submitted": false,
            "runtime": {"status": "READY"}
        });
        let armed_s = classify_pending(&armed, Some(3600));
        assert_eq!(armed_s.state, "AWAITING_SUBMISSION");
        for (runtime, expected) in [
            ("EXISTING", "AWAITING_SUBMISSION"),
            ("EXECUTING", "PREPARING_IMAGE"),
            ("PREPARED", "PREPARING_IMAGE"),
        ] {
            let mut prep = armed.clone();
            prep["runtime"]["status"] = json!(runtime);
            assert_eq!(classify_pending(&prep, Some(3600)).state, expected);
        }
        assert_eq!(armed_s.note, "awaiting auto-submit");
    }
}
