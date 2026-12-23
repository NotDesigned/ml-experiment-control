//! Submit prepared experiments that were armed.
use super::*;

/// Advance armed preparations whose images finished building/converting and
/// execute their prepared Submission once through the idempotent `runs::apply`
/// path (never bypassing the sealed cloud outbox or Slurm ledger).
pub(crate) fn drive_auto_submit_once(api: &crate::api::Api) {
    let Some(cloud) = api.cloud() else {
        return;
    };
    let pending = cloud.pending_auto_submit_preparations();
    if pending.is_empty() {
        return;
    }
    for (project, prep_id, existing_sub) in pending {
        let Ok((now, transition)) = crate::projects::transition_context() else {
            return;
        };
        let Ok(ts) =
            time::OffsetDateTime::parse(&now, &time::format_description::well_known::Rfc3339)
        else {
            return;
        };
        let Ok(expires) = (ts + time::Duration::minutes(30))
            .format(&time::format_description::well_known::Rfc3339)
        else {
            return;
        };
        let context = runs::Context {
            now: &now,
            expires: &expires,
            transition_id: &transition,
        };
        let mut submission_id = existing_sub;
        if submission_id.is_none() {
            let Ok(guard) = Transition::claim(api, &prep_id) else {
                continue;
            };
            let Ok(view) = cloud.experiment_status(&project, &prep_id) else {
                continue;
            };
            // The scan can predate a cancellation or a foreground handoff.
            if view["abandoned"] == true
                || view["auto_submitted"] == true
                || !view["submission"].is_null()
            {
                continue;
            }
            // If the Run was already materialized (e.g. via a baremetal/external path or
            // prior attempt), stop retrying this preparation slot so it never loops forever.
            if view["run_id"]
                .as_str()
                .is_some_and(|run_id| api.run_exists(&project, run_id))
            {
                let _ = cloud.mark_auto_submitted(&project, &prep_id);
                continue;
            }
            let classified = ml_exp_core::preparation::classify_pending(&view, None);
            if classified.state == "FAILED" {
                let _ = cloud.abandon_preparation(&project, &prep_id, &classified.note);
                continue;
            }
            let runtime = &view["runtime"];
            let rt_status = runtime["status"].as_str().unwrap_or("");
            let rt_id = runtime["runtime_id"].as_str().unwrap_or("");
            if rt_status == "RECONCILE_REQUIRED" {
                if !runtime["build_error"].is_null() {
                    // Build/conversion failed terminally; abandon so shared runtime rebuilds never resurrect it.
                    let reason = runtime["build_error"]["stderr"]
                        .as_str()
                        .or_else(|| runtime["build_error"]["code"].as_str())
                        .unwrap_or("image build/conversion failed");
                    let _ = cloud.abandon_preparation(&project, &prep_id, reason);
                    continue;
                }
                if !rt_id.is_empty() {
                    let _ = cloud.reconcile_runtime(&project, rt_id);
                }
                continue;
            }
            if rt_status == "EXECUTING" {
                // If an OCI->SIF conversion is running on a Slurm gateway across an API
                // restart (not in local active_builds), reconcile checks the gateway receipt.
                if runtime["phase"] == "OCI_TO_SIF" && !rt_id.is_empty() {
                    let _ = cloud.reconcile_runtime(&project, rt_id);
                }
                continue;
            }
            if !matches!(rt_status, "READY" | "EXISTING") {
                continue;
            }
            let Ok(advanced) = guard.advance(&project, context) else {
                continue;
            };
            submission_id = advanced["submission"]["submission_id"]
                .as_str()
                .map(str::to_owned);
        }
        let Some(sub_id) = submission_id else {
            continue;
        };
        let now_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let Ok(sub_view) = api.submission(&sub_id, now_unix) else {
            continue;
        };
        match sub_view["status"].as_str() {
            Some("PREPARED") => {
                if sub_view["next_action"] == "REPREPARE" {
                    // Gate expired or preparation became blocked; stop retrying forever.
                    let _ = cloud.mark_auto_submitted(&project, &prep_id);
                    continue;
                }
                let Ok(owner) = api.action_owner(&sub_id) else {
                    continue;
                };
                let op = runs::Operation::Execute {
                    confirmation: format!("EXECUTE {sub_id}"),
                    reason: "auto-submitted by server when image became READY".into(),
                };
                match runs::apply(owner, &sub_id, op, context) {
                    Ok(_) => {
                        let _ = cloud.mark_auto_submitted(&project, &prep_id);
                    }
                    Err(err) if (400..500).contains(&err.status) => {
                        // Permanent refusal (e.g. 409 SLURM_DELIVERY_REFUSED / expired gate /
                        // conflict): never loop forever holding backend locks every 10s.
                        eprintln!(
                            "auto-submit stopped for {project}/{prep_id} ({sub_id}): HTTP {} {}",
                            err.status, err.code
                        );
                        let _ = cloud.mark_auto_submitted(&project, &prep_id);
                    }
                    Err(_) => {
                        // Transient 5xx (e.g. 503 SUBMISSION_BUSY / gateway timeout): retry later.
                    }
                }
            }
            Some("EXECUTING") => {
                // In flight on another request; wait for it to settle.
            }
            Some(_) => {
                // Already VERIFIED / BLOCKED / settled.
                let _ = cloud.mark_auto_submitted(&project, &prep_id);
            }
            None => {}
        }
    }
}

pub fn start_auto_submit_worker(
    api: Arc<crate::api::Api>,
) -> std::io::Result<crate::background::Worker> {
    crate::background::Worker::spawn("native-auto-submit", move |stop| {
        while !stop.requested() {
            drive_auto_submit_once(&api);
            for _ in 0..10 {
                if !stop.pause() {
                    return;
                }
            }
        }
    })
}

#[test]
fn only_deterministic_admission_refusals_stop_a_preparation() {
    for status in [404, 409, 429, 500, 503, 504] {
        assert!(!permanent_refusal(&Error {
            status,
            code: "RUN_CREATION_BUSY",
            detail: ""
        }));
    }
    assert!(permanent_refusal(&Error {
        status: 422,
        code: "RUN_CREATION_REJECTED",
        detail: "unsupported checkpoint"
    }));
}

#[test]
fn model_dispatch_admission() {
    use ml_exp_core::preparation::classify_pending;

    let graph = crate::model::graph("Dispatch");
    for case in &graph {
        let s = &case.state;
        if s["claim"] == true {
            continue;
        }
        let runtime = if s["ready"] == true {
            "READY"
        } else {
            "EXECUTING"
        };
        let prep = json!({"auto_submit":s["armed"],"abandoned":s["invalid"],
                          "runtime":{"status":runtime}});
        let expected = match s["phase"].as_str().unwrap() {
            "Preparing" => "PREPARING_IMAGE",
            "Awaiting" | "Delayed" => "AWAITING_SUBMISSION",
            "Rejected" => "FAILED",
            other => panic!("unmapped preparation {other}"),
        };
        assert_eq!(classify_pending(&prep, None).state, expected, "{case:?}");
        for (action, status, code) in [
            ("PreflightReject", 422, "RUN_CREATION_REJECTED"),
            ("BadSource", 422, "RUN_CREATION_REJECTED"),
            ("Busy", 503, "RUN_CREATION_BUSY"),
        ] {
            if case.allows(action) {
                let target = case.step(&graph, action);
                let stop = permanent_refusal(&Error {
                    status,
                    code,
                    detail: "",
                });
                assert_eq!(target.state["invalid"], stop, "{case:?} {action}");
                assert_eq!(target.state["armed"], !stop, "{case:?} {action}");
            }
        }
    }
}
