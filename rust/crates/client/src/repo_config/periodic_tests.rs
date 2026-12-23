//! Periodic evaluation settings.
use super::*;

#[test]
fn periodic_plan_and_display_are_independent_of_the_metric_schema() {
    let (_, cfg) = parse_sections(
        r#"
[display."eval/*"]
kind = "detail"
visible = false
[display."eval/quick/recall"]
group = "quick"
goal = "maximize"
primary = true
[periodic_eval]
command = ["python", "eval.py", "task=a,b"]
every_steps = 2000
label = "quick"
max_jobs = 4
cpus = 4
memory_gb = 16
gpus = 1
walltime_seconds = 1200
"#,
        false,
    )
    .unwrap();
    let plan: ml_exp_core::periodic::Plan =
        serde_json::from_value(serde_json::Value::Object(cfg.periodic_eval)).unwrap();
    assert!(plan.validate());
    assert_eq!(plan.command[2], "task=a,b");
    assert_eq!(cfg.display["eval/*"].visible, Some(false));
    assert_eq!(cfg.display["eval/quick/recall"].primary, Some(true));
}
