use super::*;

#[test]
fn parses_toml_batch_spec_with_defaults_and_runs() {
    let toml = r#"
project = "rgdn"
executor = "pai-h200"
profile = "train"
gpus = 2
time = "4h"

[env]
WANDB_MODE = "online"

[[runs]]
name = "ablation-lr1"
args = ["--lr", "1e-4"]
env = { TAG = "lr1" }

[[runs]]
name = "ablation-lr3"
gpus = 4
executor = "wyd-h200"
fork_state = "base-run"
args = ["--lr", "3e-4"]

[runs.env]
TAG = "lr3"
"#;
    let spec = BatchSpec::parse(toml).unwrap();
    assert_eq!(spec.defaults.project.as_deref(), Some("rgdn"));
    assert_eq!(spec.defaults.gpus, Some(2));
    assert_eq!(
        spec.defaults.env.get("WANDB_MODE").map(String::as_str),
        Some("online")
    );
    assert_eq!(spec.runs.len(), 2);
    assert_eq!(spec.runs[0].name, "ablation-lr1");
    assert_eq!(spec.runs[0].args, vec!["--lr", "1e-4"]);
    assert_eq!(spec.runs[0].env.get("TAG").map(String::as_str), Some("lr1"));
    assert_eq!(spec.runs[1].name, "ablation-lr3");
    assert_eq!(spec.runs[1].gpus, Some(4));
    assert_eq!(spec.runs[1].fork_state.as_deref(), Some("base-run"));
    assert_eq!(spec.runs[1].env.get("TAG").map(String::as_str), Some("lr3"));
}

#[test]
fn one_evaluation_can_opt_out_without_changing_the_training_runs() {
    for raw in [
        r#"
[defaults]
checkpoint_glob = "steps/*.pt"
checkpoint_archive = "all"
[[runs]]
name = "eval"
no_checkpoints = true
[[runs]]
name = "train"
checkpoint_archive = "final"
"#,
        r#"{"defaults":{"checkpoint_glob":"steps/*.pt","checkpoint_archive":"all"},
"runs":[{"name":"eval","no_checkpoints":true},{"name":"train","checkpoint_archive":"final"}]}"#,
    ] {
        let batch = BatchSpec::parse(raw).unwrap();
        let cli = CheckpointSettings::default();
        let eval = batch.runs[0].checkpoints(&batch.defaults, &cli);
        let train = batch.runs[1].checkpoints(&batch.defaults, &cli);
        assert_eq!(
            eval,
            CheckpointSettings {
                disabled: Some(true),
                ..Default::default()
            }
        );
        assert_eq!(train.glob.as_deref(), Some("steps/*.pt"));
        assert_eq!(train.archive.as_deref(), Some("final"));
    }
}

#[test]
fn rejects_empty_or_duplicate_batch_specs() {
    assert!(BatchSpec::parse("project = \"demo\"").is_err());
    let dup = r#"
[[runs]]
name = "same-run"
[[runs]]
name = "same-run"
"#;
    assert!(BatchSpec::parse(dup).is_err());
}

#[test]
fn a_toml_batch_reads_every_setting_that_a_json_batch_does() {
    let toml = r#"
group = "sweep"
command = [
    "python",  # the interpreter
    "train.py",
]
[[runs]]
name = "one"
campaign = "other"
args = ["--lr",
    "1e-4"]
env = { TAG = "a",
    NOTE = "b" }
priority = 9
[[runs]]
name = "two"
"#;
    let json = r#"{"defaults":{"group":"sweep","command":["python","train.py"]},
"runs":[{"name":"one","campaign":"other","args":["--lr","1e-4"],
    "env":{"TAG":"a","NOTE":"b"},"priority":9},{"name":"two"}]}"#;
    assert_eq!(
        BatchSpec::parse(toml).unwrap(),
        BatchSpec::parse(json).unwrap()
    );
    let open = "command = [\"python\",\n[[runs]]\nname = \"one\"";
    assert!(BatchSpec::parse(open).is_err());
}

#[test]
fn a_priority_that_is_too_large_is_refused_in_both_formats() {
    for raw in [
        "priority = 260\n[[runs]]\nname = \"one\"",
        "[[runs]]\nname = \"one\"\npriority = 260",
        r#"{"runs":[{"name":"one","priority":260}]}"#,
    ] {
        assert!(BatchSpec::parse(raw).is_err(), "{raw}");
    }
}
