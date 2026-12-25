use super::*;

#[test]
fn extracts_and_formats_reproducible_submission_spec() {
    let status_doc = json!({
        "project": "pc-rgdn-clean",
        "run_id": "recon-v2-m16",
        "attempt_id": "attempt-001",
        "scheduler": { "state": "RUNNING", "backend": "local-5090" }
    });
    let run_doc = json!({
        "project": "pc-rgdn-clean",
        "run_id": "recon-v2-m16",
        "manifest": {
            "metadata": {
                "created_at": "2026-12-11T02:00:00Z",
                "group": "recon-v2",
                "seed": 42,
                "code_source_id": "source.2ecf8df35ba8a",
                "image_id": "agent/rgdn@sha256:abc",
                "backend": { "executor": "local-5090" },
                "container": { "runtime_id": "runtime.123" },
                "resources": { "gpus": 1, "cpus": 8, "memory_gb": 32 },
                "command": ["python", "train.py", "model.m=16", "lr=3e-4"],
                "env": { "WANDB_MODE": "online", "SOURCE_DIR": "/internal" },
                "native_cloud": {
                    "walltime_seconds": 14400,
                    "torchrun": true,
                    "checkpoint_glob": "work/ckpt/step_*.pt",
                    "checkpoint_archive_mode": "off",
                    "shared_datasets": { "fineweb_500m": "/data/fw" }
                }
            }
        }
    });
    let spec = run_spec_structured(&status_doc, &run_doc);
    assert_eq!(spec["overrides"], json!(["model.m=16", "lr=3e-4"]));
    assert!(spec["env"].get("SOURCE_DIR").is_none());
    let text = format_run_spec(&spec);
    assert!(text.contains("source.2ecf8df35ba8a"), "{text}");
    assert!(text.contains("--checkpoint-archive off"), "{text}");
    assert!(text.contains("--shared-data fineweb_500m"), "{text}");
    assert!(
        text.contains("-- python train.py model.m=16 lr=3e-4"),
        "{text}"
    );
}

/// A Slurm Run keeps its options in other places of the same document.
#[test]
fn the_repeat_command_of_a_slurm_run_has_all_its_options() {
    let status = json!({"project":"demo","run_id":"r","run_state":"UNVERIFIED",
        "scheduler":{"state":"SUCCEEDED","backend":"wyd-h200"}});
    let run = json!({"manifest":{"metadata":{
        "backend":{"kind":"slurm","time":"01:30:00"},
        "resources":{"gpus":2,"cpus":16,"memory_gb":64},
        "execution":{"env":{"PYTHONPATH":"src"}},
        "native_creation":{"torchrun":true,"checkpoint_glob":"step_*","checkpoint_archive":"final"},
        "command":["train.py"]}}});
    let spec = run_spec_structured(&status, &run);
    assert_eq!(spec["state"], "UNVERIFIED");
    let command = spec["reproduce_command"].as_str().unwrap();
    for option in [
        "--time 90m",
        "--torchrun",
        "--checkpoint-glob 'step_*'",
        "--checkpoint-archive final",
        "--env PYTHONPATH=src",
    ] {
        assert!(command.contains(option), "{option}: {command}");
    }
}

#[test]
fn a_shown_command_is_exact_or_left_out() {
    let shown = |argument: &str| {
        let run = json!({"manifest":{"metadata":{"command":["bash","-c",argument],
            "env":{"NOTE":argument}}}});
        format_run_spec(&run_spec_structured(&json!({"run_id":"r"}), &run))
    };
    let lines = shown("cd src\n\tpython train.py");
    assert!(lines.contains("Reproduce:\n"), "{lines:?}");
    assert!(lines.contains("cd src\n\tpython train.py"), "{lines:?}");
    let hidden = shown("python train.py \u{1b}[8m--lr 9");
    assert!(!hidden.contains('\u{1b}'), "{hidden:?}");
    assert!(hidden.contains("Reproduce: not shown"), "{hidden:?}");
}
