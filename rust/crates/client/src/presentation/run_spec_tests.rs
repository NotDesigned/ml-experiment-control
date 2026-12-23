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
