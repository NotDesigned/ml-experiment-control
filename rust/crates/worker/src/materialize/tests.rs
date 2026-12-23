use super::*;
use std::{fs, os::unix::fs::PermissionsExt};
#[test]
fn conversion_reuses_exact_receipt_and_rejects_tampering_or_low_capacity() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("images");
    fs::create_dir(&root).unwrap();
    let binary = temp.path().join("apptainer");
    fs::write(
            &binary,
            b"#!/bin/sh\nif [ \"$2\" = --mksquashfs-args ]; then printf '%s' \"$3\" > mksq-argument; shift 2; fi\nif [ \"$2\" = --authfile ]; then printf '%s' \"$3\" > auth-argument; shift 2; fi\nprintf '%s' \"$APPTAINER_CACHEDIR\" > used-cachedir\nprintf 'native fake SIF' > \"$2\"\nprintf x >> calls\n",
        )
        .unwrap();
    fs::set_permissions(&binary, fs::Permissions::from_mode(0o700)).unwrap();
    let config = |min_free_bytes| Config {
        root: root.clone(),
        executor: "slurm-test".into(),
        apptainer: binary.clone(),
        registry_auth_file: None,
        tmpdir: None,
        cachedir: None,
        mksquashfs_args: None,
        timeout_seconds: 60,
        min_free_bytes,
    };
    let request = |operation: &str, digit: &str| Request {
        operation: operation.into(),
        executor: "slurm-test".into(),
        runtime: ml_exp_core::cloud::run::Runtime {
            runtime_id: format!("runtime.{}", digit.repeat(64)),
            source_id: format!("source.{}", "a".repeat(64)),
            image: format!("registry.example/code@sha256:{}", "b".repeat(64)),
            source_dir: "/code".into(),
            worker_path: "/bin/ml-exp-worker-rs".into(),
            worker_sha256: format!("sha256:{}", "c".repeat(64)),
            prebuilt: false,
            name: None,
            default: false,
        },
    };
    assert!(run(config(1), request("get", "1")).is_err());
    assert_eq!(fs::read_dir(&root).unwrap().count(), 1); // exclusive lock only
    let first = run(config(1), request("build", "1")).unwrap();
    assert_eq!(first["runtime"]["source_dir"], "/code");
    assert_eq!(run(config(1), request("get", "1")).unwrap(), first);
    assert_eq!(run(config(1), request("build", "1")).unwrap(), first);
    let directory = root.join(format!("runtime.{}", "1".repeat(64)));
    assert_eq!(fs::read(directory.join("calls")).unwrap(), b"x");
    let image = directory.join("image.sif");
    fs::set_permissions(&image, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(&image, b"corrupt").unwrap();
    assert!(run(config(1), request("get", "1")).is_err());
    assert!(run(config(1), request("build", "1")).is_err());
    assert_eq!(fs::read(&image).unwrap(), b"corrupt"); // no destructive repair
    let error = run(config(u64::MAX), request("build", "2")).unwrap_err();
    assert!(error.to_string().contains("BUILD_STORAGE_INSUFFICIENT"));
    assert!(
        !root
            .join(format!("runtime.{}/calls", "2".repeat(64)))
            .exists()
    );
    assert!(run(config(1), request("get", "2")).is_err());

    let auth = temp.path().join("private auth.json");
    fs::write(&auth, br#"{"auths":{}}"#).unwrap();
    fs::set_permissions(&auth, fs::Permissions::from_mode(0o600)).unwrap();
    let authenticated = Config {
        registry_auth_file: Some(auth.clone()),
        ..config(1)
    };
    run(authenticated, request("build", "3")).unwrap();
    assert_eq!(
        fs::read_to_string(root.join(format!("runtime.{}/auth-argument", "3".repeat(64)))).unwrap(),
        auth.to_str().unwrap()
    );

    fs::write(
        &binary,
        b"#!/bin/sh\nprintf 'denied password=private-canary' >&2\nexit 255\n",
    )
    .unwrap();
    let error = run(config(1), request("build", "4"))
        .unwrap_err()
        .to_string();
    assert!(error.contains("OCI_TO_SIF_FAILED"));
    assert!(error.contains("255") && error.contains("denied"));
    assert!(!error.contains("private-canary"));
    assert!(
        !root
            .join(format!("runtime.{}/receipt.json", "4".repeat(64)))
            .exists()
    );
    let get_missing = run(config(1), request("get", "4")).unwrap_err().to_string();
    assert!(
        get_missing.contains("OCI_TO_SIF_NOT_READY"),
        "{get_missing}"
    );

    // Verify optional `tmpdir` routes APPTAINER_TMPDIR off the image root and cleans up scratch.
    let scratch_base = temp.path().join("local-scratch");
    let cache_base = temp.path().join("oci-cache");
    fs::write(
            &binary,
            b"#!/bin/sh\nif [ \"$2\" = --mksquashfs-args ]; then printf '%s' \"$3\" > used-mksq; shift 2; fi\nprintf '%s' \"$APPTAINER_TMPDIR\" > used-tmpdir\nprintf '%s' \"$APPTAINER_CACHEDIR\" > used-cachedir\nprintf 'native fake SIF' > \"$2\"\n",
        )
        .unwrap();
    let with_tmpdir = Config {
        tmpdir: Some(scratch_base.clone()),
        cachedir: Some(cache_base.clone()),
        mksquashfs_args: Some("-comp zstd -Xcompression-level 3".into()),
        ..config(1)
    };
    run(with_tmpdir, request("build", "5")).unwrap();
    let used =
        fs::read_to_string(root.join(format!("runtime.{}/used-tmpdir", "5".repeat(64)))).unwrap();
    assert!(used.starts_with(scratch_base.to_str().unwrap()), "{used}");
    assert!(
        !std::path::Path::new(&used).exists(),
        "per-runtime scratch dir must be cleaned up after build"
    );
    assert_eq!(
        fs::read_to_string(root.join(format!("runtime.{}/used-cachedir", "5".repeat(64)))).unwrap(),
        cache_base.to_str().unwrap()
    );
    assert_eq!(
        fs::read_to_string(root.join(format!("runtime.{}/used-mksq", "5".repeat(64)))).unwrap(),
        "-comp zstd -Xcompression-level 3"
    );

    // Verify lock-free `logs` operation returns redacted Apptainer output & status.
    fs::write(
            &binary,
            b"#!/bin/sh\necho 'INFO: Copying blob sha256:abc'\necho 'INFO: Creating SIF file...' >&2\nprintf 'native fake SIF' > \"$2\"\n",
        )
        .unwrap();
    let before = run(config(1), request("logs", "6")).unwrap();
    assert_eq!(before["status"], "NOT_STARTED");
    assert_eq!(before["ready"], false);
    run(config(1), request("build", "6")).unwrap();
    let after = run(config(1), request("logs", "6")).unwrap();
    assert_eq!(after["status"], "READY");
    assert_eq!(after["ready"], true);
    let lines = after["lines"].as_array().unwrap();
    assert!(
        lines
            .iter()
            .any(|l| l.as_str().is_some_and(|s| s.contains("Copying blob"))),
        "{lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|l| l.as_str().is_some_and(|s| s.contains("Creating SIF file"))),
        "{lines:?}"
    );
}
