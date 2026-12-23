//! Damaged frames and the dispatch model.
use super::*;

#[test]
fn missing_corrupt_or_unsafe_private_frame_cannot_be_repaired_after_claim() {
    for mutation in ["missing", "corrupt", "readable", "symlink"] {
        let (root, ssh, store, prepare, plan) = fixture("ledger-lost-submit");
        let action = plan["action_id"].as_str().unwrap();
        let confirmation = format!("EXECUTE {action}");
        let runner = Runner {
            actions: &store,
            ssh: &ssh,
        };
        runner
            .execute(
                &prepare,
                command(action, &confirmation, &files(&prepare)),
                &|| Ok(()),
                &AtomicBool::new(false),
            )
            .unwrap();
        let frame = store
            .directory(action)
            .unwrap()
            .join("native-slurm-request.frame");
        let saved = fs::read(&frame).unwrap();
        assert_eq!(
            fs::metadata(&frame).unwrap().permissions().mode() & 0o777,
            0o600
        );
        match mutation {
            "missing" => fs::remove_file(&frame).unwrap(),
            "corrupt" => fs::write(&frame, b"invalid frame").unwrap(),
            "readable" => fs::set_permissions(&frame, fs::Permissions::from_mode(0o644)).unwrap(),
            "symlink" => {
                let foreign = root.path().join("other-frame");
                fs::write(&foreign, &saved).unwrap();
                fs::remove_file(&frame).unwrap();
                std::os::unix::fs::symlink(foreign, &frame).unwrap();
            }
            _ => unreachable!(),
        }
        let before = calls(root.path());
        assert!(
            runner
                .reconcile(action, &|| Ok(()), &AtomicBool::new(false))
                .is_err()
        );
        assert!(store.bind_slurm_request(action, &prepare).is_err());
        assert_eq!(calls(root.path()), before);
        assert_eq!(
            store.observe(action).unwrap()["execution"]["status"],
            "RECONCILE_REQUIRED"
        );
        assert_eq!(
            fs::read_to_string(root.path().join("sbatch-calls")).unwrap(),
            "call\n"
        );
    }
}

#[test]
fn model_dispatch_replays() {
    let graph = crate::model::graph("Dispatch");
    // The helper combines claim, send and the first reply in one execute call.
    for start in graph.iter().filter(|case| case.allows("Acquire")) {
        let sent = start.step(&graph, "Acquire").step(&graph, "Send");
        for reply in sent.next.keys() {
            let target = sent.step(&graph, reply);
            let mode = match reply.as_str() {
                "Confirmed" => "ledger",
                "LostReply" => "ledger-lost-submit",
                other => panic!("unmapped scheduler reply {other}"),
            };
            let (root, ssh, store, prepare, plan) = fixture(mode);
            let action = plan["action_id"].as_str().unwrap();
            let confirmation = format!("EXECUTE {action}");
            let files = files(&prepare);
            let cancelled = AtomicBool::new(false);
            if start.state["phase"] == "Delayed" {
                let unavailable = Runner {
                    actions: &store,
                    ssh: &ssh,
                }
                .execute(
                    &prepare,
                    command(action, &confirmation, &files),
                    &|| Err(super::super::super::action::Error::Guard),
                    &cancelled,
                );
                assert!(unavailable.is_err());
                let delayed = start.step(&graph, "Busy");
                let status = &store.observe(action).unwrap()["execution"]["status"];
                assert_eq!(delayed.allows("Acquire"), status == "PREPARED");
                assert!(!root.path().join("sbatch-calls").exists());
            }
            let run = |store: &Store| {
                Runner {
                    actions: store,
                    ssh: &ssh,
                }
                .execute(
                    &prepare,
                    command(action, &confirmation, &files),
                    &|| Ok(()),
                    &cancelled,
                )
            };
            let calls = || {
                fs::read_to_string(root.path().join("sbatch-calls"))
                    .unwrap()
                    .lines()
                    .count()
            };
            let result = run(&store).unwrap();
            assert_eq!(
                target.state["job"],
                result["execution"]["status"] == "VERIFIED",
                "{target:?}"
            );
            assert_eq!(target.state["sends"], calls(), "{target:?}");
            assert_eq!(result["execution"]["safe_to_retry"], target.allows("Send"));
            drop(store);
            let reopened = Store::open_existing(root.path().join("actions")).unwrap();
            let duplicate = run(&reopened);
            if target.allows("WaitEvidence") {
                assert!(duplicate.is_err());
                let uncertain = target.step(&graph, "WaitEvidence");
                assert_eq!(uncertain.state["sends"], calls());
                fs::write(root.path().join("mode"), "ledger").unwrap();
                let done = Runner {
                    actions: &reopened,
                    ssh: &ssh,
                }
                .reconcile(action, &|| Ok(()), &cancelled)
                .unwrap();
                let bound = uncertain.step(&graph, "Confirmed");
                assert_eq!(
                    bound.state["job"],
                    done["execution"]["status"] == "VERIFIED"
                );
                assert_eq!(
                    done["execution"]["result"]["submission"]["backend_job_id"],
                    "24827"
                );
                assert_eq!(bound.state["sends"], calls());
            } else {
                assert_eq!(duplicate.unwrap()["execution"], result["execution"]);
                assert_eq!(target.step(&graph, "End").state["sends"], calls());
            }
        }
    }
}
