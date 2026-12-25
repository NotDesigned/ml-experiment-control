//! Stopping a diagnostic job that nobody waits for any more.
use super::*;

#[test]
fn a_waiting_exec_is_stopped_once_and_an_ended_one_is_left_alone() {
    for ended in [false, true] {
        let f = Fixture::new(Kind::Pai);
        let service = f.open();
        let flag = AtomicBool::new(false);
        f.provider.world().status_override = Some("Queuing".into());
        let request =
            json!({"executor":f.executor,"image":f.runtime.image,"command":["ls"],"gpus":1});
        let started = service
            .start_ephemeral_exec(serde_json::from_value(request).unwrap(), T_EXECUTE, &flag)
            .unwrap();
        let id = started["exec_id"].as_str().unwrap();
        let slot = f
            .settings
            .registry_root
            .join("cloud-submissions/slots")
            .join(format!("ephemeral-exec-{id}.json"));
        let saved: Value = serde_json::from_slice(&fs::read(slot).unwrap()).unwrap();
        f.provider
            .bind(&serde_json::from_value(saved["job"].clone()).unwrap());
        if ended {
            f.provider.world().status_override = Some("Succeeded".into());
        }
        let stops = || {
            let calls = f.provider.calls();
            calls.iter().filter(|call| *call == "StopJob").count()
        };
        let state = service.cancel_ephemeral_exec(id, &flag).unwrap()["state"].clone();
        assert_eq!(state, if ended { "SUCCEEDED" } else { "CANCELLED" });
        service.cancel_ephemeral_exec(id, &flag).unwrap();
        assert_eq!(stops(), usize::from(!ended));
        assert_eq!(f.provider.creates(), 1);
        assert_eq!(
            service
                .cancel_ephemeral_exec(&"0".repeat(32), &flag)
                .unwrap_err()
                .code,
            "EXEC_NOT_FOUND"
        );
    }
}
