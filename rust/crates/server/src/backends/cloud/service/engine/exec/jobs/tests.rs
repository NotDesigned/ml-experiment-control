//! What becomes of a job that its sync no longer waits for.
use super::*;
use crate::backends::cloud::{adapter::Transport, service::engine::oss_import::tests::Fixture};
use std::sync::Mutex;

/// Holds the one job it was asked to create, and lets it run until somebody stops it.
#[derive(Default)]
struct Dlc {
    row: Mutex<Value>,
    stops: std::sync::atomic::AtomicUsize,
}
impl Transport for Dlc {
    fn request(
        &self,
        request: &ml_exp_core::cloud::Request,
        _: &AtomicBool,
    ) -> cloud::Result<Value> {
        let mut row = self.row.lock().unwrap();
        match request.action.as_str() {
            "CreateJob" => {
                *row = request.body.clone().unwrap();
                row["JobId"] = json!("dlc-1");
                row["Status"] = json!("Running");
            }
            "StopJob" => {
                row["Status"] = json!("Stopped");
                self.stops.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            _ => {}
        }
        Ok(row.clone())
    }
}

#[test]
fn an_upload_that_takes_too_long_is_stopped_and_a_download_is_left_to_end() {
    for (stage, stops) in [("up", 1), ("dl", 0)] {
        let fixture = Fixture::new();
        let dlc = Arc::new(Dlc::default());
        let service = fixture.open_with(dlc.clone());
        // The image of the last job on this executor.
        let image = format!("docker.io/library/python@sha256:{}", "1".repeat(64));
        let slot = json!({"execution":{"backend_id":"pai","job":{"image":image}}});
        write(&service.slots, &format!("{}.json", "a".repeat(64)), &slot).unwrap();
        let (job, _, said) = service
            .run_data_sync_job(
                "pai",
                &"0".repeat(32),
                stage,
                stage == "up",
                "print()",
                "{}",
                Duration::ZERO,
                &AtomicBool::new(false),
            )
            .unwrap();
        assert_eq!(job, "dlc-1");
        if stage == "dl" {
            let mounts = service.data_sync_mounts("pai").unwrap().unwrap();
            assert!(!mounts.is_empty());
            assert_eq!(json!(mounts), dlc.row.lock().unwrap()["DataSources"]);
        }
        assert_eq!(dlc.stops.load(std::sync::atomic::Ordering::SeqCst), stops);
        assert_eq!(said.contains("so it was stopped"), stage == "up", "{said}");
    }
}

#[test]
fn a_busy_journal_is_asked_again_until_the_limit() {
    let busy = || cloud::Error {
        code: "CLOUD_EFFECT_BUSY".into(),
        http_status: Some(503),
        uncertain: false,
    };
    let later = Instant::now() + Duration::from_secs(60);
    let mut left = 2;
    let answer = when_free(later, Duration::ZERO, || {
        if left == 0 {
            return Ok(7);
        }
        left -= 1;
        Err(busy())
    });
    assert_eq!(answer.unwrap(), 7);
    let mut asked = 0;
    let refused = when_free(later, Duration::ZERO, || {
        asked += 1;
        Err::<(), _>(cloud::Error::evidence())
    });
    assert!(refused.is_err());
    assert_eq!(asked, 1);
    assert!(when_free(Instant::now(), Duration::ZERO, || Err::<(), _>(busy())).is_err());
}
