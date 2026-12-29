//! The download endpoint is intentionally the one GET that reads backend bytes.
//! It neither publishes metadata nor acknowledges a successful download.
use crate::{AppState, api, http_effect};
use axum::{
    body::{Body, Bytes},
    extract::{Path, RawQuery, State},
    http::{HeaderValue, header},
    response::IntoResponse,
};
use std::{
    io,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};
use tokio::sync::mpsc;
struct Receiver(mpsc::Receiver<io::Result<Bytes>>);
impl futures_core::Stream for Receiver {
    type Item = io::Result<Bytes>;
    fn poll_next(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.get_mut().0.poll_recv(context)
    }
}
pub(crate) async fn download(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String)>, axum::extract::rejection::PathRejection>,
    RawQuery(raw): RawQuery,
) -> http_effect::Reply {
    let Path((identity, sha256)) = path.map_err(|_| invalid())?;
    if ml_exp_core::operations::validate_action_id(&identity).is_err()
        || ml_exp_core::sources::validate_archive_digest(&sha256).is_err()
    {
        return Err(invalid());
    }
    api::no_parameters(raw.as_deref())?;
    let api = state.api.clone().ok_or_else(invalid)?;
    let service = api.slurm_only()?;
    let permit = state
        .gateway_slots
        .clone()
        .try_acquire_owned()
        .map_err(|_| crate::error::Error {
            status: 429,
            code: "DOWNLOAD_BUSY",
            detail: "download concurrency limit reached",
        })?;
    let task = tokio::task::spawn_blocking(move || {
        let metadata = service.artifacts(&identity)?;
        let bytes = metadata["state"]["bundle"]["archive"]["bytes"]
            .as_u64()
            .ok_or(super::Error::Authority)?;
        let download = service.artifact_download(&identity, &sha256)?;
        Ok::<_, super::Error>((download, bytes, permit))
    });
    let (download, bytes, permit) = wait_for_open(task, tokio::time::sleep).await?;
    let (sender, receiver) = mpsc::channel(2);
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _ = download.pump(sender);
    });
    let mut response = Body::from_stream(Receiver(receiver)).into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/x-tar"),
    );
    response
        .headers_mut()
        .insert(header::CONTENT_LENGTH, HeaderValue::from(bytes));
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Ok(response)
}
async fn wait_for_open<T, Timer: Future<Output = ()>>(
    task: impl Future<Output = Result<Result<T, super::Error>, tokio::task::JoinError>>,
    sleep: impl FnOnce(std::time::Duration) -> Timer,
) -> Result<T, crate::error::Error> {
    tokio::select! {
        biased;
        result = task => {
            if let Ok(opened) = result {
                return opened.map_err(Into::into);
            }
        }
        _ = sleep(super::super::artifact_stream::open_timeout()) => {}
    }
    Err(crate::error::Error {
        status: 503,
        code: "ARTIFACT_STREAM_UNAVAILABLE",
        detail: "backend stream could not be opened; no download acknowledgement was sent",
    })
}

fn invalid() -> crate::error::Error {
    crate::error::Error {
        status: 422,
        code: "INVALID_ARTIFACT_IDENTITY",
        detail: "invalid exact artifact download identity",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::slurm::{self, Budget, artifact_stream::Download};
    use ml_exp_core::{
        artifacts::{
            ArchiveReceipt,
            publication::{Bundle, CONTRACT, Command, State as Publication},
        },
        slurm::helper::{self, Reply, ReplyOutcome, Request},
    };
    use std::{
        cell::Cell,
        future::poll_fn,
        task::Waker,
        time::{Duration, Instant},
    };

    fn delayed_open(
        setup_seconds: u64,
        reply_seconds: u64,
    ) -> (u64, Result<(), crate::error::Error>) {
        let intent = slurm::tests::request().intent().clone();
        let scope = &intent.scope;
        let sha256 = "3".repeat(64);
        let state = Publication::new(Bundle {
            contract: CONTRACT.into(),
            intent_sha256: intent.digest().unwrap(),
            config_sha256: helper::sha256_bytes(b"synthetic configuration"),
            archive: ArchiveReceipt {
                project: scope.project.clone(),
                run_id: scope.run_id.clone(),
                attempt_id: scope.attempt_id.clone(),
                object_key: format!(
                    "{}/{}/{}/{sha256}.tar",
                    scope.project, scope.run_id, scope.attempt_id
                ),
                sha256: sha256.clone(),
                bytes: 1024,
                files: Vec::new(),
            },
            skipped: Default::default(),
        })
        .unwrap();
        let request =
            Request::artifacts(intent, "123".into(), Command::Download { sha256 }).unwrap();
        let seconds = Duration::from_secs;
        let budget = Budget {
            timeout: seconds(60),
            connect_timeout_seconds: 5,
            termination_grace: seconds(1),
            drain_grace: seconds(1),
        };
        let start = Instant::now();
        let now = Cell::new(Duration::ZERO);
        let sleep = |delay: Duration| {
            let clock = &now;
            poll_fn(move |_| {
                if clock.get() >= delay {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            })
        };
        let task = async {
            // Schedule the blocking exchange's completion on the same clock as the HTTP timer.
            let mut elapsed = Duration::ZERO;
            let opened = Download::handshake(budget, start, &request, &state, |frame, deadline| {
                let incoming = helper::decode_request(frame).unwrap();
                assert_eq!(incoming.artifact_command(), request.artifact_command());
                let arrival = start + seconds(reply_seconds);
                elapsed = arrival.min(deadline).duration_since(start);
                if arrival > deadline {
                    return Err(io::ErrorKind::TimedOut.into());
                }
                let reply = Reply::for_request(
                    &incoming,
                    ReplyOutcome::Artifacts {
                        publication: Box::new(state.clone()),
                    },
                )
                .unwrap();
                Ok(helper::encode_reply(&reply).unwrap())
            });
            sleep(seconds(setup_seconds) + elapsed).await;
            Ok(opened.map_err(super::super::Error::artifact_open))
        };
        let mut response = std::pin::pin!(wait_for_open(task, sleep));
        let mut context = Context::from_waker(Waker::noop());
        for tick in 0..=100 {
            now.set(seconds(tick));
            if let Poll::Ready(result) = response.as_mut().poll(&mut context) {
                return (tick, result);
            }
        }
        panic!("download did not resolve within the HTTP deadline");
    }

    #[test]
    fn archive_open_waits_for_helper_and_preserves_control_timeout() {
        let (tick, opened) = delayed_open(0, 40);
        opened.unwrap();
        assert_eq!(tick, 40);

        let (tick, late) = delayed_open(0, 61);
        let error = late.unwrap_err();
        assert_eq!(tick, 60);
        assert_eq!(
            (error.status, error.code),
            (503, "ARTIFACT_CONTROL_TIMEOUT")
        );

        let (tick, stalled) = delayed_open(60, 40);
        let error = stalled.unwrap_err();
        assert_eq!(tick, 95);
        assert_eq!(
            (error.status, error.code),
            (503, "ARTIFACT_STREAM_UNAVAILABLE")
        );
    }
}
