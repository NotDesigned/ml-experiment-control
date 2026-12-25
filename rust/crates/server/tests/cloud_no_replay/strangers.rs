//! The routes that authenticate a job and not a user are open to the network.
use super::*;
use std::{
    io,
    pin::Pin,
    task::{Context, Poll},
};

/// A body that says whether anybody has started to read it.
struct Watched(Arc<AtomicBool>, Option<Vec<u8>>);
impl futures_core::Stream for Watched {
    type Item = io::Result<Vec<u8>>;
    fn poll_next(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.store(true, Ordering::SeqCst);
        Poll::Ready(self.1.take().map(Ok))
    }
}
/// The answer, and whether the body was read for it.
async fn send(app: &axum::Router, path: &str, token: &str) -> (u16, bool) {
    use tower::ServiceExt;
    let read = Arc::new(AtomicBool::new(false));
    let body = Watched(read.clone(), Some(b"{}".to_vec()));
    let request = axum::http::Request::builder()
        .method("POST")
        .uri(path)
        .header("authorization", format!("Bearer {token}"))
        .body(axum::body::Body::from_stream(body))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    (response.status().as_u16(), read.load(Ordering::SeqCst))
}

#[tokio::test]
async fn a_body_is_read_only_for_the_holder_of_its_token() {
    let f = Fixture::new(Kind::Pai);
    let service = Arc::new(f.open());
    let (action, execution) = f.ready(&service, "train");
    f.execute(&service, &action).unwrap();
    f.ready(&service, "other");
    let app = routing_app(&f, routing_api(&f, None, Some(service)));
    let token = execution.package().unwrap().channel.token;
    let own = "/api/worker-exchange/demo/train/attempt-001";
    let tails = [
        "",
        "/artifacts",
        "/checkpoints",
        "/startup-failure",
        "/maintenance",
        "/datasets/asset/0",
    ];
    let exec = "/api/worker-exchange/demo/exec-0123456789abcdef0123456789abcdef/attempt-001";
    let dataset = "/api/dataset-exchange/demo/pai-h200/asset";
    let strange = tails
        .iter()
        .map(|tail| format!("/api/worker-exchange/demo/other/attempt-001{tail}"))
        .chain([
            format!("{exec}/exec-output"),
            format!("{dataset}/ready"),
            format!("{dataset}/0"),
            format!("{dataset}/oss-receive"),
        ]);
    for path in strange {
        assert_eq!(send(&app, &path, &token).await, (401, false), "{path}");
    }
    for tail in tails {
        let path = format!("{own}{tail}");
        assert_eq!(send(&app, &path, "wrong").await, (401, false), "{path}");
        let (status, read) = send(&app, &path, &token).await;
        assert!(read && status != 401, "{path} {status}");
    }
}
