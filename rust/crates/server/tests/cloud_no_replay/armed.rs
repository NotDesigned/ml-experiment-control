//! Preparations that the server submits by itself, one pass at a time.
use super::*;
use ml_exp_core::preparation::{Request as Preparation, classify_pending};
use ml_exp_server::{AutoSubmit, backends::cloud::service::ExternalExecutors};
use std::time::{Instant, SystemTime};

const HOUR: Duration = Duration::from_secs(3600);

pub(super) fn now() -> String {
    time::OffsetDateTime::now_utc()
        .format(&time::format_description::well_known::Rfc3339)
        .unwrap()
}

/// A preparation of a PAI Run without data on the fixture's existing image.
fn on_pai(c: &CopyFixture, request_id: &str, run: &str) -> Preparation {
    let mut request = dataset_setup(c);
    request.request_id = request_id.into();
    request.run.insert("run_id".into(), json!(run));
    request.run.remove("data");
    request
}

pub(super) fn armed(
    service: &Arc<Service>,
    request: Preparation,
    external: Option<&ExternalExecutors>,
) -> String {
    let view = service
        .experiment_prepare("demo", request, external)
        .unwrap();
    let id = view["preparation_id"].as_str().unwrap().to_owned();
    let view = service
        .arm_auto_submit("demo", &id, &format!("AUTO_SUBMIT {id}"))
        .unwrap();
    assert_eq!(view["auto_submit"], true);
    id
}

pub(super) fn show(service: &Service, id: &str) -> Value {
    service.experiment_status("demo", id).unwrap()
}

fn slot(f: &Fixture, id: &str) -> std::path::PathBuf {
    f.settings
        .registry_root
        .join("cloud-submissions/slots")
        .join(format!("{id}.setup.json"))
}

/// Make this preparation as old as `age`.
fn age(f: &Fixture, id: &str, age: Duration) {
    fs::File::options()
        .write(true)
        .open(slot(f, id))
        .unwrap()
        .set_modified(SystemTime::now() - age)
        .unwrap();
}

pub(super) fn eventually(what: &str, done: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(15);
    while !done() {
        assert!(Instant::now() < deadline, "{what} did not happen");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The same request is refused from now on, so the whole reason must say what works.
fn given_up(view: &Value, reason: &str) {
    assert_eq!(view["status"], "ABANDONED", "{view}");
    assert!(view["submission"].is_null());
    let saved = view["abandoned_reason"].as_str().unwrap_or_default();
    assert!(saved.contains(reason), "{saved}");
    assert!(saved.contains("new Run name"), "{saved}");
}

#[test]
fn a_stop_between_the_run_and_its_submission_is_finished_by_the_next_pass() {
    let c = CopyFixture::new(Kind::Pai, 3);
    let service = c.open();
    let request = on_pai(&c, REQUEST_A, "interrupted");
    let run = request
        .resolve("demo", &format!("sha256:{}", "0".repeat(64)))
        .unwrap();
    let id = armed(&service, request, None);
    service.create_run("demo", run, &now()).unwrap();
    let api = routing_api(&c.f, None, Some(service.clone()));
    let mut worker = AutoSubmit::default();
    worker.pass(&api);
    let view = show(&service, &id);
    assert_eq!(view["status"], "READY", "{view}");
    assert_eq!(view["auto_submitted"], true);
    assert_eq!(c.provider.creates(), 1);
    worker.pass(&api);
    assert_eq!(c.provider.creates(), 1);
}

#[test]
fn a_succeeded_pai_run_rejects_a_new_preparation_but_keeps_its_receipt() {
    let c = CopyFixture::new(Kind::Pai, 3);
    let service = c.open();
    let original = on_pai(&c, REQUEST_A, "finished");
    let id = armed(&service, original.clone(), None);
    AutoSubmit::default().pass(&routing_api(&c.f, None, Some(service.clone())));
    let receipt = show(&service, &id);
    let action = receipt["submission"]["submission_id"].as_str().unwrap();
    // A second preparation can already be waiting when the first job ends.
    let waiting = armed(&service, on_pai(&c, REQUEST_C, "finished"), None);
    c.provider.set_state("SUCCEEDED");
    let current = service
        .refresh(action, &now(), &AtomicBool::new(false))
        .unwrap();
    assert_eq!(
        current["cloud_observation"]["observation"]["state"],
        "SUCCEEDED"
    );

    // Approval belongs to the preparation, outside the frozen Run configuration.
    let mut changed = original.clone();
    changed.request_id = REQUEST_B.into();
    changed.approval.max_gpu_hours = 2.0;
    let other = changed.id("demo").unwrap();
    let error = service
        .experiment_prepare("demo", changed, None)
        .unwrap_err();
    assert_eq!(error.http_status, Some(409));
    assert_eq!(error.code, "RUN_ALREADY_EXISTS");
    assert!(!error.uncertain);
    assert_eq!(
        service
            .experiment_status("demo", &other)
            .unwrap_err()
            .http_status,
        Some(404)
    );
    AutoSubmit::default().pass(&routing_api(&c.f, None, Some(service.clone())));
    given_up(&show(&service, &waiting), "RUN_ALREADY_EXISTS");
    assert_eq!(
        service.experiment_prepare("demo", original, None).unwrap(),
        receipt
    );
    assert_eq!(c.provider.creates(), 1);
}

#[test]
fn a_run_name_taken_by_another_request_ends_the_preparation_with_that_reason() {
    let c = CopyFixture::new(Kind::Pai, 3);
    let service = c.open();
    let request = on_pai(&c, REQUEST_A, "taken");
    let mut other = request.clone();
    other.run.insert("seed".into(), json!(43));
    let id = armed(&service, request, None);
    let other = other
        .resolve("demo", &format!("sha256:{}", "0".repeat(64)))
        .unwrap();
    service.create_run("demo", other, &now()).unwrap();
    AutoSubmit::default().pass(&routing_api(&c.f, None, Some(service.clone())));
    given_up(&show(&service, &id), "RUN_ALREADY_EXISTS");
    assert_eq!(c.provider.creates(), 0);
}

#[tokio::test]
async fn a_run_left_without_a_submission_can_still_be_cancelled() {
    let c = CopyFixture::new(Kind::Pai, 3);
    let service = c.open();
    let request = on_pai(&c, REQUEST_A, "unwanted");
    let run = request
        .resolve("demo", &format!("sha256:{}", "0".repeat(64)))
        .unwrap();
    let id = armed(&service, request, None);
    service.create_run("demo", run, &now()).unwrap();
    let api = routing_api(&c.f, None, Some(service.clone()));
    let app = routing_app(&c.f, api.clone());
    let (status, found) = routed(&app, "GET", "/api/runs/demo/unwanted/preparation", "").await;
    assert_eq!((status, &found["preparation_id"]), (200, &json!(id)));
    let body = json!({"confirmation":format!("CANCEL {id}"),"run_id":"unwanted"}).to_string();
    let (status, cancelled) =
        routed(&app, "POST", &format!("{PREPARATIONS}/{id}/cancel"), &body).await;
    assert_eq!(status, 200, "{cancelled}");
    AutoSubmit::default().pass(&api);
    assert_eq!(show(&service, &id)["cancelled"], true);
    assert_eq!(c.provider.creates(), 0);
}

#[test]
fn a_preparation_older_than_a_day_never_submits() {
    let c = CopyFixture::new(Kind::Pai, 3);
    let service = c.open();
    let id = armed(&service, on_pai(&c, REQUEST_A, "forgotten"), None);
    age(&c.f, &id, 25 * HOUR);
    let api = routing_api(&c.f, None, Some(service.clone()));
    let mut worker = AutoSubmit::default();
    for _ in 0..2 {
        worker.pass(&api);
        given_up(&show(&service, &id), "not submitted within 24 hours");
    }
    assert_eq!(c.provider.creates(), 0);
    assert!(!c.f.run_directory("forgotten").exists());
}

#[test]
fn repeated_attempts_do_not_renew_the_age_and_the_last_answer_is_kept() {
    let c = CopyFixture::new(Kind::Pai, 3);
    let service = c.open();
    let id = armed(&service, on_pai(&c, REQUEST_A, "refused"), None);
    let api = routing_api(&c.f, None, Some(service.clone()));
    let mut worker = AutoSubmit::default();
    // No Run can be made while the Project cannot be read.
    let [project, away] = ["project.json", "away.json"].map(|name| c.f.temp.path().join(name));
    fs::rename(&project, &away).unwrap();
    worker.pass(&api);
    age(&c.f, &id, 23 * HOUR);
    let changed = || fs::metadata(slot(&c.f, &id)).unwrap().modified().unwrap();
    let before = changed();
    worker.pass(&api);
    assert_eq!(changed(), before);
    assert_eq!(show(&service, &id)["abandoned"], false);
    // It would succeed now, but nobody expects this job any more.
    fs::rename(&away, &project).unwrap();
    age(&c.f, &id, 24 * HOUR);
    worker.pass(&api);
    given_up(&show(&service, &id), "the last answer was ");
    assert_eq!(c.provider.creates(), 0);
}

#[test]
fn a_failed_dataset_copy_is_replaced_twice_and_then_ends_the_preparation() {
    let c = CopyFixture::new(Kind::Pai, 3);
    let service = c.open();
    let id = armed(&service, dataset_setup(&c), None);
    let api = routing_api(&c.f, None, Some(service.clone()));
    let mut worker = AutoSubmit::default();
    for copies in 1..=3 {
        worker.pass(&api);
        assert_eq!(c.provider.creates(), copies);
        c.provider.set_state("FAILED");
        // This one only learns that the copy failed.
        worker.pass(&api);
        assert_eq!(c.provider.creates(), copies);
        assert_eq!(show(&service, &id)["abandoned"], false);
    }
    worker.pass(&api);
    given_up(&show(&service, &id), "DATA_COPY_FAILED");
    assert_eq!(c.provider.creates(), 3);
    assert!(!c.f.run_directory("large-input").exists());
    // What the reason advises starts a new copy.
    let mut again = dataset_setup(&c);
    again.request_id = REQUEST_B.into();
    again.run.insert("run_id".into(), json!("second-input"));
    armed(&service, again, None);
    worker.pass(&api);
    assert_eq!(c.provider.creates(), 4);
}

#[test]
fn a_dead_preparation_does_not_hide_a_later_one_of_its_run() {
    let c = CopyFixture::new(Kind::Pai, 3);
    let service = c.open();
    let found = || service.experiment_for_run("demo", "again");
    let first = armed(&service, on_pai(&c, REQUEST_A, "again"), None);
    service
        .abandon_preparation("demo", &first, "image build failed")
        .unwrap();
    assert_eq!(found().unwrap().unwrap()["preparation_id"], json!(first));
    let second = armed(&service, on_pai(&c, REQUEST_B, "again"), None);
    assert_eq!(found().unwrap().unwrap()["preparation_id"], json!(second));
    let third = armed(&service, on_pai(&c, REQUEST_C, "again"), None);
    assert_eq!(found().unwrap_err().code, "PREPARATION_ID_REQUIRED");
    for id in [&second, &third] {
        service.abandon_preparation("demo", id, "stopped").unwrap();
    }
    age(&c.f, &first, 2 * HOUR);
    age(&c.f, &third, HOUR);
    assert_eq!(found().unwrap().unwrap()["preparation_id"], json!(second));
}

#[tokio::test]
async fn a_run_that_awaits_its_submission_is_among_the_active_ones() {
    let c = CopyFixture::new(Kind::Pai, 3);
    let service = c.open();
    armed(&service, on_pai(&c, REQUEST_A, "waiting"), None);
    let app = routing_app(&c.f, routing_api(&c.f, None, Some(service)));
    let (status, active) = routed(&app, "GET", "/api/active-runs", "").await;
    assert_eq!(status, 200, "{active}");
    assert_eq!(active["runs"][0]["run_id"], "waiting", "{active}");
    assert_eq!(active["runs"][0]["state"], "AWAITING_SUBMISSION");
}

/// An image builder on a real socket. It records each operation, never answers a build
/// while `silent`, and has published every image once `published`.
#[derive(Default)]
struct Builder {
    operations: Mutex<Vec<String>>,
    silent: AtomicBool,
    published: AtomicBool,
}

impl Builder {
    fn listen(self: &Arc<Self>, socket: &Path) {
        use std::io::{BufRead, Read, Write};
        let listener = std::os::unix::net::UnixListener::bind(socket).unwrap();
        let builder = self.clone();
        std::thread::spawn(move || {
            let mut unanswered = Vec::new();
            for stream in listener.incoming() {
                let mut reader = std::io::BufReader::new(stream.unwrap());
                let mut length = 0;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(value) = line.strip_prefix("Content-Length: ") {
                        length = value.trim().parse::<usize>().unwrap();
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                let request: Value = serde_json::from_slice(&body).unwrap();
                let operation = request["operation"].as_str().unwrap().to_owned();
                builder.operations.lock().unwrap().push(operation.clone());
                if operation == "native-build" && builder.silent.load(Ordering::SeqCst) {
                    unanswered.push(reader);
                    continue;
                }
                let (status, reply) = if builder.published.load(Ordering::SeqCst) {
                    let built = json!({"project":request["project"],"runtime_id":request["runtime_id"],
                        "source_id":request["source_id"],"recipe":ml_exp_core::cloud::build::CONTRACT,
                        "runtime":{"runtime_id":request["runtime_id"],"source_id":request["source_id"],
                            "image":request["base_image"],"source_dir":"/workspace","worker_path":"/worker",
                            "worker_sha256":request["worker_sha256"]}});
                    ("200 OK", built)
                } else {
                    ("409 Conflict", json!({"code":"BUILD_RECEIPT_MISSING"}))
                };
                let reply = reply.to_string();
                write!(
                    reader.get_mut(),
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\n\r\n{reply}",
                    reply.len()
                )
                .unwrap();
            }
        });
    }
    fn count(&self, operation: &str) -> usize {
        let operations = self.operations.lock().unwrap();
        operations.iter().filter(|seen| *seen == operation).count()
    }
}

/// The fixture with an image builder, and a Run that needs an image from it.
fn with_builds(request_id: &str, run: &str) -> (CopyFixture, std::path::PathBuf, Preparation) {
    let mut c = CopyFixture::new(Kind::Pai, 3);
    let socket = c.f.temp.path().join("builder.sock");
    let mut config: Value = serde_json::from_slice(&c.config).unwrap();
    config["builds"] = json!({"socket":socket,"peer_uid":ml_exp_io::directory::effective_uid(),
        "worker_sha256":c.f.runtime.worker_sha256});
    c.config = serde_json::to_vec(&config).unwrap();
    let request = built_run(&c, request_id, run);
    (c, socket, request)
}

fn built_run(c: &CopyFixture, request_id: &str, run: &str) -> Preparation {
    let mut request = serde_json::to_value(on_pai(c, request_id, run)).unwrap();
    request["run"].as_object_mut().unwrap().remove("runtime_id");
    request["runtime"] = json!({"source_id":c.f.runtime.source_id,"executor":c.f.executor,
        "base_image":c.f.runtime.image,"dockerfile":"Dockerfile"});
    preparation_request(request)
}

#[test]
fn a_restart_during_a_build_keeps_the_preparation_until_the_build_is_known() {
    for finishes in [true, false] {
        let (c, socket, request) = with_builds(REQUEST_A, "restarted");
        let builder = Arc::new(Builder::default());
        builder.silent.store(true, Ordering::SeqCst);
        builder.listen(&socket);
        let before = c.open();
        let id = armed(&before, request, None);
        before
            .experiment_continue(
                "demo",
                &id,
                &format!("PREPARE {id}"),
                None,
                open_gate(&c.f.transition()),
            )
            .unwrap();
        eventually("the build", || builder.count("native-build") == 1);

        let service = c.open();
        let api = routing_api(&c.f, None, Some(service.clone()));
        let mut worker = AutoSubmit::default();
        for _ in 0..3 {
            worker.pass(&api);
            let view = show(&service, &id);
            assert_eq!(view["abandoned"], false, "{view}");
            assert_eq!(classify_pending(&view, None).state, "PREPARING_IMAGE");
        }
        assert_eq!(
            show(&service, &id)["runtime"]["build_error"]["code"],
            "BUILD_RECEIPT_MISSING"
        );
        if finishes {
            builder.published.store(true, Ordering::SeqCst);
            worker.pass(&api);
            worker.pass(&api);
            assert_eq!(show(&service, &id)["auto_submitted"], true);
        } else {
            age(&c.f, &id, 4 * HOUR);
            worker.pass(&api);
            given_up(&show(&service, &id), "its outcome is unknown");
        }
        assert_eq!(c.provider.creates(), usize::from(finishes));
        assert_eq!(builder.count("native-build"), 1);
    }
}

#[test]
fn a_build_that_was_never_sent_is_started_by_the_server() {
    let (c, socket, request) = with_builds(REQUEST_A, "detached");
    let service = c.open();
    let id = armed(&service, request, None);
    let api = routing_api(&c.f, None, Some(service.clone()));
    let mut worker = AutoSubmit::default();
    let minute = Duration::from_secs(60);
    let status = || show(&service, &id)["runtime"]["status"].clone();
    // The client that armed it has a moment to start the build itself.
    worker.pass(&api);
    assert_eq!(show(&service, &id)["runtime"]["build_error"], Value::Null);
    // No builder listens yet.
    age(&c.f, &id, minute);
    worker.pass(&api);
    eventually("the refused build", || {
        show(&service, &id)["runtime"]["build_error"]["code"] == "NATIVE_BUILD_NOT_DISPATCHED"
            && status() == "PREPARED"
    });
    // The same image, for a Run that has waited for it too long.
    let late = armed(&service, built_run(&c, REQUEST_B, "late"), None);
    age(&c.f, &late, 4 * HOUR);
    worker.pass(&api);
    given_up(&show(&service, &late), "could not be started");

    let builder = Arc::new(Builder::default());
    builder.published.store(true, Ordering::SeqCst);
    builder.listen(&socket);
    age(&c.f, &id, minute);
    worker.pass(&api);
    eventually("the image", || status() == "READY");
    worker.pass(&api);
    assert_eq!(show(&service, &id)["auto_submitted"], true);
    assert_eq!(builder.count("native-build"), 1);
    assert_eq!(c.provider.creates(), 1);
}
