//! Metadata transport is independent from training. Persist one exact pending
//! packet before sending; acknowledge it before advancing the history cursor.
use crate::managed::{self, Error, Result};
use ml_exp_core::{
    cloud::{
        exchange::{self, Ack, Packet},
        launch::Package,
    },
    managed::{
        evidence::Phase,
        history::Cursor,
        remote::{Evidence, OBSERVATION_CONTRACT, Problem, Window},
    },
};
use ml_exp_io::{
    directory::{Directory, LockOptions},
    observations,
};
use serde::{Deserialize, Serialize};
use std::{
    ffi::OsStr,
    io::{Read, Write},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};
const STATE: &str = ".cloud-exchange.json";
/// Beside [`STATE`], where the worker of the last release refuses a field it does not know.
const REPORTED: &str = ".cloud-exchange-checkpoints.json";
/// Unit tests reach no server, so they do not wait out the production budget.
const DRAIN_BUDGET: Duration = Duration::from_secs(if cfg!(test) { 1 } else { 60 });
#[cfg(test)]
mod tests;
#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    package_sha256: String,
    sequence: u64,
    packet_sha256: Option<String>,
    cursor: Option<Cursor>,
    /// No more of the metric history will be sent.
    complete: bool,
    pending: Option<Packet>,
    /// The ready marker this attempt has verified and sealed. The same marker
    /// is not hashed again; a restore still hashes what it uses.
    verified_ready_sha256: Option<String>,
    #[serde(skip)]
    reported: Reported,
}
/// What the last built packet said about checkpoints.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Reported {
    /// [`checkpoints_now`] as that packet saw it.
    seen: Option<String>,
    /// It named no checkpoint, because the marked files did not verify.
    failed: bool,
}
/// What became of the current ready marker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Marker {
    Unsent,
    Sent,
    Failed,
}
fn load(root: &Directory) -> Result<Option<State>> {
    // Written after the state, so read before it. Without it one packet more goes out.
    let reported: Reported = root
        .read_regular(OsStr::new(REPORTED), 4096)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default();
    if !root
        .entry_exists(OsStr::new(STATE))
        .map_err(crate::managed::storage_failure!())?
    {
        return Ok(None);
    }
    let bytes = root
        .read_regular(
            OsStr::new(STATE),
            (exchange::MAX_BYTES + 1024 * 1024) as u64,
        )
        .map_err(crate::managed::storage_failure!())?;
    let mut state: State = serde_json::from_value(serde_json::Value::Object(
        ml_exp_core::json::mapping(&bytes).map_err(|_| Error::Binding)?,
    ))
    .map_err(|_| Error::Binding)?;
    state.reported = reported;
    Ok(Some(state))
}
/// Whether the scanner left files that should be registered. Only a package with a
/// scanner keeps that note up to date.
fn unregistered(package: &Package) -> bool {
    (package.checkpoint_archive || package.checkpoint_glob.is_some())
        && package.checkpoint_context.as_ref().is_some_and(|context| {
            Path::new(&context.state_root)
                .join(crate::checkpoint_scanner::UNREGISTERED)
                .exists()
        })
}
/// A digest of what storage says about checkpoints: the ready marker and the scanner's
/// note. The server has it once a packet that was built after it is acknowledged.
fn checkpoints_now(package: &Package) -> Option<String> {
    let context = package.checkpoint_context.as_ref()?;
    let root = Directory::open(Path::new(&context.state_root), false).ok()?;
    let mut seen = root
        .read_regular(
            OsStr::new("checkpoint.ready.json"),
            ml_exp_core::checkpoints::MANIFEST_LIMIT as u64,
        )
        .unwrap_or_default();
    if unregistered(package) {
        seen.extend(b"\nunregistered");
    }
    (!seen.is_empty()).then(|| ml_exp_core::slurm::helper::sha256_bytes(&seen))
}
fn packet(package: &Package, state: &mut State) -> Result<Packet> {
    let config = &package.config;
    let seen = checkpoints_now(package);
    let worker = managed::sample(config)?;
    let binding = config.binding()?;
    let config_sha256 = ml_exp_core::slurm::helper::sha256_bytes(
        &serde_json::to_vec(config).map_err(|_| Error::Configuration)?,
    );
    let outputs =
        Directory::open(&config.output_path(), false).map_err(crate::managed::storage_failure!());
    let (mut stdout, mut stderr, metrics, history) = match outputs {
        Ok(outputs) => {
            let stdout = observations::window(&outputs, "stdout.log");
            let stderr = observations::window(&outputs, "stderr.log");
            let metrics = observations::window(&outputs, "metrics.jsonl");
            let history = if state.complete {
                Ok(None)
            } else {
                observations::history(
                    &outputs,
                    state.cursor.as_ref(),
                    worker.phase == Phase::Finished,
                    &config_sha256,
                )
            };
            match history {
                Ok(history) => (stdout, stderr, metrics, history),
                // The file is not the one whose start was sent, so nothing can follow that
                // start. The rest of the packet still goes out, with the reason.
                Err(error) if error.kind() == std::io::ErrorKind::InvalidData => {
                    (stdout, stderr, Window::unavailable(Problem::Changed), None)
                }
                Err(error) => {
                    return Err(Error::storage(concat!(file!(), ":", line!()), &error));
                }
            }
        }
        Err(_) if worker.phase == Phase::Prepared && state.cursor.is_none() => (
            Window::unavailable(Problem::Missing),
            Window::unavailable(Problem::Missing),
            Window::unavailable(Problem::Missing),
            None,
        ),
        Err(error) => return Err(error),
    };
    if let Some(receipt) = &worker.receipt {
        // The receipt hashes the whole retained log, so only a window that holds
        // all of it can be compared.
        for (window, expected) in [
            (&mut stdout, &receipt.process.stdout_sha256),
            (&mut stderr, &receipt.process.stderr_sha256),
        ] {
            if window.problem.is_none()
                && expected.as_ref().is_some_and(|sha| {
                    ml_exp_core::slurm::helper::sha256_bytes(window.text.as_bytes())[7..] != *sha
                })
            {
                window.problem = Some(Problem::HashMismatch);
            }
        }
    }
    let checkpoint_result = (|| -> Result<Option<serde_json::Value>> {
        Ok(match &package.checkpoint_context {
            None => None,
            Some(context) => {
                let state_root = Directory::open(Path::new(&context.state_root), false)
                    .map_err(crate::managed::storage_failure!())?;
                if state_root
                    .entry_exists(OsStr::new("checkpoint.ready.json"))
                    .map_err(crate::managed::storage_failure!())?
                {
                    let before = state_root
                        .read_regular(
                            OsStr::new("checkpoint.ready.json"),
                            ml_exp_core::checkpoints::MANIFEST_LIMIT as u64,
                        )
                        .map_err(crate::managed::storage_failure!())?;
                    let ready = serde_json::Value::Object(
                        ml_exp_core::json::mapping(&before).map_err(|_| Error::Binding)?,
                    );
                    let marker_sha256 = ml_exp_core::slurm::helper::sha256_bytes(&before);
                    if state.verified_ready_sha256.as_ref() != Some(&marker_sha256) {
                        let manifest = ml_exp_core::checkpoints::manifest(&ready)
                            .map_err(|_| Error::Binding)?;
                        match ml_exp_io::checkpoints::verify(&state_root, &manifest, true) {
                            Ok(_) => {}
                            Err(ml_exp_io::checkpoints::Error::Io(ref err))
                                if err.kind() == std::io::ErrorKind::NotFound
                                    && !manifest.is_legacy()
                                    && worker.phase != Phase::Finished =>
                            {
                                // Rolling deletion (`keep_checkpoints`) removed an intermediate
                                // flexible checkpoint before exchange could hash it; do not
                                // poison `checkpoint_error` while training is still running.
                                return Ok(None);
                            }
                            Err(_) => return Err(Error::Binding),
                        }
                        if before
                            != state_root
                                .read_regular(
                                    OsStr::new("checkpoint.ready.json"),
                                    ml_exp_core::checkpoints::MANIFEST_LIMIT as u64,
                                )
                                .map_err(crate::managed::storage_failure!())?
                        {
                            return Err(Error::Uncertain);
                        }
                        state.verified_ready_sha256 = Some(marker_sha256);
                    }
                    Some(
                        ml_exp_core::checkpoints::document(context, &ready)
                            .map_err(|_| Error::Binding)?,
                    )
                } else {
                    None
                }
            }
        })
    })();
    let (checkpoint, failed) = match checkpoint_result {
        Ok(value) => (value, false),
        Err(_) => (None, true),
    };
    let checkpoint_error =
        (failed || unregistered(package)).then(|| "CHECKPOINT_VERIFICATION_FAILED".to_owned());
    // The storage figures of a walk with a time limit differ from one sample to the next.
    if !managed::sample(config)?.same_terminal_evidence(&worker) {
        return Err(Error::Uncertain);
    }
    let packet = Packet {
        contract: exchange::CONTRACT.into(),
        sequence: state.sequence.checked_add(1).ok_or(Error::Binding)?,
        previous_sha256: state.packet_sha256.clone(),
        package_sha256: state.package_sha256.clone(),
        evidence: Evidence {
            contract: OBSERVATION_CONTRACT.into(),
            config_sha256,
            job_id: binding.sha256,
            worker,
            stdout,
            stderr,
            metrics,
        },
        history,
        checkpoint,
        checkpoint_error,
        inputs: crate::cloud_data::read(package)?,
    };
    packet
        .validate(config, &state.package_sha256)
        .map_err(|_| Error::Binding)?;
    state.reported = Reported { seen, failed };
    Ok(packet)
}
fn save(root: &Directory, state: &State) -> Result<()> {
    let bytes = serde_json::to_vec(state).map_err(|_| Error::Configuration)?;
    if bytes.len() > exchange::MAX_BYTES + 1024 * 1024 {
        return Err(crate::managed::storage_refused!(
            "exchange state is too large"
        ));
    }
    root.replace_regular(OsStr::new(STATE), &bytes)
        .map_err(crate::managed::storage_failure!())
}
pub trait Transport {
    fn send(&self, channel: &exchange::Channel, packet: &Packet) -> Result<Ack>;
}
pub struct Https {
    client: reqwest::blocking::Client,
    /// The last answer said that the server takes gzip. A server that does not know it never
    /// says so, and a refusal takes it back, so the next try goes out plain.
    gzip: AtomicBool,
}
impl Https {
    pub fn new() -> Result<Self> {
        let mut builder = reqwest::blocking::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(15));
        if std::env::var_os("ML_EXP_USE_PROXY").is_none() {
            builder = builder.no_proxy();
        }
        Ok(Self {
            client: builder.build().map_err(|_| Error::Configuration)?,
            gzip: AtomicBool::new(false),
        })
    }
}
fn gzip(bytes: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(bytes)?;
    encoder.finish()
}
impl Transport for Https {
    fn send(&self, channel: &exchange::Channel, packet: &Packet) -> Result<Ack> {
        let mut bytes = serde_json::to_vec(packet).map_err(|_| Error::Configuration)?;
        if bytes.len() > exchange::MAX_BYTES {
            return Err(Error::Binding);
        }
        let mut request = self
            .client
            .post(&channel.url)
            .bearer_auth(&channel.token)
            .header("content-type", "application/json");
        // Every packet repeats the ends of the logs, so this leaves about a seventh of it.
        if self.gzip.load(Ordering::Relaxed) {
            bytes = gzip(&bytes).map_err(|_| Error::Configuration)?;
            request = request.header("content-encoding", "gzip");
        }
        let response = request.body(bytes).send().map_err(|_| Error::Uncertain)?;
        let accepted = response.status().as_u16() == 200;
        let coding = response.headers().get("accept-encoding");
        self.gzip.store(
            accepted && coding.is_some_and(|coding| coding == "gzip"),
            Ordering::Relaxed,
        );
        if !accepted || response.content_length().is_some_and(|n| n > 16384) {
            return Err(Error::Uncertain);
        }
        let mut bytes = Vec::new();
        response
            .take(16385)
            .read_to_end(&mut bytes)
            .map_err(|_| Error::Uncertain)?;
        if bytes.len() > 16384 {
            return Err(Error::Binding);
        }
        let ack: Ack = serde_json::from_value(serde_json::Value::Object(
            ml_exp_core::json::mapping(&bytes).map_err(|_| Error::Binding)?,
        ))
        .map_err(|_| Error::Binding)?;
        ack.validate(packet).map_err(|_| Error::Binding)?;
        Ok(ack)
    }
}
/// Returns whether all history has been durably received after training ends.
/// This can run alone on a CPU collector without invoking a training process.
pub fn once(package: &Package, transport: &impl Transport) -> Result<bool> {
    package.validate().map_err(|_| Error::Configuration)?;
    let root = Directory::open(&package.config.attempt_root, false)
        .map_err(crate::managed::storage_failure!())?;
    let _lock = root
        .lock(
            OsStr::new(".cloud-exchange.lock"),
            LockOptions {
                create: true,
                ..Default::default()
            },
        )
        .map_err(|error| {
            if error.kind() == std::io::ErrorKind::WouldBlock {
                Error::Busy
            } else {
                Error::storage(concat!(file!(), ":", line!()), &error)
            }
        })?;
    let sha = crate::cloud::package_sha(package)?;
    let mut state = load(&root)?.unwrap_or_else(|| State {
        package_sha256: sha.clone(),
        ..State::default()
    });
    if state.package_sha256 != sha || (state.sequence == 0) != state.packet_sha256.is_none() {
        return Err(Error::Binding);
    }
    if state.complete && state.pending.is_none() && state.reported.seen == checkpoints_now(package)
    {
        return Ok(true);
    }
    if state.pending.is_none() {
        let before = state.reported.clone();
        let built = packet(package, &mut state);
        // Hashing a large checkpoint outlasts a change of the worker's phase, and
        // that abandons the packet. The verified marker must outlive it.
        if built.is_err() {
            save(&root, &state)?;
        }
        state.pending = Some(built?);
        save(&root, &state)?;
        // After the packet, so a stop between the two never claims one that was not built.
        if state.reported != before {
            let bytes = serde_json::to_vec(&state.reported).map_err(|_| Error::Configuration)?;
            root.replace_regular(OsStr::new(REPORTED), &bytes)
                .map_err(crate::managed::storage_failure!())?;
        }
    }
    let pending = state.pending.as_ref().ok_or(Error::Binding)?;
    pending
        .validate(&package.config, &sha)
        .map_err(|_| Error::Binding)?;
    pending
        .follows(
            state.sequence,
            state.packet_sha256.as_deref(),
            state.cursor.as_ref(),
            state.complete,
        )
        .map_err(|_| Error::Binding)?;
    let ack = transport.send(&package.channel, pending)?;
    ack.validate(pending).map_err(|_| Error::Binding)?;
    match &pending.history {
        Some(history) => {
            state.cursor = Some(history.next.clone());
            state.complete = history.complete();
        }
        // The metrics file was rewritten, and nothing writes it any more.
        None => state.complete |= pending.evidence.worker.phase == Phase::Finished,
    }
    state.sequence = ack.sequence;
    state.packet_sha256 = Some(ack.packet_sha256);
    state.pending = None;
    save(&root, &state)?;
    Ok(state.complete)
}
/// Whether the server has what storage says about checkpoints now.
pub fn marker(package: &Package) -> Marker {
    let state = Directory::open(&package.config.attempt_root, false)
        .map_err(crate::managed::storage_failure!())
        .and_then(|root| load(&root));
    match state {
        Ok(Some(state))
            if state.pending.is_none() && state.reported.seen == checkpoints_now(package) =>
        {
            if state.reported.failed {
                Marker::Failed
            } else {
                Marker::Sent
            }
        }
        _ => Marker::Unsent,
    }
}
/// Send packets until the server has what storage says about checkpoints now.
pub fn report_checkpoints(
    package: &Package,
    transport: &impl Transport,
    cancelled: &AtomicBool,
) -> Result<bool> {
    let deadline = Instant::now() + DRAIN_BUDGET;
    loop {
        if marker(package) != Marker::Unsent {
            return Ok(true);
        }
        if Instant::now() >= deadline || cancelled.load(Ordering::Relaxed) {
            return Ok(false);
        }
        match once(package, transport) {
            Ok(_) => {}
            Err(Error::Binding | Error::Configuration) => return Err(Error::Binding),
            Err(_) => std::thread::sleep(Duration::from_millis(500)),
        }
    }
}
/// Whether two packets were acknowledged in turn. Any packet left pending from before
/// goes first, so the second was built from storage as it is now, including its
/// current ready marker, which is registered before the acknowledgement.
pub fn deliver_current(package: &Package, cancelled: &AtomicBool) -> Result<bool> {
    let transport = Https::new()?;
    let deadline = Instant::now() + DRAIN_BUDGET;
    let mut acknowledged = 0;
    while acknowledged < 2 && Instant::now() < deadline && !cancelled.load(Ordering::Relaxed) {
        match once(package, &transport) {
            Ok(_) => acknowledged += 1,
            Err(Error::Binding | Error::Configuration) => return Err(Error::Binding),
            Err(_) => std::thread::sleep(Duration::from_millis(500)),
        }
    }
    Ok(acknowledged >= 2)
}
pub fn drain(package: &Package, cancelled: &AtomicBool) -> Result<bool> {
    let transport = Https::new()?;
    let deadline = Instant::now() + DRAIN_BUDGET;
    while Instant::now() < deadline && !cancelled.load(Ordering::Relaxed) {
        match once(package, &transport) {
            Ok(true) => return Ok(true),
            Ok(false) => {}
            Err(Error::Binding | Error::Configuration) => return Err(Error::Binding),
            Err(_) => std::thread::sleep(Duration::from_millis(500)),
        }
    }
    Ok(false)
}
