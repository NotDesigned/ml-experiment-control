//! A durable, bounded FIFO per Slurm executor. Only an explicit execute request
//! creates an entry. Preparing a run (including a dry run) never schedules it.
//! The action ledger remains the only authority for crossing the sbatch boundary.
use super::{delivery::delivery_root, *};
use ml_exp_core::slurm::delivery::DispatchPhase;
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    sync::{
        Mutex,
        mpsc::{self, SyncSender},
    },
    time::Duration,
};

const LIMIT: usize = 64;
const MAX_BYTES: u64 = 2 * 1024 * 1024;
/// The pause before a queue file that could not be written is written again.
const WRITE_AGAIN: Duration = Duration::from_secs(5);

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pending {
    action: String,
    confirmation: String,
    reason: String,
    digest: String,
    #[serde(skip)]
    phase: DispatchPhase,
    /// Set once the submission is withdrawn. It ends the transfer that runs for it.
    #[serde(skip)]
    stop: Arc<AtomicBool>,
}

pub(super) struct Lane {
    pending: Mutex<VecDeque<Pending>>,
    wake: SyncSender<()>,
    warming: AtomicBool,
    file: String,
    _owner: FileLock,
}

impl Lane {
    fn save(&self, slots: &Directory, queue: &VecDeque<Pending>) -> Result<()> {
        let bytes = serde_json::to_vec(queue).map_err(why!(Error::Configuration))?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err(Error::Busy);
        }
        slots
            .replace_regular(OsStr::new(&self.file), &bytes)
            .map_err(why!(Error::Uncertain))
    }

    fn notify(&self) -> Result<()> {
        match self.wake.try_send(()) {
            Ok(()) | Err(mpsc::TrySendError::Full(())) => Ok(()),
            Err(mpsc::TrySendError::Disconnected(())) => Err(Error::Uncertain),
        }
    }
}

impl Service {
    /// Start only on the serving daemon. Validation, inspection and CLI
    /// invocations must not initiate SSH or replay a pending queue.
    pub fn start_dispatchers(self: &Arc<Self>) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        let mut lanes = BTreeMap::new();
        let mut workers = Vec::new();
        let mut destinations = std::collections::BTreeSet::new();
        for (id, backend) in &self.backends {
            if backend.profile.kind.is_baremetal() || backend.delivery.is_none() {
                continue;
            }
            let file = format!("dispatch-{id}.json");
            let owner = self
                .slots
                .lock(
                    OsStr::new(&format!("dispatch-{id}.lock")),
                    LockOptions {
                        create: true,
                        ..Default::default()
                    },
                )
                .map_err(why_lock!(Error::Busy, Error::Authority))?;
            let name = OsStr::new(&file);
            let pending: VecDeque<Pending> = if self
                .slots
                .entry_exists(name)
                .map_err(why!(Error::Authority))?
            {
                let bytes = self
                    .slots
                    .read_regular(name, MAX_BYTES)
                    .map_err(why!(Error::Authority))?;
                serde_json::from_slice(&bytes).map_err(why!(Error::Authority))?
            } else {
                VecDeque::new()
            };
            if pending.len() > LIMIT {
                return Err(Error::Authority);
            }
            // Several partitions may share the same gateway and worker cache.
            let warm = pending.is_empty()
                && self
                    .delivery_offer(backend)
                    .is_some_and(|(settings, hash)| {
                        destinations.insert((
                            backend.ssh.config_file.clone(),
                            backend.ssh.target_alias.clone(),
                            settings.root,
                            hash,
                        ))
                    });
            let (wake, rx) = mpsc::sync_channel(1);
            lanes.insert(
                id.clone(),
                Lane {
                    pending: Mutex::new(pending),
                    wake,
                    warming: AtomicBool::new(warm),
                    file,
                    _owner: owner,
                },
            );
            workers.push((id.clone(), rx, warm));
        }
        self.dispatchers
            .set(lanes)
            .map_err(|_| Error::Configuration)?;
        for (id, rx, warm) in workers {
            let service = Arc::downgrade(self);
            std::thread::Builder::new()
                .name("slurm-dispatch".into())
                .spawn(move || {
                    let Some(s) = service.upgrade() else { return };
                    // Warm only the immutable, checksummed worker. The active helper
                    // is still selected and verified by the normal delivery path.
                    if warm {
                        if s.front(&id).is_none() {
                            s.warm_worker(&id);
                        }
                        if let Some(lanes) = s.dispatchers.get() {
                            lanes[&id]
                                .warming
                                .store(false, std::sync::atomic::Ordering::Release);
                        }
                    }
                    drop(s);
                    loop {
                        let Some(s) = service.upgrade() else { return };
                        if let Some(item) = s.front(&id) {
                            s.process_dispatch(&id, &item);
                            // Only the entry is left to remove. Ending here would leave every
                            // later submission of this executor in the queue.
                            let mut s = Some(s);
                            while let Some(Err(error)) =
                                s.take().map(|s| s.retire_dispatch(&id, &item))
                            {
                                eprintln!("Slurm dispatch {id} could not retire entry: {error}");
                                std::thread::sleep(WRITE_AGAIN);
                                s = service.upgrade();
                            }
                        } else {
                            drop(s);
                            if rx.recv().is_err() {
                                return;
                            }
                        }
                    }
                })
                .map_err(why!(Error::Configuration))?;
        }
        Ok(())
    }

    fn warm_worker(&self, id: &str) {
        let backend = &self.backends[id];
        let Some((settings, hash)) = self.delivery_offer(backend) else {
            return;
        };
        let Ok(frozen) = settings.freeze(&hash, None) else {
            return;
        };
        let lock = self.delivery_lock(delivery_root(backend));
        let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let start = std::time::Instant::now();
        match self.ensure_worker(backend, &frozen, false, &AtomicBool::new(false)) {
            Ok(()) => eprintln!(
                "Slurm worker ready {id} {hash} in {:.1}s",
                start.elapsed().as_secs_f64()
            ),
            Err(error) => eprintln!(
                "Slurm worker prewarm {id} failed: {error}. Delivery will retry on demand."
            ),
        }
    }

    fn front(&self, id: &str) -> Option<Pending> {
        self.dispatchers.get()?[id]
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .front()
            .cloned()
    }

    fn retire_dispatch(&self, id: &str, item: &Pending) -> Result<()> {
        let lane = &self.dispatchers.get().ok_or(Error::Configuration)?[id];
        let mut queue = lane.pending.lock().unwrap_or_else(|e| e.into_inner());
        // Withdrawn meanwhile, and perhaps sent again since, which is another entry.
        if !queue.iter().any(|p| Arc::ptr_eq(&p.stop, &item.stop)) {
            return Ok(());
        }
        if queue.front().is_none_or(|p| p.action != item.action) {
            return Err(Error::Conflict);
        }
        let mut next = queue.clone();
        next.pop_front();
        lane.save(&self.slots, &next)?;
        *queue = next;
        Ok(())
    }

    /// Takes an accepted submission out of the queue, on disk first, unless it is on its way
    /// to the scheduler. The phase and the queue change under one lock, so the dispatch
    /// thread either claims the submission before this or never.
    pub(super) fn withdraw(&self, action: &str) -> Result<bool> {
        let Some(lanes) = self.dispatchers.get() else {
            return Ok(false);
        };
        for lane in lanes.values() {
            let mut queue = lane.pending.lock().unwrap_or_else(|e| e.into_inner());
            let Some(item) = queue.iter().find(|p| p.action == action) else {
                continue;
            };
            if item.phase == DispatchPhase::Submitting
                || self.actions.observe(action)?["execution"]["status"] != "PREPARED"
            {
                return Ok(false);
            }
            let stop = item.stop.clone();
            let mut next = queue.clone();
            next.retain(|p| p.action != action);
            lane.save(&self.slots, &next)?;
            *queue = next;
            stop.store(true, std::sync::atomic::Ordering::Release);
            return Ok(true);
        }
        Ok(false)
    }

    pub(super) fn dispatch_phase(&self, action: &str) -> Option<DispatchPhase> {
        self.dispatchers.get()?.values().find_map(|lane| {
            lane.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .find(|p| p.action == action)
                .map(|p| p.phase)
        })
    }

    pub(super) fn set_phase(&self, action: &str, phase: DispatchPhase) {
        let Some(lanes) = self.dispatchers.get() else {
            return;
        };
        for (id, lane) in lanes {
            let mut queue = lane.pending.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(item) = queue.front_mut().filter(|p| p.action == action) {
                item.phase = phase;
                eprintln!("Slurm dispatch {id} {action} {phase:?}");
                return;
            }
        }
    }

    /// HTTP entry point. No SSH, provider lock or transfer wait on this path.
    pub(crate) fn dispatch(
        &self,
        action: &str,
        confirmation: &str,
        reason: &str,
        context: Context<'_>,
        cancelled: &AtomicBool,
    ) -> Result<Value> {
        if !self.enabled {
            return Err(Error::Disabled);
        }
        let prepared = self.load(action)?;
        let id = &prepared.request.intent().target.backend_id;
        let Some(lane) = self.dispatchers.get().and_then(|m| m.get(id)) else {
            return self.execute(action, confirmation, reason, context, cancelled);
        };
        if confirmation != format!("EXECUTE {action}") {
            return Err(Error::Conflict);
        }
        {
            let mut queue = lane.pending.lock().unwrap_or_else(|e| e.into_inner());
            let snapshot = self.actions.observe(action)?;
            if snapshot["execution"]["status"] == "PREPARED"
                && !queue.iter().any(|p| p.action == action)
            {
                if queue.len() >= LIMIT {
                    return Err(Error::Busy);
                }
                ml_exp_core::operations::check_request(
                    &snapshot,
                    confirmation,
                    reason,
                    context.now,
                )
                .map_err(operations::Error::from)?;
                if snapshot["ready"] != true {
                    return Err(Error::Authority);
                }
                self.check(&prepared)?;
                let mut next = queue.clone();
                next.push_back(Pending {
                    action: action.into(),
                    confirmation: confirmation.into(),
                    reason: reason.into(),
                    digest: snapshot["intent_digest"]
                        .as_str()
                        .ok_or(Error::Authority)?
                        .into(),
                    phase: if queue.is_empty()
                        && lane.warming.load(std::sync::atomic::Ordering::Acquire)
                    {
                        DispatchPhase::DeliveringWorker
                    } else {
                        DispatchPhase::WaitingForDelivery
                    },
                    stop: Default::default(),
                });
                lane.save(&self.slots, &next)?;
                *queue = next;
                lane.notify()?;
            }
        }
        self.get(action, context.now)
    }

    fn process_dispatch(&self, id: &str, item: &Pending) {
        let action = &item.action;
        let mut tries = 0;
        loop {
            match self.try_dispatch(id, item) {
                Ok(()) => return,
                // Nothing went wrong: a person took it back.
                Err(_) if item.stop.load(std::sync::atomic::Ordering::Acquire) => return,
                // A call for some other submission holds the service lock, perhaps to a gateway
                // that does not answer. This one was accepted, so it stays until its approval
                // ends.
                Err(Error::Busy)
                    if self.dispatch_phase(action) == Some(DispatchPhase::Submitting) =>
                {
                    std::thread::sleep(Duration::from_secs(1));
                }
                Err(Error::Busy) if tries < 3 => {
                    tries += 1;
                    std::thread::sleep(Duration::from_secs(1));
                }
                Err(error) => {
                    // Never reissue an uncertain claim. Persist a diagnostic
                    // only while the original action is still unclaimed.
                    eprintln!("Slurm dispatch {id} {action} stopped: {error}");
                    if let Ok(prepared) = self.load(action) {
                        if self.delivery_failure(&prepared).is_none() {
                            if let Err(e) =
                                self.note_delivery(&prepared, &Err(Error::DeliveryUnavailable))
                            {
                                eprintln!("Slurm dispatch {id} diagnostic unavailable: {e}");
                            }
                        }
                    }
                    return;
                }
            }
        }
    }

    fn try_dispatch(&self, id: &str, item: &Pending) -> Result<()> {
        let snapshot = self.actions.observe(&item.action)?;
        if snapshot["execution"]["status"] != "PREPARED" {
            return Ok(());
        }
        let prepared = self.load(&item.action)?;
        if prepared.request.intent().target.backend_id != id
            || snapshot["intent_digest"] != item.digest
            || snapshot["ready"] != true
        {
            return Err(Error::Authority);
        }
        let (now, transition_id) =
            projects::transition_context().map_err(why!(Error::Configuration))?;
        ml_exp_core::operations::check_request(&snapshot, &item.confirmation, &item.reason, &now)
            .map_err(operations::Error::from)?;
        self.execute(
            &item.action,
            &item.confirmation,
            &item.reason,
            Context {
                now: &now,
                expires: &now,
                transition_id: &transition_id,
            },
            &item.stop,
        )?;
        Ok(())
    }
}
