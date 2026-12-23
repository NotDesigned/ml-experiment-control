//! Feed input and drain output without blocking.
use super::*;

impl<'a> CaptureState<'a> {
    pub(super) fn new(target: Capture<'a>) -> io::Result<Self> {
        if let Capture::File { file, limit } = &target {
            let metadata = file.metadata()?;
            if !metadata.is_file() || metadata.len() != 0 {
                return Err(io::Error::other("capture requires a regular file"));
            }
            if *limit < 4 * SEAM.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "capture file limit cannot hold its seam",
                ));
            }
        }
        Ok(Self {
            target,
            value: Captured::default(),
            digest: Sha256::new(),
            failed: false,
            head_digest: Sha256::new(),
            newest: Vec::new(),
            dropped: false,
            unsynced: false,
            synced: Instant::now(),
        })
    }
    pub(super) fn push(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.value.received_bytes = self.value.received_bytes.saturating_add(bytes.len() as u64);
        if self.failed {
            self.value.truncated = true;
            return Ok(());
        }
        if let Capture::Memory { limit } = &self.target {
            let room = (*limit as u64).saturating_sub(self.value.retained_bytes);
            let retain = bytes.len().min(room as usize);
            self.value.truncated |= retain < bytes.len();
            self.value.bytes.extend_from_slice(&bytes[..retain]);
            self.value.retained_bytes += retain as u64;
            self.digest.update(&bytes[..retain]);
            return Ok(());
        }
        self.write_file(bytes).inspect_err(|_| {
            self.failed = true;
            self.value.truncated = true;
        })
    }
    /// The log is always one readable file whose end is the newest output. When it
    /// is full, the older half of its end goes. A kill during the move can repeat
    /// or lose bytes before the end, but not the end itself.
    pub(super) fn write_file(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        let Capture::File { file, limit } = &self.target else {
            return Err(io::Error::other("capture target is not a file"));
        };
        let limit = *limit as u64;
        let head = limit / 2;
        let start = head + SEAM.len() as u64;
        let keep = (limit - start) / 2;
        while !bytes.is_empty() {
            let at = self.value.retained_bytes;
            if at == limit {
                file.write_all_at(SEAM, head)?;
                file.write_all_at(&self.newest, start)?;
                file.set_len(start + keep)?;
                self.digest = self.head_digest.clone();
                self.digest.update(&self.newest);
                self.newest.clear();
                self.value.retained_bytes = start + keep;
                self.value.truncated = true;
                self.dropped = true;
                continue;
            }
            // Stop at each boundary so that one write is on one side of it.
            let end = [head, limit - keep, limit]
                .into_iter()
                .find(|boundary| *boundary > at)
                .unwrap_or(limit);
            let count = bytes.len().min((end - at) as usize);
            match file.write_at(&bytes[..count], at) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "capture write failed",
                    ));
                }
                Ok(n) => {
                    self.digest.update(&bytes[..n]);
                    self.value.retained_bytes += n as u64;
                    self.unsynced = true;
                    if at >= limit - keep {
                        self.newest.extend_from_slice(&bytes[..n]);
                    }
                    if at + n as u64 == head {
                        self.head_digest = self.digest.clone();
                        self.head_digest.update(SEAM);
                    }
                    bytes = &bytes[n..];
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
    pub(super) fn sync_when_due(&mut self) {
        if !self.unsynced || self.synced.elapsed() < SYNC_INTERVAL {
            return;
        }
        if let Capture::File { file, .. } = &self.target {
            // A storage error here reaches the next write or the caller's sync.
            let _ = file.sync_data();
        }
        self.unsynced = false;
        self.synced = Instant::now();
    }
    pub(super) fn finish(mut self) -> Captured {
        let seam = if self.dropped { SEAM.len() as u64 } else { 0 };
        self.value.dropped_bytes = self
            .value
            .received_bytes
            .saturating_sub(self.value.retained_bytes - seam);
        self.value.retained_sha256 = format!("{:x}", self.digest.finalize());
        self.value
    }
    pub(super) fn drain(&mut self, pipe: &mut Option<impl Read>) -> io::Result<bool> {
        let Some(reader) = pipe else {
            return Ok(false);
        };
        self.sync_when_due();
        let mut progressed = false;
        let mut buffer = [0; 64 * 1024];
        // Fairness bound: a continuous flood cannot starve stdin, stderr,
        // deadline checks, cancellation or checking the exact child's status.
        for _ in 0..16 {
            match reader.read(&mut buffer) {
                Ok(0) => {
                    self.value.complete = true;
                    *pipe = None;
                    break;
                }
                Ok(n) => {
                    progressed = true;
                    self.push(&buffer[..n])?;
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => break,
                Err(error) => return Err(error),
            }
        }
        Ok(progressed)
    }
}

pub(super) struct InputState<'a> {
    pub(super) input: Input<'a>,
    pub(super) buffer: Vec<u8>,
    pub(super) offset: usize,
    pub(super) sent: u64,
    pub(super) length: u64,
}

impl<'a> InputState<'a> {
    pub(super) fn new(input: Input<'a>) -> io::Result<Self> {
        let length = match &input {
            Input::Null => 0,
            Input::Bytes(bytes) => bytes.len() as u64,
            Input::File { file, length } => {
                let metadata = file.metadata()?;
                if !metadata.is_file() || metadata.len() != *length {
                    return Err(io::Error::other(
                        "stdin requires a regular file with the declared length",
                    ));
                }
                *length
            }
        };
        Ok(Self {
            input,
            buffer: Vec::new(),
            offset: 0,
            sent: 0,
            length,
        })
    }
    pub(super) fn pump(&mut self, pipe: &mut Option<ChildStdin>) -> io::Result<bool> {
        if self.sent == self.length {
            *pipe = None;
            return Ok(false);
        }
        let Some(writer) = pipe else {
            return Ok(false);
        };
        let bytes = match &self.input {
            Input::Null => unreachable!(),
            Input::Bytes(bytes) => &bytes[self.sent as usize..],
            Input::File { file, .. } => {
                if self.offset == self.buffer.len() {
                    self.buffer
                        .resize((self.length - self.sent).min(64 * 1024) as usize, 0);
                    let n = file.read_at(&mut self.buffer, self.sent)?;
                    if n == 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "stdin file was truncated",
                        ));
                    }
                    self.buffer.truncate(n);
                    self.offset = 0;
                }
                &self.buffer[self.offset..]
            }
        };
        match writer.write(&bytes[..bytes.len().min(64 * 1024)]) {
            Ok(0) => Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "stdin write failed",
            )),
            Ok(n) => {
                self.sent += n as u64;
                self.offset += n;
                if self.sent == self.length {
                    *pipe = None;
                }
                Ok(true)
            }
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                ) =>
            {
                Ok(false)
            }
            Err(error) => Err(error),
        }
    }
}

pub(super) fn drain_outputs(
    stdout: &mut CaptureState<'_>,
    out: &mut Option<ChildStdout>,
    stderr: &mut CaptureState<'_>,
    err: &mut Option<ChildStderr>,
    result: &mut Outcome,
) -> bool {
    let mut progressed = false;
    match stdout.drain(out) {
        Ok(value) => progressed |= value,
        Err(error) => result.fail("STDOUT", &error),
    }
    match stderr.drain(err) {
        Ok(value) => progressed |= value,
        Err(error) => result.fail("STDERR", &error),
    }
    progressed
}

/// Execute at most once. Spawn failure is distinguishable from a started child;
/// neither timeout nor a local exit code is proof about remote side effects.
/// Regular-file I/O and process spawn/wait still rely on the OS returning from
/// its syscalls; the deadline bounds pipe waiting, not an uninterruptible kernel.
pub fn execute(request: Request<'_>) -> io::Result<Outcome> {
    execute_with_hooks(request, ExecutionHooks::default())
}
