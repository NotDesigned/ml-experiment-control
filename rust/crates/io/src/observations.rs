//! Read only bounded windows and an append-only history page. A concurrent
//! change is an explicit retryable read failure, never fabricated empty data.
use crate::directory::Directory;
use ml_exp_core::{
    managed::{
        history::{self, Cursor, Page},
        remote::{Problem, WINDOW_BYTES, Window},
    },
    slurm::helper,
};
use sha2::{Digest, Sha256};
use std::{
    ffi::OsStr,
    io::{self, Read, Seek, SeekFrom},
    os::unix::fs::MetadataExt,
};
fn changed(a: &std::fs::Metadata, b: &std::fs::Metadata) -> bool {
    a.len() != b.len()
        || a.mtime() != b.mtime()
        || a.mtime_nsec() != b.mtime_nsec()
        || a.ctime() != b.ctime()
        || a.ctime_nsec() != b.ctime_nsec()
}
pub fn window(directory: &Directory, name: &str) -> Window {
    let read = || -> io::Result<Window> {
        if !directory.entry_exists(OsStr::new(name))? {
            return Ok(Window::unavailable(Problem::Missing));
        }
        let mut file = directory.open_regular_read(OsStr::new(name))?;
        let before = file.metadata()?;
        let mut offset = before.len().saturating_sub(WINDOW_BYTES as u64);
        file.seek(SeekFrom::Start(offset))?;
        let mut bytes = Vec::new();
        (&mut file)
            .take((WINDOW_BYTES + 1) as u64)
            .read_to_end(&mut bytes)?;
        if bytes.len() as u64 != before.len() - offset || changed(&before, &file.metadata()?) {
            return Ok(Window::unavailable(Problem::Changed));
        }
        if offset > 0 {
            let trim = bytes
                .iter()
                .take(3)
                .take_while(|b| **b & 0xc0 == 0x80)
                .count();
            bytes.drain(..trim);
            offset += trim as u64;
        }
        // A flush or a kill can end the file inside a character. The text before it is whole.
        let half = std::str::from_utf8(&bytes)
            .err()
            .filter(|error| error.error_len().is_none())
            .map(|error| error.valid_up_to());
        bytes.truncate(half.unwrap_or(bytes.len()));
        match String::from_utf8(bytes) {
            Ok(text) => Ok(Window {
                text,
                offset_bytes: offset,
                total_bytes: before.len(),
                problem: (offset > 0 || half.is_some()).then_some(Problem::Truncated),
            }),
            Err(_) => Ok(Window::unavailable(Problem::InvalidUtf8)),
        }
    };
    read().unwrap_or_else(|_| Window::unavailable(Problem::Unavailable))
}
/// The file no longer starts with what was read before, so reading again cannot help.
fn rewritten(what: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}
/// The next page after `start`. `InvalidData` means that no page can follow it any more.
pub fn history(
    directory: &Directory,
    start: Option<&Cursor>,
    finished: bool,
    config_sha256: &str,
) -> io::Result<Option<Page>> {
    if !directory.entry_exists(OsStr::new("metrics.jsonl"))? {
        if start.is_some() {
            return Err(rewritten("metrics file disappeared"));
        }
        return Ok(finished.then(|| Page {
            contract: history::CONTRACT.into(),
            config_sha256: config_sha256.into(),
            start: None,
            next: Cursor {
                inode: 0,
                offset_bytes: 0,
                prefix_sha256: helper::sha256_bytes(&[]),
            },
            bytes: Vec::new(),
            total_bytes: 0,
            process_finished: true,
            missing_after_finish: true,
        }));
    }
    let mut file = directory.open_regular_read(OsStr::new("metrics.jsonl"))?;
    let before = file.metadata()?;
    let offset = start.map_or(0, |c| c.offset_bytes);
    if offset > before.len() || start.is_some_and(|c| c.inode != before.ino()) {
        return Err(rewritten("metrics file identity changed"));
    }
    let mut hash = Sha256::new();
    let mut remaining = offset;
    let mut buffer = [0u8; 16384];
    while remaining > 0 {
        let count = remaining.min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..count])?;
        hash.update(&buffer[..count]);
        remaining -= count as u64;
    }
    if start.is_some_and(|c| format!("sha256:{:x}", hash.clone().finalize()) != c.prefix_sha256) {
        return Err(rewritten("metrics prefix changed"));
    }
    let count = (before.len() - offset).min(history::PAGE_BYTES as u64) as usize;
    let mut bytes = vec![0; count];
    file.read_exact(&mut bytes)?;
    hash.update(&bytes);
    if changed(&before, &file.metadata()?) {
        return Err(io::Error::other("metrics changed while sampling"));
    }
    let page = Page {
        contract: history::CONTRACT.into(),
        config_sha256: config_sha256.into(),
        start: start.cloned(),
        next: Cursor {
            inode: before.ino(),
            offset_bytes: offset + count as u64,
            prefix_sha256: format!("sha256:{:x}", hash.finalize()),
        },
        bytes,
        total_bytes: before.len(),
        process_finished: finished,
        missing_after_finish: false,
    };
    page.validate(start)
        .map_err(|_| io::Error::other("invalid metrics page"))?;
    Ok(Some(page))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, io::Write};

    #[test]
    fn a_log_that_ends_inside_a_character_keeps_the_text_before_it() {
        let temp = tempfile::tempdir().unwrap();
        let directory = Directory::open(temp.path(), false).unwrap();
        let log = "epoch 1\n训练进度".as_bytes();
        fs::write(temp.path().join("stdout.log"), &log[..log.len() - 1]).unwrap();
        let seen = window(&directory, "stdout.log");
        assert_eq!(seen.text, "epoch 1\n训练进");
        assert_eq!(seen.problem, Some(Problem::Truncated));
        seen.validate().unwrap();
    }

    #[test]
    fn a_cursor_continues_on_its_inode_and_refuses_a_replaced_file() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("metrics.jsonl");
        fs::write(&path, b"{\"step\":1}\n").unwrap();
        let directory = Directory::open(temp.path(), false).unwrap();
        let config = helper::sha256_bytes(b"config");
        let first = history(&directory, None, false, &config).unwrap().unwrap();
        assert_eq!(first.next.inode, fs::metadata(&path).unwrap().ino());
        fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b"{\"step\":2}\n")
            .unwrap();
        let second = history(&directory, Some(&first.next), false, &config)
            .unwrap()
            .unwrap();
        assert_eq!(second.bytes, b"{\"step\":2}\n");
        // Identical bytes under a new inode: only the inode can tell them apart.
        let copy = temp.path().join("copy");
        fs::copy(&path, &copy).unwrap();
        fs::rename(&copy, &path).unwrap();
        let error = history(&directory, Some(&second.next), false, &config).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }
}
