//! One part of an archive in object storage, asked for again while its failure may pass.
use super::*;

/// This covers a server restart. An upload has more, because nobody waits for it.
const ATTEMPTS: u32 = 6;
const GAVE_UP: &str = "a part of the download kept failing. Repeat the same command";

/// `fetch` asks for a new ticket each time, because a ticket lasts only minutes.
pub(crate) fn fetch_part<T>(
    part: u64,
    wait: &mut dyn FnMut(Duration),
    mut fetch: impl FnMut() -> Result<T, Error>,
) -> Result<T, Error> {
    let mut count = 0;
    loop {
        count += 1;
        let error = match fetch() {
            Ok(value) => return Ok(value),
            Err(error) => error,
        };
        let failure = match &error {
            Error::Transport => "the connection failed".to_owned(),
            Error::Http(failure) if ml_exp_core::retry::may_pass(failure.status) => {
                format!("the server answered HTTP {}", failure.status)
            }
            _ => return Err(error),
        };
        if count >= ATTEMPTS {
            return Err(match error {
                Error::Transport => Error::Observation(GAVE_UP),
                other => other,
            });
        }
        eprintln!("Part {} failed: {failure}; trying again", part + 1);
        wait(ml_exp_core::retry::delay(count));
    }
}

/// Forget what a broken attempt wrote after `start`.
pub(crate) fn rewind_to(file: &mut std::fs::File, start: u64) -> Result<(), Error> {
    use std::io::{Seek, SeekFrom};
    file.set_len(start)
        .and_then(|()| file.seek(SeekFrom::Start(start)))
        .map(|_| ())
        .map_err(|_| Error::Response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_part_is_fetched_again_only_while_its_failure_may_pass() {
        let http = |status| http_error(status, &Default::default(), b"", "synthetic", 0, None);
        let run = |failures: Vec<Error>| {
            let mut failures = failures.into_iter();
            let mut waits = 0;
            let result = fetch_part(0, &mut |_| waits += 1, || {
                failures.next().map_or(Ok(7), Err)
            });
            (result, waits)
        };
        let (result, waits) = run(vec![Error::Transport, http(503)]);
        assert_eq!((result.unwrap(), waits), (7, 2));
        let (result, waits) = run(vec![http(410), Error::Transport]);
        assert_eq!(
            (result.unwrap_err().http().unwrap().status, waits),
            (410, 0)
        );
        let (result, waits) = run((0..20).map(|_| Error::Transport).collect());
        assert!(result.unwrap_err().to_string().contains("Repeat"));
        assert_eq!(waits, ATTEMPTS as usize - 1);
    }
}
