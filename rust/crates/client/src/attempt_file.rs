//! Send one local text file for one exact Attempt. One POST and no automatic retry.
use crate::{
    Client, Error,
    observation::{self, Selection},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{io::Read, path::Path};

/// What the file is, where it goes and what to say when it cannot.
pub(crate) struct Purpose {
    pub(crate) verb: &'static str,
    pub(crate) route: &'static str,
    /// The request field that holds the text. It is sent verbatim, so its SHA256 is
    /// the one the server keeps.
    pub(crate) field: &'static str,
    pub(crate) limit: usize,
    pub(crate) unreadable: &'static str,
    pub(crate) too_large: &'static str,
    pub(crate) not_text: &'static str,
}

pub(crate) fn send(
    client: &Client,
    saved: Option<&Value>,
    selection: Selection<'_>,
    file: &Path,
    confirmation: &str,
    purpose: &Purpose,
) -> Result<Value, Error> {
    let mut bytes = Vec::new();
    std::fs::File::open(file)
        .and_then(|file| file.take(purpose.limit as u64 + 1).read_to_end(&mut bytes))
        .map_err(|_| Error::Observation(purpose.unreadable))?;
    if bytes.len() > purpose.limit {
        return Err(Error::Observation(purpose.too_large));
    }
    let text = String::from_utf8(bytes).map_err(|_| Error::Observation(purpose.not_text))?;
    let reference = observation::resolve(client, saved, selection)?;
    let project = observation::segment(&reference.project)?;
    let run = observation::segment(&reference.run_id)?;
    let attempt = match reference.attempt_id {
        Some(attempt) => attempt,
        None => client.get(&format!("/api/runs/{project}/{run}"))?["current_attempt_id"]
            .as_str()
            .ok_or(Error::Observation("this Run has no current Attempt"))?
            .to_owned(),
    };
    let expected = format!(
        "{} {}/{}/{attempt}",
        purpose.verb, reference.project, reference.run_id
    );
    if confirmation != expected {
        return Err(Error::Submit(format!(
            "confirm with --confirmation '{expected}'; nothing was sent"
        )));
    }
    let path = format!(
        "/api/runs/{project}/{run}/attempts/{}/{}",
        observation::segment(&attempt)?,
        purpose.route
    );
    let sha256 = format!("{:x}", Sha256::digest(text.as_bytes()));
    client.post(
        &path,
        &json!({"sha256":sha256,(purpose.field):text,"confirmation":confirmation}),
    )
}
