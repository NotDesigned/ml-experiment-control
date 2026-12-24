//! `ml-exp run append-derived`: one complete post-hoc JSONL file for an Attempt
//! whose Run has ended. One POST and no automatic retry; repeating the same file
//! returns the same batch and adds nothing, so a lost response is safe to repeat.
use crate::{
    Client, Error,
    attempt_file::{Purpose, send},
    observation::Selection,
};
use serde_json::Value;
use std::path::Path;

const PURPOSE: Purpose = Purpose {
    verb: "APPEND",
    route: "derived-metrics",
    field: "records",
    limit: ml_exp_core::records::DERIVED_MAX_BYTES,
    unreadable: "cannot read the derived metrics file; nothing was sent",
    too_large: "a derived batch holds at most 2 MiB and 5000 records; split the file",
    not_text: "derived metrics must be UTF-8 JSONL; nothing was sent",
};

pub fn append(
    client: &Client,
    saved: Option<&Value>,
    selection: Selection<'_>,
    metrics: &Path,
    confirmation: &str,
) -> Result<Value, Error> {
    send(client, saved, selection, metrics, confirmation, &PURPOSE)
}
