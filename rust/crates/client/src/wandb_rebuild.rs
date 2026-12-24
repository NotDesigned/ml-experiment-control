//! `ml-exp run rebuild-wandb`: publish one finished Attempt again to a new W&B
//! Run without the metric names of one exclusion list. One POST and no automatic
//! retry; repeating the same list returns the same rebuild and starts nothing,
//! so a lost response is safe to repeat. No W&B Run is ever deleted.
use crate::{
    Client, Error,
    attempt_file::{Purpose, send},
    observation::Selection,
};
use serde_json::Value;
use std::path::Path;

const PURPOSE: Purpose = Purpose {
    verb: "REBUILD",
    route: "wandb-rebuilds",
    field: "names",
    limit: ml_exp_core::records::REBUILD_MAX_BYTES,
    unreadable: "cannot read the exclusion list; nothing was sent",
    too_large: "an exclusion list holds at most 5000 names and 256 KiB",
    not_text: "the exclusion list must be UTF-8 text; nothing was sent",
};

pub fn rebuild(
    client: &Client,
    saved: Option<&Value>,
    selection: Selection<'_>,
    exclude_names: &Path,
    confirmation: &str,
) -> Result<Value, Error> {
    send(
        client,
        saved,
        selection,
        exclude_names,
        confirmation,
        &PURPOSE,
    )
}
