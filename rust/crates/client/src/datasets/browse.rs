//! Directories of the object store, as the server lists them.
use crate::{Client, Error};
use serde_json::Value;

/// One page of `target`: `oss://BUCKET/DIR/`, `DIR/`, or nothing for the public datasets.
pub fn list_oss(
    client: &Client,
    target: &str,
    page: Option<&str>,
    health: &Value,
) -> Result<Value, Error> {
    crate::session::require(
        health,
        "oss-listing.v1",
        "this server cannot list OSS directories; upgrade it, or ask the operator for an OSS bucket",
    )?;
    let (bucket, directory) = match target.strip_prefix("oss://") {
        Some(rest) => {
            let (bucket, directory) = rest.split_once('/').unwrap_or((rest, ""));
            (Some(bucket), directory)
        }
        None => (None, target),
    };
    let mut query = url::form_urlencoded::Serializer::new(String::new());
    let directory = directory.trim_end_matches('/');
    if !directory.is_empty() {
        query.append_pair("prefix", &format!("{directory}/"));
    }
    if let Some(page) = page {
        query.append_pair("page", page);
    }
    let value = client.get(&format!("/api/oss-datasets?{}", query.finish()))?;
    let listed = value["bucket"].as_str().ok_or(Error::Response)?;
    if value["contract"] != "oss-listing.v1"
        || !value["directories"].is_array()
        || !value["files"].is_array()
        || !directory.is_empty() && value["prefix"] != format!("{directory}/")
    {
        return Err(Error::Response);
    }
    if bucket.is_some_and(|bucket| bucket != listed) {
        return Err(Error::Submit(format!(
            "--oss names another bucket; this server lists oss://{listed}/"
        )));
    }
    Ok(value)
}
