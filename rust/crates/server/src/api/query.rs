//! Strict HTTP query-string parsing and filter types for read endpoints.
use super::*;

pub enum View {
    Run,
    Attempts,
    Show { attempt: String },
    Logs { attempt: String, query: LogQuery },
    Metrics { attempt: String, query: MetricQuery },
    Collection { attempt: String },
}
pub struct Query {
    pub project: String,
    pub run: String,
    pub view: View,
}

/// Strict query decoding preserves valid Unicode without lossy replacement.
/// All invalid values return static errors rather than echoing request content.
pub(crate) fn parameters(raw: Option<&str>) -> Result<Vec<(String, String)>, Error> {
    let raw = raw.unwrap_or("");
    if raw.len() > 64 * 1024 {
        return Err(error(
            414,
            "READ_QUERY_LIMIT",
            "experiment query is too large",
        ));
    }
    for component in raw.split(['&', '=']) {
        let bytes = component.as_bytes();
        let mut position = 0;
        while position < bytes.len() {
            if bytes[position] == b'%' {
                if position + 2 >= bytes.len()
                    || !bytes[position + 1].is_ascii_hexdigit()
                    || !bytes[position + 2].is_ascii_hexdigit()
                {
                    return Err(invalid_query());
                }
                position += 3;
            } else {
                position += 1;
            }
        }
        percent_encoding::percent_decode_str(component)
            .decode_utf8()
            .map_err(|_| invalid_query())?;
    }
    Ok(url::form_urlencoded::parse(raw.as_bytes())
        .into_owned()
        .collect())
}
pub(super) fn invalid_query() -> Error {
    error(422, "INVALID_READ_QUERY", "invalid experiment read query")
}
pub fn no_parameters(raw: Option<&str>) -> Result<(), Error> {
    if parameters(raw)?.is_empty() {
        Ok(())
    } else {
        Err(invalid_query())
    }
}
pub fn metric_query(raw: Option<&str>) -> Result<MetricQuery, Error> {
    let mut query = MetricQuery::default();
    let mut seen = std::collections::BTreeSet::new();
    let mut names = Vec::new();
    for (key, value) in parameters(raw)? {
        if key != "name" && !seen.insert(key.clone()) {
            return Err(invalid_query());
        }
        match key.as_str() {
            "max_points" => query.max_points = value.parse().map_err(|_| invalid_query())?,
            "name" => names.push(value),
            _ => return Err(invalid_query()),
        }
    }
    query.names = (!names.is_empty()).then_some(names);
    query.validate()?;
    Ok(query)
}
pub fn log_query(raw: Option<&str>) -> Result<LogQuery, Error> {
    let mut query = LogQuery::default();
    let mut seen = std::collections::BTreeSet::new();
    for (key, value) in parameters(raw)? {
        if !seen.insert(key.clone()) {
            return Err(invalid_query());
        }
        match key.as_str() {
            "stream" => {
                query.stream = match value.as_str() {
                    "both" => read_model::LogStream::Both,
                    "stdout" => read_model::LogStream::Stdout,
                    "stderr" => read_model::LogStream::Stderr,
                    _ => return Err(invalid_query()),
                }
            }
            "lines" => query.lines = value.parse().map_err(|_| invalid_query())?,
            "head" => {
                query.head = match value.as_str() {
                    "1" | "true" => true,
                    "0" | "false" => false,
                    _ => return Err(invalid_query()),
                }
            }
            _ => return Err(invalid_query()),
        }
    }
    query.validate()?;
    Ok(query)
}
pub fn exact_identity(identity: &str) -> Result<(String, String), Error> {
    let (run, attempt) = identity.rsplit_once("::").ok_or_else(invalid_query)?;
    validate_observation_id(run).map_err(|_| invalid_query())?;
    validate_attempt(attempt).map_err(|_| invalid_query())?;
    Ok((run.into(), attempt.into()))
}

pub struct ProjectRunsQuery {
    pub limit: usize,
    pub include_expired: bool,
    pub states: Option<BTreeSet<String>>,
    pub metrics: Vec<String>,
    pub prefix: Option<String>,
    pub group: Option<String>,
    pub executor: Option<String>,
    pub active_first: bool,
}

pub struct ActiveRunsQuery {
    pub limit: usize,
    pub include_expired: bool,
    pub states: Option<BTreeSet<String>>,
    pub all_states: bool,
    pub group: Option<String>,
    pub executor: Option<String>,
    pub project: Option<String>,
}

pub fn project_runs_query(raw: Option<&str>) -> Result<ProjectRunsQuery, Error> {
    let mut limit: usize = 30;
    let mut states: Option<BTreeSet<String>> = None;
    let mut include_expired = None;
    let mut metrics: Vec<String> = Vec::new();
    let mut prefix: Option<String> = None;
    let mut group: Option<String> = None;
    let mut executor: Option<String> = None;
    let mut active_first = false;
    let mut seen = BTreeSet::new();
    for (key, value) in parameters(raw)? {
        if key != "metric" && !seen.insert(key.clone()) {
            return Err(invalid_query());
        }
        match key.as_str() {
            "limit" => {
                limit = value.parse().map_err(|_| invalid_query())?;
                if !(1..=500).contains(&limit) {
                    return Err(invalid_query());
                }
            }
            "include_expired" => {
                include_expired = Some(match value.as_str() {
                    "1" | "true" => true,
                    "0" | "false" => false,
                    _ => return Err(invalid_query()),
                });
            }
            "state" => {
                let mut parsed = BTreeSet::new();
                for part in value.split(',').map(str::trim) {
                    if part.is_empty()
                        || part.len() > 32
                        || !part.bytes().all(|b| b.is_ascii_alphabetic() || b == b'_')
                    {
                        return Err(invalid_query());
                    }
                    parsed.insert(part.to_ascii_lowercase());
                }
                states = Some(parsed);
            }
            "metric" => {
                for part in value.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    if part.chars().count() > 128 || part.chars().any(|c| u32::from(c) < 32) {
                        return Err(invalid_query());
                    }
                    if !metrics.iter().any(|existing| existing == part) {
                        metrics.push(part.to_owned());
                    }
                }
                if metrics.len() > 16 {
                    return Err(invalid_query());
                }
            }
            "prefix" => {
                if value.is_empty()
                    || value.len() > 128
                    || !value
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
                {
                    return Err(invalid_query());
                }
                prefix = Some(value);
            }
            "group" => {
                validate_id(&value).map_err(|_| invalid_query())?;
                group = Some(value);
            }
            "executor" => {
                validate_id(&value).map_err(|_| invalid_query())?;
                executor = Some(value);
            }
            "active_first" => {
                active_first = matches!(value.as_str(), "1" | "true" | "TRUE" | "yes");
            }
            _ => return Err(invalid_query()),
        }
    }
    Ok(ProjectRunsQuery {
        limit,
        include_expired: include_expired
            .unwrap_or_else(|| states.as_ref().is_some_and(|s| s.contains("unconfirmed"))),
        states,
        metrics,
        prefix,
        group,
        executor,
        active_first,
    })
}

pub fn active_runs_query(raw: Option<&str>) -> Result<ActiveRunsQuery, Error> {
    let mut limit: usize = 50;
    let mut states: Option<BTreeSet<String>> = None;
    let mut include_expired = None;
    let mut all_states = false;
    let mut group: Option<String> = None;
    let mut executor: Option<String> = None;
    let mut project: Option<String> = None;
    let mut seen = BTreeSet::new();
    for (key, value) in parameters(raw)? {
        if !seen.insert(key.clone()) {
            return Err(invalid_query());
        }
        match key.as_str() {
            "limit" => {
                limit = value.parse().map_err(|_| invalid_query())?;
                if !(1..=500).contains(&limit) {
                    return Err(invalid_query());
                }
            }
            "include_expired" => {
                include_expired = Some(match value.as_str() {
                    "1" | "true" => true,
                    "0" | "false" => false,
                    _ => return Err(invalid_query()),
                });
            }
            "state" => {
                if value.eq_ignore_ascii_case("all") {
                    all_states = true;
                } else {
                    let mut parsed = BTreeSet::new();
                    for part in value.split(',').map(str::trim) {
                        if part.is_empty()
                            || part.len() > 32
                            || !part.bytes().all(|b| b.is_ascii_alphabetic() || b == b'_')
                        {
                            return Err(invalid_query());
                        }
                        parsed.insert(part.to_ascii_lowercase());
                    }
                    states = Some(parsed);
                }
            }
            "all_states" => {
                all_states = matches!(value.as_str(), "1" | "true");
            }
            "group" => {
                validate_id(&value).map_err(|_| invalid_query())?;
                group = Some(value);
            }
            "executor" => {
                validate_id(&value).map_err(|_| invalid_query())?;
                executor = Some(value);
            }
            "project" => {
                validate_id(&value).map_err(|_| invalid_query())?;
                project = Some(value);
            }
            _ => return Err(invalid_query()),
        }
    }
    Ok(ActiveRunsQuery {
        limit,
        include_expired: include_expired.unwrap_or_else(|| {
            all_states || states.as_ref().is_some_and(|s| s.contains("unconfirmed"))
        }),
        states,
        all_states,
        group,
        executor,
        project,
    })
}
