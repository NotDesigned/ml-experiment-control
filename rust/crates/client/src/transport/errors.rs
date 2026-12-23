//! Errors and version advice in HTTP responses.
use super::*;

pub(super) fn http_error(
    status: u16,
    headers: &reqwest::header::HeaderMap,
    body: &[u8],
    token: &str,
    now: i64,
    version: Option<&str>,
) -> Error {
    let get = |key: &str| headers.get(key).and_then(|value| value.to_str().ok());
    let mut failure = ml_exp_core::diagnostic::HttpFailure::from_response(
        status,
        get("X-ML-Expd-Error-Code"),
        get("Retry-After"),
        body,
        token,
        now,
    );
    // The guard attaches compatibility metadata independently of the HTTP cause.
    failure.version_warning = version.and_then(|v| version_warning(headers, v, token));
    Error::Http(Box::new(failure))
}

pub(super) fn version_warning(
    headers: &reqwest::header::HeaderMap,
    version: &str,
    token: &str,
) -> Option<String> {
    let single = |key: &str| {
        let mut values = headers.get_all(key).into_iter();
        let value = values.next()?.to_str().ok()?;
        values.next().is_none().then_some(value)
    };
    let min = single("x-ml-exp-client-min")?;
    let max = single("x-ml-exp-client-max")?;
    let warning = incompatible_version(version, min, max)?;
    (token.is_empty() || !warning.contains(token)).then_some(warning)
}

pub(super) fn incompatible_version(version: &str, min: &str, max: &str) -> Option<String> {
    use crate::update::parse_semver;
    let low = parse_semver(min)?;
    let high = parse_semver(max)?;
    if low > high || (low..=high).contains(&parse_semver(version)?) {
        return None;
    }
    Some(format!(
        "Client {version} outside server range {min}..={max}. Run ml-exp update --version {max} before continuing."
    ))
}
