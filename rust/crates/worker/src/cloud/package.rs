//! The digest of a package.
use super::*;

pub fn package_sha(package: &Package) -> managed::Result<String> {
    package
        .validate()
        .map_err(|_| managed::Error::Configuration)?;
    Ok(helper::sha256_bytes(
        &serde_json::to_vec(package).map_err(|_| managed::Error::Configuration)?,
    ))
}
