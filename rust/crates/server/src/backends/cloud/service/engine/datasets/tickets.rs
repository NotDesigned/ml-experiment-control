//! Download tickets and recorded part checksums.
use super::*;

impl Service {
    pub fn dataset_ticket(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        token: &str,
        asset: &str,
        part: u64,
    ) -> cloud::Result<Value> {
        let prepared = self.worker_authority(project, run, attempt, token)?;
        let package = prepared
            .execution
            .package()
            .map_err(why!(cloud::Error::evidence()))?;
        let definition = package
            .config
            .datasets
            .iter()
            .find(|m| m.receipt.asset_id == asset)
            .map(|m| &m.receipt.definition)
            .ok_or_else(cloud::Error::evidence)?;
        let saved = self
            .data_saved(project, &prepared.execution.backend_id, asset)?
            .filter(|s| s.archive_verified && s.state.definition == *definition)
            .ok_or_else(cloud::Error::evidence)?;
        self.data_read_ticket(project, &prepared.execution.backend_id, &saved, part)
    }
}

/// Keep the uploader's CRC-64 of a recorded part. One part has one set of bytes, so a
/// second, different CRC for it is a contradiction, never a replacement.
pub(super) fn record_crc(saved: &mut Saved, part: u64, crc64: u64) -> cloud::Result<()> {
    if *saved.part_crc64.entry(part).or_insert(crc64) != crc64 {
        return Err(cloud::Error::evidence());
    }
    Ok(())
}
