//! Part arithmetic and part records for resumable archive uploads.
use serde::{Deserialize, Serialize};

/// Every archive part is this size except a shorter final one.
pub const PART_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_PARTS: u64 = 65_536;

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("multipart upload exceeds its limit")]
    Limit,
    #[error("invalid multipart upload part number")]
    PartNumber,
}
pub type Result<T> = std::result::Result<T, Error>;

/// Return the number of parts for one archive and reject a size that cannot
/// be represented in `MAX_PARTS`.
pub fn part_count(size: u64) -> Result<u64> {
    if size == 0 {
        return Err(Error::Limit);
    }
    let count = size.div_ceil(PART_BYTES);
    if count > MAX_PARTS {
        return Err(Error::Limit);
    }
    Ok(count)
}

/// Return the exact expected bytes for a zero-based part number.
pub fn part_size(size: u64, number: u64) -> Result<u64> {
    let count = part_count(size)?;
    if number >= count {
        return Err(Error::PartNumber);
    }
    Ok(std::cmp::min(PART_BYTES, size - number * PART_BYTES))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartRecord {
    pub sha256: String,
    pub bytes: u64,
}

/// Supported presigned direct-transfer object storage protocols.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectTicketKind {
    /// Alibaba Cloud OSS V1 presigned URL (`*.aliyuncs.com`, `x-oss-forbid-overwrite: true` on PUT).
    AlibabaOss,
    /// S3-compatible AWS SigV4 presigned URL (`X-Amz-Algorithm=AWS4-HMAC-SHA256`, 64-hex `X-Amz-Signature`).
    S3SigV4,
}

/// Validate a presigned HTTPS object-store URL (and optional `PUT` ticket `headers`) for
/// either Alibaba Cloud OSS or any S3-compatible store (AWS S3, Cloudflare R2, MinIO, etc.).
///
/// Rejects non-HTTPS schemes, non-443 ports, userinfo, fragments, loopback hosts,
/// non-`.aliyuncs.com` hosts when using OSS V1 signatures, and malformed SigV4 parameters.
pub fn classify_presigned_object_url(
    scheme: &str,
    port: Option<u16>,
    has_userinfo: bool,
    has_fragment: bool,
    host: Option<&str>,
    query: Option<&str>,
    upload_headers: Option<&serde_json::Value>,
) -> Option<ObjectTicketKind> {
    if scheme != "https" || port != Some(443) || has_userinfo || has_fragment {
        return None;
    }
    let host = host?.trim();
    if host.is_empty()
        || host.eq_ignore_ascii_case("localhost")
        || host.starts_with("127.")
        || host == "::1"
        || host == "[::1]"
    {
        return None;
    }
    let q = query.unwrap_or("");
    let mut is_sigv4 = false;
    let mut has_cred = false;
    let mut has_date = false;
    let mut has_exp = false;
    let mut has_signed_hdrs = false;
    let mut has_valid_sig = false;
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            match k {
                "X-Amz-Algorithm" if v == "AWS4-HMAC-SHA256" => is_sigv4 = true,
                "X-Amz-Credential" if !v.is_empty() => has_cred = true,
                "X-Amz-Date" if !v.is_empty() => has_date = true,
                "X-Amz-Expires" if !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()) => {
                    has_exp = true;
                }
                "X-Amz-SignedHeaders" if !v.is_empty() => has_signed_hdrs = true,
                "X-Amz-Signature" if v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit()) => {
                    has_valid_sig = true;
                }
                _ => {}
            }
        }
    }
    if is_sigv4 {
        if !(has_cred && has_date && has_exp && has_signed_hdrs && has_valid_sig) {
            return None;
        }
        if let Some(hdrs) = upload_headers {
            let ok = hdrs.as_object().is_some_and(|map| {
                map.is_empty()
                    || (map.len() == 1
                        && map
                            .iter()
                            .all(|(k, v)| k.eq_ignore_ascii_case("if-none-match") && v == "*"))
            });
            if !ok {
                return None;
            }
        }
        return Some(ObjectTicketKind::S3SigV4);
    }
    if !host.ends_with(".aliyuncs.com") {
        return None;
    }
    if let Some(hdrs) = upload_headers {
        if *hdrs != serde_json::json!({"x-oss-forbid-overwrite": "true"}) {
            return None;
        }
    }
    Some(ObjectTicketKind::AlibabaOss)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn part_arithmetic_uses_zero_based_final_short_part() {
        let size = 2 * PART_BYTES + 2;
        assert_eq!(part_count(2 * PART_BYTES).unwrap(), 2);
        assert_eq!(part_size(size, 0).unwrap(), PART_BYTES);
        assert_eq!(part_size(size, 1).unwrap(), PART_BYTES);
        assert_eq!(part_size(size, 2).unwrap(), 2);
        assert_eq!(part_size(size, 3), Err(Error::PartNumber));
        assert_eq!(part_count(0), Err(Error::Limit));
        assert_eq!(part_count(MAX_PARTS * PART_BYTES).unwrap(), MAX_PARTS);
        assert_eq!(part_count(MAX_PARTS * PART_BYTES + 1), Err(Error::Limit));
    }

    #[test]
    fn presigned_object_url_classifier_accepts_oss_and_sigv4_and_rejects_spoofs() {
        let oss_hdr = serde_json::json!({"x-oss-forbid-overwrite": "true"});
        let empty_hdr = serde_json::json!({});
        assert_eq!(
            classify_presigned_object_url(
                "https",
                Some(443),
                false,
                false,
                Some("bucket.oss-us-southeast-1.aliyuncs.com"),
                Some("Signature=abc"),
                Some(&oss_hdr),
            ),
            Some(ObjectTicketKind::AlibabaOss)
        );
        // Non-aliyuncs host without full SigV4 parameters is rejected!
        assert_eq!(
            classify_presigned_object_url(
                "https",
                Some(443),
                false,
                false,
                Some("bucket.example.com"),
                Some("Signature=abc"),
                Some(&oss_hdr),
            ),
            None
        );
        let sig = "a".repeat(64);
        let sigv4_q = format!(
            "X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIA%2F20261211%2Fauto%2Fs3%2Faws4_request&X-Amz-Date=20261211T060000Z&X-Amz-Expires=300&X-Amz-SignedHeaders=host&X-Amz-Signature={sig}"
        );
        for host in [
            "bucket.acc.r2.cloudflarestorage.com",
            "bucket.s3.us-east-1.amazonaws.com",
            "s3.minio.example.org",
        ] {
            assert_eq!(
                classify_presigned_object_url(
                    "https",
                    Some(443),
                    false,
                    false,
                    Some(host),
                    Some(&sigv4_q),
                    Some(&empty_hdr),
                ),
                Some(ObjectTicketKind::S3SigV4)
            );
        }
        // Loopback or HTTP is always rejected even with SigV4.
        assert_eq!(
            classify_presigned_object_url(
                "http",
                Some(443),
                false,
                false,
                Some("bucket.s3.us-east-1.amazonaws.com"),
                Some(&sigv4_q),
                Some(&empty_hdr),
            ),
            None
        );
        assert_eq!(
            classify_presigned_object_url(
                "https",
                Some(443),
                false,
                false,
                Some("127.0.0.1"),
                Some(&sigv4_q),
                Some(&empty_hdr),
            ),
            None
        );
    }
}
