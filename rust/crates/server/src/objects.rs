//! Private object storage effects (`AlibabaOss` + `S3Compatible` AWS SigV4 for stores such
//! as Cloudflare R2). Large archives are immutable 16MiB objects; the API
//! retains receipts only, never payload files or full archive buffers.
//! A part sent to an S3 store carries its CRC-64 in a header that the ticket does not
//! sign, because the server does not know the value yet. AWS S3 refuses such a request.
use base64::{Engine, engine::general_purpose::STANDARD};
use hmac::{Hmac, Mac};
use ml_exp_core::{
    artifacts::ArchiveReceipt,
    multipart::{MAX_PARTS, PART_BYTES},
};
use serde::Deserialize;
use sha1::Sha1;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::{self, Read},
    path::Path,
    time::Duration,
};
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectProvider {
    #[default]
    #[serde(alias = "alibaba_oss")]
    Oss,
    #[serde(alias = "s3_compatible", alias = "r2", alias = "minio")]
    S3,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    #[serde(default)]
    pub provider: ObjectProvider,
    pub endpoint: String,
    pub bucket: String,
    pub prefix: String,
    pub credentials_file: std::path::PathBuf,
    /// S3 signing region (e.g. `"us-east-1"`, or `"auto"` for Cloudflare R2).
    #[serde(default)]
    pub region: Option<String>,
    /// Use path-style S3 URLs (`https://<endpoint>/<bucket>/<key>`) instead of virtual-hosted.
    #[serde(default)]
    pub path_style: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Credentials {
    access_key_id: String,
    access_key_secret: String,
    security_token: Option<String>,
}
pub struct Store {
    settings: Settings,
    /// `https://bucket.endpoint`, checked at open. Only a test points it elsewhere.
    origin: String,
    credentials: Credentials,
    http: reqwest::blocking::Client,
}
fn invalid() -> io::Error {
    io::Error::other("object store scope, credentials or response cannot be verified")
}
/// The store did not answer, or cannot now. This says nothing about an object, and the same
/// request may be sent again.
fn unanswered() -> io::Error {
    io::Error::new(
        io::ErrorKind::TimedOut,
        "object store did not answer; nothing is known about its objects",
    )
}
/// Whether the same request may succeed later.
pub fn may_pass(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::TimedOut
}
/// A status that the request does not expect.
fn unexpected(status: reqwest::StatusCode) -> io::Error {
    if ml_exp_core::retry::may_pass(status.as_u16()) {
        unanswered()
    } else {
        invalid()
    }
}
fn safe_component(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 255
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        && !matches!(s, "." | "..")
}
pub mod listing;
mod oss_import;
pub use oss_import::ObjectIdentity;

mod archive;
mod parts;
use archive::Reader;

pub fn parts(archive: &ArchiveReceipt) -> io::Result<u64> {
    let n = archive.bytes.div_ceil(PART_BYTES);
    if n == 0 || n > MAX_PARTS {
        return Err(invalid());
    }
    Ok(n)
}
impl Store {
    /// A real socket for tests of the signed requests. Configuration cannot reach this.
    #[doc(hidden)]
    pub fn redirect_for_tests(&mut self, origin: String) {
        self.origin = origin;
    }
    pub fn validate_import(&self, request: &ml_exp_core::datasets::oss::Import) -> io::Result<()> {
        request.bind(&self.settings.prefix).map_err(why!(invalid()))
    }
    pub fn open(settings: Settings) -> io::Result<Self> {
        let valid_host_chars = |s: &str| {
            !s.is_empty()
                && s.len() <= 253
                && !s.starts_with('.')
                && !s.ends_with('.')
                && !s.contains("..")
                && s.bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-.".contains(&b))
        };
        if !safe_component(&settings.bucket)
            || !settings.prefix.ends_with('/')
            || settings.prefix == "/"
            || settings
                .prefix
                .trim_end_matches('/')
                .split('/')
                .any(|v| !safe_component(v))
        {
            return Err(invalid());
        }
        let expected = match settings.provider {
            ObjectProvider::Oss => {
                let origin = format!("https://{}.{}", settings.bucket, settings.endpoint);
                let url = url::Url::parse(&origin).map_err(why!(invalid()))?;
                if !settings.endpoint.starts_with("oss-")
                    || !settings.endpoint.ends_with(".aliyuncs.com")
                    || !valid_host_chars(&settings.endpoint)
                    || url.host_str()
                        != Some(format!("{}.{}", settings.bucket, settings.endpoint).as_str())
                    || !settings.prefix.starts_with("users/")
                    || settings.prefix.split('/').count() < 4
                    || settings.path_style
                {
                    return Err(invalid());
                }
                origin
            }
            ObjectProvider::S3 => {
                if !valid_host_chars(&settings.endpoint)
                    || settings.endpoint == "localhost"
                    || settings.endpoint.starts_with("127.")
                {
                    return Err(invalid());
                }
                if let Some(region) = &settings.region {
                    if region.is_empty()
                        || region.len() > 64
                        || !region
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
                    {
                        return Err(invalid());
                    }
                }
                let origin = if settings.path_style {
                    format!("https://{}/{}", settings.endpoint, settings.bucket)
                } else {
                    format!("https://{}.{}", settings.bucket, settings.endpoint)
                };
                let url = url::Url::parse(&origin).map_err(why!(invalid()))?;
                let expected_host = if settings.path_style {
                    settings.endpoint.clone()
                } else {
                    format!("{}.{}", settings.bucket, settings.endpoint)
                };
                if url.host_str() != Some(expected_host.as_str()) {
                    return Err(invalid());
                }
                origin
            }
        };
        let bytes = ml_exp_io::read_private(Path::new(&settings.credentials_file), 16384, true)?;
        let credentials: Credentials = serde_json::from_value(serde_json::Value::Object(
            ml_exp_core::json::mapping(&bytes).map_err(why!(
                invalid(),
                "object store credentials are not one mapping"
            ))?,
        ))
        .map_err(why!(invalid(), "object store credentials schema invalid"))?;
        if credentials.access_key_id.is_empty()
            || credentials.access_key_secret.is_empty()
            || [&credentials.access_key_id, &credentials.access_key_secret]
                .iter()
                .any(|v| v.chars().any(char::is_control))
            || credentials
                .security_token
                .as_ref()
                .is_some_and(|s| s.is_empty() || s.chars().any(char::is_control))
        {
            return Err(invalid());
        }
        let http = reqwest::blocking::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(300))
            .build()
            .map_err(why!(invalid()))?;
        Ok(Self {
            origin: expected,
            settings,
            credentials,
            http,
        })
    }
    fn key(&self, archive: &ArchiveReceipt, part: u64) -> io::Result<String> {
        ml_exp_core::artifacts::validate_receipt(archive).map_err(why!(invalid()))?;
        if part >= parts(archive)? {
            return Err(invalid());
        }
        Ok(format!(
            "{}results/{}/{}/{}/{}/parts/{part:05}",
            self.settings.prefix,
            archive.project,
            archive.run_id,
            archive.attempt_id,
            archive.sha256
        ))
    }
    fn url(
        &self,
        method: &str,
        archive: &ArchiveReceipt,
        part: u64,
        expires: i64,
    ) -> io::Result<String> {
        self.signed_url(method, &self.key(archive, part)?, expires)
    }
    fn upload_headers(&self) -> serde_json::Value {
        match self.settings.provider {
            ObjectProvider::Oss => serde_json::json!({"x-oss-forbid-overwrite": "true"}),
            ObjectProvider::S3 => serde_json::json!({}),
        }
    }
    fn signed_url(&self, method: &str, key: &str, expires: i64) -> io::Result<String> {
        match self.settings.provider {
            ObjectProvider::Oss => self.signed_url_oss(method, key, expires, true),
            ObjectProvider::S3 => self.signed_url_s3(method, key, expires, 300),
        }
    }
    fn signed_url_oss(
        &self,
        method: &str,
        key: &str,
        expires: i64,
        forbid_overwrite_on_put: bool,
    ) -> io::Result<String> {
        let mut query = BTreeMap::new();
        if let Some(token) = &self.credentials.security_token {
            query.insert("security-token", token.clone());
        }
        let canonical_resource = format!(
            "/{}/{}{}",
            self.settings.bucket,
            key,
            query
                .get("security-token")
                .map(|t| format!("?security-token={t}"))
                .unwrap_or_default()
        );
        let headers = if method == "PUT" && forbid_overwrite_on_put {
            "x-oss-forbid-overwrite:true\n"
        } else {
            ""
        };
        let canonical = format!("{method}\n\n\n{expires}\n{headers}{canonical_resource}");
        let mut mac = Hmac::<Sha1>::new_from_slice(self.credentials.access_key_secret.as_bytes())
            .map_err(why!(invalid(), "object store signing key rejected"))?;
        mac.update(canonical.as_bytes());
        query.insert("OSSAccessKeyId", self.credentials.access_key_id.clone());
        query.insert("Expires", expires.to_string());
        query.insert("Signature", STANDARD.encode(mac.finalize().into_bytes()));
        let mut url =
            url::Url::parse(&format!("{}/{key}", self.origin)).map_err(why!(invalid()))?;
        url.query_pairs_mut().extend_pairs(query);
        Ok(url.into())
    }
    fn signed_url_s3(&self, method: &str, key: &str, expires: i64, ttl: i64) -> io::Result<String> {
        fn sigv4_encode(input: &str, encode_slash: bool) -> String {
            use std::fmt::Write;
            let mut out = String::with_capacity(input.len() + 16);
            for &b in input.as_bytes() {
                if b.is_ascii_alphanumeric()
                    || matches!(b, b'-' | b'_' | b'.' | b'~')
                    || (!encode_slash && b == b'/')
                {
                    out.push(b as char);
                } else {
                    let _ = write!(&mut out, "%{b:02X}");
                }
            }
            out
        }
        fn hmac_sha256(key: &[u8], data: &[u8]) -> io::Result<Vec<u8>> {
            let mut mac = Hmac::<Sha256>::new_from_slice(key)
                .map_err(why!(invalid(), "s3 signing key rejected"))?;
            mac.update(data);
            Ok(mac.finalize().into_bytes().to_vec())
        }
        let sign_unix = expires.checked_sub(ttl).ok_or_else(invalid)?;
        let dt = time::OffsetDateTime::from_unix_timestamp(sign_unix).map_err(why!(invalid()))?;
        let date_stamp = format!("{:04}{:02}{:02}", dt.year(), u8::from(dt.month()), dt.day());
        let amz_date = format!(
            "{date_stamp}T{:02}{:02}{:02}Z",
            dt.hour(),
            dt.minute(),
            dt.second()
        );
        let region = self.settings.region.as_deref().unwrap_or("auto");
        let base_url = url::Url::parse(&format!(
            "{}/{}",
            self.origin.trim_end_matches('/'),
            key.trim_start_matches('/')
        ))
        .map_err(why!(invalid()))?;
        let host = base_url.host_str().ok_or_else(invalid)?;
        let host_header = match base_url.port() {
            Some(port) => format!("{host}:{port}"),
            None => host.to_owned(),
        };
        let canonical_uri = sigv4_encode(base_url.path(), false);
        let scope = format!("{date_stamp}/{region}/s3/aws4_request");
        let credential = format!("{}/{scope}", self.credentials.access_key_id);
        let mut params: Vec<(&str, String)> = vec![
            ("X-Amz-Algorithm", "AWS4-HMAC-SHA256".into()),
            ("X-Amz-Credential", credential),
            ("X-Amz-Date", amz_date.clone()),
            ("X-Amz-Expires", ttl.to_string()),
        ];
        if let Some(token) = &self.credentials.security_token {
            params.push(("X-Amz-Security-Token", token.clone()));
        }
        params.push(("X-Amz-SignedHeaders", "host".into()));
        params.sort_by(|a, b| a.0.cmp(b.0));
        let canonical_qs = params
            .iter()
            .map(|(k, v)| format!("{}={}", sigv4_encode(k, true), sigv4_encode(v, true)))
            .collect::<Vec<_>>()
            .join("&");
        let canonical_headers = format!("host:{}\n", host_header.to_ascii_lowercase());
        let canonical_req = format!(
            "{method}\n{canonical_uri}\n{canonical_qs}\n{canonical_headers}\nhost\nUNSIGNED-PAYLOAD"
        );
        let req_hash = format!("{:x}", Sha256::digest(canonical_req.as_bytes()));
        let string_to_sign = format!("AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{req_hash}");
        let k_secret = format!("AWS4{}", self.credentials.access_key_secret);
        let k_date = hmac_sha256(k_secret.as_bytes(), date_stamp.as_bytes())?;
        let k_region = hmac_sha256(&k_date, region.as_bytes())?;
        let k_service = hmac_sha256(&k_region, b"s3")?;
        let k_signing = hmac_sha256(&k_service, b"aws4_request")?;
        let sig_bytes = hmac_sha256(&k_signing, string_to_sign.as_bytes())?;
        let mut sig_hex = String::with_capacity(64);
        for b in sig_bytes {
            use std::fmt::Write;
            let _ = write!(&mut sig_hex, "{b:02x}");
        }
        Ok(format!(
            "{}://{}{}?{canonical_qs}&X-Amz-Signature={sig_hex}",
            base_url.scheme(),
            host_header,
            base_url.path()
        ))
    }
    pub fn ticket(
        &self,
        archive: &ArchiveReceipt,
        part: u64,
        upload: bool,
        now: i64,
    ) -> io::Result<serde_json::Value> {
        if part >= parts(archive)? {
            return Err(invalid());
        }
        let bytes =
            (archive.bytes - part.checked_mul(PART_BYTES).ok_or_else(invalid)?).min(PART_BYTES);
        Ok(
            serde_json::json!({"url":self.url(if upload{"PUT"}else{"GET"},archive,part,now.checked_add(300).ok_or_else(invalid)?)?,"part":part,"bytes":bytes,
            "headers":if upload{self.upload_headers()}else{serde_json::json!({})},"expires_in_seconds":300}),
        )
    }
}

#[cfg(test)]
mod tests;
