//! One level of a directory in the bucket. OSS refuses a V1 query signature for the
//! bucket itself ("V1 url signature is forbidden"), so these reads carry V4 headers:
//! <https://www.alibabacloud.com/help/en/oss/developer-reference/recommend-to-use-signature-version-4>.
use super::*;
use ml_exp_core::datasets::oss;
use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, percent_decode_str, utf8_percent_encode};

/// OSS lists at most this many names in one reply.
const PAGE: &str = "1000";
/// The largest reply of that many names, each of 1 KiB and percent-encoded.
const MAX_REPLY: u64 = 4 * 1024 * 1024;
const UNRESERVED: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'_')
    .remove(b'.')
    .remove(b'~');

#[derive(Debug, PartialEq, Eq)]
pub struct File {
    pub name: String,
    pub bytes: u64,
    pub modified: String,
}
/// Names are relative to the directory. `next` asks for the names after these.
#[derive(Debug, PartialEq, Eq)]
pub struct Listing {
    pub directories: Vec<String>,
    pub files: Vec<File>,
    pub next: Option<String>,
}

fn encode(value: &str) -> String {
    utf8_percent_encode(value, UNRESERVED).to_string()
}
fn elements<'a>(text: &'a str, name: &str) -> Vec<&'a str> {
    let close = format!("</{name}>");
    text.split(&format!("<{name}>"))
        .skip(1)
        .filter_map(|rest| rest.split_once(&close).map(|(value, _)| value.trim()))
        .collect()
}
/// OSS percent-encodes names on request, so none of them can hold markup.
fn decoded(value: &str) -> io::Result<String> {
    let spaces = value.replace('+', " ");
    percent_decode_str(&spaces)
        .decode_utf8()
        .map(|text| text.into_owned())
        .map_err(why!(invalid(), "an object name is not UTF-8"))
}
fn listing(text: &str, prefix: &str) -> io::Result<Listing> {
    // Half a reply would read as a smaller directory.
    if !text.trim_end().ends_with("</ListBucketResult>") {
        return Err(invalid());
    }
    let below = |encoded: &str| {
        let name = decoded(encoded)?;
        name.strip_prefix(prefix)
            .map(str::to_owned)
            .ok_or_else(invalid)
    };
    let field = |row: &str, name: &str| elements(row, name).first().copied().map(str::to_owned);
    let mut files = Vec::new();
    for row in elements(text, "Contents") {
        let name = below(&field(row, "Key").ok_or_else(invalid)?)?;
        // An empty object named like the directory only makes the directory visible.
        if name.is_empty() {
            continue;
        }
        files.push(File {
            name,
            bytes: field(row, "Size")
                .and_then(|size| size.parse().ok())
                .ok_or_else(invalid)?,
            modified: field(row, "LastModified").ok_or_else(invalid)?,
        });
    }
    let directories = elements(text, "CommonPrefixes")
        .into_iter()
        .map(|row| below(&field(row, "Prefix").ok_or_else(invalid)?))
        .collect::<io::Result<_>>()?;
    let next = match field(text, "IsTruncated").as_deref() {
        Some("false") => None,
        Some("true") => Some(field(text, "NextContinuationToken").ok_or_else(invalid)?),
        _ => return Err(invalid()),
    };
    Ok(Listing {
        directories,
        files,
        next,
    })
}

impl Store {
    pub fn bucket(&self) -> &str {
        &self.settings.bucket
    }
    /// The region of an OSS bucket. None for another provider, which nothing here reads.
    fn oss_region(&self) -> Option<&str> {
        if self.settings.provider != ObjectProvider::Oss {
            return None;
        }
        let host = self
            .settings
            .endpoint
            .strip_prefix("oss-")?
            .strip_suffix(".aliyuncs.com")?;
        Some(host.strip_suffix("-internal").unwrap_or(host))
    }
    /// The directories that may be listed. None when the store is not OSS.
    pub fn listing_roots(&self) -> Option<[String; 2]> {
        self.oss_region()?;
        oss::roots(&self.settings.prefix).ok()
    }

    fn signed_v4(
        &self,
        region: &str,
        query: &str,
        now: time::OffsetDateTime,
    ) -> io::Result<BTreeMap<&'static str, String>> {
        let mac = |key: &[u8], text: &str| -> io::Result<_> {
            let mut mac = Hmac::<Sha256>::new_from_slice(key)
                .map_err(why!(invalid(), "object store signing key rejected"))?;
            mac.update(text.as_bytes());
            Ok(mac.finalize().into_bytes())
        };
        let day = format!(
            "{:04}{:02}{:02}",
            now.year(),
            u8::from(now.month()),
            now.day()
        );
        let at = format!(
            "{day}T{:02}{:02}{:02}Z",
            now.hour(),
            now.minute(),
            now.second()
        );
        let mut headers = BTreeMap::from([
            ("x-oss-content-sha256", "UNSIGNED-PAYLOAD".to_owned()),
            ("x-oss-date", at.clone()),
        ]);
        if let Some(token) = &self.credentials.security_token {
            headers.insert("x-oss-security-token", token.clone());
        }
        let signed = headers
            .iter()
            .map(|(name, value)| format!("{name}:{value}"))
            .collect::<Vec<_>>()
            .join("\n");
        let canonical = format!(
            "GET\n/{}/\n{query}\n{signed}\n\n\nUNSIGNED-PAYLOAD",
            self.settings.bucket
        );
        let scope = format!("{day}/{region}/oss/aliyun_v4_request");
        let digest = format!("{:x}", Sha256::digest(canonical.as_bytes()));
        let secret = format!("aliyun_v4{}", self.credentials.access_key_secret);
        let mut key = mac(secret.as_bytes(), &day)?;
        for part in [region, "oss", "aliyun_v4_request"] {
            key = mac(&key, part)?;
        }
        let signature = mac(&key, &format!("OSS4-HMAC-SHA256\n{at}\n{scope}\n{digest}"))?;
        headers.insert(
            "authorization",
            format!(
                "OSS4-HMAC-SHA256 Credential={}/{scope},Signature={signature:x}",
                self.credentials.access_key_id
            ),
        );
        Ok(headers)
    }

    /// The directories and files right below `prefix`. No object is opened.
    pub fn list(&self, prefix: &str, page: Option<&str>) -> io::Result<Listing> {
        let region = self.oss_region().ok_or_else(invalid)?;
        let roots = oss::roots(&self.settings.prefix).map_err(why!(invalid()))?;
        if !oss::listable(prefix, &roots)
            || page.is_some_and(|token| {
                token.is_empty() || token.len() > 4096 || token.chars().any(char::is_control)
            })
        {
            return Err(invalid());
        }
        let mut query = BTreeMap::from([
            ("delimiter", "/"),
            ("encoding-type", "url"),
            ("list-type", "2"),
            ("max-keys", PAGE),
            ("prefix", prefix),
        ]);
        if let Some(token) = page {
            query.insert("continuation-token", token);
        }
        let query = query
            .iter()
            .map(|(name, value)| format!("{name}={}", encode(value)))
            .collect::<Vec<_>>()
            .join("&");
        let url = url::Url::parse(&format!("{}/?{query}", self.origin)).map_err(why!(invalid()))?;
        let mut request = self.http.get(url).timeout(Duration::from_secs(20));
        for (name, value) in self.signed_v4(region, &query, time::OffsetDateTime::now_utc())? {
            request = request.header(name, value);
        }
        let response = request
            .send()
            .map_err(|error| error.without_url())
            .map_err(why_chain!(invalid()))?;
        let status = response.status().as_u16();
        let mut text = String::new();
        response.take(MAX_REPLY + 1).read_to_string(&mut text)?;
        if status != 200 || text.len() as u64 > MAX_REPLY {
            let code = elements(&text, "Code").first().copied().unwrap_or("-");
            let cause = format!("object listing answered HTTP {status} {code:.64}");
            return Err(cause).map_err(why!(invalid()));
        }
        listing(&text, prefix)
    }
}

#[cfg(test)]
mod tests;
