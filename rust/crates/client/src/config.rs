//! Pure configuration and connection decisions. Files and environment are inputs,
//! never read here. Credential-bearing types intentionally do not implement Debug.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use url::Url;

use crate::Error;

pub fn normalize_url(value: &str) -> Result<String, Error> {
    if value.chars().any(|c| c.is_whitespace() || c.is_control()) || value.len() > 8192 {
        return Err(Error::Url);
    }
    // Even an empty userinfo component is forbidden; URL normalization may
    // otherwise erase the bare '@' before username/password can be inspected.
    if value
        .split_once("://")
        .and_then(|(_, rest)| rest.split(['/', '\\', '?', '#']).next())
        .is_some_and(|authority| authority.contains('@'))
    {
        return Err(Error::Url);
    }
    let url = Url::parse(value).map_err(|_| Error::Url)?;
    let loopback = url.host_str().is_some_and(|h| {
        h == "localhost"
            || h.trim_matches(['[', ']'])
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback())
    });
    if url.host().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || !(url.scheme() == "https" || url.scheme() == "http" && loopback)
    {
        return Err(Error::Url);
    }
    Ok(url.to_string().trim_end_matches('/').to_owned())
}

pub(crate) fn validate_token(token: &str) -> Result<(), Error> {
    ml_exp_core::auth::validate_bearer(token, 1, 8192).map_err(|_| Error::Token)
}

/// Explicit outbound proxy policy for API and self-update requests.
/// Signed object-storage transfers (OSS) always connect directly.
#[derive(Clone, PartialEq, Eq, Default)]
pub enum ProxyPolicy {
    /// Ignore ambient system/environment proxies (default).
    #[default]
    Direct,
    /// Route API and update traffic through one validated proxy URL
    /// (`http://`, `https://`, `socks5://`, `socks5h://`).
    Explicit(String),
    /// Opt in to standard environment proxy variables (`HTTPS_PROXY`,
    /// `HTTP_PROXY`, `ALL_PROXY`, `NO_PROXY`).
    System,
}

impl std::fmt::Debug for ProxyPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Direct => f.write_str("ProxyPolicy::Direct"),
            Self::System => f.write_str("ProxyPolicy::System"),
            Self::Explicit(url) => f
                .debug_tuple("ProxyPolicy::Explicit")
                .field(&redact_proxy_url(url))
                .finish(),
        }
    }
}

pub fn validate_proxy_url(value: &str) -> Result<String, Error> {
    if value.is_empty()
        || value.len() > 8192
        || value.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(Error::Proxy);
    }
    let url = Url::parse(value).map_err(|_| Error::Proxy)?;
    if !matches!(url.scheme(), "http" | "https" | "socks5" | "socks5h")
        || url.host().is_none()
        || url.query().is_some()
        || url.fragment().is_some()
        || !matches!(url.path(), "" | "/")
    {
        return Err(Error::Proxy);
    }
    Ok(url.to_string().trim_end_matches('/').to_owned())
}

pub fn parse_proxy_override(value: &str) -> Result<ProxyPolicy, Error> {
    let trimmed = value.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("direct")
        || trimmed.eq_ignore_ascii_case("none")
    {
        return Ok(ProxyPolicy::Direct);
    }
    if trimmed.eq_ignore_ascii_case("system") {
        return Ok(ProxyPolicy::System);
    }
    validate_proxy_url(trimmed).map(ProxyPolicy::Explicit)
}

pub fn redact_proxy_url(value: &str) -> String {
    let Ok(mut url) = Url::parse(value) else {
        return "<invalid-proxy>".to_owned();
    };
    if url.password().is_some() {
        let _ = url.set_password(Some("***"));
    } else if !url.username().is_empty() {
        let _ = url.set_username("***");
    }
    url.to_string().trim_end_matches('/').to_owned()
}

pub fn parse_bool_env(value: &str) -> Result<bool, Error> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(Error::Proxy),
    }
}

pub fn default_config_path(xdg_config_home: Option<&Path>, home: Option<&Path>) -> PathBuf {
    xdg_config_home
        .map(Path::to_path_buf)
        .unwrap_or_else(|| home.unwrap_or(Path::new("")).join(".config"))
        .join("ml-exp/client.json")
}

/// A selected credential, not yet loaded from disk. Never formatted or serialized.
pub enum TokenSource {
    Inline(String),
    File(PathBuf),
}

/// The result of pure precedence and URL-binding checks. Constructing this plan
/// does not establish a connection or require a referenced token file to exist.
pub struct ConnectionPlan {
    pub base_url: String,
    pub token_source: TokenSource,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_file: Option<PathBuf>,
    /// Used by `submit` when no `--project` is given.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// Used by `submit` when no `--executor` is given.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub executor: Option<String>,
    /// Optional explicit proxy URL (`http://`, `https://`, `socks5://`, `socks5h://`)
    /// for API and `ml-exp update` requests.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proxy: Option<String>,
    /// Opt in to ambient system/environment proxies (`HTTPS_PROXY`, `HTTP_PROXY`,
    /// `ALL_PROXY`, `NO_PROXY`) when no explicit proxy URL is set.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub use_system_proxy: bool,
}

impl Settings {
    /// Pure constructor. The credential I/O boundary verifies and canonicalizes
    /// token files before this reference is saved by the CLI.
    pub fn from_token_reference(url: &str, token_file: PathBuf) -> Result<Self, Error> {
        Ok(Self {
            url: Some(normalize_url(url)?),
            token_file: Some(token_file),
            ..Self::default()
        })
    }

    fn validate(&self) -> Result<(), Error> {
        if let Some(url) = &self.url {
            normalize_url(url)?;
        }
        if let Some(proxy) = &self.proxy {
            validate_proxy_url(proxy)?;
        }
        if self.token_file.is_some() && self.url.is_none() {
            return Err(Error::Config);
        }
        Ok(())
    }

    pub fn from_json(bytes: &[u8]) -> Result<Self, Error> {
        let settings: Self = serde_json::from_slice(bytes).map_err(|_| Error::Config)?;
        settings.validate()?;
        Ok(settings)
    }

    pub fn to_private_json(&self) -> Result<Vec<u8>, Error> {
        self.validate()?;
        serde_json::to_vec_pretty(self).map_err(|_| Error::Config)
    }

    pub fn public(&self) -> serde_json::Value {
        let mut value = serde_json::json!({"url":self.url, "token_configured": self.token_file.is_some(), "token_file":self.token_file});
        if let Some(project) = &self.project {
            value["project"] = project.as_str().into();
        }
        if let Some(executor) = &self.executor {
            value["executor"] = executor.as_str().into();
        }
        if let Some(proxy) = &self.proxy {
            value["proxy"] = redact_proxy_url(proxy).into();
        }
        if self.use_system_proxy {
            value["use_system_proxy"] = true.into();
        }
        value
    }

    /// Resolve effective proxy policy for API and self-update requests.
    /// Precedence:
    /// 1. Explicit `--proxy` / `ML_EXPD_PROXY` (`direct`/`none`, `system`, or URL)
    /// 2. Explicit `ML_EXPD_USE_SYSTEM_PROXY` (`true`/`false`)
    /// 3. Saved `settings.proxy` URL
    /// 4. Saved `settings.use_system_proxy`
    /// 5. Direct (`.no_proxy()`, default)
    pub fn resolve_proxy(
        &self,
        cli_or_env_proxy: Option<&str>,
        env_use_system_proxy: Option<bool>,
    ) -> Result<ProxyPolicy, Error> {
        if let Some(raw) = cli_or_env_proxy {
            return parse_proxy_override(raw);
        }
        if let Some(true) = env_use_system_proxy {
            return Ok(ProxyPolicy::System);
        }
        if let Some(proxy) = &self.proxy {
            return Ok(ProxyPolicy::Explicit(validate_proxy_url(proxy)?));
        }
        if env_use_system_proxy == Some(false) {
            return Ok(ProxyPolicy::Direct);
        }
        if self.use_system_proxy {
            return Ok(ProxyPolicy::System);
        }
        Ok(ProxyPolicy::Direct)
    }

    /// Explicit environment candidates are supplied by the shell. A saved token
    /// file stays bound to its normalized URL; an explicit token overrides it.
    pub fn resolve(
        &self,
        selected_url: Option<&str>,
        env_token: Option<&str>,
        env_file: Option<&Path>,
    ) -> Result<ConnectionPlan, Error> {
        self.validate()?;
        let base_url = normalize_url(selected_url.or(self.url.as_deref()).ok_or(Error::Url)?)?;
        if env_token.is_some() && env_file.is_some() {
            return Err(Error::Token);
        }
        let token_source = if let Some(token) = env_token {
            validate_token(token)?;
            TokenSource::Inline(token.to_owned())
        } else if let Some(path) = env_file {
            TokenSource::File(path.to_path_buf())
        } else if let Some(path) = &self.token_file {
            if self
                .url
                .as_deref()
                .map(normalize_url)
                .transpose()?
                .as_deref()
                != Some(&base_url)
            {
                return Err(Error::CredentialScope);
            }
            TokenSource::File(path.clone())
        } else {
            return Err(Error::Token);
        };
        Ok(ConnectionPlan {
            base_url,
            token_source,
        })
    }
}

/// Preserve the origin and configured API prefix before the transport sees a URL.
pub fn api_url(base: &str, path: &str) -> Result<Url, Error> {
    if !path.starts_with("/api/")
        || path.contains(['\\', '#'])
        || path.chars().any(char::is_control)
    {
        return Err(Error::Path);
    }
    let base = normalize_url(base)?;
    let endpoint = Url::parse(&format!("{base}{path}")).map_err(|_| Error::Path)?;
    let prefix = format!(
        "{}/api/",
        Url::parse(&base)
            .map_err(|_| Error::Url)?
            .path()
            .trim_end_matches('/')
    );
    if !endpoint.path().starts_with(&prefix) {
        return Err(Error::Path);
    }
    Ok(endpoint)
}

#[cfg(test)]
pub(crate) use tests::synthetic_connection;

#[cfg(test)]
mod tests;
