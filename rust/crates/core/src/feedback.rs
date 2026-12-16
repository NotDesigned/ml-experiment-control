//! The only fields permitted to leave a reporting client.
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Report {
    pub kind: String,
    pub message: String,
    pub version: String,
    pub command: Option<String>,
    pub executor: Option<String>,
    pub run: Option<String>,
}
static KEY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)(?:--[\w-]*(?:token|secret|password|passwd|credential|proxy|api-key|access-key|authorization|cookie)[\w-]*\s+(?:"[^"]*"|'[^']*'|\S+)|(?:ml_exp_agt_|gh[pousr]_|github_pat_|sk-|LTAI|AKIA)[a-z0-9_-]{6,}|[a-z0-9_+/=-]{40,})"#).unwrap()
});
impl Report {
    pub fn sanitize(mut self, token: &str) -> Option<Self> {
        if !matches!(self.kind.as_str(), "bug" | "friction" | "suggestion")
            || !crate::distribution::version(&self.version)
            || self.version.len() > 32
            || self.message.len() > 8192
        {
            return None;
        }
        let text = crate::diagnostic::text(&self.message, token);
        self.message = KEY.replace_all(text.trim(), "[REDACTED]").into_owned();
        if self.message.is_empty() || self.message.contains("PRIVATE KEY-----") {
            return None;
        }
        for field in [&mut self.command, &mut self.executor, &mut self.run] {
            if let Some(s) = field {
                if (!token.is_empty() && s.contains(token)) || KEY.is_match(s) {
                    *field = None;
                }
            }
        }
        for v in [&self.command, &self.executor].into_iter().flatten() {
            crate::identity::validate_id(v).ok()?;
        }
        if let Some(run) = &self.run {
            if run.split('/').count() > 2 {
                return None;
            }
            for part in run.split('/') {
                crate::identity::validate_id(part).ok()?;
            }
        }
        Some(self)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn secrets_never_leave_client() {
        let r=Report{kind:"bug".into(),version:"0.37.0".into(),message:"bad --token abcdef password=abcdef Bearer abcdef https://abc:def@host/abc ml_exp_agt_abcdef raw-value".into(),executor:None,command:None,run:Some("raw-value".into())}.sanitize("raw-value").unwrap();
        assert!(r.run.is_none());
        for bad in ["abcdef", "host", "raw-value"] {
            assert!(!r.message.contains(bad));
        }
    }
}
