//! The token that a provisioner gives its machines: the one supplied, or a scoped one
//! that is revoked when the command ends.
use crate::{Client, rented};
use serde_json::{Value, json};
use std::path::Path;

/// Revokes a minted token on drop. A supplied one is left alone.
pub(crate) struct ScopedToken<'a> {
    client: &'a Client,
    pub(crate) minted: Option<String>,
}

impl Drop for ScopedToken<'_> {
    fn drop(&mut self) {
        let Some(id) = self.minted.take() else {
            return;
        };
        rented::release(
            &format!("agent token {id}"),
            &format!("ml-exp agent token revoke {id}"),
            || match self.client.delete(&format!("/api/agents/tokens/{id}")) {
                Err(e) if e.http().is_none_or(|failure| failure.status != 404) => {
                    Err(e.to_string())
                }
                _ => Ok(()),
            },
        );
    }
}

/// Read `file`, then the variable `env`, and otherwise mint a token for `<kind>-*`
/// executors within `limits`. With `keep`, a minted token outlives the command.
pub(crate) fn resolve<'a>(
    client: &'a Client,
    file: Option<&Path>,
    env: &str,
    kind: &str,
    mut limits: Value,
    keep: bool,
) -> Result<(String, ScopedToken<'a>), String> {
    let supplied = |token| {
        let minted = None;
        Ok((token, ScopedToken { client, minted }))
    };
    if let Some(path) = file {
        let token = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read token file {}: {e}", path.display()))?;
        if token.trim().is_empty() {
            return Err(format!("token file {} is empty", path.display()));
        }
        return supplied(token.trim().to_owned());
    }
    if let Ok(token) = std::env::var(env) {
        if !token.trim().is_empty() {
            return supplied(token.trim().to_owned());
        }
    }
    limits["executor_prefix"] = json!(format!("{kind}-"));
    limits["ephemeral"] = json!(true);
    let reply = client
        .post("/api/agents/tokens", &limits)
        .map_err(|e| format!("failed to auto-mint scoped {kind}-* agent token: {e}"))?;
    let token = reply["token"]
        .as_str()
        .ok_or("server response missing agent token")?
        .to_owned();
    let minted = reply["token_id"]
        .as_str()
        .filter(|_| !keep)
        .map(str::to_owned);
    Ok((token, ScopedToken { client, minted }))
}
