//! Create, refresh, stop and expire a debug machine.
use super::*;

impl Service {
    pub(super) fn debug_effect(
        &self,
        saved: &mut Saved,
        label: &str,
        client: &Client,
        request: ml_exp_core::cloud::Request,
    ) -> cloud::Result<Option<Value>> {
        if saved.claims.contains(label) {
            return Ok(None);
        }
        saved.claims.insert(label.into());
        self.debug_save(saved)?;
        let result = self.debug_call(saved, client, &request);
        if label == "create"
            && matches!(
                request.endpoint,
                ml_exp_core::cloud::Endpoint::Pai {
                    product: ml_exp_core::cloud::Product::PaiDsw,
                    ..
                }
            )
        {
            if let Err(error) = &result {
                if let Some(rejection) = CreateRejection::from_error(error) {
                    saved.create_rejection = Some(rejection);
                    saved.terminal = true;
                    saved.network_clean = true;
                    self.debug_save(saved)?;
                }
            }
        }
        result.map(Some)
    }

    pub fn debug_refresh(&self, id: &str, now: &str) -> cloud::Result<Value> {
        let _lock = self.lock("debug.debug_refresh")?;
        let mut saved = self.debug_load(id)?;
        if saved.deleted {
            return Ok(Self::debug_view(&saved));
        }
        if saved.create_rejection.is_some() {
            if saved.delete_requested {
                saved.deleted = true;
                self.debug_save(&saved)?;
            }
            return Ok(Self::debug_view(&saved));
        }
        let runtime = self
            .debug
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?;
        let (profile, client) = &runtime.profiles[&saved.recipe.request.profile];
        let timestamp =
            time::OffsetDateTime::parse(now, &time::format_description::well_known::Rfc3339)
                .map_err(why!(cloud::Error::configuration()))?
                .unix_timestamp();
        if timestamp >= saved.recipe.expires_at {
            saved.stop_requested = true;
            self.debug_save(&saved)?;
        }
        let result = (|| {
            let mut value = Self::debug_lookup(profile, client, &saved)?;
            if value.is_none() {
                if saved.delete_requested
                    && saved.claims.contains("delete")
                    && saved.provider_id.is_some()
                {
                    saved.deleted = true;
                    saved.network_clean = true;
                    saved.connection = None;
                    return Ok(());
                }
                if saved.provider_id.is_some() || saved.claims.contains("create") {
                    return Err(cloud::Error {
                        code: "DEBUG_CREATE_UNCERTAIN".into(),
                        http_status: None,
                        uncertain: true,
                    });
                }
                if saved.stop_requested {
                    saved.terminal = true;
                    saved.network_clean = true;
                    return Ok(());
                }
                let create = profile
                    .create(&saved.recipe)
                    .map_err(why!(cloud::Error::configuration()))?;
                let response = self.debug_effect(&mut saved, "create", client, create)?;
                if let Some(id) = response.as_ref().and_then(|v| v["InstanceId"].as_str()) {
                    ml_exp_core::identity::validate_id(id)
                        .map_err(why!(cloud::Error::evidence()))?;
                    saved.provider_id = Some(id.into());
                    self.debug_save(&saved)?;
                }
                value = Self::debug_lookup(profile, client, &saved)?;
            }
            let Some(value) = value else {
                return Err(cloud::Error {
                    code: "DEBUG_CREATE_UNCERTAIN".into(),
                    http_status: None,
                    uncertain: true,
                });
            };
            saved.provider_id = Some(
                profile
                    .checked(&saved.recipe, saved.provider_id.as_deref(), &value)
                    .map_err(why!(cloud::Error::evidence()))?,
            );
            self.debug_save(&saved)?;
            let provider_id = saved
                .provider_id
                .clone()
                .ok_or_else(cloud::Error::evidence)?;
            saved.terminal = profile.terminal(&value);
            saved.provider_state = Some(
                profile
                    .provider_state(&value)
                    .map_err(why!(cloud::Error::evidence()))?
                    .into(),
            );
            if saved.terminal && saved.provider_message.is_none() {
                // Diagnostic reads are advisory. Failure to read them must not
                // turn a known provider outcome into an uncertain submission
                // or prevent stopping/deleting this exact owned instance.
                saved.provider_message = profile
                    .lifecycle(&saved.recipe, &provider_id)
                    .ok()
                    .and_then(|r| client.call(&r, &AtomicBool::new(false)).ok())
                    .and_then(|v| {
                        domain::lifecycle_reason(&v, saved.provider_state.as_deref()?)
                            .ok()
                            .flatten()
                            .and_then(|s| client.observation_message(s))
                    });
            }
            if saved.stop_requested || saved.terminal {
                saved.connection = None;
                if !saved.terminal {
                    // Stop is idempotent and always rechecks this exact instance.
                    let request = profile
                        .stop(&saved.recipe, &provider_id, false)
                        .map_err(why!(cloud::Error::configuration()))?;
                    self.debug_call(&mut saved, client, &request)?;
                }
                if saved.delete_requested && saved.terminal {
                    saved.claims.insert("delete".into());
                    self.debug_save(&saved)?;
                    let request = profile
                        .stop(&saved.recipe, &provider_id, true)
                        .map_err(why!(cloud::Error::configuration()))?;
                    self.debug_call(&mut saved, client, &request)?;
                    if Self::debug_lookup(profile, client, &saved)?.is_none() {
                        saved.deleted = true;
                    }
                }
            } else {
                match profile {
                    domain::Profile::PaiDsw { .. } => {
                        client.call(
                            &profile
                                .timer(&saved.recipe, &provider_id, timestamp)
                                .map_err(why!(cloud::Error::configuration()))?,
                            &AtomicBool::new(false),
                        )?;
                        let mut timer = profile
                            .get(&saved.recipe, Some(&provider_id))
                            .map_err(why!(cloud::Error::configuration()))?;
                        timer.path.push_str("/shutdowntimer");
                        timer.action = "GetInstanceShutdownTimer".into();
                        let response = client.call(&timer, &AtomicBool::new(false))?;
                        if response["InstanceId"] != provider_id
                            || response["Success"] != true
                            || !response["RemainingTimeInMs"].as_i64().is_some_and(|n| {
                                n > 0 && n <= (saved.recipe.expires_at - timestamp).max(1) * 1000
                            })
                        {
                            return Err(cloud::Error::evidence());
                        }
                        saved.connection = profile.connection(&value);
                    }
                }
            }
            Ok(())
        })();
        saved.observed_at = Some(now.into());
        saved.diagnostic = result.err().map(|e| e.code);
        self.debug_save(&saved)?;
        Ok(Self::debug_view(&saved))
    }

    pub fn debug_stop(
        &self,
        id: &str,
        confirmation: &str,
        delete: bool,
        now: &str,
    ) -> cloud::Result<Value> {
        if confirmation != format!("{} {id}", if delete { "DELETE" } else { "STOP" }) {
            return Err(cloud::Error::configuration());
        }
        let lock = self.lock("debug.debug_stop")?;
        let mut saved = self.debug_load(id)?;
        saved.stop_requested = true;
        saved.delete_requested |= delete;
        self.debug_save(&saved)?;
        drop(lock);
        self.debug_refresh(id, now)
    }

    pub fn debug_expire(&self, now: &str) -> cloud::Result<()> {
        if !self.has_debug() {
            return Ok(());
        }
        let timestamp =
            time::OffsetDateTime::parse(now, &time::format_description::well_known::Rfc3339)
                .map_err(why!(cloud::Error::configuration()))?
                .unix_timestamp();
        for saved in self
            .debug_records()?
            .into_iter()
            .filter(|r| r.needs_refresh(timestamp))
            .take(16)
        {
            self.debug_refresh(&saved.recipe.identity, now)?;
        }
        Ok(())
    }
}
