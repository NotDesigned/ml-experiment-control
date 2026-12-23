//! Show or save the client settings.
use super::*;

pub(crate) fn handle(
    command: Config,
    settings: config::Settings,
    config: &Path,
    url: Option<&str>,
    proxy: Option<&str>,
) -> CommandResult {
    Ok(match command {
        Config::Show => Output::Json(settings.public()),
        Config::Set {
            token_file,
            project,
            executor,
            use_system_proxy,
        } => {
            if token_file.is_none()
                && project.is_none()
                && executor.is_none()
                && proxy.is_none()
                && use_system_proxy.is_none()
            {
                return Err(
                    "set --token-file, --project, --executor, --proxy or --use-system-proxy".into(),
                );
            }
            for id in [&project, &executor].into_iter().flatten() {
                ml_exp_core::identity::validate_id(id)?;
            }
            let project = project.or_else(|| settings.project.clone());
            let executor = executor.or_else(|| settings.executor.clone());
            let mut saved_proxy = settings.proxy.clone();
            let mut saved_use_system_proxy = settings.use_system_proxy;
            if let Some(raw_proxy) = proxy {
                match config::parse_proxy_override(raw_proxy)? {
                    config::ProxyPolicy::Direct => {
                        saved_proxy = None;
                        saved_use_system_proxy = false;
                    }
                    config::ProxyPolicy::System => {
                        saved_proxy = None;
                        saved_use_system_proxy = true;
                    }
                    config::ProxyPolicy::Explicit(url) => {
                        saved_proxy = Some(url);
                    }
                }
            }
            if let Some(flag) = use_system_proxy {
                saved_use_system_proxy = flag;
            }
            let mut settings = match token_file {
                Some(token_file) => {
                    let url = url.or(settings.url.as_deref()).ok_or("set --url")?;
                    credentials::settings_from_token_file(url, token_file)?
                }
                None => settings,
            };
            settings.project = project;
            settings.executor = executor;
            settings.proxy = saved_proxy;
            settings.use_system_proxy = saved_use_system_proxy;
            credentials::save_settings(&settings, config)?;
            Output::Json(settings.public())
        }
    })
}
