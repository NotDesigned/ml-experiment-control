//! Offline migrations and initialization, and opening the configured API.
use super::*;

/// Run the one requested initialization, if any.
pub(super) fn initialize(args: &Args) -> Option<std::process::ExitCode> {
    if let Some(path) = &args.initialize_registry {
        return Some(match ml_exp_server::read_config::initialize(path) {
            Ok(workspace) => {
                println!("{workspace}");
                std::process::ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("{error}");
                std::process::ExitCode::FAILURE
            }
        });
    }
    if args.initialize_administration {
        let result =
            ml_exp_server::read_config::load(args.read_config.as_deref().expect("required config"))
                .map_err(|_| "invalid read configuration".to_string())
                .and_then(|settings| {
                    ml_exp_server::administration::Service::initialize(&settings)
                        .map_err(|e| e.to_string())
                });
        return Some(match result {
            Ok(()) => {
                println!("administration namespace initialized; no payload removed");
                std::process::ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("{error}");
                std::process::ExitCode::FAILURE
            }
        });
    }
    if args.initialize_project_lifecycle {
        return Some(
            match initialize_lifecycle(args.read_config.as_deref().expect("required config")) {
                Ok(()) => {
                    println!("project lifecycle initialized; research files and jobs unchanged");
                    std::process::ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("{error}");
                    std::process::ExitCode::FAILURE
                }
            },
        );
    }
    if args.initialize_source_archives {
        return Some(
            match initialize_sources(args.read_config.as_deref().expect("required config")) {
                Ok(()) => {
                    println!("source archive storage initialized; no repository code executed");
                    std::process::ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("{error}");
                    std::process::ExitCode::FAILURE
                }
            },
        );
    }
    if args.initialize_submissions {
        return Some(
            match ml_exp_server::read_config::load(
                args.read_config.as_deref().expect("required config"),
            )
            .map_err(|_| "invalid read configuration")
            .and_then(|settings| {
                ml_exp_server::backends::slurm::service::Service::initialize(&settings)
                    .map_err(|_| "cannot initialize fresh submission namespace")
            }) {
                Ok(()) => {
                    println!("native submission storage initialized; no scheduler job submitted");
                    std::process::ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("{error}");
                    std::process::ExitCode::FAILURE
                }
            },
        );
    }
    if args.initialize_cloud_submissions {
        let result =
            ml_exp_server::read_config::load(args.read_config.as_deref().expect("required config"))
                .map_err(|_| "invalid read configuration")
                .and_then(|settings| {
                    ml_exp_server::backends::cloud::service::Service::initialize(&settings)
                        .map_err(|_| "cannot initialize fresh cloud namespace")
                });
        return Some(match result {
            Ok(()) => {
                println!("cloud submission storage initialized; no provider job submitted");
                std::process::ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("{error}");
                std::process::ExitCode::FAILURE
            }
        });
    }
    None
}

/// Whether the read configuration's journal must be migrated before a start.
pub(super) fn journal_predates_compact_layout(path: &std::path::Path) -> bool {
    let Ok(reads) = ml_exp_server::read_config::load(path) else {
        return false;
    };
    ml_exp_server::records::predates_compact_layout(&reads.registry_root)
}

pub(super) fn migrate_journal(registry_root: PathBuf, dry_run: bool) -> std::process::ExitCode {
    use ml_exp_server::records::migrate;
    let options = migrate::Options {
        registry_root,
        dry_run,
    };
    let mut progress = |line: &str| println!("{line}");
    let report = match migrate::run(&options, &mut progress) {
        Ok(report) => report,
        Err(error) => {
            let mut cause: Option<&dyn std::error::Error> = Some(&error);
            while let Some(error) = cause {
                eprintln!("{error}");
                cause = error.source();
            }
            return std::process::ExitCode::FAILURE;
        }
    };
    let (old, new, events) = (report.old_bytes, report.new_bytes, report.events);
    let per_event = |bytes: u64| bytes.checked_div(events).unwrap_or(0);
    let (old_each, new_each) = (per_event(old), per_event(new));
    println!("old file: {old} bytes, {old_each} bytes per event");
    println!("new file: {new} bytes, {new_each} bytes per event");
    if let Some(backup) = &report.backup {
        println!("swapped; the old file is {}", backup.display());
    }
    std::process::ExitCode::SUCCESS
}

fn initialize_lifecycle(path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let settings = ml_exp_server::read_config::load(path)?;
    let (now, identity) = ml_exp_server::projects::transition_context()?;
    ml_exp_server::projects::Service::initialize(&settings, &now, &identity)?;
    Ok(())
}

pub(super) fn open_api(
    path: &std::path::Path,
    lifecycle: bool,
    source_archives: bool,
    submission_config: Option<&std::path::Path>,
    baremetal_config: Option<&std::path::Path>,
    cloud_config: Option<&std::path::Path>,
    tracking: Option<ml_exp_core::tracking::RoutingSettings>,
) -> Result<
    (
        ml_exp_server::api::Api,
        Option<ml_exp_core::polling::Policy>,
    ),
    Box<dyn std::error::Error>,
> {
    let settings = ml_exp_server::read_config::load(path)?;
    let service = if lifecycle {
        Some(std::sync::Arc::new(ml_exp_server::projects::Service::open(
            &settings,
        )?))
    } else {
        None
    };
    let api = ml_exp_server::api::Api::open(settings.clone())?
        .with_local_tracking(tracking.clone().unwrap_or_default());
    let api = match service {
        Some(service) => api.with_lifecycle(service)?,
        None => api,
    };
    if source_archives {
        let source = std::sync::Arc::new(ml_exp_server::sources::Service::open(
            &settings,
            api.lifecycle(),
        )?);
        let mut api = api.with_sources(source.clone())?;
        if let Some(path) = cloud_config {
            let config = ml_exp_server::backends::cloud::service::Settings::load(path)?;
            let cloud = ml_exp_server::backends::cloud::service::Service::open(
                settings.clone(),
                config,
                source.clone(),
                api.lifecycle(),
                tracking.clone().unwrap_or_default(),
            )?;
            api = api.with_cloud(std::sync::Arc::new(cloud))?;
        }
        let loaded_ssh = match (submission_config, baremetal_config) {
            (Some(s), Some(b)) => Some(
                ml_exp_server::backends::slurm::service::config::load(s)?
                    .merge(ml_exp_server::backends::slurm::service::config::load(b)?)?,
            ),
            (Some(s), None) => Some(ml_exp_server::backends::slurm::service::config::load(s)?),
            (None, Some(b)) => Some(ml_exp_server::backends::slurm::service::config::load(b)?),
            (None, None) => None,
        };
        if let Some(config) = loaded_ssh {
            let submissions = std::sync::Arc::new(
                ml_exp_server::backends::slurm::service::Service::open(
                    settings,
                    source,
                    api.lifecycle(),
                    config.backends,
                    config.enabled,
                )?
                .with_runtime_builder(api.cloud().map(|cloud| {
                    cloud
                        as std::sync::Arc<
                            dyn ml_exp_server::backends::slurm::service::RuntimeBuilder,
                        >
                }))
                .with_run_creation(config.creation)?
                .with_tracking(tracking.unwrap_or_default()),
            );
            return Ok((api.with_submissions(submissions)?, Some(config.polling)));
        }
        return Ok((api, None));
    }
    Ok((api, None))
}

fn initialize_sources(path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let settings = ml_exp_server::read_config::load(path)?;
    ml_exp_server::sources::Service::initialize(&settings)?;
    Ok(())
}
