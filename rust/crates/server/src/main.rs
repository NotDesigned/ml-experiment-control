//! Start the server or run one offline initialization.
use clap::Parser;
use std::{net::SocketAddr, path::PathBuf};

#[path = "main/commands.rs"]
mod commands;
use commands::{journal_predates_compact_layout, migrate_journal, open_api};

#[derive(Parser)]
#[command(
    name = "ml-expd-rs",
    version,
    about = "Native experiment API in an isolated registry with explicitly approved backend execution",
    subcommand_negates_reqs = true,
    args_conflicts_with_subcommands = true
)]
struct Args {
    /// One private deployment file; initialization remains a separate command.
    #[arg(long,conflicts_with_all=["bind","token_file","read_config","initialize_registry","initialize_project_lifecycle","initialize_source_archives","initialize_submissions","initialize_cloud_submissions","initialize_administration","project_lifecycle","source_archives","submission_config","baremetal_config","cloud_config","tracking_config","administration"])]
    config: Option<PathBuf>,
    /// Validate local configuration and private dependencies without a listener,
    /// SDK process, store initialization or provider request.
    #[arg(long, requires = "config", conflicts_with = "initialize")]
    check: bool,
    /// Initialize all configured stores in a completely new native registry.
    /// Existing/partial registries are refused; no provider job is created.
    #[arg(long, requires = "config", conflicts_with = "check")]
    initialize: bool,
    /// Retired. The W&B publisher checks pending windows automatically.
    #[arg(long, num_args=3, hide=true, conflicts_with_all=["check","initialize"])]
    repair_tracking: Vec<String>,
    #[arg(long, default_value = "127.0.0.1:18765")]
    bind: SocketAddr,
    /// Enable explicit administrative deletion plans in an initialized namespace.
    #[arg(long,requires_all=["read_config","source_archives"])]
    administration: bool,
    #[arg(long,requires="read_config",conflicts_with_all=["token_file","administration"])]
    initialize_administration: bool,
    #[arg(long)]
    #[arg(required_unless_present_any = ["config", "initialize_registry", "initialize_project_lifecycle", "initialize_source_archives", "initialize_submissions", "initialize_cloud_submissions", "initialize_administration", "repair_tracking"])]
    token_file: Option<PathBuf>,
    /// Private approved source configuration.
    #[arg(long, conflicts_with = "initialize_registry")]
    read_config: Option<PathBuf>,
    /// Explicitly initialize a fresh registry; existing targets are refused.
    #[arg(long, conflicts_with_all = ["token_file", "read_config"])]
    initialize_registry: Option<PathBuf>,
    /// Explicitly create the lifecycle ledger from approved Projects once.
    #[arg(long, requires = "read_config", conflicts_with_all = ["initialize_registry", "token_file", "project_lifecycle"])]
    initialize_project_lifecycle: bool,
    /// Enable tracking-only metadata changes using an existing lifecycle ledger.
    #[arg(long, requires = "read_config", conflicts_with = "initialize_registry")]
    project_lifecycle: bool,
    /// Explicitly create immutable source storage from the approved policy.
    #[arg(long, requires = "read_config", conflicts_with_all = ["initialize_registry", "token_file", "project_lifecycle", "source_archives"])]
    initialize_source_archives: bool,
    /// Enable immutable source archive storage.
    #[arg(long, requires = "read_config", conflicts_with = "initialize_registry")]
    source_archives: bool,
    /// Explicit offline initialization of a fresh native submission namespace.
    #[arg(long, requires = "read_config", conflicts_with_all = ["initialize_registry", "token_file", "initialize_project_lifecycle", "initialize_source_archives", "submission_config"])]
    initialize_submissions: bool,
    /// Explicit offline creation of a fresh cloud Run and effect namespace.
    #[arg(long,requires="read_config",conflicts_with_all=["initialize_registry","token_file","cloud_config"])]
    initialize_cloud_submissions: bool,
    /// Trusted native Slurm profiles and published-image receipts, never client input.
    #[arg(long, requires_all = ["read_config", "source_archives"], conflicts_with = "initialize_registry")]
    submission_config: Option<PathBuf>,
    /// Trusted bare-metal Docker+Ascend profiles and prebuilt runtime receipts.
    #[arg(long, requires_all = ["read_config", "source_archives"], conflicts_with = "initialize_registry")]
    baremetal_config: Option<PathBuf>,
    /// Independent approved PAI configuration; native HTTPS effects.
    #[arg(long,requires_all=["read_config","source_archives"],conflicts_with="initialize_registry")]
    cloud_config: Option<PathBuf>,
    /// Optional private official-cloud W&B credentials and SDK interpreter.
    #[arg(long, requires = "read_config")]
    tracking_config: Option<PathBuf>,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(clap::Subcommand)]
enum Command {
    /// Audit immutable source revisions and optionally share identical file contents.
    MigrateSources {
        /// The registry_root of the read configuration.
        #[arg(long)]
        registry: PathBuf,
        /// Verify and atomically replace legacy layouts, retaining the old trees.
        #[arg(long, conflicts_with_all = ["prune_retired", "dry_run"])]
        apply: bool,
        /// After old readers have drained, recheck live trees and release retired copies.
        #[arg(long, conflicts_with = "dry_run")]
        prune_retired: bool,
        /// Verify only, without making any changes (the default).
        #[arg(long)]
        dry_run: bool,
    },
    /// Offline, with the service stopped: rewrite tracking/outbox.sqlite in the
    /// keyed, compact layout. The old file stays as outbox.sqlite.pre-compact-<UTC>.
    MigrateJournal {
        /// The registry_root of the read configuration.
        #[arg(long)]
        registry: PathBuf,
        /// Build and verify the new file, then remove it without replacing the journal.
        #[arg(long)]
        dry_run: bool,
    },
}

#[tokio::main]
async fn main() -> std::process::ExitCode {
    let mut args = Args::parse();
    match args.command.take() {
        Some(Command::MigrateJournal { registry, dry_run }) => {
            return migrate_journal(registry, dry_run);
        }
        Some(Command::MigrateSources {
            registry,
            apply,
            prune_retired,
            ..
        }) => {
            use ml_exp_server::sources::{Migration, Store};
            let mode = if apply {
                Migration::Apply
            } else if prune_retired {
                Migration::PruneRetired
            } else {
                Migration::Audit
            };
            return commands::report(
                Store::migrate_sources(&registry, mode)
                    .map(|report| serde_json::json!(report).to_string())
                    .map_err(|e| format!("Source migration failed: {e:?}")),
            );
        }
        None => {}
    }
    if !args.repair_tracking.is_empty() {
        println!(
            "--repair-tracking does nothing now. The W&B publisher \
             checks unconfirmed rows against remote history after a restart. The journal, \
             results and MLflow are the authoritative record."
        );
        return std::process::ExitCode::SUCCESS;
    }
    if let Some(path) = args.config.take() {
        let settings = match ml_exp_server::deployment::Settings::load(&path) {
            Ok(value) => value,
            Err(_) => {
                eprintln!("private deployment configuration is invalid or unavailable");
                return std::process::ExitCode::FAILURE;
            }
        };
        if args.initialize || args.check {
            let initialize = args.initialize;
            let result = tokio::task::spawn_blocking(move || {
                if initialize {
                    settings.initialize()
                } else {
                    settings.check().and_then(|value| {
                        serde_json::to_value(value)
                            .map_err(|_| ml_exp_server::deployment::Error { stage: "report" })
                    })
                }
            })
            .await
            .unwrap_or(Err(ml_exp_server::deployment::Error {
                stage: "configuration_worker",
            }));
            return commands::report(
                result
                    .map(|value| value.to_string())
                    .map_err(|error| error.to_string()),
            );
        }
        let settings =
            match tokio::task::spawn_blocking(move || settings.check().map(|_| settings)).await {
                Ok(Ok(settings)) => settings,
                Ok(Err(error)) => {
                    eprintln!("{error}");
                    return std::process::ExitCode::FAILURE;
                }
                Err(_) => {
                    eprintln!("native configuration worker unavailable");
                    return std::process::ExitCode::FAILURE;
                }
            };
        args.bind = settings.bind;
        args.token_file = Some(settings.token_file);
        args.read_config = Some(settings.read_config);
        args.submission_config = settings.submission_config;
        args.baremetal_config = settings.baremetal_config;
        args.cloud_config = settings.cloud_config;
        args.tracking_config = settings.tracking_config;
        args.project_lifecycle = settings.project_lifecycle;
        args.source_archives = settings.source_archives;
        args.administration = settings.administration;
    } else if let Some(path) = args.read_config.as_deref() {
        // An unusable file is reported by whichever command goes on to load it.
        if ml_exp_server::read_config::load(path)
            .is_ok_and(|reads| ml_exp_server::read_config::predates_restart(&reads.registry_root))
        {
            eprintln!("{}", ml_exp_server::read_config::PREDATES_RESTART);
            return std::process::ExitCode::FAILURE;
        }
        if journal_predates_compact_layout(path) {
            eprintln!("{}", ml_exp_server::records::PREDATES_COMPACT_LAYOUT);
            return std::process::ExitCode::FAILURE;
        }
    }
    if let Some(code) = commands::initialize(&args) {
        return code;
    }
    if !args.bind.ip().is_loopback() {
        eprintln!("the server binds loopback only; terminate TLS in a reverse proxy");
        return std::process::ExitCode::FAILURE;
    }
    let auth = match ml_exp_server::Auth::load(
        args.token_file
            .as_deref()
            .expect("clap requires token unless initializing"),
    ) {
        Ok(auth) => auth,
        Err(error) => {
            eprintln!("{error}");
            return std::process::ExitCode::FAILURE;
        }
    };
    let (wandb, mlflow) = match args
        .tracking_config
        .as_deref()
        .map(ml_exp_server::tracking::Settings::load)
        .transpose()
    {
        Ok(Some(settings)) => (settings.wandb, settings.mlflow),
        Ok(None) => (None, None),
        Err(error) => {
            eprintln!("{error}");
            return std::process::ExitCode::FAILURE;
        }
    };
    let tracking = match wandb
        .map(ml_exp_server::tracking::Runtime::open)
        .transpose()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("{error}");
            return std::process::ExitCode::FAILURE;
        }
    };
    if let Some(error) = tracking.as_ref().and_then(|runtime| runtime.diagnostic()) {
        eprintln!("optional W&B publisher: {error}");
    }
    let mlflow = match mlflow
        .map(ml_exp_server::tracking::mlflow::Runtime::open)
        .transpose()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("optional MLflow publisher: {error}");
            return std::process::ExitCode::FAILURE;
        }
    };
    // Without W&B settings the W&B route is what it always was without them.
    let routing =
        (tracking.is_some() || mlflow.is_some()).then(|| ml_exp_core::tracking::RoutingSettings {
            mlflow: mlflow.as_ref().map(|runtime| runtime.routing()),
            ..tracking
                .as_ref()
                .map(|runtime| runtime.routing().clone())
                .unwrap_or_default()
        });
    let (reads, polling) = match args.read_config.as_deref() {
        Some(path) => {
            let path = path.to_owned();
            let lifecycle = args.project_lifecycle;
            let archives = args.source_archives;
            let submission = args.submission_config.clone();
            let baremetal = args.baremetal_config.clone();
            let cloud = args.cloud_config.clone();
            let administration = args.administration;
            let opened = tokio::task::spawn_blocking(move || {
                open_api(
                    &path,
                    lifecycle,
                    archives,
                    submission.as_deref(),
                    baremetal.as_deref(),
                    cloud.as_deref(),
                    routing,
                )
                .and_then(|(api, polling)| {
                    if !administration {
                        return Ok((api, polling));
                    }
                    let settings = ml_exp_server::read_config::load(&path)?;
                    let service =
                        std::sync::Arc::new(ml_exp_server::administration::Service::open(
                            settings,
                            api.submissions(),
                            api.cloud(),
                        )?);
                    Ok((api.with_administration(service)?, polling))
                })
                .map_err(|e| e.to_string())
            })
            .await
            .unwrap_or_else(|_| Err("native service initialization failed".into()));
            match opened {
                Ok((reads, polling)) => (Some(std::sync::Arc::new(reads)), polling),
                Err(error) => {
                    eprintln!("{error}");
                    return std::process::ExitCode::FAILURE;
                }
            }
        }
        None => (None, None),
    };
    let listener = match tokio::net::TcpListener::bind(args.bind).await {
        Ok(listener) => listener,
        Err(_) => {
            eprintln!("cannot bind the server address");
            return std::process::ExitCode::FAILURE;
        }
    };
    if let Ok(address) = listener.local_addr() {
        println!("{address}");
    }
    // Before the observers start and the first lists come.
    if let Some(Err(error)) = reads.as_ref().and_then(|api| api.empty_action_log()) {
        eprintln!("the Action log stays as it is: {error}");
    }
    let _observer = match polling.filter(|policy| policy.enabled) {
        Some(policy) => match reads
            .as_ref()
            .and_then(|api| api.submissions())
            .expect("submission polling configuration")
            .start_observer(policy)
        {
            Ok(observer) => Some(observer),
            Err(error) => {
                eprintln!("{error}");
                return std::process::ExitCode::FAILURE;
            }
        },
        None => None,
    };
    if let Err(error) = reads
        .as_ref()
        .and_then(|api| api.submissions())
        .map(|service| service.start_dispatchers())
        .transpose()
    {
        eprintln!("Slurm dispatch queue unavailable: {error}");
        return std::process::ExitCode::FAILURE;
    }
    // Lightweight background Slurm SSH gateway health prober (auto OFFLINE/ONLINE).
    let _slurm_gateway_health = reads
        .as_ref()
        .and_then(|api| api.submissions())
        .map(|service| service.start_gateway_health_probe());
    let _cloud_observer = match reads
        .as_ref()
        .and_then(|api| api.cloud())
        .filter(|s| s.polling_enabled())
    {
        Some(service) => match service.start_observer() {
            Ok(observer) => Some(observer),
            Err(_) => {
                eprintln!("cloud scheduler observer unavailable");
                return std::process::ExitCode::FAILURE;
            }
        },
        None => None,
    };
    // The automatic purge of ended Attempts' state/, when configured; it needs collectors.
    let _state_purger = reads
        .as_ref()
        .and_then(|api| api.cloud())
        .and_then(|service| service.start_purger());
    // The metric history a live stream left short, from each newly published archive.
    let _metric_gap_fill = reads
        .as_ref()
        .and_then(|api| api.cloud())
        .and_then(|service| service.start_metric_gap_fill());
    let _periodic = reads
        .as_ref()
        .filter(|api| api.cloud().is_some())
        .and_then(|api| {
            ml_exp_server::periodic::start(std::sync::Arc::clone(api))
                .map_err(|e| eprintln!("periodic evaluator unavailable: {e}"))
                .ok()
        });
    // Auto-complete explicitly armed experiment preparations once their image/SIF is READY.
    let _auto_submit = reads
        .as_ref()
        .filter(|api| api.cloud().is_some())
        .and_then(|api| ml_exp_server::start_auto_submit_worker(std::sync::Arc::clone(api)).ok());
    if let Some(cloud) = reads.as_ref().and_then(|api| api.cloud()) {
        ml_exp_server::settle_interrupted_syncs(cloud);
    }
    let publisher = match tracking.filter(|runtime| runtime.routing().enabled) {
        Some(runtime) => match ml_exp_server::tracking::Publisher::start(
            reads
                .as_ref()
                .cloned()
                .expect("tracking requires configured native services"),
            runtime,
        ) {
            Ok(publisher) => Some(publisher),
            Err(error) => {
                eprintln!("optional W&B publisher: {error}");
                None
            }
        },
        None => None,
    };
    let mlflow_publisher = match mlflow.filter(|runtime| runtime.enabled()) {
        Some(runtime) => match ml_exp_server::tracking::mlflow::Publisher::start(
            reads
                .as_ref()
                .cloned()
                .expect("tracking requires configured native services"),
            runtime,
        ) {
            Ok(publisher) => Some(publisher),
            Err(error) => {
                eprintln!("optional MLflow publisher: {error}");
                None
            }
        },
        None => None,
    };
    // Flush W&B sessions as soon as a stop is asked for, not after the last HTTP
    // connection has drained: a slow client must not use up systemd's stop limit.
    let (stopping, stop_publisher) = tokio::sync::oneshot::channel::<()>();
    let publisher_stopped = tokio::task::spawn_blocking(move || {
        let _ = stop_publisher.blocking_recv();
        drop(mlflow_publisher);
        drop(publisher);
    });
    let cloud_on_stop = reads.as_ref().and_then(|api| api.cloud());
    let result = axum::serve(listener, ml_exp_server::app(auth, reads))
        .with_graceful_shutdown(async move {
            #[cfg(unix)]
            {
                if let Ok(mut term) =
                    tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                {
                    tokio::select! { _=tokio::signal::ctrl_c()=>{}, _=term.recv()=>{} }
                }
            }
            #[cfg(not(unix))]
            {
                let _ = tokio::signal::ctrl_c().await;
            }
            if let Some(cloud) = cloud_on_stop {
                if cloud.agent_broker().begin_shutdown().is_err() {
                    eprintln!("could not persist agent sessions during shutdown");
                }
            }
            let _ = stopping.send(());
        })
        .await;
    let _ = publisher_stopped.await;
    if result.is_err() {
        eprintln!("server stopped with an I/O failure");
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}
