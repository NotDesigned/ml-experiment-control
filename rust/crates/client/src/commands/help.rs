//! The grouped help text.
use super::*;

use clap::CommandFactory;

pub(crate) const GROUPED_HELP: &str = "\
Submit experiments, inspect progress and retrieve verified results

Usage: ml-exp [OPTIONS] <COMMAND>

Execute & Evaluate:
  submit       Submit an experiment asynchronously (reads defaults from ml-exp.toml)
  attach-eval  Run post-hoc evaluation on an ended Run and attach eval/* metrics [aliases: eval, re-eval]
  exec         Run a zero-GPU ephemeral diagnostic command without creating a Run

Observe & Compare:
  list         List Runs with state, GPUs, north-star metrics and queue notes (-A for all projects) [alias: ls]
  status       Inspect concise status, frozen --spec, --checkpoints, or live --watch (-w) of Run(s)
  logs         Stream plain-text logs of <RUN> (-n tail, --head, --summary, --grep, --all)
  compare      Compare and align structured metric curves across Runs by step (--at-steps) [alias: metrics]
  wait         Wait for training progress, completion or verified results (see wait --help)

Lifecycle & Artifacts:
  resume       Continue or retry an ended/paused Run, or live-rescale (--gpus / --update-code / -o)
  cancel       Cancel one or more Runs (or --pause to pin state/ for later resume)
  results      Verify and unpack results, --list (-l), --glob, or --cat a single file
  purge        Reclaim backend state/ of ended Runs (--failed / --older-than) or inspect --usage

Compute, Data & Setup:
  backend      Inspect cluster/executor GPU capacity, quota and queue health (--refresh)
  agent        Enroll and autoscale elastic & BYO compute (RunPod, Modal, Colab, local GPUs)
  data         Upload, alias, list or cross-cluster sync immutable & shared datasets
  config       Save URL-bound credentials, default project/executor, or proxy settings
  init         Create an llm-training metric template and SDK example
  tracking     Suggest evaluation scores and tables from a Run
  workspace    Sync a W&B group workspace
  session-start  Check for updates and print agent context at session start
  feedback     Report a bug, friction or suggestion, or --list reports
  update       Install a checksum-verified release or view embedded release notes (--changelog)

Options:
      --url <URL>        API server URL [env: ML_EXPD_API_URL=]
      --config <CONFIG>  Client config path [env: ML_EXPD_CLIENT_CONFIG=]
      --proxy <PROXY>    Explicit proxy URL (http://, https://, socks5://, system, direct)
      --json             Return complete JSON rather than the human summary
  -h, --help             Print help (see a subcommand's flags with `ml-exp <COMMAND> --help`)
  -V, --version          Print version

Every command, including recovery and administration: ml-exp --help-all";

pub(crate) fn print_grouped_help() -> std::process::ExitCode {
    match write_stdout_line(GROUPED_HELP) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(_) => std::process::ExitCode::FAILURE,
    }
}

/// The default help lists what most people need. This one hides nothing.
pub(crate) fn help_all() -> std::process::ExitCode {
    let mut command = Args::command();
    let names: Vec<String> = command
        .get_subcommands()
        .map(|sub| sub.get_name().to_owned())
        .collect();
    for name in names {
        command = command.mut_subcommand(name, |sub| sub.hide(false));
    }
    if command.print_help().is_err() {
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}
