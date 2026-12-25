//! Print a result, ask for confirmation and report progress.
pub(crate) enum Output {
    Json(serde_json::Value),
    Text(String),
}

/// Write one line to stdout without panicking when downstream pipes close early (`| head`, `| grep`).
pub(crate) fn write_stdout_line(text: &str) -> std::io::Result<()> {
    use std::io::Write;
    let mut out = std::io::stdout().lock();
    match out
        .write_all(text.as_bytes())
        .and_then(|_| out.write_all(b"\n"))
    {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        Err(err) => Err(err),
    }
}

pub(crate) type Confirm<'a> = &'a mut dyn FnMut(&str) -> Result<bool, ml_exp_client::Error>;

pub(crate) fn hooks<'a>(
    confirm: Confirm<'a>,
    progress: &'a mut dyn FnMut(&str),
    follow: bool,
) -> ml_exp_client::submit::Hooks<'a> {
    ml_exp_client::submit::Hooks {
        confirm,
        progress,
        poll: std::time::Duration::from_secs(5),
        deadline: std::time::Duration::from_secs(6 * 3600),
        silence: std::time::Duration::from_secs(600),
        follow,
        follow_poll: std::time::Duration::from_secs(15),
    }
}

pub(crate) fn printed(line: &str) {
    eprintln!("{line}");
}

/// The output is complete, and the command still fails if the job did not succeed.
pub(crate) fn report(
    value: serde_json::Value,
    json: bool,
) -> Result<Output, Box<dyn std::error::Error>> {
    let failed = ml_exp_client::submit::failure(&value);
    let output = if json {
        Output::Json(value)
    } else {
        Output::Text(ml_exp_client::submit::report_any(&value))
    };
    finish(output, failed.map(Into::into))
}

/// The output, or the failure of a command whose output is complete, printed first.
pub(crate) fn finish(
    output: Output,
    failed: Option<Box<dyn std::error::Error>>,
) -> Result<Output, Box<dyn std::error::Error>> {
    let Some(error) = failed else {
        return Ok(output);
    };
    match output {
        Output::Json(value) => write_stdout_line(&serde_json::to_string_pretty(&value)?)?,
        Output::Text(text) => write_stdout_line(&text)?,
    }
    Err(Box::new(Reported(error)))
}

/// A failure whose complete output is already on stdout, so `--json` adds no second
/// document for it.
#[derive(Debug)]
pub(crate) struct Reported(pub(crate) Box<dyn std::error::Error>);

impl std::fmt::Display for Reported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for Reported {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&*self.0)
    }
}

/// Show what will be spent and ask only when `--confirm` was requested (`!yes`).
pub(crate) fn confirm(summary: &str, yes: bool) -> Result<bool, ml_exp_client::Error> {
    use std::io::{IsTerminal, Write};
    if yes {
        return Ok(true);
    }
    eprintln!("{summary}");
    if !std::io::stdin().is_terminal() {
        return Err(ml_exp_client::Error::Observation(
            "nothing was done: pass --yes to go ahead without a terminal",
        ));
    }
    eprint!("Proceed? [y/N] ");
    std::io::stderr().flush().ok();
    let mut answer = String::new();
    std::io::stdin()
        .read_line(&mut answer)
        .map_err(|_| ml_exp_client::Error::Observation("nothing was done: no answer"))?;
    Ok(matches!(answer.trim(), "y" | "Y" | "yes"))
}
