//! Wait for a condition.
use super::*;
use ml_exp_client::{
    Error,
    wait::{Options, WaitResult, WaitTarget},
};
use serde_json::Value;
use std::time::Duration;

pub(crate) fn handle(ctx: &Context<'_>, command: WaitArgs) -> CommandResult {
    handle_with(
        command,
        ctx.project(),
        ctx.json,
        || ctx.client.health(),
        std::thread::sleep,
        |health, targets, opts| {
            ml_exp_client::wait::run(ctx.client, health, targets, opts, |msg| eprintln!("{msg}"))
        },
    )
}

fn handle_with(
    command: WaitArgs,
    default_proj: Option<String>,
    json: bool,
    health: impl FnMut() -> Result<Value, Error>,
    sleep: impl FnOnce(Duration),
    poll: impl FnOnce(&Value, &[WaitTarget], &Options) -> Result<WaitResult, Error>,
) -> CommandResult {
    let WaitArgs {
        runs,
        project,
        until,
        any,
        timeout,
        interval,
        tail,
    } = command;

    let cond = ml_exp_client::wait::WaitUntil::parse(&until)?;
    let mut targets = Vec::with_capacity(runs.len());
    for raw in runs {
        let (inline_proj, run_id) =
            ml_exp_client::submit::split_project_run(project.as_deref(), &raw)?;
        let proj = inline_proj
            .or(project.as_deref())
            .or(default_proj.as_deref())
            .ok_or("specify --project (or set project in ml-exp.toml / ml-exp config)")?
            .to_owned();
        ml_exp_core::identity::validate_id(&proj)?;
        ml_exp_core::identity::validate_id(run_id)?;
        targets.push(WaitTarget {
            project: proj,
            run_id: run_id.to_owned(),
            attempt: None,
        });
    }
    let opts = Options {
        until: cond,
        any,
        timeout: Duration::from_secs(timeout),
        interval: Duration::from_secs(interval),
        tail_lines: tail,
    };
    let health = super::status::observation_health(health, sleep)?;
    let res = poll(&health, &targets, &opts)?;
    use ml_exp_client::feedback::WaitExit;
    let failed = (!res.exit_ok).then_some(if res.value["status"] == "TIMEOUT" {
        WaitExit::Timeout
    } else {
        WaitExit::Failed
    });
    if json {
        return finish(Output::Json(res.value), failed.map(Into::into));
    }
    let summary = presentation::wait_summary(&res.value);
    if let Some(exit) = failed {
        eprintln!("{summary}");
        return Err(exit.into());
    }
    Ok(Output::Text(summary))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_exp_client::{
        status::Step,
        wait::{decide_batch, evaluate_run},
    };
    use ml_exp_core::diagnostic::HttpFailure;
    use serde_json::json;

    fn command() -> WaitArgs {
        WaitArgs {
            runs: vec!["sample/trial".into()],
            project: None,
            until: "succeeded".into(),
            any: false,
            timeout: 30,
            interval: 2,
            tail: 0,
        }
    }

    fn unavailable(code: Option<&str>, retry: Option<&str>) -> Error {
        Error::Http(Box::new(HttpFailure::from_response(
            503, code, retry, b"", "", 0,
        )))
    }

    #[test]
    fn wait_reaches_status_after_initial_health_get_exhausts_retries() {
        // Each health call represents a complete Client::health round.
        let mut replies =
            [Err(unavailable(None, None)), Ok(json!({"capabilities":[]}))].into_iter();
        let mut delays = Vec::new();
        let output = handle_with(
            command(), None, true,
            || replies.next().unwrap(),
            |delay| delays.push(delay),
            |health, targets, opts| {
                assert_eq!(health, &json!({"capabilities":[]}));
                let [target] = targets else { panic!("expected one target") };
                let selection = observation::Selection {
                    project: Some(&target.project),
                    run: Some(&target.run_id),
                    attempt: target.attempt.as_deref(),
                };
                let mut step = ml_exp_client::status::begin("", health, None, selection, false)?;
                for (path, body) in [
                    ("/api/runs/sample/trial", json!({
                        "project":"sample","run_id":"trial",
                        "evidence":{"scheduler":{"attempt_id":"attempt-001","state":"SUCCEEDED"}}
                    })),
                    ("/api/runs/sample/trial/attempts", json!({
                        "project":"sample","run_id":"trial","current_attempt_id":"attempt-001",
                        "attempts":[{"attempt_id":"attempt-001","identity":"trial::attempt-001","state":"SUCCEEDED"}]
                    })),
                    ("/api/runs/sample/trial/attempts/attempt-001/collection", json!({
                        "project":"sample","run_id":"trial","attempt_id":"attempt-001","status":"NOT_OBSERVED"
                    })),
                ] {
                    let Step::Read(read) = step else { panic!("missing status read") };
                    assert_eq!(read.path(), path);
                    step = read.accept(Ok(body))?;
                }
                let Step::Complete(value) = step else { panic!("unexpected status read") };
                let outcome = evaluate_run(&value, opts.until);
                let (exit_ok, failed) = decide_batch(opts.until, opts.any, &[outcome]);
                assert!(exit_ok && !failed);
                Ok(WaitResult { value, exit_ok })
            },
        ).unwrap();
        assert_eq!(delays, [Duration::from_secs(1)]);
        assert!(matches!(output, Output::Json(value) if value["attempt_id"] == "attempt-001"));
    }

    #[test]
    fn wait_stops_before_polling_on_persistent_or_specific_health_failures() {
        for (code, hint, expected) in [
            (None, None, 2),
            (None, Some("5"), 1),
            (Some("AGENT_OFFLINE"), None, 1),
        ] {
            let mut calls = 0;
            let result = handle_with(
                command(),
                None,
                true,
                || {
                    calls += 1;
                    Err(unavailable(code, hint))
                },
                |_| {},
                |_, _, _| panic!("polling requires validated health"),
            );
            let Err(error) = result else {
                panic!("expected a health error")
            };
            assert!(matches!(error.downcast_ref::<Error>(), Some(Error::Http(f))
                if f.status == 503 && f.error_code == code.unwrap_or("API_ERROR")));
            assert_eq!(calls, expected);
        }
    }
}
