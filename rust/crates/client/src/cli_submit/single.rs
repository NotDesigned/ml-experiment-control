//! Submit one Run, or one Run for each seed.
use super::*;

pub(super) fn handle(
    args: &SubmitArgs,
    inputs: &Inputs<'_>,
) -> Result<Output, Box<dyn std::error::Error>> {
    let Inputs {
        client,
        config,
        json_output,
        ..
    } = *inputs;
    let (seeds, wait) = (&args.seeds, args.wait);
    let spec = resolving::spec(
        args,
        inputs,
        inputs.resolved_run.as_deref(),
        &Default::default(),
        &Default::default(),
    )?;
    if args.preflight {
        let val = submit::preflight_with_seeds(client, &spec, seeds)?;
        if json_output {
            Ok(Output::Json(val))
        } else {
            Ok(Output::Text(presentation::preflight_summary(&val)))
        }
    } else {
        let auto_yes = !args.confirm;
        let value = if !seeds.is_empty() {
            submit::run_seeds(
                client,
                &spec,
                seeds,
                &submissions_directory(config),
                hooks(
                    &mut |summary| confirm(summary, auto_yes),
                    &mut printed,
                    wait,
                ),
            )?
        } else {
            submit::run(
                client,
                &spec,
                &submissions_directory(config),
                hooks(
                    &mut |summary| confirm(summary, auto_yes),
                    &mut printed,
                    wait,
                ),
            )?
        };
        report(value, json_output)
    }
}
