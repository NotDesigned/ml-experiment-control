//! Plan the submission change of a `run` command before any connection.
use super::*;

use std::io::Read;

pub(crate) fn plan(command: &Run) -> Result<Option<submissions::Plan>, Box<dyn std::error::Error>> {
    Ok(match command {
        Run::Create { project, file } => {
            ml_exp_core::identity::validate_id(project)?;
            let mut bytes = Vec::new();
            std::fs::File::open(file)?
                .take(ml_exp_core::first_submission::native::creation::MAX_REQUEST_BYTES as u64 + 1)
                .read_to_end(&mut bytes)?;
            let request =
                ml_exp_core::first_submission::native::creation::Request::from_slice(&bytes)?;
            Some(submissions::plan(submissions::Command::Create {
                project,
                request: &request,
            })?)
        }
        Run::Retry {
            submission,
            confirmation,
            run,
            attempt,
            checkpoint,
            from_start,
            max_gpu_hours,
            reason,
        } => {
            let request = ml_exp_core::first_submission::native::retry::Request {
                confirmation: confirmation.clone(),
                resume_from: checkpoint.as_ref().map(|checkpoint| {
                    ml_exp_core::checkpoints::Reference {
                        run_id: run.clone(),
                        attempt_id: attempt.clone().unwrap_or_default(),
                        checkpoint_id: checkpoint.clone(),
                    }
                }),
                restart_from: if *from_start {
                    Some(ml_exp_core::first_submission::native::retry::StartFrom {
                        run_id: run.clone(),
                        attempt_id: attempt.clone().unwrap_or_default(),
                    })
                } else {
                    None
                },
                max_gpu_hours: *max_gpu_hours,
                reason: reason.clone(),
            };
            Some(submissions::plan(submissions::Command::Retry {
                submission,
                request: &request,
            })?)
        }
        command => command.submission_plan()?,
    })
}
