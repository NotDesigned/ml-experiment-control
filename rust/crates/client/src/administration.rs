use crate::{Client, Error};
use clap::Subcommand;
use serde_json::{Value, json};
#[derive(Subcommand)]
pub enum Command {
    /// Prepare removal of one terminal Attempt's outputs or persistent state.
    Plan {
        #[arg(long)]
        submission: String,
        #[arg(long)]
        request_id: String,
        #[arg(long,value_parser=["outputs","state","checkpoint"])]
        kind: String,
        #[arg(long, required_if_eq("kind", "checkpoint"))]
        checkpoint: Option<String>,
    },
    Show {
        identity: String,
    },
    Execute {
        identity: String,
        #[arg(long)]
        confirmation: String,
    },
    /// Retire a terminal Run registration, keeping small audit records.
    Retire {
        #[arg(long)]
        project: String,
        #[arg(long)]
        run: String,
        /// Pass 'DELETE <project>/<run>' as one argument using the exact --project and --run values.
        #[arg(long)]
        confirmation: String,
    },
}
pub struct Plan {
    path: String,
    body: Option<Value>,
}
fn invalid() -> Error {
    Error::Observation(
        "invalid administrative selection, identity or confirmation; no request sent",
    )
}
impl Command {
    pub fn plan(&self) -> Result<Plan, Error> {
        let (path, body) = match self {
            Self::Plan {
                submission,
                request_id,
                kind,
                checkpoint,
            } => {
                ml_exp_core::operations::validate_action_id(submission).map_err(|_| invalid())?;
                ml_exp_core::submission::validate_submission_token(request_id)
                    .map_err(|_| invalid())?;
                let selection = if kind == "checkpoint" {
                    let checkpoint = checkpoint.as_ref().ok_or_else(invalid)?;
                    ml_exp_core::checkpoints::validate_checkpoint_id(checkpoint)
                        .map_err(|_| invalid())?;
                    json!({"kind":kind,"checkpoint_id":checkpoint})
                } else if matches!(kind.as_str(), "state" | "outputs") && checkpoint.is_none() {
                    json!({"kind":kind})
                } else {
                    return Err(invalid());
                };
                (
                    format!("/api/admin/submissions/{submission}/maintenance"),
                    Some(json!({"request_id":request_id,"selection":selection})),
                )
            }
            Self::Show { identity } | Self::Execute { identity, .. } => {
                ml_exp_core::sources::validate_archive_digest(identity).map_err(|_| invalid())?;
                if let Self::Execute { confirmation, .. } = self {
                    if confirmation != &format!("DELETE {identity}") {
                        return Err(invalid());
                    }
                    (
                        format!("/api/admin/maintenance/{identity}/execute"),
                        Some(json!({"confirmation":confirmation})),
                    )
                } else {
                    (format!("/api/admin/maintenance/{identity}"), None)
                }
            }
            Self::Retire {
                project,
                run,
                confirmation,
            } => {
                ml_exp_core::identity::validate_id(project)
                    .and_then(|_| ml_exp_core::identity::validate_id(run))
                    .map_err(|_| invalid())?;
                if confirmation != &format!("DELETE {project}/{run}") {
                    return Err(Error::Observation(
                        "invalid retirement confirmation. Use --confirmation 'DELETE <project>/<run>' with the exact --project and --run values; no request sent.",
                    ));
                }
                (
                    format!("/api/admin/runs/{project}/{run}/retire"),
                    Some(json!({"confirmation":confirmation})),
                )
            }
        };
        Ok(Plan { path, body })
    }
}
pub fn execute(client: &Client, plan: Plan, health: &Value) -> Result<Value, Error> {
    if !health["capabilities"]
        .as_array()
        .is_some_and(|a| a.iter().any(|v| v == "native-administration.v1"))
    {
        return Err(Error::Observation(
            "server administrative deletion is not enabled",
        ));
    }
    if let Some(body) = plan.body {
        client.post(&plan.path, &body)
    } else {
        client.get(&plan.path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retire_help_and_validation_agree_on_exact_confirmation() {
        use clap::Parser;

        #[derive(Parser)]
        struct Admin {
            #[command(subcommand)]
            command: Command,
        }

        let Err(help) = Admin::try_parse_from(["admin", "retire", "--help"]) else {
            panic!("expected retirement help");
        };
        assert_eq!(help.kind(), clap::error::ErrorKind::DisplayHelp);
        let rendered = help
            .to_string()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert!(rendered.contains("'DELETE <project>/<run>'"));

        let retire = |confirmation: &str| {
            Admin::try_parse_from([
                "admin",
                "retire",
                "--project",
                "demo",
                "--run",
                "run-a",
                "--confirmation",
                confirmation,
            ])
            .unwrap()
            .command
        };
        let Err(error) = retire("DELETE demo/run-b").plan() else {
            panic!("confirmation for another run was accepted");
        };
        let message = error.to_string();
        assert!(message.contains("--confirmation 'DELETE <project>/<run>'"));
        assert!(message.contains("no request sent"));
        assert!(!message.contains("run-b"));

        let plan = retire("DELETE demo/run-a").plan().unwrap();
        assert_eq!(
            plan.body,
            Some(json!({"confirmation": "DELETE demo/run-a"}))
        );
    }
}
