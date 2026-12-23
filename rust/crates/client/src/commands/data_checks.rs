//! Check dataset arguments before any file or connection is opened.
use super::*;

pub(crate) fn validate(
    command: &Data,
    default_project: Option<&str>,
    default_executor: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let resolve_data_pe = |p: &Option<String>,
                           e: &Option<String>|
     -> Result<(String, String), Box<dyn std::error::Error>> {
        let proj = p
            .as_deref()
            .or(default_project)
            .ok_or("pass --project, set `project` in ml-exp.toml, or run `ml-exp config set --project P`")?
            .to_owned();
        let exec = e
            .as_deref()
            .or(default_executor)
            .ok_or("pass --executor, set `executor` in ml-exp.toml, or run `ml-exp config set --executor E`")?
            .to_owned();
        Ok((proj, exec))
    };

    match command {
        Data::Diagnose {
            project,
            executor,
            asset,
            request_id,
            ..
        } => {
            datasets::validate(project, executor, Some(asset))?;
            ml_exp_core::submission::validate_submission_token(request_id)?;
        }
        Data::ImportOss {
            project,
            executor,
            object_key,
            sha256,
            archive_bytes,
            alias,
        } => {
            let (p, e) = resolve_data_pe(project, executor)?;
            datasets::validate(&p, &e, None)?;
            if let Some(a) = alias {
                ml_exp_core::identity::validate_id(a)?;
            }
            ml_exp_core::datasets::oss::Import {
                object_key: object_key.clone(),
                sha256: sha256.clone(),
                archive_bytes: *archive_bytes,
            }
            .validate()?;
        }
        Data::Download {
            asset_pos,
            asset,
            project,
            executor,
            ..
        } => {
            if asset_pos.is_some() && asset.is_some() {
                return Err("pass `<ASSET>` positionally or `--asset`, not both".into());
            }
            let chosen_asset = asset_pos
                .as_deref()
                .or(asset.as_deref())
                .ok_or("specify `<ASSET>` (`asset.<sha256>`)")?;
            let (p, e) = resolve_data_pe(project, executor)?;
            datasets::validate(&p, &e, Some(chosen_asset))?;
        }
        Data::Publish {
            project,
            executor,
            asset,
            request_id,
            confirmation,
            runtime,
        } => {
            datasets::validate(project, executor, Some(asset))?;
            ml_exp_core::submission::validate_submission_token(request_id)?;
            if confirmation != &format!("PUBLISH {asset}") {
                return Err("invalid exact data publication confirmation".into());
            }
            if runtime.as_deref().is_some_and(|id| {
                !id.strip_prefix("runtime.").is_some_and(|s| {
                    ml_exp_core::slurm::helper::valid_digest(&format!("sha256:{s}"))
                })
            }) {
                return Err("invalid data materialization Runtime identity".into());
            }
        }
        Data::List {
            project, executor, ..
        } => {
            for id in [project.as_deref(), executor.as_deref()]
                .into_iter()
                .flatten()
            {
                ml_exp_core::identity::validate_id(id)?;
            }
        }
        Data::Alias {
            alias,
            asset,
            project,
            ..
        } => {
            ml_exp_core::identity::validate_id(alias)?;
            if let Some(p) = project {
                ml_exp_core::identity::validate_id(p)?;
            }
            if let Some(a) = asset {
                if !ml_exp_core::datasets::asset_id(a) {
                    return Err("dataset asset must be asset.<64-hex>".into());
                }
            }
        }
        Data::Aliases { project } => {
            if let Some(p) = project {
                ml_exp_core::identity::validate_id(p)?;
            }
        }
        Data::Sync {
            from_executor,
            to_executor,
            ..
        } => {
            for id in [from_executor.as_deref(), to_executor.as_deref()]
                .into_iter()
                .flatten()
            {
                ml_exp_core::identity::validate_id(id)?;
            }
        }
        Data::Upload {
            dir_pos,
            directory,
            project,
            executor,
            alias,
            ..
        } => {
            if dir_pos.is_some() && directory.is_some() {
                return Err("pass `<DIRECTORY>` positionally or `--directory`, not both".into());
            }
            if dir_pos.is_none() && directory.is_none() {
                return Err("specify directory to upload: `ml-exp data upload <DIR>`".into());
            }
            let (p, e) = resolve_data_pe(project, executor)?;
            datasets::validate(&p, &e, None)?;
            if let Some(a) = alias {
                ml_exp_core::identity::validate_id(a)?;
            }
        }
        Data::Show {
            asset_pos,
            asset,
            project,
            executor,
        } => {
            if asset_pos.is_some() && asset.is_some() {
                return Err("pass `<ASSET>` positionally or `--asset`, not both".into());
            }
            let chosen_asset = asset_pos
                .as_deref()
                .or(asset.as_deref())
                .ok_or("specify `<ASSET>` (`asset.<sha256>`)")?;
            let (p, e) = resolve_data_pe(project, executor)?;
            datasets::validate(&p, &e, Some(chosen_asset))?;
        }
    }
    Ok(())
}
