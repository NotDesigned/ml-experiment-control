//! Parse the sections of ml-exp.toml.
use super::*;

pub(super) fn parse_sections(text: &str, pyproject: bool) -> Result<(bool, RepoConfig), Error> {
    let mut cfg = RepoConfig::default();
    let mut section = if pyproject {
        Section::Ignored
    } else {
        Section::Root
    };
    let mut found_tool = !pyproject;
    let mut workspace = None;

    let mut lines = text.lines().enumerate().peekable();
    while let Some((lineno, raw_line)) = lines.next() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            if line.starts_with("[[") {
                section = Section::Ignored;
                continue;
            }
            let header = line[1..line.len() - 1].trim();
            let norm: String = header.chars().filter(|c| !c.is_whitespace()).collect();
            let ext = if pyproject {
                norm.strip_prefix("tool.ml-exp.")
                    .or_else(|| norm.strip_prefix("tool.ml_exp."))
            } else {
                Some(norm.as_str())
            };
            if ext == Some("workspace") {
                if workspace.replace(serde_json::Map::new()).is_some() {
                    return Err(parse_err(lineno + 1, "duplicate workspace"));
                }
                found_tool = true;
                section = Section::Workspace;
                continue;
            }
            if ext == Some("periodic_eval") {
                found_tool = true;
                section = Section::Periodic;
                continue;
            }
            if let Some(pat) = ext.and_then(|s| s.strip_prefix("display.")) {
                let name = unquote_key(pat);
                if name.is_empty()
                    || cfg
                        .display
                        .insert(name.clone(), Default::default())
                        .is_some()
                {
                    return Err(parse_err(
                        lineno + 1,
                        "empty or duplicate metric display pattern",
                    ));
                }
                found_tool = true;
                section = Section::Display(name);
                continue;
            }
            section = if pyproject {
                match norm.as_str() {
                    "tool.ml-exp" | "tool.ml_exp" => {
                        found_tool = true;
                        Section::Root
                    }
                    "tool.ml-exp.env" | "tool.ml_exp.env" => {
                        found_tool = true;
                        Section::Env
                    }
                    "tool.ml-exp.data" | "tool.ml_exp.data" => {
                        found_tool = true;
                        Section::Data
                    }
                    other => {
                        if let Some(rest) = other
                            .strip_prefix("tool.ml-exp.executors.")
                            .or_else(|| other.strip_prefix("tool.ml_exp.executors."))
                            .or_else(|| other.strip_prefix("tool.ml-exp.executor."))
                            .or_else(|| other.strip_prefix("tool.ml_exp.executor."))
                        {
                            let s = parse_named_section(rest, false);
                            if s != Section::Ignored {
                                found_tool = true;
                            }
                            s
                        } else if let Some(rest) = other
                            .strip_prefix("tool.ml-exp.profiles.")
                            .or_else(|| other.strip_prefix("tool.ml_exp.profiles."))
                            .or_else(|| other.strip_prefix("tool.ml-exp.profile."))
                            .or_else(|| other.strip_prefix("tool.ml_exp.profile."))
                        {
                            let s = parse_named_section(rest, true);
                            if s != Section::Ignored {
                                found_tool = true;
                            }
                            s
                        } else {
                            Section::Ignored
                        }
                    }
                }
            } else {
                match norm.as_str() {
                    "ml-exp" | "ml_exp" => Section::Root,
                    "env" | "ml-exp.env" | "ml_exp.env" => Section::Env,
                    "data" | "ml-exp.data" | "ml_exp.data" => Section::Data,
                    other => {
                        if let Some(rest) = other
                            .strip_prefix("executors.")
                            .or_else(|| other.strip_prefix("executor."))
                            .or_else(|| other.strip_prefix("ml-exp.executors."))
                            .or_else(|| other.strip_prefix("ml_exp.executors."))
                            .or_else(|| other.strip_prefix("ml-exp.executor."))
                            .or_else(|| other.strip_prefix("ml_exp.executor."))
                        {
                            parse_named_section(rest, false)
                        } else if let Some(rest) = other
                            .strip_prefix("profiles.")
                            .or_else(|| other.strip_prefix("profile."))
                            .or_else(|| other.strip_prefix("ml-exp.profiles."))
                            .or_else(|| other.strip_prefix("ml_exp.profiles."))
                            .or_else(|| other.strip_prefix("ml-exp.profile."))
                            .or_else(|| other.strip_prefix("ml_exp.profile."))
                        {
                            parse_named_section(rest, true)
                        } else {
                            Section::Ignored
                        }
                    }
                }
            };
            continue;
        }
        if section == Section::Ignored {
            continue;
        }
        let Some((k_raw, v_raw)) = line.split_once('=') else {
            return Err(parse_err(lineno + 1, "expected KEY = VALUE"));
        };
        let key = unquote_key(k_raw.trim());
        let mut rhs = v_raw.trim().to_owned();
        while (rhs.starts_with('[') && !rhs.ends_with(']'))
            || (rhs.starts_with('{') && !rhs.ends_with('}'))
        {
            let Some((_, next_raw)) = lines.next() else {
                return Err(parse_err(lineno + 1, "unclosed array or inline table"));
            };
            let piece = strip_toml_comment(next_raw).trim();
            if !piece.is_empty() {
                rhs.push(' ');
                rhs.push_str(piece);
            }
        }
        match &section {
            Section::Workspace => {
                let bad = || parse_err(lineno + 1, "invalid workspace option");
                let value = match key.as_str() {
                    "template" | "group_by" => {
                        serde_json::json!(parse_string(&rhs).ok_or_else(bad)?)
                    }
                    "auto_create" => serde_json::json!(parse_bool(&rhs).ok_or_else(bad)?),
                    _ => return Err(bad()),
                };
                if workspace
                    .as_mut()
                    .ok_or_else(bad)?
                    .insert(key, value)
                    .is_some()
                {
                    return Err(bad());
                }
            }
            Section::Periodic => {
                let bad = || parse_err(lineno + 1, "invalid periodic_eval option");
                let value = match key.as_str() {
                    "command" => serde_json::json!(
                        crate::toml_lite::parse_string_list(&rhs).ok_or_else(bad)?
                    ),
                    "executor" | "runtime" | "runtime_id" | "label" => {
                        serde_json::json!(parse_string(&rhs).ok_or_else(bad)?)
                    }
                    "every_steps" | "max_jobs" | "gpus" | "cpus" | "memory_gb"
                    | "walltime_seconds" => {
                        serde_json::json!(rhs.parse::<u64>().map_err(|_| bad())?)
                    }
                    _ => return Err(bad()),
                };
                if cfg.periodic_eval.insert(key, value).is_some() {
                    return Err(bad());
                }
            }
            Section::Display(pat) => {
                let rule = cfg.display.entry(pat.clone()).or_default();
                let bad = || parse_err(lineno + 1, "invalid metric display option");
                match key.as_str() {
                    "kind" => rule.kind = Some(parse_string(&rhs).ok_or_else(bad)?),
                    "group" => rule.group = Some(parse_string(&rhs).ok_or_else(bad)?),
                    "goal" => rule.goal = Some(parse_string(&rhs).ok_or_else(bad)?),
                    "primary" => rule.primary = Some(parse_bool(&rhs).ok_or_else(bad)?),
                    "publish" => rule.publish = Some(parse_bool(&rhs).ok_or_else(bad)?),
                    "visible" => rule.visible = Some(parse_bool(&rhs).ok_or_else(bad)?),
                    _ => return Err(bad()),
                }
            }
            Section::Env => {
                let val = parse_scalar_as_string(&rhs)
                    .ok_or_else(|| parse_err(lineno + 1, "invalid env string"))?;
                cfg.env.insert(key, val);
            }
            Section::Data => {
                let val = parse_string(&rhs)
                    .ok_or_else(|| parse_err(lineno + 1, "data target must be a string"))?;
                let parsed = submit::parse_data(&format!("{key}={val}"))
                    .map_err(|e| parse_err(lineno + 1, &e))?;
                cfg.data.retain(|(n, _)| n != &parsed.0);
                cfg.data.push(parsed);
            }
            Section::Root => apply_root_key(&mut cfg, &key, &rhs, lineno + 1)?,
            Section::ExecutorRoot(name) => {
                let entry = cfg.executors.entry(name.clone()).or_default();
                apply_root_key(entry, &key, &rhs, lineno + 1)?;
            }
            Section::ExecutorEnv(name) => {
                let val = parse_scalar_as_string(&rhs)
                    .ok_or_else(|| parse_err(lineno + 1, "invalid env string"))?;
                cfg.executors
                    .entry(name.clone())
                    .or_default()
                    .env
                    .insert(key, val);
            }
            Section::ExecutorData(name) => {
                let val = parse_string(&rhs)
                    .ok_or_else(|| parse_err(lineno + 1, "data target must be a string"))?;
                let parsed = submit::parse_data(&format!("{key}={val}"))
                    .map_err(|e| parse_err(lineno + 1, &e))?;
                let entry = cfg.executors.entry(name.clone()).or_default();
                entry.data.retain(|(n, _)| n != &parsed.0);
                entry.data.push(parsed);
            }
            Section::ProfileRoot(name) => {
                let entry = cfg.profiles.entry(name.clone()).or_default();
                apply_root_key(entry, &key, &rhs, lineno + 1)?;
            }
            Section::ProfileEnv(name) => {
                let val = parse_scalar_as_string(&rhs)
                    .ok_or_else(|| parse_err(lineno + 1, "invalid env string"))?;
                cfg.profiles
                    .entry(name.clone())
                    .or_default()
                    .env
                    .insert(key, val);
            }
            Section::ProfileData(name) => {
                let val = parse_string(&rhs)
                    .ok_or_else(|| parse_err(lineno + 1, "data target must be a string"))?;
                let parsed = submit::parse_data(&format!("{key}={val}"))
                    .map_err(|e| parse_err(lineno + 1, &e))?;
                let entry = cfg.profiles.entry(name.clone()).or_default();
                entry.data.retain(|(n, _)| n != &parsed.0);
                entry.data.push(parsed);
            }
            Section::Ignored => {}
        }
    }
    cfg.workspace = workspace
        .map(|map| serde_json::from_value(serde_json::Value::Object(map)))
        .transpose()
        .map_err(|_| {
            parse_err(
                1,
                "workspace requires template llm-training and group_by group",
            )
        })?;
    if !ml_exp_core::metric_view::validate(&cfg.display) {
        return Err(parse_err(1, "invalid metric display rules"));
    }
    Ok((found_tool, cfg))
}
