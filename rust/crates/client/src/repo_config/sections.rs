//! Parse the sections of ml-exp.toml.
use super::*;

#[derive(PartialEq, Eq)]
enum Section {
    Workspace,
    Display(String),
    Periodic,
    Settings(Target, Part),
    Ignored,
}
/// Whose settings a table holds.
#[derive(PartialEq, Eq)]
enum Target {
    Top,
    Executor(String),
    Profile(String),
}
#[derive(PartialEq, Eq)]
enum Part {
    Root,
    Env,
    Data,
}

/// Read a header without spaces. pyproject.toml needs the `tool.ml-exp` prefix, and
/// ml-exp.toml may leave out `ml-exp`.
fn settings_section(header: &str, pyproject: bool) -> Section {
    let own = if pyproject {
        header.strip_prefix("tool.").unwrap_or_default()
    } else {
        header
    };
    let prefixed = own
        .strip_prefix("ml-exp")
        .or_else(|| own.strip_prefix("ml_exp"));
    if prefixed == Some("") {
        return Section::Settings(Target::Top, Part::Root);
    }
    let name = match prefixed.and_then(|rest| rest.strip_prefix('.')) {
        Some(name) => name,
        None if pyproject => return Section::Ignored,
        None => own,
    };
    let after = |plural, singular| {
        name.strip_prefix(plural)
            .or_else(|| name.strip_prefix(singular))
    };
    if name == "env" {
        Section::Settings(Target::Top, Part::Env)
    } else if name == "data" {
        Section::Settings(Target::Top, Part::Data)
    } else if let Some(rest) = after("executors.", "executor.") {
        named_section(rest, Target::Executor)
    } else if let Some(rest) = after("profiles.", "profile.") {
        named_section(rest, Target::Profile)
    } else {
        Section::Ignored
    }
}

fn named_section(rest: &str, target: fn(String) -> Target) -> Section {
    let (name, part) = if let Some(name) = rest.strip_suffix(".env") {
        (name, Part::Env)
    } else if let Some(name) = rest.strip_suffix(".data") {
        (name, Part::Data)
    } else {
        (rest, Part::Root)
    };
    let name = unquote_key(name);
    if name.is_empty() || part == Part::Root && name.contains('.') {
        Section::Ignored
    } else {
        Section::Settings(target(name), part)
    }
}

pub(super) fn parse_sections(text: &str, pyproject: bool) -> Result<(bool, RepoConfig), Error> {
    let mut cfg = RepoConfig::default();
    let mut section = if pyproject {
        Section::Ignored
    } else {
        Section::Settings(Target::Top, Part::Root)
    };
    let mut found_tool = !pyproject;
    let mut workspace = None;

    let mut lines = text.lines().enumerate().peekable();
    while let Some((lineno, raw_line)) = lines.next() {
        let line = strip_comment(raw_line).trim();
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
            section = settings_section(&norm, pyproject);
            found_tool |= section != Section::Ignored;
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
            let piece = strip_comment(next_raw).trim();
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
                    "command" => serde_json::json!(parse_string_list(&rhs).ok_or_else(bad)?),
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
            Section::Settings(target, part) => {
                let config = match target {
                    Target::Top => &mut cfg,
                    Target::Executor(name) => cfg.executors.entry(name.clone()).or_default(),
                    Target::Profile(name) => cfg.profiles.entry(name.clone()).or_default(),
                };
                match part {
                    Part::Root => apply_root_key(config, &key, &rhs, lineno + 1)?,
                    Part::Env => {
                        let val = parse_scalar_as_string(&rhs)
                            .ok_or_else(|| parse_err(lineno + 1, "invalid env string"))?;
                        config.env.insert(key, val);
                    }
                    Part::Data => {
                        let val = parse_string(&rhs)
                            .ok_or_else(|| parse_err(lineno + 1, "data target must be a string"))?;
                        let parsed = submit::parse_data(&format!("{key}={val}"))
                            .map_err(|e| parse_err(lineno + 1, &e))?;
                        config.data.retain(|(n, _)| n != &parsed.0);
                        config.data.push(parsed);
                    }
                }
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
