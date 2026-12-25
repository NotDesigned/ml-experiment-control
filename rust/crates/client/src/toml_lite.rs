//! Shared lightweight TOML value tokenizers used by both `ml-exp.toml`
//! (`repo_config`) and batch submission specs (`batch_submit`).
//!
//! Keeping one parser avoids duplicating quote/escape/comment/array/inline-table
//! scanning across client config loaders without pulling in a full TOML dependency.

/// Strip an unquoted `# ...` comment from a single TOML line.
pub fn strip_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_double && ch == '\\' {
            escaped = true;
            continue;
        }
        if !in_single && ch == '"' {
            in_double = !in_double;
        } else if !in_double && ch == '\'' {
            in_single = !in_single;
        } else if !in_double && !in_single && ch == '#' {
            return &line[..idx];
        }
    }
    line
}

/// The whole value after `=`: an open array or inline table goes on over the next lines.
/// None when the text ends before it is closed.
pub fn whole_value<'a>(first: &str, further: &mut impl Iterator<Item = &'a str>) -> Option<String> {
    let mut value = first.trim().to_owned();
    while (value.starts_with('[') && !value.ends_with(']'))
        || (value.starts_with('{') && !value.ends_with('}'))
    {
        let piece = strip_comment(further.next()?).trim();
        if !piece.is_empty() {
            value.push(' ');
            value.push_str(piece);
        }
    }
    Some(value)
}

/// Split `s` on top-level occurrences of `sep` (ignoring separators inside single
/// or double quoted strings).
pub fn split_top_level(s: &str, sep: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    let mut start = 0;
    for (idx, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_double && ch == '\\' {
            escaped = true;
            continue;
        }
        if !in_single && ch == '"' {
            in_double = !in_double;
        } else if !in_double && ch == '\'' {
            in_single = !in_single;
        } else if !in_double && !in_single && ch == sep {
            parts.push(&s[start..idx]);
            start = idx + ch.len_utf8();
        }
    }
    parts.push(&s[start..]);
    parts
}

pub fn parse_bool(raw: &str) -> Option<bool> {
    match raw.trim() {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

pub fn parse_string(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        serde_json::from_str::<String>(s).ok()
    } else if s.len() >= 2 && s.starts_with('\'') && s.ends_with('\'') {
        Some(s[1..s.len() - 1].to_owned())
    } else {
        None
    }
}

pub fn unquote_key(raw: &str) -> String {
    parse_string(raw).unwrap_or_else(|| raw.trim().to_owned())
}

pub fn parse_scalar_as_string(raw: &str) -> Option<String> {
    if let Some(s) = parse_string(raw) {
        return Some(s);
    }
    let t = raw.trim();
    if matches!(t, "true" | "false") || t.parse::<i64>().is_ok() || t.parse::<f64>().is_ok() {
        Some(t.to_owned())
    } else {
        None
    }
}

/// Parse a strict `[ "a", "b" ]` TOML string array.
pub fn parse_string_list(raw: &str) -> Option<Vec<String>> {
    let inner = raw
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))?
        .trim();
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    for item in split_top_level(inner, ',') {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        out.push(parse_string(trimmed)?);
    }
    Some(out)
}

/// Parse `{ k = "v", ... }` inline table. When `allow_scalars` is true, bare booleans
/// and numbers are accepted and stringified; otherwise values must be quoted strings.
pub fn parse_inline_table(raw: &str, allow_scalars: bool) -> Option<Vec<(String, String)>> {
    let inner = raw
        .trim()
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))?
        .trim();
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    for entry in split_top_level(inner, ',') {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (k, v) = trimmed.split_once('=')?;
        let val = if allow_scalars {
            parse_scalar_as_string(v.trim())?
        } else {
            parse_string(v.trim())?
        };
        out.push((unquote_key(k.trim()), val));
    }
    Some(out)
}
