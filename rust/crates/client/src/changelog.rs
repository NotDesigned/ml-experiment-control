//! Offline release-notes viewer backed by the embedded `rust/CHANGELOG.md` and `rust/changelog/`.
use crate::update::parse_semver;
use serde::Serialize;
use serde_json::{Value, json};

/// Newest first. Entries move from the first file to an archive when it grows too long.
const RAW_CHANGELOG: &str = concat!(
    include_str!("../../../CHANGELOG.md"),
    include_str!("../../../changelog/0.41.0-0.43.1.md"),
    include_str!("../../../changelog/0.21-0.40.md"),
);

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Entry {
    pub version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub date: Option<String>,
    pub notes: String,
}

fn normalize_version_arg(raw: &str) -> &str {
    let s = raw.trim();
    s.strip_prefix("native-v")
        .or_else(|| s.strip_prefix('v'))
        .or_else(|| s.strip_prefix('V'))
        .unwrap_or(s)
}

/// Parse `## <version> (<date>)` or `## <version>` sections from markdown.
pub fn parse(raw: &str) -> Vec<Entry> {
    let mut entries = Vec::new();
    let mut current_ver: Option<String> = None;
    let mut current_date: Option<String> = None;
    let mut buf = Vec::<&str>::new();

    let flush = |entries: &mut Vec<Entry>,
                 ver: &mut Option<String>,
                 date: &mut Option<String>,
                 buf: &mut Vec<&str>| {
        if let Some(version) = ver.take() {
            let notes = buf.join("\n").trim().to_owned();
            entries.push(Entry {
                version,
                date: date.take(),
                notes,
            });
        }
        buf.clear();
    };

    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("## ") {
            flush(&mut entries, &mut current_ver, &mut current_date, &mut buf);
            let header = rest.trim();
            let (ver_part, date_part) = match header.split_once('(') {
                Some((v, d)) => (
                    v.trim(),
                    d.trim().strip_suffix(')').map(|s| s.trim().to_owned()),
                ),
                None => (header, None),
            };
            let normalized = normalize_version_arg(ver_part);
            if !normalized.is_empty() {
                current_ver = Some(normalized.to_owned());
                current_date = date_part.filter(|d| !d.is_empty());
            }
        } else if current_ver.is_some() {
            buf.push(line);
        }
    }
    flush(&mut entries, &mut current_ver, &mut current_date, &mut buf);
    entries
}

pub fn all_entries() -> Vec<Entry> {
    parse(RAW_CHANGELOG)
}

/// Filter embedded changelog entries according to CLI options.
pub fn select(
    version: Option<&str>,
    since: Option<&str>,
    all: bool,
    limit: usize,
) -> Result<(Vec<Entry>, usize), String> {
    let entries = all_entries();
    let total = entries.len();
    if let Some(raw_ver) = version {
        let wanted = normalize_version_arg(raw_ver);
        if let Some(found) = entries.into_iter().find(|e| e.version == wanted) {
            return Ok((vec![found], total));
        }
        return Err(format!(
            "no changelog entry found for version `{wanted}` (run `ml-exp changelog --all` to list available versions)"
        ));
    }
    if let Some(raw_since) = since {
        let base_str = normalize_version_arg(raw_since);
        let base = parse_semver(base_str).ok_or_else(|| {
            format!("invalid `--since` version `{raw_since}` (expected semver like `0.22.0`)")
        })?;
        let newer: Vec<Entry> = entries
            .into_iter()
            .filter(|e| parse_semver(&e.version).is_some_and(|v| v > base))
            .collect();
        return Ok((newer, total));
    }
    if all {
        return Ok((entries, total));
    }
    let count = limit.max(1);
    Ok((entries.into_iter().take(count).collect(), total))
}

pub fn render_text(selected: &[Entry], total: usize, since: Option<&str>) -> String {
    let current = env!("CARGO_PKG_VERSION");
    if selected.is_empty() {
        if let Some(base) = since {
            return format!(
                "ml-exp {current}: no changelog entries newer than v{}.",
                normalize_version_arg(base)
            );
        }
        return format!("ml-exp {current}: no changelog entries.");
    }
    let mut lines = Vec::new();
    if let Some(base) = since {
        lines.push(format!(
            "What's new in ml-exp since v{} ({} release{}):",
            normalize_version_arg(base),
            selected.len(),
            if selected.len() == 1 { "" } else { "s" }
        ));
    } else if selected.len() < total {
        lines.push(format!(
            "ml-exp {current} changelog (showing {} of {total} releases; use `--all`, `--version <VER>`, or `--since <VER>`)",
            selected.len()
        ));
    } else {
        lines.push(format!("ml-exp {current} changelog ({total} releases)"));
    }
    for entry in selected {
        lines.push(String::new());
        match &entry.date {
            Some(date) => lines.push(format!("## {} ({date})", entry.version)),
            None => lines.push(format!("## {}", entry.version)),
        }
        if !entry.notes.is_empty() {
            lines.push(entry.notes.clone());
        }
    }
    lines.join("\n")
}

pub fn to_json(selected: &[Entry], total: usize) -> Value {
    json!({
        "current_version": env!("CARGO_PKG_VERSION"),
        "total_releases": total,
        "entries": selected,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_package_version_has_changelog_entry() {
        let entries = all_entries();
        let current = env!("CARGO_PKG_VERSION");
        assert!(
            entries.iter().any(|e| e.version == current),
            "rust/CHANGELOG.md is missing an entry for current version {current}"
        );
        // Most recent entry should be the current version (entries ordered newest-first).
        assert_eq!(
            entries.first().map(|e| e.version.as_str()),
            Some(current),
            "rust/CHANGELOG.md top entry should match CARGO_PKG_VERSION ({current})"
        );
    }

    #[test]
    fn an_archive_adds_no_text_to_the_entry_before_it() {
        let titled = |e: &Entry| e.notes.lines().any(|line| line.starts_with("# "));
        assert!(!all_entries().iter().any(titled));
    }

    #[test]
    fn entries_are_strictly_descending_semver() {
        let entries = all_entries();
        assert!(entries.len() >= 5);
        for pair in entries.windows(2) {
            let a = parse_semver(&pair[0].version).expect("valid semver");
            let b = parse_semver(&pair[1].version).expect("valid semver");
            assert!(
                a > b,
                "changelog entries must be strictly descending: {} should be > {}",
                pair[0].version,
                pair[1].version
            );
        }
    }

    #[test]
    fn select_supports_version_since_all_and_limit() {
        let (one, total) = select(Some("v0.23.0"), None, false, 3).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].version, "0.23.0");
        assert!(one[0].notes.contains("--max-continuations"));

        let (native_prefixed, _) = select(Some("native-v0.22.0"), None, false, 3).unwrap();
        assert_eq!(native_prefixed[0].version, "0.22.0");

        let (since_220, _) = select(None, Some("0.22.0"), false, 3).unwrap();
        assert!(since_220.iter().all(|e| e.version != "0.22.0"));
        assert!(since_220.iter().any(|e| e.version == "0.23.0"));
        assert!(since_220.iter().any(|e| e.version == "0.22.1"));

        let (limited, _) = select(None, None, false, 2).unwrap();
        assert_eq!(limited.len(), 2);

        let (everything, _) = select(None, None, true, 1).unwrap();
        assert_eq!(everything.len(), total);

        assert!(select(Some("9.9.9"), None, false, 3).is_err());
        assert!(select(None, Some("not-a-version"), false, 3).is_err());
    }
}
