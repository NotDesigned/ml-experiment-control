//! The executable search path.
use super::*;

pub(super) fn normalize_runtime_path(
    environment: &mut BTreeMap<String, String>,
    relative_argv0: bool,
) {
    if relative_argv0 && !environment.contains_key("PATH") {
        environment.insert(
            "PATH".into(),
            "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin".into(),
        );
    }
    for prefix_var in ["CONDA_PREFIX", "VIRTUAL_ENV"] {
        if let Some(prefix) = environment
            .get(prefix_var)
            .map(String::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let bin = format!("{}/bin", prefix.trim_end_matches('/'));
            let mut current = environment.get("PATH").cloned().unwrap_or_default();
            prepend_path_entry(&mut current, &bin);
            if !current.is_empty() {
                environment.insert("PATH".into(), current);
            }
        }
    }
    // Written last, so directories the user named lead even an active environment.
    if let Some(prepend_raw) = environment.get("ML_EXP_PATH_PREPEND").cloned() {
        let mut current = environment.get("PATH").cloned().unwrap_or_default();
        let entries: Vec<&str> = prepend_raw
            .split(':')
            .filter(|s| !s.trim().is_empty())
            .collect();
        for entry in entries.into_iter().rev() {
            prepend_path_entry(&mut current, entry);
        }
        if !current.is_empty() {
            environment.insert("PATH".into(), current);
        }
    }
}
