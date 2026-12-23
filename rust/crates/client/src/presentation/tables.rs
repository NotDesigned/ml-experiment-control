//! Text cells, truncation, tables and the Run list.
use super::*;

pub(super) fn format_duration_short(seconds: Option<u64>) -> String {
    let Some(sec) = seconds else {
        return "-".into();
    };
    if sec < 60 {
        format!("{sec}s")
    } else if sec < 3600 {
        format!("{}m{:02}s", sec / 60, sec % 60)
    } else {
        format!("{}h{:02}m", sec / 3600, (sec % 3600) / 60)
    }
}

pub(super) fn sanitize_terminal_text(s: &str) -> String {
    s.chars()
        .map(|c| if terminal_safe(c) { c } else { ' ' })
        .collect()
}

pub(super) fn truncate_cell(s: &str, max_chars: usize) -> String {
    let clean = sanitize_terminal_text(s);
    if max_chars == 0 {
        return clean;
    }
    let count = clean.chars().count();
    if count <= max_chars {
        clean
    } else {
        let mut out: String = clean.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

pub(super) fn snap_head_end(chars: &[char], target: usize, min_len: usize) -> usize {
    if target >= chars.len() || target <= min_len {
        return target.min(chars.len());
    }
    // Prefer ending cleanly right before a `-` or `_` delimiter within 5 chars.
    let floor = target.saturating_sub(5).max(min_len);
    for idx in (floor..=target).rev() {
        if matches!(chars[idx], '-' | '_') {
            return idx;
        }
    }
    target
}

pub(super) fn snap_tail_start(chars: &[char], target_start: usize, max_len: usize) -> usize {
    let n = chars.len();
    if target_start == 0 || target_start >= n {
        return target_start.min(n);
    }
    let min_start = n.saturating_sub(max_len);
    let max_start = (target_start + 4).min(n.saturating_sub(3));
    for idx in (min_start..=target_start).rev() {
        if idx > 0 && matches!(chars[idx - 1], '-' | '_') {
            return idx;
        }
    }
    for idx in target_start..=max_start {
        if idx > 0 && matches!(chars[idx - 1], '-' | '_') {
            return idx;
        }
    }
    target_start
}

pub(super) fn middle_elide_chars(chars: &[char], max_chars: usize) -> String {
    if max_chars == 0 || chars.len() <= max_chars {
        return chars.iter().collect();
    }
    if max_chars <= 6 {
        let mut s: String = chars.iter().take(max_chars.saturating_sub(1)).collect();
        s.push('…');
        return s;
    }
    let avail = max_chars - 1;
    let raw_tail = (avail * 45 / 100).max(4);
    let raw_head = avail - raw_tail;
    let head_end = snap_head_end(chars, raw_head, 4.min(raw_head));
    let tail_budget = avail.saturating_sub(head_end);
    let raw_tail_start = chars.len().saturating_sub(tail_budget);
    let tail_start = snap_tail_start(chars, raw_tail_start, tail_budget).max(head_end);
    let mut out = String::with_capacity(max_chars + 4);
    out.extend(&chars[..head_end]);
    out.push('…');
    out.extend(&chars[tail_start..]);
    out
}

/// Disambiguating smart truncation for batches of Run IDs in `ml-exp list`,
/// `ml-exp ps`, and multi-run `ml-exp status`.
///
/// Preserves:
/// 1. Campaign/family prefix (`recon-v2…`),
/// 2. Diverging middle variant token where sibling Run IDs split (`…dec-sharew…` vs `…dec-sharp…`),
/// 3. Trailing model-size/seed suffix (`…125m-2p5b-s0` vs `…s2`).
///
/// Guarantees two distinct Run IDs in the same table never collapse to the same label.
pub fn smart_truncate_ids(ids: &[String], max_chars: usize) -> Vec<String> {
    let cleaned: Vec<Vec<char>> = ids
        .iter()
        .map(|s| sanitize_terminal_text(s).chars().collect())
        .collect();
    if max_chars == 0 {
        return cleaned.iter().map(|c| c.iter().collect()).collect();
    }
    if max_chars < 12 {
        return cleaned
            .iter()
            .map(|c| middle_elide_chars(c, max_chars))
            .collect();
    }

    let mut out: Vec<String> = Vec::with_capacity(cleaned.len());
    for (i, chars) in cleaned.iter().enumerate() {
        if chars.len() <= max_chars {
            out.push(chars.iter().collect());
            continue;
        }
        // Find longest common prefix with any distinct sibling ID in the table.
        let mut best_lcp = 0usize;
        for (j, other) in cleaned.iter().enumerate() {
            if i == j || other == chars {
                continue;
            }
            let lcp = chars
                .iter()
                .zip(other.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if lcp > best_lcp {
                best_lcp = lcp;
            }
        }
        if best_lcp < 10 {
            out.push(middle_elide_chars(chars, max_chars));
            continue;
        }
        // Snap back to the start of the diverging `-`/`_`-delimited token (and include
        // one short preceding context token like `dec-` when room allows).
        let mut tok_start = best_lcp;
        while tok_start > 0 && !matches!(chars[tok_start - 1], '-' | '_') {
            tok_start -= 1;
        }
        let mut ctx_start = tok_start;
        if tok_start >= 2 {
            let mut prev = tok_start - 1;
            while prev > 0 && !matches!(chars[prev - 1], '-' | '_') {
                prev -= 1;
            }
            if tok_start - prev <= 6 {
                ctx_start = prev;
            }
        }
        let rem_with_ctx = chars.len() - ctx_start;
        let rem_tok = chars.len() - tok_start;
        let min_head = 8usize;
        if min_head + 1 + rem_with_ctx <= max_chars {
            let head_budget = max_chars - 1 - rem_with_ctx;
            let head_end = snap_head_end(chars, head_budget, 6.min(head_budget));
            let mut s = String::with_capacity(max_chars + 4);
            s.extend(&chars[..head_end]);
            s.push('…');
            s.extend(&chars[ctx_start..]);
            out.push(s);
        } else if min_head + 1 + rem_tok <= max_chars {
            let head_budget = max_chars - 1 - rem_tok;
            let head_end = snap_head_end(chars, head_budget, 6.min(head_budget));
            let mut s = String::with_capacity(max_chars + 4);
            s.extend(&chars[..head_end]);
            s.push('…');
            s.extend(&chars[tok_start..]);
            out.push(s);
        } else {
            // Two-ellipsis form: `head…diverging-mid…tail`
            let avail = max_chars.saturating_sub(2);
            let head_target = (avail / 4).clamp(6, 10);
            let head_end = snap_head_end(chars, head_target, 5);
            let tail_target = (avail / 4).clamp(6, 10);
            let raw_tail_start = chars.len().saturating_sub(tail_target);
            let tail_start = snap_tail_start(chars, raw_tail_start, tail_target + 2);
            let tail_len = chars.len().saturating_sub(tail_start);
            let mid_budget = avail.saturating_sub(head_end + tail_len).max(4);
            let mid_start = if ctx_start + mid_budget <= tail_start {
                ctx_start
            } else {
                tok_start.min(tail_start.saturating_sub(mid_budget))
            };
            let mid_end = (mid_start + mid_budget).min(tail_start);
            let mid_clean_end =
                if mid_end > mid_start + 3 && matches!(chars[mid_end - 1], '-' | '_') {
                    mid_end - 1
                } else {
                    mid_end
                };
            let mut s = String::with_capacity(max_chars + 6);
            s.extend(&chars[..head_end]);
            s.push('…');
            s.extend(&chars[mid_start..mid_clean_end]);
            s.push('…');
            s.extend(&chars[tail_start..]);
            out.push(s);
        }
    }

    // Final collision-avoidance pass: ensure no two distinct input IDs share an identical rendering.
    for i in 0..out.len() {
        for j in (i + 1)..out.len() {
            if out[i] == out[j] && cleaned[i] != cleaned[j] {
                let diff_at = cleaned[i]
                    .iter()
                    .zip(cleaned[j].iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                for &k in &[i, j] {
                    let c = &cleaned[k];
                    let avail = max_chars.saturating_sub(2);
                    let h = 6.min(avail / 3);
                    let t = 6.min(avail / 3);
                    let m = avail.saturating_sub(h + t).max(3);
                    let ms = diff_at.saturating_sub(1).min(c.len().saturating_sub(m + t));
                    let me = (ms + m).min(c.len().saturating_sub(t));
                    let ts = c.len().saturating_sub(t).max(me);
                    let mut s = String::with_capacity(max_chars + 6);
                    s.extend(&c[..h.min(ms)]);
                    s.push('…');
                    s.extend(&c[ms..me]);
                    s.push('…');
                    s.extend(&c[ts..]);
                    out[k] = s;
                }
            }
        }
    }
    out
}

pub(super) fn fmt_metric_number(v: &Value) -> String {
    match v.as_f64() {
        Some(f) if f.abs() >= 1000.0 => format!("{f:.1}"),
        Some(f) if f.abs() >= 100.0 => format!("{f:.2}"),
        Some(f) if f.abs() >= 0.001 || f == 0.0 => format!("{f:.4}"),
        Some(f) => format!("{f:.3e}"),
        None => text(v, "-"),
    }
}

pub(crate) fn fmt_table(headers: &[String], rows: &[Vec<String>]) -> String {
    let ncols = headers.len();
    let mut widths: Vec<usize> = headers.iter().map(|h| h.chars().count()).collect();
    for r in rows {
        for (i, cell) in r.iter().take(ncols).enumerate() {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }
    let fmt_row = |cols: &[String]| -> String {
        let mut line = String::new();
        for (i, col) in cols.iter().take(ncols).enumerate() {
            if i + 1 == ncols {
                line.push_str(col);
            } else {
                let pad = widths[i].saturating_sub(col.chars().count()) + 2;
                line.push_str(col);
                for _ in 0..pad {
                    line.push(' ');
                }
            }
        }
        line
    };
    let mut out = fmt_row(headers);
    for r in rows {
        out.push('\n');
        out.push_str(&fmt_row(r));
    }
    out
}

/// Compact tabular overview for `ml-exp list`.
pub fn run_list(value: &Value) -> String {
    run_list_with_options(value, false, false)
}

pub fn run_list_filtered(value: &Value, hide_unsubmitted: bool) -> String {
    run_list_with_options(value, hide_unsubmitted, false)
}
