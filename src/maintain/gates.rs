//! Model-free certification gates for patches. Every gate verdict is
//! recorded; a single fail (outside the skippable set) reverts the
//! patch and the file stays byte-identical.

use std::path::Path;
use std::sync::Arc;

use crate::config::Settings;

/// File under repair with the proposed full text.
pub struct ChangedFile<'a> {
    /// Workspace-relative or absolute path.
    pub path: &'a Path,
    /// Live bytes before the patch.
    pub before: &'a str,
    /// Proposed full text.
    pub after: &'a str,
}

/// Gate inputs.
pub struct GateCtx<'a> {
    /// Content hash at analysis time (P1 optimistic concurrency).
    pub pre_hash: String,
    /// Protected path globs.
    pub protected_globs: &'a [String],
    /// Declared fix class for the shape check.
    pub fix_class: &'a str,
    /// Patch byte cap.
    pub max_bytes: usize,
    /// Changed-line cap.
    pub max_changed_lines: usize,
    /// Diagnostic codes before the patch (P5 shrink witness).
    pub before_diags: &'a [String],
    /// Settings for parser construction and rustfmt edition.
    pub settings: Arc<Settings>,
}

/// Gate outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateOutcome {
    /// Certified.
    Pass,
    /// Refused with a reason; the patch reverts.
    Fail(String),
    /// Not applicable; passes only for P5/P7/P8.
    Skip,
}

/// One gate verdict, in run order.
#[derive(Debug, Clone)]
pub struct GateVerdict {
    /// Gate id (`P1`..`P8`).
    pub id: &'static str,
    /// Verdict.
    pub outcome: GateOutcome,
}

/// Run the certification gates over one proposed patch.
#[must_use]
pub fn run_gates(file: &ChangedFile, ctx: &GateCtx) -> Vec<GateVerdict> {
    let changed = changed_lines(file.before, file.after);
    vec![
        GateVerdict {
            id: "P1",
            outcome: check_precondition(file, ctx),
        },
        GateVerdict {
            id: "P2",
            outcome: check_scope(file, ctx, &changed),
        },
        GateVerdict {
            id: "P3",
            outcome: check_parse(file, ctx),
        },
        GateVerdict {
            id: "P4",
            outcome: check_format_stable(file),
        },
        GateVerdict {
            id: "P5",
            outcome: check_diagnostics(ctx),
        },
        GateVerdict {
            id: "P6",
            outcome: check_size(file, ctx),
        },
        GateVerdict {
            id: "P7",
            outcome: GateOutcome::Skip,
        },
        GateVerdict {
            id: "P8",
            outcome: GateOutcome::Skip,
        },
        GateVerdict {
            id: "P10",
            outcome: check_edit_shape(file, ctx),
        },
    ]
}

/// Certification rule: every gate passes, except P5/P7/P8 which may
/// skip (no diagnostics in scope, no runner supplied). A skip anywhere
/// else reverts, exactly like a fail.
#[must_use]
pub fn gates_passed(verdicts: &[GateVerdict]) -> bool {
    verdicts.iter().all(|verdict| match &verdict.outcome {
        GateOutcome::Pass => true,
        GateOutcome::Skip => matches!(verdict.id, "P5" | "P7" | "P8"),
        GateOutcome::Fail(_) => false,
    })
}

/// P1: the live file still hashes to the analysis-time content.
fn check_precondition(file: &ChangedFile, ctx: &GateCtx) -> GateOutcome {
    let live_hash = crate::indexing::calculate_hash(file.before);
    if live_hash == ctx.pre_hash {
        GateOutcome::Pass
    } else {
        GateOutcome::Fail("live bytes moved under the patch".to_string())
    }
}

/// Changed line indices in before/after, via common prefix/suffix.
/// A sound over-approximation for scope checks: common regions are
/// truly unchanged, everything between may have changed. Never use
/// these counts for size caps (multi-hunk reflows overcount); P6
/// measures with an LCS count instead.
fn changed_lines(before: &str, after: &str) -> (Vec<usize>, Vec<usize>) {
    let before_lines: Vec<&str> = before.lines().collect();
    let after_lines: Vec<&str> = after.lines().collect();
    let mut prefix = 0usize;
    while prefix < before_lines.len()
        && prefix < after_lines.len()
        && before_lines[prefix] == after_lines[prefix]
    {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < before_lines.len().saturating_sub(prefix)
        && suffix < after_lines.len().saturating_sub(prefix)
        && before_lines[before_lines.len() - 1 - suffix]
            == after_lines[after_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }
    let removed = (prefix..before_lines.len().saturating_sub(suffix)).collect();
    let added = (prefix..after_lines.len().saturating_sub(suffix)).collect();
    (removed, added)
}

/// P2: protected globs and test spans never take a non-whitespace edit.
fn check_scope(
    file: &ChangedFile,
    ctx: &GateCtx,
    changed: &(Vec<usize>, Vec<usize>),
) -> GateOutcome {
    let path = file.path.to_string_lossy();
    for glob in ctx.protected_globs {
        if glob_match(glob, &path) {
            return GateOutcome::Fail(format!("protected path {glob}"));
        }
    }
    let test_lines = test_span_lines(file.before);
    let (removed, added) = changed;
    for line in removed.iter().chain(added.iter()) {
        if test_lines.contains(line) {
            return GateOutcome::Fail("patch touches test spans".to_string());
        }
    }
    GateOutcome::Pass
}

/// Line indices covered by `#[cfg(test)] mod tests` bodies.
fn test_span_lines(text: &str) -> Vec<usize> {
    let spans = crate::maintain::test_spans(text);
    // Line-start offsets, then binary search per span bound.
    let mut starts = vec![0usize];
    for (offset, byte) in text.bytes().enumerate() {
        if byte == b'\n' {
            starts.push(offset + 1);
        }
    }
    let line_of = |offset: usize| {
        starts
            .partition_point(|start| *start <= offset)
            .saturating_sub(1)
    };
    let mut lines = Vec::new();
    for (start, end) in spans {
        let first = line_of(start as usize);
        let last = line_of(end.saturating_sub(1) as usize);
        lines.extend(first..=last);
    }
    lines.sort_unstable();
    lines.dedup();
    lines
}

/// Minimal glob: `*` spans within a segment, `**` spans segments.
fn glob_match(glob: &str, path: &str) -> bool {
    fn one(pattern: &str, text: &str) -> bool {
        let mut px = pattern.as_bytes();
        let mut tx = text.as_bytes();
        while !px.is_empty() {
            if px[0] == b'*' {
                px = &px[1..];
                if px.is_empty() {
                    return true;
                }
                for i in 0..=tx.len() {
                    if one(
                        std::str::from_utf8(px).unwrap_or(""),
                        std::str::from_utf8(&tx[i..]).unwrap_or(""),
                    ) {
                        return true;
                    }
                }
                return false;
            }
            if tx.is_empty() || px[0] != tx[0] {
                return false;
            }
            px = &px[1..];
            tx = &tx[1..];
        }
        tx.is_empty()
    }
    fn many(pattern: &[&str], text: &[&str]) -> bool {
        if pattern.is_empty() {
            return text.is_empty();
        }
        if pattern[0] == "**" {
            return (0..=text.len()).any(|i| many(&pattern[1..], &text[i..]));
        }
        if text.is_empty() || !one(pattern[0], text[0]) {
            return false;
        }
        many(&pattern[1..], &text[1..])
    }
    many(
        &glob.split('/').collect::<Vec<_>>(),
        &path.split('/').collect::<Vec<_>>(),
    )
}

/// P3: the patched text parses and yields symbols.
fn check_parse(file: &ChangedFile, ctx: &GateCtx) -> GateOutcome {
    match parse_symbols(file.path, file.after, ctx) {
        Some(symbols) if !symbols.is_empty() => GateOutcome::Pass,
        Some(_) => GateOutcome::Fail("patched file yields no symbols".to_string()),
        None => GateOutcome::Fail("patched file does not parse".to_string()),
    }
}

/// Symbol multiset of a text: sorted `kind::name` rows.
fn parse_symbols(path: &Path, text: &str, ctx: &GateCtx) -> Option<Vec<String>> {
    use crate::indexing::pipeline::types::FileContent;
    crate::indexing::pipeline::init_parser_cache(Arc::clone(&ctx.settings));
    let content = FileContent::new(
        path.to_path_buf(),
        text.to_string(),
        crate::indexing::calculate_hash(text),
    );
    let parsed = crate::indexing::pipeline::ParseStage::new(Arc::clone(&ctx.settings))
        .parse(content)
        .ok()?;
    let mut symbols: Vec<String> = parsed
        .raw_symbols
        .iter()
        .map(|symbol| format!("{:?}::{}", symbol.kind, symbol.name.as_ref()))
        .collect();
    symbols.sort();
    Some(symbols)
}

/// P4: the patched text is rustfmt-stable.
fn check_format_stable(file: &ChangedFile) -> GateOutcome {
    match crate::maintain::rustfmt_check_ok(file.path, file.after) {
        Some(true) => GateOutcome::Pass,
        Some(false) => GateOutcome::Fail("patched text is not rustfmt-stable".to_string()),
        None => GateOutcome::Fail("rustfmt unavailable".to_string()),
    }
}

/// P5: diagnostics witness is the next wave's clippy, not the patch;
/// without an after-set there is nothing to compare, so this skips.
fn check_diagnostics(_ctx: &GateCtx) -> GateOutcome {
    GateOutcome::Skip
}

/// P6: byte and changed-line caps bound every patch. Changed lines
/// come from an LCS count, not prefix/suffix ranges: two separated
/// reflows would otherwise bill every line between them.
fn check_size(file: &ChangedFile, ctx: &GateCtx) -> GateOutcome {
    if file.after.len() > ctx.max_bytes {
        return GateOutcome::Fail(format!("patch exceeds byte cap {}", ctx.max_bytes));
    }
    let changed_count = changed_line_count(file.before, file.after);
    if changed_count > ctx.max_changed_lines {
        return GateOutcome::Fail(format!(
            "patch touches {changed_count} lines over cap {}",
            ctx.max_changed_lines
        ));
    }
    GateOutcome::Pass
}

/// LCS-based changed-line count: removed plus added lines. Two-row
/// DP is O(n*m) time with O(m) memory; huge files fall back to the
/// sound prefix/suffix over-approximation as a cost control.
fn changed_line_count(before: &str, after: &str) -> usize {
    let a: Vec<&str> = before.lines().collect();
    let b: Vec<&str> = after.lines().collect();
    if a.len().saturating_mul(b.len()) > 25_000_000 {
        let (removed, added) = changed_lines(before, after);
        return removed.len().max(added.len());
    }
    let mut prev = vec![0u32; b.len() + 1];
    let mut curr = vec![0u32; b.len() + 1];
    for row in &a {
        for (j, cell) in b.iter().enumerate() {
            curr[j + 1] = if row == cell {
                prev[j] + 1
            } else {
                prev[j + 1].max(curr[j])
            };
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    let lcs = prev[b.len()] as usize;
    (a.len() - lcs) + (b.len() - lcs)
}

/// P10 shape check: a formatter adds and removes nothing, so the
/// symbol multiset must be identical before and after. Other classes
/// pass: caps, parse, and scope certify those instances, and class
/// allowlisting is the wave loop's job. (A whitespace-only comparison
/// would false-fire: rustfmt legitimately drops redundant braces.)
fn check_edit_shape(file: &ChangedFile, ctx: &GateCtx) -> GateOutcome {
    if ctx.fix_class != "rustfmt" {
        return GateOutcome::Pass;
    }
    match (
        parse_symbols(file.path, file.before, ctx),
        parse_symbols(file.path, file.after, ctx),
    ) {
        (Some(before), Some(after)) if before == after => GateOutcome::Pass,
        (Some(_), Some(_)) => GateOutcome::Fail("rustfmt changed the symbol set".to_string()),
        _ => GateOutcome::Fail("symbol comparison unavailable".to_string()),
    }
}

/// Verified disposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixVerdict {
    /// Gates green: the write-back stands.
    Kept,
    /// Any gate red: original bytes stand, nothing was written.
    Reverted,
}

/// Verified-apply report for the journal.
#[derive(Debug, Clone)]
pub struct FixReport {
    /// Disposition.
    pub verdict: FixVerdict,
    /// Every gate verdict, in order.
    pub gates: Vec<GateVerdict>,
    /// Captured gate output for review.
    pub gate_output: String,
}

impl FixReport {
    /// Whether the patch was kept.
    #[must_use]
    pub fn is_kept(&self) -> bool {
        self.verdict == FixVerdict::Kept
    }
}

/// Apply one full-text patch under gates: certify, then write back
/// atomically only when every required gate passes. A refusal leaves
/// the file byte-identical.
pub fn apply_verified_patch(path: &Path, new_text: &str, ctx: &GateCtx) -> FixReport {
    let live = std::fs::read_to_string(path).unwrap_or_default();
    let file = ChangedFile {
        path,
        before: &live,
        after: new_text,
    };
    let gates = run_gates(&file, ctx);
    let mut gate_output = String::new();
    for verdict in &gates {
        use std::fmt::Write as _;
        let _ = writeln!(
            gate_output,
            "{}: {:?}",
            verdict.id,
            match &verdict.outcome {
                GateOutcome::Pass => "pass".to_string(),
                GateOutcome::Skip => "skip".to_string(),
                GateOutcome::Fail(detail) => format!("fail: {detail}"),
            }
        );
    }
    if !gates_passed(&gates) {
        return FixReport {
            verdict: FixVerdict::Reverted,
            gates,
            gate_output,
        };
    }
    if write_atomic(path, new_text.as_bytes()).is_err() {
        return FixReport {
            verdict: FixVerdict::Reverted,
            gates,
            gate_output,
        };
    }
    FixReport {
        verdict: FixVerdict::Kept,
        gates,
        gate_output,
    }
}

/// Atomic write: temp plus rename, so a kill never leaves a half file.
fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("codanna-fix.tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}
