//! Wave loop over dirty files to the fixpoint: one clippy per
//! affected package per wave, per-file rungs (format, suggestions,
//! triage), attempt budgets keyed on diagnostic lines, a breaker, and
//! a final witness rerun. Converged files stay converged.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::config::{DecisionConfig, Settings};
use crate::decision::DecideBackend;
use crate::maintain::breaker::{BreakerConfig, LoopBreaker};
use crate::maintain::{ClippyReport, apply_journaled, fix_class_for_code, is_denied_code};
use crate::query::debug_emit;

/// Runner: one clippy invocation per package directory per wave.
pub type ClippyRunner = Arc<dyn Fn(&Path) -> std::io::Result<ClippyReport> + Send + Sync>;

/// Import-candidate resolver for the `import` recipe: unresolved name
/// to candidate `use` paths. The CLI wires codanna's own search.
pub type ImportResolver<'a> = Box<dyn Fn(&str) -> Vec<String> + Send + Sync + 'a>;

/// Decision judge for the triage rung (closed verdicts only).
#[derive(Clone)]
pub struct DecideCtx {
    /// Judge backend.
    pub backend: Arc<dyn DecideBackend>,
    /// Shadow twin for agreement diffs; never serves.
    pub twin: Option<Arc<dyn DecideBackend>>,
    /// Gate config (thresholds, caps, enforce posture).
    pub config: Arc<DecisionConfig>,
}

/// Wave-loop inputs.
pub struct WaveCtx<'a> {
    /// Journal directory for kept edits.
    pub journal_dir: PathBuf,
    /// Settings for parser construction (P3) and policy reads.
    pub settings: Arc<Settings>,
    /// Protected path globs.
    pub protected_globs: &'a [String],
    /// Attempts per file before forced escalation.
    pub max_attempts: u32,
    /// Wave budget for one run.
    pub max_waves: usize,
    /// Fix classes the loop may auto-execute.
    pub mechanical_classes: &'a [String],
    /// Classes or codes held for approval even when mechanical.
    pub requires_approval: &'a [String],
    /// Patch byte cap.
    pub max_bytes: usize,
    /// Changed-line cap.
    pub max_changed_lines: usize,
    /// One clippy invocation per affected package.
    pub clippy: ClippyRunner,
    /// Decision judge for the triage rung (None holds everything).
    pub decide: Option<DecideCtx>,
    /// Import-candidate resolver for the `import` recipe.
    pub resolve_import: Option<ImportResolver<'a>>,
}

/// One escalated file with its requeue fingerprint.
#[derive(Debug, Clone, Default)]
pub struct Escalation {
    /// File path, as passed in.
    pub file: String,
    /// 1-based broken lines in the escalating wave, sorted and deduped.
    pub lines: Vec<u32>,
    /// Stable fingerprint (file plus diagnostic codes plus reason).
    pub fingerprint: String,
    /// Why the ladder stopped.
    pub reason: String,
    /// Rendered compiler/lint diagnostics for the handoff.
    pub detail: String,
}

/// Per-file residual diagnostics after the last fix attempt.
#[derive(Debug, Clone, Default)]
pub struct FileFeedback {
    /// File path, as passed in.
    pub file: String,
    /// Diagnostic codes seen for this file.
    pub codes: Vec<String>,
    /// Rendered diagnostics, each with its source snippet.
    pub rendered: Vec<String>,
}

/// Package-level failure that could not be attributed to one file.
#[derive(Debug, Clone, Default)]
pub struct PackageFailure {
    /// Package directory.
    pub package: String,
    /// Rendered compiler/lint detail.
    pub detail: String,
}

/// Wave-loop outcome for the run report.
#[derive(Debug, Clone, Default)]
pub struct WaveReport {
    /// Waves executed.
    pub waves_run: usize,
    /// Files formatted and kept.
    pub formatted: usize,
    /// Files fixed at any rung and kept.
    pub fixed: usize,
    /// Files kept by any rung, sorted (drives format + reindex finalize).
    pub fixed_files: Vec<String>,
    /// Escalated files with fingerprints.
    pub escalated: Vec<Escalation>,
    /// Clippy invocations spent (one per affected package per wave).
    pub clippy_invocations: usize,
    /// Compiler-error fixes kept (mutability, imports).
    pub compile_fixed: usize,
    /// Files with residual diagnostics after the final witness.
    pub residual: Vec<String>,
    /// Per-file diagnostic detail for the handoff.
    pub feedback: Vec<FileFeedback>,
    /// Package-level failures not attributable to one file.
    pub package_failures: Vec<PackageFailure>,
    /// Stop reason when the loop did not reach the fixpoint.
    pub stopped: Option<String>,
    /// Explicit witness verdict: set, never inferred from `stopped`.
    pub witness_clean: bool,
}

impl WaveReport {
    /// Contract exit for the run: systemic halts block automation,
    /// escalations and other stops are recoverable errors, and a clean
    /// witness without either is success.
    #[must_use]
    pub fn exit_code(&self) -> crate::io::ExitCode {
        use crate::io::ExitCode;
        if self
            .stopped
            .as_deref()
            .is_some_and(|stop| stop.contains("systemic"))
        {
            return ExitCode::BlockingError;
        }
        if !self.escalated.is_empty() || !self.package_failures.is_empty() {
            return ExitCode::GeneralError;
        }
        if self.stopped.is_some() || !self.witness_clean {
            return ExitCode::GeneralError;
        }
        ExitCode::Success
    }
}

/// One file's diagnostics as `(package, report index)` pairs in
/// package order, so multi-package runs stay deterministic.
type FileDiags = HashMap<PathBuf, Vec<(PathBuf, usize)>>;

/// Run the fix loop over dirty files to the fixpoint.
pub fn run_fix_waves(files: &[PathBuf], ctx: &WaveCtx) -> WaveReport {
    crate::indexing::pipeline::init_parser_cache(Arc::clone(&ctx.settings));
    let mut report = WaveReport::default();
    let mut attempts: HashMap<PathBuf, u32> = HashMap::new();
    let mut last_lines: HashMap<PathBuf, Vec<u32>> = HashMap::new();
    let mut converged: HashSet<PathBuf> = HashSet::new();
    let mut kept_patch: HashMap<PathBuf, String> = HashMap::new();
    let mut breaker = LoopBreaker::new(BreakerConfig::strict());

    while report.waves_run < ctx.max_waves {
        let dirty: Vec<PathBuf> = files
            .iter()
            .filter(|path| {
                attempts.get(*path).copied().unwrap_or(0) < ctx.max_attempts
                    && !converged.contains(*path)
            })
            .cloned()
            .collect();
        if dirty.is_empty() {
            break;
        }
        report.waves_run += 1;
        let mut kept_this_wave = false;
        let converged_before_wave = converged.len();
        let escalated_at_wave_start = report.escalated.len();

        // One clippy per affected package; detached files format only.
        let mut packages: HashMap<PathBuf, Vec<PathBuf>> = HashMap::new();
        for path in &dirty {
            if let Some(root) = crate::maintain::package_root(path) {
                packages.entry(root).or_default().push(path.clone());
            }
        }
        let mut package_names: Vec<PathBuf> = packages.keys().cloned().collect();
        package_names.sort();
        // Heartbeat: each wave shells out to cargo per package, which
        // reads as a freeze without this line. One line per wave, not
        // per package; stderr keeps machine-readable stdout parseable.
        eprintln!(
            "fix: pass {}/{} ({} files)...",
            report.waves_run,
            ctx.max_waves,
            dirty.len()
        );
        let mut reports: HashMap<PathBuf, ClippyReport> = HashMap::new();
        let mut diags: FileDiags = HashMap::new();
        for package in &package_names {
            report.clippy_invocations += 1;
            if let Ok(parsed) = (ctx.clippy)(package) {
                for (name, indices) in crate::maintain::attribute_diagnostics(&parsed, package) {
                    if dirty.iter().any(|path| same_path(path, &name)) {
                        let absolute = canonical_of(&name);
                        diags
                            .entry(absolute)
                            .or_default()
                            .extend(indices.iter().map(|i| (package.clone(), *i)));
                    }
                }
                reports.insert(package.clone(), parsed);
            }
        }

        for path in &dirty {
            let live = std::fs::read_to_string(path).unwrap_or_default();
            // Retry budget keys on location: a wave that moved the
            // breakage to different lines is progress or discovery,
            // never repetition — only identical lines with no keep
            // burn attempts toward escalation.
            let codes = file_codes(path, &diags, &reports);
            let lines = file_lines(path, &diags, &reports);
            if last_lines.get(path).is_some_and(|last| *last != lines) {
                attempts.insert(path.clone(), 0);
            }
            last_lines.insert(path.clone(), lines.clone());
            // Policy hold: denied or approval-held work escalates at
            // once, never burning attempts on what the loop may not do.
            if !codes.is_empty() {
                let mut denied: Vec<String> = Vec::new();
                let mut held: Vec<String> = Vec::new();
                for code in &codes {
                    if is_denied_code(code) {
                        denied.push(code.clone());
                    } else {
                        let class = fix_class_for_code(code).unwrap_or("generic");
                        if ctx
                            .requires_approval
                            .iter()
                            .any(|want| want == class || want == code)
                        {
                            held.push(class.to_string());
                        }
                    }
                }
                denied.sort();
                denied.dedup();
                held.sort();
                held.dedup();
                if !denied.is_empty() {
                    escalate(
                        &mut report,
                        path,
                        &codes,
                        &lines,
                        format!("denied behavior-risky class: {}", denied.join(",")),
                    );
                    attempts.insert(path.clone(), ctx.max_attempts);
                    continue;
                }
                if !held.is_empty() && codes.iter().all(|code| fix_class_for_code(code).is_some()) {
                    escalate(
                        &mut report,
                        path,
                        &codes,
                        &lines,
                        format!("approval required: {}", held.join(",")),
                    );
                    attempts.insert(path.clone(), ctx.max_attempts);
                    continue;
                }
            }
            // D1 format on scratch; conflicts hold the file for review.
            // Gated by policy: without `rustfmt` the rung never runs.
            if ctx
                .mechanical_classes
                .iter()
                .any(|class| class == "rustfmt")
            {
                match d1_format(path, &live) {
                    D1::Conflict(reason) => {
                        escalate(&mut report, path, &codes, &lines, reason);
                        attempts.insert(path.clone(), ctx.max_attempts);
                        continue;
                    }
                    D1::Clean => {}
                    D1::Formatted(text) => {
                        match apply_kept(path, &text, "rustfmt", "D1", &codes, ctx) {
                            None => {
                                report.formatted += 1;
                                report.fixed += 1;
                                kept_this_wave = true;
                                kept_patch.insert(path.clone(), text);
                                debug_emit(
                                    ctx.settings.recall.debug_flow,
                                    "fix.keep",
                                    &path.to_string_lossy(),
                                    &[("class", "rustfmt".to_string())],
                                );
                                continue;
                            }
                            Some(reason) => {
                                // Deterministic refusal on fmt-only drift:
                                // D2 has nothing to try, so hand off at
                                // once instead of burning retries.
                                if diags.get(&canonical_of(path)).is_none_or(Vec::is_empty) {
                                    escalate(
                                        &mut report,
                                        path,
                                        &codes,
                                        &lines,
                                        format!("held for review: {reason}"),
                                    );
                                    attempts.insert(path.clone(), ctx.max_attempts);
                                    continue;
                                }
                            }
                        }
                        // A refused format still counts down: without this
                        // the file spins past the wave budget instead of
                        // escalating like every other rung failure. D2
                        // waits a wave: its suggestion offsets were
                        // measured pre-wave.
                        bump(attempts.entry(path.clone()).or_insert(0));
                        escalate_if_exhausted(
                            &mut report,
                            &attempts,
                            path,
                            ctx.max_attempts,
                            &diags,
                            &reports,
                        );
                        continue;
                    }
                }
            }
            // D2 suggestions only on untouched text, so clippy offsets
            // measured pre-wave still resolve. Gated by policy: without
            // `clippy-fix` the rung never runs, and shaped-but-unmee
            // chanical work escalates instead of burning attempts.
            if !ctx
                .mechanical_classes
                .iter()
                .any(|class| class == "clippy-fix")
            {
                if diags.get(&canonical_of(path)).is_none_or(Vec::is_empty) {
                    converged.insert(path.clone());
                } else {
                    escalate(
                        &mut report,
                        path,
                        &codes,
                        &lines,
                        "not mechanical per policy".to_string(),
                    );
                    attempts.insert(path.clone(), ctx.max_attempts);
                }
                continue;
            }
            match apply_suggestions_for(path, &live, &diags, &reports, ctx) {
                Act::Kept { text, class } => {
                    if kept_patch.get(path).is_some_and(|last| *last == text) {
                        escalate(&mut report, path, &codes, &lines, "no_progress".to_string());
                        attempts.insert(path.clone(), ctx.max_attempts);
                    } else {
                        report.fixed += 1;
                        if matches!(class, "mut" | "import") {
                            report.compile_fixed += 1;
                        }
                        kept_this_wave = true;
                        kept_patch.insert(path.clone(), text);
                        debug_emit(
                            ctx.settings.recall.debug_flow,
                            "fix.keep",
                            &path.to_string_lossy(),
                            &[("class", class.to_string())],
                        );
                    }
                }
                Act::None => {
                    if diags.get(&canonical_of(path)).is_none_or(Vec::is_empty) {
                        converged.insert(path.clone());
                    } else {
                        match triage_hold(&mut report, path, &live, &codes, &diags, &reports, ctx) {
                            TriageOutcome::Escalated => {
                                attempts.insert(path.clone(), ctx.max_attempts);
                            }
                            TriageOutcome::RecipeKept { text, class } => {
                                report.fixed += 1;
                                if matches!(class.as_str(), "mut" | "import") {
                                    report.compile_fixed += 1;
                                }
                                kept_this_wave = true;
                                kept_patch.insert(path.clone(), text);
                                debug_emit(
                                    ctx.settings.recall.debug_flow,
                                    "fix.keep",
                                    &path.to_string_lossy(),
                                    &[("class", class)],
                                );
                            }
                        }
                    }
                }
                Act::NeedsCert => {
                    bump(attempts.entry(path.clone()).or_insert(0));
                }
            }
            escalate_if_exhausted(
                &mut report,
                &attempts,
                path,
                ctx.max_attempts,
                &diags,
                &reports,
            );
        }

        // Terminal failures feed the systemic wire as (file, cause):
        // one cause failing distinct items halts with its name, while
        // unattributed entries never trip it.
        let mut failing: Vec<(String, String)> = Vec::new();
        for esc in &report.escalated[escalated_at_wave_start..] {
            let mut codes = file_codes(Path::new(&esc.file), &diags, &reports);
            codes.sort();
            codes.dedup();
            failing.push((esc.file.clone(), codes.join(",")));
        }
        // Convergence is progress: a wave that retires files resets the
        // trip wires even when it keeps nothing. Only a wave with no
        // keeps AND no convergences counts toward "repeat failure".
        let certified_this_wave = kept_this_wave || converged.len() > converged_before_wave;
        for esc in &report.escalated[escalated_at_wave_start..] {
            debug_emit(
                ctx.settings.recall.debug_flow,
                "fix.hold",
                &esc.file,
                &[("reason", esc.reason.clone())],
            );
        }
        debug_emit(
            ctx.settings.recall.debug_flow,
            "fix.pass",
            "",
            &[
                ("pass", report.waves_run.to_string()),
                ("files", dirty.len().to_string()),
                ("kept_this_wave", kept_this_wave.to_string()),
                ("converged", converged.len().to_string()),
                ("escalated", report.escalated.len().to_string()),
            ],
        );
        if let Some(stop) = breaker.observe(certified_this_wave, &failing) {
            report.stopped = Some(stop);
            break;
        }
    }
    if report.waves_run >= ctx.max_waves
        && files.iter().any(|path| {
            attempts.get(path).copied().unwrap_or(0) < ctx.max_attempts && !converged.contains(path)
        })
    {
        report.stopped = Some("pass limit reached".to_string());
    }
    // A stop must name its stranded files: anything neither converged nor
    // already escalated re-enters as an owned escalation, never a silent
    // stall. The next run re-surfaces the same handoff until a human or
    // agent fixes them.
    if let Some(stop) = report.stopped.clone() {
        let reason = format!("loop stopped: {stop}");
        let mut stranded: Vec<PathBuf> = files
            .iter()
            .filter(|path| {
                !converged.contains(*path)
                    && !report
                        .escalated
                        .iter()
                        .any(|esc| esc.file == path.to_string_lossy())
            })
            .cloned()
            .collect();
        stranded.sort();
        for path in &stranded {
            escalate(&mut report, path, &[], &[], reason.clone());
        }
    }
    // Explicit witness: the final wave kept nothing, the loop was not
    // stopped, and every file converged or carries an owned escalation.
    let unowned = files
        .iter()
        .filter(|path| {
            !converged.contains(*path)
                && !report
                    .escalated
                    .iter()
                    .any(|esc| esc.file == path.to_string_lossy())
        })
        .count();
    report.witness_clean = report.stopped.is_none() && unowned == 0;
    if !files.is_empty() {
        witness_after_waves(files, ctx, &mut report);
    }
    let mut fixed_files: Vec<String> = kept_patch
        .keys()
        .map(|path| path.to_string_lossy().into_owned())
        .collect();
    fixed_files.sort();
    report.fixed_files = fixed_files;
    report
}

/// Final clippy witness: re-runs the toolchain after the budget and
/// turns every remaining diagnostic into owned feedback.
fn witness_after_waves(files: &[PathBuf], ctx: &WaveCtx, report: &mut WaveReport) {
    let mut packages: HashMap<PathBuf, Vec<PathBuf>> = HashMap::new();
    for path in files {
        if let Some(root) = crate::maintain::package_root(path) {
            packages.entry(root).or_default().push(path.clone());
        }
    }
    let mut package_names: Vec<PathBuf> = packages.keys().cloned().collect();
    package_names.sort();
    let mut residual: Vec<String> = Vec::new();
    for package in &package_names {
        report.clippy_invocations += 1;
        let parsed = match (ctx.clippy)(package) {
            Ok(parsed) => parsed,
            Err(error) => {
                report.package_failures.push(PackageFailure {
                    package: package.to_string_lossy().into_owned(),
                    detail: format!("clippy could not run: {error}"),
                });
                for path in &packages[package] {
                    residual.push(path.to_string_lossy().into_owned());
                }
                continue;
            }
        };
        let mut attributed: Vec<(PathBuf, Vec<usize>)> =
            crate::maintain::attribute_diagnostics(&parsed, package)
                .into_iter()
                .collect();
        attributed.sort_by(|left, right| left.0.cmp(&right.0));
        let mut error_attributed = false;
        for (name, indices) in attributed {
            let Some(path) = packages[package]
                .iter()
                .find(|candidate| same_path(candidate, &name))
            else {
                continue;
            };
            let mut feedback = FileFeedback {
                file: path.to_string_lossy().into_owned(),
                ..FileFeedback::default()
            };
            let mut lines: Vec<u32> = Vec::new();
            for index in indices {
                let Some(diag) = parsed.diagnostics.get(index) else {
                    continue;
                };
                if diag.level == "error" {
                    error_attributed = true;
                }
                if let Some(code) = &diag.code {
                    feedback.codes.push(code.clone());
                }
                if let Some(line) = diag.line {
                    lines.push(line);
                }
                feedback.rendered.push(
                    diag.rendered
                        .clone()
                        .unwrap_or_else(|| format!("{}: {}", diag.level, diag.message)),
                );
            }
            feedback.codes.sort();
            feedback.codes.dedup();
            lines.sort_unstable();
            lines.dedup();
            if feedback.codes.is_empty() && feedback.rendered.is_empty() {
                continue;
            }
            let detail = feedback.rendered.join("\n");
            let codes = feedback.codes.clone();
            escalate_detail(
                report,
                path,
                &codes,
                &lines,
                format!("residual diagnostics: {}", codes.join(",")),
                detail,
            );
            residual.push(feedback.file.clone());
            report.feedback.push(feedback);
        }
        if !parsed.exit_ok && !error_attributed {
            let detail = parsed
                .diagnostics
                .iter()
                .find_map(|diag| diag.rendered.clone())
                .unwrap_or_else(|| parsed.stderr.trim().to_string());
            report.package_failures.push(PackageFailure {
                package: package.to_string_lossy().into_owned(),
                detail,
            });
            for path in &packages[package] {
                residual.push(path.to_string_lossy().into_owned());
            }
        }
    }
    residual.sort();
    residual.dedup();
    report.residual = residual;
    if !report.feedback.is_empty() || !report.package_failures.is_empty() {
        report.witness_clean = false;
    }
}

/// Path equality after normalization: clippy reports package-relative
/// names while the wave set may carry absolute or `./`-prefixed paths.
fn same_path(left: &Path, right: &Path) -> bool {
    if left == right {
        return true;
    }
    match (left.canonicalize(), right.canonicalize()) {
        (Ok(left), Ok(right)) => left == right,
        _ => false,
    }
}

/// Canonical form for HashMap keys; falls back to the given path when
/// the file is unreadable (deleted mid-run routes by spelling).
fn canonical_of(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

fn bump(attempt: &mut u32) {
    *attempt += 1;
}

fn file_codes(
    path: &Path,
    diags: &FileDiags,
    reports: &HashMap<PathBuf, ClippyReport>,
) -> Vec<String> {
    diags
        .get(&canonical_of(path))
        .map(|entries| {
            entries
                .iter()
                .filter_map(|(package, index)| {
                    reports
                        .get(package)
                        .and_then(|report| report.diagnostics.get(*index))
                        .and_then(|diag| diag.code.clone())
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Broken 1-based lines for one file this wave, sorted and deduped.
/// Single home beside `file_codes`: the retry budget keys on these.
fn file_lines(
    path: &Path,
    diags: &FileDiags,
    reports: &HashMap<PathBuf, ClippyReport>,
) -> Vec<u32> {
    let mut lines: Vec<u32> = diags
        .get(&canonical_of(path))
        .map(|entries| {
            entries
                .iter()
                .filter_map(|(package, index)| {
                    reports
                        .get(package)
                        .and_then(|report| report.diagnostics.get(*index))
                        .and_then(|diag| diag.line)
                })
                .collect()
        })
        .unwrap_or_default();
    lines.sort_unstable();
    lines.dedup();
    lines
}

/// Escalate when the file exhausted its attempts without converging.
/// The D1-refused path shares this with the walk tail so no rung can
/// spin past the wave budget without an owned escalation.
fn escalate_if_exhausted(
    report: &mut WaveReport,
    attempts: &HashMap<PathBuf, u32>,
    path: &Path,
    max_attempts: u32,
    diags: &FileDiags,
    reports: &HashMap<PathBuf, ClippyReport>,
) {
    if attempts.get(path).copied().unwrap_or(0) >= max_attempts
        && !report
            .escalated
            .iter()
            .any(|esc| esc.file == path.to_string_lossy())
    {
        escalate(
            report,
            path,
            &file_codes(path, diags, reports),
            &file_lines(path, diags, reports),
            "attempts exhausted".to_string(),
        );
    }
}

fn escalate(report: &mut WaveReport, path: &Path, codes: &[String], lines: &[u32], reason: String) {
    escalate_detail(report, path, codes, lines, reason, String::new());
}

fn fingerprint(file: &str, codes: &[String], reason: &str) -> String {
    let mut codes = codes.to_vec();
    codes.sort();
    codes.dedup();
    crate::indexing::calculate_hash(&format!("{file}\0{}\0{reason}", codes.join(",")))
        .chars()
        .take(16)
        .collect()
}

fn escalate_detail(
    report: &mut WaveReport,
    path: &Path,
    codes: &[String],
    lines: &[u32],
    reason: String,
    detail: String,
) {
    let file = path.to_string_lossy().into_owned();
    if let Some(existing) = report.escalated.iter_mut().find(|esc| esc.file == file) {
        if existing.detail.is_empty() {
            existing.detail = detail;
        }
        if existing.lines.is_empty() {
            existing.lines = lines.to_vec();
        }
        return;
    }
    let fingerprint = fingerprint(&file, codes, &reason);
    report.escalated.push(Escalation {
        file,
        lines: lines.to_vec(),
        fingerprint,
        reason,
        detail,
    });
}

/// D1 format on scratch: rustfmt never touches the source file here.
enum D1 {
    /// Already formatted.
    Clean,
    /// Formatted text ready to gate.
    Formatted(String),
    /// Prose pressure or missing toolchain holds the file for review.
    Conflict(String),
}

fn d1_format(path: &Path, live: &str) -> D1 {
    if let Some(config) = crate::maintain::find_rustfmt_config(path) {
        if let Ok(body) = std::fs::read_to_string(&config) {
            let keys = crate::maintain::prose_pressure_keys(&body);
            if !keys.is_empty() {
                return D1::Conflict(format!(
                    "fmt_conflict: prose config ({}) alters prose",
                    keys.join(", ")
                ));
            }
        }
    }
    match crate::maintain::rustfmt_format(path, live) {
        None => D1::Conflict("fmt_conflict: rustfmt unavailable".to_string()),
        Some(formatted) if formatted == live => D1::Clean,
        Some(formatted) => D1::Formatted(formatted),
    }
}

/// T1 triage outcome: escalations carry their reason, recipe keeps
/// return the kept text for wave accounting.
enum TriageOutcome {
    Escalated,
    RecipeKept { text: String, class: String },
}

/// T1 triage rung for one file's residual diagnostics: the static
/// table decides first (free), then the configured judge classifies
/// the rest, and every outcome either keeps a recipe patch or
/// escalates with a named reason instead of burning attempts:
/// unclassified work is a hold, not a retry.
fn triage_hold(
    report: &mut WaveReport,
    path: &Path,
    live: &str,
    codes: &[String],
    diags: &FileDiags,
    reports: &HashMap<PathBuf, ClippyReport>,
    ctx: &WaveCtx,
) -> TriageOutcome {
    use crate::maintain::triage::TriageVerdict;
    let rendered: Vec<String> = diags
        .get(&canonical_of(path))
        .map(|entries| {
            entries
                .iter()
                .filter_map(|(package, index)| {
                    reports.get(package).and_then(|report| {
                        report.diagnostics.get(*index).map(|diag| {
                            diag.rendered
                                .clone()
                                .unwrap_or_else(|| format!("{}: {}", diag.level, diag.message))
                        })
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let joined = rendered.join("\n");
    // Static table first: external and shaped codes classify free.
    // Codes ride with the rendered text: unshaped prose like
    // "mismatched types" only classifies through its E-code.
    let joined = format!("{} {}", codes.join(" "), joined);
    // A named mechanical class runs its recipe through the same
    // journaled gate as the rungs; anything else escalates at once.
    if let Some(verdict) = crate::maintain::static_classify(&joined) {
        return match verdict {
            TriageVerdict::External => {
                escalate(report, path, codes, &[], "external failure".to_string());
                TriageOutcome::Escalated
            }
            TriageVerdict::Mechanical { fix_class } => {
                run_recipe_or_escalate(report, path, live, &fix_class, codes, diags, reports, ctx)
            }
            TriageVerdict::NeedsHuman => {
                escalate(report, path, codes, &[], "needs human judgment".to_string());
                TriageOutcome::Escalated
            }
        };
    }
    // Model rung: closed verdicts only, fail-closed when the point is
    // unauthorized or the backend is unreachable. Every outcome holds
    // with a named reason; nothing here consumes attempts.
    let Some(decide) = &ctx.decide else {
        escalate(
            report,
            path,
            codes,
            &[],
            "held for review (no decision backend)".to_string(),
        );
        return TriageOutcome::Escalated;
    };
    if !(decide.config.enabled
        && decide.config.mode == "enforce"
        && decide.config.validate().is_ok())
    {
        escalate(
            report,
            path,
            codes,
            &[],
            "held for review (uncalibrated decision point)".to_string(),
        );
        return TriageOutcome::Escalated;
    }
    let shaped: Vec<String> = {
        let mut classes: Vec<String> = codes
            .iter()
            .filter_map(|code| fix_class_for_code(code).map(str::to_string))
            .collect();
        classes.sort();
        classes.dedup();
        classes
    };
    // Per-point authority: unregistered triples hold with the same reason
    // as an unconfigured gate, so served bytes stay legacy. Earned triples
    // judge under their authorized thresholds.
    let fingerprint = {
        let resolved = ctx
            .settings
            .models
            .resolved(&decide.config, &ctx.settings.semantic_search);
        crate::decision::model_fingerprint(&resolved.decision.model)
    };
    let auth = crate::decision::authorize_point(
        crate::decision::load_registry(&ctx.settings).as_ref(),
        crate::decision::DecisionPoint::TriageClass,
        &fingerprint,
    );
    if matches!(auth, crate::decision::AuthOutcome::Shadow { .. }) {
        escalate(
            report,
            path,
            codes,
            &[],
            "held for review (uncalibrated decision point)".to_string(),
        );
        return TriageOutcome::Escalated;
    }
    match crate::maintain::triage_residual(
        &*decide.backend,
        &decide.config,
        &joined,
        &shaped,
        decide.twin.as_deref(),
        &auth,
    ) {
        TriageVerdict::Mechanical { fix_class } => {
            run_recipe_or_escalate(report, path, live, &fix_class, codes, diags, reports, ctx)
        }
        TriageVerdict::External => {
            escalate(report, path, codes, &[], "external failure".to_string());
            TriageOutcome::Escalated
        }
        TriageVerdict::NeedsHuman => {
            escalate(report, path, codes, &[], "needs human judgment".to_string());
            TriageOutcome::Escalated
        }
    }
}

/// Run a triage-named recipe through the journaled gate: keeps return
/// for wave accounting, misses escalate with the class named.
fn run_recipe_or_escalate(
    report: &mut WaveReport,
    path: &Path,
    live: &str,
    fix_class: &str,
    codes: &[String],
    diags: &FileDiags,
    reports: &HashMap<PathBuf, ClippyReport>,
    ctx: &WaveCtx,
) -> TriageOutcome {
    if let Some(text) = try_recipe(path, live, fix_class, codes, diags, reports, ctx) {
        return TriageOutcome::RecipeKept {
            text,
            class: fix_class.to_string(),
        };
    }
    escalate(
        report,
        path,
        codes,
        &[],
        format!("mechanical without applicable suggestion: {fix_class}"),
    );
    TriageOutcome::Escalated
}

/// D2 outcome for one file in one wave.
enum Act {
    /// A patch was kept; carries the kept text and its fix class.
    Kept { text: String, class: &'static str },
    /// Nothing acted (no shaped suggestions, or converged).
    None,
    /// Suggestions existed but certification refused them.
    NeedsCert,
}

/// D2 over one file's diagnostics: first shaped code group applies.
/// Only `MachineApplicable` suggestions convert; overlaps defer.
fn apply_suggestions_for(
    path: &Path,
    live: &str,
    diags: &FileDiags,
    reports: &HashMap<PathBuf, ClippyReport>,
    ctx: &WaveCtx,
) -> Act {
    let mut by_code: HashMap<String, Vec<crate::maintain::Suggestion>> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    if let Some(entries) = diags.get(&canonical_of(path)) {
        for (package, index) in entries {
            let Some(diag) = reports
                .get(package)
                .and_then(|report| report.diagnostics.get(*index))
            else {
                continue;
            };
            let code = diag.code.clone().unwrap_or_default();
            if fix_class_for_code(&code).is_none() {
                continue;
            }
            if !by_code.contains_key(&code) {
                order.push(code.clone());
            }
            by_code.entry(code).or_default().extend(
                diag.suggestions
                    .iter()
                    .filter(|suggestion| same_path(&package.join(&suggestion.file), path))
                    .cloned(),
            );
        }
    }
    order.sort();
    if order.is_empty() {
        // Shaped codes with no convertible suggestions fall through to
        // the triage rung, which owns the recipe path.
        return Act::None;
    }
    let excluded = crate::maintain::suggest::test_spans(live);
    for code in &order {
        let class = fix_class_for_code(code).unwrap_or("generic");
        let Some(suggestions) = by_code.get(code) else {
            continue;
        };
        let outcome = crate::maintain::apply_suggestions(live, suggestions, &excluded);
        if outcome.applied == 0 || outcome.text == live {
            continue;
        }
        if apply_kept(path, &outcome.text, class, "D2", &order, ctx).is_none() {
            return Act::Kept {
                text: outcome.text,
                class,
            };
        }
        return Act::NeedsCert;
    }
    Act::None
}

/// Try a deterministic recipe for a triage-named class. Returns the
/// kept text on success; the caller accounts the keep.
fn try_recipe(
    path: &Path,
    live: &str,
    fix_class: &str,
    codes: &[String],
    diags: &FileDiags,
    reports: &HashMap<PathBuf, ClippyReport>,
    ctx: &WaveCtx,
) -> Option<String> {
    let text = match fix_class {
        "mut" => {
            if !codes.iter().any(|code| code == "E0384" || code == "E0596") {
                return None;
            }
            let offset = diags
                .get(&canonical_of(path))
                .into_iter()
                .flatten()
                .filter_map(|(package, index)| {
                    reports
                        .get(package)
                        .and_then(|report| report.diagnostics.get(*index))
                        .and_then(|diag| diag.span_start)
                })
                .next()?;
            crate::maintain::recipe_mut(live, offset)?
        }
        "import" => {
            let Some(resolve) = &ctx.resolve_import else {
                return None;
            };
            // Exactly one candidate drafts one `use` line; ambiguity or
            // emptiness returns `None` without touching anything.
            let name = codes
                .iter()
                .find(|code| code.contains("E0432") || code.contains("E0433"))
                .and_then(|_| unresolved_name(diags, &canonical_of(path), reports))?;
            let candidates = resolve(&name);
            let line = crate::maintain::recipe_import(&candidates)?;
            crate::maintain::suggest::insert_use_line(live, &line)
        }
        _ => return None,
    };
    if text == live {
        return None;
    }
    if apply_kept(path, &text, fix_class, "recipe", codes, ctx).is_none() {
        Some(text)
    } else {
        None
    }
}

/// Unresolved import name from the diagnostic message backticks.
fn unresolved_name(
    diags: &FileDiags,
    canonical: &Path,
    reports: &HashMap<PathBuf, ClippyReport>,
) -> Option<String> {
    diags
        .get(canonical as &Path)
        .into_iter()
        .flatten()
        .find_map(|(package, index)| {
            reports
                .get(package)
                .and_then(|report| report.diagnostics.get(*index))
                .and_then(|diag| {
                    let message = diag.message.clone();
                    message.split('`').nth(1).map(str::to_string)
                })
        })
}

/// Certify one patch through gates with intent and journal; build and
/// test verdicts arrive as explicit skips until waves own runners.
fn apply_kept(
    path: &Path,
    text: &str,
    fix_class: &str,
    actor: &str,
    codes: &[String],
    ctx: &WaveCtx,
) -> Option<String> {
    // `None` when the patch kept; otherwise the first gate refusal
    // for an at-once handoff instead of burning retries.
    let apply = crate::maintain::GateCtx {
        pre_hash: crate::indexing::calculate_hash(
            &std::fs::read_to_string(path).unwrap_or_default(),
        ),
        protected_globs: ctx.protected_globs,
        // P2 scope names the class; P10 shape-checks rustfmt only.
        // `Box::leak` is unnecessary: classes are all 'static strings.
        fix_class,
        max_bytes: ctx.max_bytes,
        max_changed_lines: ctx.max_changed_lines,
        before_diags: codes,
        settings: Arc::clone(&ctx.settings),
    };
    let report = apply_journaled(path, text, &apply, &ctx.journal_dir, actor);
    if report.is_kept() {
        return None;
    }
    let reason = report
        .gates
        .iter()
        .filter_map(|verdict| match &verdict.outcome {
            crate::maintain::GateOutcome::Fail(detail) => Some(format!("{}: {detail}", verdict.id)),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("; ");
    Some(if reason.is_empty() {
        "gate red".to_string()
    } else {
        reason
    })
}
