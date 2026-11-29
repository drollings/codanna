//! Static-first triage with a model rung that only classifies.
//!
//! The static table decides free cases; a configured judge may label the
//! rest through closed verdicts. Every outcome escalates with a reason —
//! triage never burns attempts and never authorizes a write by itself.

use crate::config::DecisionModelConfig;
use crate::decision::{AuthOutcome, DecideBackend, RowKind, effective_config};

/// Triage outcome for one file's residual diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TriageVerdict {
    /// Outside the loop's reach (link failure, missing crate).
    External,
    /// A deterministic recipe owns this class; the loop may proceed.
    Mechanical { fix_class: String },
    /// Needs a human; escalate with the reason attached.
    NeedsHuman,
}

/// Diagnostic code to declared fix class. Unlisted codes return None:
// only shaped work auto-applies, never a bare verdict.
#[must_use]
pub fn fix_class_for_code(code: &str) -> Option<&'static str> {
    if code.contains("needless_borrow") {
        Some("style")
    } else if code.starts_with("unused_") || code.contains("redundant_") || code == "dead_code" {
        Some("removal")
    } else if code.contains("E0432") || code.contains("E0433") {
        Some("import")
    } else if matches!(code, "E0384" | "E0596") {
        Some("mut")
    } else if code.contains("needless_return") {
        Some("style")
    } else {
        None
    }
}

/// Behavior-risky lints never auto-execute, even when machine-applicable.
#[must_use]
pub fn is_denied_code(code: &str) -> bool {
    code.contains("manual_")
}

/// Static table first: external failures and shaped codes classify
/// without any model call. Unlisted diagnostics return None.
#[must_use]
pub fn static_classify(diagnostic: &str) -> Option<TriageVerdict> {
    if diagnostic.contains("can't find crate")
        || diagnostic.contains("no matching package")
        || diagnostic.contains("link failed")
    {
        return Some(TriageVerdict::External);
    }
    for token in diagnostic.split(|c: char| !c.is_alphanumeric() && c != '_') {
        if token.is_empty() {
            continue;
        }
        if let Some(class) = fix_class_for_code(token) {
            return Some(TriageVerdict::Mechanical {
                fix_class: class.to_string(),
            });
        }
        match token {
            "E0384" => {
                return Some(TriageVerdict::Mechanical {
                    fix_class: "mut".to_string(),
                });
            }
            "E0308" | "E0599" | "E0502" | "E0499" | "E0515" => {
                return Some(TriageVerdict::NeedsHuman);
            }
            _ => {}
        }
    }
    None
}

/// Judge one residual set through the shared relevance filter: the state
/// carries the diagnostic, each excerpt describes one candidate class,
/// and a kept row authorizes that class for this file only. The optional
/// twin judges the same inputs for agreement diffs; its verdicts never
/// serve. Without earned authority the rung holds without dialing.
pub fn triage_residual(
    backend: &dyn DecideBackend,
    decision: &DecisionModelConfig,
    diagnostic: &str,
    classes: &[String],
    twin: Option<&dyn DecideBackend>,
    auth: &AuthOutcome,
) -> TriageVerdict {
    use crate::decision::truncate_excerpt;
    if classes.is_empty() {
        return TriageVerdict::NeedsHuman;
    }
    // Uncalibrated points hold without dialing: no judgment, no twin.
    let effective = effective_config(decision, auth);
    if effective.mode != "enforce" {
        return TriageVerdict::NeedsHuman;
    }
    let state = truncate_excerpt(&format!("codes: {diagnostic}"), effective.max_excerpt_chars);
    let excerpts: Vec<String> = classes
        .iter()
        .map(|class| {
            truncate_excerpt(
                &format!("mechanical fix class {class}: auto-applicable via recipe"),
                effective.max_excerpt_chars,
            )
        })
        .collect();
    // Shadow twin over the same inputs: legacy verdicts serve, agreement
    // diffs log. Nothing here moves the triage outcome.
    if let Some(candidate) = twin {
        let controls = vec![false; excerpts.len()];
        let outcome =
            crate::decision::twin_agreement(backend, candidate, &state, &excerpts, &controls);
        tracing::debug!(
            target: "decision",
            "triage twin agreed={}/{} moves={:?} degraded={}",
            outcome.agreed,
            outcome.rows,
            outcome.moves,
            outcome.degraded,
        );
    }
    let filter = crate::decision::decision_filter(backend, &effective, &state, &excerpts);
    for action in &filter.actions {
        if action.action == RowKind::Keep {
            if let Some(class) = classes.get(action.index) {
                return TriageVerdict::Mechanical {
                    fix_class: class.clone(),
                };
            }
        }
    }
    TriageVerdict::NeedsHuman
}
