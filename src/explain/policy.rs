//! Pure deterministic task-value policy helpers.
//!
//! Each helper is a pure function over explicit deterministic facts (counts,
//! presence flags, candidate kinds, served-row counts). No helper accepts a
//! producer confidence, judge score, or model verdict, and none reads the
//! index, workspace, or any cache. Every helper has a gated wrapper whose
//! disabled arm reproduces the legacy decision exactly, so default serving
//! bytes are unchanged while a gate is off.
//!
//! Thresholds are named constants here (the single owner); calibration may
//! enable a gate independently, and a rejected gate stays disabled.

/// Minimum relevant-row count that earns prose on its own.
pub const PROSE_RELEVANT_FLOOR: usize = 1;
/// Minimum usable (relevant + partial) count that earns prose when no row
/// is fully relevant.
pub const PROSE_USABLE_FLOOR: usize = 2;
/// Maximum rows served for a pool with no relevant row and no docs; the
/// omitted remainder is named by the returned envelope, never silent.
pub const UNANSWERABLE_SERVING_CAP: usize = 3;
/// Hybrid seed budget: top hybrid hits whose graph neighbors may expand
/// the legacy primary tail in seed-only mode.
pub const HYBRID_SEED_BUDGET: usize = 8;
/// A file at least this many times as frequent as the runner-up file is
/// the pool's dominant file.
pub const DOMINANT_FILE_MULTIPLIER: usize = 3;
/// Per-file serving cap denominator: no file serves more than
/// ceil(total / PER_FILE_CAP_DIVISOR) rows.
pub const PER_FILE_CAP_DIVISOR: usize = 5;

/// Indices kept under the per-file serving cap, in original order: the
/// earliest rows per file up to ceil(total/divisor) each (at least one).
#[must_use]
pub fn per_file_cap_indices(files: &[&str]) -> Vec<usize> {
    let cap = files.len().div_ceil(PER_FILE_CAP_DIVISOR).max(1);
    let mut kept_per_file: std::collections::HashMap<&str, usize> =
        std::collections::HashMap::new();
    let mut kept = Vec::new();
    for (index, file) in files.iter().enumerate() {
        let count = kept_per_file.entry(file).or_insert(0);
        if *count < cap {
            *count += 1;
            kept.push(index);
        }
    }
    kept
}

/// Sole-index tiebreak for ambiguity steering: index of the only candidate
/// carrying a compiler definition identity, when the question is
/// definition-shaped and at least two candidates exist.
#[must_use]
pub fn scip_definition_steer_index(
    definition_shaped: bool,
    has_scip_definition: &[bool],
) -> Option<usize> {
    if !definition_shaped || has_scip_definition.len() < 2 {
        return None;
    }
    let marked: Vec<usize> = has_scip_definition
        .iter()
        .enumerate()
        .filter(|(_, marked)| **marked)
        .map(|(index, _)| index)
        .collect();
    match marked.as_slice() {
        [only] => Some(*only),
        _ => None,
    }
}

/// Deterministic facts for the prose substantiation gate. Counts derive
/// from relevance labels only; label confidence never enters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProseFacts {
    /// Rows judged relevant.
    pub relevant: usize,
    /// Rows judged partial.
    pub partial: usize,
    /// Served documentation substantiates on its own.
    pub docs_present: bool,
    /// The grounding gate abstained over this pool.
    pub doctrine_abstained: bool,
}

/// Prose-gate outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProseDecision {
    /// Prose/digest may be served.
    Allow,
    /// Prose is withheld; `reason` names the deterministic cause.
    Withhold { reason: &'static str },
}

/// Prose requires documentation, at least one relevant row, or the named
/// usable floor; a gate abstention vetoes prose regardless of counts.
#[must_use]
pub fn prose_decision(facts: &ProseFacts) -> ProseDecision {
    if facts.doctrine_abstained {
        return ProseDecision::Withhold {
            reason: "grounding abstained",
        };
    }
    if facts.docs_present {
        return ProseDecision::Allow;
    }
    if facts.relevant >= PROSE_RELEVANT_FLOOR {
        return ProseDecision::Allow;
    }
    if facts.relevant + facts.partial >= PROSE_USABLE_FLOOR {
        return ProseDecision::Allow;
    }
    ProseDecision::Withhold {
        reason: "no relevant row and usable evidence below the named floor",
    }
}

/// Gated prose decision: disabled reproduces the legacy allow.
#[must_use]
pub fn gated_prose_decision(enabled: bool, facts: &ProseFacts) -> ProseDecision {
    if enabled {
        prose_decision(facts)
    } else {
        ProseDecision::Allow
    }
}

/// Deterministic facts for the orientation-route fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrientationFacts {
    /// A project card was produced for this request.
    pub card_present: bool,
    /// Code rows the card path yielded.
    pub code_rows: usize,
    /// The query names an indexed code subject.
    pub code_subject: bool,
    /// The request explicitly asked for the card/overview itself.
    pub explicit_card_request: bool,
}

/// The card path should fall back to code search only when it produced a
/// card, no code rows, and a code subject exists — and never for explicit
/// card/orientation requests.
#[must_use]
pub fn orientation_fallback_needed(facts: &OrientationFacts) -> bool {
    facts.card_present && facts.code_rows == 0 && facts.code_subject && !facts.explicit_card_request
}

/// Gated orientation fallback: disabled never falls back here.
#[must_use]
pub fn gated_orientation_fallback(enabled: bool, facts: &OrientationFacts) -> bool {
    enabled && orientation_fallback_needed(facts)
}

/// Deterministic facts for ambiguity steering. Kinds reuse the index's
/// definition-kind vocabulary; no other row data enters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AmbiguityFacts {
    /// The query is definition-shaped (definition intent/operation).
    pub definition_shaped: bool,
    /// Candidate kind labels in resolution order.
    pub candidate_kinds: Vec<String>,
}

/// Index of the sole definition-kind candidate to steer to, when the
/// question is definition-shaped and exactly one candidate defines.
/// Every other shape returns `None`, keeping the full ambiguity list.
#[must_use]
pub fn ambiguity_steer_index(facts: &AmbiguityFacts) -> Option<usize> {
    if !facts.definition_shaped || facts.candidate_kinds.len() < 2 {
        return None;
    }
    let definitions: Vec<usize> = facts
        .candidate_kinds
        .iter()
        .enumerate()
        .filter(|(_, kind)| crate::explain::evidence::is_definition_kind(kind))
        .map(|(index, _)| index)
        .collect();
    match definitions.as_slice() {
        [only] => Some(*only),
        _ => None,
    }
}

/// Gated ambiguity steering: disabled never steers.
#[must_use]
pub fn gated_ambiguity_steer_index(enabled: bool, facts: &AmbiguityFacts) -> Option<usize> {
    if enabled {
        ambiguity_steer_index(facts)
    } else {
        None
    }
}

/// Deterministic facts for the unanswerable serving cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnanswerableFacts {
    /// Rows the pool would serve.
    pub served_rows: usize,
    /// Rows judged relevant.
    pub relevant: usize,
    /// Served documentation answers on its own.
    pub docs_present: bool,
}

/// Cap outcome: how many rows to serve (a prefix, order preserved) and the
/// named envelope when rows were capped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnanswerableDecision {
    /// Number of leading rows to serve.
    pub served: usize,
    /// Gap kind naming the cap, present only when rows were capped.
    pub envelope: Option<&'static str>,
}

/// A pool with no relevant row and no docs serves at most
/// [`UNANSWERABLE_SERVING_CAP`] rows; any relevant row or docs bypass it.
#[must_use]
pub fn unanswerable_cap(facts: &UnanswerableFacts) -> UnanswerableDecision {
    if facts.relevant > 0 || facts.docs_present || facts.served_rows <= UNANSWERABLE_SERVING_CAP {
        UnanswerableDecision {
            served: facts.served_rows,
            envelope: None,
        }
    } else {
        UnanswerableDecision {
            served: UNANSWERABLE_SERVING_CAP,
            envelope: Some("unanswerable-cap"),
        }
    }
}

/// Gated unanswerable cap: disabled serves the full pool unchanged.
#[must_use]
pub fn gated_unanswerable_cap(enabled: bool, facts: &UnanswerableFacts) -> UnanswerableDecision {
    if enabled {
        unanswerable_cap(facts)
    } else {
        UnanswerableDecision {
            served: facts.served_rows,
            envelope: None,
        }
    }
}
