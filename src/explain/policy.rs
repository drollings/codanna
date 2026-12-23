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

/// Wide first-pass candidate budget used by the bounded investigation loop
/// before the final serving trim. Task-value constant; never a producer
/// confidence threshold.
pub const EXPLAIN_LOOP_WIDE_LIMIT: usize = 30;
/// Maximum total investigation rounds including the initial retrieval.
pub const EXPLAIN_LOOP_MAX_ROUNDS: usize = 3;
/// Default raw retrieval character budget for one follow-up round.
pub const EXPLAIN_LOOP_ROUND_CHARS: usize = 2_500;
/// Lower/upper bounds accepted for a configured per-round budget.
pub const EXPLAIN_LOOP_MIN_ROUND_CHARS: usize = 200;
pub const EXPLAIN_LOOP_MAX_ROUND_CHARS: usize = 5_000;
/// Maximum candidate seeds drilled per follow-up round.
pub const EXPLAIN_LOOP_SEED_LIMIT: usize = 2;
/// Maximum graph-neighbor rows considered per seed in one follow-up round.
pub const EXPLAIN_LOOP_NEIGHBOR_CAP: usize = 4;
/// Maximum rows accepted from one derived follow-up explain query.
pub const EXPLAIN_LOOP_FOLLOWUP_LIMIT: usize = 6;
/// Maximum new rows admitted from one follow-up round before the serving
/// pool is re-ranked (budget is also bounded by `round_chars`).
pub const EXPLAIN_LOOP_ROUND_ROWS: usize = 6;

/// Deterministic facts for the bounded drill-down stopping rule. Every
/// field is a count or structural flag over already-retrieved rows; no
/// judge label, model score, or producer confidence enters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrillFacts {
    /// Route already answers without further retrieval (card, file, document,
    /// single resolved symbol, ambiguity list).
    pub head_complete: bool,
    /// Documentation already grounds the answer.
    pub docs_present: bool,
    /// Candidate rows available to evaluate.
    pub candidates: usize,
    /// Structured subject terms in the normalized question.
    pub subject_terms: usize,
    /// Subject terms named by the deterministically best row.
    pub top_subject_matches: usize,
    /// Maximum subject-term match count across the candidate pool.
    pub pool_max_subject: usize,
    /// The best row carries a signature or docstring.
    pub top_contentful: bool,
    /// The best row is verified fresh against live bytes.
    pub top_fresh: bool,
    /// Whole-word query atoms grounded by the best row.
    pub top_grounded_atoms: usize,
    /// The pool carries an abstention-shaped gap or leg abstention.
    pub abstention_gap: bool,
}

/// The bounded loop's next action with a deterministic machine-readable
/// reason. No confidence number is emitted or consumed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrillDecision {
    /// Stop; the pool is confident or cannot be usefully seeded.
    Stop(&'static str),
    /// Run one bounded follow-up round for the named deterministic reason.
    Drill(&'static str),
}

/// Confidence/stopping rule for the bounded drill-down loop.
///
/// A pool is confident when the deterministically best row reaches the
/// pool-maximum structured subject match, carries content, and is live-verified
/// fresh, with no abstention-shaped gap. Subject-less, empty, docs-backed,
/// complete-head, and no-subject-match controls stop without drilling; an
/// abstention gap drills only when a subject-matched seed exists.
#[must_use]
pub fn drill_decision(facts: &DrillFacts) -> DrillDecision {
    if facts.head_complete {
        return DrillDecision::Stop("complete-route");
    }
    if facts.candidates == 0 {
        return DrillDecision::Stop("no-candidates");
    }
    if facts.subject_terms == 0 {
        return DrillDecision::Stop("no-subject");
    }
    if facts.pool_max_subject == 0 {
        return DrillDecision::Stop("no-subject-match");
    }
    // A gate abstention means the pool did not substantiate: it is not a
    // confident stop. Seeds still must be subject-matched above, so
    // unanswerable/no-subject controls stay put.
    if facts.abstention_gap {
        return DrillDecision::Drill("abstention-gap");
    }
    if facts.docs_present {
        return DrillDecision::Stop("docs-present");
    }
    let subject_agreed = facts.top_subject_matches == facts.pool_max_subject;
    let complete = facts.top_subject_matches > 0 && facts.top_contentful && facts.top_fresh;
    if subject_agreed && complete {
        return DrillDecision::Stop("subject-max-confident");
    }
    if !subject_agreed {
        return DrillDecision::Drill("subject-disagreement");
    }
    if !facts.top_contentful || !facts.top_fresh {
        return DrillDecision::Drill("incomplete-evidence");
    }
    DrillDecision::Drill("weak-grounding")
}

/// Gated drill decision: disabled never drills.
#[must_use]
pub fn gated_drill_decision(enabled: bool, facts: &DrillFacts) -> DrillDecision {
    if enabled {
        drill_decision(facts)
    } else {
        DrillDecision::Stop("disabled")
    }
}
