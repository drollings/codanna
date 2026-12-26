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
/// A file at least this many times as frequent as the runner-up file is
/// the pool's dominant file.
pub const DOMINANT_FILE_MULTIPLIER: usize = 3;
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
    /// Any relevance verdict (relevant, partial, or irrelevant) exists
    /// on the pool. Producer-verdict axis, named explicitly: this is
    /// the one prose-gate input that consumes judge labels, and only
    /// to decide whether the floor applies at all.
    pub has_verdicts: bool,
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
/// With no relevance verdicts on the pool the floor does not apply:
/// the decision defers to the shared pool rules (unjudged top-row
/// content), so a judge-offline pool is never withheld on label counts
/// that cannot exist.
#[must_use]
pub fn prose_decision(facts: &ProseFacts) -> ProseDecision {
    if !facts.has_verdicts {
        return ProseDecision::Allow;
    }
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

/// Lead-row cap for an unresolved explicit subject with no witness.
pub const ABSENT_SUBJECT_SERVING_CAP: usize = 3;

/// Deterministic facts for unresolved-subject lead admission. No producer
/// confidence, judge label, or margin field can enter this struct.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbsentSubjectFacts {
    /// The question named an exact reference that did not resolve.
    pub exact_unresolved_reference: bool,
    /// Rows that witness the structured subject (partial witness presence).
    pub subject_witness_rows: usize,
    /// A task-qualified documentation section answers the question.
    pub qualified_docs_present: bool,
    /// Fixed scope route (`file`, `document`, `project`, `single-symbol`).
    pub fixed_route: bool,
    /// Ambiguity/list-only route already owns its candidate set.
    pub list_only: bool,
}

/// Absent-subject admission outcome. `cap` is `Some(limit)` only when lead
/// rows should be truncated to the prefix limit; `envelope` names the gap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbsentSubjectDecision {
    /// Prefix limit when rows must be capped.
    pub cap: Option<usize>,
    /// Gap kind naming the cap, present only when capped.
    pub envelope: Option<&'static str>,
}

/// An unresolved explicit reference with no witness, docs, list, or fixed
/// route caps served lead rows at [`ABSENT_SUBJECT_SERVING_CAP`]. Every
/// protective right keeps the full pool unchanged.
#[must_use]
pub fn absent_subject_decision(facts: &AbsentSubjectFacts) -> AbsentSubjectDecision {
    if !facts.exact_unresolved_reference
        || facts.subject_witness_rows > 0
        || facts.qualified_docs_present
        || facts.fixed_route
        || facts.list_only
    {
        AbsentSubjectDecision {
            cap: None,
            envelope: None,
        }
    } else {
        AbsentSubjectDecision {
            cap: Some(ABSENT_SUBJECT_SERVING_CAP),
            envelope: Some("absent-subject-capped"),
        }
    }
}

/// Gated absent-subject admission: disabled reproduces legacy serving.
#[must_use]
pub fn gated_absent_subject_decision(
    enabled: bool,
    facts: &AbsentSubjectFacts,
) -> AbsentSubjectDecision {
    if enabled {
        absent_subject_decision(facts)
    } else {
        AbsentSubjectDecision {
            cap: None,
            envelope: None,
        }
    }
}

/// Closed technology/proper-noun terms that can carry a false-premise ask.
/// Task-value vocabulary only; never a repository phrase list.
pub const PREMISE_ENTITY_TERMS: &[&str] = &[
    "slack",
    "graph database",
    "graph-database",
    "neo4j",
    "redis",
    "sqlite",
    "postgres",
    "postgresql",
    "mysql",
    "mongodb",
    "dynamodb",
    "elasticsearch",
    "kafka",
    "graphql",
    "grpc",
    "docker",
    "kubernetes",
    "aws",
    "gcp",
    "azure",
    "openai",
    "ollama",
];

/// Deterministic facts for the false-premise / absent-technology gate. No
/// producer confidence or judge label enters this struct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PremiseFacts {
    /// Focused query content terms.
    pub content_terms: Vec<String>,
    /// Maximum count of named entity/technology terms fully grounded
    /// by any single served code row. Generic content terms and the
    /// project name never count: only the named premise itself can
    /// ground (or fail to ground) the gate.
    pub max_row_entity_coverage: usize,
    /// A task-qualified documentation section answers the question.
    pub qualified_docs_present: bool,
    /// Structured operation of the question.
    pub operation: crate::query::Operation,
    /// Fixed scope route (`file`, `document`, `project`, `single-symbol`).
    pub fixed_route: bool,
    /// Named entity/technology terms extracted from the question.
    pub named_entity_terms: Vec<String>,
}

/// True only when a named entity/technology is asked about with zero code
/// coverage and no qualified docs on an explain/unknown operation outside
/// fixed routes. Deterministic lexical/structural coverage absence only.
#[must_use]
pub fn premise_unavailable(facts: &PremiseFacts) -> bool {
    if facts.fixed_route
        || facts.qualified_docs_present
        || facts.content_terms.is_empty()
        || facts.named_entity_terms.is_empty()
        || facts.max_row_entity_coverage > 0
    {
        return false;
    }
    matches!(
        facts.operation,
        crate::query::Operation::Explain | crate::query::Operation::Unknown
    )
}

/// Gated false-premise decision: disabled never fires.
#[must_use]
pub fn gated_premise_unavailable(enabled: bool, facts: &PremiseFacts) -> bool {
    enabled && premise_unavailable(facts)
}

/// Extract named entity/technology terms from a question using quoted or
/// backticked spans, code-shaped tokens, and the closed technology table.
/// Pure over the query text; reuses the shared identifier shape predicate.
#[must_use]
pub fn named_entity_terms(query: &str, content_terms: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let lower = query.to_lowercase();
    let padded = format!(" {lower} ");
    let mut push = |term: String| {
        if !term.is_empty() && !out.contains(&term) {
            out.push(term);
        }
    };
    for phrase in PREMISE_ENTITY_TERMS {
        let matched = if phrase.contains(' ') || phrase.contains('-') {
            padded.contains(&format!(" {phrase} ")) || lower.contains(phrase)
        } else {
            content_terms.iter().any(|term| term == phrase)
                || padded
                    .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
                    .any(|token| token == *phrase)
        };
        if matched {
            push((*phrase).to_string());
        }
    }
    // Code-shaped tokens preserve their case for entity identification.
    for raw in query.split_whitespace() {
        let token = raw.trim_matches(|c: char| "?!.,;:'\"`()[]{}".contains(c));
        if token.is_empty() {
            continue;
        }
        let quoted = raw.starts_with('`') || raw.starts_with('"') || raw.starts_with('\'');
        let code_shaped = crate::query::vocabulary::is_identifier_shaped(token)
            && (token.contains('_')
                || token.contains("::")
                || token.chars().skip(1).any(|c| c.is_uppercase()));
        if quoted || code_shaped {
            let term = token
                .trim_matches(|c: char| "`\"'".contains(c))
                .to_lowercase();
            if !term.is_empty() && !crate::query::is_filler(&term) {
                push(term);
            }
        }
    }
    out
}

/// Closed generic overview-ask nouns. A question whose stripped content
/// terms are all these nouns asks what the tool offers rather than naming
/// a concrete code target; task-value vocabulary, not a repository phrase
/// list.
pub const OVERVIEW_ASK_TERMS: &[&str] = &[
    "capability",
    "capabilities",
    "feature",
    "features",
    "overview",
];

/// Whether this query is a whole-answer overview/capability ask: non-empty
/// content terms all drawn from [`OVERVIEW_ASK_TERMS`] and no code
/// capability-domain witness. Pure over terms; no confidence or judge
/// input.
#[must_use]
pub fn overview_ask(content_terms: &[String], has_capability_domain: bool) -> bool {
    !has_capability_domain
        && !content_terms.is_empty()
        && content_terms
            .iter()
            .all(|term| OVERVIEW_ASK_TERMS.contains(&term.as_str()))
}

/// Closed actor/frame terms that describe who a capability ask is addressed
/// to rather than naming a concrete code target. Task-value vocabulary only.
pub const OVERVIEW_ACTOR_TERMS: &[&str] = &[
    "tool",
    "tools",
    "agent",
    "agents",
    "assistant",
    "user",
    "give",
    "gives",
    "this",
    "does",
    "can",
];

/// True when a term is overview-ask vocabulary or actor/frame vocabulary and
/// therefore cannot witness a concrete code target on its own.
#[must_use]
pub fn is_overview_frame_term(term: &str) -> bool {
    OVERVIEW_ASK_TERMS.contains(&term) || OVERVIEW_ACTOR_TERMS.contains(&term)
}

/// Deterministic facts for the structural overview/capability predicate.
/// No producer confidence, judge label, or model output can enter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverviewFacts {
    /// Focused query content terms.
    pub content_terms: Vec<String>,
    /// Capability domains witnessed by non-frame content terms.
    pub capability_domains: Vec<String>,
    /// Code-shaped tokens, code nouns, or resolved symbol witnesses.
    pub code_shaped_terms: Vec<String>,
}

/// A whole-answer overview/capability ask names no concrete code target:
/// no code-shaped/resolved terms, no capability-domain witness outside the
/// overview/actor frame, and every content term belongs to that frame.
/// Empty terms never fire.
#[must_use]
pub fn overview_ask_facts(facts: &OverviewFacts) -> bool {
    if facts.content_terms.is_empty()
        || !facts.code_shaped_terms.is_empty()
        || !facts.capability_domains.is_empty()
    {
        return false;
    }
    facts
        .content_terms
        .iter()
        .all(|term| is_overview_frame_term(term))
}

/// Gated structural overview predicate: disabled never fires.
#[must_use]
pub fn gated_overview_ask_facts(enabled: bool, facts: &OverviewFacts) -> bool {
    enabled && overview_ask_facts(facts)
}

/// Deterministic facts for choosing one body on the orientation route when
/// both project card material and recall rows exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrientationBodyFacts {
    /// A project card was produced.
    pub card_present: bool,
    /// Recall rows were acquired.
    pub recall_rows: usize,
    /// The query names or resolves a concrete code subject.
    pub code_subject: bool,
}

/// Which material the orientation answer keeps: card body and/or recall rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrientationBodyDecision {
    /// Keep the project card body.
    pub keep_card: bool,
    /// Keep the recall rows.
    pub keep_rows: bool,
}

/// When both card and recall rows exist, serve one body: recall rows when a
/// code subject is named/available, otherwise the card alone. Single-source
/// states keep their existing body unchanged.
#[must_use]
pub fn orientation_body_decision(facts: &OrientationBodyFacts) -> OrientationBodyDecision {
    let both = facts.card_present && facts.recall_rows > 0;
    OrientationBodyDecision {
        keep_card: facts.card_present && !(both && facts.code_subject),
        keep_rows: facts.recall_rows > 0 && !(both && !facts.code_subject),
    }
}

/// Gated single-body orientation choice: disabled reproduces both sources.
#[must_use]
pub fn gated_orientation_body_decision(
    enabled: bool,
    facts: &OrientationBodyFacts,
) -> OrientationBodyDecision {
    if enabled {
        orientation_body_decision(facts)
    } else {
        OrientationBodyDecision {
            keep_card: facts.card_present,
            keep_rows: facts.recall_rows > 0,
        }
    }
}

/// Maximum total investigation rounds including the initial retrieval.
pub const EXPLAIN_LOOP_MAX_ROUNDS: usize = 3;
/// Default raw retrieval character budget for one follow-up round.
pub const EXPLAIN_LOOP_ROUND_CHARS: usize = 2_500;
/// Lower/upper bounds accepted for a configured per-round budget.
pub const EXPLAIN_LOOP_MIN_ROUND_CHARS: usize = 200;
pub const EXPLAIN_LOOP_MAX_ROUND_CHARS: usize = 5_000;
