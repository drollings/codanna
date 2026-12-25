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

/// Lead-row cap for an unresolved explicit subject with no witness. Shares
/// the existing unanswerable cap constant so one serving bound owns both.
pub const ABSENT_SUBJECT_SERVING_CAP: usize = UNANSWERABLE_SERVING_CAP;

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
    /// Maximum content-term coverage of any served code row.
    pub max_row_content_coverage: usize,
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
        || facts.max_row_content_coverage > 0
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
/// Action lanes executed per follow-up round.
pub const EXPLAIN_LOOP_LANES_PER_ROUND: usize = 2;
/// Maximum raw candidates inspected per follow-up round, charged before
/// dedupe/filter admission.
pub const EXPLAIN_LOOP_ROUND_INSPECT_CAP: usize = 64;
/// Candidate-pool ceiling for the investigation ledger (the effective
/// cap is the larger of the base pool size and this constant).
pub const EXPLAIN_LOOP_CANDIDATE_POOL_CAP: usize = 64;
/// Maximum protected baseline rows pinned against eviction by follow-up
/// acquisitions (also bounded by `limit - 1` at selection time).
pub const EXPLAIN_LOOP_PROTECTED_PIN_LIMIT: usize = 4;
/// Maximum pre-ledger omission identities retained in the investigation
/// ledger; overflow is reported as exact per-reason counts.
pub const EXPLAIN_LOOP_OMISSION_LEDGER_CAP: usize = 128;
/// Depth bound for impact-radius style neighbor collection.
pub const EXPLAIN_LOOP_IMPACT_DEPTH: usize = 2;

/// Closed set of deterministic follow-up actions, one attempted-mask bit
/// each. Serialization is kebab-case for report payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LoopActionKind {
    /// Re-verify exact omitted candidates against live bytes.
    VerifyOmissions,
    /// Expand callees of verified seeds.
    ExpandCallees,
    /// Expand callers of verified seeds.
    ExpandCallers,
    /// Expand trait/interface implementations of verified seeds.
    ExpandImplementations,
    /// Read governed documentation sections for uncovered terms.
    ReadDocsSections,
    /// Bounded retrieval over uncovered query terms.
    SearchUncoveredTerms,
}

impl LoopActionKind {
    /// Every action kind, in bit order.
    pub const ALL: [Self; 6] = [
        Self::VerifyOmissions,
        Self::ExpandCallees,
        Self::ExpandCallers,
        Self::ExpandImplementations,
        Self::ReadDocsSections,
        Self::SearchUncoveredTerms,
    ];

    /// Attempted-mask bit for this action.
    #[must_use]
    pub const fn bit(self) -> u8 {
        match self {
            Self::VerifyOmissions => 1 << 0,
            Self::ExpandCallees => 1 << 1,
            Self::ExpandCallers => 1 << 2,
            Self::ExpandImplementations => 1 << 3,
            Self::ReadDocsSections => 1 << 4,
            Self::SearchUncoveredTerms => 1 << 5,
        }
    }

    /// Stable kebab-case name (report payloads and gaps).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VerifyOmissions => "verify-omissions",
            Self::ExpandCallees => "expand-callees",
            Self::ExpandCallers => "expand-callers",
            Self::ExpandImplementations => "expand-implementations",
            Self::ReadDocsSections => "read-docs-sections",
            Self::SearchUncoveredTerms => "search-uncovered-terms",
        }
    }
}

/// One planned follow-up lane for a round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedLoopAction {
    /// Lane to execute.
    pub kind: LoopActionKind,
}

/// Judge-free loop facts: deterministic counts and flags over the current
/// model-free snapshot only. Structurally, no producer-confidence,
/// judge-label, or margin field can enter loop decisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopFacts {
    /// Route may iterate (see `loop_route_eligible`).
    pub route_eligible: bool,
    /// Requested serving limit.
    pub limit: usize,
    /// Rounds used so far (initial acquisition counts as round one).
    pub rounds_used: usize,
    /// Configured maximum rounds.
    pub max_rounds: usize,
    /// Candidate rows in the current ledger pool.
    pub candidate_count: usize,
    /// Structured subject terms in the normalized question.
    pub subject_terms: usize,
    /// Required subject floor for the top row (`term_floor`).
    pub required_subject_floor: usize,
    /// Subject terms named by the snapshot's top row.
    pub top_subject_matches: usize,
    /// Maximum subject-term match across the pool.
    pub pool_max_subject: usize,
    /// Top row carries a signature or docstring.
    pub top_contentful: bool,
    /// Top row verifies fresh against live bytes.
    pub top_fresh: bool,
    /// Top row arrived through multiple recall legs.
    pub top_multi_leg: bool,
    /// Top row's domain agrees with the question domain.
    pub domain_agreed: bool,
    /// Served docs ground the question.
    pub docs_grounded: bool,
    /// Leg doctrine abstained (carried for reporting; the healthy-stop
    /// rule reads model-free substantiation, which already reflects it).
    pub doctrine_abstained: bool,
    /// Model-free snapshot substantiates the pool.
    pub substantiated: bool,
    /// Query term groups no served row grounds.
    pub uncovered_term_groups: usize,
    /// Omitted candidates that name exact resolvable targets.
    pub actionable_omitted_targets: usize,
    /// Pool contains exact-target (resolved) rows.
    pub has_exact_targets: bool,
    /// Pool contains a type/trait seed worth implementation expansion.
    pub has_type_or_trait_seed: bool,
    /// Operation asks for callers (operation-derived, never phrase lists).
    pub wants_callers: bool,
    /// Documentation was wanted for this route.
    pub docs_wanted: bool,
    /// Attempted action mask (`LoopActionKind::bit` values).
    pub attempted_mask: u8,
    /// Wide-first acquisition already ran for this request.
    pub wide_survey_done: bool,
    /// Calibration mode: wide acquisition only, no follow-up lanes.
    pub wide_survey_only: bool,
}

/// One round's plan: optional wide survey, bounded lanes, or a named stop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopPlan {
    /// Run/request the wide-first survey acquisition.
    pub include_wide_survey: bool,
    /// Ordered lanes to execute (at most `EXPLAIN_LOOP_LANES_PER_ROUND`).
    pub actions: Vec<PlannedLoopAction>,
    /// Named stop reason, present when the loop must not continue.
    pub stop_reason: Option<&'static str>,
}

impl LoopPlan {
    fn stop(reason: &'static str) -> Self {
        Self {
            include_wide_survey: false,
            actions: Vec::new(),
            stop_reason: Some(reason),
        }
    }

    /// Whether this plan ends iteration.
    #[must_use]
    pub fn is_stop(&self) -> bool {
        self.stop_reason.is_some()
    }
}

/// Route eligibility for bounded iteration: conceptual/unknown routes
/// only, never fixed routes (head-complete, list-only, card, or
/// file/document/project/single-symbol scopes), never exact targets,
/// and only with room for at least one protected row plus one slot.
#[must_use]
pub fn loop_route_eligible(
    intent: crate::query::Intent,
    head_complete: bool,
    list_only: bool,
    card_present: bool,
    scope: &str,
    fixed_target_query: bool,
    limit: usize,
) -> bool {
    use crate::query::Intent;
    matches!(intent, Intent::Conceptual | Intent::Unknown)
        && !head_complete
        && !list_only
        && !card_present
        && !matches!(scope, "file" | "document" | "project" | "single-symbol")
        && !fixed_target_query
        && limit >= 2
}

/// Ordered pure planning rules over `LoopFacts`. Healthy pools stop;
/// otherwise the highest task-value unattempted lanes run, bounded per
/// round. Never reads judge/producer-confidence state (none exists here).
#[must_use]
pub fn plan_loop_round(facts: &LoopFacts) -> LoopPlan {
    if !facts.route_eligible || facts.limit < 2 {
        return LoopPlan::stop("ineligible-route");
    }
    if facts.rounds_used >= facts.max_rounds {
        return LoopPlan::stop("round-cap");
    }
    let healthy_subject = facts.subject_terms == 0
        || (facts.top_subject_matches >= facts.required_subject_floor
            && facts.top_subject_matches == facts.pool_max_subject
            && facts.domain_agreed
            && (facts.top_multi_leg || facts.uncovered_term_groups == 0));
    if facts.substantiated
        && facts.top_fresh
        && facts.top_contentful
        && (facts.docs_grounded || healthy_subject)
    {
        return LoopPlan::stop("substantiated");
    }
    let include_wide_survey = !facts.wide_survey_done && !facts.wide_survey_only;
    if facts.wide_survey_only {
        return LoopPlan {
            include_wide_survey: !facts.wide_survey_done,
            actions: Vec::new(),
            stop_reason: Some("wide-survey-only"),
        };
    }
    let attempted = facts.attempted_mask;
    let candidates = [
        (
            LoopActionKind::VerifyOmissions,
            facts.actionable_omitted_targets > 0,
        ),
        (
            LoopActionKind::ExpandImplementations,
            facts.has_type_or_trait_seed,
        ),
        (LoopActionKind::ExpandCallers, facts.wants_callers),
        (
            LoopActionKind::ExpandCallees,
            facts.has_exact_targets || facts.top_subject_matches > 0 || facts.pool_max_subject > 0,
        ),
        (
            LoopActionKind::ReadDocsSections,
            facts.docs_wanted && facts.uncovered_term_groups > 0,
        ),
        (
            LoopActionKind::SearchUncoveredTerms,
            facts.uncovered_term_groups > 0,
        ),
    ];
    let actions: Vec<PlannedLoopAction> = candidates
        .into_iter()
        .filter(|(kind, wanted)| *wanted && attempted & kind.bit() == 0)
        .take(EXPLAIN_LOOP_LANES_PER_ROUND)
        .map(|(kind, _)| PlannedLoopAction { kind })
        .collect();
    if actions.is_empty() {
        if include_wide_survey {
            return LoopPlan {
                include_wide_survey: true,
                actions: Vec::new(),
                stop_reason: None,
            };
        }
        return LoopPlan {
            include_wide_survey: false,
            actions: Vec::new(),
            stop_reason: Some("no-unattempted-action"),
        };
    }
    LoopPlan {
        include_wide_survey,
        actions,
        stop_reason: None,
    }
}

/// Judge-free candidate facts for follow-up admission. `fresh` is the
/// live-verification verdict; `production_path` is false for
/// fixture/test/generated-shaped paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopCandidateFacts {
    /// Row verifies fresh against live bytes.
    pub fresh: bool,
    /// Row lives on a production path.
    pub production_path: bool,
    /// Structured subject terms the row names.
    pub subject_matches: usize,
    /// Whole-word query atoms the row grounds.
    pub grounded_atoms: usize,
    /// Grounded-atom floor for strict empty-pool admission.
    pub grounded_floor: usize,
    /// Row name is an explicitly asked identifier.
    pub explicit_identifier_match: bool,
    /// Conceptual-demotion fit (`CONCEPTUAL_DEMOTION_MAX_FIT` is best).
    pub demotion_fit: u8,
    /// The question asks for tests/fixtures/examples.
    pub asks_tests: bool,
    /// Pool was empty: strict admission applies.
    pub strict_empty_pool: bool,
}

/// Admission outcome for one follow-up candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopAdmission {
    /// Append the candidate to the ledger.
    Admit,
    /// Hold the candidate back under the named closed reason.
    Reject(&'static str),
}

/// Admission rules, in order: freshness truth first, then fixture and
/// kind-demotion task-value guards, then relevance. There is deliberately
/// no comparison against the current top row — protected pins, not
/// keys, guarantee baseline non-eviction.
#[must_use]
pub fn admit_loop_candidate(facts: &LoopCandidateFacts) -> LoopAdmission {
    if !facts.fresh {
        return LoopAdmission::Reject("stale");
    }
    if !facts.production_path && !facts.asks_tests {
        return LoopAdmission::Reject("fixture");
    }
    if facts.demotion_fit < crate::explain::rank::CONCEPTUAL_DEMOTION_MAX_FIT && !facts.asks_tests {
        return LoopAdmission::Reject("kind-demoted");
    }
    let relevant =
        facts.subject_matches > 0 || facts.grounded_atoms >= 1 || facts.explicit_identifier_match;
    if !relevant {
        return LoopAdmission::Reject("unrelated");
    }
    if facts.strict_empty_pool
        && !(facts.grounded_atoms >= facts.grounded_floor && facts.subject_matches > 0)
    {
        return LoopAdmission::Reject("unrelated");
    }
    LoopAdmission::Admit
}

/// Judge-free pin-selection facts for one baseline served row, in
/// baseline served order. The kind-fit classification is carried for
/// reporting; the witness predicate below is the selection rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinCandidateFacts {
    /// Row verifies fresh against live bytes.
    pub fresh: bool,
    /// Row carries a signature or docstring.
    pub contentful: bool,
    /// Row lives on a production path.
    pub production_path: bool,
    /// Structured subject terms the row names.
    pub subject_matches: usize,
    /// Whole-word query atoms the row grounds.
    pub grounded_atoms: usize,
    /// Grounded-atom floor (`term_floor`, floored at one by selection).
    pub grounded_floor: usize,
    /// Row kind fits the question's definition/operation target.
    pub definition_or_operation_kind_fit: bool,
    /// The question asks for tests/fixtures/examples.
    pub asks_tests: bool,
}

/// Select protected baseline indices: the first
/// `min(max_pins, limit - 1)` baseline rows, in baseline order, that
/// witness the answer (fresh, contentful, production-or-test-asked, and
/// subject- or grounded-atom-bearing). Never re-sorts by feature value.
/// With `limit >= 2` the selected count is below the limit, so every
/// pinned row survives trim at a rank no worse than baseline.
#[must_use]
pub fn select_protected_pins(
    baseline: &[PinCandidateFacts],
    max_pins: usize,
    limit: usize,
) -> Vec<usize> {
    if limit < 2 {
        return Vec::new();
    }
    let cap = max_pins.min(limit.saturating_sub(1));
    let mut selected = Vec::new();
    for (index, row) in baseline.iter().enumerate() {
        if selected.len() >= cap {
            break;
        }
        let witness = row.fresh
            && row.contentful
            && (row.production_path || row.asks_tests)
            && (row.subject_matches > 0 || row.grounded_atoms >= row.grounded_floor.max(1));
        if witness {
            selected.push(index);
        }
    }
    selected
}

/// Deterministic task-value facts for docs precedence. No judge label,
/// confidence, or margin may enter: only structural row and section facts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DocsPrecedenceFacts {
    /// Total code rows in the pool.
    pub code_rows: usize,
    /// Code rows grounding at least one code term.
    pub grounded_code_rows: usize,
    /// Grounded code rows that are live-fresh.
    pub fresh_grounded_code_rows: usize,
    /// Grounded code rows with definition/operation kinds.
    pub definition_grounded_code_rows: usize,
    /// Required code terms for coverage checks.
    pub code_terms: usize,
    /// Required doc terms for qualification checks.
    pub doc_terms: usize,
    /// Highest doc coverage among candidate sections.
    pub doc_max_coverage: usize,
    /// A candidate section heading named a doc term.
    pub doc_heading_hit: bool,
    /// At least one section already task-qualifies.
    pub doc_qualified: bool,
    /// Fixed file/document/single-symbol/project scope.
    pub fixed_route: bool,
    /// Ambiguity list route.
    pub list_only: bool,
}

/// Docs clearing decision on the task-value axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DocsPrecedenceDecision {
    /// Healthy code answer clears non-qualified docs.
    pub clear_docs: bool,
}

/// Precedence rule: a fresh grounded code answer keeps precedence over
/// documentation that does not task-qualify; fixed routes, lists, stale or
/// ungrounded code never clear docs.
#[must_use]
pub fn docs_precedence_decision(facts: &DocsPrecedenceFacts) -> DocsPrecedenceDecision {
    let docs_qualified = facts.doc_qualified
        || (facts.doc_heading_hit
            && facts.doc_terms > 0
            && facts.doc_max_coverage >= facts.doc_terms);
    let code_healthy = !facts.fixed_route
        && !facts.list_only
        && facts.code_rows > 0
        && facts.code_terms > 0
        && facts.grounded_code_rows > 0
        && facts.fresh_grounded_code_rows > 0
        && (facts.definition_grounded_code_rows > 0 || facts.grounded_code_rows == facts.code_rows);
    DocsPrecedenceDecision {
        clear_docs: code_healthy && !docs_qualified,
    }
}

/// Gated wrapper: disabled reproduces the legacy decision unchanged.
#[must_use]
pub fn gated_docs_precedence_decision(
    enabled: bool,
    legacy_clear: bool,
    facts: &DocsPrecedenceFacts,
) -> bool {
    if enabled {
        docs_precedence_decision(facts).clear_docs
    } else {
        legacy_clear
    }
}
