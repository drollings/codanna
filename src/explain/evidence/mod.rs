//! Evidence collection: intent-routed searches plus advisory judging.
//!
//! Deterministic recall serves every row in deterministic order; judge
//! verdicts, choice proposals, and rerank proposals are shadow audit
//! only and never reorder, drop, or gloss served rows. Nothing is
//! withheld on an uncalibrated signal — drops need a calibration this
//! command does not claim.

use std::collections::{HashMap, HashSet};

use crate::SymbolId;
use crate::config::Settings;
use crate::decision::{build_excerpt, truncate_excerpt};
use crate::indexing::IndexFacade;
use crate::query::DEFAULT_VECTOR_RANK_FLOOR;
use crate::query::recall::{rank_floor_ids, rrf_fuse_by};
use crate::query::{
    Citation, Freshness, Gap, Intent, Operation, QueryContent, RecallAudit, Rung, ambiguity_gap,
    build_card, capability_of_query, capability_table, cite_row_anchored, debug_emit,
    interpret_structure, is_path_query, live_bytes_for, row_domain_of, significant_terms,
    steer_is_subject, steering_target, workspace_dir,
};

use super::docs::{
    DocSection, EXPLAIN_DOC_ROWS, admits_store_direct, qualifies,
    required_terms as doc_required_terms,
};
use super::snippet::{CallSite, SourceSnippet, call_sites, source_snippet};
use crate::query::{is_procedure_frame, is_procedure_frame_query};

/// Default evidence items served per answer; `--limit` overrides.
pub const EXPLAIN_DEFAULT_LIMIT: usize = 8;
/// Hard ceiling on evidence items; cost, never quality.
pub const EXPLAIN_MAX_ITEMS: usize = 32;
/// Per-item prompt text cap; truncation is labelled, never silent.
pub const EXPLAIN_ITEM_CHARS: usize = 600;
/// Caller/callee names kept per single-symbol answer.
pub const EXPLAIN_EDGE_NAMES: usize = 5;
/// One-hop graph neighbors for recall rows: a mechanism answer needs a
/// method's callees, a type answer its members. Capped and keep-all.
pub const EXPLAIN_GRAPH_ROWS: usize = 4;
/// Maximum candidates acquired per lexical or vector probe, before fusion.
pub(crate) const EXPLAIN_RECALL_DEPTH: usize = 64;
/// Named explain probe-depth budget decoupled from judge `max_candidates`
/// when the probe-depth gate is enabled.
pub const EXPLAIN_RECALL_PROBE_DEPTH: usize = EXPLAIN_RECALL_DEPTH;
/// Seeds expanded per recall answer; near rows first.
pub const EXPLAIN_GRAPH_SEEDS: usize = 3;
/// Name-component supplement rows: whole-word query terms never match
/// camelCase names except through low-IDF ngram fragments, so component
/// matches drown. One indexed probe plus containment ranking recovers them.
pub const EXPLAIN_NAME_ROWS: usize = 4;
/// Subject terms probed for name-component matches.
pub const EXPLAIN_NAME_TERMS: usize = 4;
/// Served rows enriched with caller/callee usage edges, best-ranked first.
pub const EXPLAIN_ENRICH_ROWS: usize = 3;
/// Rows whose own source serves as a snippet; the answer shows one code
/// block, and a second only when the first row's file is not the answer's.
pub const EXPLAIN_SNIPPET_ROWS: usize = 1;
/// Line cap for one served snippet. Uncapped (`usize::MAX`): a single
/// struct/function display always serves its whole declaration block,
/// cited by its beginning/ending lines — never a limited set of lines.
pub const EXPLAIN_SNIPPET_LINES: usize = usize::MAX;
/// Char cap for one served snippet. Uncapped, matching the line cap.
pub const EXPLAIN_SNIPPET_CHARS: usize = usize::MAX;
/// Call sites rendered per row; the answer's usage examples.
pub const EXPLAIN_USAGE_ROWS: usize = 2;
/// Call sites rendered per row.
pub const EXPLAIN_USAGE_SITES: usize = 3;
/// Char cap for one call-site line.
pub const EXPLAIN_USAGE_CHARS: usize = 160;
/// Judge authority line for file listings: members serve unjudged.
pub(crate) const FILE_SCOPE_AUTH: &str = "file scope lists members; nothing judged";
/// Default judge authority before any judgment runs; card and project pools
/// keep it because the judgment stage never sees them.
pub(crate) const DEFAULT_AUTH: &str = "unconfigured: no decision backend";

/// One judged row: what was shown plus why it ranks there.
#[derive(Debug, Clone)]
pub struct JudgeMark {
    /// `relevant`, `partial`, or `irrelevant`.
    pub label: String,
    /// Top-1 distribution mass: self-doubt display only.
    pub confidence: f32,
    /// How the row was judged: cache, judged, fallback, deterministic.
    pub rung: String,
}

/// One citable row of evidence.
#[derive(Debug, Clone)]
pub struct EvidenceItem {
    /// Workspace-relative file path.
    pub file: String,
    /// Symbol name.
    pub symbol: String,
    /// Stable symbol identity.
    pub symbol_id: u32,
    /// 0-indexed definition start line from the symbol/declaration range.
    /// Part of the content identity so overloads and same-named symbols
    /// order by declaration position, never by mutable index id.
    pub start_line: u32,
    /// Symbol kind label.
    pub kind: String,
    /// Truncated signature.
    pub signature: String,
    /// Truncated doc head.
    pub doc: String,
    /// Stored test attribution (optional; older rows and tests may omit it).
    pub is_test: Option<bool>,
    /// Stored visibility code (0 public, 1 crate, 2 module, 3 private).
    pub visibility: Option<u8>,
    /// Stored language identifier (for example "rust").
    pub language_id: Option<String>,
    /// Caller names (single-symbol answers).
    pub callers: Vec<String>,
    /// Callee names (single-symbol answers).
    pub callees: Vec<String>,
    /// Per-row gaps (missing docstring, stale excerpt); travel with the row.
    pub gaps: Vec<Gap>,
    /// Verification against live bytes.
    pub freshness: Freshness,
    /// Advisory judge mark, if a backend is configured.
    pub judge: Option<JudgeMark>,
    /// Capability domain tag, when one matches.
    pub domain: Option<String>,
    /// Judge input built by the shared excerpt choke point.
    pub excerpt: String,
    /// Recall legs that voted for this row; empty for graph/name arrivals
    /// and synthetic fixtures. Reuses the `Rung` vocabulary, never new names.
    pub recall_rungs: Vec<Rung>,
    /// True when the row arrived through the incoming-Implements graph
    /// lane (an implementer no query can name). Advisory ordering input
    /// only — deterministic provenance, never a model verdict.
    pub implements_arrival: bool,
    /// Retrieval standing retained as audit/payload compatibility data
    /// (rank-normalized position in the fused pool; u16::MAX for exact/name
    /// arrivals; 0 for rows that never entered a ranked pool). Ranking keys
    /// do not consume it (see `adapter/rank.rs`).
    pub fused_standing: u16,
    /// The row's own source, read from live bytes. Filled only for the
    /// rows that serve it; absent rows keep their signature and doc.
    pub snippet: Option<SourceSnippet>,
    /// Places that call this row, with the calling line's text.
    pub usage: Vec<CallSite>,
}

/// Collected evidence for one question.
#[derive(Debug, Clone)]
pub struct Evidence {
    /// Served items, advisory-relevant first, input order otherwise.
    pub items: Vec<EvidenceItem>,
    /// One citation per item, file plus symbol identity.
    pub citations: Vec<Citation>,
    /// Named reasons where evidence runs thin.
    pub gaps: Vec<Gap>,
    /// single-symbol, multi-symbol, project, or none.
    pub scope: String,
    /// Top query domain, or general.
    pub domain: String,
    /// Gated recall measured an empty strict set.
    pub doctrine_abstained: bool,
    /// Doctrine reasons, always measured.
    pub doctrine_reasons: Vec<String>,
    /// Rows offered to the judge.
    pub judged: usize,
    /// Per-row rung labels in served order.
    pub rungs: Vec<String>,
    /// Judge authority behind the marks.
    pub auth: String,
    /// Any rung fell back; order stays deterministic.
    pub degraded: bool,
    /// A remote choice judgment declined to choose; order stays
    /// deterministic. Local judges and short pools abstain by design,
    /// never faults.
    pub choice_fault: bool,
    /// Ambiguity lists candidates instead of composing prose.
    pub list_only: bool,
    /// Rendered project card for orientation answers.
    pub card_text: Option<String>,
    /// Which recall rung served rows: lexical or semantic.
    pub recall_rung: Option<String>,
    /// Which recall legs ran and which contributed; the audit records
    /// retrieval provenance only and never steers served order.
    pub recall_audit: Option<RecallAudit>,
    /// Evidence keys the composed prose must cite.
    pub answer_keys: Vec<String>,
    /// Follow-up search terms accepted from the interpretation pass.
    pub followup_terms: Vec<String>,
    /// A fresh chat interpretation dialed this run (vs cache hit or none).
    pub interpreted_fresh: bool,
    /// Documentation sections that ground the question; served beside the
    /// code rows, cited `file :: heading`.
    pub docs: Vec<DocSection>,
    /// Branch orientation for documentation sections that came from an
    /// indexed branch (empty for default live grep).
    pub doc_branches: Vec<crate::documents::tree::DocBranchContext>,
    /// Files the project card was built from; the only citations an
    /// orientation answer may use.
    pub card_files: Vec<String>,
}

/// True when the pool substantiates nothing: empty, zero usable verdicts
/// with a weak top-1 (bare row or fixture/test path), or a pool the judge
/// read and found nothing usable in. Stated in counts and row properties
/// only — no cosine ever enters. Resolution and card answers are
/// substantiated by construction and never route here.
/// Make the trigger reachable from integration tests: calibration
/// twins evaluate it against the emptiness-only baseline directly.
pub fn is_thin(evidence: &Evidence) -> bool {
    if evidence.items.is_empty() {
        return true;
    }
    let usable = evidence
        .items
        .iter()
        .any(|item| matches!(judge_label(item), Some("relevant" | "partial")));
    if usable {
        return false;
    }
    // A judge that read the pool and dismissed every row is the strongest
    // thin signal there is: the top row's content is what fooled the
    // lexical order, not evidence. One more grounded round is owed.
    let judged = evidence
        .items
        .iter()
        .any(|item| matches!(judge_label(item), Some("irrelevant")));
    if judged {
        return true;
    }
    match evidence.items.first() {
        Some(top) => {
            let bare = top.signature.is_empty() && top.doc.is_empty();
            bare || is_fixture_path(&top.file)
        }
        None => true,
    }
}

/// True when the route is structurally fixed: a fixed scope label
/// (`file`, `document`, `project`, `single-symbol`, or the
/// `document-path` route label) or a rendered project card. Fixed
/// routes own their answer set, so caps, rescues, and arbitration
/// policies must never truncate, pad, or clear them. Single owner for
/// every fixed-route check; callers pass card presence explicitly so
/// scope-only sites keep their historical results.
#[must_use]
pub fn is_fixed_scope(scope: &str, card_present: bool) -> bool {
    card_present
        || matches!(
            scope,
            "file" | "document" | "project" | "single-symbol" | "document-path"
        )
}

pub fn scope_of(intent: Intent, items: usize, single: bool) -> &'static str {
    if intent == Intent::Orientation {
        return "project";
    }
    if items == 0 {
        return "none";
    }
    if single && items == 1 {
        return "single-symbol";
    }
    "multi-symbol"
}

/// Top capability domain for the question terms, or general.
#[must_use]
pub fn domain_of(terms: &[String]) -> String {
    let table = capability_table();
    capability_of_query(table, terms)
        .first()
        .map(|(id, _)| id.clone())
        .unwrap_or_else(|| "general".to_string())
}

/// Domain tag for one row, when its name, module, or doc matches.
fn row_domain(name: &str, module: &str, doc: &str) -> Option<String> {
    row_domain_of(capability_table(), name, module, doc)
}

/// Judge label of one row, when marked.
fn judge_label(item: &EvidenceItem) -> Option<&str> {
    item.judge.as_ref().map(|mark| mark.label.as_str())
}

/// True when the judge read this row and dismissed it. Callers that anchor
/// on the primary row use this to keep a dismissed anchor out of prose.
#[must_use]
pub fn is_dismissed(item: &EvidenceItem) -> bool {
    judge_label(item) == Some("irrelevant")
}

/// Fill missing caller/callee names on the first `limit` rows from the
/// relationship graph. Already-populated edges stand; genuinely empty
/// results stay empty — the lookup is the truth.
pub fn enrich_edges(facade: &IndexFacade, items: &mut [EvidenceItem], limit: usize) {
    for item in items.iter_mut().take(limit) {
        enrich_item_edges(facade, item);
    }
}

/// Fill missing caller/callee names on one row from the relationship
/// graph. Already-populated edges stand; genuinely empty results stay
/// empty — the lookup is the truth. The one per-item hydration owner
/// shared by batch enrichment and payload refinement.
pub fn enrich_item_edges(facade: &IndexFacade, item: &mut EvidenceItem) {
    if !item.callers.is_empty() && !item.callees.is_empty() {
        return;
    }
    let Some(id) = crate::SymbolId::new(item.symbol_id) else {
        return;
    };
    if item.callers.is_empty() {
        item.callers = edge_names(&facade.get_calling_functions(id));
    }
    if item.callees.is_empty() {
        item.callees = edge_names(&facade.get_called_functions(id));
    }
}

/// Names of related symbols, capped for the prompt.
pub(crate) fn edge_names(symbols: &[crate::Symbol]) -> Vec<String> {
    let mut names: Vec<String> = symbols.iter().map(|s| s.name.to_string()).collect();
    names.sort();
    names.dedup();
    names.truncate(EXPLAIN_EDGE_NAMES);
    names
}

/// Read what the answer shows verbatim: the top row's own source and the
/// call sites of the rows that serve usage. Both come from live bytes, so
/// a drifted index can never print code the file no longer contains; a row
/// whose name is missing from its file simply gets no snippet. `terms`
/// focus the snippet: a long body serves the window that answers, not the
/// window that happens to be first.
pub(crate) fn enrich_sources(
    facade: &IndexFacade,
    config: &Settings,
    items: &mut [EvidenceItem],
    terms: &[String],
) {
    let root = config.workspace_root.as_deref();
    for (index, item) in items.iter_mut().enumerate() {
        let Some(id) = crate::SymbolId::new(item.symbol_id) else {
            continue;
        };
        if index < EXPLAIN_USAGE_ROWS {
            item.usage = call_sites(
                facade,
                root,
                id,
                &item.symbol,
                EXPLAIN_USAGE_SITES,
                EXPLAIN_USAGE_CHARS,
            );
        }
        if index < EXPLAIN_SNIPPET_ROWS {
            let Some(symbol) = facade.get_symbol(id) else {
                continue;
            };
            item.snippet = source_snippet(
                root,
                &item.file,
                &item.symbol,
                symbol.range,
                EXPLAIN_SNIPPET_LINES,
                EXPLAIN_SNIPPET_CHARS,
                terms,
            );
        }
    }
}

/// Build one item from a live symbol, verifying against disk.
pub(crate) fn item_from_symbol(
    config: &Settings,
    symbol: &crate::Symbol,
    callers: Vec<String>,
    callees: Vec<String>,
    excerpt_cap: usize,
) -> (EvidenceItem, Citation) {
    let file = symbol.file_path.to_string();
    let name = symbol.name.to_string();
    let id = symbol.id.value();
    let kind = format!("{:?}", symbol.kind);
    let module = symbol.module_path.as_deref().unwrap_or("");
    let signature = symbol.signature.as_deref().unwrap_or("").trim().to_string();
    let doc = symbol
        .doc_comment
        .as_deref()
        .unwrap_or("")
        .trim()
        .to_string();
    let root = config.workspace_root.as_deref();
    let live = live_bytes_for(root, &file);
    // Stale rows keep their gaps; the citation only borrows trust.
    // Identity is established at the known declaration line: a signature
    // surviving elsewhere in the file must not confirm this row.
    let (citation, gaps, freshness) = cite_row_anchored(
        &file,
        &name,
        id,
        &kind,
        symbol.signature.as_deref(),
        symbol.doc_comment.as_deref(),
        live.as_deref(),
        Some(symbol.range.start_line + 1),
    );
    let caller_refs: Vec<&str> = callers.iter().map(String::as_str).collect();
    let excerpt = build_excerpt(
        Some(&signature),
        Some(&doc),
        &caller_refs,
        &crate::query::citation_label(&file, &name),
        excerpt_cap,
    );
    let item = EvidenceItem {
        file,
        symbol: name.clone(),
        symbol_id: id,
        start_line: symbol.range.start_line,
        kind,
        signature: truncate_excerpt(&signature, EXPLAIN_ITEM_CHARS),
        doc: truncate_excerpt(&doc, EXPLAIN_ITEM_CHARS),
        is_test: symbol.is_test,
        visibility: Some(symbol.visibility as u8),
        language_id: symbol
            .language_id
            .map(|language| language.as_str().to_string()),
        callers,
        callees,
        gaps,
        freshness,
        judge: None,
        domain: row_domain(&name, module, &doc),
        excerpt,
        recall_rungs: Vec::new(),
        implements_arrival: false,
        fused_standing: 0,
        snippet: None,
        usage: Vec::new(),
    };
    (item, citation)
}

fn order_terms_from_base(query: &str, mut terms: Vec<String>) -> Vec<String> {
    for token in case_tokens(query) {
        let lower = token.to_lowercase();
        if !terms.contains(&lower) {
            terms.push(lower);
        }
    }
    // Stems ride along so a row named in the root form (`rerank`) counts as
    // covering the word the question used (`reranking`). Coverage still
    // counts each term once.
    let mut stems: Vec<String> = Vec::new();
    for term in &terms {
        for stem in crate::query::stem_variants(term) {
            if stem.len() >= 3 && !terms.contains(&stem) && !stems.contains(&stem) {
                stems.push(stem);
            }
        }
    }
    terms.extend(stems);
    terms
}

fn order_terms_from(query: &str) -> Vec<String> {
    order_terms_from_base(query, significant_terms(query))
}

/// Ordering terms over the query-content projection's content terms: the
/// same case-token and stem expansion as [`order_terms`], with recognized
/// action frames stripped before expansion.
pub(crate) fn order_terms_from_content(content: &QueryContent) -> Vec<String> {
    order_terms_from_base(&content.focused, content.content_terms.clone())
}

/// Coverage atoms for retrieval/ordering.
#[must_use]
pub fn order_terms(query: &str) -> Vec<String> {
    order_terms_from(query)
}

/// Original-question ordering terms for displayed metadata/provenance,
/// never changed by the focus experiment.
#[must_use]
pub fn order_terms_original(query: &str) -> Vec<String> {
    order_terms_from(query)
}

/// How many query terms one row grounds as whole words, over its name,
/// signature, doc, and edge names. The single coverage measure: ordering
/// and the listing gate both read it.
#[must_use]
pub fn coverage_of(item: &EvidenceItem, terms: &[String]) -> usize {
    crate::query::word_grounded_atoms(terms, &super::rank::grounded_hit(item))
}

/// True when a row earns its place in the answer beyond the primary one:
/// it explains something and it shares a term with the question or
/// arrived through the implementer lane no query can name. Judge verdicts
/// never withhold rows: an `irrelevant` mark is telemetry for audit, not
/// a serving filter, until calibration earns a drop policy. Everything
/// else is a candidate that would only add noise; callers count what
/// they leave out instead of dropping silently.
#[must_use]
pub fn worth_serving(item: &EvidenceItem, terms: &[String]) -> bool {
    if item.signature.is_empty() && item.doc.is_empty() && item.callers.is_empty() {
        return false;
    }
    item.implements_arrival || coverage_of(item, terms) > 0
}

/// Drop appended rows that ground nothing in the question, keeping rows,
/// citations, and answer keys aligned and naming what was left out.
/// The card fallback appends a fused pool that can carry pure-vector rows
/// sharing no term at all; serving one beside the card would read as an
/// answer where nothing grounds it.
/// Make the rule reachable from integration tests.
pub fn retain_grounded_appends(evidence: &mut Evidence, terms: &[String]) {
    let served = evidence.items.len();
    let mut kept_items = Vec::with_capacity(served);
    let mut kept_cites = Vec::with_capacity(evidence.citations.len());
    for (item, citation) in evidence.items.drain(..).zip(evidence.citations.drain(..)) {
        if worth_serving(&item, terms) {
            kept_items.push(item);
            kept_cites.push(citation);
        }
    }
    evidence.items = kept_items;
    evidence.citations = kept_cites;
    evidence.answer_keys = evidence
        .items
        .iter()
        .map(|item| item.symbol.clone())
        .collect();
    let dropped = served.saturating_sub(evidence.items.len());
    if dropped > 0 {
        evidence.gaps.push(Gap {
            kind: "ungrounded-append".to_string(),
            detail: format!(
                "{dropped} recall row(s) share no term with the question; card serves alone"
            ),
        });
    }
}

/// Original-case tokens carrying case information: CamelCase interiors,
/// acronyms, and short capitals (`Go`). Lowercase words never qualify;
/// each would outrank the name it came from.
fn case_tokens(query: &str) -> Vec<String> {
    query
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|piece| piece.len() >= 2 && *piece != piece.to_lowercase().as_str())
        .take(EXPLAIN_NAME_TERMS)
        .map(str::to_string)
        .collect()
}

pub(crate) use crate::query::search::is_fixture_path;
pub use crate::query::search::{
    TestAttribution, is_definition_kind, path_penalty, path_penalty_with_attribution,
    test_attribution,
};

/// Apply a caller-provided permutation to rows and their citations in
/// lockstep. The permutation must be an exact bijection over positions
/// (every index exactly once); anything else — wrong length, duplicate,
/// out-of-range, or missing positions — leaves both vectors untouched so
/// a broken proposal can never orphan, duplicate, or drop a citation.
/// Atomic preserve-all: all or nothing.
pub fn apply_permutation(
    items: &mut Vec<EvidenceItem>,
    citations: &mut Vec<Citation>,
    order: &[usize],
) {
    if order.len() != items.len() || citations.len() != items.len() {
        return;
    }
    let mut seen = vec![false; items.len()];
    for index in order {
        if *index >= items.len() || seen[*index] {
            return;
        }
        seen[*index] = true;
    }
    if seen.iter().any(|used| !used) {
        return;
    }
    let mut next_items = Vec::with_capacity(items.len());
    let mut next_cites = Vec::with_capacity(citations.len());
    for index in order {
        // Bounds and uniqueness already verified above.
        next_items.push(items[*index].clone());
        next_cites.push(citations[*index].clone());
    }
    *items = next_items;
    *citations = next_cites;
}

/// Collect evidence for one classified question; read-only throughout.
pub(crate) fn new_evidence(query: &str) -> Evidence {
    Evidence {
        items: Vec::new(),
        citations: Vec::new(),
        gaps: Vec::new(),
        scope: "none".to_string(),
        domain: domain_of(&significant_terms(query)),
        doctrine_abstained: false,
        doctrine_reasons: Vec::new(),
        judged: 0,
        rungs: Vec::new(),
        auth: DEFAULT_AUTH.to_string(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        recall_rung: None,
        recall_audit: None,
        answer_keys: Vec::new(),
        followup_terms: Vec::new(),
        interpreted_fresh: false,
        docs: Vec::new(),
        doc_branches: Vec::new(),
        card_files: Vec::new(),
    }
}

pub(crate) fn wants_docs(intent: Intent) -> bool {
    matches!(
        intent,
        Intent::Conceptual | Intent::Unknown | Intent::Definition | Intent::Orientation
    )
}

mod collapse;
mod collect;
mod docs_store;
mod recall;

pub use collapse::*;
pub use collect::*;
pub use docs_store::*;
pub use recall::*;
