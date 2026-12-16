//! Evidence collection: intent-routed searches plus advisory judging.
//!
//! Deterministic recall serves every row in deterministic order; judge
//! verdicts, choice proposals, and rerank proposals are shadow audit
//! only and never reorder, drop, or gloss served rows. Nothing is
//! withheld on an uncalibrated signal — drops need a calibration this
//! command does not claim.

use crate::config::Settings;
use crate::decision::{
    AuthOutcome, Ladder, ModelRole, authorize_versioned_point, backend_for,
    backend_for_relevance_spec, build_excerpt, disambiguate_best, fingerprint_for,
    judge_choice_best, load_registry, recall_ctx_spec, recall_pair, truncate_excerpt,
};
use crate::indexing::IndexFacade;
use crate::query::DEFAULT_VECTOR_RANK_FLOOR;
use crate::query::{
    Citation, Freshness, Gap, Intent, Operation, RecallAudit, Rung,
    ambiguity_gap, apply_rank_floor, build_card, capability_of_query, capability_table,
    cite_row_anchored, classify_symbol, debug_emit, interpret_structure, is_path_query,
    live_bytes_for, mechanism_action_target, render_card, rrf_fuse_with_tie_key,
    significant_terms, steer_is_subject, steering_target, workspace_dir,
};

use crate::query::{is_procedure_frame, is_procedure_frame_query};
use super::docs::{
    DocSection, EXPLAIN_DOC_ROWS, admits_store_direct, grep_scoped as grep_docs_scoped,
    qualifies, required_terms as doc_required_terms,
};
use super::snippet::{CallSite, SourceSnippet, call_sites, source_snippet};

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
/// Line cap for one served snippet; a body longer than this is labelled
/// truncated rather than silently cut.
pub const EXPLAIN_SNIPPET_LINES: usize = 24;
/// Char cap for one served snippet.
pub const EXPLAIN_SNIPPET_CHARS: usize = 1_600;
/// Call sites rendered per row; the answer's usage examples.
pub const EXPLAIN_USAGE_ROWS: usize = 2;
/// Call sites rendered per row.
pub const EXPLAIN_USAGE_SITES: usize = 3;
/// Char cap for one call-site line.
pub const EXPLAIN_USAGE_CHARS: usize = 160;
/// Judge authority line for file listings: members serve unjudged.
const FILE_SCOPE_AUTH: &str = "file scope lists members; nothing judged";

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
    /// Retrieval standing: rank-normalized position in the fused pool
    /// (u16::MAX for the top fused row, descending; u16::MAX also for
    /// exact-match arrivals — resolved symbols and name supplements —
    /// which outrank ranking by construction; 0 for rows that never
    /// entered a ranked pool — graph arrivals, rescue rounds, fallback
    /// appends). Ordering only, never a filter. Lets the deterministic
    /// rank respect what retrieval measured instead of re-sorting purely
    /// by structure.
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
    /// Which recall legs ran and which fired; serving still follows
    /// first-non-empty-wins, so the audit never steers.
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
    /// Files the project card was built from; the only citations an
    /// orientation answer may use.
    pub card_files: Vec<String>,
}

/// Path-only fixture signal shared by the supplement penalty and the
/// rescue trigger: tests/examples/benches/fixtures rows are pool junk,
/// never top-1 material. Name-based signals stay in `file_penalty`.
fn is_fixture_path(file: &str) -> bool {
    file.starts_with("tests/")
        || file.starts_with("examples/")
        || file.starts_with("benches/")
        || file.contains("/tests/")
        || file.contains("/fixtures/")
        || file.contains("test_")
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

/// Keep response terms that occur verbatim in the cited context.
/// Significant terms minus routing noise, plus case-carrying short
/// tokens the vocabulary drops; every survivor names something the
/// retriever actually showed the model.
/// Assemble the interpretation context: deterministic ledger for
/// orientation plus project card, weak rows, and named absences as the
/// term source. The LLM sees the full context: code identifiers come
/// verbatim from the code corpus, phrases verbatim from the card/docs
/// corpus; ledger words (intent, searches, rungs) orient the choice and
/// must never become terms.
/// Returns `(llm_context, code_corpus, docs_corpus)`.
fn followup_context(
    config: &Settings,
    intent: Intent,
    evidence: &Evidence,
) -> (String, String, String) {
    use super::plan::{intent_label, planned_searches};
    let root = workspace_dir(config.workspace_root.as_deref());
    let card = render_card(&build_card(&root)).0;
    let docs = crate::decision::truncate_excerpt(&card, 1_200);
    let mut code = String::new();
    code.push_str("Project:\n");
    code.push_str(&docs);
    code.push_str("\nWeak results:\n");
    for item in evidence.items.iter().take(8) {
        let head = item
            .signature
            .lines()
            .next()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(str::to_string)
            .or_else(|| {
                item.doc
                    .lines()
                    .next()
                    .map(str::trim)
                    .filter(|line| !line.is_empty())
                    .map(str::to_string)
            })
            .unwrap_or_else(|| "(no summary indexed)".to_string());
        let (label, rung) = match &item.judge {
            Some(mark) => (mark.label.as_str(), mark.rung.as_str()),
            None => ("unjudged", "deterministic"),
        };
        code.push_str(&format!(
            "{} :: {} — {} [judge: {}, rung: {}]\n",
            item.file, item.symbol, head, label, rung
        ));
    }
    code.push_str("Known gaps:\n");
    for gap in evidence.gaps.iter().take(5) {
        code.push_str(&crate::query::gap_line(gap));
        code.push('\n');
    }
    let code =
        crate::decision::truncate_excerpt(&code, super::synthesize::EXPLAIN_EVIDENCE_BUDGET_CHARS);
    // Deterministic ledger: what was asked, tried, and measured. Cheap,
    // local, never a model verdict; orients term choice without routing.
    let mut judged_dist = std::collections::BTreeMap::new();
    for item in &evidence.items {
        let label = item
            .judge
            .as_ref()
            .map(|mark| mark.label.as_str())
            .unwrap_or("unjudged");
        *judged_dist.entry(label).or_insert(0usize) += 1;
    }
    let dist = judged_dist
        .iter()
        .map(|(label, count)| format!("{label}:{count}"))
        .collect::<Vec<_>>()
        .join(",");
    let ledger = format!(
        "Ledger (orientation only, never emit as terms):\nintent: {}\nplanned: {}\nrecall: {}\njudged: {} of {} [{}]\nscope: {} domain: {}\n",
        intent_label(intent),
        planned_searches(intent).join(","),
        evidence.recall_rung.as_deref().unwrap_or("none"),
        evidence.judged,
        evidence.items.len(),
        dist,
        evidence.scope,
        evidence.domain,
    );
    let full = format!("{ledger}\nCode context (emit terms verbatim from here only):\n{code}");
    let full =
        crate::decision::truncate_excerpt(&full, super::synthesize::EXPLAIN_EVIDENCE_BUDGET_CHARS);
    (full, code, docs)
}

/// Routing scope from resolution shape, never a model verdict.
#[must_use]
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
    let table = capability_table();
    classify_symbol(table, name, module, doc)
        .first()
        .map(|(id, _)| id.clone())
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

/// Fill missing caller/callee names on the best-ranked rows from the
/// relationship graph. Already-populated edges (resolved rows) stand;
/// genuinely empty results stay empty — the lookup is the truth.
fn enrich_top_edges(facade: &IndexFacade, items: &mut [EvidenceItem]) {
    for item in items.iter_mut().take(EXPLAIN_ENRICH_ROWS) {
        if !item.callers.is_empty() && !item.callees.is_empty() {
            continue;
        }
        let Some(id) = crate::SymbolId::new(item.symbol_id) else {
            continue;
        };
        if item.callers.is_empty() {
            item.callers = edge_names(facade.get_calling_functions(id));
        }
        if item.callees.is_empty() {
            item.callees = edge_names(facade.get_called_functions(id));
        }
    }
}

/// Names of related symbols, capped for the prompt.
fn edge_names(symbols: Vec<crate::Symbol>) -> Vec<String> {
    let mut names: Vec<String> = symbols.into_iter().map(|s| s.name.to_string()).collect();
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
fn enrich_sources(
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
fn item_from_symbol(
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
        &format!("{file} :: {name}"),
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

/// Advisory judge over collected excerpts: reorders, never withholds.
/// File listings skip judging entirely (member relevance to a path
/// query is meaningless, and `irrelevant` marks on a listing are noise):
/// rows keep `judge: None` and the file-scope auth line.
fn judge_advisory(
    config: &Settings,
    _query: &str,
    state: &str,
    items: &mut [EvidenceItem],
    file_scope: bool,
) -> (usize, Vec<String>, String, bool) {
    if file_scope {
        return (0, Vec::new(), FILE_SCOPE_AUTH.to_string(), false);
    }
    // Master kill switch plus validity: a disabled or invalid gate
    // measures nothing and dials nothing. Marks stay per-row so the
    // deterministic path keeps honest rung attribution.
    let decision = &config.models.decision;
    if !decision.enabled || decision.validate().is_err() {
        for item in items.iter_mut() {
            item.judge = Some(JudgeMark {
                label: "unjudged".to_string(),
                confidence: 0.0,
                rung: "deterministic".to_string(),
            });
        }
        return (
            0,
            vec!["deterministic".to_string(); items.len()],
            "disabled: decision gate off".to_string(),
            false,
        );
    }
    let registry = load_registry(config);
    let (model, endpoint) = recall_pair(config);
    let fingerprint = fingerprint_for(&model);
    let spec = crate::decision::DecisionPoint::RecallRelevance.spec(config);
    let spec_version = spec.version;
    let Some(judge) = backend_for_relevance_spec(config, &spec) else {
        // No backend still marks every row: provenance stays per-row.
        for item in items.iter_mut() {
            item.judge = Some(JudgeMark {
                label: "unjudged".to_string(),
                confidence: 0.0,
                rung: "deterministic".to_string(),
            });
        }
        return (
            0,
            vec!["deterministic".to_string(); items.len()],
            "unconfigured: no decision backend".to_string(),
            false,
        );
    };
    let ladder = match Ladder::new() {
        Ok(ladder) => ladder,
        Err(detail) => {
            for item in items.iter_mut() {
                item.judge = Some(JudgeMark {
                    label: "unjudged".to_string(),
                    confidence: 0.0,
                    rung: "deterministic".to_string(),
                });
            }
            return (
                0,
                vec!["deterministic".to_string(); items.len()],
                format!("ladder unavailable: {detail}"),
                true,
            );
        }
    };
    let auth = authorize_versioned_point(
        registry.as_ref(),
        crate::decision::DecisionPoint::RecallRelevance,
        spec_version,
        &fingerprint,
    );
    let auth_line = match &auth {
        AuthOutcome::Authorized { .. } => "authorized (advisory: keep-all)".to_string(),
        AuthOutcome::Shadow { reason } => format!("shadow: {reason}"),
    };
    // The judge budget is the configured cap, spent on the best-ranked
    // rows: rows past it carry no mark and say so. One batch of a bounded
    // size answers in the time the endpoint allows; an unbounded pool
    // chunks into enough POSTs that a slow backend faults the whole call.
    let cap = decision.max_candidates.max(1);
    let judged_len = items.len().min(cap);
    let judge_state = state.to_string();
    let excerpts: Vec<String> = items
        .iter()
        .take(judged_len)
        .map(|item| item.excerpt.clone())
        .collect();
    // --debug prompt visibility: redacted + capped, stderr only, never
    // persisted. Audit records stay metadata-only; this is the triage
    // channel for mis-constructed prompts.
    if config.recall.debug_flow {
        let hook = fluent_llm::decision::anonymize_hook();
        let redacted_state = crate::decision::truncate_excerpt(&hook(&judge_state), 500);
        let mut heads = Vec::new();
        for excerpt in excerpts.iter().take(3) {
            heads.push(crate::decision::truncate_excerpt(&hook(excerpt), 200));
        }
        debug_emit(
            true,
            "decision.score.prompt",
            &redacted_state,
            &[
                ("point", "recall.relevance".to_string()),
                ("version", spec_version.to_string()),
                ("state", redacted_state.clone()),
                ("excerpts_n", excerpts.len().to_string()),
                ("excerpts_head", heads.join(" || ")),
            ],
        );
    }
    let outcome = ladder.judge_rows(
        judge.as_backend(),
        &recall_ctx_spec(&model, &endpoint, false, spec_version),
        &judge_state,
        &excerpts,
    );
    let mut judged = 0usize;
    for (item, (verdict, rung)) in items
        .iter_mut()
        .take(judged_len)
        .zip(outcome.verdicts.iter().zip(outcome.rungs.iter()))
    {
        let rung_label = match rung {
            crate::decision::Rung::Rule => "rule",
            crate::decision::Rung::Cache => "cache",
            crate::decision::Rung::Judged => "judged",
            crate::decision::Rung::Fallback => "fallback",
        };
        if let Some(mark) = verdict {
            judged += 1;
            item.judge = Some(JudgeMark {
                label: mark.label.clone(),
                confidence: mark.confidence,
                rung: rung_label.to_string(),
            });
        } else {
            item.judge = Some(JudgeMark {
                label: "unjudged".to_string(),
                confidence: 0.0,
                rung: rung_label.to_string(),
            });
        }
    }
    for item in items.iter_mut().skip(judged_len) {
        item.judge = Some(JudgeMark {
            label: "unjudged".to_string(),
            confidence: 0.0,
            rung: "deterministic".to_string(),
        });
    }
    // Marks are advisory only: serving order is fixed deterministically
    // in `sort_by_rank`/`order_and_trim`, which ignore judge labels and
    // confidence. The rungs below report how each row was judged for
    // audit; they never reorder rows here.
    let rungs = items
        .iter()
        .filter_map(|item| item.judge.as_ref().map(|mark| mark.rung.clone()))
        .collect();
    debug_emit(
        config.recall.debug_flow,
        "evidence.judge",
        state,
        &[
            ("judged", judged.to_string()),
            ("cap", cap.to_string()),
            ("auth", auth_line.clone()),
            ("degraded", outcome.degraded.to_string()),
            ("pool", trace_identities(items, 8)),
        ],
    );
    (judged, rungs, auth_line, outcome.degraded)
}

/// Bounded identity list for stage traces: file plus symbol plus stable id.
/// Capped so diagnostics stay small; counts carry the remainder. No
/// verdicts, expectations, or prompt bytes travel here.
fn trace_identities(items: &[EvidenceItem], cap: usize) -> String {
    let mut parts: Vec<String> = items
        .iter()
        .take(cap)
        .map(|item| format!("{} :: {}#{}", item.file, item.symbol, item.symbol_id))
        .collect();
    if items.len() > cap {
        parts.push(format!("…+{}", items.len() - cap));
    }
    parts.join(",")
}

/// Order rows and citations by one shared permutation, then trim both to
/// the serving limit. Row gaps travel inside their rows, so trimming
/// never orphans a citation or a gap.
pub fn order_and_trim(
    items: &mut Vec<EvidenceItem>,
    citations: &mut Vec<Citation>,
    limit: usize,
    terms: &[String],
) {
    sort_by_rank(items, citations, terms);
    items.truncate(limit.max(1));
    citations.truncate(limit.max(1));
}

/// Sort rows and citations by the deterministic rank, in lockstep.
/// Sorting is stable with content-identity tie-break, so equal keys keep
/// a deterministic order regardless of pool insertion order.
pub fn sort_by_rank(
    items: &mut Vec<EvidenceItem>,
    citations: &mut Vec<Citation>,
    terms: &[String],
) {
    let shape = super::rank::QueryShape::legacy(terms);
    sort_by_rank_shape(items, citations, &shape);
}

/// Sort using an explicit query shape (recall task-value profile or the
/// legacy compatibility profile). Rows/citations stay in lockstep.
pub fn sort_by_rank_shape(
    items: &mut Vec<EvidenceItem>,
    citations: &mut Vec<Citation>,
    shape: &super::rank::QueryShape,
) {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| {
        super::rank::rank_key(&items[b], shape)
            .cmp(&super::rank::rank_key(&items[a], shape))
            // Equal ranking keys order by content identity (file, symbol,
            // kind, declaration line, signature, doc), never by the mutable
            // index id, so index rebuilds cannot flip ties.
            .then_with(|| row_identity_key(&items[a]).cmp(&row_identity_key(&items[b])))
    });
    let mut next_items = Vec::with_capacity(items.len());
    let mut next_cites = Vec::with_capacity(citations.len());
    for index in order {
        if let Some(item) = items.get(index) {
            next_items.push(item.clone());
        }
        if let Some(citation) = citations.get(index) {
            next_cites.push(citation.clone());
        }
    }
    *items = next_items;
    *citations = next_cites;
}

/// Order/trim with an explicit query shape; same lockstep guarantees as
/// [`order_and_trim`].
pub fn order_and_trim_shape(
    items: &mut Vec<EvidenceItem>,
    citations: &mut Vec<Citation>,
    limit: usize,
    shape: &super::rank::QueryShape,
) {
    sort_by_rank_shape(items, citations, shape);
    items.truncate(limit.max(1));
    citations.truncate(limit.max(1));
}

fn order_terms_from(query: &str) -> Vec<String> {
    let mut terms = significant_terms(query);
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



/// Kinds that define behaviour or a type: what a question about how
/// something works is answered by. Members, constants, and locals
/// describe a definition rather than being one.
#[must_use]
pub fn is_definition_kind(kind: &str) -> bool {
    matches!(
        kind,
        "Function"
            | "Method"
            | "Struct"
            | "Enum"
            | "Trait"
            | "Interface"
            | "Class"
            | "Module"
            | "Macro"
            | "TypeAlias"
    )
}

/// Pool-junk signal: 2 for test-named rows, 1 for test/fixture paths,
/// 0 for production code. Lower is better; ordering inverts it.
#[must_use]
pub fn path_penalty(file: &str, name: &str) -> u8 {
    let lower = name.to_lowercase();
    if lower.starts_with("test_") || lower.ends_with("_test") || lower.starts_with("tests_") {
        return 2;
    }
    if is_fixture_path(file) { 1 } else { 0 }
}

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
fn new_evidence(query: &str) -> Evidence {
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
        auth: "unconfigured: no decision backend".to_string(),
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
        card_files: Vec::new(),
    }
}

pub fn collect(
    facade: &IndexFacade,
    config: &Settings,
    intent: Intent,
    query: &str,
    limit: usize,
    allow_model: bool,
) -> Evidence {
    let excerpt_cap = config.models.decision.max_excerpt_chars.max(1);
    let mut evidence = new_evidence(query);
    if wants_docs(intent) {
        let root = workspace_dir(config.workspace_root.as_deref());
        if let Some(facts) = super::project::cargo_features(
            &root,
            facade,
            query,
            config.recall.max_candidates.max(1),
        ) {
            evidence.card_files.push(super::project::CARGO_MANIFEST.to_string());
            evidence.card_text = Some(facts.summary);
            if let Some(source) = facts.source {
                collect_single(facade, config, intent, limit, excerpt_cap, &mut evidence, &source);
                enrich_sources(facade, config, &mut evidence.items, &order_terms(query));
            }
            evidence.scope = "project".to_string();
            return evidence;
        }
        if let Some(summary) = super::project::build_or_test_layout(&root, query) {
            evidence.card_text = Some(summary);
            evidence.scope = "project".to_string();
            evidence.list_only = true;
            return evidence;
        }
    }
    match intent {
        Intent::Exact | Intent::Definition | Intent::CallerSeeking => {
            collect_resolved(
                facade,
                config,
                query,
                intent,
                limit,
                excerpt_cap,
                &mut evidence,
            );
            // Resolved rows arrive by exact match (symbol id, path, or
            // steered name), not by ranking: they share the top standing
            // uniformly, so their internal order survives into the rank
            // below while exactness outranks fused retrieval.
            for item in evidence.items.iter_mut() {
                item.fused_standing = u16::MAX;
            }
        }
        Intent::Orientation => {
            collect_card(config, &mut evidence);
            // Fallback as a step after the card, never an edit inside it:
            // a code-location question routed to orientation gains recall
            // rows beside the card. The card, its files, domain, and project
            // scope stand; only rows append, capped at the serving limit.
            let names_code = crate::query::task_shape_with(query, |term| {
                match crate::mcp::service::resolve_symbol_or_id(
                    facade,
                    &crate::mcp::service::SymbolTarget {
                        name: Some(term.to_string()),
                        symbol_id: None,
                    },
                    None,
                ) {
                    crate::mcp::service::SymbolResolution::Resolved { .. } => Some(1),
                    crate::mcp::service::SymbolResolution::Ambiguous { candidates, .. } => {
                        Some(candidates.len())
                    }
                    _ => None,
                }
            });
            if names_code && evidence.items.is_empty() {
                collect_recall(facade, query, limit, excerpt_cap, config, &mut evidence);
                // Keep only appends that ground the question: a fused pool
                // can carry pure-vector rows sharing no term at all, and a
                // row that explains nothing earns no place beside the card.
                retain_grounded_appends(&mut evidence, &order_terms(query));
                if evidence.items.len() > limit {
                    evidence.items.truncate(limit);
                    evidence.citations.truncate(limit);
                }
            }
        }
        Intent::Conceptual | Intent::Unknown => {
            let mut routed = false;
            if intent == Intent::Conceptual
                && let Some(subject) = mechanism_action_target(query)
            {
                use crate::query::Subject;
                match subject {
                    Subject::Exact(target) if is_path_query(&target) => {
                        collect_file(facade, config, &target, limit, excerpt_cap, &mut evidence);
                        routed = true;
                    }
                    Subject::Exact(name) => {
                        if let Some(id) =
                            probe_subject_target(facade, std::slice::from_ref(&name), limit)
                            && let Some(symbol) = facade.get_symbol(crate::SymbolId(id))
                        {
                            collect_single(
                                facade,
                                config,
                                intent,
                                limit,
                                excerpt_cap,
                                &mut evidence,
                                &symbol,
                            );
                            for item in evidence.items.iter_mut() {
                                item.fused_standing = u16::MAX;
                            }
                            routed = true;
                        }
                    }
                    Subject::Descriptive(terms) => {
                        if let Some(id) = probe_subject_target(facade, &terms, limit)
                            && let Some(symbol) = facade.get_symbol(crate::SymbolId(id))
                        {
                            collect_single(
                                facade,
                                config,
                                intent,
                                limit,
                                excerpt_cap,
                                &mut evidence,
                                &symbol,
                            );
                            for item in evidence.items.iter_mut() {
                                item.fused_standing = u16::MAX;
                            }
                            routed = true;
                        }
                    }
                    Subject::Unresolved => {}
                }
            }
            if !routed {
                collect_recall(facade, query, limit, excerpt_cap, config, &mut evidence);
            }
        }
    }
    if intent == Intent::Orientation {
        collect_docs(config, intent, query, &mut evidence);
        evidence.scope = scope_of(intent, evidence.items.len(), false).to_string();
        return evidence;
    }
    // Early interpretation for recall intents: no cache on the serving
    // path (read-only). The single rescue dial below owns expansion;
    // reuse across requests waits for an earned policy.
    let mut interpreted_fresh = false;
    // Recall rows gain one-hop Defines/Calls neighbors before judging, so
    // mechanism answers reach callees and type answers reach members that
    // share no query term. Capped, deduped, keep-all. Caps report known
    // counts with an explicit lower bound when the budget binds.
    let mut graph_ids = Vec::new();
    let mut name_ids = Vec::new();
    if evidence.recall_rung.is_some() {
        let mut seen: std::collections::HashSet<u32> =
            evidence.items.iter().map(|item| item.symbol_id).collect();
        // Bare names carry no edges; seed from contentful rows so the
        // expansion budget is spent where relations actually live.
        let seeds: Vec<EvidenceItem> = evidence
            .items
            .iter()
            .filter(|item| !item.signature.is_empty() || !item.doc.is_empty())
            .take(EXPLAIN_GRAPH_SEEDS)
            .cloned()
            .collect();
        let mut extra = Vec::new();
        graph_ids = expand_graph(facade, config, &seeds, &mut seen, excerpt_cap, &mut extra);
        if graph_ids.len() >= EXPLAIN_GRAPH_ROWS {
            evidence.gaps.push(Gap {
                kind: "recall-capped".to_string(),
                detail: format!(
                    "graph expansion reached {EXPLAIN_GRAPH_ROWS} rows; served lower bound, remainder unknown"
                ),
            });
        }
        // Graph arrivals inherit their anchor's standing: relational
        // evidence is as good as the row that led here, never pool-tail
        // by default. The implements tier still separates arrivals from
        // vocabulary rows below.
        let seed_best = seeds
            .iter()
            .map(|seed| seed.fused_standing)
            .max()
            .unwrap_or(0);
        for (mut item, citation) in extra {
            item.fused_standing = seed_best;
            evidence.items.push(item);
            evidence.citations.push(citation);
        }
        // Name-component matches the BM25 order buries arrive the same way.
        // Early interpreted terms join the query atoms (all grounded).
        let mut named = Vec::new();
        name_ids = supplement_names(
            facade,
            config,
            query,
            &evidence.followup_terms,
            &mut seen,
            excerpt_cap,
            &mut named,
        );
        if name_ids.len() >= EXPLAIN_NAME_ROWS {
            evidence.gaps.push(Gap {
                kind: "recall-capped".to_string(),
                detail: format!(
                    "name supplement reached {EXPLAIN_NAME_ROWS} rows; served lower bound, remainder unknown"
                ),
            });
        }
        // Name-component matches arrive by exact name: top standing,
        // uniformly, so the supplement's internal kind order survives
        // while exactness outranks fused retrieval below.
        for (mut item, citation) in named {
            item.fused_standing = u16::MAX;
            evidence.items.push(item);
            evidence.citations.push(citation);
        }
    }
    // Judge only when rows exist; empty evidence abstains without dialing.
    // State stays the bare query: intent-prefixing was tried twice
    // (pipe-joined, then labeled) and detracted both times on live
    // recall pools (22/30, then 19/30 vs 23-24 baseline) while frozen
    // calibration held flat. Intent conditions routing upstream, never
    // the generic rubric here; intent-aware judging needs a v2 rubric
    // with frozen goldens, not a state prefix. Template untouched.
    let state = truncate_excerpt(query, excerpt_cap);
    // Fold same-code rows before anything counts them: a stale index
    // keeps both sides of an edit, and two ids for one definition would
    // otherwise be judged twice and read as ambiguity downstream.
    let merged = collapse_evidence(&mut evidence);
    if merged > 0 {
        evidence.gaps.push(Gap {
            kind: "duplicate-rows".to_string(),
            detail: format!("{merged} row(s) were the same definition under a second index id"),
        });
    }
    // Deterministic order first, so the judge budget lands on the rows
    // that would serve anyway.
    let terms = order_terms(query);
    sort_by_rank(&mut evidence.items, &mut evidence.citations, &terms);
    let (judged, _, auth, degraded) = judge_advisory(
        config,
        query,
        &state,
        &mut evidence.items,
        evidence.scope == "file",
    );
    evidence.judged = judged;
    evidence.auth = auth;
    evidence.degraded = degraded;
    // Judge cap accounting: rows past the configured candidate budget
    // carry deterministic marks without a verdict. Known counts, never
    // silent.
    {
        let cap = config.models.decision.max_candidates.max(1);
        if evidence.items.len() > cap && evidence.scope != "file" {
            evidence.gaps.push(Gap {
                kind: "judge-capped".to_string(),
                detail: format!(
                    "judge budget {cap}; {} row(s) served deterministically beyond it",
                    evidence.items.len() - cap
                ),
            });
        }
        // Row excerpt cap accounting: excerpts that hit the configured
        // budget are truncated and labelled. Count them, do not invent
        // bytes for untouched rows.
        let capped_excerpts = evidence
            .items
            .iter()
            .filter(|item| item.excerpt.len() >= excerpt_cap)
            .count();
        if capped_excerpts > 0 {
            evidence.gaps.push(Gap {
                kind: "excerpt-capped".to_string(),
                detail: format!(
                    "{capped_excerpts} excerpt(s) capped at {excerpt_cap} chars; labelled, never silent"
                ),
            });
        }
    }
    // Docs-grounded second chance, one round only: when the pool
    // substantiates nothing, recall once more with interpreted terms.
    // Early terms are reused without redialing; only an empty early
    // result triggers one rescue dial with the richer post-recall context.
    // Ungrounded terms never reach recall.
    let first_pass: Vec<u32> = evidence.items.iter().map(|item| item.symbol_id).collect();
    if allow_model
        && matches!(intent, Intent::Conceptual | Intent::Unknown)
        && is_thin(&evidence)
    {
        if !evidence.followup_terms.is_empty() {
            let cached = evidence.followup_terms.clone();
            rescue_recall(facade, config, &cached, limit, excerpt_cap, &mut evidence);
            dedup_rows(&mut evidence);
            let (judged, _, _, degraded) = judge_advisory(
                config,
                query,
                &state,
                &mut evidence.items,
                evidence.scope == "file",
            );
            evidence.judged += judged;
            evidence.degraded = evidence.degraded || degraded;
        } else {
            let (llm_context, grounding, docs) = followup_context(config, intent, &evidence);
            let (terms, dialed, gap) =
                super::interpret::interpret_live(config, query, &llm_context, &grounding, &docs);
            if let Some(gap) = gap {
                evidence.gaps.push(gap);
            }
            if dialed {
                interpreted_fresh = true;
            }
            if terms.is_empty() {
                if dialed {
                    // The model answered but nothing survived grounding;
                    // interpret_live already recorded why.
                }
            } else {
                evidence.followup_terms = terms.clone();
                rescue_recall(facade, config, &terms, limit, excerpt_cap, &mut evidence);
                dedup_rows(&mut evidence);
                // The new rows need marks before ordering; re-judging the pool
                // is one bounded batch, never an open loop.
                let (judged, _, _, degraded) = judge_advisory(
                    config,
                    query,
                    &state,
                    &mut evidence.items,
                    evidence.scope == "file",
                );
                evidence.judged += judged;
                evidence.degraded = evidence.degraded || degraded;
            }
        }
        // A second round may only add: arrivals the judge finds unusable
        // still serve keep-all; the verdict is shadow audit, never a
        // serving filter, so a rescue that guesses wrong can never
        // displace the first pass it was meant to improve. Follow-up
        // terms stay as per-request provenance of the rescue attempt,
        // even when the round adds no new rows.
        let arrivals_before = evidence.items.len();
        let _had_arrivals = drop_unusable_arrivals(&mut evidence, &first_pass);
        debug_emit(
            config.recall.debug_flow,
            "recall.rescue",
            query,
            &[
                ("first_pass", first_pass.len().to_string()),
                ("pool_after_rescue", arrivals_before.to_string()),
                ("served_after_drop", evidence.items.len().to_string()),
                ("followup", evidence.followup_terms.join(",")),
            ],
        );
        // Independent shadow recovery (no serving effect): one bounded
        // no-model lexical probe on the structured subject, gated by
        // first-pass doubt plus a missing independent witness. A single
        // partial judge mark never decides alone. Emits opportunity only;
        // the existing rescue slot above still owns any serving mutation.
        shadow_recovery_probe(facade, config, query, &evidence, &first_pass);
    }
    evidence.interpreted_fresh = interpreted_fresh;
    // Recall pools at depth; order and trim to the serving limit here.
    // Resolved arms already cap, so the trim is a no-op for them. A trim
    // that bites is named with known counts, never silent.
    {
        let before = evidence.items.len();
        debug_emit(
            config.recall.debug_flow,
            "evidence.pre_trim",
            query,
            &[
                ("pool", trace_identities(&evidence.items, 8)),
                ("count", before.to_string()),
                ("limit", limit.to_string()),
            ],
        );
        let terms = order_terms(query);
        order_and_trim(
            &mut evidence.items,
            &mut evidence.citations,
            limit,
            &terms,
        );
        debug_emit(
            config.recall.debug_flow,
            "evidence.served",
            query,
            &[
                ("served", trace_identities(&evidence.items, 8)),
                ("count", evidence.items.len().to_string()),
                ("limit", limit.to_string()),
            ],
        );
        let dropped = before.saturating_sub(evidence.items.len());
        if dropped > 0 {
            evidence.gaps.push(Gap {
                kind: crate::query::GAP_TRUNCATED.to_string(),
                detail: format!(
                    "serving trim kept {} of {before} rows at limit {limit}; {dropped} beyond-cap row(s) withheld by budget",
                    evidence.items.len(),
                ),
            });
        }
    }
    // Choice proposal over the served set: one bulk relative judgment.
    // The winner floats first (everyone else keeps order); nothing is
    // dropped, so keep-all holds by construction. An unanswered choice
    // changes nothing. Ambiguity lists choose through the disambiguation
    // spec (rotate spreads the id-order bias same-named candidates
    // carry); recall pools keep the rerank spec. Shadow posture on the
    // registry only: no registry entry is created or consulted.
    // (Chat rerank, if any, runs later in run() and verified-permutes.)
    if (evidence.recall_rung.is_some() || evidence.list_only) && evidence.items.len() > 1 {
        // Choice is a decision-model leg: a disabled gate is inert on every
        // transport and dials nothing, matching relevance judging.
        if config.models.decision.is_active()
            && let Some(backend) = backend_for(ModelRole::Decision, config)
        {
            let choice_state = state.clone();
            let pool: Vec<String> = evidence
                .items
                .iter()
                .take(6)
                .map(|item| item.excerpt.clone())
                .collect();
            let point = if evidence.list_only {
                crate::decision::DecisionPoint::SteerDisambiguate
            } else {
                crate::decision::DecisionPoint::RecallRerank
            };
            if config.recall.debug_flow {
                let hook = fluent_llm::decision::anonymize_hook();
                let redacted_state =
                    crate::decision::truncate_excerpt(&hook(&choice_state), 500);
                let mut heads = Vec::new();
                for excerpt in pool.iter().take(3) {
                    heads.push(crate::decision::truncate_excerpt(&hook(excerpt), 200));
                }
                debug_emit(
                    true,
                    "decision.choice.prompt",
                    &redacted_state,
                    &[
                        ("point", point.id().to_string()),
                        ("version", point.version().to_string()),
                        ("state", redacted_state.clone()),
                        ("candidates_n", pool.len().to_string()),
                        ("candidates_head", heads.join(" || ")),
                    ],
                );
            }
            let position = if evidence.list_only {
                disambiguate_best(&backend, config, &state, &pool)
            } else {
                judge_choice_best(&backend, config, &state, &pool)
            };
            if let Some(position) = position {
                if position > 0 && position < evidence.items.len() {
                    // Order-only: the winner floats first, everyone else keeps
                    // order. Keep-all holds: no row is dropped, the proposal
                    // only reorders. The float is named in gaps/debug for audit.
                    let mut order: Vec<usize> = (0..evidence.items.len()).collect();
                    order.remove(position);
                    order.insert(0, position);
                    apply_permutation(&mut evidence.items, &mut evidence.citations, &order);
                    if let Some(mark) = evidence.items[0].judge.as_mut() {
                        mark.rung = "choice".to_string();
                    }
                    evidence.gaps.push(Gap {
                        kind: "choice-floated".to_string(),
                        detail: format!(
                            "choice proposed position {position}; winner floats first, keep-all"
                        ),
                    });
                    debug_emit(
                        config.recall.debug_flow,
                        "decision.choice.shadow",
                        &choice_state,
                        &[
                            ("proposed", position.to_string()),
                            ("served", "floated".to_string()),
                        ],
                    );
                } else {
                    evidence.gaps.push(Gap {
                        kind: "choice-shadow".to_string(),
                        detail: format!(
                            "choice proposed position {position}; already first, order unchanged"
                        ),
                    });
                    debug_emit(
                        config.recall.debug_flow,
                        "decision.choice.shadow",
                        &choice_state,
                        &[
                            ("proposed", position.to_string()),
                            ("served", "first-unchanged".to_string()),
                        ],
                    );
                }
            } else if backend.kind() == "remote" {
                // A remote backend that declines to choose did not
                // respond (transport fault, unknown label, degenerate
                // spec); local judges and short pools abstain by design.
                evidence.choice_fault = true;
            }
        }
    }
    // Graph and name rows keep their entry rung unless freshly judged:
    // the mark says how it ranked, the rung says how it arrived.
    if !graph_ids.is_empty() || !name_ids.is_empty() {
        for item in &mut evidence.items {
            let arrival = if graph_ids.contains(&item.symbol_id) {
                Some("graph")
            } else if name_ids.contains(&item.symbol_id) {
                Some("name")
            } else {
                None
            };
            if let (Some(rung), Some(mark)) = (arrival, &mut item.judge) {
                if matches!(
                    mark.rung.as_str(),
                    "fallback" | "unjudged" | "deterministic"
                ) {
                    mark.rung = rung.to_string();
                }
            }
        }
    }
    // Usage edges for the best-ranked rows: recall rows arrive edgeless,
    // so the answer shows their callers/callees from the graph. Resolved
    // rows already carry edges; ambiguity lists carry their own (above)
    // and never gain a winner's edges; file listings stay bare indexes.
    if !evidence.list_only && evidence.scope != "file" {
        enrich_top_edges(facade, &mut evidence.items);
        enrich_sources(facade, config, &mut evidence.items, &order_terms(query));
    }
    // Honest thin-evidence signal for recall pools: judged marks exist,
    // every one says irrelevant, and nothing relevant or partial served.
    // The candidates still list (keep-all), but the gap names the miss
    // instead of letting the digest read as an answer.
    if evidence.recall_rung.is_some() && !evidence.items.is_empty() {
        let any_usable = evidence
            .items
            .iter()
            .any(|item| matches!(judge_label(item), Some("relevant" | "partial")));
        let any_irrelevant = evidence
            .items
            .iter()
            .any(|item| judge_label(item) == Some("irrelevant"));
        if !any_usable && any_irrelevant {
            evidence.gaps.push(Gap {
                kind: "no-relevant-hit".to_string(),
                detail:
                    "no served row was judged relevant; candidates below are best recall matches only"
                        .to_string(),
            });
        }
    }
    evidence.rungs = evidence
        .items
        .iter()
        .map(|item| {
            item.judge
                .as_ref()
                .map(|mark| mark.rung.clone())
                .unwrap_or_else(|| "deterministic".to_string())
        })
        .collect();
    if evidence.recall_rung.is_some() {
        evidence.answer_keys = evidence
            .items
            .iter()
            .map(|item| item.symbol.clone())
            .collect();
    }
    // Degradation accumulates across passes: the first-pass flag plus any
    // rescue-pass degradation. Never overwrite with the first pass alone,
    // or a faulty rescue dial would vanish from audit.
    evidence.degraded = evidence.degraded || degraded;
    // Documentation leg, last so its citations join whatever answer keys
    // the serving arm already fixed. Deterministic grep over live bytes;
    // the shared term rule and coverage measure decide what serves.
    collect_docs(config, intent, query, &mut evidence);
    // Single-symbol scope is earned by resolution, never by row count:
    // one recall row is still a multi-candidate answer.
    // File scope names its own lane; every other arm resolves here, with
    // single-symbol earned by resolution and never by row count.
    let single = evidence.scope == "single-symbol";
    if evidence.scope != "file" {
        evidence.scope = scope_of(intent, evidence.items.len(), single).to_string();
    }
    evidence
}

/// Intents whose answers live in prose as much as in code. Exact lookups,
/// caller lists, file listings, and the orientation card are structural:
/// documentation can only add noise beside them.
fn wants_docs(intent: Intent) -> bool {
    matches!(
        intent,
        Intent::Conceptual | Intent::Unknown | Intent::Definition | Intent::Orientation
    )
}

/// Serve the documentation sections that ground the question, and let the
/// composed prose cite them: a doc citation is evidence like any other.
///
/// Docs earn the answer when the code pool does not have one — nothing
/// judged relevant or partial — or when a section is maximally on-topic
/// (heading hit plus every query term). Beside code rows that already
/// answer, a section sharing two words of a three-word question is
/// commentary at best, and concision is the point.
/// Shadow indexed fallback probe: one bounded read-only lookup for
/// calibration only. Never mutates evidence, never syncs, never creates a
/// store, never warms providers. Records trigger opportunity (live miss vs
/// store hit) and selection (verified sections) via `debug_emit` so a
/// later receipt can measure opportunity precision/recall separately from
/// served-answer precision/recall while shadow bytes stay identical.
fn shadow_store_probe(config: &Settings, query: &str) {
    if !config.recall.debug_flow {
        return;
    }
    // Explicit budgets pinned before any A/B: one lookup, bounded
    // candidates/files/bytes/time, stable identity, no refresh.
    const SHADOW_LIMIT: usize = 5;
    const SHADOW_TIME_MS: u128 = 500;
    if !config.documents.enabled || config.documents.collections.is_empty() {
        debug_emit(
            true,
            "evidence.store_shadow",
            query,
            &[
                ("eligible", "false".to_string()),
                ("reason", "no configured collections".to_string()),
            ],
        );
        return;
    }
    let store_path = config.index_path.join("documents");
    let started = std::time::Instant::now();
    let store = match crate::documents::DocumentStore::open_existing(&store_path) {
        Ok(store) => store,
        Err(detail) => {
            debug_emit(
                true,
                "evidence.store_shadow",
                query,
                &[
                    ("eligible", "false".to_string()),
                    ("reason", format!("absent store: {detail}")),
                ],
            );
            return;
        }
    };
    let terms = doc_required_terms(query);
    // Allowed roots: configured collection paths (existing dirs/files only).
    // Reads never widen outside these roots; the adapter enforces containment.
    let mut roots: Vec<std::path::PathBuf> = Vec::new();
    let mut collections: Vec<String> = Vec::new();
    for (name, collection) in &config.documents.collections {
        collections.push(name.clone());
        for path in &collection.paths {
            if path.exists() {
                roots.push(path.clone());
            }
        }
    }
    if let Some(workspace) = config.workspace_root.as_deref() {
        if workspace.exists() {
            roots.push(workspace.to_path_buf());
        }
    }
    if roots.is_empty() {
        debug_emit(
            true,
            "evidence.store_shadow",
            query,
            &[
                ("eligible", "false".to_string()),
                ("reason", "no existing allowed roots".to_string()),
            ],
        );
        return;
    }
    let mut verified = 0usize;
    let mut checked = 0usize;
    // One lookup per eligible request: try collections in sorted order,
    // stop at the first verified section to bound work.
    let mut sorted = collections.clone();
    sorted.sort();
    for collection in sorted.iter().take(2) {
        if started.elapsed().as_millis() > SHADOW_TIME_MS {
            break;
        }
        let found = match store.search_lexical(&crate::documents::SearchQuery {
            text: query.to_string(),
            collection: Some(collection.clone()),
            limit: SHADOW_LIMIT,
            ..Default::default()
        }) {
            Ok(found) => found,
            Err(detail) => {
                debug_emit(
                    true,
                    "evidence.store_shadow",
                    query,
                    &[
                        ("eligible", "true".to_string()),
                        ("collection", collection.clone()),
                        ("fault", format!("{detail}")),
                    ],
                );
                continue;
            }
        };
        for hit in found.iter().take(SHADOW_LIMIT) {
            checked += 1;
            if crate::cli::commands::explain::docs::from_store_hit(hit, &roots, &terms).is_some() {
                verified += 1;
                break;
            }
        }
        if verified > 0 {
            break;
        }
    }
    debug_emit(
        true,
        "evidence.store_shadow",
        query,
        &[
            ("eligible", "true".to_string()),
            ("checked", checked.to_string()),
            ("verified", verified.to_string()),
            ("limit", SHADOW_LIMIT.to_string()),
            ("elapsed_ms", started.elapsed().as_millis().to_string()),
        ],
    );
}

/// Existing allowed paths for live documentation reads. Configured
/// collection paths are the knowledge-base scope; when no collection
/// carries paths, fall back to the workspace root (the legacy behavior
/// for unconfigured checkouts and tests). Missing configured paths are
/// skipped, never silently widened back to the whole workspace.
fn configured_doc_paths(
    config: &Settings,
    root: &std::path::Path,
) -> Option<Vec<std::path::PathBuf>> {
    let mut configured = false;
    let mut paths: Vec<std::path::PathBuf> = Vec::new();
    let mut names: Vec<&String> = config.documents.collections.keys().collect();
    names.sort();
    for name in names {
        let Some(collection) = config.documents.collections.get(name) else {
            continue;
        };
        for path in &collection.paths {
            configured = true;
            let absolute = if path.is_absolute() {
                path.clone()
            } else {
                root.join(path)
            };
            if absolute.exists() {
                paths.push(absolute.canonicalize().unwrap_or(absolute));
            }
        }
    }
    if !configured {
        return None;
    }
    paths.sort();
    paths.dedup();
    Some(paths)
}

/// Budgets for the bounded read-only indexed-document fallback.
const STORE_FALLBACK_HITS: usize = 5;
const STORE_FALLBACK_TIME_MS: u128 = 500;
const STORE_FALLBACK_COLLECTIONS: usize = 2;
const STORE_FALLBACK_CANDIDATES: usize = 5;

/// True when a fresh code row covers every required base term; such a
/// confirmed code answer keeps precedence over indexed documentation.
/// Task-value evidence only: judge labels/confidence never enter.
#[must_use]
pub fn has_healthy_code_answer(evidence: &Evidence, terms: &[String]) -> bool {
    if terms.is_empty() {
        return false;
    }
    let need = terms.len();
    evidence.items.iter().any(|item| {
        item.freshness == Freshness::Fresh && coverage_of(item, terms) >= need
    })
}

/// Eligibility for the bounded read-only document fallback: how-to
/// procedure-frame asks with no healthy code answer witness. Task-value
/// evidence only (judge labels/confidence never enter); structural routes
/// stay off the store path.
#[must_use]
pub fn store_fallback_eligible(
    config: &Settings,
    intent: Intent,
    query: &str,
    evidence: &Evidence,
    terms: &[String],
) -> bool {
    if !config.documents.store_fallback || !config.documents.enabled {
        return false;
    }
    if !matches!(intent, Intent::Conceptual | Intent::Unknown) {
        return false;
    }
    if evidence.list_only || evidence.card_text.is_some() || evidence.scope == "file" {
        return false;
    }
    if terms.is_empty() {
        return false;
    }
    let structure = interpret_structure(query);
    if !matches!(structure.operation, Operation::Explain | Operation::Unknown) {
        return false;
    }
    if !is_procedure_frame_query(query) {
        return false;
    }
    !has_healthy_code_answer(evidence, terms)
}

/// One bounded read-only lexical lookup over an existing document store,
/// verified against live bytes inside configured collection roots. Never
/// creates or syncs a store and never dials a provider. Returns at most one
/// directly answering section, or empty when none qualifies.
fn store_fallback_sections(
    config: &Settings,
    root: &std::path::Path,
    allowed: &[std::path::PathBuf],
    terms: &[String],
) -> Vec<DocSection> {
    if allowed.is_empty() {
        return Vec::new();
    }
    let store_path = config.index_path.join("documents");
    let Ok(store) = crate::documents::DocumentStore::open_existing(&store_path) else {
        return Vec::new();
    };
    let mut collections: Vec<String> = config
        .documents
        .collections
        .iter()
        .filter(|(_, collection)| {
            collection.paths.iter().any(|path| {
                let absolute = if path.is_absolute() {
                    path.clone()
                } else {
                    root.join(path)
                };
                absolute.exists()
            })
        })
        .map(|(name, _)| name.clone())
        .collect();
    collections.sort();
    // Query the lookup with content terms only: generic how-to frame nouns
    // and question fillers would otherwise dominate the literal-term match
    // with chunks that merely repeat them.
    let search_text = terms
        .iter()
        .filter(|term| !is_procedure_frame(term))
        .cloned()
        .collect::<Vec<_>>()
        .join(" ");
    if search_text.is_empty() {
        return Vec::new();
    }
    let started = std::time::Instant::now();
    let mut checked = 0usize;
    for collection in collections.iter().take(STORE_FALLBACK_COLLECTIONS) {
        if started.elapsed().as_millis() > STORE_FALLBACK_TIME_MS {
            break;
        }
        let Ok(found) = store.search_lexical(&crate::documents::SearchQuery {
            text: search_text.clone(),
            collection: Some(collection.clone()),
            limit: STORE_FALLBACK_HITS,
            ..Default::default()
        }) else {
            continue;
        };
        for hit in found.iter().take(STORE_FALLBACK_HITS) {
            if checked >= STORE_FALLBACK_CANDIDATES {
                return Vec::new();
            }
            checked += 1;
            let Some(mut section) =
                super::docs::from_store_hit_with_workspace(hit, allowed, Some(root), terms)
            else {
                continue;
            };
            if !admits_store_direct(&section, terms) {
                continue;
            }
            section.store_verified = true;
            return vec![section];
        }
    }
    Vec::new()
}

fn collect_docs(config: &Settings, intent: Intent, query: &str, evidence: &mut Evidence) {
    if !wants_docs(intent) || evidence.list_only {
        return;
    }
    // Query text is used as-is; no preamble focus transform.
    // Shadow indexed fallback (no serving effect): one bounded read-only
    // lookup whose trigger/selection is recorded for calibration while the
    // served `evidence.docs` still come from the live grep below. Keeps the
    // previous bytes identical by construction — no mutation here.
    shadow_store_probe(config, query);
    let root = workspace_dir(config.workspace_root.as_deref());
    let allowed = configured_doc_paths(config, &root);
    let code_terms = order_terms(query);
    let doc_terms = doc_required_terms(query);
    let mut docs = grep_docs_scoped(&root, allowed.as_deref(), query, EXPLAIN_DOC_ROWS);
    if docs.len() >= EXPLAIN_DOC_ROWS {
        evidence.gaps.push(Gap {
            kind: "docs-capped".to_string(),
            detail: format!(
                "documentation grep reached {EXPLAIN_DOC_ROWS} sections; served lower bound, remainder unknown"
            ),
        });
    }
    // The card already rendered its own sources; a section from the same
    // file would repeat the answer the card just gave.
    docs.retain(|doc| !evidence.card_files.contains(&doc.file));
    let live_qualified = docs.iter().any(|doc| qualifies(doc, &doc_terms));
    if !live_qualified
        && store_fallback_eligible(config, intent, query, evidence, &doc_terms)
        && let Some(allowed_paths) = allowed.as_deref()
    {
        let fallback = store_fallback_sections(config, &root, allowed_paths, &doc_terms);
        if !fallback.is_empty() {
            let mut merged = fallback;
            for doc in docs {
                if merged.len() >= EXPLAIN_DOC_ROWS {
                    break;
                }
                if !merged
                    .iter()
                    .any(|m| m.file == doc.file && m.heading == doc.heading)
                {
                    merged.push(doc);
                }
            }
            docs = merged;
        }
    }
    evidence.docs = docs;
    // Deterministic admission: docs earn the answer when the code pool
    // lacks grounding — never on a judge verdict alone, but a code pool
    // that merely mentions a term must not evict documentation that
    // answers. A section sharing query terms beside code rows that ground
    // the question is commentary at best, and concision is the point. A
    // code row clears docs only when it both grounds a term and was
    // judged relevant or partial: lexical coincidence is not an answer.
    let code_answers = evidence.items.iter().any(|item| {
        coverage_of(item, &code_terms) > 0
            && matches!(judge_label(item), Some("relevant" | "partial"))
    });
    let maximally_on_topic = evidence
        .docs
        .first()
        .is_some_and(|doc| qualifies(doc, &doc_terms));
    if code_answers && !maximally_on_topic {
        evidence.docs.clear();
        return;
    }
    evidence
        .answer_keys
        .extend(evidence.docs.iter().map(DocSection::citation));
}

/// Keep-all for rescue arrivals: a second round may only add, never
/// remove. Judge verdicts on arrivals are telemetry for shadow audit,
/// not a serving filter — an arrival the judge dismisses still serves
/// (the first pass stands, the arrival contributes nothing new but is
/// not withheld). Returns whether arrivals existed, for rescue
/// accounting; never drops rows or citations.
/// Make the rule reachable from integration tests.
pub fn drop_unusable_arrivals(evidence: &mut Evidence, first_pass: &[u32]) -> bool {
    let arrivals: Vec<u32> = evidence
        .items
        .iter()
        .map(|item| item.symbol_id)
        .filter(|id| !first_pass.contains(id))
        .collect();
    if arrivals.is_empty() {
        return false;
    }
    // Shadow-only verdict note: arrivals dismissed by the judge stay
    // served; the miss is named so audit can see the proposal quality.
    let judged = evidence.items.iter().any(|item| {
        matches!(
            judge_label(item),
            Some("relevant" | "partial" | "irrelevant")
        )
    });
    if judged {
        let usable_arrival = evidence.items.iter().any(|item| {
            arrivals.contains(&item.symbol_id)
                && matches!(judge_label(item), Some("relevant" | "partial"))
        });
        if !usable_arrival {
            evidence.gaps.push(Gap {
                kind: "rescue-unusable".to_string(),
                detail: format!(
                    "{} rescue arrival(s) judged unusable; served keep-all for audit",
                    arrivals.len()
                ),
            });
        }
    }
    // Keep-all: report that arrivals existed without removing them.
    true
}

/// Drop duplicate rows by symbol identity, keeping the first occurrence
/// (original pool order wins over second-round repeats) with citations.
/// Rows and citations travel in lockstep everywhere; a mismatch is a bug.
fn dedup_rows(evidence: &mut Evidence) {
    debug_assert_eq!(evidence.items.len(), evidence.citations.len());
    let mut seen = std::collections::HashSet::new();
    let mut items = Vec::with_capacity(evidence.items.len());
    let mut citations = Vec::with_capacity(evidence.citations.len());
    for (item, citation) in evidence.items.drain(..).zip(evidence.citations.drain(..)) {
        if seen.insert(row_identity_key(&item)) {
            items.push(item);
            citations.push(citation);
        }
    }
    evidence.items = items;
    evidence.citations = citations;
}

/// Stable content identity of one row: file, symbol, kind, declaration
/// start line, signature, and doc. Same fields mean the same code whatever
/// mutable index id carried it; distinct overloads at different declaration
/// lines keep distinct identities. This is the single identity projection
/// used by tie ordering, duplicate collapse, fusion, and name supplements.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RowIdentity {
    pub file: String,
    pub symbol: String,
    pub kind: String,
    pub start_line: u32,
    pub signature: String,
    pub doc: String,
}

/// Build the shared content identity for one row.
#[must_use]
pub fn row_identity_key(item: &EvidenceItem) -> RowIdentity {
    RowIdentity {
        file: item.file.clone(),
        symbol: item.symbol.clone(),
        kind: item.kind.clone(),
        start_line: item.start_line,
        signature: item.signature.clone(),
        doc: item.doc.clone(),
    }
}

/// Collapse rows that are the same code under different index ids.
///
/// A stale index keeps the pre-edit row beside the post-edit one, so the
/// pool sees two ids for one definition: the judge scores it twice, and
/// resolution reads it as ambiguity. Folding them here keeps the first
/// occurrence (pool order), unions edges, and lets staleness win. Returns
/// the surviving rows with their citations in lockstep plus how many rows
/// folded away, which the caller reports instead of dropping silently.
pub fn collapse_rows(
    rows: Vec<(EvidenceItem, Citation)>,
) -> (Vec<(EvidenceItem, Citation)>, usize) {
    let mut out: Vec<(EvidenceItem, Citation)> = Vec::with_capacity(rows.len());
    let mut merged = 0usize;
    for (item, citation) in rows {
        let key = row_identity_key(&item);
        match out.iter().position(|kept| row_identity_key(&kept.0) == key) {
            Some(index) => {
                merged += 1;
                // Same content identity under a second index id: choose the
                // canonical survivor deterministically (lowest symbol id) so
                // pool insertion order cannot flip which citation survives,
                // then union edges and let staleness win.
                let old = out[index].clone();
                let (mut survivor, survivor_citation, other) =
                    if item.symbol_id < old.0.symbol_id {
                        (item, citation, old.0)
                    } else {
                        (old.0, old.1, item)
                    };
                let mut callers = survivor.callers.clone();
                callers.extend(other.callers.iter().cloned());
                callers.sort();
                callers.dedup();
                survivor.callers = callers;
                let mut callees = survivor.callees.clone();
                callees.extend(other.callees.iter().cloned());
                callees.sort();
                callees.dedup();
                survivor.callees = callees;
                if other.freshness == Freshness::Stale {
                    survivor.freshness = Freshness::Stale;
                }
                out[index] = (survivor, survivor_citation);
            }
            None => out.push((item, citation)),
        }
    }
    (out, merged)
}

/// Collapse same-code rows in place; rows and citations stay in lockstep.
/// Returns how many rows folded into a survivor.
fn collapse_evidence(evidence: &mut Evidence) -> usize {
    debug_assert_eq!(evidence.items.len(), evidence.citations.len());
    let rows: Vec<(EvidenceItem, Citation)> = evidence
        .items
        .drain(..)
        .zip(evidence.citations.drain(..))
        .collect();
    let (kept, merged) = collapse_rows(rows);
    for (item, citation) in kept {
        evidence.items.push(item);
        evidence.citations.push(citation);
    }
    merged
}

/// One-hop Defines/Calls neighbors of seed rows, plus incoming
/// Implements (implementers) and Uses (users) edges. Fixed kind order
/// keeps expansion deterministic; the pool stays bounded and every
/// arrival is labelled, never silently merged.
fn expand_graph(
    facade: &IndexFacade,
    config: &Settings,
    seeds: &[EvidenceItem],
    seen: &mut std::collections::HashSet<u32>,
    excerpt_cap: usize,
    rows: &mut Vec<(EvidenceItem, Citation)>,
) -> Vec<u32> {
    use crate::relationship::RelationKind;
    let mut added = Vec::new();
    for seed in seeds.iter().take(EXPLAIN_GRAPH_SEEDS) {
        let Some(id) = crate::SymbolId::new(seed.symbol_id) else {
            continue;
        };
        let deps = facade.get_dependencies(id);
        let dents = facade.get_dependents(id);
        let lanes = [
            (
                true,
                dents
                    .get(&RelationKind::Implements)
                    .cloned()
                    .unwrap_or_default(),
            ),
            (
                false,
                dents.get(&RelationKind::Uses).cloned().unwrap_or_default(),
            ),
            (
                false,
                deps.get(&RelationKind::Defines)
                    .cloned()
                    .unwrap_or_default(),
            ),
            (
                false,
                deps.get(&RelationKind::Calls)
                    .cloned()
                    .unwrap_or_default(),
            ),
        ];
        for (is_implements, mut neighbors) in lanes {
            neighbors.sort_by_key(|symbol| symbol.id.value());
            for symbol in neighbors {
                if added.len() >= EXPLAIN_GRAPH_ROWS {
                    break;
                }
                if !seen.insert(symbol.id.value()) {
                    continue;
                }
                let (mut item, citation) =
                    item_from_symbol(config, &symbol, Vec::new(), Vec::new(), excerpt_cap);
                item.implements_arrival = is_implements;
                rows.push((item, citation));
                added.push(symbol.id.value());
            }
        }
    }
    added
}

/// File-shaped queries list the file's indexed members in file order.
/// Listing needs no judge; order stays the index's file order.
fn collect_file(
    facade: &IndexFacade,
    config: &Settings,
    path: &str,
    limit: usize,
    excerpt_cap: usize,
    evidence: &mut Evidence,
) {
    let Some(file_id) = facade.get_file_id_for_path(path) else {
        evidence.gaps.push(Gap {
            kind: "no-definition".to_string(),
            detail: format!("'{path}' is not an indexed file"),
        });
        return;
    };
    let mut members = facade.get_symbols_by_file(file_id);
    members.sort_by_key(|symbol| symbol.range.start_line);
    // A file's API is its definitions; fields, parameters, and locals
    // describe those definitions. Listing in file order alone fills the
    // budget with the first struct's members and hides every function
    // below them, so definitions lead and the rest follow in file order.
    members.sort_by_key(|symbol| u8::from(!is_definition_kind(&format!("{:?}", symbol.kind))));
    let total = members.len();
    for symbol in members.into_iter().take(limit.max(1)) {
        let (item, citation) =
            item_from_symbol(config, &symbol, Vec::new(), Vec::new(), excerpt_cap);
        evidence.citations.push(citation);
        evidence.items.push(item);
    }
    if evidence.items.is_empty() {
        evidence.gaps.push(Gap {
            kind: "no-definition".to_string(),
            detail: format!("'{path}' has no indexed symbols"),
        });
        return;
    }
    evidence.answer_keys = evidence
        .items
        .iter()
        .map(|item| item.symbol.clone())
        .collect();
    evidence.auth = FILE_SCOPE_AUTH.to_string();
    evidence.scope = "file".to_string();
    if total > evidence.items.len() {
        evidence.gaps.push(Gap {
            kind: crate::query::GAP_TRUNCATED.to_string(),
            detail: format!(
                "showing {} of {total} symbols in {path}; re-run with --limit {total} for the rest",
                evidence.items.len()
            ),
        });
    }
}

/// Supplement tiebreak weight: type-defining kinds outrank the rest;
/// parameters, fields, and variables sink. Reuses the existing kind
/// vocabulary; ordered after coverage and file-penalty, before length.
/// Make the rank reachable from integration tests.
pub fn supplement_kind_rank(kind: &str) -> u8 {
    match kind {
        "Struct" | "Enum" | "Trait" | "Function" => 0,
        "Parameter" | "Field" | "Variable" => 2,
        _ => 1,
    }
}

/// Bounded descriptive-subject probe: one candidate lookup, exact identity.
/// Returns the symbol id when a single gated hit covers the descriptive
/// terms; ambiguous (two ids sharing a display name), missing, or unresolved
/// subjects return `None` with no graph walk. Existing caps only.
#[must_use]
pub fn probe_subject_target(
    facade: &IndexFacade,
    terms: &[String],
    depth: usize,
) -> Option<u32> {
    if terms.is_empty() {
        return None;
    }
    let query = terms.join(" ");
    let rows = facade
        .search_gated(&query, depth.clamp(1, 10), None, None, None)
        .ok()?;
    let hits: Vec<&crate::storage::tantivy::SearchResult> = rows
        .kept
        .iter()
        .chain(rows.demoted.iter())
        .chain(rows.unjudged.iter())
        .collect();
    if hits.is_empty() {
        return None;
    }
    // Exact identity only: a hit must cover every term in its name; two ids
    // sharing a display name never resolve to a convenient pick.
    let mut candidates = Vec::new();
    for hit in hits {
        let lower = hit.name.to_lowercase();
        if terms.iter().all(|term| lower.contains(&term.to_lowercase())) {
            candidates.push(hit.symbol_id.value());
        }
    }
    candidates.sort_unstable();
    candidates.dedup();
    if candidates.len() == 1 {
        return Some(candidates[0]);
    }
    None
}

/// Bounded descriptive-caller probe: resolve a whole behavioral subject to
/// one callee, then prove an incoming Calls edge with a live call site.
/// A term may be covered by the candidate's own name or by the name of a
/// caller whose call line is verified against current bytes. Exactly one
/// qualified candidate wins; ambiguity, a missing caller, or an unverified
/// call site returns `None` and no graph walk.
#[must_use]
pub fn probe_caller_target(
    facade: &IndexFacade,
    config: &Settings,
    terms: &[String],
    depth: usize,
) -> Option<u32> {
    if terms.is_empty() {
        return None;
    }
    let query = terms.join(" ");
    let rows = facade
        .search_gated(&query, depth.clamp(5, 20), None, None, None)
        .ok()?;
    let mut ids: Vec<u32> = rows
        .kept
        .iter()
        .chain(rows.demoted.iter())
        .chain(rows.unjudged.iter())
        .map(|hit| hit.symbol_id.value())
        .collect();
    ids.sort_unstable();
    ids.dedup();
    let root = config.workspace_root.as_deref();
    let mut qualified = Vec::new();
    for id in ids.into_iter().take(24) {
        let Some(symbol) = facade.get_symbol(crate::SymbolId(id)) else {
            continue;
        };
        let kind = format!("{:?}", symbol.kind);
        if !matches!(kind.as_str(), "Function" | "Method") {
            continue;
        }
        let name = symbol.name.to_string();
        let file = symbol.file_path.to_string();
        if path_penalty(&file, &name) > 0 {
            continue;
        }
        // Source-verified incoming calls only: the call line must still
        // read as `callee(` in the live file.
        let sites = call_sites(
            facade,
            root,
            symbol.id,
            &name,
            EXPLAIN_USAGE_SITES,
            EXPLAIN_USAGE_CHARS,
        );
        let verified_callers: Vec<String> = sites
            .into_iter()
            .filter(|site| !site.text.trim().is_empty())
            .map(|site| site.symbol)
            .collect();
        if verified_callers.is_empty() {
            continue;
        }
        let covers = |term: &str, candidate: &str| -> bool {
            use std::collections::HashSet;
            let mut query_forms: Vec<String> = vec![term.to_lowercase()];
            for stem in crate::query::stem_variants(term) {
                if stem.len() >= 3 && !query_forms.contains(&stem) {
                    query_forms.push(stem);
                }
            }
            let mut candidate_forms: HashSet<String> = HashSet::new();
            for token in crate::query::tokens_with_camel_subtokens(candidate) {
                candidate_forms.insert(token.clone());
                for stem in crate::query::stem_variants(&token) {
                    candidate_forms.insert(stem);
                }
            }
            query_forms
                .iter()
                .any(|form| candidate_forms.contains(form))
        };
        let covered = terms.iter().all(|term| {
            covers(term, &name) || verified_callers.iter().any(|caller| covers(term, caller))
        });
        if covered {
            qualified.push(id);
        }
    }
    debug_emit(
        config.recall.debug_flow,
        "evidence.caller_probe",
        &query,
        &[
            ("qualified", qualified.len().to_string()),
            (
                "ids",
                qualified
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            ),
        ],
    );
    if qualified.len() == 1 {
        qualified.first().copied()
    } else {
        None
    }
}

fn shadow_recovery_probe(
    facade: &IndexFacade,
    config: &Settings,
    query: &str,
    evidence: &Evidence,
    first_pass: &[u32],
) {
    if !config.recall.debug_flow {
        return;
    }
    use crate::query::{Operation, Subject, interpret_structure};
    let structured = interpret_structure(query);
    let doubt = is_thin(evidence);
    let terms: Vec<String> = match structured.subject {
        Subject::Descriptive(terms) => terms,
        Subject::Exact(name) => vec![name],
        Subject::Unresolved => Vec::new(),
    };
    // Independent witness: the first pass already names the subject.
    let witnessed = if terms.is_empty() {
        false
    } else {
        evidence.items.iter().any(|item| {
            let lower = item.symbol.to_lowercase();
            terms.iter().all(|term| lower.contains(&term.to_lowercase()))
        })
    };
    let eligible = doubt && !terms.is_empty() && !witnessed;
    // One bounded operation, existing fresh rows only, no graph walk.
    let mut opportunity: Option<u32> = None;
    if eligible && !matches!(structured.operation, Operation::Unknown) {
        if let Some(id) = probe_subject_target(facade, &terms, 5) {
            if !first_pass.contains(&id)
                && !evidence.items.iter().any(|item| item.symbol_id == id)
            {
                opportunity = Some(id);
            }
        }
    }
    debug_emit(
        true,
        "evidence.recovery_shadow",
        query,
        &[
            ("eligible", eligible.to_string()),
            ("doubt_thin", doubt.to_string()),
            ("witnessed", witnessed.to_string()),
            (
                "operation",
                format!("{:?}", structured.operation),
            ),
            ("opportunity", opportunity.map(|id| id.to_string()).unwrap_or_default()),
        ],
    );
}

/// Name-component matches the BM25 order buries: one indexed probe over
/// the subject terms, kept only when a row's name contains a term.
/// Ranked by query-term coverage first — interpreted follow-up terms may
/// add rows but never outrank a match on the question's own words — then
/// case-sensitive hit, shorter (more specific) names, then id.
/// Deterministic, no model, no second taxonomy.
/// Make the supplement helper reachable from integration tests.
pub fn supplement_names(
    facade: &IndexFacade,
    config: &Settings,
    query: &str,
    extra: &[String],
    seen: &mut std::collections::HashSet<u32>,
    excerpt_cap: usize,
    rows: &mut Vec<(EvidenceItem, Citation)>,
) -> Vec<u32> {
    // The question's own atoms first, then the grounded follow-up terms.
    // Each group keeps its own budget, so an interpreted term can never
    // crowd a question term out of the probe.
    // Query text is used as-is; no preamble focus transform.
    let mut query_terms: Vec<String> = Vec::new();
    for term in significant_terms(query) {
        if term.len() >= 2 && !query_terms.contains(&term) {
            query_terms.push(term);
        }
    }
    query_terms.truncate(EXPLAIN_NAME_TERMS);
    let mut extra_terms: Vec<String> = Vec::new();
    for term in extra {
        if term.len() >= 2 && !query_terms.contains(term) && !extra_terms.contains(term) {
            extra_terms.push(term.clone());
        }
    }
    extra_terms.truncate(EXPLAIN_NAME_TERMS);
    if query_terms.is_empty() && extra_terms.is_empty() {
        return Vec::new();
    }
    // Each term is satisfied by itself or by a stem of itself, so
    // "reranking" reaches `rerank`. Variants never add coverage: one term
    // still counts once.
    let variants_of = |terms: &[String]| -> Vec<Vec<String>> {
        terms
            .iter()
            .map(|term| {
                let mut all = vec![term.clone()];
                all.extend(
                    crate::query::stem_variants(term)
                        .into_iter()
                        .filter(|stem| stem.len() >= 3),
                );
                all
            })
            .collect()
    };
    let query_variants = variants_of(&query_terms);
    let extra_variants = variants_of(&extra_terms);
    let matched_in = |variants: &[Vec<String>], lower_name: &str| -> usize {
        variants
            .iter()
            .filter(|forms| forms.iter().any(|form| lower_name.contains(form.as_str())))
            .count()
    };
    let query_cov = |lower_name: &str| matched_in(&query_variants, lower_name);
    let extra_cov = |lower_name: &str| matched_in(&extra_variants, lower_name);
    // Original-case tokens earn the case-sensitive preference below.
    let cased = case_tokens(query);
    // Deep probe: component matches sink hundreds deep under dilution,
    // so the pool needs the full matching set, not the serving top-N.
    // Reads are indexed and local; only four rows ever serve. A stem
    // probe follows when any term has one: BM25 matches words, not roots.
    let mut hits = Vec::new();
    for (terms, variants) in [
        (&query_terms, &query_variants),
        (&extra_terms, &extra_variants),
    ] {
        if terms.is_empty() {
            continue;
        }
        hits.extend(
            facade
                .search(&terms.join(" "), 1000, None, None, None)
                .unwrap_or_default(),
        );
        let stems: Vec<&String> = variants
            .iter()
            .filter_map(|forms| forms.get(1))
            .filter(|stem| !terms.contains(stem))
            .collect();
        if !stems.is_empty() {
            let probe: Vec<&str> = stems.iter().map(|stem| stem.as_str()).collect();
            hits.extend(
                facade
                    .search(&probe.join(" "), 1000, None, None, None)
                    .unwrap_or_default(),
            );
        }
    }
    // Merge BM25 candidates with a deterministic name scan. BM25 buries
    // component matches (RustParser beyond top 383 for "rust parser
    // work"); the scan guarantees coverage-2+ rows. Merged, ranked,
    // capped — strictly additive, keep-all.
    #[derive(Clone)]
    struct Candidate {
        id: u32,
        name: String,
        file: String,
        query_cov: usize,
        cov: usize,
        case_hit: bool,
        kind: String,
        identity: RowIdentity,
    }
    let mut pool: Vec<Candidate> = Vec::new();
    for hit in hits.iter() {
        let lower = hit.name.to_lowercase();
        let cov = query_cov(&lower) + extra_cov(&lower);
        if cov == 0 {
            continue;
        }
        if seen.contains(&hit.symbol_id.value()) {
            continue;
        }
        let case_hit = cased.iter().any(|term| hit.name.contains(term.as_str()));
        let kind = format!("{:?}", hit.kind);
        let identity = RowIdentity {
            file: hit.file_path.clone(),
            symbol: hit.name.clone(),
            kind: kind.clone(),
            start_line: hit.line.saturating_sub(1),
            signature: truncate_excerpt(
                hit.signature.as_deref().unwrap_or("").trim(),
                EXPLAIN_ITEM_CHARS,
            ),
            doc: truncate_excerpt(
                hit.doc_comment.as_deref().unwrap_or("").trim(),
                EXPLAIN_ITEM_CHARS,
            ),
        };
        pool.push(Candidate {
            id: hit.symbol_id.value(),
            name: hit.name.clone(),
            file: hit.file_path.clone(),
            query_cov: query_cov(&lower),
            cov,
            case_hit,
            kind,
            identity,
        });
    }
    let _ = facade.for_each_symbol(
        |symbol: crate::Symbol| -> Result<(), crate::storage::StorageError> {
            let id = symbol.id.value();
            if seen.contains(&id) {
                return Ok(());
            }
            if pool.iter().any(|c| c.id == id) {
                return Ok(());
            }
            let name = symbol.name.to_string();
            let lower = name.to_lowercase();
            let cov = query_cov(&lower) + extra_cov(&lower);
            if cov >= 2 {
                let case_hit = cased.iter().any(|term| name.contains(term.as_str()));
                let kind = format!("{:?}", symbol.kind);
                let file = symbol.file_path.to_string();
                let identity = RowIdentity {
                    file: file.clone(),
                    symbol: name.clone(),
                    kind: kind.clone(),
                    start_line: symbol.range.start_line,
                    signature: truncate_excerpt(
                        symbol.signature.as_deref().unwrap_or("").trim(),
                        EXPLAIN_ITEM_CHARS,
                    ),
                    doc: truncate_excerpt(
                        symbol.doc_comment.as_deref().unwrap_or("").trim(),
                        EXPLAIN_ITEM_CHARS,
                    ),
                };
                pool.push(Candidate {
                    id,
                    name,
                    file,
                    query_cov: query_cov(&lower),
                    cov,
                    case_hit,
                    kind,
                    identity,
                });
            }
            Ok(())
        },
    );
    pool.sort_by(|a, b| {
        b.query_cov
            .cmp(&a.query_cov)
            .then_with(|| b.cov.cmp(&a.cov))
            .then_with(|| path_penalty(&a.file, &a.name).cmp(&path_penalty(&b.file, &b.name)))
            .then_with(|| (b.case_hit as u8).cmp(&(a.case_hit as u8)))
            .then_with(|| supplement_kind_rank(&a.kind).cmp(&supplement_kind_rank(&b.kind)))
            .then_with(|| a.name.len().cmp(&b.name.len()))
            .then_with(|| a.identity.cmp(&b.identity))
            .then_with(|| a.id.cmp(&b.id))
    });
    let mut added = Vec::new();
    for cand in pool.into_iter().take(EXPLAIN_NAME_ROWS) {
        if !seen.insert(cand.id) {
            continue;
        }
        let Some(sym_id) = crate::SymbolId::new(cand.id) else {
            continue;
        };
        let Some(symbol) = facade.get_symbol(sym_id) else {
            continue;
        };
        let (item, citation) =
            item_from_symbol(config, &symbol, Vec::new(), Vec::new(), excerpt_cap);
        rows.push((item, citation));
        added.push(cand.id);
    }
    added
}
fn collect_resolved(
    facade: &IndexFacade,
    config: &Settings,
    query: &str,
    intent: Intent,
    limit: usize,
    excerpt_cap: usize,
    evidence: &mut Evidence,
) {
    use crate::mcp::service::{SymbolResolution, resolve_symbol_or_id};
    let trimmed = query.trim();
    if let Some(rest) = trimmed.strip_prefix("symbol_id:") {
        match rest.trim().parse::<u32>() {
            Ok(id) => {
                match resolve_symbol_or_id(
                    facade,
                    &crate::mcp::service::SymbolTarget {
                        name: None,
                        symbol_id: Some(crate::mcp::service::LenientId(id)),
                    },
                    None,
                ) {
                    SymbolResolution::Resolved { symbol, .. } => {
                        collect_single(
                            facade,
                            config,
                            intent,
                            limit,
                            excerpt_cap,
                            evidence,
                            &symbol,
                        );
                    }
                    _ => evidence.gaps.push(Gap {
                        kind: "no-definition".to_string(),
                        detail: format!("symbol_id:{} resolves to no symbol", rest.trim()),
                    }),
                }
                return;
            }
            Err(_) => {
                evidence.gaps.push(Gap {
                    kind: "no-definition".to_string(),
                    detail: format!("{rest} is not a numeric symbol id"),
                });
                return;
            }
        }
    }
    // File-shaped queries list the file's indexed members in file order;
    // a path outside the index is a named gap, never a recall query.
    if is_path_query(query) {
        collect_file(facade, config, query.trim(), limit, excerpt_cap, evidence);
        return;
    }
    // Proved location route: a Locate operation with a descriptive subject
    // resolves the whole subject or it does not steer at all. The legacy
    // first-token steer (`file` for `file watcher`) plus one-of-two subject
    // check misroutes to an ambiguity list of the wrong noun; this path
    // probes the full subject with exact identity and otherwise falls back
    // to recall with named doubt, never a convenient same-named target.
    {
        use crate::query::{Operation, Subject, interpret_structure};
        let structured = interpret_structure(query);
        if structured.operation == Operation::Locate {
            if let Subject::Descriptive(terms) = structured.subject {
                if let Some(id) = probe_subject_target(facade, &terms, limit) {
                    if let Some(symbol) = facade.get_symbol(crate::SymbolId(id)) {
                        // Exact identity only: the probed id must still resolve.
                        collect_single(
                            facade,
                            config,
                            intent,
                            limit,
                            excerpt_cap,
                            evidence,
                            &symbol,
                        );
                        for item in evidence.items.iter_mut() {
                            item.fused_standing = u16::MAX;
                        }
                        return;
                    }
                }
                // No convenient first-token target: record the miss and run
                // recall below instead of an ambiguity list for one noun.
                evidence.gaps.push(Gap {
                    kind: "descriptive-subject-unresolved".to_string(),
                    detail: format!(
                        "locate subject '{}' has no single exact target; serving recall instead of first-token steer",
                        terms.join(" ")
                    ),
                });
                collect_recall(facade, query, limit, excerpt_cap, config, evidence);
                return;
            }
        }
        // Descriptive caller route: `which call sites use the output budget
        // helper?` names a target by behaviour, not by one token. Resolve
        // the whole subject to one callee and prove an incoming Calls edge
        // with a live call site before expanding; ambiguity or a miss serves
        // bounded recall with named doubt, never a same-named pick.
        if structured.operation == Operation::ListCallers {
            if let Subject::Descriptive(terms) = structured.subject {
                if let Some(id) = probe_caller_target(facade, config, &terms, limit) {
                    if let Some(symbol) = facade.get_symbol(crate::SymbolId(id)) {
                        collect_single(
                            facade,
                            config,
                            intent,
                            limit,
                            excerpt_cap,
                            evidence,
                            &symbol,
                        );
                        for item in evidence.items.iter_mut() {
                            item.fused_standing = u16::MAX;
                        }
                        return;
                    }
                }
                evidence.gaps.push(Gap {
                    kind: "descriptive-caller-unresolved".to_string(),
                    detail: format!(
                        "caller subject '{}' has no single source-verified callee; serving recall instead of a same-named pick",
                        terms.join(" ")
                    ),
                });
                collect_recall(facade, query, limit, excerpt_cap, config, evidence);
                return;
            }
        }
    }
    // Steering lowercases; the original-case token keeps its case, so
    // retrying it recovers `IndexFacade`-style names the steer misses.
    let mut attempts = Vec::new();
    if let Some(target) = steering_target(query) {
        if let Some(original) = original_case_token(query, &target) {
            if original != target {
                attempts.push(original);
            }
        }
        attempts.push(target);
    }
    if let Some(token) = single_identifier(query) {
        if !attempts.contains(&token) {
            attempts.push(token);
        }
    }
    let mut missed: Option<String> = None;
    // A steered token that merely mentions an ambiguous name is not the
    // question's subject: the candidate list would answer a question nobody
    // asked, so note the ambiguity and keep trying exactly as a miss does.
    let subject = steer_is_subject(query);
    for name in attempts {
        match resolve_symbol_or_id(
            facade,
            &crate::mcp::service::SymbolTarget {
                name: Some(name.clone()),
                symbol_id: None,
            },
            None,
        ) {
            SymbolResolution::Resolved { symbol, .. } => {
                collect_single(
                    facade,
                    config,
                    intent,
                    limit,
                    excerpt_cap,
                    evidence,
                    &symbol,
                );
                return;
            }
            SymbolResolution::Ambiguous {
                name: ambiguous_name,
                candidates,
            } => {
                if subject {
                    collect_ambiguous(
                        facade,
                        intent,
                        limit,
                        excerpt_cap,
                        config,
                        evidence,
                        candidates,
                    );
                    return;
                }
                evidence
                    .gaps
                    .push(ambiguity_gap(&ambiguous_name, &candidates));
            }
            SymbolResolution::NotFoundByName(missing) => missed = Some(missing),
            _ => {}
        }
    }
    if let Some(missing) = missed {
        evidence.gaps.push(Gap {
            kind: "no-definition".to_string(),
            detail: format!("'{missing}' matches no indexed symbol"),
        });
    }
    collect_recall(facade, query, limit, excerpt_cap, config, evidence);
}

/// One resolved symbol plus its edge names; caller-seeking appends callers.
fn collect_single(
    facade: &IndexFacade,
    config: &Settings,
    intent: Intent,
    limit: usize,
    excerpt_cap: usize,
    evidence: &mut Evidence,
    symbol: &crate::Symbol,
) {
    let id = symbol.id;
    let callers = edge_names(facade.get_calling_functions(id));
    let callees = edge_names(facade.get_called_functions(id));
    let (item, citation) = item_from_symbol(config, symbol, callers, callees, excerpt_cap);
    evidence.citations.push(citation);
    evidence.items.push(item);
    evidence.scope = "single-symbol".to_string();
    if intent == Intent::CallerSeeking {
        // Callers are the answer; the target rides first for context.
        for caller in facade.get_calling_functions(id) {
            if evidence.items.len() >= limit.max(1) {
                break;
            }
            if caller.id == symbol.id {
                continue;
            }
            let (item, citation) =
                item_from_symbol(config, &caller, Vec::new(), Vec::new(), excerpt_cap);
            evidence.citations.push(citation);
            evidence.items.push(item);
        }
    }
    evidence.answer_keys = vec![symbol.name.to_string()];
}

/// Ambiguity lists instead of guessing; prose would pick a winner.
/// Caller-seeking ambiguity carries each candidate's callers: the
/// question was "who calls", so every candidate answers it for itself.
/// Candidates that are the same code under two index ids collapse first:
/// a stale index makes one definition look like two, and a fake ambiguity
/// would cost the answer its prose and its snippet.
fn collect_ambiguous(
    facade: &IndexFacade,
    intent: Intent,
    limit: usize,
    excerpt_cap: usize,
    config: &Settings,
    evidence: &mut Evidence,
    ambiguous: Vec<crate::Symbol>,
) {
    let mut candidates = ambiguous;
    candidates.sort_by_key(|s| s.id.value());
    candidates.truncate(limit.max(1));
    let mut rows = Vec::with_capacity(candidates.len());
    for candidate in &candidates {
        let callers = if intent == Intent::CallerSeeking {
            edge_names(facade.get_calling_functions(candidate.id))
        } else {
            Vec::new()
        };
        rows.push(item_from_symbol(
            config,
            candidate,
            callers,
            Vec::new(),
            excerpt_cap,
        ));
    }
    let (rows, merged) = collapse_rows(rows);
    if merged > 0 {
        evidence.gaps.push(Gap {
            kind: "duplicate-rows".to_string(),
            detail: format!(
                "{merged} candidate(s) were the same definition under a second index id"
            ),
        });
    }
    for (item, citation) in rows {
        evidence.citations.push(citation);
        evidence.items.push(item);
    }
    let names: Vec<String> = evidence
        .items
        .iter()
        .map(|item| item.symbol.clone())
        .collect();
    if evidence.items.len() == 1 {
        // One definition after folding: this is a resolution, not a list.
        evidence.answer_keys = names;
        evidence.scope = "single-symbol".to_string();
        return;
    }
    if let Some(first) = names.first() {
        evidence.gaps.push(ambiguity_gap(first, &candidates));
    }
    evidence.list_only = true;
    evidence.answer_keys = names;
    evidence.scope = "multi-symbol".to_string();
}

/// Map a lowercased steering target back to the query's original case.
/// Tokens split on non-identifier chars; first case-insensitive hit wins.
fn original_case_token(query: &str, target: &str) -> Option<String> {
    query
        .split(|c: char| !(c.is_alphanumeric() || c == '_' || c == ':' || c == '.'))
        .find(|piece| !piece.is_empty() && piece.eq_ignore_ascii_case(target))
        .map(str::to_string)
}

/// Lone tokens name a symbol even when no signal word probed.
fn single_identifier(query: &str) -> Option<String> {
    let q = query.trim();
    if !q.contains(char::is_whitespace)
        && q.chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == ':' || c == '.')
        && q.chars().any(|c| c.is_alphanumeric())
    {
        return Some(q.to_string());
    }
    None
}

/// Fuse lexical + semantic pools with the frozen kernel, deduped by
/// identity with per-row leg tags. Deep vector ids with lexical
/// backing leave via the existing rank floor; lone deep ids stay —
/// the floor removes redundancy, never coverage. No new constants,
/// no new config keys.
/// Make the fuse helper reachable from integration tests.
pub fn fuse_pools(
    lexical_pooled: Vec<(EvidenceItem, Citation)>,
    semantic_pooled: Vec<(EvidenceItem, Citation)>,
) -> Vec<(EvidenceItem, Citation)> {
    type Row = (EvidenceItem, Citation);
    let lexical_ids: Vec<String> = lexical_pooled
        .iter()
        .map(|(item, _)| item.symbol_id.to_string())
        .collect();
    let semantic_ids: Vec<String> = semantic_pooled
        .iter()
        .map(|(item, _)| item.symbol_id.to_string())
        .collect();
    let lexical_set: std::collections::HashSet<String> = lexical_ids.iter().cloned().collect();
    let semantic_set: std::collections::HashSet<String> = semantic_ids.iter().cloned().collect();
    // Relative admission first: the rank floor drops deep vector votes
    // that already matched lexically. The absolute cosine cutoff stays
    // a backstop downstream; margins travel, cutoffs do not. Only
    // eligible postings reach the kernel, at their original rank basis:
    // the floor suppresses the vector posting alone, never the lexical
    // payload, and lone deep ids stay (redundancy leaves, coverage stays).
    let dropped: std::collections::HashSet<String> =
        apply_rank_floor(&semantic_ids, &lexical_set, DEFAULT_VECTOR_RANK_FLOOR)
            .into_iter()
            .collect();
    // Eligible inputs only: dropped vector postings never enter the
    // kernel, so a removed vote cannot steal rank mass from the
    // survivors. Lexical postings always enter: the floor removes the
    // redundant vector vote, never the lexical payload that earned it.
    let eligible_lexical: Vec<String> = lexical_ids.clone();
    let eligible_semantic: Vec<String> = semantic_ids
        .iter()
        .filter(|id| !dropped.contains(id.as_str()))
        .cloned()
        .collect();
    let mut by_id: std::collections::HashMap<u32, Row> = std::collections::HashMap::new();
    for (item, citation) in lexical_pooled {
        by_id.insert(item.symbol_id, (item, citation));
    }
    for (item, citation) in semantic_pooled {
        by_id.entry(item.symbol_id).or_insert((item, citation));
    }
    let identities: std::collections::HashMap<u32, RowIdentity> = by_id
        .iter()
        .map(|(id, (item, _))| (*id, row_identity_key(item)))
        .collect();
    let identity_for = |id_text: &str| -> RowIdentity {
        id_text
            .parse::<u32>()
            .ok()
            .and_then(|id| identities.get(&id).cloned())
            .unwrap_or(RowIdentity {
                file: String::new(),
                symbol: String::new(),
                kind: String::new(),
                start_line: u32::MAX,
                signature: String::new(),
                doc: id_text.to_string(),
            })
    };
    let mut fused_rows: Vec<Row> = Vec::new();
    for (id_text, _) in
        rrf_fuse_with_tie_key(&[eligible_lexical, eligible_semantic], identity_for)
    {
        let Ok(id) = id_text.parse::<u32>() else {
            continue;
        };
        if let Some((mut item, citation)) = by_id.remove(&id) {
            // A dropped vector vote leaves the lexical payload with its
            // single surviving vote: the row stays, the redundant leg tag
            // goes.
            let mut voted = Vec::new();
            if lexical_set.contains(&id_text) {
                voted.push(Rung::Precise);
            }
            if semantic_set.contains(&id_text) && !dropped.contains(&id_text) {
                voted.push(Rung::Vector);
            }
            item.recall_rungs = voted;
            fused_rows.push((item, citation));
        }
    }
    // Any id the kernel drops (never: every input id scores) and every
    // surviving id still serves — keep-all means a union, never a cut.
    // Leftovers drain in stable id order: HashMap iteration is not a
    // ranking input. Dropped vector-only postings never resurface, but a
    // dropped id with lexical backing still serves its lexical payload
    // with the single surviving vote.
    let mut leftover: Vec<(u32, Row)> = by_id.into_iter().collect();
    leftover.sort_by(|(a_id, a_row), (b_id, b_row)| {
        row_identity_key(&a_row.0)
            .cmp(&row_identity_key(&b_row.0))
            .then_with(|| a_id.cmp(b_id))
    });
    for (id, (mut item, citation)) in leftover {
        let id_text = id.to_string();
        if dropped.contains(&id_text) && !lexical_set.contains(&id_text) {
            continue;
        }
        if item.recall_rungs.is_empty() {
            let mut voted = Vec::new();
            if lexical_set.contains(&id_text) {
                voted.push(Rung::Precise);
            }
            if semantic_set.contains(&id_text) && !dropped.contains(&id_text) {
                voted.push(Rung::Vector);
            }
            item.recall_rungs = voted;
        }
        fused_rows.push((item, citation));
    }
    // Retrieval standing travels with the row, in fused RRF order with
    // leftovers after: the deterministic rank below respects what the
    // legs measured instead of re-sorting purely by structure. Positions
    // fit u16 by construction (pools are depth-capped far below 65k).
    for (position, (item, _)) in fused_rows.iter_mut().enumerate() {
        item.fused_standing = u16::MAX - (position.min(u16::MAX as usize) as u16);
    }
    fused_rows
}

/// Rescue recall: a grounded path term routes through the existing
/// deterministic file-scope arm (`is_path_query` → `collect_file`);
/// anything else takes the standard recall pool. One round, no loops —
/// the caller owns the single-dial budget. The model supplies terms,
/// the rule table chooses the method: never model routing, no new arm.
fn rescue_recall(
    facade: &IndexFacade,
    config: &Settings,
    terms: &[String],
    limit: usize,
    excerpt_cap: usize,
    evidence: &mut Evidence,
) {
    if let Some(path) = terms.iter().find(|term| is_path_query(term)) {
        collect_file(facade, config, path, limit, excerpt_cap, evidence);
    } else {
        collect_recall(
            facade,
            &terms.join(" "),
            limit,
            excerpt_cap,
            config,
            evidence,
        );
    }
}

/// Both legs always run bounded; lexical first-non-empty still serves.
/// The semantic attempt is record-only when lexical fires, so served
/// bytes stay identical with the leg on or off. Timings ride the
/// existing debug event as data, never as asserts.
fn collect_recall(
    facade: &IndexFacade,
    query: &str,
    limit: usize,
    excerpt_cap: usize,
    config: &Settings,
    evidence: &mut Evidence,
) {
    let retrieval = query;
    if retrieval != query {
        debug_emit(
            config.recall.debug_flow,
            "query.focus",
            query,
            &[
                ("focused", retrieval.to_string()),
                ("original_chars", query.chars().count().to_string()),
                ("focused_chars", retrieval.chars().count().to_string()),
            ],
        );
    }
    let depth = config.recall.max_candidates.max(limit).max(1);
    // Rows pool at depth; the shared order-and-trim in `collect` aligns
    // citations and cuts to the serving limit after advisory ordering.
    type Row = (EvidenceItem, Citation);
    let mut serve = |rows: Vec<Row>, rung: &str| {
        evidence.recall_rung = Some(rung.to_string());
        evidence.answer_keys = rows.iter().map(|(item, _)| item.symbol.clone()).collect();
        for (item, citation) in rows {
            evidence.items.push(item);
            evidence.citations.push(citation);
        }
    };
    let lexical_start = std::time::Instant::now();
    let mut lexical_pooled: Vec<Row> = Vec::new();
    let mut lexical_doctrine: Option<(bool, Vec<String>)> = None;
    let mut lexical_err: Option<String> = None;
    match facade.search_gated(retrieval, depth, None, None, None) {
        Ok(rows) => {
            lexical_doctrine = Some((rows.doctrine_abstained, rows.doctrine_reasons.clone()));
            let mut seen = std::collections::HashSet::new();
            for hit in rows
                .kept
                .into_iter()
                .chain(rows.demoted)
                .chain(rows.unjudged)
            {
                if !seen.insert(hit.symbol_id.value()) {
                    continue;
                }
                lexical_pooled.push(item_from_search(config, &hit, excerpt_cap));
            }
        }
        Err(detail) => lexical_err = Some(detail.to_string()),
    }
    // Root probe: the question's inflected words ("reranking") never match
    // the roots code is named in ("rerank"), so the lexical leg misses the
    // very row the question is about. A second gated search over the stems
    // joins the same lexical pool, ranked behind the literal hits. One
    // extra indexed read, no new rung, no new kernel.
    let stems: Vec<String> = significant_terms(retrieval)
        .iter()
        .flat_map(|term| crate::query::stem_variants(term))
        .filter(|stem| stem.len() >= 4)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    if !stems.is_empty() {
        let mut seen: std::collections::HashSet<u32> = lexical_pooled
            .iter()
            .map(|(item, _)| item.symbol_id)
            .collect();
        if let Ok(rows) = facade.search_gated(&stems.join(" "), depth, None, None, None) {
            for hit in rows
                .kept
                .into_iter()
                .chain(rows.demoted)
                .chain(rows.unjudged)
            {
                if !seen.insert(hit.symbol_id.value()) {
                    continue;
                }
                lexical_pooled.push(item_from_search(config, &hit, excerpt_cap));
            }
        }
    }
    let lexical_ms = lexical_start.elapsed().as_millis();
    let lexical_fired = !lexical_pooled.is_empty();
    let semantic_start = std::time::Instant::now();
    let mut semantic_pooled: Vec<Row> = Vec::new();
    let mut semantic_doctrine: Option<(bool, Vec<String>)> = None;
    let mut semantic_err: Option<String> = None;
    // Admission backstop: the picked absolute cosine cutoff (0.6,
    // shipped; re-pinned by the live sweep) filters the vector leg
    // before fusion. Relative admission (margin + rank floor) decides
    // entry first; this only removes what the margin already passed
    // but the cutoff refuses. No new constants, no new config keys.
    match facade.semantic_search_docs_gated(
        retrieval,
        depth,
        Some(config.semantic_search.threshold),
        None,
    ) {
        Ok(rows) => {
            semantic_doctrine = Some((rows.doctrine_abstained, rows.doctrine_reasons.clone()));
            let mut seen = std::collections::HashSet::new();
            for (symbol, _score) in rows
                .kept
                .into_iter()
                .chain(rows.demoted)
                .chain(rows.unjudged)
            {
                if !seen.insert(symbol.id.value()) {
                    continue;
                }
                semantic_pooled.push(item_from_symbol(
                    config,
                    &symbol,
                    Vec::new(),
                    Vec::new(),
                    excerpt_cap,
                ));
            }
        }
        Err(detail) => semantic_err = Some(detail.to_string()),
    }
    let semantic_ms = semantic_start.elapsed().as_millis();
    let semantic_fired = !semantic_pooled.is_empty();
    // Per-leg outcomes, one per attempted leg: empty, capped, faulted,
    // contributed, or skipped — never overwritten, accumulated as gaps.
    // Caps report known counts or an explicit lower bound when the store
    // stops before enumeration (limit reached means unknown remainder).
    if lexical_pooled.len() >= depth {
        evidence.gaps.push(Gap {
            kind: "recall-capped".to_string(),
            detail: format!(
                "lexical pool reached depth {depth}; served lower bound, remainder unknown"
            ),
        });
    }
    if semantic_pooled.len() >= depth {
        evidence.gaps.push(Gap {
            kind: "recall-capped".to_string(),
            detail: format!(
                "vector pool reached depth {depth}; served lower bound, remainder unknown"
            ),
        });
    }
    // Belt and braces: when a semantic index is loaded but the vector leg
    // contributes zero rows to this query, name the narrowing in place so it
    // stays visible even if the gate is relaxed later. Hermetic indexes with
    // no semantic object stay gap-free.
    if !semantic_fired && semantic_err.is_none() && facade.has_semantic_search() {
        evidence.gaps.push(Gap {
            kind: "vector-leg-empty".to_string(),
            detail: "vector rung contributed zero rows; answer serves from the lexical pool"
                .to_string(),
        });
    }
    if !lexical_fired && lexical_err.is_none() {
        evidence.gaps.push(Gap {
            kind: "lexical-leg-empty".to_string(),
            detail:
                "lexical rung contributed zero rows; answer serves from the vector pool or abstains"
                    .to_string(),
        });
    }
    // A vector fault behind a firing lexical leg is still a fault: the
    // fused pool is narrower than requested. Name it degraded rather
    // than swallowing it because lexical covered the answer.
    if lexical_fired && let Some(detail) = semantic_err.clone() {
        evidence.gaps.push(Gap {
            kind: "recall-degraded".to_string(),
            detail: format!("semantic recall unavailable behind lexical pool: {detail}"),
        });
    }
    // First round pins the audit; follow-up rounds append rows but keep
    // the record that shaped the first pool.
    if evidence.recall_audit.is_none() {
        let fired = if lexical_fired {
            Some(Rung::Precise)
        } else if semantic_fired {
            Some(Rung::Vector)
        } else {
            None
        };
        evidence.recall_audit = Some(RecallAudit {
            attempted: vec![Rung::Precise, Rung::Vector],
            fired,
            suppressed: Vec::new(),
        });
    }
    debug_emit(
        config.recall.debug_flow,
        "recall.ladder",
        query,
        &[
            ("lexical_rows", lexical_pooled.len().to_string()),
            ("semantic_rows", semantic_pooled.len().to_string()),
            (
                "served",
                if lexical_fired {
                    "lexical".to_string()
                } else if semantic_fired {
                    "semantic".to_string()
                } else {
                    "none".to_string()
                },
            ),
            ("lexical_ms", lexical_ms.to_string()),
            ("semantic_ms", semantic_ms.to_string()),
        ],
    );
    debug_emit(
        config.recall.debug_flow,
        "evidence.leg_pool",
        query,
        &[
            ("depth", depth.to_string()),
            (
                "lexical",
                lexical_pooled
                    .iter()
                    .take(8)
                    .map(|(item, _)| format!("{} :: {}#{}", item.file, item.symbol, item.symbol_id))
                    .collect::<Vec<_>>()
                    .join(","),
            ),
            (
                "semantic",
                semantic_pooled
                    .iter()
                    .take(8)
                    .map(|(item, _)| format!("{} :: {}#{}", item.file, item.symbol, item.symbol_id))
                    .collect::<Vec<_>>()
                    .join(","),
            ),
            (
                "per_leg",
                format!(
                    "lexical:{} semantic:{}",
                    if lexical_fired {
                        "fired"
                    } else if lexical_err.is_some() {
                        "fault"
                    } else {
                        "empty"
                    },
                    if semantic_fired {
                        "fired"
                    } else if semantic_err.is_some() {
                        "fault"
                    } else {
                        "empty"
                    },
                ),
            ),
        ],
    );
    if let Some(detail) = lexical_err {
        evidence.gaps.push(Gap {
            kind: "recall-degraded".to_string(),
            detail: format!("lexical recall unavailable: {detail}"),
        });
    }
    if lexical_fired {
        // Doctrine accumulates across legs, never overwrites: both legs
        // ran, both verdicts stay visible.
        if let Some((abstained, reasons)) = lexical_doctrine.clone() {
            evidence.doctrine_abstained = evidence.doctrine_abstained || abstained;
            for reason in reasons {
                if !evidence.doctrine_reasons.contains(&reason) {
                    evidence.doctrine_reasons.push(reason);
                }
            }
        }
        if let Some((abstained, reasons)) = semantic_doctrine.clone() {
            evidence.doctrine_abstained = evidence.doctrine_abstained || abstained;
            for reason in reasons {
                if !evidence.doctrine_reasons.contains(&reason) {
                    evidence.doctrine_reasons.push(reason);
                }
            }
        }
        // Fuse: the semantic attempt stops being record-only — every
        // row from either leg joins the pool, RRF-ordered, deduped by
        // identity with per-row leg tags. Rank-floor admission rides
        // inside `fuse_pools`; no second fuse, no new constant.
        let fused = fuse_pools(lexical_pooled, semantic_pooled);
        let rung = if semantic_fired { "fused" } else { "lexical" };
        serve(fused, rung);
        return;
    }
    if let Some((abstained, reasons)) = lexical_doctrine {
        evidence.doctrine_abstained = evidence.doctrine_abstained || abstained;
        for reason in reasons {
            if !evidence.doctrine_reasons.contains(&reason) {
                evidence.doctrine_reasons.push(reason);
            }
        }
    }
    if let Some((abstained, reasons)) = semantic_doctrine {
        evidence.doctrine_abstained = evidence.doctrine_abstained || abstained;
        for reason in reasons {
            if !evidence.doctrine_reasons.contains(&reason) {
                evidence.doctrine_reasons.push(reason);
            }
        }
    }
    if let Some(detail) = semantic_err {
        // Lexical ran dry, so the semantic outcome (even a failure)
        // is serving-relevant and keeps its named gap.
        evidence.gaps.push(Gap {
            kind: "recall-degraded".to_string(),
            detail: format!("semantic recall unavailable: {detail}"),
        });
        return;
    }
    if semantic_fired {
        serve(fuse_pools(Vec::new(), semantic_pooled), "semantic");
    }
}

/// One item from a lexical hit, verified against live bytes.
fn item_from_search(
    config: &Settings,
    hit: &crate::storage::tantivy::SearchResult,
    excerpt_cap: usize,
) -> (EvidenceItem, Citation) {
    let file = hit.file_path.clone();
    let kind = format!("{:?}", hit.kind);
    let root = config.workspace_root.as_deref();
    let live = live_bytes_for(root, &file);
    // Lexical hits carry their 1-indexed definition line; anchor there so
    // a signature surviving elsewhere cannot confirm this row.
    let (citation, gaps, freshness) = cite_row_anchored(
        &file,
        &hit.name,
        hit.symbol_id.value(),
        &kind,
        hit.signature.as_deref(),
        hit.doc_comment.as_deref(),
        live.as_deref(),
        Some(hit.line),
    );
    let excerpt = build_excerpt(
        hit.signature.as_deref(),
        hit.doc_comment.as_deref(),
        &[],
        &format!("{file} :: {}", hit.name),
        excerpt_cap,
    );
    let item = EvidenceItem {
        file,
        symbol: hit.name.clone(),
        symbol_id: hit.symbol_id.value(),
        start_line: hit.line.saturating_sub(1),
        kind,
        signature: truncate_excerpt(hit.signature.as_deref().unwrap_or(""), EXPLAIN_ITEM_CHARS),
        doc: truncate_excerpt(hit.doc_comment.as_deref().unwrap_or(""), EXPLAIN_ITEM_CHARS),
        callers: Vec::new(),
        callees: Vec::new(),
        gaps,
        freshness,
        judge: None,
        domain: row_domain(
            &hit.name,
            &hit.module_path,
            hit.doc_comment.as_deref().unwrap_or(""),
        ),
        excerpt,
        recall_rungs: Vec::new(),
        implements_arrival: false,
        fused_standing: 0,
        snippet: None,
        usage: Vec::new(),
    };
    (item, citation)
}

/// Orientation answers from the project card; code recall never runs.
fn collect_card(config: &Settings, evidence: &mut Evidence) {
    let root = workspace_dir(config.workspace_root.as_deref());
    let card = build_card(&root);
    // The card's own sources are the only citations an orientation answer
    // can make: prose over a card cites the files the card was read from.
    evidence.card_files = [card.readme.clone(), card.manifest.clone()]
        .into_iter()
        .flatten()
        .collect();
    evidence.gaps.extend(card.gaps.clone());
    evidence.domain = "general".to_string();
    evidence.answer_keys = vec![card.name.clone()];
    if card.freshness == Freshness::Stale {
        evidence.gaps.push(Gap {
            kind: "stale-excerpt".to_string(),
            detail: "project card differs from live files".to_string(),
        });
    }
    let (text, _) = render_card(&card);
    evidence.card_text = Some(text);
}
