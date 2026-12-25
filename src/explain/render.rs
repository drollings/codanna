//! Answer rendering: Markdown for humans and agents, JSON twin.
//!
//! Both surfaces read the same rows; row-set identity holds by
//! construction. Citations stay `file :: symbol`, never line numbers.
//!
//! Markdown is the token-efficient view: the body carries cited rows,
//! `Code` shows the primary row's own source and the places that call it,
//! `Related` lists only rows the body never cited and the evidence
//! supports, and the shared caveat list rides inline at the head of the
//! answer — exactly `answer_caveats`, identical to the JSON twin in
//! default and trace modes alike. Internal accounting (full gap kinds,
//! routing, judge metadata) stays behind `--trace`. A section that
//! carries nothing new does not render, and rows left out of a section
//! are counted where the reader can see them. The JSON twin stays
//! complete for machines.

use crate::query::{GAP_AMBIGUITY, GAP_NO_DEFINITION, GAP_TRUNCATED, Gap};

use super::docs::DocSection;
use super::evidence::EvidenceItem;
use crate::symbol::context::SymbolContext;

/// Single presentation policy for the Markdown twin: repetition bounds
/// and caveat handling in one place. Presentation only — membership,
/// order, scoring, and JSON completeness never change here. Bounds are
/// task-value presentation constants (calibrated in the concision
/// gate), never producer-confidence thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresentationPolicy {
    /// Whether the concise shapes apply (legacy reproduces history).
    pub concise: bool,
    /// Relationship neighbors listed per target before an omitted count.
    pub max_neighbors: usize,
    /// Verified call sites listed per target before an omitted count.
    pub max_call_sites: usize,
    /// Doc sections carried in the concise docs form.
    pub max_doc_sections: usize,
    /// Chars per quoted doc line in the concise docs form.
    pub concise_doc_quote_chars: usize,
    /// Usage call sites listed under the code window.
    pub max_usage_sites: usize,
    /// Lines before a snippet earns a code section.
    pub code_section_min_lines: usize,
    /// Mechanism-window line cap (concise, non-card rows).
    pub mechanism_code_max_lines: usize,
    /// Mechanism-window char cap (concise, non-card rows).
    pub mechanism_code_max_chars: usize,
    /// Signature/doc caps per row style (concise compact rows).
    pub lookup_sig_chars: usize,
    pub lookup_doc_chars: usize,
    pub caller_sig_chars: usize,
    pub caller_doc_chars: usize,
    pub mechanism_sig_chars: usize,
    pub mechanism_doc_chars: usize,
    pub orientation_sig_chars: usize,
    pub orientation_doc_chars: usize,
    /// Relationship items per kind before an omitted count (concise).
    pub max_relation_items: usize,
    /// Hard char cap applied when a single token exceeds the row cap.
    pub token_hard_max_chars: usize,
    /// Trace-only cap on listed unserved document leads per answer.
    pub max_capability_branches_trace: usize,
    /// Inline bounded caveats for unresolved references, missing
    /// definitions without a qualifying answer, and absent/premise gaps.
    pub inline_absence_gap: bool,
    /// Append actionable symbol_id plus kind/signature distinguishers on
    /// ambiguity candidate lines.
    pub ambiguous_identity: bool,
    /// Compact default JSON audit projection (aggregated judgments, capped
    /// omitted candidates with counts, deduped trimmed ids); full under trace.
    pub compact_audit_json: bool,
    /// Add docs admission diagnostics (`heading_hit`, `heading_focus`) to
    /// JSON documentation sections.
    pub docs_admission_diagnostics: bool,
    /// Concise Markdown suppresses judge-irrelevant Related code rows when
    /// documentation leads and maximally qualifies; JSON keeps every row.
    pub docs_lead_suppresses_related: bool,
}

/// Historical presentation: byte-identical to the pre-policy render.
pub const PRESENTATION_LEGACY: PresentationPolicy = PresentationPolicy {
    concise: false,
    max_neighbors: 4,
    max_call_sites: 4,
    max_doc_sections: 3,
    concise_doc_quote_chars: 160,
    max_usage_sites: 5,
    code_section_min_lines: CODE_SECTION_MIN_LINES,
    mechanism_code_max_lines: usize::MAX,
    mechanism_code_max_chars: usize::MAX,
    lookup_sig_chars: 96,
    lookup_doc_chars: 110,
    caller_sig_chars: 88,
    caller_doc_chars: 100,
    mechanism_sig_chars: 104,
    mechanism_doc_chars: 100,
    orientation_sig_chars: 96,
    orientation_doc_chars: 96,
    max_relation_items: usize::MAX,
    token_hard_max_chars: 160,
    max_capability_branches_trace: usize::MAX,
    inline_absence_gap: false,
    ambiguous_identity: false,
    compact_audit_json: false,
    docs_admission_diagnostics: false,
    docs_lead_suppresses_related: false,
};

/// Concise presentation: emphasized primary row, clean joined parts,
/// bounded code/docs/relationships with explicit overflow counts.
pub const PRESENTATION_CONCISE: PresentationPolicy = PresentationPolicy {
    concise: true,
    max_neighbors: 4,
    max_call_sites: 4,
    max_doc_sections: 3,
    concise_doc_quote_chars: 160,
    max_usage_sites: 5,
    code_section_min_lines: CODE_SECTION_MIN_LINES,
    // Uncapped: a displayed struct/function serves its whole block (cited
    // by beginning/ending lines), never a limited set of lines.
    mechanism_code_max_lines: usize::MAX,
    mechanism_code_max_chars: usize::MAX,
    lookup_sig_chars: 64,
    lookup_doc_chars: 64,
    caller_sig_chars: 64,
    caller_doc_chars: 64,
    mechanism_sig_chars: 64,
    mechanism_doc_chars: 64,
    orientation_sig_chars: 64,
    orientation_doc_chars: 64,
    max_relation_items: 8,
    token_hard_max_chars: 160,
    max_capability_branches_trace: 3,
    inline_absence_gap: false,
    ambiguous_identity: false,
    compact_audit_json: false,
    docs_admission_diagnostics: false,
    docs_lead_suppresses_related: false,
};

/// Resolve the effective presentation policy from the concise toggle and
/// gated presentation config. Disabled gates leave the historical bytes.
#[must_use]
pub fn presentation_policy(
    concise: bool,
    config: &crate::config::PresentationConfig,
) -> PresentationPolicy {
    let mut policy = if concise {
        PRESENTATION_CONCISE
    } else {
        PRESENTATION_LEGACY
    };
    policy.inline_absence_gap = config.inline_absence_gap;
    policy.ambiguous_identity = config.ambiguous_identity;
    policy.compact_audit_json = config.compact_audit_json;
    policy.docs_admission_diagnostics = config.docs_admission_diagnostics;
    policy.docs_lead_suppresses_related = config.docs_lead_suppresses_related;
    policy
}

/// True for purpose-metadata headings (`file purpose` and kin).
fn is_purpose_heading(heading: &str) -> bool {
    matches!(
        heading,
        "file purpose" | "directory purpose" | "crate purpose"
    )
}
use super::snippet::fence_language;
use super::synthesize::{ModelAudit, dedup_evidence};

/// Routing and judge provenance behind one answer.
#[derive(Debug, Clone)]
pub struct DoctrineProvenance {
    /// The grounding gate's own uncertainty about its work.
    pub abstained: bool,
    /// Checkable refusal reasons when abstaining.
    pub reasons: Vec<String>,
}

/// Why prose was or was not written over the served pool.
#[derive(Debug, Clone)]
pub enum Substantiation {
    /// The pool earns a narrative: a relevant or partial row, or an
    /// unjudged pool whose top row carries content.
    Grounded,
    /// The pool earns no narrative: the grounding gate abstained or the
    /// judge dismissed every row.
    Ungrounded { reasons: Vec<String> },
    /// Documentation sections answer on their own; the code pool is not
    /// the basis for prose.
    DocsOnly,
}

impl Substantiation {
    /// Stable machine-readable variant name for the JSON twin.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Grounded => "grounded",
            Self::Ungrounded { .. } => "ungrounded",
            Self::DocsOnly => "docs-only",
        }
    }

    /// Checkable reasons when ungrounded; empty otherwise.
    #[must_use]
    pub fn reasons(&self) -> &[String] {
        match self {
            Self::Ungrounded { reasons } => reasons,
            _ => &[],
        }
    }
}

/// Routing and judge provenance behind one answer.
#[derive(Debug, Clone)]
pub struct Provenance {
    /// How evidence was reached: steer, ladder, card, or abstain.
    pub route: String,
    /// What composed the body: chat synthesis, deterministic digest,
    /// project card, or abstention. Trace-only source attribution.
    pub body_source: String,
    /// Judge authority behind the marks.
    pub auth: String,
    /// Rows offered to the judge.
    pub judged: usize,
    /// Per-row rung labels in served order.
    pub rungs: Vec<String>,
    /// Any rung fell back or recall degraded.
    pub degraded: bool,
    /// Present only when the model composed the body.
    pub model: Option<ModelAudit>,
    /// Configured model identity, present for served and fallback output.
    pub model_identity: super::synthesize::ModelIdentity,
    /// Chat rerank ordered the served rows (positions only, keep-all).
    pub reranked: bool,
    /// Follow-up terms accepted from the docs-grounded interpretation pass.
    pub followup: Vec<String>,
    /// A fresh chat interpretation dialed this run (vs cache hit or none).
    pub interpreted: bool,
    /// The grounding gate's own uncertainty, as measured.
    pub doctrine: DoctrineProvenance,
    /// Count of served rows per judge label (`relevant`, `partial`,
    /// `irrelevant`, `unjudged`).
    pub row_labels: std::collections::BTreeMap<String, usize>,
    /// Why prose was or was not written.
    pub substantiation: Substantiation,
}

/// One fully composed answer.
#[derive(Debug, Clone)]
pub struct Answer {
    /// The request's target probes, neighborhoods, and serving accounting.
    pub investigation: super::investigation::Investigation,
    /// Question as asked.
    pub query: String,
    /// Routing target label.
    pub intent: String,
    /// Steering confidence: self-doubt until calibration earns it.
    pub confidence: f32,
    /// Significant terms minus routing signal words.
    pub subject: Vec<String>,
    /// Ordering and listing terms: subject plus case tokens and stems.
    pub terms: Vec<String>,
    /// Top query domain, or general.
    pub domain: String,
    /// single-symbol, multi-symbol, project, or none.
    pub scope: String,
    /// Search verbs that served this intent, in run order.
    pub planned_searches: Vec<String>,
    /// Markdown answer body (model prose or deterministic digest).
    pub body: String,
    /// Served evidence rows.
    pub evidence: Vec<EvidenceItem>,
    /// Documentation sections served beside the code rows.
    pub docs: Vec<DocSection>,
    /// Named reasons where evidence runs thin.
    pub gaps: Vec<Gap>,
    /// Routing and judge provenance.
    pub provenance: Provenance,
}

/// True when the body already cites this row, so a second listing
/// would only repeat it: the full `file :: symbol` citation, or the
/// backticked bare symbol when that name is unique across the served
/// (deduped) rows — a bare name shared by several locations cites none
/// of them confidently.
fn body_cites(body: &str, item: &EvidenceItem, unique_symbol: bool) -> bool {
    if body.contains(&crate::query::citation_label(&item.file, &item.symbol)) {
        return true;
    }
    unique_symbol && body.contains(&format!("`{}`", item.symbol))
}

/// One-sentence form of a gap detail: capped, terminal period ensured.
fn sentence(detail: &str) -> String {
    let capped = crate::decision::truncate_excerpt(detail.trim(), 220);
    if capped.ends_with('.') {
        capped
    } else {
        format!("{capped}.")
    }
}

/// Drop exact-duplicate caveat sentences, first occurrence wins.
/// Distinct gaps always survive (JSON keeps every one regardless).
fn dedupe_preserve_order(caveats: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for caveat in caveats {
        if !out.contains(&caveat) {
            out.push(caveat);
        }
    }
    out
}

/// Measured doubt when chat prose rests on documentation after code
/// grounding abstained. Shared by Markdown/JSON caveats and the JSON body
/// prefix so both surfaces name the same fact.
pub const DOCS_ONLY_GROUNDING_CAVEAT: &str = "code grounding abstained for this question; the answer below rests on documentation alone, which is unconfirmed.";

/// Grounding-abstention caveat: carried identically by both twins in
/// every mode — measured doubt is never hidden from the default view.
pub const GROUNDING_ABSTAIN_CAVEAT: &str =
    "Grounding abstained: the rows are recall candidates, not confirmed matches.";

/// High-confidence inline caveats, in reading order. Only structural
/// measurements qualify: ambiguity counted over distinct served
/// locations, grounding abstention, a unanimous all-irrelevant judge
/// pool (every deduped row judged irrelevant — never a partial pool),
/// an answer-level not-found, a recall-leg fault, and the file-listing
/// truncation count. Model-degradation and provenance kinds
/// (`judge-degraded`, `chat-*`, `rerank-ignored`, `synthesis-*`,
/// `no-docstring`, generic budget cuts) stay in `--trace`/JSON only.
/// Caveats qualify evidence, so an empty pool earns none.
pub fn inline_caveats(answer: &Answer, deduped: &[&EvidenceItem]) -> Vec<String> {
    inline_caveats_with_policy(answer, deduped, &PRESENTATION_LEGACY)
}

fn item_answers_subject(answer: &Answer, item: &EvidenceItem) -> bool {
    let terms: Vec<&String> = answer
        .subject
        .iter()
        .filter(|term| !crate::query::is_generic_subject_term(term))
        .collect();
    if terms.is_empty() {
        return false;
    }
    let tokens =
        crate::query::text_token_forms(&format!("{} {} {}", item.symbol, item.signature, item.doc));
    terms
        .iter()
        .any(|term| crate::query::term_grounded_in_forms(term, &tokens))
}

/// Shared caveat projection under an explicit presentation policy. Both
/// Markdown and JSON call this one owner so gated caveats stay identical.
pub fn inline_caveats_with_policy(
    answer: &Answer,
    deduped: &[&EvidenceItem],
    policy: &PresentationPolicy,
) -> Vec<String> {
    let has = |kind: &str| answer.gaps.iter().any(|gap| gap.kind == kind);
    let mut out: Vec<String> = Vec::new();
    // Expected-source degradation rides inline first, including on
    // docs-only pools with no code rows: a loud capability loss is
    // never buried in trace while prose reads confident.
    for gap in answer
        .gaps
        .iter()
        .filter(|gap| gap.kind == "source-unavailable")
    {
        out.push(sentence(&gap.detail));
    }
    if answer.provenance.doctrine.abstained
        && !answer.docs.is_empty()
        && answer.provenance.body_source == "chat synthesis"
    {
        out.push(DOCS_ONLY_GROUNDING_CAVEAT.to_string());
    }
    if deduped.is_empty() {
        return dedupe_preserve_order(out);
    }
    // Documentation sections clear a deterministic coverage bar, so a
    // code pool the judge dismissed no longer makes the whole answer thin.
    let has_docs = !answer.docs.is_empty();
    let first = |kind: &str| {
        answer
            .gaps
            .iter()
            .find(|gap| gap.kind == kind)
            .map(|gap| gap.detail.as_str())
    };
    if let Some(detail) = first(GAP_AMBIGUITY) {
        let name = detail
            .strip_prefix('\'')
            .and_then(|rest| rest.split('\'').next())
            .filter(|name| !name.is_empty());
        if let Some(name) = name {
            let locations = deduped.iter().filter(|item| item.symbol == name).count();
            if locations >= 2 {
                out.push(format!(
                    "Ambiguous name `{name}`: {locations} distinct locations serve; refine with a symbol_id or a file path."
                ));
            }
        }
    }
    if has("abstain") && !has_docs {
        out.push(GROUNDING_ABSTAIN_CAVEAT.to_string());
    }
    if let Some(detail) = first("model-deadline") {
        out.push(sentence(detail));
    }
    if answer.investigation.deadline_ms > 0
        && let Some(detail) = first("model-fault")
    {
        out.push(sentence(detail));
    }
    if let Some(detail) = first("no-indexed-callers") {
        out.push(sentence(detail));
    }
    if let Some(detail) = first("target-cap") {
        out.push(sentence(detail));
    }
    if has("no-relevant-hit")
        && !has_docs
        && deduped
            .iter()
            .all(|item| matches!(&item.judge, Some(mark) if mark.label == "irrelevant"))
    {
        out.push(
            "No served row was judged relevant; treat the rows as best-effort candidates."
                .to_string(),
        );
    }
    if let Some(detail) = first(GAP_NO_DEFINITION) {
        // A steer that missed and fell back to recall still answered; the
        // miss belongs in provenance, not as a caveat over a real answer.
        if !answer.provenance.route.starts_with("ladder recall") {
            out.push(format!("Not found: {}", sentence(detail)));
        }
    }
    if let Some(detail) = first("recall-degraded") {
        out.push(sentence(detail));
    }
    if let Some(detail) = answer
        .gaps
        .iter()
        .find(|gap| gap.kind == GAP_TRUNCATED && gap.detail.starts_with("showing "))
        .map(|gap| gap.detail.as_str())
    {
        out.push(sentence(detail));
    }
    if policy.inline_absence_gap {
        if let Some(detail) = first("unresolved-reference") {
            out.push(format!("Unresolved reference: {}", sentence(detail)));
        }
        if let Some(detail) = first(GAP_NO_DEFINITION)
            && !deduped
                .iter()
                .any(|item| item_answers_subject(answer, item))
        {
            out.push(format!("Not found: {}", sentence(detail)));
        }
        if let Some(detail) = first("absent-subject-capped") {
            out.push(sentence(detail));
        }
        if let Some(detail) = first("premise-unavailable") {
            out.push(sentence(detail));
        }
    }
    dedupe_preserve_order(out)
}

/// The one answer-level caveat list shared by Markdown and JSON twins.
#[must_use]
pub fn answer_caveats(answer: &Answer) -> Vec<String> {
    answer_caveats_with_policy(answer, &PRESENTATION_LEGACY)
}

/// Shared answer-level caveats under an explicit presentation policy.
#[must_use]
pub fn answer_caveats_with_policy(answer: &Answer, policy: &PresentationPolicy) -> Vec<String> {
    let deduped = dedup_evidence(&answer.evidence);
    let deduped_refs: Vec<&EvidenceItem> = deduped.iter().map(|(item, _)| item).collect();
    inline_caveats_with_policy(answer, &deduped_refs, policy)
}

/// Compressed rung tally in first-appearance order: `judged×3, graph×1`.
fn rung_tally(rungs: &[String]) -> String {
    let mut order: Vec<&str> = Vec::new();
    let mut counts: Vec<(String, usize)> = Vec::new();
    for rung in rungs {
        if let Some((_, count)) = counts.iter_mut().find(|(label, _)| label == rung) {
            *count += 1;
        } else {
            counts.push((rung.clone(), 1));
        }
        if !order.contains(&rung.as_str()) {
            order.push(rung.as_str());
        }
    }
    order
        .iter()
        .filter_map(|label| {
            counts
                .iter()
                .find(|(name, _)| name == label)
                .map(|(name, count)| format!("{name}×{count}"))
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// `Docs` section: one cited excerpt per documentation section that
/// grounded the question. The heading is the citation identity, so the
/// quote below it drops the heading line and keeps the prose that answers.
/// Quoted lines are the ones carrying the question's terms, in document
/// order: a section's opening sentence is often scene-setting, not the
/// answer. A section with no prose beyond its heading renders as the
/// citation alone.
fn docs_section(docs: &[DocSection], terms: &[String]) -> Option<String> {
    if docs.is_empty() {
        return None;
    }
    let mut out = String::from("\n## Docs\n\n");
    for doc in docs {
        // Purpose metadata carries no live line span; its heading is
        // the identity, and the qualifier keeps it from reading as a
        // verified documentation section.
        let mut head = if is_purpose_heading(&doc.heading) {
            format!("**`{}`** · purpose metadata", doc.citation())
        } else {
            format!(
                "**`{}`** · lines {}-{}",
                doc.citation(),
                doc.start_line,
                doc.end_line
            )
        };
        if doc.truncated {
            head.push_str(&format!(" ({0}-line section; excerpt)", doc.total_lines));
        }
        out.push_str(&head);
        out.push('\n');
        let (quotes, omitted) = quote_lines(&doc.text, terms);
        for line in quotes {
            out.push_str(&format!("> {line}\n"));
        }
        if omitted > 0 {
            out.push_str(&format!("> … {omitted} more excerpt line(s) in JSON.\n"));
        }
        out.push('\n');
    }
    Some(out.trim_end().to_string() + "\n")
}

/// Lines a snippet needs before it earns a `Code` section on its own.
const CODE_SECTION_MIN_LINES: usize = 6;

pub(crate) fn shows_code(item: &EvidenceItem) -> bool {
    shows_code_min(item, CODE_SECTION_MIN_LINES)
}

fn shows_code_min(item: &EvidenceItem, min_lines: usize) -> bool {
    item.snippet
        .as_ref()
        .is_some_and(|snippet| snippet.text.lines().count() >= min_lines || !item.usage.is_empty())
}

/// Presentation style chosen from the routed intent. Lookup-style answers
/// stay terse (`file :: symbol` plus signature); caller-seeking answers keep
/// caller context; mechanism answers expose edges and one bounded source
/// window. Presentation only: rows, order, and citations never change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RowStyle {
    Lookup,
    Caller,
    Mechanism,
    Orientation,
}

fn row_style(intent: &str) -> RowStyle {
    let lower = intent.to_lowercase();
    if lower.contains("caller") {
        RowStyle::Caller
    } else if lower.contains("conceptual") || lower.contains("unknown") {
        RowStyle::Mechanism
    } else if lower.contains("orientation") {
        RowStyle::Orientation
    } else {
        RowStyle::Lookup
    }
}

/// Collapse whitespace, trim at a token boundary, and mark the cut with an
/// ellipsis so a reader never mistakes a truncated identifier for a whole
/// one.
fn trim_tokens(text: &str, cap: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= cap {
        return collapsed;
    }
    let chars: Vec<char> = collapsed.chars().collect();
    let mut end = cap;
    while end > 0 {
        let c = chars[end - 1];
        if c.is_whitespace() || matches!(c, ',' | ';' | ':' | '(' | ')' | '{' | '}' | '[' | ']') {
            break;
        }
        end -= 1;
    }
    if end == 0 {
        end = cap;
    }
    let head: String = chars[..end].iter().collect();
    format!("{}…", head.trim_end())
}

/// Normalize one indexed signature for a one-line view: collapse whitespace
/// and drop the repeated visibility prefix (`pub`, `pub(crate)`, ...).
fn compact_signature(signature: &str, cap: usize) -> String {
    let collapsed = signature.split_whitespace().collect::<Vec<_>>().join(" ");
    let collapsed = collapsed
        .strip_prefix("pub(crate) ")
        .or_else(|| collapsed.strip_prefix("pub(super) "))
        .or_else(|| collapsed.strip_prefix("pub(self) "))
        .or_else(|| collapsed.strip_prefix("pub "))
        .unwrap_or(&collapsed)
        .trim_start()
        .to_string();
    trim_tokens(&collapsed, cap)
}

/// First sentence of a docstring, or its first line, capped for a one-line
/// summary.
fn doc_head(doc: &str, cap: usize) -> String {
    let first_line = doc
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    let sentence = first_line
        .split_once(". ")
        .map(|(head, _)| format!("{head}."))
        .unwrap_or_else(|| first_line.to_string());
    trim_tokens(&sentence, cap)
}

/// One compact presentation line for a row. Never more than one line, even
/// when the underlying signature is multi-line.
fn compact_row_line(item: &EvidenceItem, count: usize, style: RowStyle, primary: bool) -> String {
    let citation = crate::query::citation_label(&item.file, &item.symbol);
    let cite = if primary {
        format!("**`{citation}`**")
    } else {
        format!("`{citation}`")
    };
    let kind = if primary {
        format!("{} · ", item.kind)
    } else {
        String::new()
    };
    let (sig_cap, doc_cap) = match style {
        RowStyle::Lookup => (96, 110),
        RowStyle::Caller => (88, 100),
        RowStyle::Mechanism => (104, 100),
        RowStyle::Orientation => (96, 96),
    };
    let sig = compact_signature(&item.signature, sig_cap);
    let doc = doc_head(&item.doc, doc_cap);
    // Match retrieve's concise row shape: always keep the brief one-line
    // description when the index carries one, alongside the signature.
    let summary = if !sig.is_empty() && !doc.is_empty() {
        format!("{sig} — {doc}")
    } else if !sig.is_empty() {
        sig
    } else if !doc.is_empty() {
        doc
    } else {
        String::new()
    };
    let mut line = if summary.is_empty() {
        format!("- {cite} — {kind}")
    } else {
        format!("- {cite} — {kind}{summary}")
    };
    if item.freshness.as_str() == "stale" {
        line.push_str(" [stale excerpt]");
    }
    match style {
        RowStyle::Caller if primary && !item.callers.is_empty() => {
            let callers: Vec<&str> = item.callers.iter().take(3).map(String::as_str).collect();
            let suffix = if item.callers.len() > callers.len() {
                format!(", +{}", item.callers.len() - callers.len())
            } else {
                String::new()
            };
            line.push_str(&format!(" [callers: {}{suffix}]", callers.join(", ")));
        }
        RowStyle::Mechanism if primary && !item.callees.is_empty() => {
            let callees: Vec<&str> = item.callees.iter().take(3).map(String::as_str).collect();
            let suffix = if item.callees.len() > callees.len() {
                format!(", +{}", item.callees.len() - callees.len())
            } else {
                String::new()
            };
            line.push_str(&format!(" → calls: {}{suffix}", callees.join(", ")));
        }
        _ => {}
    }
    if count > 1 {
        line.push_str(&format!(" [×{count} identical rows merged]"));
    }
    line
}

/// Token-safe trim for concise rows: cut only at a delimiter/whitespace
/// boundary inside the cap; a single overlong token is hard-cut at the
/// cap with an explicit ellipsis, never silently shortened.
fn trim_tokens_concise(text: &str, cap: usize, policy: &PresentationPolicy) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= cap {
        return collapsed;
    }
    let cap = cap.max(1);
    let chars: Vec<char> = collapsed.chars().collect();
    let is_boundary = |c: char| {
        c.is_whitespace() || matches!(c, ',' | ';' | ':' | '(' | ')' | '{' | '}' | '[' | ']')
    };
    let mut end = cap.min(chars.len());
    while end > 0 && !is_boundary(chars[end - 1]) {
        end -= 1;
    }
    if end == 0 {
        end = cap.min(policy.token_hard_max_chars.max(1)).min(chars.len());
    }
    let head: String = chars[..end].iter().collect();
    format!("{}…", head.trim_end())
}

/// Strip a leading Rust visibility prefix, including `pub(in path)`.
fn strip_visibility(signature: &str) -> String {
    let collapsed = signature.split_whitespace().collect::<Vec<_>>().join(" ");
    if let Some(rest) = collapsed.strip_prefix("pub(") {
        if let Some(close) = rest.find(") ") {
            return rest[close + 2..].trim_start().to_string();
        }
        return collapsed;
    }
    for prefix in ["pub(crate) ", "pub(super) ", "pub(self) ", "pub "] {
        if let Some(rest) = collapsed.strip_prefix(prefix) {
            return rest.trim_start().to_string();
        }
    }
    collapsed
}

fn compact_signature_concise(signature: &str, cap: usize, policy: &PresentationPolicy) -> String {
    trim_tokens_concise(&strip_visibility(signature), cap, policy)
}

/// Concise one-line row: joined non-empty parts only (no dangling
/// separators), primary emphasis with kind, freshness tags, bounded
/// caller/callee suffix, merged-duplicate count.
fn compact_row_line_concise(
    item: &EvidenceItem,
    count: usize,
    style: RowStyle,
    primary: bool,
    policy: &PresentationPolicy,
) -> String {
    let citation = crate::query::citation_label(&item.file, &item.symbol);
    let cite = if primary {
        format!("**`{citation}`**")
    } else {
        format!("`{citation}`")
    };
    let (sig_cap, doc_cap) = match style {
        RowStyle::Lookup => (policy.lookup_sig_chars, policy.lookup_doc_chars),
        RowStyle::Caller => (policy.caller_sig_chars, policy.caller_doc_chars),
        RowStyle::Mechanism => (policy.mechanism_sig_chars, policy.mechanism_doc_chars),
        RowStyle::Orientation => (policy.orientation_sig_chars, policy.orientation_doc_chars),
    };
    let sig = compact_signature_concise(&item.signature, sig_cap, policy);
    let doc = trim_tokens_concise(
        item.doc
            .lines()
            .find(|line| !line.trim().is_empty())
            .unwrap_or(""),
        doc_cap,
        policy,
    );
    // doc_head semantics for the concise form: first sentence of the
    // first non-empty line.
    let doc = {
        let sentence = doc
            .split_once(". ")
            .map(|(head, _)| format!("{head}."))
            .unwrap_or_else(|| doc.clone());
        trim_tokens_concise(&sentence, doc_cap, policy)
    };
    let kind_sig = [
        primary.then_some(item.kind.as_str()),
        (!sig.is_empty()).then_some(sig.as_str()),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>()
    .join(" · ");
    let mut line = format!("- {cite}");
    if !kind_sig.is_empty() {
        line.push_str(&format!(" — {kind_sig}"));
    }
    if !doc.is_empty() {
        line.push_str(&format!(" — {doc}"));
    }
    match item.freshness.as_str() {
        "stale" => line.push_str(" [stale excerpt]"),
        "unverified" => line.push_str(" [unverified excerpt]"),
        _ => {}
    }
    match style {
        RowStyle::Caller if primary && !item.callers.is_empty() => {
            let callers: Vec<&str> = item.callers.iter().take(3).map(String::as_str).collect();
            let suffix = if item.callers.len() > callers.len() {
                format!(", +{}", item.callers.len() - callers.len())
            } else {
                String::new()
            };
            line.push_str(&format!(" [callers: {}{suffix}]", callers.join(", ")));
        }
        RowStyle::Mechanism if primary && !item.callees.is_empty() => {
            let callees: Vec<&str> = item.callees.iter().take(3).map(String::as_str).collect();
            let suffix = if item.callees.len() > callees.len() {
                format!(", +{}", item.callees.len() - callees.len())
            } else {
                String::new()
            };
            line.push_str(&format!(" → calls: {}{suffix}", callees.join(", ")));
        }
        _ => {}
    }
    if count > 1 {
        line.push_str(&format!(" [×{count} identical rows merged]"));
    }
    line
}

fn compact_row_line_with_policy(
    item: &EvidenceItem,
    count: usize,
    style: RowStyle,
    primary: bool,
    policy: &PresentationPolicy,
    show_identity: bool,
) -> String {
    let mut line = if policy.concise {
        compact_row_line_concise(item, count, style, primary, policy)
    } else {
        compact_row_line(item, count, style, primary)
    };
    if show_identity && policy.ambiguous_identity {
        line.push_str(&ambiguity_identity_suffix(item, policy));
    }
    line
}

/// One ambiguity-candidate identity suffix: stable symbol_id plus a
/// kind/signature distinguisher, never a line number.
fn ambiguity_identity_suffix(item: &EvidenceItem, policy: &PresentationPolicy) -> String {
    let signature = if policy.concise {
        compact_signature_concise(&item.signature, policy.lookup_sig_chars, policy)
    } else {
        compact_signature(&item.signature, 96)
    };
    if signature.is_empty() {
        format!(" · symbol_id:{} · {}", item.symbol_id, item.kind)
    } else {
        format!(
            " · symbol_id:{} · {} · {}",
            item.symbol_id, item.kind, signature
        )
    }
}

/// Leading prose already present in a deterministic digest body (for
/// example an abstention sentence or a synthetic test body). Digest rows
/// follow; the listing is re-rendered compactly below.
fn digest_lead(body: &str) -> Option<String> {
    let trimmed = body.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("### ")
        || trimmed.starts_with("- `")
        || trimmed.starts_with("- **")
    {
        return None;
    }
    let mut lead: Vec<&str> = Vec::new();
    for line in trimmed.lines() {
        let t = line.trim();
        if t.starts_with("### ") || t.starts_with("- `") || t.starts_with("```") {
            break;
        }
        lead.push(line);
    }
    let text = lead.join("\n").trim().to_string();
    if text.is_empty() { None } else { Some(text) }
}

/// Concise documentation block: one cited line per section (best matching
/// prose line), with overflow named. JSON keeps full section text.
fn concise_docs_section(docs: &[DocSection], terms: &[String]) -> Option<String> {
    if docs.is_empty() {
        return None;
    }
    const MAX_DOCS: usize = 3;
    let mut out = String::from("\n## Docs\n\n");
    for doc in docs.iter().take(MAX_DOCS) {
        let (quotes, omitted) = quote_lines(&doc.text, terms);
        let quote = quotes
            .first()
            .map(|line| trim_tokens(line, 160))
            .unwrap_or_default();
        let mut line = if is_purpose_heading(&doc.heading) {
            format!("- `{}`", doc.citation())
        } else {
            format!(
                "- `{}` · lines {}-{}",
                doc.citation(),
                doc.start_line,
                doc.end_line
            )
        };
        if !quote.is_empty() {
            line.push_str(&format!(" — {quote}"));
        }
        if doc.truncated || omitted > 0 {
            line.push_str(" …");
        }
        out.push_str(&line);
        out.push('\n');
    }
    if docs.len() > MAX_DOCS {
        out.push_str(&format!(
            "\n> {} more documentation section(s) in JSON.\n",
            docs.len() - MAX_DOCS
        ));
    }
    Some(out)
}

/// Symbol code window: the whole declaration block, headed by its
/// citation and beginning/ending live lines, with usage call sites named
/// visibly. No line cap is applied to a displayed struct/function.
fn concise_code_section(item: &EvidenceItem) -> Option<String> {
    const MAX_USAGE: usize = 5;
    let snippet = item.snippet.as_ref()?;
    let mut out = String::from("\n## Code\n\n");
    let citation = crate::query::citation_label(&item.file, &item.symbol);
    let mut head = format!(
        "`{citation}` · lines {}-{}",
        snippet.start_line, snippet.end_line
    );
    if item.freshness.as_str() != "fresh" {
        head.push_str(&format!(" · {}", item.freshness.as_str()));
    }
    out.push_str(&head);
    out.push('\n');
    let all_lines: Vec<&str> = snippet.text.lines().collect();
    let lines: Vec<&str> = all_lines.clone();
    let body = lines.join("\n");
    let fence = fence_language(&item.file);
    out.push_str(&format!("```{fence}\n{body}\n```\n"));
    let shown_lines = lines.len();
    let total_lines = snippet.total_lines.max(all_lines.len() as u32);
    if snippet.focused || snippet.truncated {
        out.push_str(&format!(
            "Showing {shown_lines} of {total_lines} lines; open the file for the rest.\n"
        ));
    }
    if !item.usage.is_empty() {
        out.push_str("Used by:\n");
        for site in item.usage.iter().take(MAX_USAGE) {
            let text = if site.text.is_empty() {
                String::new()
            } else {
                format!(" — `{}`", trim_tokens(&site.text, 120))
            };
            out.push_str(&format!(
                "- `{}` (line {}){text}\n",
                crate::query::citation_label(&site.file, &site.symbol),
                site.line
            ));
        }
        if item.usage.len() > MAX_USAGE {
            out.push_str(&format!(
                "> {} more call site(s) in JSON.\n",
                item.usage.len() - MAX_USAGE
            ));
        }
    }
    Some(out)
}

/// Policy-parameterized code window. Legacy delegates to the historical
/// form byte-for-byte; concise shows the whole block (policy code caps
/// are uncapped) headed by its citation and beginning/ending lines, and
/// labels re-anchored/multi-span snippets. The truthful-count note only
/// fires for a manually constructed truncated snippet.
fn concise_code_section_with_policy(
    item: &EvidenceItem,
    policy: &PresentationPolicy,
    single_card: bool,
) -> Option<String> {
    if !policy.concise {
        return concise_code_section(item);
    }
    let snippet = item.snippet.as_ref()?;
    let max_lines = if single_card {
        super::evidence::EXPLAIN_SNIPPET_LINES
    } else {
        policy.mechanism_code_max_lines
    };
    let char_cap = if single_card {
        usize::MAX
    } else {
        policy.mechanism_code_max_chars
    };
    let mut out = String::from("\n## Code\n\n");
    let citation = crate::query::citation_label(&item.file, &item.symbol);
    let mut head = format!(
        "`{citation}` · lines {}-{}",
        snippet.start_line, snippet.end_line
    );
    if item.freshness.as_str() != "fresh" {
        head.push_str(&format!(" · {}", item.freshness.as_str()));
    }
    if snippet.reanchored {
        head.push_str(" · reanchored");
    }
    if snippet.spans.len() > 1 {
        head.push_str(&format!(" · {} spans", snippet.spans.len()));
    }
    out.push_str(&head);
    out.push('\n');
    let all_lines: Vec<&str> = snippet.text.lines().collect();
    let mut shown: Vec<&str> = Vec::new();
    let mut used_chars = 0usize;
    for line in &all_lines {
        if shown.len() >= max_lines {
            break;
        }
        let cost = line.len() + 1;
        if !shown.is_empty() && used_chars + cost > char_cap {
            break;
        }
        used_chars += cost;
        shown.push(line);
    }
    let body = shown.join("\n");
    let fence = fence_language(&item.file);
    out.push_str(&format!("```{fence}\n{body}\n```\n"));
    let total_lines = snippet.total_lines.max(all_lines.len() as u32);
    if (shown.len() as u32) < total_lines || snippet.truncated {
        out.push_str(&format!(
            "Showing {} of {} source lines; full excerpt in JSON.\n",
            shown.len(),
            total_lines
        ));
    }
    if !item.usage.is_empty() {
        out.push_str("Used by:\n");
        for site in item.usage.iter().take(policy.max_usage_sites) {
            let text = if site.text.is_empty() {
                String::new()
            } else {
                format!(" — `{}`", trim_tokens(&site.text, 120))
            };
            out.push_str(&format!(
                "- `{}` (line {}){text}\n",
                crate::query::citation_label(&site.file, &site.symbol),
                site.line
            ));
        }
        if item.usage.len() > policy.max_usage_sites {
            out.push_str(&format!(
                "> {} more call site(s) in JSON.\n",
                item.usage.len() - policy.max_usage_sites
            ));
        }
    }
    Some(out)
}

/// Best concise docs quote: the prose line grounding the most distinct
/// query terms through the shared whole-word tokenizer (ties go to the
/// earliest line), plus the count of prose lines not chosen.
fn best_doc_quote(text: &str, terms: &[String]) -> (String, usize) {
    let lines: Vec<&str> = text.lines().collect();
    let skip_heading = lines
        .first()
        .is_some_and(|line| crate::documents::tree::heading_of(line).is_some());
    let candidates: Vec<&str> = lines
        .into_iter()
        .skip(usize::from(skip_heading))
        .filter(|line| prose_line(line))
        .collect();
    if candidates.is_empty() {
        return (String::new(), 0);
    }
    let mut best_index = 0usize;
    let mut best_hits = 0usize;
    for (index, line) in candidates.iter().enumerate() {
        let tokens = crate::query::text_token_forms(line);
        let hits = terms
            .iter()
            .filter(|term| crate::query::term_grounded_in_forms(term, &tokens))
            .count();
        if hits > best_hits {
            best_hits = hits;
            best_index = index;
        }
    }
    (
        candidates[best_index].trim().to_string(),
        candidates.len().saturating_sub(1),
    )
}

/// Policy-parameterized concise docs: one bounded line per section with
/// the best whole-word quote and truthful omitted-prose counts.
fn concise_docs_section_with_policy(
    docs: &[DocSection],
    terms: &[String],
    policy: &PresentationPolicy,
) -> Option<String> {
    if !policy.concise {
        return concise_docs_section(docs, terms);
    }
    if docs.is_empty() {
        return None;
    }
    let max_docs = policy.max_doc_sections;
    let mut out = String::from("\n## Docs\n\n");
    for doc in docs.iter().take(max_docs) {
        let (quote, omitted) = best_doc_quote(&doc.text, terms);
        let quote = trim_tokens_concise(&quote, policy.concise_doc_quote_chars, policy);
        let mut line = if is_purpose_heading(&doc.heading) {
            format!("- `{}`", doc.citation())
        } else {
            format!(
                "- `{}` · lines {}-{}",
                doc.citation(),
                doc.start_line,
                doc.end_line
            )
        };
        if !quote.is_empty() {
            line.push_str(&format!(" — {quote}"));
        }
        if omitted > 0 {
            line.push_str(&format!(" (+{omitted} prose lines in JSON)"));
        }
        out.push_str(&line);
        out.push('\n');
    }
    if docs.len() > max_docs {
        out.push_str(&format!(
            "\n> {} more documentation section(s) in JSON.\n",
            docs.len() - max_docs
        ));
    }
    Some(out)
}

fn relationship_citation(symbol: &crate::Symbol) -> String {
    crate::query::citation_label(&symbol.file_path, &symbol.name)
}

fn relation_entries(symbols: &[crate::Symbol], include_signature: bool) -> String {
    symbols
        .iter()
        .map(|symbol| {
            let kind = format!("{:?}", symbol.kind);
            let mut entry = format!("`{}` ({kind})", relationship_citation(symbol));
            if include_signature
                && let Some(signature) = symbol.signature.as_deref()
                && !signature.trim().is_empty()
            {
                entry.push_str(&format!(" — `{}`", trim_tokens(signature, 88)));
            }
            entry
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn call_relation_entries(
    edges: &[(
        crate::Symbol,
        Option<crate::relationship::RelationshipMetadata>,
    )],
    itself_file: &str,
) -> String {
    edges
        .iter()
        .map(|(symbol, metadata)| {
            let kind = format!("{:?}", symbol.kind);
            let mut entry = format!("`{}` ({kind})", relationship_citation(symbol));
            if let Some(line) = metadata.as_ref().and_then(|meta| meta.line) {
                entry.push_str(&format!(
                    " (called at {}:{})",
                    itself_file,
                    line.saturating_add(1)
                ));
            }
            entry
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Relationship lists under a presentation policy: concise caps items
/// per kind with an explicit `+N more in JSON` overflow; legacy keeps
/// the historical uncapped lists byte-for-byte.
fn symbol_relationships_section_with_policy(
    context: &SymbolContext,
    policy: &PresentationPolicy,
) -> Option<String> {
    let cap = if policy.concise {
        policy.max_relation_items
    } else {
        usize::MAX
    };
    let overflow = |total: usize| -> String {
        if total > cap {
            format!(", +{} more in JSON", total - cap)
        } else {
            String::new()
        }
    };
    let rel = &context.relationships;
    let mut lines: Vec<String> = Vec::new();
    if let Some(defines) = rel.defines.as_deref().filter(|list| !list.is_empty()) {
        lines.push(format!(
            "- **Defines ({}):** {}",
            defines.len(),
            relation_entries(&defines[..cap.min(defines.len())], true) + &overflow(defines.len())
        ));
    }
    if let Some(implements) = rel.implements.as_deref().filter(|list| !list.is_empty()) {
        lines.push(format!(
            "- **Implements ({}):** {}",
            implements.len(),
            relation_entries(&implements[..cap.min(implements.len())], false)
                + &overflow(implements.len())
        ));
    }
    if let Some(implemented_by) = rel
        .implemented_by
        .as_deref()
        .filter(|list| !list.is_empty())
    {
        lines.push(format!(
            "- **Implemented by ({}):** {}",
            implemented_by.len(),
            relation_entries(&implemented_by[..cap.min(implemented_by.len())], false)
                + &overflow(implemented_by.len())
        ));
    }
    if let Some(extends) = rel.extends.as_deref().filter(|list| !list.is_empty()) {
        lines.push(format!(
            "- **Extends ({}):** {}",
            extends.len(),
            relation_entries(&extends[..cap.min(extends.len())], false) + &overflow(extends.len())
        ));
    }
    if let Some(extended_by) = rel.extended_by.as_deref().filter(|list| !list.is_empty()) {
        lines.push(format!(
            "- **Extended by ({}):** {}",
            extended_by.len(),
            relation_entries(&extended_by[..cap.min(extended_by.len())], false)
                + &overflow(extended_by.len())
        ));
    }
    if let Some(uses) = rel.uses.as_deref().filter(|list| !list.is_empty()) {
        lines.push(format!(
            "- **Uses ({}):** {}",
            uses.len(),
            relation_entries(&uses[..cap.min(uses.len())], false) + &overflow(uses.len())
        ));
    }
    if let Some(used_by) = rel.used_by.as_deref().filter(|list| !list.is_empty()) {
        lines.push(format!(
            "- **Used by ({}):** {}",
            used_by.len(),
            relation_entries(&used_by[..cap.min(used_by.len())], false) + &overflow(used_by.len())
        ));
    }
    if let Some(calls) = rel.calls.as_deref().filter(|list| !list.is_empty()) {
        lines.push(format!(
            "- **Calls ({}):** {}",
            calls.len(),
            call_relation_entries(&calls[..cap.min(calls.len())], &context.file_path)
                + &overflow(calls.len())
        ));
    }
    if let Some(called_by) = rel.called_by.as_deref().filter(|list| !list.is_empty()) {
        let entries = called_by
            .iter()
            .take(cap)
            .map(|(symbol, metadata)| {
                let kind = format!("{:?}", symbol.kind);
                let mut entry = format!("`{}` ({kind})", relationship_citation(symbol));
                if let Some(line) = metadata.as_ref().and_then(|meta| meta.line) {
                    entry.push_str(&format!(
                        " (at {}:{})",
                        symbol.file_path,
                        line.saturating_add(1)
                    ));
                }
                entry
            })
            .collect::<Vec<_>>()
            .join(", ");
        lines.push(format!(
            "- **Called by ({}):** {entries}{}",
            called_by.len(),
            overflow(called_by.len())
        ));
    }
    if lines.is_empty() {
        None
    } else {
        Some(format!("\n## Relationships\n\n{}\n", lines.join("\n")))
    }
}

fn symbol_metadata_line(context: &SymbolContext) -> String {
    let symbol = &context.symbol;
    let mut parts: Vec<String> = Vec::new();
    if let Some(module) = symbol.module_path.as_deref().filter(|m| !m.is_empty()) {
        parts.push(format!("Module: `{module}`"));
    }
    parts.push(format!(
        "lines {}-{}",
        symbol.range.start_line + 1,
        symbol.range.end_line + 1
    ));
    parts.push(format!("Visibility: {:?}", symbol.visibility));
    parts.push(format!("symbol_id:{}", symbol.id.value()));
    parts.join(" · ")
}
/// Quoted lines per doc section; enough to read the answer, not the essay.
const DOC_QUOTE_LINES: usize = 4;
/// Chars per quoted line; a wrapped paragraph line is one sentence's worth.
const DOC_QUOTE_CHARS: usize = 180;

/// The prose lines of one section that carry the question, best first by
/// term count and then in document order.
fn quote_lines(text: &str, terms: &[String]) -> (Vec<String>, usize) {
    let lines: Vec<&str> = text.lines().collect();
    // A markdown heading is the citation, not prose; a preamble section has
    // no leading heading line, so keep its first prose line.
    let skip_heading = lines
        .first()
        .is_some_and(|line| crate::documents::tree::heading_of(line).is_some());
    let candidates: Vec<(usize, usize, String)> = lines
        .into_iter()
        .skip(usize::from(skip_heading))
        .filter(|line| prose_line(line))
        .enumerate()
        .map(|(index, line)| (term_hits(line, terms), index, cap_line(line.trim())))
        .collect();
    let mut best: Vec<&(usize, usize, String)> = candidates.iter().collect();
    best.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    best.truncate(DOC_QUOTE_LINES);
    best.sort_by_key(|(_, index, _)| *index);
    let omitted = candidates.len() - best.len();
    (
        best.into_iter().map(|(_, _, line)| line.clone()).collect(),
        omitted,
    )
}

/// Query terms one line carries, lowercased containment. Presentation
/// only: admission already ran the shared coverage measure.
fn term_hits(line: &str, terms: &[String]) -> usize {
    let lower = line.to_lowercase();
    terms
        .iter()
        .filter(|term| term.len() >= 3 && lower.contains(term.as_str()))
        .count()
}

/// True when a line reads as prose rather than markup scaffolding: table
/// rows, ASCII trees, fences, and separators carry structure the citation
/// already implies and cost the most tokens. Bullets are content.
fn prose_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with("```") {
        return false;
    }
    if trimmed.starts_with("- ") || trimmed.starts_with("* ") {
        return true;
    }
    !trimmed.starts_with("<!--")
        && !trimmed.starts_with(['|', '├', '│', '└', '┌', '>', '#', '=', '-', '*'])
}

/// One quoted line, capped with an ellipsis the reader can see.
fn cap_line(line: &str) -> String {
    if line.chars().count() <= DOC_QUOTE_CHARS {
        return line.to_string();
    }
    let head: String = line.chars().take(DOC_QUOTE_CHARS).collect();
    format!("{}…", head.trim_end())
}

/// Markdown render: answer (with the shared caveat list verbatim),
/// the primary row's source, the rows the body never cited, optional
/// provenance. Default output omits candidate/relationship accounting;
/// `--trace` restores it. Sections appear only when they carry new
/// information; there is no Gaps section — caveats ride inline and
/// every other gap kind stays in `--trace`/JSON.
#[must_use]
pub fn render_markdown(answer: &Answer, trace: bool) -> String {
    render_markdown_with_policy(answer, trace, &PRESENTATION_LEGACY)
}

/// Markdown render under an explicit presentation policy. The legacy
/// policy reproduces the historical bytes; the concise policy applies
/// the bounded shapes. Caveats and served citations are policy-invariant.
#[must_use]
pub fn render_markdown_with_policy(
    answer: &Answer,
    trace: bool,
    policy: &PresentationPolicy,
) -> String {
    let mut out = String::new();
    let deduped = dedup_evidence(&answer.evidence);
    let title = if answer.query.trim().is_empty() {
        "project introduction".to_string()
    } else {
        trim_tokens(&answer.query, 160)
    };
    out.push_str(&format!("# explain: {title}\n"));
    out.push_str("\n## Answer\n\n");
    // Exact twin parity: the one shared caveat owner feeds both twins,
    // unfiltered, in default and trace modes alike.
    let caveats = answer_caveats_with_policy(answer, policy);
    for caveat in &caveats {
        out.push_str(&format!("> Caveat: {caveat}\n"));
    }
    if !caveats.is_empty() {
        out.push('\n');
    }
    let style = row_style(&answer.intent);
    let digest = answer.provenance.body_source == "deterministic digest";
    let single_symbol_lookup =
        answer.scope == "single-symbol" && matches!(style, RowStyle::Lookup | RowStyle::Mechanism);
    let symbol_card = answer
        .investigation
        .symbol_context
        .as_ref()
        .filter(|_| single_symbol_lookup);
    let mut seen_citations: std::collections::HashSet<(&str, &str)> =
        std::collections::HashSet::new();
    let repeated_citation = deduped
        .iter()
        .any(|(item, _)| !seen_citations.insert((item.file.as_str(), item.symbol.as_str())));
    let ambiguity_identity = answer.scope == "multi-symbol"
        && (repeated_citation
            || answer
                .gaps
                .iter()
                .any(|gap| gap.kind == crate::query::GAP_AMBIGUITY));
    if digest {
        let raw_lead = digest_lead(&answer.body);
        let lead = raw_lead.as_ref();
        if let Some(lead) = lead {
            out.push_str(lead);
            out.push_str("\n\n");
        }
        let mut rows = String::new();
        for (index, (item, count)) in deduped.iter().enumerate() {
            rows.push_str(&compact_row_line_with_policy(
                item,
                *count,
                style,
                index == 0,
                policy,
                ambiguity_identity,
            ));
            rows.push('\n');
        }
        if !rows.is_empty() {
            out.push_str(&rows);
            if let Some(context) = symbol_card {
                let metadata = symbol_metadata_line(context);
                if !metadata.is_empty() {
                    out.push_str(&format!("  - {metadata}\n"));
                }
            }
        } else if lead.is_none() && !answer.body.trim().is_empty() {
            out.push_str(answer.body.trim());
            out.push('\n');
        }
    } else {
        out.push_str(answer.body.trim());
        out.push('\n');
    }
    let doc_led =
        !answer.docs.is_empty() && answer.provenance.body_source == "deterministic excerpt";
    let uncited_docs: Vec<_> = answer
        .docs
        .iter()
        .filter(|doc| !doc_led || !answer.body.starts_with(&doc.citation()))
        .cloned()
        .collect();
    let docs_rendered = if trace {
        if policy.concise {
            let shown = &uncited_docs[..uncited_docs.len().min(policy.max_doc_sections)];
            let mut section = docs_section(shown, &answer.terms);
            if uncited_docs.len() > shown.len()
                && let Some(text) = section.as_mut()
            {
                text.push_str(&format!(
                    "\n> {} more documentation section(s) in JSON.\n",
                    uncited_docs.len() - shown.len()
                ));
            }
            section
        } else {
            docs_section(&uncited_docs, &answer.terms)
        }
    } else {
        concise_docs_section_with_policy(&uncited_docs, &answer.terms, policy)
    };
    if let Some(section) = docs_rendered {
        out.push_str(&section);
    }
    let primary = deduped.first().map(|(item, _)| item);
    // A primary row the judge dismissed, beside documentation that does
    // ground the question, would print code that answers nothing: the
    // docs carry the answer, so the code section earns no place.
    let primary_dismissed = primary.is_some_and(|item| {
        !answer.docs.is_empty() && matches!(&item.judge, Some(mark) if mark.label == "irrelevant")
    });
    let show_code = primary.is_some_and(|item| {
        item.snippet.is_some()
            && !primary_dismissed
            && !doc_led
            && if policy.concise {
                // Concise rule: the single-symbol card or a mechanism
                // window; multi-row lookup drops the code block (the
                // snippet stays complete in JSON evidence).
                single_symbol_lookup
                    || (matches!(style, RowStyle::Mechanism)
                        && shows_code_min(item, policy.code_section_min_lines))
            } else {
                match style {
                    RowStyle::Lookup => single_symbol_lookup || shows_code(item),
                    RowStyle::Mechanism => single_symbol_lookup || shows_code(item),
                    RowStyle::Caller | RowStyle::Orientation => false,
                }
            }
    });
    let code = if show_code {
        primary
            .and_then(|item| concise_code_section_with_policy(item, policy, single_symbol_lookup))
    } else {
        None
    };
    if let Some(section) = &code {
        out.push_str(section);
    }
    if let Some(context) = symbol_card
        && let Some(section) = symbol_relationships_section_with_policy(context, policy)
    {
        out.push_str(&section);
    }
    if !digest {
        let primary_id = primary.map(|item| item.symbol_id);
        let docs_terms = crate::explain::docs::required_terms(&answer.query);
        let docs_maximally_qualified = answer
            .docs
            .iter()
            .any(|doc| crate::explain::docs::qualifies(doc, &docs_terms));
        let suppress_irrelevant_related = policy.concise
            && policy.docs_lead_suppresses_related
            && doc_led
            && docs_maximally_qualified;
        let mut related: Vec<&(EvidenceItem, usize)> = Vec::new();
        for entry in &deduped {
            let (item, _) = entry;
            if suppress_irrelevant_related
                && matches!(&item.judge, Some(mark) if mark.label == "irrelevant")
            {
                continue;
            }
            let unique_symbol = deduped
                .iter()
                .filter(|(other, _)| other.symbol == item.symbol)
                .count()
                == 1;
            // The Code section already showed this row's source; listing it
            // again would repeat the citation for nothing.
            if code.is_some() && primary_id == Some(item.symbol_id) {
                continue;
            }
            if body_cites(&answer.body, item, unique_symbol) {
                continue;
            }
            related.push(entry);
        }
        if !related.is_empty() {
            out.push_str("\n## Related\n\n");
            for (item, count) in &related {
                let primary_row = Some(item.symbol_id) == primary_id && !related.is_empty();
                out.push_str(&compact_row_line_with_policy(
                    item,
                    *count,
                    style,
                    primary_row,
                    policy,
                    ambiguity_identity,
                ));
                out.push('\n');
            }
        }
    }
    let mut heading = false;
    let mut shown_neighbors = 0;
    let neighbors = answer
        .investigation
        .targets
        .iter()
        .map(|target| target.neighbors.len())
        .sum::<usize>();
    if trace {
        for target in &answer.investigation.targets {
            if target.neighbors.is_empty()
                || !answer
                    .evidence
                    .iter()
                    .any(|item| item.symbol_id == target.symbol_id)
            {
                continue;
            }
            if !heading {
                out.push_str("\n## Indexed relationships\n\n");
                heading = true;
            }
            out.push_str(&format!("- `{}`:\n", target.citation));
            for neighbor in target.neighbors.iter().take(policy.max_neighbors) {
                out.push_str(&format!(
                    "  - {:?}: `{}`\n",
                    neighbor.relation, neighbor.citation
                ));
                shown_neighbors += 1;
            }
            let shown_sites = target.call_sites.iter().take(policy.max_call_sites).count();
            for site in target.call_sites.iter().take(shown_sites) {
                out.push_str(&format!(
                    "  - Verified call site: `{}` (line {}) — `{}`\n",
                    site.citation, site.line, site.text
                ));
            }
            if target.call_sites.len() > shown_sites {
                out.push_str(&format!(
                    "  - … {} call site(s) omitted; see JSON.\n",
                    target.call_sites.len() - shown_sites
                ));
            }
        }
        if neighbors > shown_neighbors {
            out.push_str(&format!(
                "\n> {} neighborhood row(s) omitted; see JSON.\n",
                neighbors - shown_neighbors
            ));
        }
    }
    let omitted_candidates = answer.investigation.selection.trimmed_record_ids.len();
    if trace && omitted_candidates > 0 {
        out.push_str(&format!("\n> {omitted_candidates} ranked candidate(s) exceed the serving limit; see JSON or use `--limit`.\n"));
    }
    let acquisition_omitted = answer
        .investigation
        .omitted_candidates
        .iter()
        .filter(|candidate| candidate.phase == "acquisition-cap")
        .count();
    if trace && acquisition_omitted > 0 {
        out.push_str(&format!("\n> {acquisition_omitted} resolved candidate(s) were not live-verified because of the acquisition cap; see JSON.\n"));
    }
    if trace {
        let provenance = &answer.provenance;
        out.push_str("\n## Provenance\n\n");
        out.push_str(&format!(
            "- intent: {} ({:.2}) · domain: {} · scope: {}\n",
            answer.intent, answer.confidence, answer.domain, answer.scope
        ));
        if !answer.planned_searches.is_empty() {
            out.push_str(&format!(
                "- planned: {}\n",
                answer.planned_searches.join(", ")
            ));
        }
        out.push_str(&format!("- route: {}\n", provenance.route));
        let investigation = &answer.investigation;
        if investigation.deadline_ms > 0 {
            out.push_str(&format!(
                "- investigation: {} · {} acquisition call(s) · {} ms of {} ms\n",
                investigation.rounds.join(" → "),
                investigation.acquisition_calls,
                investigation.elapsed_ms,
                investigation.deadline_ms,
            ));
            if !investigation.references.is_empty() {
                out.push_str(&format!(
                    "- references tried: {}\n",
                    investigation.references.join(", ")
                ));
            }
            if let Some(analyst) = &investigation.analyst {
                out.push_str(&format!(
                    "- analyst: {}@{} (sent {} chars, redacted: {})\n",
                    analyst.audit.model,
                    analyst.audit.host,
                    analyst.audit.sent_chars,
                    analyst.audit.redacted
                ));
                if let Some(hypothesis) = &analyst.hypothesis {
                    out.push_str(&format!(
                        "- analyst hypothesis: {:?} · {:?} · {:?}\n",
                        hypothesis.nature, hypothesis.operation, hypothesis.question
                    ));
                }
            }
            for candidate in &investigation.omitted_candidates {
                out.push_str(&format!(
                    "- not served: `{}` ({}, {}; {}; {})\n",
                    candidate.citation,
                    candidate.kind,
                    candidate.freshness,
                    candidate.phase,
                    candidate.reason
                ));
            }
            let mut leads_shown = 0usize;
            let mut leads_omitted = 0usize;
            for candidate in &investigation.document_candidates {
                if !answer
                    .docs
                    .iter()
                    .any(|doc| doc.file == candidate.file && doc.heading == candidate.heading)
                {
                    if leads_shown < policy.max_capability_branches_trace {
                        out.push_str(&format!(
                            "- document lead not served: `{}`\n",
                            candidate.citation()
                        ));
                        leads_shown += 1;
                    } else {
                        leads_omitted += 1;
                    }
                }
            }
            if leads_omitted > 0 {
                out.push_str(&format!(
                    "- document leads not listed: {leads_omitted} (see JSON)\n"
                ));
            }
        }
        if let Some(loop_report) = &investigation.loop_report {
            out.push_str(&format!(
                "- loop: {} ({}) · {}/{} rounds · chars {:?}\n",
                loop_report.decision,
                loop_report.reason,
                loop_report.rounds_used,
                loop_report.max_rounds,
                loop_report.chars_per_round
            ));
            if !loop_report.rounds.is_empty() {
                let summary: Vec<String> = loop_report
                    .rounds
                    .iter()
                    .map(|round| {
                        format!(
                            "r{}[{}]+{}r/+{}d",
                            round.round,
                            round
                                .actions
                                .iter()
                                .map(|action| action.as_str())
                                .collect::<Vec<_>>()
                                .join(","),
                            round.rows_added,
                            round.docs_added
                        )
                    })
                    .collect();
                out.push_str(&format!("- loop rounds: {}\n", summary.join(" ")));
            }
        }
        out.push_str(&format!("- body: {}\n", provenance.body_source));
        out.push_str(&format!("- judge: {}\n", provenance.auth));
        out.push_str(&format!(
            "- judged: {} of {} served\n",
            provenance.judged,
            answer.evidence.len()
        ));
        if !provenance.rungs.is_empty() {
            out.push_str(&format!("- rungs: {}\n", rung_tally(&provenance.rungs)));
        }
        // Every gap kind, including the ones too internal for inline
        // caveats: trace is where suppressed kinds stay diagnosable.
        let mut gap_kinds: Vec<String> = answer.gaps.iter().map(|gap| gap.kind.clone()).collect();
        for item in &answer.evidence {
            gap_kinds.extend(item.gaps.iter().map(|gap| gap.kind.clone()));
        }
        if !gap_kinds.is_empty() {
            out.push_str(&format!("- gaps: {}\n", rung_tally(&gap_kinds)));
        }
        for gap in &answer.gaps {
            out.push_str(&format!("  - {}: {}\n", gap.kind, gap.detail));
        }
        if provenance.degraded {
            out.push_str("- degraded: served deterministic order\n");
        }
        let identity = &provenance.model_identity;
        let status = identity.status(&provenance.body_source);
        if let Some(model) = &provenance.model {
            out.push_str(&format!(
                "- model: {}@{} (status: {}; sent {} chars, redacted: {})\n",
                identity.model, identity.host, status, model.sent_chars, model.redacted
            ));
        } else {
            out.push_str(&format!(
                "- model: {}@{} (status: {}; no served-synthesis audit)\n",
                identity.model, identity.host, status
            ));
        }
        if provenance.reranked {
            out.push_str("- reranked: chat ordered the served rows (positions only, keep-all)\n");
        }
        if !provenance.followup.is_empty() {
            out.push_str(&format!(
                "- followup terms: {}{}\n",
                provenance.followup.join(", "),
                if provenance.interpreted {
                    " (fresh this run)"
                } else {
                    " (from cache)"
                }
            ));
        }
    }
    // A next step only where one exists: an empty answer and a pool the
    // judge dismissed are the two states a reader can act on. Anything
    // else would be advice attached to an answer that already worked.
    if answer.scope == "none" {
        out.push_str("\n---\n");
        out.push_str("Guidance: no verified evidence met the question within the indexed workspace and configured documentation. Try a qualified name or check whether the relevant files are in scope.\n");
    } else if answer.docs.is_empty() && answer.gaps.iter().any(|gap| gap.kind == "no-relevant-hit")
    {
        out.push_str("\n---\n");
        out.push_str("Guidance: nothing served was judged relevant; narrow with a symbol name, a file path, or a documentation heading.\n");
    }
    out
}

/// Maximum omitted-candidate identities kept in the compact default JSON
/// audit; `omitted_summary` carries the full total and reason counts while
/// `--trace` restores every entry.
pub const EXPLAIN_JSON_OMITTED_CAP: usize = 8;

/// Aggregate duplicate judgment audits by their identity tuple, keeping
/// first-appearance order and an explicit count per group.
fn aggregate_judgment_audits(
    audits: &[fluent_grounding::grounded::JudgmentAudit],
) -> Vec<serde_json::Value> {
    let mut groups: Vec<(serde_json::Value, usize)> = Vec::new();
    for audit in audits {
        let key = serde_json::json!({
            "point": audit.point,
            "version": audit.version,
            "model": audit.model,
            "fingerprint": audit.fingerprint,
            "rung": audit.rung,
            "degraded": audit.degraded,
        });
        if let Some((_, count)) = groups.iter_mut().find(|(existing, _)| *existing == key) {
            *count += 1;
        } else {
            groups.push((key, 1));
        }
    }
    groups
        .into_iter()
        .map(|(mut key, count)| {
            if let Some(object) = key.as_object_mut() {
                object.insert("count".to_string(), serde_json::json!(count));
            }
            key
        })
        .collect()
}

/// Compact investigation projection: bounded omitted candidates with an
/// explicit total/reason summary, aggregated judgment audits, and deduped
/// selection id lists. Served evidence/docs/gaps/provenance are untouched;
/// `--trace` bypasses this and emits the full audit.
fn compact_investigation_json(answer: &Answer) -> serde_json::Value {
    let investigation = &answer.investigation;
    let mut value = serde_json::to_value(investigation).unwrap_or(serde_json::Value::Null);
    let Some(object) = value.as_object_mut() else {
        return value;
    };
    object.insert(
        "judgments".to_string(),
        serde_json::Value::Array(aggregate_judgment_audits(&investigation.judgments)),
    );
    let omitted = &investigation.omitted_candidates;
    let shown = &omitted[..omitted.len().min(EXPLAIN_JSON_OMITTED_CAP)];
    let mut by_reason: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    for candidate in omitted {
        *by_reason.entry(candidate.reason).or_insert(0) += 1;
    }
    object.insert(
        "omitted_candidates".to_string(),
        serde_json::to_value(shown).unwrap_or(serde_json::Value::Null),
    );
    object.insert(
        "omitted_summary".to_string(),
        serde_json::json!({
            "total": omitted.len(),
            "shown": shown.len(),
            "cap": EXPLAIN_JSON_OMITTED_CAP,
            "by_reason": by_reason,
        }),
    );
    let omitted_ids: std::collections::HashSet<&str> = omitted
        .iter()
        .map(|candidate| candidate.evidence_id.as_str())
        .collect();
    if let Some(selection) = object
        .get_mut("selection")
        .and_then(serde_json::Value::as_object_mut)
    {
        let deduped = |ids: &[fluent_grounding::grounded::EvidenceId], drop_omitted: bool| {
            let mut seen = std::collections::HashSet::new();
            ids.iter()
                .filter_map(|id| {
                    let id = id.as_str();
                    if (drop_omitted && omitted_ids.contains(id)) || !seen.insert(id.to_string()) {
                        None
                    } else {
                        Some(id.to_string())
                    }
                })
                .collect::<Vec<_>>()
        };
        selection.insert(
            "trimmed_record_ids".to_string(),
            serde_json::to_value(deduped(&investigation.selection.trimmed_record_ids, true))
                .unwrap_or(serde_json::Value::Null),
        );
        selection.insert(
            "trimmed_doc_ids".to_string(),
            serde_json::to_value(deduped(&investigation.selection.trimmed_doc_ids, false))
                .unwrap_or(serde_json::Value::Null),
        );
        selection.insert(
            "dropped_record_ids".to_string(),
            serde_json::to_value(deduped(&investigation.selection.dropped_record_ids, false))
                .unwrap_or(serde_json::Value::Null),
        );
        selection.insert(
            "dropped_doc_ids".to_string(),
            serde_json::to_value(deduped(&investigation.selection.dropped_doc_ids, false))
                .unwrap_or(serde_json::Value::Null),
        );
    }
    value
}

/// JSON render of the answer; same rows as the Markdown twin.
#[must_use]
pub fn render_answer_json(answer: &Answer) -> serde_json::Value {
    render_answer_json_with_policy_and_trace(answer, &PRESENTATION_LEGACY, false)
}

/// JSON render with an explicit trace flag under the legacy policy.
#[must_use]
pub fn render_answer_json_with_trace(answer: &Answer, trace: bool) -> serde_json::Value {
    render_answer_json_with_policy_and_trace(answer, &PRESENTATION_LEGACY, trace)
}

/// JSON render under an explicit presentation policy; caveats share the
/// Markdown twin's one owner.
#[must_use]
pub fn render_answer_json_with_policy(
    answer: &Answer,
    policy: &PresentationPolicy,
) -> serde_json::Value {
    render_answer_json_with_policy_and_trace(answer, policy, false)
}

/// Trace-aware JSON render under an explicit presentation policy. The
/// compact audit projection applies only to non-trace default output;
/// `--trace` and every gate-off policy preserve the full audit bytes.
#[must_use]
pub fn render_answer_json_with_policy_and_trace(
    answer: &Answer,
    policy: &PresentationPolicy,
    trace: bool,
) -> serde_json::Value {
    // Round at the choke point: f32 widens to nine digits in JSON.
    let confidence = (f64::from(answer.confidence) * 100.0).round() / 100.0;
    // A JSON consumer never sees the Markdown caveats, and the gaps array
    // is metadata most orchestrators never read. When model prose is
    // served over an abstained pool on the strength of documentation
    // alone, the measured doubt travels in the answer text itself, in the
    // scorer's own abstention vocabulary. Digest, card, and listing bodies
    // need no marker: their abstention verdict follows from `body` alone.
    // Pure rendering: no I/O, no model, nothing persisted.
    let body = if answer.provenance.doctrine.abstained
        && !answer.docs.is_empty()
        && answer.provenance.body_source == "chat synthesis"
    {
        format!("> Caveat: {DOCS_ONLY_GROUNDING_CAVEAT}\n\n{}", answer.body)
    } else {
        answer.body.clone()
    };
    let caveats = answer_caveats_with_policy(answer, policy);
    let evidence: Vec<serde_json::Value> = answer
        .evidence
        .iter()
        .map(|item| {
            let (relevance, rung) = match &item.judge {
                Some(mark) => (
                    serde_json::json!({"label": mark.label, "confidence": mark.confidence}),
                    mark.rung.clone(),
                ),
                None => (serde_json::Value::Null, "deterministic".to_string()),
            };
            serde_json::json!({
                "file": item.file,
                "symbol": item.symbol,
                "symbol_id": item.symbol_id,
                "kind": item.kind,
                "citation": crate::query::citation_label(&item.file, &item.symbol),
                "signature": item.signature,
                "docstring": item.doc,
                "freshness": item.freshness.as_str(),
                "relevance": relevance,
                "rung": rung,
                "domain": item.domain,
                "callers": item.callers,
                "callees": item.callees,
                "snippet": item.snippet.as_ref().map(|snippet| serde_json::json!({
                    "text": snippet.text,
                    "start_line": snippet.start_line,
                    "end_line": snippet.end_line,
                    "total_lines": snippet.total_lines,
                    "truncated": snippet.truncated,
                    "reanchored": snippet.reanchored,
                })),
                "usage": item.usage.iter().map(|site| serde_json::json!({
                    "file": site.file,
                    "symbol": site.symbol,
                    "line": site.line,
                    "text": site.text,
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    // Row gaps ride with their rows in Markdown; the twin folds them flat.
    let mut all_gaps: Vec<serde_json::Value> = answer
        .gaps
        .iter()
        .map(|gap| serde_json::json!({"kind": gap.kind, "detail": gap.detail}))
        .collect();
    for item in &answer.evidence {
        for gap in &item.gaps {
            all_gaps.push(serde_json::json!({"kind": gap.kind, "detail": gap.detail}));
        }
    }
    let investigation = if policy.compact_audit_json && !trace {
        compact_investigation_json(answer)
    } else {
        serde_json::to_value(&answer.investigation).unwrap_or(serde_json::Value::Null)
    };
    serde_json::json!({
        "query": answer.query,
        "intent": answer.intent,
        "confidence": confidence,
        "subject": answer.subject,
        "terms": answer.terms,
        "domain": answer.domain,
        "scope": answer.scope,
        "planned_searches": answer.planned_searches,
        "answer": body,
        "caveats": caveats,
        "answer_confidence": {
            "value": serde_json::Value::Null,
            "source": "classification_provenance",
            "calibrated": false,
            "contract": "No calibrated answer-level correctness probability is emitted here; the existing `confidence` field is intent/classification provenance, not a correctness score.",
        },
        "evidence": evidence,
        "investigation": investigation,
        "docs": answer
            .docs
            .iter()
            .map(|doc| {
                let mut value = serde_json::json!({
                    "file": doc.file,
                    "heading": doc.heading,
                    "heading_path": doc.heading_path,
                    "citation": doc.citation(),
                    "start_line": doc.start_line,
                    "end_line": doc.end_line,
                    "total_lines": doc.total_lines,
                    "truncated": doc.truncated,
                    "coverage": doc.coverage,
                    "store_verified": doc.store_verified,
                    "text": doc.text,
                });
                if let Some(object) = value.as_object_mut() {
                    if policy.docs_admission_diagnostics {
                        object.insert(
                            "heading_hit".to_string(),
                            serde_json::json!(doc.heading_hit),
                        );
                        object.insert(
                            "heading_focus".to_string(),
                            serde_json::json!(doc.heading_focus),
                        );
                    }
                    if let Some(branch) = &doc.branch {
                        object.insert(
                            "branch".to_string(),
                            serde_json::to_value(branch).unwrap_or(serde_json::Value::Null),
                        );
                    }
                }
                value
            })
            .collect::<Vec<_>>(),
        "gaps": all_gaps,
        "provenance": {
            "route": answer.provenance.route,
            "body": answer.provenance.body_source,
            "judge": answer.provenance.auth,
            "judged": answer.provenance.judged,
            "served": evidence.len(),
            "rungs": answer.provenance.rungs,
            "degraded": answer.provenance.degraded,
            "reranked": answer.provenance.reranked,
            "followup": answer.provenance.followup,
            "interpreted": answer.provenance.interpreted,
            "doctrine": {
                "abstained": answer.provenance.doctrine.abstained,
                "reasons": answer.provenance.doctrine.reasons,
            },
            "row_labels": answer.provenance.row_labels,
            "substantiation": {
                "kind": answer.provenance.substantiation.kind(),
                "reasons": answer.provenance.substantiation.reasons(),
            },
            "model": answer.provenance.model_identity.model,
            "model_host": answer.provenance.model_identity.host,
            "model_fingerprint": answer.provenance.model_identity.fingerprint,
            "model_status": answer.provenance.model_identity.status(&answer.provenance.body_source),
            "model_audit": answer.provenance.model.as_ref().map(|model| serde_json::json!({
                "model": model.model,
                "host": model.host,
                "fingerprint": model.fingerprint,
                "sent_chars": model.sent_chars,
                "redacted": model.redacted,
            })),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caveat_dedupe_keeps_first_occurrence_only() {
        let deduped = dedupe_preserve_order(vec![
            "one".to_string(),
            "two".to_string(),
            "one".to_string(),
        ]);
        assert_eq!(deduped, vec!["one".to_string(), "two".to_string()]);
    }

    #[test]
    fn purpose_headings_are_recognised() {
        assert!(is_purpose_heading("file purpose"));
        assert!(is_purpose_heading("directory purpose"));
        assert!(is_purpose_heading("crate purpose"));
        assert!(!is_purpose_heading("Scheduling contract"));
    }
}
