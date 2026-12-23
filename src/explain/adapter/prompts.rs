//! Shared Codanna prompt wording and projection.
//!
//! Single home for the native prompt bytes: system prompts, rerank
//! listing, two-section interpret parsing/grounding, and the evidence
//! row renderer. Native wrappers (`synthesize`, `interpret`) call these
//! builders so serving bytes cannot drift; the adapter
//! [`CodannaPromptProjection`] serves the same wording through the
//! generic [`ChatPromptProjection`] seam (normalized to the generic
//! single-message envelope — same sentences, one message).
//!
//! Packing, digest, transport, citation audit, and reply guards stay with
//! the shared kernels; this module owns wording only.

use crate::explain::docs::DocSection;
use crate::explain::evidence::EvidenceItem;
use crate::explain::synthesize::{EXPLAIN_DOC_BUDGET_CHARS, EXPLAIN_EVIDENCE_BUDGET_CHARS};

/// System prompt for synthesis: evidence-only cited prose.
pub const SYNTHESIS_SYSTEM: &str = "You explain code from the shown evidence only. Reply in Markdown only: the direct answer in one or two sentences, then at most three bullets that add facts the lead did not. Never restate the lead in a bullet. Omit rows that do not answer the question. Every claim ends with the bracketed evidence key it rests on, exactly as shown in the evidence (for example `[src/foo.rs :: bar]` or `[README.md :: Heading]`); a reply with no such key is discarded. Never add a line about what the evidence lacks — the caller reports gaps itself. Never invent names, APIs, or behavior. Never emit tool calls, bracket commands, bash, or function-call syntax.";

/// System prompt for keep-all rerank: positions only.
pub const RERANK_SYSTEM: &str = "You rank code search results. Reply with ONLY a comma-separated list of the given numbers, most relevant first. No other text.";

/// System prompt for interpretation rescue: two labeled verbatim sections.
pub const INTERPRET_SYSTEM: &str = "You expand a failed code search. Reply with EXACTLY two labeled sections and no other text. Section IDENTIFIERS: a comma-separated list of single code identifiers drawn VERBATIM from the Code context below. Section PHRASES: a comma-separated list of short phrases drawn VERBATIM from the Project context below. Ledger lines orient the choice and must never be emitted as terms. Example:\nIDENTIFIERS: foo_bar, BazQux\nPHRASES: hot reload, index watcher";

/// Weak-row listing for rescue context: native follow-up shape (no
/// index, no freshness), so orientation terms ground verbatim.
#[must_use]
pub fn weak_rows_listing(items: &[EvidenceItem]) -> String {
    let mut out = String::new();
    for item in items {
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
        out.push_str(&format!(
            "{} :: {} — {} [judge: {} ({})]\n",
            item.file, item.symbol, head, label, rung
        ));
    }
    out
}

/// Rerank listing over served rows: positions with citation identity and
/// deterministic signals (judge label, rung, freshness) so the model
/// orchestrates them instead of guessing from names alone.
#[must_use]
pub fn rerank_listing(items: &[EvidenceItem]) -> String {
    let mut listing = String::new();
    for (index, item) in items.iter().enumerate() {
        let head = item
            .signature
            .lines()
            .next()
            .filter(|line| !line.trim().is_empty())
            .map(str::trim)
            .unwrap_or_else(|| {
                item.doc
                    .lines()
                    .next()
                    .map(str::trim)
                    .unwrap_or("(no summary indexed)")
            });
        let (label, rung) = match &item.judge {
            Some(mark) => (mark.label.as_str(), mark.rung.as_str()),
            None => ("unjudged", "deterministic"),
        };
        listing.push_str(&format!(
            "{}. `{} :: {}` — {} [judge: {}, rung: {}, {}]\n",
            index + 1,
            item.file,
            item.symbol,
            head,
            label,
            rung,
            item.freshness.as_str()
        ));
    }
    listing
}

/// Rerank user message: intent-scoped relevance over the listing, capped
/// to the evidence budget like serving.
#[must_use]
pub fn rerank_user_message(query: &str, intent_label: &str, listing: &str) -> String {
    crate::decision::truncate_excerpt(
        &format!(
            "Question: {query}\nIntent: {intent_label}\nResults:\n{listing}\nRank all numbers by relevance to the intent."
        ),
        EXPLAIN_EVIDENCE_BUDGET_CHARS,
    )
}

/// Interpret user message: question plus context, capped like serving.
#[must_use]
pub fn interpret_user_message(query: &str, context: &str) -> String {
    crate::decision::truncate_excerpt(
        &format!("Question: {query}\n\nContext:\n{context}\n\nList search terms."),
        EXPLAIN_EVIDENCE_BUDGET_CHARS,
    )
}

/// User message over packed evidence and docs blocks.
#[must_use]
pub fn synthesis_user_message(
    query: &str,
    intent_label: &str,
    scope: &str,
    domain: &str,
    evidence_text: &str,
    docs_text: &str,
) -> String {
    let mut body =
        crate::explain::synthesize::user_message(query, intent_label, scope, domain, evidence_text);
    if !docs_text.is_empty() {
        body.push_str(&format!("\n\nDocs:\n{docs_text}"));
    }
    body
}

/// Docs budget for governed chat packing (mirrors serving).
pub const DOC_BUDGET_CHARS: usize = EXPLAIN_DOC_BUDGET_CHARS;

/// Adapter prompt projection: native wording through the generic seam.
///
/// Built per request (query/intent/scope/domain travel with it); the
/// engine holds it behind `Arc`. Envelope is the generic single-message
/// shape; every sentence comes from the shared builders above.
pub struct CodannaPromptProjection {
    query: String,
    intent_label: String,
    scope: String,
    domain: String,
    branch_context: Option<String>,
}

impl CodannaPromptProjection {
    /// Build for one request from its presentation facts.
    #[must_use]
    pub fn new(query: String, intent_label: String, scope: String, domain: String) -> Self {
        Self {
            query,
            intent_label,
            scope,
            domain,
            branch_context: None,
        }
    }

    /// Attach bounded branch outline context; empty input leaves prompt
    /// bytes unchanged.
    #[must_use]
    pub fn with_branch_context(mut self, branch_context: impl Into<String>) -> Self {
        let context = branch_context.into();
        let trimmed = context.trim();
        self.branch_context = (!trimmed.is_empty()).then(|| trimmed.to_string());
        self
    }

    /// Bounded branch outline context attached to this projection, if any.
    #[must_use]
    pub fn branch_context(&self) -> Option<&str> {
        self.branch_context.as_deref()
    }

    /// Question text this projection was built for.
    #[must_use]
    pub fn query(&self) -> &str {
        &self.query
    }

    /// Intent label this projection was built for.
    #[must_use]
    pub fn intent_label(&self) -> &str {
        &self.intent_label
    }

    /// Serving scope label this projection was built for.
    #[must_use]
    pub fn scope(&self) -> &str {
        &self.scope
    }

    /// Query domain this projection was built for.
    #[must_use]
    pub fn domain(&self) -> &str {
        &self.domain
    }
}

impl fluent_grounding::grounded::ChatPromptProjection for CodannaPromptProjection {
    fn interpret_prompt(&self, context: &str) -> String {
        let context = match &self.branch_context {
            Some(branch) => format!("{context}\n\nBranches:\n{branch}"),
            None => context.to_string(),
        };
        format!(
            "{INTERPRET_SYSTEM}\n\n{}",
            interpret_user_message(&self.query, &context)
        )
    }

    fn rerank_prompt(&self, records: &[fluent_grounding::grounded::EvidenceRecord]) -> String {
        let items: Vec<EvidenceItem> = records
            .iter()
            .map(|record| {
                crate::explain::adapter::payload::CodannaPayloadCodec::item_for_rank(record)
            })
            .collect();
        format!(
            "{RERANK_SYSTEM}\n\n{}",
            rerank_user_message(&self.query, &self.intent_label, &rerank_listing(&items))
        )
    }

    fn parse_rerank_reply(&self, reply: &str, len: usize) -> Option<Vec<usize>> {
        // Codanna listings are 1-based and the native parsers define
        // the reply dialect (full permutation, then shape-pure partial
        // with tail extension) — the same code the native rerank path
        // uses, so generic-served replies parse exactly like native.
        crate::explain::synthesize::parse_ranking(reply, len)
            .or_else(|| crate::explain::synthesize::parse_ranking_partial(reply, len))
    }

    fn evidence_view(
        &self,
        record: &fluent_grounding::grounded::EvidenceRecord,
    ) -> (String, String, String) {
        let item = crate::explain::adapter::payload::CodannaPayloadCodec::item_for_rank(record);
        (
            record.id.0.clone(),
            record.citation.key.clone(),
            crate::explain::synthesize::item_prompt_text(&item),
        )
    }

    fn doc_view(&self, doc: &fluent_grounding::grounded::DocRecord) -> (String, String, String) {
        (doc.id.0.clone(), doc.citation.key.clone(), doc.text.clone())
    }

    fn synthesis_prompt(&self, evidence_text: &str, docs_text: &str) -> String {
        let mut body = synthesis_user_message(
            &self.query,
            &self.intent_label,
            &self.scope,
            &self.domain,
            evidence_text,
            docs_text,
        );
        if let Some(branch) = &self.branch_context {
            body.push_str(&format!("\n\nBranches:\n{branch}"));
        }
        format!("{SYNTHESIS_SYSTEM}\n\n{body}")
    }
}

/// Split a two-section interpretation reply into `(identifiers, phrases)`.
/// Shared section codec: native `interpret_live` and adapter consumers
/// read the same sections.
#[must_use]
pub fn split_reply_sections(reply: &str) -> (String, String) {
    crate::explain::synthesize::split_sections(reply)
}

/// Ground identifier terms verbatim against a code corpus.
/// Shared verbatim rule: native rescue and adapter interpretation ground
/// through this one helper.
#[must_use]
pub fn ground_identifiers(reply_section: &str, code_context: &str) -> Vec<String> {
    crate::explain::interpret::ground_terms(reply_section, code_context)
}

/// Ground phrase terms verbatim against a docs corpus. Shared with native
/// rescue; same helper, same cap.
#[must_use]
pub fn ground_doc_phrases(reply_section: &str, docs_context: &str) -> Vec<String> {
    crate::explain::interpret::ground_phrases(reply_section, docs_context)
}

/// Render one evidence row for the prompt. Shared with native packing so
/// the adapter can never describe a row the native path would not show.
#[must_use]
pub fn render_evidence_row(item: &EvidenceItem) -> String {
    crate::explain::synthesize::item_prompt_text(item)
}

/// Render one doc section for the prompt (citation identity first).
#[must_use]
pub fn render_doc_view(doc: &DocSection) -> String {
    format!("{} :: {}\n{}", doc.file, doc.heading, doc.text)
}
