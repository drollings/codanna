//! Codanna prompt wording, presentation facts, and message composition.
//!
//! Single home for the native prompt bytes: system prompts, per-request
//! [`PromptFacts`], synthesis/interpretation presentations, evidence/doc
//! unit builders, rerank listing, and weak-row rescue context. Packing,
//! transport, citation audit, and reply guards stay with the shared
//! kernels; this module owns wording and message composition only.

use crate::explain::docs::DocSection;
use crate::explain::evidence::EvidenceItem;
use crate::explain::synthesize::EXPLAIN_EVIDENCE_BUDGET_CHARS;

/// Lines of a row's own source shown to the model.
pub const EXPLAIN_PROMPT_SNIPPET_LINES: usize = 14;
/// Char cap for that source head.
pub const EXPLAIN_PROMPT_SNIPPET_CHARS: usize = 800;
/// Question display cap for one prompt; the model sees the capped question,
/// the full question stays in provenance.
pub const EXPLAIN_QUESTION_CHARS: usize = 500;

/// System prompt for synthesis: evidence-only cited prose.
pub const SYNTHESIS_SYSTEM: &str = "You explain code from the shown evidence only. Reply in Markdown only: the direct answer in one or two sentences, then at most three bullets that add facts the lead did not. Never restate the lead in a bullet. Omit rows that do not answer the question. Every claim ends with the bracketed evidence key it rests on, exactly as shown in the evidence (for example `[src/foo.rs :: bar]` or `[README.md :: Heading]`); a reply with no such key is discarded. Never add a line about what the evidence lacks — the caller reports gaps itself. Never invent names, APIs, or behavior. Never emit tool calls, bracket commands, bash, or function-call syntax.";

/// Render one evidence row for the synthesis prompt.
///
/// The citation identity heads the row; judge, signature, doc head, source
/// snippet, and named edges follow when present. Shared by the live prompt
/// composition and the legacy packing/rendering helpers during transition.
#[must_use]
pub fn item_prompt_text(item: &EvidenceItem) -> String {
    let mut out = format!(
        "[{} :: {}] ({}, {})",
        item.file,
        item.symbol,
        item.kind,
        item.freshness.as_str()
    );
    if let Some(mark) = &item.judge {
        out.push_str(&format!("\njudge: {} ({})", mark.label, mark.rung));
    }
    if !item.signature.is_empty() {
        out.push('\n');
        out.push_str(&item.signature);
    }
    if !item.doc.is_empty() {
        let head: Vec<&str> = item.doc.lines().take(3).collect();
        out.push('\n');
        out.push_str(&head.join("\n"));
    }
    if let Some(snippet) = &item.snippet {
        let head: Vec<&str> = snippet
            .text
            .lines()
            .take(EXPLAIN_PROMPT_SNIPPET_LINES)
            .collect();
        out.push_str("\nsource:\n");
        out.push_str(&crate::decision::truncate_excerpt(
            &head.join("\n"),
            EXPLAIN_PROMPT_SNIPPET_CHARS,
        ));
    }
    // Edge direction is named, not implied: a flat name list is what makes
    // a model report callees as callers.
    if !item.callers.is_empty() {
        out.push_str(&format!(
            "\ncalled by (these symbols call this one): {}",
            item.callers.join(", ")
        ));
    }
    if !item.callees.is_empty() {
        out.push_str(&format!(
            "\ncalls (this symbol calls these): {}",
            item.callees.join(", ")
        ));
    }
    if !item.usage.is_empty() {
        for site in &item.usage {
            out.push_str(&format!(
                "\ncall site: {} line {}: {}",
                crate::query::citation_label(&site.file, &site.symbol),
                site.line,
                site.text
            ));
        }
    }
    out
}

/// Build the synthesis user message without truncation. Compose guarantees
/// the inputs already fit jointly under the transport budget with whole
/// records only; this assembly never cuts.
#[must_use]
pub fn user_message(
    query: &str,
    intent_label: &str,
    scope: &str,
    domain: &str,
    evidence_text: &str,
) -> String {
    format!(
        "Question: {query}\nIntent: {intent_label}\nScope: {scope}\nDomain: {domain}\n\nEvidence:\n{evidence_text}\n\nAnswer in Markdown: the direct answer first, then at most three bullets that add new facts, each ending with its bracketed evidence key."
    )
}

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

/// Interpret user message: question plus context, capped like serving.
#[must_use]
pub fn interpret_user_message(query: &str, context: &str) -> String {
    crate::decision::truncate_excerpt(
        &format!("Question: {query}\n\nContext:\n{context}\n\nList search terms."),
        EXPLAIN_EVIDENCE_BUDGET_CHARS,
    )
}

/// Per-request presentation facts shared by the live chat stage and its
/// prompt presentations. Branch context is trimmed; empty input leaves
/// prompt bytes unchanged.
#[derive(Debug, Clone)]
pub struct PromptFacts {
    query: String,
    intent_label: String,
    scope: String,
    domain: String,
    branch_context: Option<String>,
}

impl PromptFacts {
    /// Build for one request from its presentation facts.
    #[must_use]
    pub fn new(
        query: impl Into<String>,
        intent_label: impl Into<String>,
        scope: impl Into<String>,
        domain: impl Into<String>,
    ) -> Self {
        Self {
            query: query.into(),
            intent_label: intent_label.into(),
            scope: scope.into(),
            domain: domain.into(),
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

    /// Bounded branch outline context attached to this request, if any.
    #[must_use]
    pub fn branch_context(&self) -> Option<&str> {
        self.branch_context.as_deref()
    }

    /// Question text this request was built for.
    #[must_use]
    pub fn query(&self) -> &str {
        &self.query
    }

    /// Intent label this request was built for.
    #[must_use]
    pub fn intent_label(&self) -> &str {
        &self.intent_label
    }

    /// Serving scope label this request was built for.
    #[must_use]
    pub fn scope(&self) -> &str {
        &self.scope
    }

    /// Query domain this request was built for.
    #[must_use]
    pub fn domain(&self) -> &str {
        &self.domain
    }

    /// Synthesis presentation over these facts.
    #[must_use]
    pub fn synthesis_presentation(&self) -> CodannaSynthesisPresentation {
        self.synthesis_presentation_for(self.query.clone())
    }

    /// Synthesis presentation with an explicit per-call question (context-
    /// aware calls travel their own query).
    #[must_use]
    pub fn synthesis_presentation_for(&self, query: String) -> CodannaSynthesisPresentation {
        CodannaSynthesisPresentation {
            query,
            intent_label: self.intent_label.clone(),
            scope: self.scope.clone(),
            domain: self.domain.clone(),
            branch_context: self.branch_context.clone(),
        }
    }

    /// Interpretation presentation over these facts.
    #[must_use]
    pub fn interpret_presentation(&self) -> CodannaInterpretPresentation {
        self.interpret_presentation_for(self.query.clone())
    }

    /// Interpretation presentation with an explicit per-call question.
    #[must_use]
    pub fn interpret_presentation_for(
        &self,
        query: impl Into<String>,
    ) -> CodannaInterpretPresentation {
        CodannaInterpretPresentation {
            query: query.into(),
            branch_context: self.branch_context.clone(),
        }
    }
}

/// Synthesis prompt presentation: one system message plus one user message
/// with evidence, `Documentation:` docs, and branch context.
pub struct CodannaSynthesisPresentation {
    query: String,
    intent_label: String,
    scope: String,
    domain: String,
    branch_context: Option<String>,
}

impl fluent_llm::chat_transport::AttributionPresentation for CodannaSynthesisPresentation {
    fn render_unit(&self, unit: &fluent_llm::chat_transport::PromptUnit) -> String {
        unit.text.clone()
    }

    fn compose(
        &self,
        sections: &[(fluent_llm::chat_transport::WitnessCategory, String)],
    ) -> Vec<fluent_llm::protocol::ChatMessage> {
        use fluent_llm::chat_transport::WitnessCategory;
        let evidence = sections
            .iter()
            .find(|(category, _)| *category == WitnessCategory::Evidence)
            .map_or("", |(_, text)| text.as_str());
        let docs = sections
            .iter()
            .find(|(category, _)| *category == WitnessCategory::Docs)
            .map_or("", |(_, text)| text.as_str());
        let combined = if docs.is_empty() {
            evidence.to_string()
        } else if evidence.is_empty() {
            format!("Documentation:\n{docs}")
        } else {
            format!("{evidence}\nDocumentation:\n{docs}")
        };
        let question_capped =
            crate::decision::truncate_excerpt(&self.query, EXPLAIN_QUESTION_CHARS);
        let mut user = user_message(
            &question_capped,
            &self.intent_label,
            &self.scope,
            &self.domain,
            &combined,
        );
        if let Some(branch) = &self.branch_context {
            user.push_str(&format!("\n\nBranches:\n{branch}"));
        }
        vec![
            fluent_llm::protocol::ChatMessage {
                role: "system".to_string(),
                content: SYNTHESIS_SYSTEM.to_string(),
            },
            fluent_llm::protocol::ChatMessage {
                role: "user".to_string(),
                content: user,
            },
        ]
    }
}

/// Interpretation prompt presentation: the structured analyst prompt
/// shared by live rescue and shadow telemetry.
pub struct CodannaInterpretPresentation {
    query: String,
    branch_context: Option<String>,
}

impl fluent_llm::chat_transport::AttributionPresentation for CodannaInterpretPresentation {
    fn render_unit(&self, unit: &fluent_llm::chat_transport::PromptUnit) -> String {
        unit.text.clone()
    }

    fn compose(
        &self,
        sections: &[(fluent_llm::chat_transport::WitnessCategory, String)],
    ) -> Vec<fluent_llm::protocol::ChatMessage> {
        use fluent_llm::chat_transport::WitnessCategory;
        let context = sections
            .iter()
            .find(|(category, _)| *category == WitnessCategory::Context)
            .map_or("", |(_, text)| text.as_str());
        let context = match &self.branch_context {
            Some(branch) => format!("{context}\n\nBranches:\n{branch}"),
            None => context.to_string(),
        };
        vec![
            fluent_llm::protocol::ChatMessage {
                role: "system".to_string(),
                content: super::analysis::SYSTEM.to_string(),
            },
            fluent_llm::protocol::ChatMessage {
                role: "user".to_string(),
                content: interpret_user_message(&self.query, &context),
            },
        ]
    }
}

/// Shadow-probe prompt presentation: the same bounded user envelope as
/// the shadow analyst lane (question/context/branches, evidence, optional
/// documentation, and the closed JSON instruction) with the structured
/// analyst system prompt. The shared transport owns redaction and caps.
#[derive(Debug, Clone, Copy, Default)]
pub struct CodannaShadowProbePresentation;

impl fluent_llm::chat_transport::AttributionPresentation for CodannaShadowProbePresentation {
    fn render_unit(&self, unit: &fluent_llm::chat_transport::PromptUnit) -> String {
        unit.text.clone()
    }

    fn compose(
        &self,
        sections: &[(fluent_llm::chat_transport::WitnessCategory, String)],
    ) -> Vec<fluent_llm::protocol::ChatMessage> {
        use fluent_llm::chat_transport::WitnessCategory;
        let context = sections
            .iter()
            .find(|(category, _)| *category == WitnessCategory::Context)
            .map_or("", |(_, text)| text.as_str());
        let evidence = sections
            .iter()
            .find(|(category, _)| *category == WitnessCategory::Evidence)
            .map_or("", |(_, text)| text.as_str());
        let docs = sections
            .iter()
            .find(|(category, _)| *category == WitnessCategory::Docs)
            .map_or("", |(_, text)| text.as_str());
        let mut user = context.to_string();
        user.push_str("Evidence:\n");
        user.push_str(evidence);
        if !docs.is_empty() {
            user.push_str("\nDocumentation:\n");
            user.push_str(docs);
        }
        user.push_str("\nReturn the closed JSON object only.");
        vec![
            fluent_llm::protocol::ChatMessage {
                role: "system".to_string(),
                content: super::analysis::SYSTEM.to_string(),
            },
            fluent_llm::protocol::ChatMessage {
                role: "user".to_string(),
                content: user,
            },
        ]
    }
}

/// Native rendering unit for one evidence item.
#[must_use]
pub fn evidence_prompt_unit(
    record: &fluent_grounding::grounded::EvidenceRecord,
    item: &EvidenceItem,
) -> fluent_llm::chat_transport::PromptUnit {
    let citation = crate::query::citation_label(&item.file, &item.symbol);
    fluent_llm::chat_transport::PromptUnit {
        category: fluent_llm::chat_transport::WitnessCategory::Evidence,
        pool: "evidence".to_string(),
        id: record.id.0.clone(),
        citation: Some(citation),
        text: item_prompt_text(item),
    }
}

/// Native rendering unit for one documentation section.
#[must_use]
pub fn doc_prompt_unit(
    record: &fluent_grounding::grounded::DocRecord,
    section: &DocSection,
) -> fluent_llm::chat_transport::PromptUnit {
    let citation = section.citation();
    fluent_llm::chat_transport::PromptUnit {
        category: fluent_llm::chat_transport::WitnessCategory::Docs,
        pool: "docs".to_string(),
        id: record.id.0.clone(),
        citation: Some(citation.clone()),
        text: format!("[{citation}]\n{}\n", section.text),
    }
}

/// Bounded shadow-probe prompt units sent to the shared structured
/// analyst runner. Construction only prepares units; shared transport
/// preparation owns redaction, per-category budgets, and bounding.
#[derive(Debug, Clone)]
pub struct ShadowProbePrompt {
    /// Existing closed-schema system instruction (evidence is data).
    pub system: String,
    /// Per-request prompt units (context, evidence, docs) before shared
    /// redaction, packing, and bounding.
    pub units: Vec<fluent_llm::chat_transport::PromptUnit>,
    /// Per-category char budgets consumed by the shared packer.
    pub budgets: Vec<(fluent_llm::chat_transport::WitnessCategory, usize)>,
    /// Total turn budget enforced by the shared transport.
    pub total_budget_chars: usize,
    /// Presentation composing the shadow user envelope and system message.
    pub presentation: CodannaShadowProbePresentation,
}

impl ShadowProbePrompt {
    /// Prepare the attributed turn through the shared transport kernel.
    pub fn prepare(
        &self,
        transport: &fluent_llm::chat_transport::ChatTransport,
    ) -> Result<
        fluent_llm::chat_transport::PreparedEvidenceTurn,
        fluent_llm::chat_transport::ChatFault,
    > {
        transport.prepare_evidence_turn(
            &self.units,
            &self.budgets,
            &self.presentation,
            self.total_budget_chars,
        )
    }
}

/// Build bounded shadow-probe prompt units from deterministic context
/// pieces; shared transport owns redaction and budgeting.
#[must_use]
pub fn build_shadow_probe_prompt(
    query: &str,
    context_hint: &str,
    branches: &[crate::documents::tree::DocBranchContext],
    evidence: &[EvidenceItem],
    docs: &[DocSection],
) -> ShadowProbePrompt {
    use crate::explain::shadow_probe::{
        SHADOW_PROBE_CONTEXT_HINT_CHARS, SHADOW_PROBE_DOC_CHARS, SHADOW_PROBE_EVIDENCE_CHARS,
        SHADOW_PROBE_QUESTION_CHARS, SHADOW_PROBE_TOTAL_CHARS,
    };
    use fluent_llm::chat_transport::{PromptUnit, WitnessCategory};
    let question = crate::decision::truncate_excerpt(query.trim(), SHADOW_PROBE_QUESTION_CHARS);
    let hint =
        crate::decision::truncate_excerpt(context_hint.trim(), SHADOW_PROBE_CONTEXT_HINT_CHARS);
    let branch = crate::explain::docs::branch_context_summary(branches).unwrap_or_default();
    let mut context = format!("Question: {question}\n");
    if !hint.is_empty() {
        context.push_str(&format!("Context: {hint}\n"));
    }
    if !branch.is_empty() {
        context.push_str(&format!("Branches: {branch}\n"));
    }
    let mut units = Vec::with_capacity(1 + evidence.len() + docs.len());
    units.push(PromptUnit {
        category: WitnessCategory::Context,
        pool: "context".to_string(),
        id: "context".to_string(),
        citation: None,
        text: context,
    });
    for item in evidence {
        let citation = crate::query::citation_label(&item.file, &item.symbol);
        units.push(PromptUnit {
            category: WitnessCategory::Evidence,
            pool: "evidence".to_string(),
            id: item.symbol.clone(),
            citation: Some(citation),
            text: item_prompt_text(item),
        });
    }
    for section in docs {
        let citation = section.citation();
        units.push(PromptUnit {
            category: WitnessCategory::Docs,
            pool: "docs".to_string(),
            id: citation.clone(),
            citation: Some(citation.clone()),
            text: format!("[{citation}]\n{}\n", section.text),
        });
    }
    ShadowProbePrompt {
        system: super::analysis::SYSTEM.to_string(),
        units,
        budgets: vec![
            (WitnessCategory::Context, SHADOW_PROBE_TOTAL_CHARS),
            (WitnessCategory::Evidence, SHADOW_PROBE_EVIDENCE_CHARS),
            (WitnessCategory::Docs, SHADOW_PROBE_DOC_CHARS),
        ],
        total_budget_chars: SHADOW_PROBE_TOTAL_CHARS,
        presentation: CodannaShadowProbePresentation,
    }
}
