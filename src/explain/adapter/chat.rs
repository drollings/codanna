//! Governed chat stage: Codanna presentation policy over shared transport
//! and kernels.
//!
//! [`CodannaGovernedChatStage`] owns synthesis, interpretation, and rerank
//! over the shared chat transport: prompt wording and message composition
//! come from the prompt module, prose/citation rules from the prose module,
//! and packing/audit/redaction/bounding from the shared transport kernels.
//! Transport construction mirrors the decision crate's chat client
//! constructor (endpoint validation, timeouts, redaction-before-cap,
//! retry-once on timeouts). Absent/disabled stages make zero dials.
//! No second packer, digest, audit, or transport lives here.

use fluent_grounding::grounded::{
    ChatInterpreter, ChatReranker, ChatSynthesizer, InterpretationOutcome,
};

use crate::explain::adapter::analysis::transport_fault;
use crate::explain::adapter::prompts::{PromptFacts, doc_prompt_unit, evidence_prompt_unit};

/// Build the governed chat transport from `[models.chat]` settings.
///
/// Returns `None` when chat is disabled, unconfigured, or the endpoint
/// fails the shared loopback-or-https validation (zero dials). Construction
/// performs no network I/O.
pub(crate) fn governed_chat_transport(
    settings: &crate::config::Settings,
) -> Option<fluent_llm::chat_transport::ChatTransport> {
    let record = &settings.models.chat;
    if !record.enabled || record.base_url.trim().is_empty() {
        return None;
    }
    common_core::http::ensure_tls_provider();
    if crate::config::models::check_endpoint_base_url(&record.base_url).is_err() {
        return None;
    }
    let timeout = std::time::Duration::from_millis(record.timeout_ms.max(1));
    let config = fluent_llm::LlmConfig::new()
        .api_url(record.base_url.clone())
        .model(record.model.clone())
        .timeout(timeout)
        .build();
    Some(fluent_llm::chat_transport::ChatTransport::with_config(config).with_allow_remote(true))
}

/// Codanna presentation dialect: explicit `path :: symbol` citations,
/// bracket shorthand, and the native tidy/refusal vocabulary. Resolution
/// consults only exact-sent witness descriptors supplied by the ledger.
#[derive(Debug, Clone, Copy, Default)]
pub struct CodannaCitationDialect;

impl CodannaCitationDialect {
    /// Normalize explicit citation references against served witnesses:
    /// unique short-path expansion and card-file heading collapse.
    #[must_use]
    pub fn normalize_references(
        &self,
        reply: &str,
        witnesses: &[fluent_llm::chat_transport::WitnessDescriptor],
        card_files: &[String],
    ) -> String {
        crate::explain::prose::normalize_citation_references(reply, witnesses, card_files)
    }
}

impl fluent_llm::pack::CitationDialect for CodannaCitationDialect {
    fn claim_units(&self, prose: &str) -> Vec<String> {
        crate::explain::prose::claim_units(prose)
    }

    fn citations_in(&self, claim: &str) -> Vec<String> {
        crate::explain::prose::citations_in(claim)
    }

    fn resolve_reference(
        &self,
        reference: &str,
        witnesses: &[fluent_llm::chat_transport::WitnessDescriptor],
    ) -> fluent_llm::pack::ReferenceResolution {
        crate::explain::prose::resolve_reference(reference, witnesses)
    }

    fn normalize_prose(&self, prose: &str) -> String {
        crate::explain::prose::tidy_prose(prose)
    }

    fn is_honest_refusal(&self, prose: &str) -> bool {
        crate::explain::prose::is_refusal(prose)
    }
}

/// Production governed chat stage: native wording, shared kernels.
pub struct CodannaGovernedChatStage {
    transport: fluent_llm::chat_transport::ChatTransport,
    facts: PromptFacts,
    interpret_budget: usize,
    doc_budget: usize,
    /// Ambiguity listings serve rows structurally (native prompt-row
    /// filter exemption), mirroring native compose.
    list_only: bool,
    /// Files the project card was built from (native citation audit
    /// card-file expansion inputs).
    card_files: Vec<String>,
    /// Whether a project card is present on this request.
    card_present: bool,
    analysis: Option<super::analysis::AnalysisSlot>,
}

impl CodannaGovernedChatStage {
    /// Build over an explicitly constructed transport and per-request
    /// facts. Prompt wording and message composition live in the prompt
    /// module; packing and audit live in the shared transport kernels.
    pub fn new(
        transport: fluent_llm::chat_transport::ChatTransport,
        facts: PromptFacts,
        evidence_budget: usize,
        doc_budget: usize,
    ) -> Result<Self, String> {
        if evidence_budget == 0 || doc_budget == 0 {
            return Err("chat stage budgets must be at least 1".to_string());
        }
        Ok(Self {
            transport,
            facts,
            interpret_budget: evidence_budget,
            doc_budget,
            list_only: false,
            card_files: Vec::new(),
            card_present: false,
            analysis: None,
        })
    }

    /// Attach the analyst report slot populated by the structured analyst.
    #[must_use]
    pub fn with_analysis(mut self, slot: super::analysis::AnalysisSlot) -> Self {
        self.analysis = Some(slot);
        self
    }

    /// Set the listing fact for native prompt-row filtering.
    #[must_use]
    pub fn with_list_only(mut self, list_only: bool) -> Self {
        self.list_only = list_only;
        self
    }

    /// Set the card source files for the native citation audit.
    #[must_use]
    pub fn with_card_files(mut self, card_files: Vec<String>) -> Self {
        self.card_files = card_files;
        self
    }

    /// Set whether a project card is present for presentation filtering.
    #[must_use]
    pub fn with_card_present(mut self, card_present: bool) -> Self {
        self.card_present = card_present;
        self
    }

    /// Native-dialect synthesis over the shared governed transport and
    /// attributed packing. Prompt wording and dialect stay here; witness
    /// identity, redaction, bounding and claim validation are shared.
    fn synthesize_native(
        &self,
        records: &[fluent_grounding::grounded::EvidenceRecord],
        docs: &[fluent_grounding::grounded::DocRecord],
        substantiation: &fluent_grounding::grounded::Substantiation,
        abort: fluent_concurrency::stream::StreamAbort,
        query: String,
    ) -> fluent_grounding::grounded::SynthesisFuture<'_> {
        use crate::explain::evidence;
        use fluent_grounding::grounded::{Gap, GapKind, ModelAudit, SynthesisVerdict};
        let items: Vec<evidence::EvidenceItem> = records
            .iter()
            .map(crate::explain::adapter::answer::evidence_item_from_record)
            .collect();
        let intent_label = self.facts.intent_label().to_string();
        let scope = self.facts.scope().to_string();
        let doc_terms = crate::explain::docs::required_terms(&query);
        let doc_sections: Vec<crate::explain::docs::DocSection> = docs
            .iter()
            .map(crate::explain::adapter::answer::doc_section_from_record)
            .collect();
        let doc_keep: Vec<bool> = {
            let empty_pool = records.is_empty() && !self.card_present;
            if empty_pool
                && crate::explain::docs::select_answer(&doc_sections, &doc_terms).is_some()
            {
                doc_sections
                    .iter()
                    .map(|section| crate::explain::docs::qualifies(section, &doc_terms))
                    .collect()
            } else {
                let doc_leads = crate::explain::docs::select_answer(&doc_sections, &doc_terms)
                    .is_some()
                    && !self.list_only
                    && scope != "file"
                    && scope != "single-symbol"
                    && intent_label != crate::query::Intent::CallerSeeking.label()
                    && intent_label != crate::query::Intent::Exact.label();
                doc_sections
                    .iter()
                    .map(|section| {
                        !doc_leads || crate::explain::docs::qualifies(section, &doc_terms)
                    })
                    .collect()
            }
        };
        let structural =
            self.list_only || intent_label == crate::query::Intent::CallerSeeking.label();
        let terms = evidence::order_terms(&query);
        let mut units = Vec::new();
        for (record, item) in records.iter().zip(&items) {
            if structural
                || (evidence::worth_serving(item, &terms) && !evidence::is_dismissed(item))
            {
                units.push(evidence_prompt_unit(record, item));
            }
        }
        for ((record, section), keep) in docs.iter().zip(&doc_sections).zip(&doc_keep) {
            if *keep {
                units.push(doc_prompt_unit(record, section));
            }
        }
        let presentation = self.facts.synthesis_presentation_for(query);
        let evidence_budget = crate::explain::synthesize::EXPLAIN_EVIDENCE_BUDGET_CHARS;
        let doc_budget = crate::explain::synthesize::EXPLAIN_DOC_BUDGET_CHARS;
        let docs_inner_budget = doc_budget.saturating_sub("Documentation:\n".len());
        let total_budget = self.interpret_budget + self.doc_budget + 1024;
        let prepared = self.transport.prepare_evidence_turn(
            &units,
            &[
                (
                    fluent_llm::chat_transport::WitnessCategory::Evidence,
                    evidence_budget,
                ),
                (
                    fluent_llm::chat_transport::WitnessCategory::Docs,
                    docs_inner_budget,
                ),
            ],
            &presentation,
            total_budget,
        );
        let substantiation = substantiation.clone();
        let omission_gaps = |ledger: &fluent_llm::chat_transport::WitnessLedger| {
            fluent_grounding::grounded::prompt_omission_gaps(ledger)
        };
        Box::pin(async move {
            let gap = |kind: &str, detail: String| Gap::new(GapKind::new(kind.to_string()), detail);
            if !substantiation.is_substantiated() {
                return (
                    SynthesisVerdict::Fallback(vec![gap(
                        GapKind::MODEL_FAULT,
                        "synthesis refused on ungrounded pool".to_string(),
                    )]),
                    None,
                );
            }
            let Ok(turn) = prepared else {
                return (
                    SynthesisVerdict::Fallback(vec![gap(
                        GapKind::MODEL_FAULT,
                        "synthesis transport fault; deterministic fallback".to_string(),
                    )]),
                    None,
                );
            };
            match self
                .transport
                .send_prepared_evidence_turn_with_abort(turn, abort)
                .await
            {
                Ok((raw, audit, ledger)) => {
                    use fluent_llm::pack::CitationDialect as _;
                    let dialect = CodannaCitationDialect;
                    let model_audit = ModelAudit {
                        model: audit.model.clone(),
                        host: audit.host.clone(),
                        fingerprint: audit.model_fingerprint.clone(),
                        sent_chars: audit.sent_chars,
                        redacted: audit.redacted,
                    };
                    if crate::explain::prose::is_tool_call_hallucination(&raw) {
                        return (
                            SynthesisVerdict::Fallback(vec![gap(
                                "synthesis-toolcall",
                                "model emitted tool-call syntax instead of prose; serving deterministic digest"
                                    .to_string(),
                            )]),
                            None,
                        );
                    }
                    let reply = dialect.normalize_prose(&raw);
                    if reply.trim().is_empty() {
                        return (
                            SynthesisVerdict::Fallback(vec![gap(
                                "synthesis-uncited",
                                "model reply carried no prose after tidying; serving deterministic digest"
                                    .to_string(),
                            )]),
                            None,
                        );
                    }
                    if dialect.is_honest_refusal(&reply) {
                        return (
                            SynthesisVerdict::Fallback(vec![gap(
                                "synthesis-refused",
                                "model declined synthesis; serving the deterministic digest"
                                    .to_string(),
                            )]),
                            None,
                        );
                    }
                    let reply = dialect.normalize_references(
                        &reply,
                        ledger.descriptors(),
                        &self.card_files,
                    );
                    let claim_audit =
                        fluent_llm::pack::audit_claims_against_ledger(&reply, &ledger, &dialect);
                    if !claim_audit.unresolved.is_empty() {
                        return (
                            SynthesisVerdict::Fallback(vec![gap(
                                "synthesis-invented-citation",
                                format!(
                                    "model reply cited {} row(s) that were not served; serving deterministic digest",
                                    claim_audit.unresolved.len()
                                ),
                            )]),
                            None,
                        );
                    }
                    if claim_audit.unsupported_claim.is_some() {
                        return (
                            SynthesisVerdict::Fallback(vec![gap(
                                "synthesis-uncited",
                                "model reply made a claim without a retained sent citation; serving deterministic digest"
                                    .to_string(),
                            )]),
                            None,
                        );
                    }
                    (
                        SynthesisVerdict::Serve(reply, omission_gaps(&ledger)),
                        Some(model_audit),
                    )
                }
                Err(fault) => (
                    SynthesisVerdict::Fallback(vec![gap(
                        GapKind::MODEL_FAULT,
                        format!(
                            "synthesis transport {}; deterministic fallback",
                            transport_fault(&fault)
                        ),
                    )]),
                    None,
                ),
            }
        })
    }

    fn interpret_for_query(
        &self,
        query_text: &str,
        context: &str,
        abort: fluent_concurrency::stream::StreamAbort,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<
                    Output = (
                        InterpretationOutcome,
                        Option<fluent_llm::chat_transport::ChatAudit>,
                    ),
                > + Send
                + '_,
        >,
    > {
        if query_text.trim().is_empty() || context.trim().is_empty() {
            return Box::pin(async move { (InterpretationOutcome::default(), None) });
        }
        let presentation = self
            .facts
            .interpret_presentation_for(query_text.to_string());
        let units = [fluent_llm::chat_transport::PromptUnit {
            category: fluent_llm::chat_transport::WitnessCategory::Context,
            pool: "context".to_string(),
            id: "context".to_string(),
            citation: None,
            text: context.to_string(),
        }];
        let budgets = [(
            fluent_llm::chat_transport::WitnessCategory::Context,
            usize::MAX,
        )];
        let total_budget = self.interpret_budget;
        let categories = [fluent_llm::chat_transport::WitnessCategory::Context];
        Box::pin(async move {
            let result = super::analysis::run_structured_analyst(
                &self.transport,
                &units,
                &budgets,
                &presentation,
                total_budget,
                &categories,
                abort,
            )
            .await;
            if let Some(report) = result.report
                && let Some(slot) = &self.analysis
            {
                *common_core::sync::lock(slot) = Some(report);
            }
            (result.outcome, result.audit)
        })
    }
}

impl ChatInterpreter for CodannaGovernedChatStage {
    fn interpret(
        &self,
        context: &str,
        abort: fluent_concurrency::stream::StreamAbort,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<
                    Output = (
                        InterpretationOutcome,
                        Option<fluent_llm::chat_transport::ChatAudit>,
                    ),
                > + Send
                + '_,
        >,
    > {
        let query = self.facts.query().to_string();
        self.interpret_for_query(&query, context, abort)
    }

    fn interpret_with(
        &self,
        context: &str,
        abort: fluent_concurrency::stream::StreamAbort,
        request: &fluent_grounding::grounded::ChatRequestContext<'_>,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<
                    Output = (
                        InterpretationOutcome,
                        Option<fluent_llm::chat_transport::ChatAudit>,
                    ),
                > + Send
                + '_,
        >,
    > {
        let query = request.query.text.clone();
        self.interpret_for_query(&query, context, abort)
    }
}

impl ChatReranker for CodannaGovernedChatStage {
    fn rerank(
        &self,
        records: &[fluent_grounding::grounded::EvidenceRecord],
        abort: fluent_concurrency::stream::StreamAbort,
    ) -> fluent_grounding::grounded::RerankFuture<'_> {
        super::rerank::rerank_for_stage(
            &self.transport,
            &self.facts,
            records,
            self.interpret_budget,
            abort,
        )
    }
}

impl ChatSynthesizer for CodannaGovernedChatStage {
    fn synthesize(
        &self,
        records: &[fluent_grounding::grounded::EvidenceRecord],
        docs: &[fluent_grounding::grounded::DocRecord],
        substantiation: &fluent_grounding::grounded::Substantiation,
        abort: fluent_concurrency::stream::StreamAbort,
    ) -> fluent_grounding::grounded::SynthesisFuture<'_> {
        let query = self.facts.query().to_string();
        self.synthesize_native(records, docs, substantiation, abort, query)
    }

    fn synthesize_with(
        &self,
        records: &[fluent_grounding::grounded::EvidenceRecord],
        docs: &[fluent_grounding::grounded::DocRecord],
        substantiation: &fluent_grounding::grounded::Substantiation,
        abort: fluent_concurrency::stream::StreamAbort,
        request: &fluent_grounding::grounded::ChatRequestContext<'_>,
    ) -> fluent_grounding::grounded::SynthesisFuture<'_> {
        self.synthesize_native(
            records,
            docs,
            substantiation,
            abort,
            request.query.text.clone(),
        )
    }
}
