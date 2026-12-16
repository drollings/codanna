//! Governed chat stage: native wording over shared transport and kernels.
//!
//! [`CodannaGovernedChatStage`] composes the generic [`LlmChatStage`] for
//! rerank/synthesis (native prompt projection, shared pack kernel, shared
//! citation audit, governed sends) with a native two-section
//! interpretation leg (same system/user prompts and verbatim section
//! grounding as serving, grounded against the engine-supplied context).
//! Transport construction mirrors the decision crate's chat client
//! constructor (endpoint validation, timeouts, redaction-before-cap,
//! retry-once on timeouts). Absent/disabled stages make zero dials.
//! No second packer, digest, audit, or transport lives here.

use std::sync::Arc;

use fluent_grounding::grounded::{
    ChatInterpreter, ChatReranker, ChatSynthesizer, InterpretationOutcome, LlmChatStage,
};

use crate::grounding_adapter::prompts::CodannaPromptProjection;

/// Production governed chat stage: native wording, shared kernels.
pub struct CodannaGovernedChatStage {
    inner: LlmChatStage,
    transport: fluent_llm::chat_transport::ChatTransport,
    projection: Arc<CodannaPromptProjection>,
    interpret_budget: usize,
    doc_budget: usize,
    /// Ambiguity listings serve rows structurally (native prompt-row
    /// filter exemption), mirroring native compose.
    list_only: bool,
    /// Files the project card was built from (native citation audit
    /// card-file expansion inputs).
    card_files: Vec<String>,
}

impl CodannaGovernedChatStage {
    /// Build over an explicitly constructed transport and per-request
    /// projection. Template validation is structural (non-blank); wording
    /// lives in the projection, packing/audit in the shared kernels.
    pub fn new(
        transport: fluent_llm::chat_transport::ChatTransport,
        projection: Arc<CodannaPromptProjection>,
        evidence_budget: usize,
        doc_budget: usize,
    ) -> Result<Self, String> {
        let inner = LlmChatStage::new(
            transport.clone(),
            "interpret".to_string(),
            "rerank".to_string(),
            "synthesize".to_string(),
            evidence_budget.max(1),
            doc_budget.max(1),
        )?
        .with_prompt_projection(
            projection.clone() as Arc<dyn fluent_grounding::grounded::ChatPromptProjection>,
        );
        Ok(Self {
            inner,
            transport,
            projection,
            interpret_budget: evidence_budget.max(1),
            doc_budget: doc_budget.max(1),
            list_only: false,
            card_files: Vec::new(),
        })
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

    /// Native-dialect synthesis over the shared governed transport:
    /// native prompt-row filtering, native packing (evidence + joint
    /// docs budget), the native two-message envelope, and the native
    /// audit sequence (tidy → invented-citation expansion → refusal →
    /// per-unit membership over bare sent keys). The generic stage's
    /// strict token audit is a different, deliberately stricter
    /// dialect for generic consumers; Codanna serving twins the native
    /// audit byte for byte through the shared native helpers.
    fn synthesize_native(
        &self,
        records: &[fluent_grounding::grounded::EvidenceRecord],
        docs: &[fluent_grounding::grounded::DocRecord],
        substantiation: &fluent_grounding::grounded::Substantiation,
        abort: fluent_concurrency::stream::StreamAbort,
        query: String,
    ) -> fluent_grounding::grounded::SynthesisFuture<'_> {
        use crate::cli::commands::explain::{evidence, synthesize as native_syn};
        use fluent_grounding::grounded::{Gap, GapKind, ModelAudit, SynthesisVerdict};
        let items: Vec<evidence::EvidenceItem> = records
            .iter()
            .map(crate::grounding_adapter::answer::evidence_item_from_record)
            .collect();
        let doc_sections: Vec<crate::cli::commands::explain::docs::DocSection> = docs
            .iter()
            .map(crate::grounding_adapter::answer::doc_section_from_record)
            .collect();
        let intent_label = self.projection.intent_label().to_string();
        let scope = self.projection.scope().to_string();
        let domain = self.projection.domain().to_string();
        let structural = self.list_only
            || intent_label == crate::query::Intent::CallerSeeking.label();
        let terms = evidence::order_terms(&query);
        let prompt_rows: Vec<evidence::EvidenceItem> = items
            .iter()
            .filter(|item| {
                structural
                    || (evidence::worth_serving(item, &terms)
                        && !evidence::is_dismissed(item))
            })
            .cloned()
            .collect();
        let (mut evidence_text, _dropped, retained_rows) =
            native_syn::pack_evidence(&prompt_rows);
        let question_capped =
            crate::decision::truncate_excerpt(&query, native_syn::EXPLAIN_QUESTION_CHARS);
        let overhead = native_syn::user_message(&question_capped, &intent_label, &scope, &domain, "").len();
        let docs_room = native_syn::USER_MESSAGE_CAP
            .saturating_sub(overhead)
            .saturating_sub(evidence_text.len())
            .saturating_sub(1);
        let docs_budget = docs_room.min(native_syn::EXPLAIN_DOC_BUDGET_CHARS);
        let (docs_text, retained_docs) = if doc_sections.is_empty() || docs_budget == 0 {
            (String::new(), Vec::new())
        } else {
            let (text, _cut, ids) = native_syn::pack_docs(&doc_sections, docs_budget);
            (text, ids)
        };
        let mut sent_keys: Vec<String> = retained_rows;
        sent_keys.extend(retained_docs);
        sent_keys.sort();
        sent_keys.dedup();
        if !docs_text.is_empty() {
            evidence_text = format!("{evidence_text}\n{docs_text}");
        }
        let messages = vec![
            fluent_llm::protocol::ChatMessage {
                role: "system".to_string(),
                content: crate::grounding_adapter::prompts::SYNTHESIS_SYSTEM.to_string(),
            },
            fluent_llm::protocol::ChatMessage {
                role: "user".to_string(),
                content: native_syn::user_message(
                    &question_capped,
                    &intent_label,
                    &scope,
                    &domain,
                    &evidence_text,
                ),
            },
        ];
        let transport = self.transport.clone();
        let budget = self.interpret_budget + self.doc_budget + 1024;
        let card_files = self.card_files.clone();
        let substantiation = substantiation.clone();
        Box::pin(async move {
            let gap = |kind: &str, detail: String| {
                Gap::new(GapKind::new(kind.to_string()), detail)
            };
            if !substantiation.is_substantiated() {
                return (
                    SynthesisVerdict::Fallback(vec![gap(
                        GapKind::MODEL_FAULT,
                        "synthesis refused on ungrounded pool".to_string(),
                    )]),
                    None,
                );
            }
            match transport
                .send_capped_messages_with_abort(&messages, budget, abort)
                .await
            {
                Ok((raw, audit)) => {
                    let model_audit = ModelAudit {
                        model: audit.model.clone(),
                        host: audit.host.clone(),
                        fingerprint: audit.model_fingerprint.clone(),
                        sent_chars: audit.sent_chars,
                        redacted: audit.redacted,
                    };
                    if native_syn::is_tool_call_hallucination(&raw) {
                        return (
                            SynthesisVerdict::Fallback(vec![gap(
                                "synthesis-toolcall",
                                "model emitted tool-call syntax instead of prose; serving deterministic digest"
                                    .to_string(),
                            )]),
                            None,
                        );
                    }
                    let citation = native_syn::audit_citations(
                        &native_syn::tidy_prose(&raw),
                        &items,
                        &doc_sections,
                        &card_files,
                    );
                    let reply = citation.text;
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
                    if native_syn::is_refusal(&reply)
                        && !native_syn::reply_cites_evidence(&reply, &sent_keys)
                    {
                        return (
                            SynthesisVerdict::Serve(
                                reply,
                                vec![gap(
                                    "synthesis-refused",
                                    "model declined to answer; serving the refusal as prose"
                                        .to_string(),
                                )],
                            ),
                            Some(model_audit),
                        );
                    }
                    if !citation.unresolved.is_empty() {
                        return (
                            SynthesisVerdict::Fallback(vec![gap(
                                "synthesis-invented-citation",
                                format!(
                                    "model reply cited {} row(s) that were not served; serving deterministic digest",
                                    citation.unresolved.len()
                                ),
                            )]),
                            None,
                        );
                    }
                    if native_syn::reply_cites_evidence(&reply, &sent_keys) {
                        if let Some(unsupported) =
                            native_syn::first_unsupported_claim(&reply, &sent_keys)
                        {
                            return (
                                SynthesisVerdict::Fallback(vec![gap(
                                    "synthesis-unsupported-claim",
                                    format!(
                                        "model reply carried a claim without a sent citation ({}); serving deterministic digest",
                                        crate::decision::truncate_excerpt(&unsupported, 160)
                                    ),
                                )]),
                                None,
                            );
                        }
                        return (SynthesisVerdict::Serve(reply, Vec::new()), Some(model_audit));
                    }
                    (
                        SynthesisVerdict::Fallback(vec![gap(
                            "synthesis-uncited",
                            "model reply cited no evidence; serving deterministic digest"
                                .to_string(),
                        )]),
                        None,
                    )
                }
                Err(_) => (
                    SynthesisVerdict::Fallback(vec![gap(
                        GapKind::MODEL_FAULT,
                        "synthesis transport fault; deterministic fallback".to_string(),
                    )]),
                    None,
                ),
            }
        })
    }

    /// Decode one HTTP 500-class or transport failure into the native
    /// interpretation gap vocabulary (engine-taxonomy kind, native detail).
    fn interpret_fault_gap() -> fluent_grounding::grounded::Gap {
        fluent_grounding::grounded::Gap::new(
            fluent_grounding::grounded::GapKind::new(
                fluent_grounding::grounded::GapKind::MODEL_FAULT,
            ),
            "interpretation unavailable; serving first-pass results",
        )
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
        use crate::grounding_adapter::prompts;
        if query_text.trim().is_empty() || context.trim().is_empty() {
            return Box::pin(async move { (InterpretationOutcome::default(), None) });
        }
        let messages = vec![
            fluent_llm::protocol::ChatMessage {
                role: "system".to_string(),
                content: prompts::INTERPRET_SYSTEM.to_string(),
            },
            fluent_llm::protocol::ChatMessage {
                role: "user".to_string(),
                content: prompts::interpret_user_message(query_text, context),
            },
        ];
        let transport = self.transport.clone();
        let budget = self.interpret_budget;
        let context = context.to_string();
        Box::pin(async move {
            let reply = match transport
                .send_capped_messages_with_abort(&messages, budget, abort)
                .await
            {
                Ok((reply, _audit)) => reply,
                Err(_) => {
                    return (
                        InterpretationOutcome {
                            grounded_terms: Vec::new(),
                            ungrounded_dropped: 0,
                            gaps: vec![Self::interpret_fault_gap()],
                        },
                        None,
                    );
                }
            };
            if reply.trim().is_empty() {
                return (InterpretationOutcome::default(), None);
            }
            let (identifiers, phrases) = prompts::split_reply_sections(&reply);
            let mut terms = prompts::ground_identifiers(&identifiers, &context);
            let mut phrased = prompts::ground_doc_phrases(&phrases, &context);
            terms.append(&mut phrased);
            terms.sort();
            terms.dedup();
            terms.truncate(crate::cli::commands::explain::evidence::EXPLAIN_NAME_TERMS);
            let mut outcome = InterpretationOutcome {
                grounded_terms: terms,
                ungrounded_dropped: 0,
                gaps: Vec::new(),
            };
            if outcome.grounded_terms.is_empty() {
                outcome.gaps.push(fluent_grounding::grounded::Gap::new(
                    fluent_grounding::grounded::GapKind::new(
                        fluent_grounding::grounded::GapKind::MODEL_FAULT,
                    ),
                    "model terms matched no retrieved context; proceeding without them",
                ));
            }
            (outcome, None)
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
        let query = self.projection.query().to_string();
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
        self.inner.rerank(records, abort)
    }

    fn rerank_with(
        &self,
        records: &[fluent_grounding::grounded::EvidenceRecord],
        abort: fluent_concurrency::stream::StreamAbort,
        request: &fluent_grounding::grounded::ChatRequestContext<'_>,
    ) -> fluent_grounding::grounded::RerankFuture<'_> {
        self.inner.rerank_with(records, abort, request)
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
        let query = self.projection.query().to_string();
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

/// Optional rerank gate: the native route eligibility.
///
/// One governed rerank dial is earned only for recall (`recall_rung`) or
/// list-only pools with more than one row, and only when chat is enabled.
/// Mirrors the native finish gate exactly; no hidden rerank dials.
pub struct CodannaRerankGate {
    no_chat: bool,
    recall_rung: Option<String>,
    list_only: bool,
}

impl CodannaRerankGate {
    /// Build from the request route facts.
    #[must_use]
    pub fn new(no_chat: bool, recall_rung: Option<String>, list_only: bool) -> Self {
        Self {
            no_chat,
            recall_rung,
            list_only,
        }
    }
}

impl fluent_grounding::grounded::RerankGate for CodannaRerankGate {
    fn allow(
        &self,
        _query: &fluent_grounding::grounded::Query,
        _plan: &fluent_grounding::grounded::Plan,
        records: &[fluent_grounding::grounded::EvidenceRecord],
    ) -> bool {
        !self.no_chat
            && (self.recall_rung.is_some() || self.list_only)
            && records.len() > 1
    }
}
