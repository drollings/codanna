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

use crate::explain::adapter::prompts::CodannaPromptProjection;

fn transport_fault(fault: &fluent_llm::chat_transport::ChatFault) -> &'static str {
    use fluent_llm::chat_transport::ChatFault;
    match fault {
        ChatFault::Unavailable(_) => "unavailable",
        ChatFault::Rejected(_) => "rejected the request",
        ChatFault::Timeout(_) => "timed out",
    }
}

/// Codanna presentation dialect: explicit `path :: symbol` citations,
/// bracket shorthand, and the native tidy/refusal vocabulary. Resolution
/// consults only exact-sent witness descriptors supplied by the ledger.
#[derive(Debug, Clone, Copy, Default)]
pub struct CodannaCitationDialect;

impl CodannaCitationDialect {
    fn normalized(reference: &str) -> String {
        reference
            .trim()
            .trim_matches(|c| c == '`' || c == '[' || c == ']')
            .replace("::", " :: ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }
}

impl fluent_llm::pack::CitationDialect for CodannaCitationDialect {
    fn claim_units(&self, prose: &str) -> Vec<String> {
        crate::explain::synthesize::claim_units(prose)
    }

    fn citations_in(&self, claim: &str) -> Vec<String> {
        let chars: Vec<char> = claim.chars().collect();
        let mut out = Vec::new();
        let mut index = 0;
        while index < chars.len() {
            if chars[index] == ':' && chars.get(index + 1) == Some(&':') {
                let mut start = index;
                while start > 0 && chars[start - 1].is_whitespace() {
                    start -= 1;
                }
                while start > 0
                    && (chars[start - 1].is_alphanumeric()
                        || matches!(chars[start - 1], '_' | '.' | '/' | '-'))
                {
                    start -= 1;
                }
                let mut end = index + 2;
                while end < chars.len() && chars[end].is_whitespace() {
                    end += 1;
                }
                let sym_start = end;
                let delimiter = if chars[..start]
                    .iter()
                    .rev()
                    .take_while(|c| **c != '\n')
                    .any(|c| *c == '[')
                {
                    Some(']')
                } else {
                    None
                };
                match delimiter {
                    Some(close) => {
                        while end < chars.len() && chars[end] != close && chars[end] != '\n' {
                            end += 1;
                        }
                    }
                    None => {
                        while end < chars.len()
                            && (chars[end].is_alphanumeric() || chars[end] == '_')
                        {
                            end += 1;
                        }
                    }
                }
                let path: String = chars[start..index].iter().collect();
                let symbol: String = chars[sym_start..end].iter().collect();
                let path = path.trim().to_string();
                let symbol = symbol.trim().to_string();
                if !path.is_empty() && !symbol.is_empty() {
                    out.push(format!("{path} :: {symbol}"));
                }
                index = end.max(index + 2);
                continue;
            }
            index += 1;
        }
        if out.is_empty() {
            let raw: String = chars.iter().collect();
            let mut cursor = 0;
            while let Some(open_rel) = raw[cursor..].find('[') {
                let open = cursor + open_rel + 1;
                let Some(close_rel) = raw[open..].find(']') else {
                    break;
                };
                let close = open + close_rel;
                let inner = raw[open..close].trim();
                if !inner.is_empty() && !inner.contains("::") {
                    out.push(inner.to_string());
                }
                cursor = close + 1;
            }
        }
        out
    }

    fn resolve_reference(
        &self,
        reference: &str,
        witnesses: &[fluent_llm::chat_transport::WitnessDescriptor],
    ) -> fluent_llm::pack::ReferenceResolution {
        let norm = Self::normalized(reference);
        if norm.is_empty() {
            return fluent_llm::pack::ReferenceResolution::Unknown;
        }
        let matches: Vec<_> = if let Some((path, symbol)) = norm.split_once(" :: ") {
            witnesses
                .iter()
                .filter(|witness| {
                    witness.citation.as_deref().is_some_and(|citation| {
                        let cite = Self::normalized(citation);
                        cite.split_once(" :: ").is_some_and(|(file, name)| {
                            name == symbol && (file == path || file.ends_with(path))
                        })
                    })
                })
                .cloned()
                .collect()
        } else {
            witnesses
                .iter()
                .filter(|witness| {
                    witness.citation.as_deref().is_some_and(|citation| {
                        let cite = Self::normalized(citation);
                        cite.split_once(" :: ")
                            .is_some_and(|(_, symbol)| symbol == norm)
                    })
                })
                .cloned()
                .collect()
        };
        match matches.len() {
            0 => fluent_llm::pack::ReferenceResolution::Unknown,
            1 => fluent_llm::pack::ReferenceResolution::Unique(
                matches.into_iter().next().expect("one"),
            ),
            _ => fluent_llm::pack::ReferenceResolution::Ambiguous(matches),
        }
    }

    fn normalize_prose(&self, prose: &str) -> String {
        crate::explain::synthesize::tidy_prose(prose)
    }

    fn is_honest_refusal(&self, prose: &str) -> bool {
        crate::explain::synthesize::is_refusal(prose)
    }
}

struct CodannaSynthesisPresentation {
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
        use crate::explain::synthesize as native_syn;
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
            crate::decision::truncate_excerpt(&self.query, native_syn::EXPLAIN_QUESTION_CHARS);
        let mut user = native_syn::user_message(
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
                content: crate::explain::adapter::prompts::SYNTHESIS_SYSTEM.to_string(),
            },
            fluent_llm::protocol::ChatMessage {
                role: "user".to_string(),
                content: user,
            },
        ]
    }
}

struct CodannaInterpretPresentation {
    query: String,
    structured: bool,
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
                content: if self.structured {
                    super::analysis::SYSTEM
                } else {
                    super::prompts::INTERPRET_SYSTEM
                }
                .to_string(),
            },
            fluent_llm::protocol::ChatMessage {
                role: "user".to_string(),
                content: crate::explain::adapter::prompts::interpret_user_message(
                    &self.query,
                    &context,
                ),
            },
        ]
    }
}

/// Native rendering unit text for one evidence item.
fn evidence_prompt_unit(
    record: &fluent_grounding::grounded::EvidenceRecord,
    item: &crate::explain::evidence::EvidenceItem,
) -> fluent_llm::chat_transport::PromptUnit {
    use crate::explain::synthesize as native_syn;
    let citation = crate::query::citation_label(&item.file, &item.symbol);
    fluent_llm::chat_transport::PromptUnit {
        category: fluent_llm::chat_transport::WitnessCategory::Evidence,
        pool: "evidence".to_string(),
        id: record.id.0.clone(),
        citation: Some(citation),
        text: native_syn::item_prompt_text(item),
    }
}

/// Native rendering unit text for one documentation section.
fn doc_prompt_unit(
    record: &fluent_grounding::grounded::DocRecord,
    section: &crate::explain::docs::DocSection,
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
    /// Whether a project card is present on this request.
    card_present: bool,
    analysis: Option<super::analysis::AnalysisSlot>,
    /// Explicit structured-analyst protocol mode, set together with the
    /// analysis slot by `with_analysis`. Mode (this flag) and value
    /// (the slot's current report) are separate: protocol behavior
    /// reads the flag, state composition reads the slot's hypothesis.
    structured_analyst: bool,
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
            projection.clone() as Arc<dyn fluent_grounding::grounded::ChatPromptProjection>
        );
        Ok(Self {
            inner,
            transport,
            projection,
            interpret_budget: evidence_budget.max(1),
            doc_budget: doc_budget.max(1),
            list_only: false,
            card_files: Vec::new(),
            card_present: false,
            analysis: None,
            structured_analyst: false,
        })
    }

    /// Attach the analyst slot and enable structured-analyst protocol
    /// mode (the historical live wiring: slot present means structured).
    #[must_use]
    pub fn with_analysis(mut self, slot: super::analysis::AnalysisSlot) -> Self {
        self.analysis = Some(slot);
        self.structured_analyst = true;
        self
    }

    /// Set structured-analyst protocol mode explicitly, independent of
    /// whether a report slot is attached. Mode-off with a slot still
    /// stores parsed reports; it just does not switch protocol shape.
    #[must_use]
    pub fn with_structured_analyst(mut self, structured: bool) -> Self {
        self.structured_analyst = structured;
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
        use crate::explain::{evidence, synthesize as native_syn};
        use fluent_grounding::grounded::{Gap, GapKind, ModelAudit, SynthesisVerdict};
        let items: Vec<evidence::EvidenceItem> = records
            .iter()
            .map(crate::explain::adapter::answer::evidence_item_from_record)
            .collect();
        let intent_label = self.projection.intent_label().to_string();
        let scope = self.projection.scope().to_string();
        let domain = self.projection.domain().to_string();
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
        let presentation = CodannaSynthesisPresentation {
            query,
            intent_label,
            scope,
            domain,
            branch_context: self.projection.branch_context().map(str::to_string),
        };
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
                        if self.structured_analyst {
                            return (
                                SynthesisVerdict::Fallback(vec![gap(
                                    "synthesis-refused",
                                    "model declined synthesis; serving the deterministic digest"
                                        .to_string(),
                                )]),
                                None,
                            );
                        }
                        let mut gaps = vec![gap(
                            "synthesis-refused",
                            "model declined to answer; serving the refusal as prose".to_string(),
                        )];
                        gaps.extend(omission_gaps(&ledger));
                        return (SynthesisVerdict::Serve(reply, gaps), Some(model_audit));
                    }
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
        if query_text.trim().is_empty() || context.trim().is_empty() {
            return Box::pin(async move { (InterpretationOutcome::default(), None) });
        }
        let presentation = CodannaInterpretPresentation {
            query: query_text.to_string(),
            structured: self.structured_analyst,
            branch_context: self.projection.branch_context().map(str::to_string),
        };
        let prepared = self.transport.prepare_evidence_turn(
            &[fluent_llm::chat_transport::PromptUnit {
                category: fluent_llm::chat_transport::WitnessCategory::Context,
                pool: "context".to_string(),
                id: "context".to_string(),
                citation: None,
                text: context.to_string(),
            }],
            &[(
                fluent_llm::chat_transport::WitnessCategory::Context,
                usize::MAX,
            )],
            &presentation,
            self.interpret_budget,
        );
        let original_context = context.to_string();
        Box::pin(async move {
            let Ok(turn) = prepared else {
                return (
                    InterpretationOutcome {
                        grounded_terms: Vec::new(),
                        ungrounded_dropped: 0,
                        gaps: vec![Self::interpret_fault_gap()],
                    },
                    None,
                );
            };
            let (reply, audit, ledger) = match self
                .transport
                .send_prepared_evidence_turn_with_abort(turn, abort)
                .await
            {
                Ok(result) => result,
                Err(fault) => {
                    return (
                        InterpretationOutcome {
                            grounded_terms: Vec::new(),
                            ungrounded_dropped: 0,
                            gaps: vec![fluent_grounding::grounded::Gap::new(
                                fluent_grounding::grounded::GapKind::new(
                                    fluent_grounding::grounded::GapKind::MODEL_FAULT,
                                ),
                                format!(
                                    "interpretation transport {}; serving first-pass results",
                                    transport_fault(&fault)
                                ),
                            )],
                        },
                        None,
                    );
                }
            };
            if reply.trim().is_empty() {
                return (InterpretationOutcome::default(), None);
            }
            if let Some(slot) = &self.analysis {
                let proposal = super::analysis::parse(reply.trim());
                *common_core::sync::lock(slot) = Some(super::analysis::AnalysisReport {
                    hypothesis: proposal.as_ref().map(|(hypothesis, _)| hypothesis.clone()),
                    probes: proposal
                        .as_ref()
                        .map(|(_, probes)| probes.clone())
                        .unwrap_or_default(),
                    audit: fluent_grounding::grounded::ModelAudit {
                        model: audit.model.clone(),
                        host: audit.host.clone(),
                        fingerprint: audit.model_fingerprint.clone(),
                        sent_chars: audit.sent_chars,
                        redacted: audit.redacted,
                    },
                });
                let Some((_, probes)) = proposal else {
                    return (
                        InterpretationOutcome {
                            gaps: vec![fluent_grounding::grounded::Gap::new(
                                fluent_grounding::grounded::GapKind::new("analysis-invalid"),
                                "analyst response did not match the closed hypothesis schema",
                            )],
                            ..InterpretationOutcome::default()
                        },
                        Some(audit),
                    );
                };
                let before = probes.len();
                let mut grounded_terms: Vec<_> = probes
                    .into_iter()
                    .filter(|term| {
                        ledger.retains_term(
                            term,
                            &[fluent_llm::chat_transport::WitnessCategory::Context],
                        )
                    })
                    .collect();
                grounded_terms.sort();
                grounded_terms.dedup();
                let ungrounded_dropped = before.saturating_sub(grounded_terms.len());
                return (
                    InterpretationOutcome {
                        grounded_terms,
                        ungrounded_dropped,
                        gaps: Vec::new(),
                    },
                    Some(audit),
                );
            }
            use crate::explain::adapter::prompts;
            let (identifiers, phrases) = prompts::split_reply_sections(&reply);
            let mut terms = prompts::ground_identifiers(&identifiers, &original_context);
            let mut phrased = prompts::ground_doc_phrases(&phrases, &original_context);
            let before = terms.len() + phrased.len();
            terms.retain(|term| {
                ledger.retains_term(
                    term,
                    &[fluent_llm::chat_transport::WitnessCategory::Context],
                )
            });
            phrased.retain(|term| {
                ledger.retains_term(
                    term,
                    &[fluent_llm::chat_transport::WitnessCategory::Context],
                )
            });
            terms.append(&mut phrased);
            terms.sort();
            terms.dedup();
            terms.truncate(crate::explain::evidence::EXPLAIN_NAME_TERMS);
            let dropped = before.saturating_sub(terms.len());
            let mut outcome = InterpretationOutcome {
                grounded_terms: terms,
                ungrounded_dropped: dropped,
                gaps: Vec::new(),
            };
            if outcome.grounded_terms.is_empty() {
                outcome.gaps.push(fluent_grounding::grounded::Gap::new(
                    fluent_grounding::grounded::GapKind::new(
                        fluent_grounding::grounded::GapKind::MODEL_FAULT,
                    ),
                    "model terms matched no retained context; proceeding without them",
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
        !self.no_chat && (self.recall_rung.is_some() || self.list_only) && records.len() > 1
    }
}
