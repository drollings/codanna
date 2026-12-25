//! Contextual docs arbitration: native code-answers/maximal-topic clearing
//! plus task-qualification filtering, before body/selection.
//!
//! Post-judgment second pass over judged code records and candidate docs,
//! running the shared native clearing rule
//! (`evidence::docs_should_clear`) over decoded rows and sections: a
//! healthy code answer keeps precedence over documentation that is not
//! maximally on-topic. The doc-lead/empty-pool qualification retain also
//! runs here (withholding non-qualified sections by id), so dropped docs
//! are accounted in engine selection instead of vanishing after the
//! engine has already composed body and citations. No second
//! qualification formula and no second clearing rule live here.

use crate::explain::adapter::payload::CodannaPayloadCodec;

/// Adapter docs arbitration over the judged pool and candidate docs.
///
/// Presentation facts (scope, list-only, card presence) are per-request
/// context supplied at construction; the default is the historical
/// context-free clearing-only behavior for calibration call sites.
#[derive(Debug, Clone, Default)]
pub struct CodannaDocsArbitrationPolicy {
    /// Serving scope label at retrieval time.
    pub scope: String,
    /// Ambiguity lists candidates instead of composing prose.
    pub list_only: bool,
    /// Whether a project card was rendered for this request.
    pub card_present: bool,
    /// Use deterministic task-value precedence instead of judge labels.
    pub explain_precedence: bool,
    /// Allow structural admission expansion and sibling qualification.
    pub explain_section_expansion: bool,
}

impl CodannaDocsArbitrationPolicy {
    /// Build from per-request presentation facts.
    #[must_use]
    pub fn new(scope: impl Into<String>, list_only: bool, card_present: bool) -> Self {
        Self {
            scope: scope.into(),
            list_only,
            card_present,
            explain_precedence: false,
            explain_section_expansion: false,
        }
    }

    /// Enable the deterministic docs precedence decision.
    #[must_use]
    pub fn with_explain_precedence(mut self, enabled: bool) -> Self {
        self.explain_precedence = enabled;
        self
    }

    /// Enable the structural docs admission expansion/qualification path.
    #[must_use]
    pub fn with_section_expansion(mut self, enabled: bool) -> Self {
        self.explain_section_expansion = enabled;
        self
    }
}

impl fluent_grounding::grounded::DocsArbitrationPolicy for CodannaDocsArbitrationPolicy {
    fn arbitrate<'a>(
        &'a self,
        input: fluent_grounding::grounded::DocsArbitrationInput<'a>,
    ) -> fluent_grounding::grounded::ArbitrateFuture<'a> {
        // Decode both sides once, then run the shared clearing and
        // qualification rules. Effective judge marks (last relevance
        // advisory, else payload snapshot) mirror native
        // overwrite-on-rejudge, so coverage and labels read what the
        // stages saw.
        let items: Vec<crate::explain::evidence::EvidenceItem> = input
            .records
            .iter()
            .map(CodannaPayloadCodec::item_for_rank)
            .collect();
        let mut sections = Vec::with_capacity(input.docs.len());
        let mut ids = Vec::with_capacity(input.docs.len());
        for doc in input.docs {
            let Some(section) = CodannaPayloadCodec::doc_section_for_record(doc) else {
                continue;
            };
            ids.push(doc.id.clone());
            sections.push(section);
        }
        let code_terms = crate::explain::evidence::order_terms(&input.plan.query);
        let doc_terms = crate::explain::docs::required_terms(&input.plan.query);
        let route = input.plan.route.as_str();
        let fixed_route = matches!(
            self.scope.as_str(),
            "file" | "document" | "project" | "single-symbol"
        ) || route == crate::query::Intent::Exact.label();
        let mut withheld: Vec<fluent_grounding::grounded::EvidenceId> = Vec::new();
        if crate::explain::evidence::docs_should_clear_with_policy(
            &items,
            &sections,
            &code_terms,
            &doc_terms,
            fixed_route,
            self.list_only,
            self.explain_precedence,
            self.explain_section_expansion,
        ) {
            withheld.extend(ids.iter().cloned());
        }
        // Qualification retain (moved from answer mapping): empty pools
        // and doc-led answers render only task-qualified sections, and
        // only when a qualified section exists at all.
        let has_qualified = sections.iter().any(|section| {
            crate::explain::docs::qualifies_with_expansion(
                section,
                &doc_terms,
                self.explain_section_expansion,
            )
        });
        let empty_pool = input.records.is_empty() && !self.card_present && self.scope != "document";
        let doc_leads = has_qualified
            && !self.list_only
            && self.scope != "document"
            && self.scope != "file"
            && self.scope != "single-symbol"
            && route != crate::query::Intent::CallerSeeking.label()
            && route != crate::query::Intent::Exact.label();
        if has_qualified && (empty_pool || doc_leads) {
            for (section, id) in sections.iter().zip(ids.iter()) {
                if !crate::explain::docs::qualifies_with_expansion(
                    section,
                    &doc_terms,
                    self.explain_section_expansion,
                ) && !withheld.contains(id)
                {
                    withheld.push(id.clone());
                }
            }
        }
        Box::pin(async move {
            Ok(fluent_grounding::grounded::DocsArbitrationOutcome {
                withheld,
                gaps: Vec::new(),
            })
        })
    }
}
