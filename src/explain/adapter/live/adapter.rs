//! Codanna policy adapter over the generic grounding engine seams.

use std::sync::Arc;

use fluent_grounding::grounded::EvidenceSource;

/// Codanna domain adapter: supplies the generic engine with Codanna
/// planner/projection/rank/policies, the shared-retrieval sources, and
/// the optional model legs for one query. The builder's `adapter`
/// wiring fills absent policies from here; every decision remains a
/// Codanna-owned policy over the generic seams.
#[derive(Clone)]
pub(super) struct CodannaDomainAdapter {
    pub(super) rank: Arc<crate::explain::adapter::rank::InvestigationRank>,
    pub(super) sources: Vec<(String, Arc<dyn EvidenceSource>)>,
    pub(super) terms: Vec<String>,
    pub(super) document_path: bool,
    pub(super) refiner: Option<Arc<dyn fluent_grounding::grounded::EvidenceRefiner>>,
    pub(super) enricher: Option<Arc<dyn fluent_grounding::grounded::EvidenceEnricher>>,
    pub(super) fallback: Arc<dyn fluent_grounding::grounded::FallbackBodyPolicy>,
    pub(super) judgment: Option<Arc<dyn fluent_grounding::grounded::JudgmentStage>>,
    pub(super) choice: Option<Arc<dyn fluent_grounding::grounded::ChoiceStage>>,
    pub(super) chat: Option<Arc<dyn fluent_grounding::grounded::GovernedChatStage>>,
    pub(super) rescue: Option<fluent_grounding::grounded::RescueConfig>,
    pub(super) rescue_context: Option<Arc<dyn fluent_grounding::grounded::RescueContext>>,
    pub(super) post_rescue_judgment: bool,
    pub(super) doctrine_abstained: bool,
    pub(super) doctrine_reasons: Vec<String>,
    pub(super) prose_gate: bool,
    pub(super) docs_scope: String,
    pub(super) docs_list_only: bool,
    pub(super) docs_card_present: bool,
    pub(super) docs_section_expansion: bool,
    /// Frozen rank context for loop-active passes; absent on the
    /// ordinary single-pass path, where the context is built from the
    /// serving bundle as before. Read when the coordinator threads its
    /// frozen context into the final configured pass.
    #[allow(dead_code)]
    pub(super) rank_context_override: Option<Arc<crate::explain::rank::QueryRankContext>>,
}

impl fluent_grounding::grounded::DomainAdapter for CodannaDomainAdapter {
    fn sources(&self) -> Vec<(String, Arc<dyn EvidenceSource>)> {
        self.sources.clone()
    }

    fn planner(&self) -> Option<Arc<dyn fluent_grounding::grounded::Planner>> {
        Some(
            Arc::new(crate::explain::adapter::planner::CodannaPlanner::new())
                as Arc<dyn fluent_grounding::grounded::Planner>,
        )
    }

    fn projection(&self) -> Option<Arc<dyn fluent_grounding::grounded::RecordProjection>> {
        Some(
            Arc::new(crate::explain::adapter::projection::CodannaProjection)
                as Arc<dyn fluent_grounding::grounded::RecordProjection>,
        )
    }

    fn rank_policy(&self) -> Option<Arc<dyn fluent_grounding::grounded::RankPolicy>> {
        Some(self.rank.clone())
    }

    fn grounding_policy(&self) -> Option<Arc<dyn fluent_grounding::grounded::GroundingPolicy>> {
        // Serving parity: the abstention verdict is leg-owned in native
        // serving (measured inside recall legs; serving never withholds
        // rows on it, but substantiation vetoes narration on it). The
        // shared bundle carries that leg verdict, so the serving policy
        // replays it verbatim — never re-measuring over the served set
        // (which drifted: spurious abstentions on pools the legs had
        // already judged) and never dropping the veto (which let
        // synthesis dial on pools native withheld). The measuring
        // policy stays for calibration/unit paths.
        Some(Arc::new(
            crate::explain::adapter::grounding::CodannaGroundingPolicy::pass_through_with_doctrine(
                self.doctrine_abstained,
                self.doctrine_reasons.clone(),
            ),
        )
            as Arc<dyn fluent_grounding::grounded::GroundingPolicy>)
    }

    fn docs_admission(&self) -> Option<Arc<dyn fluent_grounding::grounded::DocsAdmissionPolicy>> {
        Some(Arc::new(
            crate::explain::adapter::docs::CodannaDocsAdmission::new(self.terms.clone())
                .for_document_path(self.document_path)
                .with_section_expansion(self.docs_section_expansion),
        )
            as Arc<dyn fluent_grounding::grounded::DocsAdmissionPolicy>)
    }

    fn docs_arbitration(
        &self,
    ) -> Option<Arc<dyn fluent_grounding::grounded::DocsArbitrationPolicy>> {
        Some(Arc::new(
            crate::explain::adapter::docs_arbitration::CodannaDocsArbitrationPolicy::new(
                self.docs_scope.clone(),
                self.docs_list_only,
                self.docs_card_present,
            )
            .with_section_expansion(self.docs_section_expansion),
        )
            as Arc<dyn fluent_grounding::grounded::DocsArbitrationPolicy>)
    }

    fn refiner(&self) -> Option<Arc<dyn fluent_grounding::grounded::EvidenceRefiner>> {
        self.refiner.clone()
    }

    fn enricher(&self) -> Option<Arc<dyn fluent_grounding::grounded::EvidenceEnricher>> {
        self.enricher.clone()
    }

    fn substantiation(&self) -> Option<Arc<dyn fluent_grounding::grounded::SubstantiationPolicy>> {
        Some(Arc::new(
            crate::explain::adapter::substantiation::CodannaSubstantiationPolicy::serving(
                self.prose_gate,
            ),
        )
            as Arc<dyn fluent_grounding::grounded::SubstantiationPolicy>)
    }

    fn fallback_body(&self) -> Option<Arc<dyn fluent_grounding::grounded::FallbackBodyPolicy>> {
        Some(Arc::clone(&self.fallback))
    }

    fn judgment(&self) -> Option<Arc<dyn fluent_grounding::grounded::JudgmentStage>> {
        self.judgment.clone()
    }

    fn choice(&self) -> Option<Arc<dyn fluent_grounding::grounded::ChoiceStage>> {
        self.choice.clone()
    }

    fn chat(&self) -> Option<Arc<dyn fluent_grounding::grounded::GovernedChatStage>> {
        self.chat.clone()
    }

    fn rescue(&self) -> Option<fluent_grounding::grounded::RescueConfig> {
        self.rescue.clone()
    }

    fn rescue_context(&self) -> Option<Arc<dyn fluent_grounding::grounded::RescueContext>> {
        self.rescue_context.clone()
    }

    fn post_rescue_judgment(&self) -> bool {
        self.post_rescue_judgment
    }
}
