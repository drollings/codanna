//! Request-scoped adapter context: presentation facts, no policy.
//!
//! Populated once per query from the planner output and the shared
//! retrieval bundle. Stores only presentation facts (plan twins, route
//! facts, card material, recall facts); never recomputes substantiation,
//! grounding, ranking, collapse, or retrieval. The answer projection
//! reads this context plus the generic answer.

use crate::query::Intent;

/// Presentation facts for one generic explain request.
#[derive(Debug, Clone)]
pub struct RequestContext {
    /// Question as asked.
    pub query: String,
    /// Routing target label.
    pub intent: Intent,
    /// Planner self-doubt for display.
    pub confidence: f32,
    /// Subject terms for display.
    pub subject: Vec<String>,
    /// Planned searches for display.
    pub planned_searches: Vec<String>,
    /// Serving scope label at retrieval time.
    pub scope: String,
    /// Top query domain, or general.
    pub domain: String,
    /// Ambiguity lists candidates instead of composing prose.
    pub list_only: bool,
    /// Rendered project card for orientation answers.
    pub card_text: Option<String>,
    /// Files the project card was built from.
    pub card_files: Vec<String>,
    /// Which recall rung served rows, when recall ran.
    pub recall_rung: Option<String>,
    /// Recall leg audit, when recall ran.
    pub recall_audit: Option<crate::query::RecallAudit>,
    /// Evidence keys fixed by recall legs.
    pub answer_keys: Vec<String>,
    /// Branch orientation for indexed documentation candidates.
    pub doc_branches: Vec<crate::documents::tree::DocBranchContext>,
    /// Whether chat stages are enabled for this request.
    pub chat_enabled: bool,
    /// Whether a chat endpoint is configured and usable.
    pub chat_usable: bool,
    /// Configured model identity, retained even when synthesis falls back.
    pub model_identity: crate::explain::synthesize::ModelIdentity,
    /// Judge authority line for display (deterministic when unjudged).
    pub auth: String,
    /// Calibrated enforcement authority line when a point is earned and
    /// active for this request; absent keeps the shadow advisory line.
    pub judge_auth: Option<String>,
}

/// Deterministic judge authority line for pools the judgment stage never
/// saw. Mirrors the native authority exactly: file listings carry the
/// file-scope line; card/project pools keep the evidence default (judgment
/// never runs there); otherwise the disabled branches of native
/// `judge_advisory` apply (disabled gate, or enabled gate with no
/// relevance backend). No dials, no verdicts.
#[must_use]
pub fn deterministic_auth_label(
    settings: &crate::config::Settings,
    scope: &str,
    has_card: bool,
) -> String {
    if scope == "file" {
        return crate::explain::evidence::FILE_SCOPE_AUTH.to_string();
    }
    if has_card || scope == "project" {
        return crate::explain::evidence::DEFAULT_AUTH.to_string();
    }
    let decision = &settings.models.decision;
    if !decision.enabled || decision.validate().is_err() {
        return "disabled: decision gate off".to_string();
    }
    let spec = crate::decision::DecisionPoint::RecallRelevance.spec(settings);
    if crate::decision::backend_for_relevance_spec(settings, &spec).is_none() {
        return crate::explain::evidence::DEFAULT_AUTH.to_string();
    }
    "unjudged: judgment stage not wired".to_string()
}

impl RequestContext {
    /// Build from the native plan, the shared retrieval bundle, and the
    /// deterministic auth label. Single retrieval: the bundle is built
    /// once per query and shared by every source. `chat_enabled` travels
    /// with the context so fallback wording matches native gating exactly.
    #[must_use]
    pub fn from_plan_and_bundle(
        planned: &crate::explain::plan::ExplainPlan,
        bundle: &crate::explain::retrieval::RetrievalBundle,
        settings: &crate::config::Settings,
        chat_enabled: bool,
    ) -> Self {
        let intent = crate::query::classify(&planned.query).intent;
        let model_identity =
            crate::explain::synthesize::ModelIdentity::from_settings(settings, chat_enabled);
        Self {
            query: planned.query.clone(),
            intent,
            confidence: planned.confidence,
            subject: planned.subject.clone(),
            planned_searches: planned.planned_searches.clone(),
            scope: bundle.facts.scope.clone(),
            domain: bundle.facts.domain.clone(),
            list_only: bundle.facts.list_only,
            card_text: bundle.card_text.clone().or(bundle.facts.card_text.clone()),
            card_files: if bundle.card_files.is_empty() {
                bundle.facts.card_files.clone()
            } else {
                bundle.card_files.clone()
            },
            recall_rung: bundle.facts.recall_rung.clone(),
            recall_audit: bundle.facts.recall_audit.clone(),
            answer_keys: bundle.facts.answer_keys.clone(),
            doc_branches: bundle.doc_branches.clone(),
            chat_enabled,
            chat_usable: model_identity.usable,
            model_identity,
            auth: deterministic_auth_label(
                settings,
                &bundle.facts.scope,
                bundle.card_text.is_some() || bundle.facts.card_text.is_some(),
            ),
            judge_auth: None,
        }
    }
}
