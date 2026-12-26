//! Decision adapter: Codanna points over the shared stack.
//!
//! Shadow by default and keep-all; enforcement only through a passing
//! calibrated gate. No ad-hoc thresholds.
//!
//! [`codanna_judgment_stage`] builds the production judgment leg over the
//! generic [`LlmJudgmentStage`]: native state/excerpt mapping, settings
//! capacity/excerpt limits, caller-owned cache/breaker sized like the
//! native ladder, and the relevance backend behind a thin decide bridge
//! (one multi-question round trip per shared state, the native judge
//! shape). [`CodannaChoiceStage`] floats a choice winner keep-all over
//! the native choice scorers. Nothing here dials when disabled,
//! unconfigured, or backend-less; enforcement stays with callers that
//! already earn it.

use std::sync::Arc;

use fluent_decision::decision::{
    DecideBackend, DecideRequest, Decision, DecisionBreaker, DecisionCache, DecisionError,
    DecisionTransport, anonymize_hook,
};
use fluent_grounding::grounded::{
    AdvisoryMark, ChoiceFuture, ChoiceInput, ChoiceOutcome, ChoiceStage, EvidenceId, Gap, GapKind,
    JudgmentProjection, JudgmentStage, LlmJudgmentStage,
};

use crate::config::Settings;
use crate::decision::{
    DecisionPoint, JudgeBackend, ModelRole, PointAuthority, backend_for,
    backend_for_relevance_spec,
    ladder::{LADDER_BREAKER_COOLDOWN_MS, LADDER_BREAKER_THRESHOLD, LADDER_CACHE_CAPACITY},
    truncate_excerpt,
};

/// Resolve the serving authority for one decision point: an earned,
/// dataset-pinned registry entry for its exact model/prompt triple, and an
/// explicit enforce posture in settings. Everything else stays shadow.
pub(crate) fn point_authority(settings: &Settings, point: DecisionPoint) -> Option<PointAuthority> {
    let decision = &settings.models.decision;
    if decision.mode != "enforce" || !decision.is_active() {
        return None;
    }
    let registry = crate::decision::load_registry(settings);
    crate::decision::authorize_gate(
        registry.as_ref(),
        point,
        point.version(),
        &crate::decision::model_fingerprint(&decision.model),
    )
}

/// Relevance-point authority for the serving judgment stage.
pub(crate) fn relevance_authority(settings: &Settings) -> Option<PointAuthority> {
    point_authority(settings, DecisionPoint::RecallRelevance)
}

/// Thin bridge: a Codanna judge backend behind the shared decide contract.
///
/// One multi-question round trip per shared state (the native judge
/// shape); sequential per-state otherwise. Maps score verdicts to
/// decisions (top-1 mass stays the confidence) and faults across
/// unchanged. No threshold, prompt, registry, or transport of its own.
pub struct JudgeBackendBridge {
    backend: Arc<dyn crate::decision::client::DecideBackend>,
    model: String,
    version: u64,
    service: Arc<crate::explain::ExplainService>,
}

impl JudgeBackendBridge {
    /// Wrap one resolved backend with audit identity.
    #[must_use]
    pub fn new(
        backend: Box<dyn crate::decision::client::DecideBackend>,
        model: String,
        version: u64,
    ) -> Self {
        Self {
            backend: backend.into(),
            model,
            version,
            service: Arc::new(crate::explain::ExplainService::default()),
        }
    }

    fn decision(
        &self,
        verdict: crate::decision::client::ScoreVerdict,
    ) -> Result<Decision, DecisionError> {
        if verdict.distribution.is_empty() {
            return Err(DecisionError::Decode("empty distribution".to_string()));
        }
        let mut distribution: Vec<(String, f64)> = Vec::with_capacity(verdict.distribution.len());
        for (label, mass) in &verdict.distribution {
            if !mass.is_finite() {
                return Err(DecisionError::Decode(format!(
                    "non-finite mass for {label:?}"
                )));
            }
            distribution.push((label.clone(), f64::from(*mass)));
        }
        Decision::from_distribution(
            &verdict.label,
            distribution,
            self.model.clone(),
            self.version,
            0,
            false,
        )
        .map_err(|error| DecisionError::Decode(error.to_string()))
    }
}

impl DecideBackend for JudgeBackendBridge {
    fn decide(
        &self,
        request: DecideRequest,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<Decision, DecisionError>> + Send + '_>,
    > {
        Box::pin(async move {
            self.decide_batch(vec![request])
                .await
                .into_iter()
                .next()
                .unwrap_or_else(|| {
                    Err(DecisionError::Unavailable(
                        "judge returned no verdict".into(),
                    ))
                })
        })
    }

    fn decide_batch(
        &self,
        requests: Vec<DecideRequest>,
    ) -> fluent_decision::decision::BatchFuture<'_> {
        // Group by shared state: one native judge call per state, outputs
        // aligned with inputs. The stage sends one state per pool, so the
        // common path is a single round trip — the native dial shape.
        let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
        for (index, request) in requests.iter().enumerate() {
            match groups.iter_mut().find(|(state, _)| *state == request.state) {
                Some((_, indices)) => indices.push(index),
                None => groups.push((request.state.clone(), vec![index])),
            }
        }
        Box::pin(async move {
            let mut outcomes: Vec<Option<Result<Decision, DecisionError>>> =
                requests.iter().map(|_| None).collect();
            for (state, indices) in &groups {
                let excerpts: Vec<String> = indices
                    .iter()
                    .map(|&i| requests[i].question.clone())
                    .collect();
                let backend = Arc::clone(&self.backend);
                let state = state.clone();
                let answer = self
                    .service
                    .run_blocking(move || backend.judge(&state, &excerpts))
                    .await;
                let batch = answer
                    .map_err(|error| {
                        DecisionError::Unavailable(format!("judge task failed: {error}"))
                    })
                    .and_then(|answer| {
                        answer
                            .map(|output| output.verdicts)
                            .map_err(|fault| match fault {
                                crate::decision::DecisionFault::Unavailable(detail) => {
                                    DecisionError::Unavailable(detail)
                                }
                                crate::decision::DecisionFault::Rejected(detail) => {
                                    DecisionError::Rejected(detail)
                                }
                                crate::decision::DecisionFault::Decode(detail) => {
                                    DecisionError::Decode(detail)
                                }
                            })
                    });
                match batch {
                    Ok(verdicts) => {
                        for (slot, verdict) in indices.iter().zip(verdicts) {
                            outcomes[*slot] = Some(self.decision(verdict));
                        }
                        for slot in indices {
                            if outcomes[*slot].is_none() {
                                outcomes[*slot] = Some(Err(DecisionError::Unavailable(
                                    "judge returned fewer verdicts than excerpts".to_string(),
                                )));
                            }
                        }
                    }
                    Err(error) => {
                        for slot in indices {
                            let detail = error.to_string();
                            outcomes[*slot] = Some(Err(match &error {
                                DecisionError::Unavailable(_) => DecisionError::Unavailable(detail),
                                DecisionError::Rejected(_) => DecisionError::Rejected(detail),
                                DecisionError::Decode(_) => DecisionError::Decode(detail),
                            }));
                        }
                    }
                }
            }
            outcomes
                .into_iter()
                .map(|slot| {
                    slot.unwrap_or_else(|| {
                        Err(DecisionError::Unavailable("missing batch slot".to_string()))
                    })
                })
                .collect()
        })
    }
}

/// Adapter judgment projection: the native wire mapping.
///
/// With no analyst/context hook this is the bare question (truncated to
/// the excerpt cap), exactly what native `judge_advisory` sends. When the
/// live adapter supplies the request context and the governed chat
/// analyst's validated hypothesis, the decision model receives that
/// bounded structured state so chat and decision legs compose one question.
/// Excerpts are the served record texts (already excerpt-capped at
/// retrieval). No second prompt shape.
pub struct CodannaJudgmentProjection {
    excerpt_cap: usize,
    analysis: Option<super::analysis::AnalysisSlot>,
    context_hint: Option<String>,
    branches: Vec<crate::documents::tree::DocBranchContext>,
}

impl CodannaJudgmentProjection {
    /// Build with the configured excerpt cap (bare-question compatible).
    #[must_use]
    pub fn new(excerpt_cap: usize) -> Self {
        Self {
            excerpt_cap: excerpt_cap.max(1),
            analysis: None,
            context_hint: None,
            branches: Vec::new(),
        }
    }

    /// Attach the governed analyst slot; when a validated hypothesis is
    /// present it frames the decision-model state.
    #[must_use]
    pub fn with_analysis(mut self, analysis: super::analysis::AnalysisSlot) -> Self {
        self.analysis = Some(analysis);
        self
    }

    /// Attach the bounded deterministic request context summary.
    #[must_use]
    pub fn with_context_hint(mut self, context_hint: impl Into<String>) -> Self {
        self.context_hint = Some(context_hint.into());
        self
    }

    /// Attach bounded document branch orientation context.
    #[must_use]
    pub fn with_branches(
        mut self,
        branches: Vec<crate::documents::tree::DocBranchContext>,
    ) -> Self {
        self.branches = branches;
        self
    }
}

impl JudgmentProjection for CodannaJudgmentProjection {
    fn state(
        &self,
        query: &fluent_grounding::grounded::Query,
        _plan: &fluent_grounding::grounded::Plan,
    ) -> String {
        let report = self
            .analysis
            .as_ref()
            .and_then(|slot| common_core::sync::lock(slot).clone());
        let composed = super::analysis::compose_decision_state(
            &query.text,
            report.as_ref(),
            self.context_hint.as_deref(),
            &self.branches,
        );
        truncate_excerpt(&composed, self.excerpt_cap)
    }

    fn excerpt(&self, record: &fluent_grounding::grounded::EvidenceRecord) -> String {
        record.text.clone()
    }
}

/// Production judgment stage over the shared decision stack.
///
/// Shadow keep-all: marks and metadata-only audits; never reorders or
/// drops. `None` when disabled, invalid, backend-less, or unbuildable —
/// zero dials, and the deterministic auth label names the cause.
/// Capacity/excerpt limits come from settings; no hidden defaults.
#[must_use]
pub fn codanna_judgment_stage(settings: &Settings) -> Option<Arc<dyn JudgmentStage>> {
    judgment_stage(
        settings,
        Arc::new(crate::explain::ExplainService::default()),
    )
}

pub(crate) fn judgment_stage(
    settings: &Settings,
    service: Arc<crate::explain::ExplainService>,
) -> Option<Arc<dyn JudgmentStage>> {
    judgment_stage_with_context(settings, service, None, None, Vec::new())
}

pub(crate) fn judgment_stage_with_context(
    settings: &Settings,
    service: Arc<crate::explain::ExplainService>,
    analysis: Option<super::analysis::AnalysisSlot>,
    context_hint: Option<String>,
    branches: Vec<crate::documents::tree::DocBranchContext>,
) -> Option<Arc<dyn JudgmentStage>> {
    let authority =
        relevance_authority(settings).filter(|_| settings.models.decision_gates.suppress);
    judgment_stage_with_authority(
        settings,
        service,
        analysis,
        context_hint,
        branches,
        authority,
    )
}

pub(crate) fn judgment_stage_with_authority(
    settings: &Settings,
    service: Arc<crate::explain::ExplainService>,
    analysis: Option<super::analysis::AnalysisSlot>,
    context_hint: Option<String>,
    branches: Vec<crate::documents::tree::DocBranchContext>,
    authority: Option<PointAuthority>,
) -> Option<Arc<dyn JudgmentStage>> {
    use fluent_grounding::grounded::JudgmentMode;
    let decision = &settings.models.decision;
    if !decision.enabled || decision.validate().is_err() {
        return None;
    }
    let spec = DecisionPoint::RecallRelevance.spec(settings);
    let backend = backend_for_relevance_spec(settings, &spec)?;
    let transport = DecisionTransport::local_only().with_redact(anonymize_hook());
    let cache = DecisionCache::try_new(LADDER_CACHE_CAPACITY).ok()?;
    let breaker =
        DecisionBreaker::new(LADDER_BREAKER_THRESHOLD, LADDER_BREAKER_COOLDOWN_MS).ok()?;
    let model = decision.model.clone();
    let fingerprint = fluent_llm::chat_transport::model_fingerprint(&model);
    let mut bridge = JudgeBackendBridge::new(backend.into_boxed(), model.clone(), spec.version);
    bridge.service = service;
    let mut projection = CodannaJudgmentProjection::new(decision.max_excerpt_chars);
    if let Some(analysis) = analysis {
        projection = projection.with_analysis(analysis);
    }
    if let Some(context_hint) = context_hint {
        projection = projection.with_context_hint(context_hint);
    }
    if !branches.is_empty() {
        projection = projection.with_branches(branches);
    }
    let stage = LlmJudgmentStage::new(
        spec,
        transport,
        cache,
        breaker,
        Some(Arc::new(bridge) as Arc<dyn fluent_decision::decision::DecideBackend>),
        None,
        JudgmentMode::Shadow,
        settings.models.decision.base_url.clone(),
        model,
        fingerprint,
    )
    .ok()?
    .with_candidate_limit(decision.max_candidates)
    .with_excerpt_chars(decision.max_excerpt_chars)
    .with_projection(Arc::new(projection));
    let stage: Arc<dyn JudgmentStage> = Arc::new(stage);
    match authority {
        Some(authority) => Some(Arc::new(CalibratedJudgmentStage {
            inner: stage,
            act: authority.act,
            review: authority.review,
        })),
        None => Some(stage),
    }
}

/// Applies one earned relevance point to the shared shadow stage's marks:
/// keep-all except rows classified `Drop` by the calibrated threshold pair.
/// Unregistered/shadow requests never construct this wrapper, so shadow bytes
/// stay identical to the shared stage.
struct CalibratedJudgmentStage {
    inner: Arc<dyn JudgmentStage>,
    act: f32,
    review: f32,
}

impl JudgmentStage for CalibratedJudgmentStage {
    fn judge(
        &self,
        input: fluent_grounding::grounded::JudgmentInput<'_>,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = fluent_grounding::grounded::JudgmentOutcome>
                + Send
                + '_,
        >,
    > {
        let inner = Arc::clone(&self.inner);
        let act = self.act;
        let review = self.review;
        let query = input.query.clone();
        let plan = input.plan.clone();
        let records = input.records.to_vec();
        Box::pin(async move {
            let borrowed = fluent_grounding::grounded::JudgmentInput {
                query: &query,
                plan: &plan,
                records: &records,
            };
            let mut outcome = inner.judge(borrowed).await;
            let mut drops: Vec<EvidenceId> = Vec::new();
            for (id, mark) in &outcome.marks {
                if crate::decision::classify_verdict(
                    &mark.label,
                    mark.confidence.unwrap_or(0.0) as f32,
                    act,
                    review,
                ) == crate::decision::RowKind::Drop
                    && !drops.contains(id)
                {
                    drops.push(id.clone());
                }
            }
            outcome.authorized_drops.extend(drops);
            outcome
        })
    }
}

/// Pure position mapping for one choice proposal: float, shadow, decline,
/// or silence. Mirrors the native choice gate outcomes without dialing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChoiceAction {
    /// Float the winner first, keep-all.
    Float {
        /// Winner position in served order.
        position: usize,
    },
    /// Valid proposal that changes nothing (already first or out of range);
    /// named, order preserved.
    Shadow {
        /// Proposed position.
        position: usize,
    },
    /// A remote backend declined to choose; order preserved, fault named.
    Declined,
    /// A local backend abstained by design; nothing named.
    Silent,
}

/// Map one choice proposal onto its serving action.
#[must_use]
pub fn resolve_choice_position(position: Option<usize>, len: usize, remote: bool) -> ChoiceAction {
    match position {
        Some(position) if position > 0 && position < len => ChoiceAction::Float { position },
        Some(position) => ChoiceAction::Shadow { position },
        None if remote => ChoiceAction::Declined,
        None => ChoiceAction::Silent,
    }
}

/// Order-only choice stage over the native choice scorers.
///
/// Floats the choice winner keep-all (marks carry the `choice` rung and a
/// `choice-floated` gap; already-first proposals keep order with a
/// `choice-shadow` gap). Invalid or absent proposals preserve order; a
/// remote decline is named `choice-declined` for the notes channel. Never
/// drops rows, never changes membership, never invents positions.
pub struct CodannaChoiceStage {
    backend: Arc<JudgeBackend>,
    settings: Arc<Settings>,
    list_only: bool,
    analysis: Option<super::analysis::AnalysisSlot>,
    /// Explicit structured-analyst mode (protocol behavior: fresh-pool
    /// filter and keep-all shadow outcome), separate from the slot's
    /// hypothesis presence (state composition and disambiguation).
    structured_analyst: bool,
    /// Earned choice-point authorities; absent means shadow keep-all.
    rerank_authority: Option<PointAuthority>,
    disambiguate_authority: Option<PointAuthority>,
    context_hint: Option<String>,
    branches: Vec<crate::documents::tree::DocBranchContext>,
    service: Arc<crate::explain::ExplainService>,
}

impl CodannaChoiceStage {
    /// Build over a resolved backend; callers own the eligibility gate
    /// (recall/list multi-row pools), so construction never dials.
    #[must_use]
    pub fn new(backend: JudgeBackend, settings: Arc<Settings>, list_only: bool) -> Self {
        let choice_enabled = settings.models.decision_gates.choice;
        let rerank_authority = if choice_enabled {
            point_authority(&settings, DecisionPoint::RecallRerank)
        } else {
            None
        };
        let disambiguate_authority = if choice_enabled {
            point_authority(&settings, DecisionPoint::SteerDisambiguate)
        } else {
            None
        };
        Self {
            backend: Arc::new(backend),
            settings,
            list_only,
            analysis: None,
            structured_analyst: false,
            rerank_authority,
            disambiguate_authority,
            context_hint: None,
            branches: Vec::new(),
            service: Arc::new(crate::explain::ExplainService::default()),
        }
    }

    /// Attach the analyst slot and enable structured-analyst mode (the
    /// historical live wiring: slot present means structured).
    #[must_use]
    pub fn with_analysis(mut self, analysis: super::analysis::AnalysisSlot) -> Self {
        self.analysis = Some(analysis);
        self.structured_analyst = true;
        self
    }

    /// Set structured-analyst mode explicitly, independent of the slot.
    #[must_use]
    pub fn with_structured_analyst(mut self, structured: bool) -> Self {
        self.structured_analyst = structured;
        self
    }

    fn winner_mark(
        &self,
        record: &fluent_grounding::grounded::EvidenceRecord,
    ) -> Option<(EvidenceId, AdvisoryMark)> {
        let label =
            crate::explain::adapter::payload::CodannaPayloadCodec::effective_judge_label(record)?;
        let confidence = record
            .advisories
            .iter()
            .rev()
            .find(|mark| mark.kind == "relevance")
            .and_then(|mark| mark.confidence)
            .unwrap_or(0.0) as f32;
        Some((
            record.id.clone(),
            AdvisoryMark::new("relevance", label)
                .with_rung("choice")
                .with_confidence(f64::from(confidence)),
        ))
    }
}

impl ChoiceStage for CodannaChoiceStage {
    fn choose<'a>(&'a self, input: ChoiceInput<'a>) -> ChoiceFuture<'a> {
        if input.records.len() < 2 {
            return Box::pin(async move { ChoiceOutcome::default() });
        }
        let excerpt_cap = self.settings.models.decision.max_excerpt_chars.max(1);
        let report = self
            .analysis
            .as_ref()
            .and_then(|slot| common_core::sync::lock(slot).clone());
        let composed = super::analysis::compose_decision_state(
            &input.query.text,
            report.as_ref(),
            self.context_hint.as_deref(),
            &self.branches,
        );
        let state = truncate_excerpt(&composed, excerpt_cap);
        let pool: Vec<_> = input
            .records
            .iter()
            .enumerate()
            .filter(|(_, record)| !self.structured_analyst || record.freshness.is_fresh())
            .take(6)
            .collect();
        if pool.len() < 2 {
            return Box::pin(async { ChoiceOutcome::default() });
        }
        let excerpts: Vec<_> = pool.iter().map(|(_, record)| record.text.clone()).collect();
        let disambiguate = self.list_only
            || self.analysis.as_ref().is_some_and(|slot| {
                common_core::sync::lock(slot)
                    .as_ref()
                    .and_then(|report| report.hypothesis.as_ref())
                    .is_some_and(|hypothesis| {
                        matches!(
                            hypothesis.question,
                            super::analysis::ClosedQuestion::Disambiguation
                        )
                    })
            });
        let backend = Arc::clone(&self.backend);
        let settings = Arc::clone(&self.settings);
        let blocking_settings = Arc::clone(&settings);
        let authority = if disambiguate {
            self.disambiguate_authority.clone()
        } else {
            self.rerank_authority.clone()
        };
        let structured_analyst = self.structured_analyst;
        Box::pin(async move {
            let chosen = self
                .service
                .run_blocking(move || {
                    if disambiguate {
                        crate::decision::disambiguate_best_verdict(
                            &backend,
                            &blocking_settings,
                            &state,
                            &excerpts,
                        )
                    } else {
                        crate::decision::judge_choice_best_verdict(
                            &backend,
                            &blocking_settings,
                            &state,
                            &excerpts,
                        )
                    }
                })
                .await;
            let Ok(chosen) = chosen else {
                return ChoiceOutcome {
                    degraded: true,
                    gaps: vec![Gap::new(
                        GapKind::new("choice-declined"),
                        "decision task failed; deterministic order kept",
                    )],
                    ..ChoiceOutcome::default()
                };
            };
            let (position, verdict) = match chosen {
                Some((position, verdict)) => (Some(position), Some(verdict)),
                None => (None, None),
            };
            let remote = self.backend.kind() == "remote";
            let mapped = position.and_then(|position| pool.get(position).map(|(index, _)| *index));
            let authorized = authority.is_some();
            let mut outcome = ChoiceOutcome::default();
            if let (Some(authority), Some(verdict)) = (&authority, &verdict)
                && position.is_some()
            {
                let distribution: Vec<(String, f64)> = verdict
                    .distribution
                    .iter()
                    .map(|(label, mass)| (label.clone(), f64::from(*mass)))
                    .collect();
                let allowed = Decision::from_distribution(
                    &verdict.label,
                    distribution,
                    settings.models.decision.model.clone(),
                    authority.point.version(),
                    0,
                    false,
                )
                .ok()
                .map(|decision| decision.with_question_id(authority.point.id()))
                .is_some_and(|decision| authority.gate.authorizes(&decision));
                if !allowed {
                    let citation = position
                        .and_then(|position| pool.get(position))
                        .map(|(index, _)| input.records[*index].citation.key.as_str())
                        .unwrap_or("candidate");
                    outcome.gaps.push(Gap::new(
                        GapKind::new("choice-shadow"),
                        format!(
                            "choice proposal below the calibrated act threshold for {}: {citation}; deterministic order kept",
                            authority.point.id()
                        ),
                    ));
                    return outcome;
                }
            }
            let action = resolve_choice_position(mapped, input.records.len(), remote);
            match action {
                ChoiceAction::Float { position } | ChoiceAction::Shadow { position }
                    if structured_analyst && !authorized =>
                {
                    outcome.gaps.push(Gap::new(
                        GapKind::new("choice-shadow"),
                        format!(
                            "advisory {} selected {}; deterministic order kept",
                            if disambiguate {
                                "disambiguation"
                            } else {
                                "relevance choice"
                            },
                            input.records[position].citation.key
                        ),
                    ));
                }
                ChoiceAction::Float { position } => {
                    if let Some(record) = input.records.get(position)
                        && let Some(mark) = self.winner_mark(record)
                    {
                        outcome.marks.push(mark);
                    }
                    outcome.permutation = None;
                    outcome.position = Some(position);
                    outcome.gaps.push(Gap::new(
                        GapKind::new("choice-floated"),
                        format!(
                            "choice proposed position {position}; winner floats first, keep-all"
                        ),
                    ));
                }
                ChoiceAction::Shadow { position } => {
                    outcome.gaps.push(Gap::new(
                        GapKind::new("choice-shadow"),
                        format!(
                            "choice proposed position {position}; already first, order unchanged"
                        ),
                    ));
                }
                ChoiceAction::Declined => {
                    outcome.degraded = true;
                    outcome.gaps.push(Gap::new(
                        GapKind::new("choice-declined"),
                        "remote choice declined to choose; deterministic order kept".to_string(),
                    ));
                }
                ChoiceAction::Silent => {}
            }
            outcome
        })
    }
}

/// Production choice stage over the native choice scorers.
///
/// `None` when the decision leg is inactive or backend-less (zero dials,
/// order preserved). The caller owns the route gate (recall/list
/// multi-row pools), mirroring the native choice gate.
#[must_use]
pub fn codanna_choice_stage(settings: &Settings, list_only: bool) -> Option<Arc<dyn ChoiceStage>> {
    choice_stage(
        settings,
        list_only,
        None,
        Arc::new(crate::explain::ExplainService::default()),
    )
}

pub(crate) fn choice_stage(
    settings: &Settings,
    list_only: bool,
    analysis: Option<super::analysis::AnalysisSlot>,
    service: Arc<crate::explain::ExplainService>,
) -> Option<Arc<dyn ChoiceStage>> {
    choice_stage_with_context(settings, list_only, analysis, None, Vec::new(), service)
}

pub(crate) fn choice_stage_with_context(
    settings: &Settings,
    list_only: bool,
    analysis: Option<super::analysis::AnalysisSlot>,
    context_hint: Option<String>,
    branches: Vec<crate::documents::tree::DocBranchContext>,
    service: Arc<crate::explain::ExplainService>,
) -> Option<Arc<dyn ChoiceStage>> {
    if !settings.models.decision.is_active() {
        return None;
    }
    let backend = backend_for(ModelRole::Decision, settings)?;
    let mut stage = CodannaChoiceStage::new(backend, Arc::new(settings.clone()), list_only);
    stage.structured_analyst = analysis.is_some();
    stage.analysis = analysis;
    stage.context_hint = context_hint;
    stage.branches = branches;
    stage.service = service;
    Some(Arc::new(stage))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fluent_grounding::grounded::{Plan, Query};

    #[test]
    fn judgment_projection_state_is_bounded_by_excerpt_cap_with_oversized_branches() {
        let branches = (0..50)
            .map(|i| crate::documents::DocBranchContext {
                file: format!("docs/guide-{i}.md"),
                title: Some("A very long heading ".repeat(40)),
                matched: vec!["matched-heading ".repeat(30)],
                outline: vec!["outline-entry ".repeat(30)],
            })
            .collect();
        let projection = CodannaJudgmentProjection::new(256).with_branches(branches);
        let state = projection.state(
            &Query::new("what is multiply"),
            &Plan::new("what is multiply", "definition"),
        );
        assert!(
            state.chars().count() <= 256,
            "composed state respects the excerpt cap: {} chars",
            state.chars().count()
        );
    }
}
