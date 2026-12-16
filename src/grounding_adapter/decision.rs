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
    DecisionPoint, JudgeBackend, ModelRole, backend_for, backend_for_relevance_spec,
    ladder::{LADDER_BREAKER_COOLDOWN_MS, LADDER_BREAKER_THRESHOLD, LADDER_CACHE_CAPACITY},
    truncate_excerpt,
};

/// Thin bridge: a Codanna judge backend behind the shared decide contract.
///
/// One multi-question round trip per shared state (the native judge
/// shape); sequential per-state otherwise. Maps score verdicts to
/// decisions (top-1 mass stays the confidence) and faults across
/// unchanged. No threshold, prompt, registry, or transport of its own.
pub struct JudgeBackendBridge {
    backend: Box<dyn crate::decision::client::DecideBackend>,
    model: String,
    version: u64,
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
            backend,
            model,
            version,
        }
    }

    fn decide_one(&self, request: &DecideRequest) -> Result<Decision, DecisionError> {
        let output = self
            .backend
            .judge(&request.state, std::slice::from_ref(&request.question))
            .map_err(|fault| match fault {
                crate::decision::DecisionFault::Unavailable(detail) => {
                    DecisionError::Unavailable(detail)
                }
                crate::decision::DecisionFault::Rejected(detail) => {
                    DecisionError::Rejected(detail)
                }
                crate::decision::DecisionFault::Decode(detail) => DecisionError::Decode(detail),
            })?;
        let Some(verdict) = output.verdicts.into_iter().next() else {
            return Err(DecisionError::Unavailable(
                "judge returned no verdict".to_string(),
            ));
        };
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
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Decision, DecisionError>> + Send + '_>>
    {
        let result = self.decide_one(&request);
        Box::pin(async move { result })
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
                let excerpts: Vec<String> =
                    indices.iter().map(|&i| requests[i].question.clone()).collect();
                let batch = self.backend.judge(state, &excerpts)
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
                    });
                match batch {
                    Ok(verdicts) => {
                        for (slot, verdict) in indices.iter().zip(verdicts) {
                            let decision = if verdict.distribution.is_empty() {
                                Err(DecisionError::Decode("empty distribution".to_string()))
                            } else {
                                let pairs: Vec<(String, f64)> = verdict
                                    .distribution
                                    .iter()
                                    .map(|(label, mass)| (label.clone(), f64::from(*mass)))
                                    .collect();
                                Decision::from_distribution(
                                    &verdict.label,
                                    pairs,
                                    self.model.clone(),
                                    self.version,
                                    0,
                                    false,
                                )
                                .map_err(|error| DecisionError::Decode(error.to_string()))
                            };
                            outcomes[*slot] = Some(decision);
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
                                DecisionError::Unavailable(_) => {
                                    DecisionError::Unavailable(detail)
                                }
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
/// State is the bare question (truncated to the excerpt cap), exactly
/// what native `judge_advisory` sends; excerpts are the served record
/// texts (already excerpt-capped at retrieval). No second prompt shape.
pub struct CodannaJudgmentProjection {
    excerpt_cap: usize,
}

impl CodannaJudgmentProjection {
    /// Build with the configured excerpt cap.
    #[must_use]
    pub fn new(excerpt_cap: usize) -> Self {
        Self {
            excerpt_cap: excerpt_cap.max(1),
        }
    }
}

impl JudgmentProjection for CodannaJudgmentProjection {
    fn state(
        &self,
        query: &fluent_grounding::grounded::Query,
        _plan: &fluent_grounding::grounded::Plan,
    ) -> String {
        truncate_excerpt(&query.text, self.excerpt_cap)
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
    let bridge = JudgeBackendBridge::new(backend.into_boxed(), model.clone(), spec.version);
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
    .with_projection(Arc::new(CodannaJudgmentProjection::new(
        decision.max_excerpt_chars,
    )));
    Some(Arc::new(stage) as Arc<dyn JudgmentStage>)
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
pub fn resolve_choice_position(
    position: Option<usize>,
    len: usize,
    remote: bool,
) -> ChoiceAction {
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
    backend: JudgeBackend,
    settings: Arc<Settings>,
    list_only: bool,
}

impl CodannaChoiceStage {
    /// Build over a resolved backend; callers own the eligibility gate
    /// (recall/list multi-row pools), so construction never dials.
    #[must_use]
    pub fn new(backend: JudgeBackend, settings: Arc<Settings>, list_only: bool) -> Self {
        Self {
            backend,
            settings,
            list_only,
        }
    }

    fn winner_mark(
        &self,
        record: &fluent_grounding::grounded::EvidenceRecord,
    ) -> Option<(EvidenceId, AdvisoryMark)> {
        let label = crate::grounding_adapter::payload::CodannaPayloadCodec::effective_judge_label(
            record,
        )?;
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
        let state = truncate_excerpt(&input.query.text, excerpt_cap);
        let pool: Vec<String> = input
            .records
            .iter()
            .take(6)
            .map(|record| record.text.clone())
            .collect();
        let position = if self.list_only {
            crate::decision::disambiguate_best(&self.backend, &self.settings, &state, &pool)
        } else {
            crate::decision::judge_choice_best(&self.backend, &self.settings, &state, &pool)
        };
        let remote = self.backend.kind() == "remote";
        let action = resolve_choice_position(position, input.records.len(), remote);
        let mut outcome = ChoiceOutcome::default();
        match action {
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
                    format!("choice proposed position {position}; already first, order unchanged"),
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
        Box::pin(async move { outcome })
    }
}

/// Production choice stage over the native choice scorers.
///
/// `None` when the decision leg is inactive or backend-less (zero dials,
/// order preserved). The caller owns the route gate (recall/list
/// multi-row pools), mirroring the native choice gate.
#[must_use]
pub fn codanna_choice_stage(
    settings: &Settings,
    list_only: bool,
) -> Option<Arc<dyn ChoiceStage>> {
    if !settings.models.decision.is_active() {
        return None;
    }
    let backend = backend_for(ModelRole::Decision, settings)?;
    Some(Arc::new(CodannaChoiceStage::new(
        backend,
        Arc::new(settings.clone()),
        list_only,
    )) as Arc<dyn ChoiceStage>)
}
