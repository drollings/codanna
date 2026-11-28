//! Shared-plane adapter: the same systemone judge behind the gate contract.
//!
//! The adapter talks the same protocol to the same endpoint as the legacy
//! client; only shaping (spec questions) and decode (logprob-aware
//! distribution) change. Served bytes stay legacy until calibration earns
//! the swap — the twin measures the difference meanwhile.

use std::time::Duration;

use fluent_llm::decision::{
    DecideBackend as FluentDecide, DecideRequest, Decision, DecisionError, DecisionKind,
    DecisionTransport, SystemOneBackend, anonymize_hook,
};

use super::client::{
    AuditRecord, DecideBackend, DecisionFault, JudgeOutput, ScoreVerdict, canonical_score_label,
    endpoint_host, model_fingerprint, next_call_id,
};
use super::endpoints::decision_selection;
use crate::config::Settings;

/// Adapter over the shared judge; remote-only like the legacy client.
pub struct FluentBackend {
    inner: SystemOneBackend,
    base_url: String,
    model: String,
    timeout: Duration,
    point: String,
    spec_version: u64,
}

impl FluentBackend {
    /// Build over an endpoint; construction never dials.
    pub fn new(base_url: &str, model: &str, timeout_ms: u64) -> Self {
        // Explicit remote opt-in with the single redaction hook: privacy
        // holds on every send, and the loopback fast path stays silent
        // only when nothing secret-shaped is present.
        let transport = DecisionTransport::local_only()
            .with_allow_remote(true)
            .with_redact(anonymize_hook());
        Self {
            inner: SystemOneBackend::new(base_url.to_string(), transport),
            base_url: base_url.to_string(),
            model: model.to_string(),
            timeout: Duration::from_millis(timeout_ms.max(1)),
            point: super::points::DecisionPoint::RecallRelevance.id().to_string(),
            spec_version: super::points::DecisionPoint::RecallRelevance.version(),
        }
    }

    /// Candidate for the shadow twin: some only when the remote leg is
    /// selected and addressed. The local leg has no HTTP surface, and a
    /// blank base would only fail at judge time.
    #[must_use]
    pub fn for_settings(settings: &Settings) -> Option<Self> {
        if decision_selection(settings) != Some("remote") {
            return None;
        }
        let resolved = settings
            .models
            .resolved(&settings.decision, &settings.semantic_search);
        if resolved.decision.base_url.trim().is_empty() {
            return None;
        }
        Some(Self::new(
            &resolved.decision.base_url,
            &resolved.decision.model,
            resolved.decision.timeout_ms,
        ))
    }

    /// Attribute subsequent judgments to another point.
    #[must_use]
    pub fn with_point(mut self, point: super::points::DecisionPoint) -> Self {
        self.point = point.id().to_string();
        self.spec_version = point.version();
        self
    }

    /// Audit skeleton; byte counts filled at the call site.
    fn audit_skeleton(&self, request_bytes: usize, response_bytes: usize) -> AuditRecord {
        AuditRecord {
            call_id: next_call_id(),
            model: self.model.clone(),
            host: endpoint_host(&super::client::decision_url(&self.base_url)),
            request_bytes,
            response_bytes,
            point: self.point.clone(),
            spec_version: self.spec_version,
            model_fingerprint: model_fingerprint(&self.model),
        }
    }
}

/// Map one shared verdict onto the gate taxonomy. Confidence stays the
/// top-1 mass and the label stays the top-1 label (canonicalized): peaked
/// versus flat shows up in the mass, never in a second threshold. A
/// degraded verdict is a decode fault — it degrades open downstream and
/// is never stored or served as judged.
fn map_decision(decided: &Decision) -> Result<ScoreVerdict, DecisionFault> {
    if decided.degraded {
        return Err(DecisionFault::Decode(
            "fluent degraded verdict; never served as judged".to_string(),
        ));
    }
    if decided.distribution.is_empty() {
        return Err(DecisionFault::Decode("empty distribution".to_string()));
    }
    let mut distribution: Vec<(String, f32)> = Vec::with_capacity(decided.distribution.len());
    for (label, mass) in &decided.distribution {
        if !mass.is_finite() {
            return Err(DecisionFault::Decode(format!(
                "non-finite mass for {label:?}"
            )));
        }
        distribution.push((canonical_score_label(label), *mass as f32));
    }
    distribution.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top1 = distribution[0].1;
    if !top1.is_finite() {
        return Err(DecisionFault::Decode(
            "non-finite top-1 confidence".to_string(),
        ));
    }
    Ok(ScoreVerdict {
        label: canonical_score_label(&decided.label),
        confidence: top1,
        distribution,
    })
}

/// Transport faults cross unchanged; the taxonomy already matches.
fn map_error(error: &DecisionError) -> DecisionFault {
    match error {
        DecisionError::Unavailable(detail) => DecisionFault::Unavailable(detail.clone()),
        DecisionError::Rejected(detail) => DecisionFault::Rejected(detail.clone()),
        DecisionError::Decode(detail) => DecisionFault::Decode(detail.clone()),
    }
}

impl DecideBackend for FluentBackend {
    fn judge(&self, state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        if excerpts.is_empty() {
            return Ok(JudgeOutput {
                verdicts: Vec::new(),
                audit: self.audit_skeleton(0, 0),
            });
        }
        let requests: Vec<DecideRequest> = excerpts
            .iter()
            .map(|excerpt| DecideRequest {
                prompt: String::new(),
                state: state.to_string(),
                question: excerpt.clone(),
                options: Vec::new(),
                kind: DecisionKind::Score,
                version: self.spec_version,
                timeout: self.timeout,
                model: self.model.clone(),
            })
            .collect();
        // Shaped bytes, not wire bytes: the shared backend owns the exact
        // body. Response accounting follows the local-backend convention.
        let request_bytes: usize = requests
            .iter()
            .map(|r| r.prompt.len() + r.state.len() + r.question.len() + r.model.len())
            .sum();
        let inner = self.inner.clone();
        let outcomes = crate::semantic::remote::run_async(async move {
            inner.decide_batch(requests).await
        });
        let mut verdicts = Vec::with_capacity(outcomes.len());
        for outcome in outcomes {
            match outcome {
                Ok(decided) => verdicts.push(map_decision(&decided)?),
                Err(error) => return Err(map_error(&error)),
            }
        }
        let audit = self.audit_skeleton(request_bytes, verdicts.len() * 8);
        Ok(JudgeOutput {
            verdicts,
            audit,
        })
    }

    fn backend_name(&self) -> &'static str {
        "fluent"
    }
}
