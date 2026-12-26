//! Pure decision wire helpers plus remote judge shared by the gate.
//!
//! Pure fns stay free of I/O; the client below is the only HTTP caller.

use serde::Serialize;
use serde_json::{Map, Value};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Judged verdict: task-agnostic concentration, not correctness.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreVerdict {
    /// `irrelevant`, `partial`, or `relevant`.
    pub label: String,
    /// Top-1 distribution mass.
    pub confidence: f32,
    /// `(label, mass)` sorted by mass descending.
    pub distribution: Vec<(String, f32)>,
}

/// Decode faults; messages always name the offending field.
#[derive(Debug, Clone, PartialEq)]
pub enum ScoreDecodeError {
    /// Answer is not an object or lacks a usable `type`.
    BadType(String),
    /// `type` is not the `score` judgment this gate consumes.
    UnknownType(String),
    /// `label` missing or outside the three-way contract.
    MissingLabel(String),
    /// `probabilities` missing, empty, or unusable.
    BadDistribution(String),
    /// `confidence` present but non-numeric or non-finite.
    BadConfidence(String),
}

impl fmt::Display for ScoreDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadType(m) => write!(f, "decision answer type error: {m}"),
            Self::UnknownType(t) => write!(f, "decision answer unknown type: {t:?}"),
            Self::MissingLabel(m) => write!(f, "decision answer missing label: {m}"),
            Self::BadDistribution(m) => write!(f, "decision answer distribution error: {m}"),
            Self::BadConfidence(m) => write!(f, "decision answer confidence error: {m}"),
        }
    }
}

impl std::error::Error for ScoreDecodeError {}

/// Derive the endpoint path without ever panicking on short input.
#[must_use]
pub fn decision_url(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    // Cut query and fragment; the gate never signs them.
    if let Some(i) = s.find(['?', '#']) {
        s.truncate(i);
    }
    let trimmed = s.trim_end_matches('/').to_string();
    if trimmed.is_empty() {
        return "/v1/systemone".to_string();
    }
    if trimmed.ends_with("/v1/systemone") {
        return trimmed;
    }
    if trimmed.ends_with("/v1") {
        return format!("{trimmed}/systemone");
    }
    format!("{trimmed}/v1/systemone")
}

/// Build the logical batch body: one shared state, `q1..qN` score questions.
#[must_use]
pub fn batch_body(model: &str, state: &str, excerpts: &[String]) -> Value {
    batch_body_with_instructions(model, state, excerpts, &score_instructions())
}

/// Batch body with an explicit rubric; the served wire renders the pinned
/// spec here while `batch_body` keeps the frozen legacy words for the
/// hermetic battery. Same schema, same criteria — only words differ.
///
/// The excerpt rides in `instructions` (the model-visible channel), not
/// just `text`: the serving gateway scores what instructions name, and
/// a per-question `text` field alone leaves every verdict answering the
/// bare state. `text` is still carried for shape-compat with readers
/// that key excerpts off it.
#[must_use]
pub fn batch_body_with_instructions(
    model: &str,
    state: &str,
    excerpts: &[String],
    instructions: &str,
) -> Value {
    let mut questions = Map::new();
    for (i, text) in excerpts.iter().enumerate() {
        let key = format!("q{}", i + 1);
        questions.insert(
            key,
            Value::Object(
                [
                    ("type".to_string(), Value::String("score".to_string())),
                    ("text".to_string(), Value::String(text.clone())),
                    ("criteria".to_string(), score_criteria()),
                    (
                        "instructions".to_string(),
                        Value::String(format!("{instructions}\nExcerpt:\n{text}")),
                    ),
                ]
                .into_iter()
                .collect(),
            ),
        );
    }
    Value::Object(
        [
            ("model".to_string(), Value::String(model.to_string())),
            ("state".to_string(), Value::String(state.to_string())),
            ("questions".to_string(), Value::Object(questions)),
        ]
        .into_iter()
        .collect(),
    )
}

/// Human rubric for the score questions; the endpoint rejects bodies without it.
fn score_instructions() -> String {
    "Rate the relevance of the excerpt to the state on this scale: 0 = irrelevant, 50 = partial, 100 = relevant. Answer with a single score.".to_string()
}

/// The 0/50/100 contract both backends score against.
fn score_criteria() -> Value {
    Value::Array(vec![
        criteria_entry(0, "irrelevant"),
        criteria_entry(50, "partial"),
        criteria_entry(100, "relevant"),
    ])
}

fn criteria_entry(value: i64, label: &str) -> Value {
    Value::Object(
        [
            ("value".to_string(), Value::Number(value.into())),
            ("label".to_string(), Value::String(label.to_string())),
        ]
        .into_iter()
        .collect(),
    )
}

/// Build the choice wire body: one shared state, one question, positional
/// keys over the candidate excerpts. Same envelope as the score body;
/// only the question kind and criteria shape differ.
#[must_use]
pub fn choice_wire_body(
    model: &str,
    state: &str,
    candidates: &[(String, String)],
    instructions: &str,
) -> Value {
    let mut criteria = Map::new();
    for (key, excerpt) in candidates {
        criteria.insert(key.clone(), Value::String(excerpt.clone()));
    }
    let mut questions = Map::new();
    questions.insert(
        "q1".to_string(),
        Value::Object(
            [
                ("type".to_string(), Value::String("choice".to_string())),
                ("text".to_string(), Value::String(state.to_string())),
                ("criteria".to_string(), Value::Object(criteria)),
                (
                    "instructions".to_string(),
                    Value::String(instructions.to_string()),
                ),
            ]
            .into_iter()
            .collect(),
        ),
    );
    Value::Object(
        [
            ("model".to_string(), Value::String(model.to_string())),
            ("state".to_string(), Value::String(state.to_string())),
            ("questions".to_string(), Value::Object(questions)),
        ]
        .into_iter()
        .collect(),
    )
}

/// Map one `choice` answer to a verdict; the winning key is the label.
/// Decodes server-assembled systemone answers; fluent's `decode_choice`
/// assembles from raw chat logprobs instead (different layer, not a duplicate).
pub fn choice_from_answer(answer: &Value) -> Result<ScoreVerdict, ScoreDecodeError> {
    let obj = answer
        .as_object()
        .ok_or_else(|| ScoreDecodeError::BadType("answer must be a JSON object".to_string()))?;
    let kind = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| ScoreDecodeError::BadType("missing answer type".to_string()))?;
    if kind != "choice" {
        return Err(ScoreDecodeError::UnknownType(kind.to_string()));
    }
    let winner = obj
        .get("choice")
        .and_then(Value::as_str)
        .ok_or_else(|| ScoreDecodeError::MissingLabel("missing choice key".to_string()))?;
    let probs = obj
        .get("probabilities")
        .and_then(Value::as_object)
        .ok_or_else(|| ScoreDecodeError::BadDistribution("missing probabilities".to_string()))?;
    if probs.is_empty() {
        return Err(ScoreDecodeError::BadDistribution(
            "empty distribution".to_string(),
        ));
    }
    let mut distribution: Vec<(String, f32)> = Vec::with_capacity(probs.len());
    for (k, v) in probs {
        let mass = value_as_finite_f32(v).ok_or_else(|| {
            ScoreDecodeError::BadDistribution(format!("non-numeric mass for {k:?}"))
        })?;
        distribution.push((k.clone(), mass));
    }
    distribution.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top1 = distribution[0].1;
    if !top1.is_finite() {
        return Err(ScoreDecodeError::BadConfidence(
            "non-finite top-1 confidence".to_string(),
        ));
    }
    if !distribution.iter().any(|(k, _)| k == winner) {
        return Err(ScoreDecodeError::MissingLabel(format!(
            "winner {winner:?} outside probability keys"
        )));
    }
    if let Some(raw) = obj.get("confidence") {
        let explicit = value_as_finite_f32(raw)
            .ok_or_else(|| ScoreDecodeError::BadConfidence("non-finite confidence".to_string()))?;
        let _ = explicit;
    }
    Ok(ScoreVerdict {
        label: winner.to_string(),
        confidence: top1,
        distribution,
    })
}

/// Map one `score` answer to a verdict; labels come from the legend.
/// Server-assembled systemone answers only; the twin leg keeps the
/// hand-rolled wire byte-identical while fluent serves its own shape.
pub fn score_from_answer(answer: &Value) -> Result<ScoreVerdict, ScoreDecodeError> {
    let obj = answer
        .as_object()
        .ok_or_else(|| ScoreDecodeError::BadType("answer must be a JSON object".to_string()))?;
    let kind = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| ScoreDecodeError::BadType("missing answer type".to_string()))?;
    if kind != "score" {
        return Err(ScoreDecodeError::UnknownType(kind.to_string()));
    }
    let probs = obj
        .get("probabilities")
        .and_then(Value::as_object)
        .ok_or_else(|| ScoreDecodeError::BadDistribution("missing probabilities".to_string()))?;
    if probs.is_empty() {
        return Err(ScoreDecodeError::BadDistribution(
            "empty distribution".to_string(),
        ));
    }
    let legend = obj
        .get("legend")
        .and_then(Value::as_object)
        .ok_or_else(|| ScoreDecodeError::MissingLabel("missing legend".to_string()))?;
    let mut distribution: Vec<(String, f32)> = Vec::with_capacity(probs.len());
    for (k, v) in probs {
        let mass = value_as_finite_f32(v).ok_or_else(|| {
            ScoreDecodeError::BadDistribution(format!("non-numeric mass for {k:?}"))
        })?;
        // Index-keyed masses resolve their label through the legend, which
        // ships either human labels or score numbers depending on the server.
        // Score/index labels canonicalize to the fixed criteria order.
        let raw = legend
            .get(k)
            .and_then(Value::as_object)
            .and_then(|entry| {
                entry
                    .get("label")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .or_else(|| {
                        entry
                            .get("score")
                            .and_then(Value::as_f64)
                            .map(|score| score.to_string())
                    })
            })
            .ok_or_else(|| ScoreDecodeError::MissingLabel(format!("no legend label for {k:?}")))?;
        distribution.push((canonical_score_label(&raw), mass));
    }
    if distribution.is_empty() {
        return Err(ScoreDecodeError::BadDistribution(
            "empty distribution".to_string(),
        ));
    }
    distribution.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top1 = distribution[0].1;
    if !top1.is_finite() {
        return Err(ScoreDecodeError::BadConfidence(
            "non-finite top-1 confidence".to_string(),
        ));
    }
    // Explicit confidence must be numeric and finite; output stays top-1.
    if let Some(raw) = obj.get("confidence") {
        let explicit = value_as_finite_f32(raw)
            .ok_or_else(|| ScoreDecodeError::BadConfidence("non-finite confidence".to_string()))?;
        let _ = explicit;
    }
    Ok(ScoreVerdict {
        label: distribution[0].0.clone(),
        confidence: top1,
        distribution,
    })
}

/// Canonicalize score/index labels to the fixed criteria order.
pub(crate) fn canonical_score_label(raw: &str) -> String {
    match raw.trim() {
        "relevant" | "100" | "100.0" | "2" | "2.0" => "relevant".to_string(),
        "partial" | "50" | "50.0" | "1" | "1.0" => "partial".to_string(),
        "irrelevant" | "0" | "0.0" => "irrelevant".to_string(),
        other => other.to_string(),
    }
}

/// JSON numbers are finite by construction; strings may smuggle NaN/inf.
fn value_as_finite_f32(v: &Value) -> Option<f32> {
    match v {
        Value::Number(n) => {
            let f = n.as_f64()?;
            if f.is_finite() {
                // Clamp through f32; overflow yields infinity, rejected below.
                let c = f as f32;
                if c.is_finite() { Some(c) } else { None }
            } else {
                None
            }
        }
        Value::String(s) => {
            let f: f64 = s.parse().ok()?;
            if f.is_finite() { Some(f as f32) } else { None }
        }
        _ => None,
    }
}

/// Stable model identity for calibration keys; a pure function of the
/// model string, so config-only changes never move it.
#[must_use]
pub fn model_fingerprint(model: &str) -> String {
    fluent_llm::model_fingerprint(model)
}

/// Transport taxonomy: cost/transience, never confidence or task value.
#[derive(Debug, Clone, PartialEq)]
pub enum DecisionFault {
    /// Timeout, 5xx (except 501), or transport; retried once then open.
    Unavailable(String),
    /// 4xx, 501/405, unsupported shape; never retried.
    Rejected(String),
    /// Body unusable; never retried, never cached.
    Decode(String),
}

impl fmt::Display for DecisionFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(m) => write!(f, "decision unavailable: {m}"),
            Self::Rejected(m) => write!(f, "decision rejected: {m}"),
            Self::Decode(m) => write!(f, "decision decode: {m}"),
        }
    }
}

impl std::error::Error for DecisionFault {}

/// Metadata-only audit; prompts never enter this record.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct AuditRecord {
    /// Monotonic id for correlating logs.
    pub call_id: u64,
    /// Model sent to the endpoint.
    pub model: String,
    /// Endpoint host (or `local` for the ONNX backend).
    pub host: String,
    /// Serialized request bytes.
    pub request_bytes: usize,
    /// Response bytes.
    pub response_bytes: usize,
    /// Decision point judged (`recall.relevance`, …).
    pub point: String,
    /// Spec version judged under.
    pub spec_version: u64,
    /// Fingerprint of the model string.
    pub model_fingerprint: String,
}

/// Verdicts plus the audit for one judged batch.
#[derive(Debug, Clone)]
pub struct JudgeOutput {
    /// Per-excerpt verdicts in input order.
    pub verdicts: Vec<ScoreVerdict>,
    /// Metadata only, safe to log.
    pub audit: AuditRecord,
}

/// Backend contract the filter judges through.
pub trait DecideBackend: Send + Sync {
    /// Judge excerpts under one shared state, in input order.
    fn judge(&self, state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault>;
    /// Judge several batches; one call when the state is shared.
    fn judge_many(&self, batches: &[(&str, &[String])]) -> Result<JudgeOutput, DecisionFault> {
        if batches.is_empty() {
            return self.judge("", &[]);
        }
        if batches.iter().all(|(s, _)| *s == batches[0].0) {
            let merged: Vec<String> = batches
                .iter()
                .flat_map(|(_, e)| e.iter().cloned())
                .collect();
            return self.judge(batches[0].0, &merged);
        }
        let mut verdicts = Vec::new();
        let mut request_bytes = 0usize;
        let mut response_bytes = 0usize;
        let mut first: Option<AuditRecord> = None;
        for (state, excerpts) in batches {
            let out = self.judge(state, excerpts)?;
            request_bytes += out.audit.request_bytes;
            response_bytes += out.audit.response_bytes;
            if first.is_none() {
                first = Some(out.audit.clone());
            }
            verdicts.extend(out.verdicts);
        }
        let base = first.unwrap_or(AuditRecord {
            call_id: next_call_id(),
            model: String::new(),
            host: String::new(),
            request_bytes: 0,
            response_bytes: 0,
            point: String::new(),
            spec_version: 0,
            model_fingerprint: String::new(),
        });
        Ok(JudgeOutput {
            verdicts,
            audit: AuditRecord {
                request_bytes,
                response_bytes,
                ..base
            },
        })
    }
    /// Backend tag for logs (`remote` or `local`).
    fn backend_name(&self) -> &'static str;
}

/// Probe result: capability, never a verdict.
#[derive(Debug, Clone, PartialEq)]
pub enum ProbeOutcome {
    /// Endpoint speaks the judgment contract.
    Supported,
    /// 4xx/501/405 shape; disable with warning, not silence.
    Unsupported(String),
    /// Timeout/5xx/transport; stay degraded-open.
    Unreachable(String),
}

static CALL_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_call_id() -> u64 {
    CALL_ID.fetch_add(1, Ordering::Relaxed)
}

/// Remote judge over HTTP; the only network caller in the gate.
#[derive(Debug, Clone)]
pub struct DecideClient {
    client: reqwest::Client,
    endpoint: String,
    model: String,
    host: String,
    point: String,
    spec_version: u64,
    /// Served rubric; `None` keeps the frozen legacy words (hermetic pins).
    template: Option<String>,
}

impl DecideClient {
    /// Build against a base URL; normalizes to the systemone path.
    pub fn new(base_url: &str, model: &str, timeout_ms: u64) -> Result<Self, String> {
        // Shared TLS provider setup; no caller setup needed.
        common_core::http::ensure_tls_provider();
        let endpoint = decision_url(base_url);
        let host = endpoint_host(&endpoint);
        let client = common_core::http::try_http_client_with_timeout(Duration::from_millis(
            timeout_ms.max(1),
        ))
        .map_err(|e| format!("decision client build failed: {e}"))?;
        Ok(Self {
            client,
            endpoint,
            model: model.to_string(),
            host,
            point: super::points::DecisionPoint::RecallRelevance
                .id()
                .to_string(),
            spec_version: super::points::DecisionPoint::RecallRelevance.version(),
            template: None,
        })
    }

    /// Render the served wire through a pinned spec template (the v2/v3
    /// rubric); unset keeps the frozen legacy words byte-identical.
    #[must_use]
    pub fn with_template(mut self, template: String) -> Self {
        self.template = Some(template);
        self
    }

    /// Attribute and render through a complete pinned spec: template,
    /// point id, and spec version move together so cache/audit identity
    /// can never disagree with the prompt bytes.
    #[must_use]
    pub fn with_spec(mut self, spec: &fluent_decision::decision::QuestionSpec) -> Self {
        self.point = spec.id.clone();
        self.spec_version = spec.version;
        self.template = Some(spec.prompt_template.clone());
        self
    }

    /// Attribute subsequent judgments to another point; the default is
    /// the recall point, the only one with a serving path today.
    #[must_use]
    pub fn with_point(mut self, point: super::points::DecisionPoint) -> Self {
        self.point = point.id().to_string();
        self.spec_version = point.version();
        self
    }

    /// Audit skeleton for this judge; byte counts filled at the call site.
    fn audit_skeleton(&self) -> AuditRecord {
        AuditRecord {
            call_id: next_call_id(),
            model: self.model.clone(),
            host: self.host.clone(),
            request_bytes: 0,
            response_bytes: 0,
            point: self.point.clone(),
            spec_version: self.spec_version,
            model_fingerprint: model_fingerprint(&self.model),
        }
    }

    /// Judge one shared-state batch with a single retry on transient only.
    ///
    /// The batch is packed into POSTs under [`JUDGE_CHUNK_TOKEN_BUDGET`]
    /// estimated tokens: systemone servers process one physical batch
    /// (llama-server `-b 1024` by default) and reject whole prompts over
    /// it, so one POST carrying every pooled excerpt (44 × ~2000 chars)
    /// faults wholesale even though each excerpt alone judges fine.
    /// Chunk verdicts concatenate in input order; any chunk fault fails
    /// the batch exactly as a single-POST fault did.
    ///
    /// Untrusted fields redact before budgeting and framing: the hook
    /// runs on the full text first so a secret is scrubbed whole, never
    /// truncated into a leaking fragment; the budget then accounts the
    /// prepared (redacted) cost.
    pub fn judge_batch(
        &self,
        state: &str,
        excerpts: &[String],
    ) -> Result<JudgeOutput, DecisionFault> {
        if excerpts.is_empty() {
            return Ok(JudgeOutput {
                verdicts: Vec::new(),
                audit: self.audit_skeleton(),
            });
        }
        let hook = fluent_decision::decision::anonymize_hook();
        let redacted_state = hook(state);
        let redacted: Vec<String> = excerpts.iter().map(|e| hook(e)).collect();
        let ranges = self.chunk_ranges(&redacted_state, &redacted);
        if ranges.len() == 1 {
            return self.judge_chunk(&redacted_state, &redacted);
        }
        let mut verdicts = Vec::with_capacity(excerpts.len());
        let mut request_bytes = 0usize;
        let mut response_bytes = 0usize;
        let mut first_audit: Option<AuditRecord> = None;
        for range in ranges {
            let out = self.judge_chunk(&redacted_state, &redacted[range])?;
            request_bytes += out.audit.request_bytes;
            response_bytes += out.audit.response_bytes;
            if first_audit.is_none() {
                first_audit = Some(out.audit);
            }
            verdicts.extend(out.verdicts);
        }
        let mut audit = first_audit.unwrap_or_else(|| self.audit_skeleton());
        audit.request_bytes = request_bytes;
        audit.response_bytes = response_bytes;
        Ok(JudgeOutput { verdicts, audit })
    }

    /// One chunk POST over a slice of the batch, through the served
    /// template when present (frozen legacy words otherwise).
    fn judge_chunk(&self, state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        let body = match &self.template {
            Some(template) => batch_body_with_instructions(&self.model, state, excerpts, template),
            None => batch_body(&self.model, state, excerpts),
        };
        let bytes = serde_json::to_vec(&body)
            .map_err(|e| DecisionFault::Decode(format!("batch serialize failed: {e}")))?;
        self.post_once(&bytes)
    }

    /// Greedy contiguous ranges whose estimated prompt cost fits the
    /// chunk budget. Cost per excerpt: template tokens (repeated per
    /// question on the wire) + excerpt tokens + fixed overhead. A single
    /// excerpt over budget travels alone — splitting cannot shrink it.
    fn chunk_ranges(&self, state: &str, excerpts: &[String]) -> Vec<std::ops::Range<usize>> {
        let template_text: String = match &self.template {
            Some(template) => template.clone(),
            None => score_instructions(),
        };
        let template_cost = estimate_tokens(&template_text) + JUDGE_QUESTION_OVERHEAD_TOKENS;
        let state_cost = estimate_tokens(state);
        let mut ranges = Vec::new();
        let mut start = 0usize;
        let mut cost = state_cost;
        for (index, excerpt) in excerpts.iter().enumerate() {
            // The wire body carries each excerpt twice: once in `text` and
            // once inside the model-visible `instructions` channel. Budget
            // both copies plus the rubric repeated per question.
            let excerpt_cost = estimate_tokens(excerpt);
            let question_cost = template_cost + excerpt_cost.saturating_mul(2);
            if index > start && cost + question_cost > JUDGE_CHUNK_TOKEN_BUDGET {
                ranges.push(start..index);
                start = index;
                cost = state_cost;
            }
            cost += question_cost;
        }
        if start < excerpts.len() {
            ranges.push(start..excerpts.len());
        }
        ranges
    }

    /// Judge one best-of-N choice over positional candidate excerpts.
    /// One shared state, one question, N labeled options; the winner key
    /// selects. Empty or single-candidate inputs judge nothing.
    /// Redaction precedes framing here as well: keys stay opaque
    /// position labels while excerpts scrub before the wire body builds.
    pub fn judge_choice(
        &self,
        state: &str,
        candidates: &[(String, String)],
        instructions: &str,
    ) -> Result<JudgeOutput, DecisionFault> {
        if candidates.len() < 2 {
            return Ok(JudgeOutput {
                verdicts: Vec::new(),
                audit: self.audit_skeleton(),
            });
        }
        let hook = fluent_decision::decision::anonymize_hook();
        let redacted_state = hook(state);
        let redacted: Vec<(String, String)> = candidates
            .iter()
            .map(|(key, excerpt)| (key.clone(), hook(excerpt)))
            .collect();
        let body = choice_wire_body(&self.model, &redacted_state, &redacted, instructions);
        let bytes = serde_json::to_vec(&body)
            .map_err(|e| DecisionFault::Decode(format!("batch serialize failed: {e}")))?;
        self.post_once_with(&bytes, choice_from_answer)
    }

    /// Minimal capability check with a single `score` question.
    ///
    /// The probe exercises the same question shape the serving path
    /// judges with: gateways that implement scoring answer it, and the
    /// status alone carries the verdict (the answers are never decoded
    /// here). A `noul`-shaped probe used to live here; strict gateways
    /// reject the unknown type while judging fine, which darkened the
    /// shadow telemetry the probe feeds.
    pub fn probe(&self) -> ProbeOutcome {
        let body = serde_json::json!({
            "model": self.model,
            "state": "probe",
            "questions": {"q1": {
                "type": "score",
                "text": "probe",
                "criteria": score_criteria(),
                "instructions": score_instructions(),
            }}
        });
        let bytes = match serde_json::to_vec(&body) {
            Ok(b) => b,
            Err(e) => return ProbeOutcome::Unsupported(format!("probe serialize: {e}")),
        };
        let client = self.client.clone();
        let endpoint = self.endpoint.clone();
        let outcome = crate::semantic::remote::run_async(async move {
            client
                .post(endpoint)
                .header("content-type", "application/json")
                .body(bytes)
                .send()
                .await
        });
        let resp = match outcome {
            Ok(r) => r,
            Err(e) if e.is_timeout() => {
                return ProbeOutcome::Unreachable(format!("probe timeout: {e}"));
            }
            Err(e) => return ProbeOutcome::Unreachable(format!("probe transport: {e}")),
        };
        let status = resp.status();
        if status.as_u16() == 501 || status.as_u16() == 405 {
            return ProbeOutcome::Unsupported(format!("probe unsupported ({status})"));
        }
        if status.is_server_error() {
            return ProbeOutcome::Unreachable(format!("probe server ({status})"));
        }
        if !status.is_success() {
            return ProbeOutcome::Unsupported(format!("probe rejected ({status})"));
        }
        ProbeOutcome::Supported
    }

    /// Second and final attempt; transient only, never for reject/decode.
    /// The decoder travels with the retry so choice calls decode as choice.
    fn retry_once(
        &self,
        bytes: &[u8],
        decode: fn(&Value) -> Result<ScoreVerdict, ScoreDecodeError>,
    ) -> Result<JudgeOutput, DecisionFault> {
        let owned = bytes.to_vec();
        let client = self.client.clone();
        let endpoint = self.endpoint.clone();
        let outcome = crate::semantic::remote::run_async(async move {
            let resp = client
                .post(endpoint)
                .header("content-type", "application/json")
                .body(owned)
                .send()
                .await
                .map_err(|e| {
                    if e.is_timeout() {
                        DecisionFault::Unavailable(format!("timeout retry: {e}"))
                    } else {
                        DecisionFault::Unavailable(format!("transport retry: {e}"))
                    }
                })?;
            let status = resp.status();
            let raw = resp
                .bytes()
                .await
                .map_err(|e| DecisionFault::Decode(format!("read body failed: {e}")))?;
            Ok::<_, DecisionFault>((status, raw.to_vec()))
        });
        let (status, raw) = outcome?;
        if status.as_u16() == 501 || status.as_u16() == 405 {
            return Err(DecisionFault::Rejected(format!("unsupported ({status})")));
        }
        if status.is_server_error() {
            return Err(DecisionFault::Unavailable(format!(
                "server retry ({status})"
            )));
        }
        if !status.is_success() {
            return Err(DecisionFault::Rejected(format!("rejected ({status})")));
        }
        self.verdicts_from_answers(&raw, bytes.len(), next_call_id(), decode)
    }

    /// Map a success payload to ordered verdicts with a metadata-only audit.
    /// The decoder selects the label contract (score vs choice); the fault
    /// taxonomy and audit shape stay shared.
    fn verdicts_from_answers(
        &self,
        raw: &[u8],
        request_bytes: usize,
        call_id: u64,
        decode: fn(&Value) -> Result<ScoreVerdict, ScoreDecodeError>,
    ) -> Result<JudgeOutput, DecisionFault> {
        let response_bytes = raw.len();
        let payload: Value = serde_json::from_slice(raw)
            .map_err(|e| DecisionFault::Decode(format!("body decode failed: {e}")))?;
        let answers = answer_map(&payload)
            .ok_or_else(|| DecisionFault::Decode("missing answers object".to_string()))?;
        let count = answers.len();
        let mut verdicts = Vec::with_capacity(count);
        // q1..qN in order; a gap is a decode fault, never a silent skip.
        for i in 1..=count.max(1) {
            let key = format!("q{i}");
            let Some(answer) = answers.get(&key) else {
                if count == 0 {
                    break;
                }
                return Err(DecisionFault::Decode(format!("missing {key}")));
            };
            match decode(answer) {
                Ok(v) => verdicts.push(v),
                Err(e) => return Err(DecisionFault::Decode(e.to_string())),
            }
            if verdicts.len() == count {
                break;
            }
        }
        Ok(JudgeOutput {
            verdicts,
            audit: AuditRecord {
                call_id,
                model: self.model.clone(),
                host: self.host.clone(),
                request_bytes,
                response_bytes,
                point: self.point.clone(),
                spec_version: self.spec_version,
                model_fingerprint: model_fingerprint(&self.model),
            },
        })
    }

    fn post_once(&self, bytes: &[u8]) -> Result<JudgeOutput, DecisionFault> {
        self.post_once_with(bytes, score_from_answer)
    }

    /// Same send with a caller-chosen decoder; retry keeps the decoder.
    fn post_once_with(
        &self,
        bytes: &[u8],
        decode: fn(&Value) -> Result<ScoreVerdict, ScoreDecodeError>,
    ) -> Result<JudgeOutput, DecisionFault> {
        let call_id = next_call_id();
        let request_bytes = bytes.len();
        let owned = bytes.to_vec();
        let client = self.client.clone();
        let endpoint = self.endpoint.clone();
        // One runtime per attempt: send and body read share it so the
        // connection never outlives its driver.
        let outcome = crate::semantic::remote::run_async(async move {
            let resp = client
                .post(endpoint)
                .header("content-type", "application/json")
                .body(owned)
                .send()
                .await
                .map_err(|e| {
                    if e.is_timeout() {
                        DecisionFault::Unavailable(format!("timeout: {e}"))
                    } else {
                        DecisionFault::Unavailable(format!("transport: {e}"))
                    }
                })?;
            let status = resp.status();
            let raw = resp
                .bytes()
                .await
                .map_err(|e| DecisionFault::Decode(format!("read body failed: {e}")))?;
            Ok::<_, DecisionFault>((status, raw.to_vec()))
        });
        let (status, raw) = match outcome {
            Ok(v) => v,
            Err(DecisionFault::Unavailable(_)) => return self.retry_once(bytes, decode),
            Err(other) => return Err(other),
        };
        if status.as_u16() == 501 || status.as_u16() == 405 {
            return Err(DecisionFault::Rejected(format!("unsupported ({status})")));
        }
        if status.is_server_error() {
            return self.retry_once(bytes, decode);
        }
        if !status.is_success() {
            return Err(DecisionFault::Rejected(format!("rejected ({status})")));
        }
        self.verdicts_from_answers(&raw, request_bytes, call_id, decode)
    }
}

impl DecideBackend for DecideClient {
    fn judge(&self, state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        self.judge_batch(state, excerpts)
    }

    fn backend_name(&self) -> &'static str {
        "remote"
    }
}

/// Char-capped excerpt; the single truncation both backends share.
/// Delegates to the shared char truncation; the wrapper preserves its
/// empty-on-zero and short-input contract.
#[must_use]
pub fn truncate_excerpt(text: &str, cap: usize) -> String {
    fluent_llm::truncate_excerpt(text, cap)
}

/// Headroom reserved from the whole-answer deadline for non-judge stages.
pub const JUDGE_DEADLINE_RESERVE_MS: u64 = 3_000;

/// Whole-answer-bounded per-attempt judge timeout: keep a configured budget
/// (cold model loads are legitimate) while never letting one attempt outlive
/// the answer budget minus the fixed reserve. Mirrors the working deadline
/// the live adapter already gives model stages.
#[must_use]
pub fn bounded_judge_timeout_ms(configured_ms: u64, answer_timeout_ms: u64) -> u64 {
    let ceiling = answer_timeout_ms
        .saturating_sub(JUDGE_DEADLINE_RESERVE_MS)
        .max(1);
    configured_ms.max(1).min(ceiling)
}

/// Estimated-token budget per systemone POST in [`DecideClient::judge_batch`].
/// Under the llama-server physical batch default (1024 tokens) with
/// headroom for state and server-side prompt assembly. The shared
/// script-density estimate undercounts BPE-dense code (whitespace at
/// 0.1/char, identifiers splitting), so the budget sits at roughly a
/// third of the physical limit — budgeting, never metering.
pub const JUDGE_CHUNK_TOKEN_BUDGET: usize = 384;

/// Per-question prompt overhead beyond template+excerpt (criteria, keys,
/// separators), in estimated tokens.
const JUDGE_QUESTION_OVERHEAD_TOKENS: usize = 24;

/// Rough token estimate shared with fluent-llm's script-density heuristic
/// (ASCII-identical to chars/4; CJK/emoji-aware beyond that). A real
/// tokenizer still waits on its pin; this is budgeting, never metering.
#[must_use]
pub fn estimate_tokens(text: &str) -> usize {
    fluent_llm::tokens::estimate_tokens(text) as usize
}

/// Host tag for audit without leaking paths or queries.
pub(crate) fn endpoint_host(endpoint: &str) -> String {
    let (host, _) = fluent_llm::url::extract_host_and_port(endpoint);
    if host.is_empty() {
        "unknown".to_string()
    } else {
        host.to_string()
    }
}

/// Endpoint answers live under `answers`; bare `qN` maps also parse.
fn answer_map(payload: &Value) -> Option<Map<String, Value>> {
    let obj = payload.as_object()?;
    if let Some(inner) = obj.get("answers").and_then(Value::as_object) {
        return Some(inner.clone());
    }
    if obj.keys().any(|k| k.starts_with('q')) {
        return Some(obj.clone());
    }
    None
}

#[cfg(test)]
mod canonicalizer_sweep_tests {
    #[test]
    fn endpoint_host_uses_shared_canonicalizer() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/decision/client.rs");
        let src = std::fs::read_to_string(path).expect("client source readable");
        let code = src
            .split("mod canonicalizer_sweep_tests")
            .next()
            .unwrap_or(&src);
        assert!(
            code.contains("extract_host_and_port"),
            "endpoint host parsing goes through the shared canonicalizer"
        );
        assert!(
            !code.contains("matches(':').count() == 1"),
            "no hand-rolled port strip in endpoint host parsing"
        );
    }
}

#[cfg(test)]
mod chunk_budget_tests {
    use super::*;

    #[test]
    fn chunk_ranges_account_for_duplicated_excerpt_wire_bytes() {
        let client = DecideClient::new("http://127.0.0.1:1", "decision", 1_000)
            .expect("client builds")
            .with_template("Rate the relevance of the excerpt.".to_string());
        // Choose an excerpt whose single-copy cost would have fit two per
        // budget while its actual doubled wire cost fits only one.
        let excerpt = "token ".repeat(120);
        let templates =
            estimate_tokens("Rate the relevance of the excerpt.") + JUDGE_QUESTION_OVERHEAD_TOKENS;
        let single = estimate_tokens(&excerpt);
        let doubled = templates + single.saturating_mul(2);
        assert!(
            templates + single <= JUDGE_CHUNK_TOKEN_BUDGET / 2 + 30,
            "sanity: one-copy cost is small"
        );
        assert!(
            doubled * 2 > JUDGE_CHUNK_TOKEN_BUDGET,
            "two doubled questions exceed the budget"
        );
        let excerpts = vec![excerpt; 3];
        let ranges = client.chunk_ranges("state", &excerpts);
        assert_eq!(ranges.len(), 3, "each duplicated excerpt gets its own POST");
        assert!(ranges.iter().all(|r| r.len() == 1));
        // Every question is partitioned exactly once.
        assert_eq!(ranges.iter().map(|r| r.len()).sum::<usize>(), 3);
    }
}
