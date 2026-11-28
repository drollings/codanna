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
                    ("instructions".to_string(), Value::String(score_instructions())),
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

/// Map one `score` answer to a verdict; labels come from the legend.
pub fn score_from_answer(answer: &Value) -> Result<ScoreVerdict, ScoreDecodeError> {
    let obj = answer.as_object().ok_or_else(|| {
        ScoreDecodeError::BadType("answer must be a JSON object".to_string())
    })?;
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
            .ok_or_else(|| {
                ScoreDecodeError::MissingLabel(format!("no legend label for {k:?}"))
            })?;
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
        let explicit = value_as_finite_f32(raw).ok_or_else(|| {
            ScoreDecodeError::BadConfidence("non-finite confidence".to_string())
        })?;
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
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(model.as_bytes()))[..16].to_string()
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
            let merged: Vec<String> =
                batches.iter().flat_map(|(_, e)| e.iter().cloned()).collect();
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
}

impl DecideClient {
    /// Build against a base URL; normalizes to the systemone path.
    pub fn new(base_url: &str, model: &str, timeout_ms: u64) -> Result<Self, String> {
        // Same provider setup as the remote embedder: no caller setup needed.
        if rustls::crypto::CryptoProvider::get_default().is_none() {
            let _ = rustls::crypto::ring::default_provider().install_default();
        }
        let endpoint = decision_url(base_url);
        let host = endpoint_host(&endpoint);
        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(timeout_ms.max(1)))
            .build()
            .map_err(|e| format!("decision client build failed: {e}"))?;
        Ok(Self {
            client,
            endpoint,
            model: model.to_string(),
            host,
            point: super::points::DecisionPoint::RecallRelevance.id().to_string(),
            spec_version: super::points::DecisionPoint::RecallRelevance.version(),
        })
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
    pub fn judge_batch(&self, state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        if excerpts.is_empty() {
            return Ok(JudgeOutput {
                verdicts: Vec::new(),
                audit: self.audit_skeleton(),
            });
        }
        let body = batch_body(&self.model, state, excerpts);
        let bytes = serde_json::to_vec(&body).map_err(|e| {
            DecisionFault::Decode(format!("batch serialize failed: {e}"))
        })?;
        self.post_once(&bytes)
    }

    /// Minimal capability check with a single `noul` question.
    pub fn probe(&self) -> ProbeOutcome {
        let body = serde_json::json!({
            "model": self.model,
            "state": "probe",
            "questions": {"q1": {"type": "noul", "text": "probe"}}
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
    fn retry_once(&self, bytes: &[u8]) -> Result<JudgeOutput, DecisionFault> {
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
            let raw = resp.bytes().await.map_err(|e| {
                DecisionFault::Decode(format!("read body failed: {e}"))
            })?;
            Ok::<_, DecisionFault>((status, raw.to_vec()))
        });
        let (status, raw) = outcome?;
        if status.as_u16() == 501 || status.as_u16() == 405 {
            return Err(DecisionFault::Rejected(format!(
                "unsupported ({status})"
            )));
        }
        if status.is_server_error() {
            return Err(DecisionFault::Unavailable(format!(
                "server retry ({status})"
            )));
        }
        if !status.is_success() {
            return Err(DecisionFault::Rejected(format!("rejected ({status})")));
        }
        self.verdicts_from_answers(&raw, bytes.len(), next_call_id())
    }

    /// Map a success payload to ordered verdicts with a metadata-only audit.
    fn verdicts_from_answers(
        &self,
        raw: &[u8],
        request_bytes: usize,
        call_id: u64,
    ) -> Result<JudgeOutput, DecisionFault> {
        let response_bytes = raw.len();
        let payload: Value = serde_json::from_slice(raw)
            .map_err(|e| DecisionFault::Decode(format!("body decode failed: {e}")))?;
        let answers = answer_map(&payload).ok_or_else(|| {
            DecisionFault::Decode("missing answers object".to_string())
        })?;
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
            match score_from_answer(answer) {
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
            let raw = resp.bytes().await.map_err(|e| {
                DecisionFault::Decode(format!("read body failed: {e}"))
            })?;
            Ok::<_, DecisionFault>((status, raw.to_vec()))
        });
        let (status, raw) = match outcome {
            Ok(v) => v,
            Err(DecisionFault::Unavailable(_)) => return self.retry_once(bytes),
            Err(other) => return Err(other),
        };
        if status.as_u16() == 501 || status.as_u16() == 405 {
            return Err(DecisionFault::Rejected(format!(
                "unsupported ({status})"
            )));
        }
        if status.is_server_error() {
            return self.retry_once(bytes);
        }
        if !status.is_success() {
            return Err(DecisionFault::Rejected(format!("rejected ({status})")));
        }
        self.verdicts_from_answers(&raw, request_bytes, call_id)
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
#[must_use]
pub fn truncate_excerpt(text: &str, cap: usize) -> String {
    if cap == 0 {
        return String::new();
    }
    if text.chars().count() <= cap {
        return text.to_string();
    }
    text.chars().take(cap).collect()
}

/// Rough token estimate until the tokenizer pin lands.
#[must_use]
pub fn estimate_tokens(text: &str) -> usize {
    text.chars().count().div_ceil(4).max(1)
}

/// Host tag for audit without leaking paths or queries.
pub(crate) fn endpoint_host(endpoint: &str) -> String {
    let after = endpoint.split("://").nth(1).unwrap_or(endpoint);
    let host_part = after.split(['/','?','#']).next().unwrap_or(after);
    let bare = host_part.strip_prefix('[').map_or_else(
        || {
            if host_part.matches(':').count() == 1 {
                host_part.split(':').next().unwrap_or(host_part)
            } else {
                host_part
            }
        },
        |rest| rest.split(']').next().unwrap_or(rest),
    );
    if bare.is_empty() {
        "unknown".to_string()
    } else {
        bare.to_string()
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
