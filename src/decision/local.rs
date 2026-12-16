//! Lazy local judge over the `d1-2B-ONNX` decoder contract.
//!
//! Rows pack the same pairs the remote body carries; real session
//! load waits for the tokenizer pin, faults degrade open meanwhile.

use super::client::{
    AuditRecord, DecideBackend, DecisionFault, JudgeOutput, ScoreVerdict, estimate_tokens,
    truncate_excerpt,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Decoder answers up to 16 questions per packed row.
pub const MAX_QUESTIONS_PER_ROW: usize = 16;
/// Per-row token budget from the model card.
pub const MAX_TOKENS_PER_ROW: usize = 8192;

static LOCAL_CALL_ID: AtomicU64 = AtomicU64::new(1);

/// One packed decoder row: shared state plus numbered questions.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedRow {
    /// Truncated shared query.
    pub state: String,
    /// `(qN, excerpt)` pairs in input order.
    pub questions: Vec<(String, String)>,
}

/// Pack excerpts into rows; pure and backend-independent.
#[must_use]
pub fn pack_rows(state: &str, excerpts: &[String], max_excerpt_chars: usize) -> Vec<PackedRow> {
    let state_tokens = estimate_tokens(state);
    let mut rows: Vec<PackedRow> = Vec::new();
    let mut current = PackedRow {
        state: state.to_string(),
        questions: Vec::new(),
    };
    let mut current_tokens = state_tokens;
    let mut index = 0usize;
    for excerpt in excerpts {
        index += 1;
        let text = truncate_excerpt(excerpt, max_excerpt_chars);
        let need = estimate_tokens(&text);
        let full = current.questions.len() >= MAX_QUESTIONS_PER_ROW
            || current_tokens + need > MAX_TOKENS_PER_ROW;
        if full && !current.questions.is_empty() {
            rows.push(current);
            current = PackedRow {
                state: state.to_string(),
                questions: Vec::new(),
            };
            current_tokens = state_tokens;
        }
        current_tokens += need;
        current.questions.push((format!("q{index}"), text));
    }
    if !current.questions.is_empty() || rows.is_empty() {
        rows.push(current);
    }
    rows
}

/// Session execution behind object safety; the live ort run lands later.
pub trait LocalRunner: Send + Sync {
    /// Turn packed rows into verdicts in row order.
    fn run_rows(&self, rows: &[PackedRow]) -> Result<Vec<ScoreVerdict>, DecisionFault>;
}

/// Default runner: never loaded, always degrades open.
#[derive(Debug, Default)]
pub struct UnloadedRunner {
    /// Configured model path, named in the fault.
    pub local_model: String,
}

impl LocalRunner for UnloadedRunner {
    fn run_rows(&self, _rows: &[PackedRow]) -> Result<Vec<ScoreVerdict>, DecisionFault> {
        Err(DecisionFault::Unavailable(format!(
            "local model missing: {:?} (set models.decision local_model)",
            self.local_model
        )))
    }
}

/// Lazy local backend; construction never touches disk or network.
pub struct LocalDecideBackend {
    local_model: String,
    model: String,
    max_excerpt_chars: usize,
    runner: Arc<dyn LocalRunner>,
    point: String,
    spec_version: u64,
}

impl LocalDecideBackend {
    /// Build without loading; first `judge`/`probe` resolves the model.
    pub fn new(local_model: &str, model: &str, max_excerpt_chars: usize) -> Self {
        let runner = UnloadedRunner {
            local_model: local_model.to_string(),
        };
        Self {
            local_model: local_model.to_string(),
            model: model.to_string(),
            max_excerpt_chars,
            runner: Arc::new(runner),
            point: super::points::DecisionPoint::RecallRelevance
                .id()
                .to_string(),
            spec_version: super::points::DecisionPoint::RecallRelevance.version(),
        }
    }

    /// Build over an explicit runner (tests inject a stub here).
    pub fn with_runner(
        local_model: &str,
        model: &str,
        max_excerpt_chars: usize,
        runner: Arc<dyn LocalRunner>,
    ) -> Self {
        Self {
            local_model: local_model.to_string(),
            model: model.to_string(),
            max_excerpt_chars,
            runner,
            point: super::points::DecisionPoint::RecallRelevance
                .id()
                .to_string(),
            spec_version: super::points::DecisionPoint::RecallRelevance.version(),
        }
    }

    /// Attribute subsequent judgments to another point.
    #[must_use]
    pub fn with_point(mut self, point: super::points::DecisionPoint) -> Self {
        self.point = point.id().to_string();
        self.spec_version = point.version();
        self
    }

    /// Attribute subsequent judgments to a complete pinned spec (id and
    /// version travel together).
    #[must_use]
    pub fn with_spec(mut self, spec: &fluent_decision::decision::QuestionSpec) -> Self {
        self.point = spec.id.clone();
        self.spec_version = spec.version;
        self
    }

    /// Audit skeleton for this judge; byte counts filled at the call site.
    fn audit(&self, request_bytes: usize, response_bytes: usize) -> AuditRecord {
        AuditRecord {
            call_id: LOCAL_CALL_ID.fetch_add(1, Ordering::Relaxed),
            model: self.model.clone(),
            host: "local".to_string(),
            request_bytes,
            response_bytes,
            point: self.point.clone(),
            spec_version: self.spec_version,
            model_fingerprint: super::client::model_fingerprint(&self.model),
        }
    }

    /// Capability check; missing model degrades open, never panics.
    pub fn probe(&self) -> super::client::ProbeOutcome {
        use super::client::ProbeOutcome;
        if std::path::Path::new(&self.local_model).exists() {
            return ProbeOutcome::Unsupported(
                "local judge present but the tokenizer pin has not landed".to_string(),
            );
        }
        ProbeOutcome::Unreachable(format!("local model missing: {:?}", self.local_model))
    }
}

impl DecideBackend for LocalDecideBackend {
    fn judge(&self, state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        if excerpts.is_empty() {
            return Ok(JudgeOutput {
                verdicts: Vec::new(),
                audit: self.audit(0, 0),
            });
        }
        let rows = pack_rows(state, excerpts, self.max_excerpt_chars);
        let request_bytes = serde_json::to_vec(&rows_debug(&rows))
            .map(|b| b.len())
            .unwrap_or(0);
        let verdicts = self.runner.run_rows(&rows)?;
        let response_bytes = verdicts.len() * 8;
        Ok(JudgeOutput {
            audit: self.audit(request_bytes, response_bytes),
            verdicts,
        })
    }

    fn backend_name(&self) -> &'static str {
        "local"
    }
}

/// Debug view of packed rows for byte accounting, never logged.
fn rows_debug(rows: &[PackedRow]) -> Vec<(String, Vec<String>)> {
    rows.iter()
        .map(|r| {
            (
                r.state.clone(),
                r.questions.iter().map(|(k, _)| k.clone()).collect(),
            )
        })
        .collect()
}
