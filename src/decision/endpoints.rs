//! One backend constructor per model role plus a shadow twin harness.
//!
//! Selection policy lives here alone: every judge call site builds
//! through `backend_for` or `probe_decision`, never inline. The twin
//! harness judges one excerpt set through two backends and tallies
//! agreement without serving anything.

use super::client::{DecideBackend, DecideClient, ProbeOutcome, ScoreVerdict};
use super::local::LocalDecideBackend;
use super::points::DecisionPoint;
use crate::config::Settings;

/// Model role selecting one `[models.*]` record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelRole {
    /// Generative transport; no serving caller.
    Chat,
    /// Relevance judge over retrieval candidates.
    Decision,
    /// Embedding provider; disabled selects the local pool.
    Embedding,
}

impl ModelRole {
    /// Record name under `[models]`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Decision => "decision",
            Self::Embedding => "embedding",
        }
    }
}

/// One constructed judge; the local leg never touches the network.
pub enum JudgeBackend {
    /// ONNX-backed local judge (degrades open until the pin lands).
    Local(LocalDecideBackend),
    /// Remote systemone judge over HTTP.
    Remote(DecideClient),
}

impl JudgeBackend {
    /// Serving tag for logs (`local` or `remote`).
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Local(_) => "local",
            Self::Remote(_) => "remote",
        }
    }

    /// Borrow as the shared gate contract.
    #[must_use]
    pub fn as_backend(&self) -> &dyn DecideBackend {
        match self {
            Self::Local(b) => b,
            Self::Remote(b) => b,
        }
    }

    /// Box for trait-object call sites (facade shadow, fix context).
    #[must_use]
    pub fn into_boxed(self) -> Box<dyn DecideBackend> {
        match self {
            Self::Local(b) => Box::new(b),
            Self::Remote(b) => Box::new(b),
        }
    }

    /// Attribute subsequent judgments to another point.
    #[must_use]
    pub fn with_point(self, point: DecisionPoint) -> Self {
        match self {
            Self::Local(backend) => Self::Local(backend.with_point(point)),
            Self::Remote(backend) => Self::Remote(backend.with_point(point)),
        }
    }

    /// Capability probe for this backend.
    #[must_use]
    pub fn probe(&self) -> ProbeOutcome {
        match self {
            Self::Local(b) => b.probe(),
            Self::Remote(b) => b.probe(),
        }
    }
}

/// Resolve the decision selector to one kind: explicit `local`/`remote`
/// wins, otherwise the `auto` local-first rule. `None` is unconfigured.
///
/// The auto arm reads `[models.decision]` directly: a local-model path
/// wins local-first, else a set base URL selects remote. There is no
/// legacy table to consult.
#[must_use]
pub fn decision_selection(settings: &Settings) -> Option<&'static str> {
    let decision = &settings.models.decision;
    match decision.backend.as_str() {
        "local" => Some("local"),
        "remote" => Some("remote"),
        "auto" => {
            if !decision.local_model.trim().is_empty() {
                return Some("local");
            }
            if !decision.base_url.trim().is_empty() {
                return Some("remote");
            }
            None
        }
        _ => None,
    }
}

/// Build one decision judge of an explicit kind. Local construction
/// never fails; remote failure carries the client detail for the
/// caller to render (benchmark exits, fix and shadow skip).
pub fn backend_for_selection(kind: &str, settings: &Settings) -> Result<JudgeBackend, String> {
    let spec = DecisionPoint::RecallRelevance.spec(settings);
    backend_for_selection_with_spec(kind, settings, &spec)
}

/// Build one decision judge for an explicit pinned spec, keeping prompt,
/// point id, and spec version aligned.
pub fn backend_for_selection_with_spec(
    kind: &str,
    settings: &Settings,
    spec: &fluent_decision::decision::QuestionSpec,
) -> Result<JudgeBackend, String> {
    let decision = &settings.models.decision;
    match kind {
        "local" => Ok(JudgeBackend::Local(
            LocalDecideBackend::new(
                &decision.local_model,
                &decision.model,
                decision.max_excerpt_chars,
            )
            .with_spec(spec),
        )),
        _ => DecideClient::new(&decision.base_url, &decision.model, decision.timeout_ms)
            .map(|client| JudgeBackend::Remote(client.with_spec(spec))),
    }
}

/// Build the decision backend for the serving relevance spec.
#[must_use]
pub fn backend_for_relevance_spec(
    settings: &Settings,
    spec: &fluent_decision::decision::QuestionSpec,
) -> Option<JudgeBackend> {
    decision_selection(settings)
        .and_then(|kind| backend_for_selection_with_spec(kind, settings, spec).ok())
}

/// Per-candidate char cap on the choice wire; heads decide best-of-N.
pub const CHOICE_EXCERPT_CHARS: usize = 384;

/// Deterministic candidate slot order for one spec/pool.
fn choice_candidate_order(
    spec: &fluent_decision::decision::QuestionSpec,
    excerpts: &[String],
) -> Vec<usize> {
    let slots: Vec<String> = (0..excerpts.len()).map(|i| i.to_string()).collect();
    let salt = excerpts
        .iter()
        .fold(0u64, |acc, excerpt| acc.wrapping_add(excerpt.len() as u64));
    let mut order = Vec::with_capacity(slots.len());
    for slot in fluent_decision::decision::rotated_options(&slots, &spec.rotation, spec.seed, salt)
    {
        let Ok(index) = slot.parse::<usize>() else {
            return Vec::new();
        };
        order.push(index);
    }
    order
}

/// Best-of-N choice over served candidates through the recall-rerank
/// point. Returns the winner's served index, or `None` when the backend
/// cannot choose (local judges pack score rows only), the pool is too
/// small to choose from, or the judge faults. Never filters, never
/// invents: the caller keeps every row and only reorders.
#[must_use]
pub fn judge_choice_best(
    backend: &JudgeBackend,
    settings: &Settings,
    state: &str,
    excerpts: &[String],
) -> Option<usize> {
    judge_choice_best_verdict(backend, settings, state, excerpts).map(|(position, _)| position)
}

/// Choice winner plus the measured verdict that selected it: the verdict is
/// what a calibrated registry gate authorizes before any order move.
#[must_use]
pub fn judge_choice_best_verdict(
    backend: &JudgeBackend,
    settings: &Settings,
    state: &str,
    excerpts: &[String],
) -> Option<(usize, ScoreVerdict)> {
    choice_best_for_point(
        backend,
        settings,
        state,
        excerpts,
        DecisionPoint::RecallRerank,
    )
}

/// Best-of-ambiguity choice over same-named candidates. Mirrors
/// [`judge_choice_best`] but renders the disambiguation spec, whose
/// `rotate` spreads the id-order position bias ambiguity lists carry
/// (they serve id-sorted). Advisory keep-all, shadow posture: no
/// registry entry is created or consulted here.
#[must_use]
pub fn disambiguate_best(
    backend: &JudgeBackend,
    settings: &Settings,
    state: &str,
    excerpts: &[String],
) -> Option<usize> {
    disambiguate_best_verdict(backend, settings, state, excerpts).map(|(position, _)| position)
}

/// Disambiguation winner plus its measured verdict (calibrated gate input).
#[must_use]
pub fn disambiguate_best_verdict(
    backend: &JudgeBackend,
    settings: &Settings,
    state: &str,
    excerpts: &[String],
) -> Option<(usize, ScoreVerdict)> {
    choice_best_for_point(
        backend,
        settings,
        state,
        excerpts,
        DecisionPoint::SteerDisambiguate,
    )
}

/// Shared choice core behind both public paths: positional keys over
/// the pool, winner mapped back to its served index. Rotation-sensitive
/// points spread served-order position bias through the shared
/// [`rotated_options`] scheme (salt derives from the pool, so identical
/// pools rotate identically); `none` passes through byte-identically.
/// One wire builder, one rotation scheme, two specs.
fn choice_best_for_point(
    backend: &JudgeBackend,
    settings: &Settings,
    state: &str,
    excerpts: &[String],
    point: DecisionPoint,
) -> Option<(usize, ScoreVerdict)> {
    let spec = point.spec(settings);
    choice_best_for_spec(backend, state, excerpts, &spec)
}

fn choice_best_for_spec(
    backend: &JudgeBackend,
    state: &str,
    excerpts: &[String],
    spec: &fluent_decision::decision::QuestionSpec,
) -> Option<(usize, ScoreVerdict)> {
    if excerpts.len() < 2 {
        return None;
    }
    let JudgeBackend::Remote(client) = backend else {
        return None;
    };
    let mut keys = spec.options();
    keys.truncate(excerpts.len());
    if keys.len() < 2 {
        return None;
    }
    let order = choice_candidate_order(spec, excerpts);
    if order.is_empty() {
        return None;
    }
    // Choice compares heads: signature + doc lead decide best-of-N, and
    // six full 2000-char excerpts blow the server's physical token batch
    // (6 × ~450 tok ≫ 1024) even though each scores fine alone.
    let candidates: Vec<(String, String)> = keys
        .iter()
        .zip(order.iter())
        .map(|(key, &index)| {
            (
                key.clone(),
                super::client::truncate_excerpt(&excerpts[index], CHOICE_EXCERPT_CHARS),
            )
        })
        .collect();
    let outcome = client
        .judge_choice(state, &candidates, &spec.prompt_template)
        .ok()?;
    let winner = outcome.verdicts.first()?.clone();
    let position = keys.iter().position(|key| key == &winner.label)?;
    order.get(position).copied().map(|index| (index, winner))
}

/// Build this role's judge, if any. The decision leg follows
/// `decision_selection` over `[models.decision]`.
/// Chat and embedding have no judge construction path.
#[must_use]
pub fn backend_for(role: ModelRole, settings: &Settings) -> Option<JudgeBackend> {
    match role {
        ModelRole::Chat | ModelRole::Embedding => None,
        ModelRole::Decision => {
            decision_selection(settings).and_then(|kind| backend_for_selection(kind, settings).ok())
        }
    }
}

/// Probe the decision backend once; `None` when the gate is inactive or
/// unconfigured. A remote build failure probes as `Unreachable`, never
/// as `None`. Caching stays with the caller (facade `OnceLock`).
#[must_use]
pub fn probe_decision(settings: &Settings) -> Option<ProbeOutcome> {
    if !settings.models.decision.is_active() {
        return None;
    }
    let kind = decision_selection(settings)?;
    match backend_for_selection(kind, settings) {
        Ok(backend) => Some(backend.probe()),
        Err(detail) => Some(ProbeOutcome::Unreachable(format!("client build: {detail}"))),
    }
}

/// Twin agreement over one excerpt set; serving-agnostic tally.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TwinOutcome {
    /// Rows offered to both backends.
    pub rows: usize,
    /// Rows where both verdict labels agreed.
    pub agreed: usize,
    /// Disagreeing row indices, in order.
    pub moves: Vec<usize>,
    /// Disagreeing rows flagged as controls (must stay empty).
    pub control_moves: Vec<usize>,
    /// Either backend faulted; no move is claimed.
    pub degraded: bool,
}

/// Judge `excerpts` under `state` through both backends and tally label
/// agreement. Controls (flagged by the caller) must never move. A fault
/// on either side degrades the whole twin: tallies freeze, nothing
/// agrees, nothing moves.
#[must_use]
pub fn twin_agreement(
    serving: &dyn DecideBackend,
    candidate: &dyn DecideBackend,
    state: &str,
    excerpts: &[String],
    controls: &[bool],
) -> TwinOutcome {
    let rows = excerpts.len();
    let (served, candid) = match (
        serving.judge(state, excerpts),
        candidate.judge(state, excerpts),
    ) {
        (Ok(a), Ok(b)) => (a.verdicts, b.verdicts),
        _ => {
            return TwinOutcome {
                rows,
                agreed: 0,
                moves: Vec::new(),
                control_moves: Vec::new(),
                degraded: true,
            };
        }
    };
    if served.len() != rows || candid.len() != rows {
        return TwinOutcome {
            rows,
            agreed: 0,
            moves: Vec::new(),
            control_moves: Vec::new(),
            degraded: true,
        };
    }
    let mut agreed = 0usize;
    let mut moves = Vec::new();
    let mut control_moves = Vec::new();
    for (index, (a, b)) in served.iter().zip(candid.iter()).enumerate() {
        if a.label == b.label {
            agreed += 1;
        } else {
            moves.push(index);
            if controls.get(index).copied().unwrap_or(false) {
                control_moves.push(index);
            }
        }
    }
    TwinOutcome {
        rows,
        agreed,
        moves,
        control_moves,
        degraded: false,
    }
}
