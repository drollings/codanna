//! One backend constructor per model role plus a shadow twin harness.
//!
//! Selection policy lives here alone: every judge call site builds
//! through `backend_for` or `probe_decision`, never inline. The twin
//! harness judges one excerpt set through two backends and tallies
//! agreement without serving anything.

use super::client::{DecideBackend, DecideClient, ProbeOutcome};
use super::local::LocalDecideBackend;
use super::points::DecisionPoint;
use crate::config::{ModelEndpoint, ModelsConfig, Settings};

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

    /// Borrow this role's record from the table.
    #[must_use]
    pub fn endpoint(self, models: &ModelsConfig) -> &ModelEndpoint {
        match self {
            Self::Chat => &models.chat,
            Self::Decision => &models.decision,
            Self::Embedding => &models.embedding,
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
#[must_use]
pub fn decision_selection(settings: &Settings) -> Option<&'static str> {
    match settings.decision.backend.as_str() {
        "local" => Some("local"),
        "remote" => Some("remote"),
        _ => settings.decision.selected_backend(),
    }
}

/// Build one decision judge of an explicit kind. Local construction
/// never fails; remote failure carries the client detail for the
/// caller to render (benchmark exits, fix and shadow skip).
pub fn backend_for_selection(
    kind: &str,
    settings: &Settings,
) -> Result<JudgeBackend, String> {
    match kind {
        "local" => {
            let resolved =
                settings
                    .models
                    .resolved(&settings.decision, &settings.semantic_search);
            Ok(JudgeBackend::Local(LocalDecideBackend::new(
                &settings.decision.local_model,
                &resolved.decision.model,
                settings.decision.max_excerpt_chars,
            )))
        }
        _ => {
            let resolved =
                settings
                    .models
                    .resolved(&settings.decision, &settings.semantic_search);
            // Served wire renders the pinned spec; hermetic `new()` keeps
            // the frozen legacy words for the frozen battery.
            let template = DecisionPoint::RecallRelevance.spec(settings).prompt_template;
            DecideClient::new(
                &resolved.decision.base_url,
                &resolved.decision.model,
                resolved.decision.timeout_ms,
            )
            .map(|client| JudgeBackend::Remote(client.with_template(template)))
        }
    }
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
    choice_best_for_point(backend, settings, state, excerpts, DecisionPoint::RecallRerank)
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
) -> Option<usize> {
    if excerpts.len() < 2 {
        return None;
    }
    let JudgeBackend::Remote(client) = backend else {
        return None;
    };
    let spec = point.spec(settings);
    let mut keys = spec.options();
    keys.truncate(excerpts.len());
    if keys.len() < 2 {
        return None;
    }
    let slots: Vec<String> = (0..excerpts.len()).map(|i| i.to_string()).collect();
    let salt = excerpts
        .iter()
        .fold(0u64, |acc, excerpt| acc.wrapping_add(excerpt.len() as u64));
    let mut order = Vec::with_capacity(slots.len());
    for slot in fluent_llm::decision::rotated_options(&slots, &spec.rotation, spec.seed, salt) {
        let Ok(index) = slot.parse::<usize>() else {
            return None;
        };
        order.push(index);
    }
    let candidates: Vec<(String, String)> = keys
        .iter()
        .zip(order.iter())
        .map(|(key, &index)| (key.clone(), excerpts[index].clone()))
        .collect();
    let outcome = client
        .judge_choice(state, &candidates, &spec.prompt_template)
        .ok()?;
    let winner = outcome.verdicts.first()?;
    let position = keys.iter().position(|key| key == &winner.label)?;
    order.get(position).copied()
}

/// Build this role's judge, if any. The decision leg follows
/// `decision_selection` over the resolved record; the local leg still
/// reads its model path from the legacy key until the table grows one.
/// Chat and embedding have no judge construction path yet.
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
    if !settings.decision.is_active() {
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
    let (served, candid) = match (serving.judge(state, excerpts), candidate.judge(state, excerpts))
    {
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
