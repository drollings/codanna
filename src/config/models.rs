//! One endpoint record per model role plus per-point thresholds.
//!
//! The `[models]` table is the single home for backend selection: the
//! decision role carries its full record here, and the embedding record
//! falls back to the legacy `[semantic_search]` remote keys only while
//! that record is untouched. There is no `[decision]` table.

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use super::SemanticSearchConfig;
use super::defaults::{
    default_decision_backend, default_decision_base_url, default_decision_enabled,
    default_decision_local_model, default_decision_max_candidates,
    default_decision_max_excerpt_chars, default_decision_mode, default_decision_model,
    default_decision_threshold_act, default_decision_threshold_review, default_decision_timeout_ms,
};

/// Timeout for the chat role; no legacy value exists (chat is new here).
/// Cold model loads on shared gateways routinely exceed ten seconds,
/// and the transport degrades open past the budget anyway.
fn default_chat_timeout_ms() -> u64 {
    60_000
}

/// Timeout for the embedding role, matching the remote embedder's
/// per-request budget.
fn default_embedding_timeout_ms() -> u64 {
    30_000
}

/// One endpoint record shared by every role: remote contact only when
/// `enabled`; an untouched record resolves from its legacy alias.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelEndpoint {
    /// Contact a remote endpoint for this role when true.
    #[serde(default)]
    pub enabled: bool,
    /// Endpoint base URL (loopback or https when enabled).
    #[serde(default)]
    pub base_url: String,
    /// Model name sent to the endpoint.
    #[serde(default)]
    pub model: String,
    /// Per-attempt HTTP timeout in milliseconds.
    #[serde(default = "default_decision_timeout_ms")]
    pub timeout_ms: u64,
}

/// Per-decision-point thresholds; same ordering shape as the gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PointThresholds {
    /// High-confidence bar for this point.
    #[serde(default = "default_decision_threshold_act")]
    pub act: f32,
    /// Review bar for this point.
    #[serde(default = "default_decision_threshold_review")]
    pub review: f32,
}

/// `[models.decision]` table: the single home for the decision role.
/// Every legacy `[decision]` key lives here now; no alias table is
/// consulted. Serde fills absent keys from the shipped defaults, so a
/// minimal record (`enabled` + `base_url` + `model`) is a complete one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionModelConfig {
    /// Master kill switch; false preserves today's bytes exactly.
    #[serde(default = "default_decision_enabled")]
    pub enabled: bool,
    /// Judge selector: "auto" (local-first), "local", or "remote".
    #[serde(default = "default_decision_backend")]
    pub backend: String,
    /// Remote /v1/systemone base (loopback or https when set).
    #[serde(default = "default_decision_base_url")]
    pub base_url: String,
    /// Local judge: dir with decoder + tokenizer.json, or HF id for the shared cache.
    #[serde(default = "default_decision_local_model")]
    pub local_model: String,
    /// Judge model name sent to the backend.
    #[serde(default = "default_decision_model")]
    pub model: String,
    /// Per-attempt backend timeout in milliseconds (cost control, not quality).
    #[serde(default = "default_decision_timeout_ms")]
    pub timeout_ms: u64,
    /// Gate posture: "shadow" measures only, "enforce" demotes/drops when earned.
    #[serde(default = "default_decision_mode")]
    pub mode: String,
    /// Keep at or above this confidence (high-confidence relevance).
    #[serde(default = "default_decision_threshold_act")]
    pub threshold_act: f32,
    /// Demote at or above, drop below (ordered: review <= act).
    #[serde(default = "default_decision_threshold_review")]
    pub threshold_review: f32,
    /// Max candidates judged per call; rest pass unjudged.
    #[serde(default = "default_decision_max_candidates")]
    pub max_candidates: usize,
    /// Max excerpt chars per candidate, identical for both backends.
    #[serde(default = "default_decision_max_excerpt_chars")]
    pub max_excerpt_chars: usize,
}

impl Default for DecisionModelConfig {
    fn default() -> Self {
        Self {
            enabled: default_decision_enabled(),
            backend: default_decision_backend(),
            base_url: default_decision_base_url(),
            local_model: default_decision_local_model(),
            model: default_decision_model(),
            timeout_ms: default_decision_timeout_ms(),
            mode: default_decision_mode(),
            threshold_act: default_decision_threshold_act(),
            threshold_review: default_decision_threshold_review(),
            max_candidates: default_decision_max_candidates(),
            max_excerpt_chars: default_decision_max_excerpt_chars(),
        }
    }
}

impl DecisionModelConfig {
    /// Fail-closed validation; inert when disabled.
    /// Threshold ordering reuses the shared set validator so the gate and
    /// the config reject the same pairs; diagnostics stay in config terms.
    pub fn validate(&self) -> Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        if self.backend != "auto" && self.backend != "local" && self.backend != "remote" {
            return Err(format!(
                "models.decision: backend must be 'auto', 'local', or 'remote', got {:?}",
                self.backend
            ));
        }
        if self.backend == "remote" && self.base_url.trim().is_empty() {
            return Err(
                "models.decision: base_url must be set when models.decision.enabled is true with backend 'remote'"
                    .to_string(),
            );
        }
        if self.backend == "local" && self.local_model.trim().is_empty() {
            return Err(
                "models.decision: local_model must be set when models.decision.enabled is true with backend 'local'"
                    .to_string(),
            );
        }
        if self.backend == "auto"
            && self.base_url.trim().is_empty()
            && self.local_model.trim().is_empty()
        {
            return Err(
                "models.decision: one of base_url or local_model must be set when models.decision.enabled is true with backend 'auto'"
                    .to_string(),
            );
        }
        if self.model.trim().is_empty() {
            return Err(
                "models.decision: model must be set when models.decision.enabled is true"
                    .to_string(),
            );
        }
        let thresholds = fluent_decision::decision::ThresholdSet {
            act: f64::from(self.threshold_act),
            review: f64::from(self.threshold_review),
        };
        if let Err(reason) = thresholds.validate() {
            return Err(format!(
                "models.decision: thresholds invalid (threshold_review={} threshold_act={}): {reason}; need 0<=threshold_review<=threshold_act<=1",
                self.threshold_review, self.threshold_act
            ));
        }
        if self.mode != "shadow" && self.mode != "enforce" {
            return Err(format!(
                "models.decision: mode must be 'shadow' or 'enforce', got {:?}",
                self.mode
            ));
        }
        if self.timeout_ms == 0 {
            return Err("models.decision: timeout_ms must be greater than zero".to_string());
        }
        if self.max_candidates == 0 {
            return Err("models.decision: max_candidates must be greater than zero".to_string());
        }
        if self.max_excerpt_chars == 0 {
            return Err("models.decision: max_excerpt_chars must be greater than zero".to_string());
        }
        // Any set remote base validates, whatever the backend selects.
        if !self.base_url.trim().is_empty() {
            if let Err(reason) = check_endpoint_base_url(&self.base_url) {
                return Err(format!("models.decision: base_url {reason}"));
            }
        }
        Ok(())
    }

    /// True when the gate may judge (enabled and valid).
    pub fn is_active(&self) -> bool {
        self.enabled && self.validate().is_ok()
    }

    /// True when shadow measuring is selected.
    pub fn is_shadow(&self) -> bool {
        self.enabled && self.mode == "shadow" && self.validate().is_ok()
    }
}

/// Per-decision serving gates over one earned decision point. Each is
/// default-off: an earned registry entry authorizes the point, and only the
/// explicitly enabled specific decision may act on its labels. No gate is a
/// blanket trust transfer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct DecisionGates {
    /// Apply earned relevance Keep/Demote ordering after task-value stages.
    #[serde(default)]
    pub demote: bool,
    /// Apply earned relevance Drop classification to withhold rows.
    #[serde(default)]
    pub suppress: bool,
    /// Allow an earned choice proposal to float its winner keep-all.
    #[serde(default)]
    pub choice: bool,
}

/// `[models]` table: one record per role plus per-point thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelsConfig {
    /// Generative transport role (never a serving caller).
    #[serde(default = "default_chat_endpoint")]
    pub chat: ModelEndpoint,
    /// Relevance-judge role: the only decision home (no legacy alias).
    #[serde(default)]
    pub decision: DecisionModelConfig,
    /// Embedding role; disabled + empty base selects the local pool.
    #[serde(default = "default_embedding_endpoint")]
    pub embedding: ModelEndpoint,
    /// Per-point thresholds keyed by point (`recall_relevance`, …).
    #[serde(default = "default_points")]
    pub points: IndexMap<String, PointThresholds>,
    /// Default-off per-decision gates over earned point authority.
    #[serde(default)]
    pub decision_gates: DecisionGates,
}

fn default_chat_endpoint() -> ModelEndpoint {
    ModelEndpoint {
        enabled: false,
        base_url: String::new(),
        model: String::new(),
        timeout_ms: default_chat_timeout_ms(),
    }
}

fn default_embedding_endpoint() -> ModelEndpoint {
    ModelEndpoint {
        enabled: false,
        base_url: String::new(),
        model: String::new(),
        timeout_ms: default_embedding_timeout_ms(),
    }
}

fn default_points() -> IndexMap<String, PointThresholds> {
    let mut points = IndexMap::new();
    for name in [
        "recall_relevance",
        "triage_class",
        "steer_disambiguate",
        "recall_rerank",
    ] {
        points.insert(
            name.to_string(),
            PointThresholds {
                act: default_decision_threshold_act(),
                review: default_decision_threshold_review(),
            },
        );
    }
    points
}

impl Default for ModelsConfig {
    fn default() -> Self {
        Self {
            chat: default_chat_endpoint(),
            decision: DecisionModelConfig::default(),
            embedding: default_embedding_endpoint(),
            points: default_points(),
            decision_gates: DecisionGates::default(),
        }
    }
}

impl ModelEndpoint {
    /// Fail-closed validation; inert when disabled.
    pub fn validate(&self, role: &str) -> Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        if self.base_url.trim().is_empty() {
            return Err(format!(
                "models: {role} base_url must be set when models.{role}.enabled is true"
            ));
        }
        if self.model.trim().is_empty() {
            return Err(format!(
                "models: {role} model must be set when models.{role}.enabled is true"
            ));
        }
        if self.timeout_ms == 0 {
            return Err(format!(
                "models: {role} timeout_ms must be greater than zero"
            ));
        }
        if let Err(reason) = check_endpoint_base_url(&self.base_url) {
            return Err(format!("models: {role} base_url {reason}"));
        }
        Ok(())
    }
}

impl PointThresholds {
    /// Shipped pair used when the table omits a point's key.
    pub(crate) fn shipped() -> Self {
        Self {
            act: default_decision_threshold_act(),
            review: default_decision_threshold_review(),
        }
    }
    /// Same ordering rule as the gate, naming the point. Reuses the
    /// shared set validator; the message stays in config terms.
    pub fn validate(&self, name: &str) -> Result<(), String> {
        let set = fluent_decision::decision::ThresholdSet {
            act: f64::from(self.act),
            review: f64::from(self.review),
        };
        set.validate().map_err(|reason| {
            format!(
                "models: points.{name} thresholds invalid (threshold_review={} threshold_act={}): {reason}; need 0<=threshold_review<=threshold_act<=1",
                self.review, self.act
            )
        })?;
        Ok(())
    }
}

impl ModelsConfig {
    /// Fail-closed validation; inert records stay silent.
    pub fn validate(&self) -> Result<(), String> {
        self.chat.validate("chat")?;
        self.decision.validate()?;
        self.embedding.validate("embedding")?;
        let mut names: Vec<&str> = Vec::with_capacity(self.points.len());
        for (name, pair) in &self.points {
            if name.trim().is_empty() {
                return Err("models: points key must not be blank".to_string());
            }
            if names.contains(&name.as_str()) {
                return Err(format!("models: duplicate points key {name:?}"));
            }
            names.push(name.as_str());
            pair.validate(name)?;
        }
        Ok(())
    }

    /// Merge explicit `[models]` records over legacy aliases. The decision
    /// record stands alone (no legacy alias); an untouched embedding
    /// record resolves from the matching legacy source so old and new
    /// spellings produce byte-identical output.
    #[must_use]
    pub fn resolved(&self, semantic: &SemanticSearchConfig) -> ModelsConfig {
        if legacy_in_play(semantic) {
            static WARN: std::sync::Once = std::sync::Once::new();
            WARN.call_once(|| {
                tracing::warn!(
                    target: "config",
                    "legacy [semantic_search] keys are deprecated aliases; move them under [models.embedding]"
                );
            });
        }
        let embedding_record = if self.embedding == default_embedding_endpoint() {
            ModelEndpoint {
                enabled: semantic.remote_url.is_some(),
                base_url: semantic.remote_url.clone().unwrap_or_default(),
                model: semantic.remote_model.clone().unwrap_or_default(),
                timeout_ms: default_embedding_timeout_ms(),
            }
        } else {
            self.embedding.clone()
        };
        ModelsConfig {
            chat: self.chat.clone(),
            decision: self.decision.clone(),
            embedding: embedding_record,
            points: self.points.clone(),
            decision_gates: self.decision_gates.clone(),
        }
    }
}

/// True when any legacy alias carries a non-default value.
fn legacy_in_play(semantic: &SemanticSearchConfig) -> bool {
    semantic.remote_url.is_some()
        || semantic.remote_model.is_some()
        || semantic.remote_dim.is_some()
}

/// Loopback-or-https rule shared by every endpoint validator.
pub(crate) fn check_endpoint_base_url(raw: &str) -> Result<(), String> {
    let trimmed = raw.trim();
    let (scheme, _) = trimmed
        .split_once("://")
        .ok_or_else(|| format!("{trimmed:?} must be http(s)://host with loopback-or-https rule"))?;
    if scheme != "http" && scheme != "https" {
        return Err(format!(
            "{trimmed:?} must use http or https with loopback-or-https rule"
        ));
    }
    let (host_raw, _) = fluent_llm::url::extract_host_and_port(trimmed);
    let host = host_raw.trim();
    if host.is_empty() {
        return Err(format!("{trimmed:?} has empty host"));
    }
    let lower = host.to_ascii_lowercase();
    let loopback = lower == "localhost" || lower == "::1" || is_loopback_ipv4(&lower);
    if scheme == "http" && !loopback {
        return Err(format!(
            "{trimmed:?} uses http with non-loopback host; use loopback or https"
        ));
    }
    if scheme == "https" && is_private_ipv4(&lower) && !loopback {
        return Err(format!(
            "{trimmed:?} targets a private network over https; use loopback or public https"
        ));
    }
    Ok(())
}

/// 127.0.0.0/8 covers loopback.
fn is_loopback_ipv4(host: &str) -> bool {
    let octets: Vec<&str> = host.split('.').collect();
    if octets.len() != 4 || octets[0] != "127" {
        return false;
    }
    octets.iter().all(|o| o.parse::<u8>().is_ok())
}

/// Private RFC1918 ranges (10/8, 172.16/12, 192.168/16).
fn is_private_ipv4(host: &str) -> bool {
    let parts: Vec<Option<u8>> = host.split('.').map(|o| o.parse::<u8>().ok()).collect();
    if parts.len() != 4 || parts.iter().any(|p| p.is_none()) {
        return false;
    }
    let b: Vec<u8> = parts.into_iter().map(|p| p.unwrap()).collect();
    b[0] == 10 || (b[0] == 172 && (16..=31).contains(&b[1])) || (b[0] == 192 && b[1] == 168)
}

#[cfg(test)]
mod canonicalizer_sweep_tests {
    #[test]
    fn endpoint_validation_uses_shared_canonicalizer() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/config/models.rs");
        let src = std::fs::read_to_string(path).expect("models source readable");
        let code = src
            .split("mod canonicalizer_sweep_tests")
            .next()
            .unwrap_or(&src);
        assert!(
            code.contains("extract_host_and_port"),
            "endpoint validation goes through the shared canonicalizer"
        );
        assert!(
            !code.contains("matches(':').count() == 1"),
            "no hand-rolled port strip in endpoint validation"
        );
    }
}
