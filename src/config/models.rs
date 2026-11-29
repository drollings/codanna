//! One endpoint record per model role plus per-point thresholds.
//!
//! The `[models]` table generalizes the scattered backend selection
//! (`[decision]` keys, `[semantic_search]` remote keys, `CODANNA_EMBED_*`
//! env) into a single record shape. Legacy keys stay as deprecated
//! aliases: when a `[models.*]` record is untouched, resolution falls
//! back to the legacy source so effective config is byte-identical
//! either way (pinned by tests).

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use super::defaults::{
    default_decision_model, default_decision_threshold_act, default_decision_threshold_review,
    default_decision_timeout_ms,
};
use super::{DecisionConfig, SemanticSearchConfig};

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

/// `[models]` table: one record per role plus per-point thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelsConfig {
    /// Generative transport role (never a serving caller).
    #[serde(default = "default_chat_endpoint")]
    pub chat: ModelEndpoint,
    /// Relevance-judge role.
    #[serde(default = "default_models_decision_endpoint")]
    pub decision: ModelEndpoint,
    /// Embedding role; disabled + empty base selects the local pool.
    #[serde(default = "default_embedding_endpoint")]
    pub embedding: ModelEndpoint,
    /// Per-point thresholds keyed by point (`recall_relevance`, …).
    #[serde(default = "default_points")]
    pub points: IndexMap<String, PointThresholds>,
}

fn default_chat_endpoint() -> ModelEndpoint {
    ModelEndpoint {
        enabled: false,
        base_url: String::new(),
        model: String::new(),
        timeout_ms: default_chat_timeout_ms(),
    }
}

fn default_models_decision_endpoint() -> ModelEndpoint {
    ModelEndpoint {
        enabled: false,
        base_url: String::new(),
        model: default_decision_model(),
        timeout_ms: default_decision_timeout_ms(),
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
            decision: default_models_decision_endpoint(),
            embedding: default_embedding_endpoint(),
            points: default_points(),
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
    /// Same ordering rule as the gate, naming the point.
    pub fn validate(&self, name: &str) -> Result<(), String> {
        if !(0.0..=1.0).contains(&self.act) || !(0.0..=1.0).contains(&self.review) {
            return Err(format!(
                "models: points.{name} thresholds out of range (threshold_review={} threshold_act={}); need 0<=threshold_review<=threshold_act<=1",
                self.review, self.act
            ));
        }
        if self.review > self.act {
            return Err(format!(
                "models: points.{name} threshold_review ({}) must not exceed threshold_act ({}); need 0<=threshold_review<=threshold_act<=1",
                self.review, self.act
            ));
        }
        Ok(())
    }
}

impl ModelsConfig {
    /// Fail-closed validation; inert records stay silent.
    pub fn validate(&self) -> Result<(), String> {
        self.chat.validate("chat")?;
        self.decision.validate("decision")?;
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

    /// Merge explicit `[models]` records over legacy aliases. A record
    /// left at its role default resolves from the matching legacy source
    /// so old and new spellings produce byte-identical output.
    #[must_use]
    pub fn resolved(
        &self,
        decision: &DecisionConfig,
        semantic: &SemanticSearchConfig,
    ) -> ModelsConfig {
        if legacy_in_play(decision, semantic) {
            static WARN: std::sync::Once = std::sync::Once::new();
            WARN.call_once(|| {
                tracing::warn!(
                    target: "config",
                    "legacy [decision]/[semantic_search] keys are deprecated aliases; move them under [models.*]"
                );
            });
        }
        let decision_record = if self.decision == default_models_decision_endpoint() {
            ModelEndpoint {
                enabled: decision.enabled,
                base_url: decision.base_url.clone(),
                model: decision.model.clone(),
                timeout_ms: decision.timeout_ms,
            }
        } else {
            self.decision.clone()
        };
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
            decision: decision_record,
            embedding: embedding_record,
            points: self.points.clone(),
        }
    }
}

/// True when any legacy alias carries a non-default value.
fn legacy_in_play(decision: &DecisionConfig, semantic: &SemanticSearchConfig) -> bool {
    decision.enabled
        || !decision.base_url.trim().is_empty()
        || !decision.local_model.trim().is_empty()
        || !decision.model.trim().is_empty()
        || semantic.remote_url.is_some()
        || semantic.remote_model.is_some()
        || semantic.remote_dim.is_some()
}

/// Loopback-or-https rule shared by every endpoint validator.
pub(crate) fn check_endpoint_base_url(raw: &str) -> Result<(), String> {
    let trimmed = raw.trim();
    let (scheme, rest) = trimmed.split_once("://").ok_or_else(|| {
        format!("{trimmed:?} must be http(s)://host with loopback-or-https rule")
    })?;
    if scheme != "http" && scheme != "https" {
        return Err(format!(
            "{trimmed:?} must use http or https with loopback-or-https rule"
        ));
    }
    let mut host_part = rest.split(['/', '?', '#']).next().unwrap_or("").trim();
    if let Some(at) = host_part.rfind('@') {
        host_part = &host_part[at + 1..];
    }
    let host = if let Some(stripped) = host_part.strip_prefix('[') {
        stripped.split(']').next().unwrap_or("").trim()
    } else if host_part.matches(':').count() == 1 {
        host_part.split(':').next().unwrap_or("").trim()
    } else {
        host_part
    };
    if host.is_empty() {
        return Err(format!("{trimmed:?} has empty host"));
    }
    let lower = host.to_ascii_lowercase();
    let loopback = lower == "localhost"
        || lower == "::1"
        || host_part.starts_with("[::1]")
        || is_loopback_ipv4(&lower);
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
