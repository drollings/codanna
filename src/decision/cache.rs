//! Bounded verdict cache over the shared decision cache.
//!
//! Keys frame the full judgment identity (point, spec version, model
//! fingerprint, state, excerpt) through the shared key vocabulary; only
//! measured verdicts are stored, never faults and never degraded rows.
//! The admission rule lives in one place: [`should_store`].

use fluent_llm::decision::{
    CacheKeyInput, Decision, DecisionCache, DecisionError, DecisionKind,
};
use std::future::Future;

use super::client::ScoreVerdict;

/// Frame one question's cache key. Same inputs always frame the same key;
/// any identity axis moving (version bump, fingerprint change, new state)
/// misses by construction.
#[must_use]
pub fn cache_key(
    point_id: &str,
    version: u64,
    model: &str,
    endpoint: &str,
    fingerprint: &str,
    state: &str,
    excerpt: &str,
) -> String {
    CacheKeyInput {
        state: state.to_string(),
        question: excerpt.to_string(),
        prompt: excerpt.to_string(),
        instructions: String::new(),
        question_id: point_id.to_string(),
        version,
        model: model.to_string(),
        endpoint: endpoint.to_string(),
        extras: serde_json::Value::Null,
        think: None,
        redaction_policy: 0,
        fingerprint: Some(fingerprint.to_string()),
        descriptions: Vec::new(),
        kind: DecisionKind::Score,
        options: ["0", "50", "100"]
            .iter()
            .map(ToString::to_string)
            .collect(),
    }
    .key()
}

/// Measured verdicts store; faults and degraded rows never reach `insert`.
#[must_use]
pub fn should_store(decided: &Decision) -> bool {
    !decided.degraded
}

/// Lift a gate verdict into the shared decision shape for storage.
pub fn to_decision(
    verdict: &ScoreVerdict,
    model: &str,
    version: u64,
) -> Result<Decision, String> {
    let distribution: Vec<(String, f64)> = verdict
        .distribution
        .iter()
        .map(|(label, mass)| (label.clone(), f64::from(*mass)))
        .collect();
    Decision::from_distribution(
        &verdict.label,
        distribution,
        model.to_string(),
        version,
        0,
        false,
    )
    .map_err(|e| e.to_string())
}

/// Lower a stored decision back onto the gate taxonomy.
#[must_use]
pub fn from_decision(decided: &Decision) -> ScoreVerdict {
    let mut distribution: Vec<(String, f32)> = decided
        .distribution
        .iter()
        .map(|(label, mass)| (label.clone(), *mass as f32))
        .collect();
    distribution.sort_by(|a, b| b.1.total_cmp(&a.1));
    ScoreVerdict {
        label: decided.label.clone(),
        confidence: decided.confidence as f32,
        distribution,
    }
}

/// Bounded cache; capacity fixed at construction, LRU eviction inside.
pub struct VerdictCache {
    inner: DecisionCache,
}

impl VerdictCache {
    /// Build holding up to `capacity` verdicts.
    pub fn new(capacity: usize) -> Result<Self, String> {
        Ok(Self {
            inner: DecisionCache::try_new(capacity)?,
        })
    }

    /// Look up one framed key without loading.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<Decision> {
        self.inner.get(key)
    }

    /// Store one measured verdict; degraded rows are refused.
    pub fn insert(&self, key: String, decided: Decision) {
        if should_store(&decided) {
            self.inner.insert(key, decided);
        }
    }

    /// Coalesced load: concurrent misses for one key elect a single leader;
    /// waiters share the leader's value and report a cache hit. Delegates to
    /// the shared singleflight; framing and admission stay where they are.
    pub async fn get_or_decide<Fut>(
        &self,
        key: String,
        decide: Fut,
    ) -> Result<Decision, DecisionError>
    where
        Fut: Future<Output = Result<Decision, DecisionError>> + Send,
    {
        self.inner.get_or_decide(key, decide).await
    }

    /// Entries currently held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// True when nothing is stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}
