//! Circuit breaker for the fix loop: repeated dead waves and one
//! cause failing many files both stop the run with a named reason.

use std::collections::{HashMap, HashSet};

/// Breaker policy; strict is the only shipped preset.
#[derive(Debug, Clone)]
pub struct BreakerConfig {
    /// Consecutive waves with no keep and no convergence that stop the loop.
    pub max_consecutive_failures: usize,
    /// Waves without a verified outcome that stop the loop.
    pub max_stagnant_passes: usize,
    /// Distinct files terminally failing with one cause that stop the loop.
    pub max_systemic_items: usize,
}

impl BreakerConfig {
    /// Strict preset: fail fast on repetition and shared causes.
    #[must_use]
    pub fn strict() -> Self {
        Self {
            max_consecutive_failures: 3,
            max_stagnant_passes: 6,
            max_systemic_items: 3,
        }
    }
}

/// Loop breaker: certified waves reset the trip wires; only waves with
/// no keeps and no convergences count toward repetition.
pub struct LoopBreaker {
    config: BreakerConfig,
    consecutive_failures: usize,
    stagnant: usize,
    systemic: HashMap<String, HashSet<String>>,
}

impl LoopBreaker {
    /// New breaker over an explicit policy.
    #[must_use]
    pub fn new(config: BreakerConfig) -> Self {
        Self {
            config,
            consecutive_failures: 0,
            stagnant: 0,
            systemic: HashMap::new(),
        }
    }

    /// Observe one wave: `certified` when it kept or converged anything,
    /// `failing` as (file, cause) pairs for terminally failed files.
    pub fn observe(&mut self, certified: bool, failing: &[(String, String)]) -> Option<String> {
        if certified {
            self.consecutive_failures = 0;
            self.stagnant = 0;
            return None;
        }
        self.consecutive_failures += 1;
        self.stagnant += 1;
        for (file, cause) in failing {
            if cause.is_empty() {
                continue;
            }
            self.systemic
                .entry(cause.clone())
                .or_default()
                .insert(file.clone());
        }
        if self.consecutive_failures >= self.config.max_consecutive_failures {
            return Some("breaker: repeated dead waves".to_string());
        }
        if self.stagnant >= self.config.max_stagnant_passes {
            return Some("breaker: no verified outcome".to_string());
        }
        for (cause, files) in &self.systemic {
            if files.len() >= self.config.max_systemic_items {
                return Some(format!("breaker: systemic cause {cause}"));
            }
        }
        None
    }
}
