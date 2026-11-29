//! Pinned question specs: one versioned spec per decision point.
//!
//! The registry is the single home of prompt identity. Specs borrow
//! thresholds from `[models.points]` and the timeout from the decision
//! endpoint; rendering itself lives in `prompts.rs`.

use fluent_llm::decision::QuestionSpec;

use crate::config::{PointThresholds, Settings};

/// Decision point with a pinned spec (id and version are frozen).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionPoint {
    /// Relevance score over retrieval candidates.
    RecallRelevance,
    /// Fix-class choice over residual diagnostics.
    TriageClass,
    /// Referent choice among same-named candidates.
    SteerDisambiguate,
    /// Best-of-recall choice over served candidates (positional keys).
    RecallRerank,
}

impl DecisionPoint {
    /// All points in registry order.
    #[must_use]
    pub fn all() -> [Self; 4] {
        [
            Self::RecallRelevance,
            Self::TriageClass,
            Self::SteerDisambiguate,
            Self::RecallRerank,
        ]
    }

    /// Stable spec id (`recall.relevance`, …).
    #[must_use]
    pub fn id(self) -> &'static str {
        match self {
            Self::RecallRelevance => "recall.relevance",
            Self::TriageClass => "triage.class",
            Self::SteerDisambiguate => "steer.disambiguate",
            Self::RecallRerank => "recall.rerank",
        }
    }

    /// `[models.points]` key for this point's thresholds.
    #[must_use]
    pub fn config_key(self) -> &'static str {
        match self {
            Self::RecallRelevance => "recall_relevance",
            Self::TriageClass => "triage_class",
            Self::SteerDisambiguate => "steer_disambiguate",
            Self::RecallRerank => "recall_rerank",
        }
    }

    /// Frozen spec version; a prompt change bumps this, never edits in place.
    #[must_use]
    pub fn version(self) -> u64 {
        1
    }

    /// Thresholds for this point, falling back to the shipped pair when
    /// the table omits the key.
    #[must_use]
    pub fn thresholds(self, settings: &Settings) -> PointThresholds {
        settings
            .models
            .points
            .get(self.config_key())
            .cloned()
            .unwrap_or_else(PointThresholds::shipped)
    }

    /// Build this point's pinned spec over the live settings.
    #[must_use]
    pub fn spec(self, settings: &Settings) -> QuestionSpec {
        let thresholds = self.thresholds(settings);
        let timeout_ms = settings
            .models
            .resolved(&settings.decision, &settings.semantic_search)
            .decision
            .timeout_ms;
        let (kind, template, options, rotation) = match self {
            Self::RecallRelevance => (
                "score",
                "Rate the relevance of the excerpt to the state on this scale: 0 = irrelevant, 50 = partial, 100 = relevant. Answer with a single score.",
                "irrelevant,partial,relevant",
                "none",
            ),
            Self::RecallRerank => (
                "choice",
                "Which candidate best answers the question? Answer with the key.",
                "first,second,third,fourth,fifth,sixth",
                "none",
            ),
            Self::TriageClass => (
                "choice",
                "Classify the residual diagnostic into exactly one mechanical fix class. Answer with the class name.",
                "rustfmt,clippy-fix,style,removal,import,mut,external,needs-human",
                "rotate",
            ),
            Self::SteerDisambiguate => (
                "choice",
                "The name below matches several symbols. Answer with the position of the intended referent.",
                "first,second,third,fourth,fifth,sixth",
                "rotate",
            ),
        };
        QuestionSpec::new()
            .id(self.id().to_string())
            .version(self.version())
            .kind(kind.to_string())
            .prompt_template(template.to_string())
            .options_csv(options.to_string())
            .act_threshold(f64::from(thresholds.act))
            .review_threshold(f64::from(thresholds.review))
            .timeout_ms(timeout_ms)
            .cacheable(true)
            .rotation(rotation.to_string())
            .build()
    }
}
