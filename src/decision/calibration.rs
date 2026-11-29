//! Frozen-golden calibration harness with per-backend bars.
//!
//! Judges once per backend, sweeps the shared rule, selects at most
//! one pair; without live judgments nothing is selected or persisted.

use super::client::DecideBackend;
use super::filter::classify_verdict;
use serde::{Deserialize, Serialize};

/// Checked-in golden set; the only scorer input.
pub const GOLDENS_JSON: &str = include_str!("goldens.json");

/// Sweep brackets the shipped defaults on both sides.
pub const SWEEP_ACTS: [f32; 3] = [0.65, 0.75, 0.85];
/// Sweep brackets the shipped defaults on both sides.
pub const SWEEP_REVIEWS: [f32; 3] = [0.35, 0.45, 0.55];

/// Deterministic recall serves everything, so the gate must match it.
pub const BASELINE_RECALL: f32 = 1.0;

/// Golden relevance expectation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Expected {
    /// Must stay served at or above baseline recall.
    Relevant,
    /// Plausible junk the gate should lift out.
    Irrelevant,
}

/// Must-not-fire control group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Control {
    /// Resolved structurally, never judged.
    Exact,
    /// Authoritative doc for its query, never dropped at any pair.
    Provenance,
}

/// One frozen golden pair.
#[derive(Debug, Clone)]
pub struct GoldenPair {
    /// Stable id for the report.
    pub id: String,
    /// Judge state.
    pub query: String,
    /// Single judged excerpt.
    pub excerpt: String,
    /// Relevance expectation.
    pub expected: Expected,
    /// Control group, if any.
    pub control: Option<Control>,
}

/// Frozen golden set.
#[derive(Debug, Clone)]
pub struct GoldenSet {
    /// Schema version.
    pub version: u32,
    /// All pairs in file order.
    pub pairs: Vec<GoldenPair>,
}

#[derive(Deserialize)]
struct GoldenFile {
    version: u32,
    pairs: Vec<GoldenEntry>,
}

#[derive(Deserialize)]
struct GoldenEntry {
    id: String,
    query: String,
    excerpt: String,
    expected: String,
    control: Option<String>,
}

/// Load and validate the frozen golden set.
pub fn load_goldens() -> Result<GoldenSet, String> {
    let file: GoldenFile =
        serde_json::from_str(GOLDENS_JSON).map_err(|e| format!("goldens parse: {e}"))?;
    if file.version != 1 {
        return Err(format!("goldens version {} unsupported", file.version));
    }
    let mut pairs = Vec::with_capacity(file.pairs.len());
    for entry in file.pairs {
        let expected = match entry.expected.as_str() {
            "relevant" => Expected::Relevant,
            "irrelevant" => Expected::Irrelevant,
            other => return Err(format!("golden {} bad expected: {other:?}", entry.id)),
        };
        let control = match entry.control.as_deref() {
            None => None,
            Some("exact") => Some(Control::Exact),
            Some("provenance") => Some(Control::Provenance),
            Some(other) => return Err(format!("golden {} bad control: {other:?}", entry.id)),
        };
        if entry.query.trim().is_empty() || entry.excerpt.trim().is_empty() {
            return Err(format!("golden {} has blank query or excerpt", entry.id));
        }
        pairs.push(GoldenPair {
            id: entry.id,
            query: entry.query,
            excerpt: entry.excerpt,
            expected,
            control,
        });
    }
    if pairs.is_empty() {
        return Err("goldens set is empty".to_string());
    }
    Ok(GoldenSet {
        version: file.version,
        pairs,
    })
}

/// Frozen intent label per judged golden id; the v2 rubric reads these.
/// Exact controls never judge, so they are absent by construction.
pub const INTENT_LABELS_JSON: &str = include_str!("intent_labels.json");

/// Load and validate the frozen intent labels. Every label must name a
/// classifier-vocabulary intent; coverage against the golden set (every
/// judged id labeled) is asserted by the twin tests beside the live
/// classifier, so routing-table drift fails loudly.
pub fn load_intent_labels() -> Result<std::collections::HashMap<String, String>, String> {
    #[derive(serde::Deserialize)]
    struct LabelsFile {
        version: u32,
        labels: std::collections::HashMap<String, String>,
    }
    let file: LabelsFile = serde_json::from_str(INTENT_LABELS_JSON)
        .map_err(|e| format!("intent labels parse: {e}"))?;
    if file.version != 1 {
        return Err(format!("intent labels version {} unsupported", file.version));
    }
    const KNOWN: &[&str] = &[
        "exact",
        "definition",
        "caller_seeking",
        "conceptual",
        "orientation",
        "unknown",
    ];
    for (id, label) in &file.labels {
        if !KNOWN.contains(&label.as_str()) {
            return Err(format!("intent label {id} outside classifier vocabulary: {label:?}"));
        }
    }
    if file.labels.is_empty() {
        return Err("intent labels set is empty".to_string());
    }
    Ok(file.labels)
}

/// One judged golden with its live verdict.
struct Judged {
    expected: Expected,
    control: Option<Control>,
    label: String,
    confidence: f32,
}

/// Candidate threshold pair under test.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ThresholdPair {
    /// Keep at or above.
    pub act: f32,
    /// Demote at or above, drop below.
    pub review: f32,
}

/// One sweep row over fixed live verdicts.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct SweepRow {
    /// Candidate keep threshold.
    pub act: f32,
    /// Candidate review threshold.
    pub review: f32,
    /// Golden verdicts scored.
    pub judged: usize,
    /// Relevant goldens still served (kept or demoted).
    pub served_relevant: usize,
    /// All goldens still served.
    pub served_total: usize,
    /// Relevant goldens withheld.
    pub dropped_relevant: usize,
    /// Plausible junk withheld.
    pub dropped_irrelevant: usize,
    /// Controls withheld at this pair.
    pub control_drops: usize,
    /// Relevant served over all served, if anything served.
    pub precision: Option<f32>,
    /// Relevant served over relevant judged.
    pub recall: Option<f32>,
}

/// Calibration report; timings stay out of the stable view.
#[derive(Debug, Clone, Serialize)]
pub struct CalibrationReport {
    /// Harness version.
    pub version: u32,
    /// Judged backend tag.
    pub backend: String,
    /// Judge model name.
    pub model: String,
    /// Golden pairs in file.
    pub goldens: usize,
    /// Relevant goldens in file.
    pub relevant_total: usize,
    /// Irrelevant goldens in file.
    pub irrelevant_total: usize,
    /// Exact-id controls in file.
    pub controls_exact: usize,
    /// Provenance controls in file.
    pub controls_provenance: usize,
    /// Golden excerpts offered.
    pub attempted: usize,
    /// Golden excerpts with live verdicts.
    pub judged: usize,
    /// Worst control drops across the sweep.
    pub control_drops: usize,
    /// Deterministic baseline the gate must match.
    pub baseline_recall: f32,
    /// One row per candidate pair.
    pub candidates: Vec<SweepRow>,
    /// At most one pair, only when bars hold.
    pub selected: Option<ThresholdPair>,
    /// Whether any pair earned enforcement.
    pub bars_met: bool,
    /// Why nothing was selected, when nothing was.
    pub postmortem: String,
    /// Wall-clock judging cost, excluded from golden compares.
    #[serde(skip)]
    pub latency_ms: u128,
}

impl CalibrationReport {
    /// Deterministic view for golden diffs; timings excluded by convention.
    #[must_use]
    pub fn stable_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_string())
    }

    /// Per-spec partition of the headline numbers. Golden excerpts are
    /// relevance judgments, so the split carries the recall point alone
    /// until more points earn calibration.
    #[must_use]
    pub fn spec_split(&self) -> serde_json::Value {
        let point = super::points::DecisionPoint::RecallRelevance;
        serde_json::json!({
            format!("{}@v{}", point.id(), point.version()): {
                "backend": self.backend,
                "model": self.model,
                "attempted": self.attempted,
                "judged": self.judged,
                "control_drops": self.control_drops,
                "selected": self.selected,
                "bars_met": self.bars_met,
            }
        })
    }
}

/// All sweep pairs in fixed order.
#[must_use]
pub fn sweep_candidates() -> Vec<(f32, f32)> {
    let mut out = Vec::with_capacity(9);
    for act in SWEEP_ACTS {
        for review in SWEEP_REVIEWS {
            if review <= act {
                out.push((act, review));
            }
        }
    }
    out
}

/// Pre-registered bar for one sweep row.
#[must_use]
pub fn bars_hold(row: &SweepRow, baseline_recall: f32) -> bool {
    row.recall.unwrap_or(0.0) >= baseline_recall
        && row.control_drops == 0
        && row.dropped_irrelevant > 0
}

/// Judge the goldens once, sweep the shared rule, select at most one pair.
pub fn run_report(
    goldens: &GoldenSet,
    backend: &dyn DecideBackend,
    backend_label: &str,
    model: &str,
) -> CalibrationReport {
    let started = std::time::Instant::now();
    // One packed row per state: verdicts stay ordered, and judging never
    // repeats a state the endpoint may have cached.
    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
    for (gi, pair) in goldens.pairs.iter().enumerate() {
        if pair.control == Some(Control::Exact) {
            continue;
        }
        match groups.iter_mut().find(|(q, _)| q == &pair.query) {
            Some((_, members)) => members.push(gi),
            None => groups.push((pair.query.clone(), vec![gi])),
        }
    }
    let mut judged: Vec<Judged> = Vec::new();
    if !groups.is_empty() {
        let owned: Vec<(String, Vec<String>)> = groups
            .iter()
            .map(|(q, members)| {
                (
                    q.clone(),
                    members
                        .iter()
                        .map(|gi| goldens.pairs[*gi].excerpt.clone())
                        .collect(),
                )
            })
            .collect();
        let refs: Vec<(&str, &[String])> =
            owned.iter().map(|(q, e)| (q.as_str(), e.as_slice())).collect();
        if let Ok(out) = backend.judge_many(&refs) {
            let mut verdicts = out.verdicts.into_iter();
            for (_, members) in &groups {
                for gi in members {
                    if let Some(v) = verdicts.next() {
                        let pair = &goldens.pairs[*gi];
                        judged.push(Judged {
                            expected: pair.expected,
                            control: pair.control,
                            label: v.label,
                            confidence: v.confidence,
                        });
                    }
                }
            }
        }
    }
    let latency_ms = started.elapsed().as_millis();

    let relevant_total = goldens
        .pairs
        .iter()
        .filter(|p| p.expected == Expected::Relevant)
        .count();
    let irrelevant_total = goldens
        .pairs
        .iter()
        .filter(|p| p.expected == Expected::Irrelevant)
        .count();
    let controls_exact = goldens
        .pairs
        .iter()
        .filter(|p| p.control == Some(Control::Exact))
        .count();
    let controls_provenance = goldens
        .pairs
        .iter()
        .filter(|p| p.control == Some(Control::Provenance))
        .count();
    let attempted = goldens.pairs.len() - controls_exact;

    let mut candidates = Vec::new();
    for (act, review) in sweep_candidates() {
        let mut served_relevant = 0usize;
        let mut served_total = 0usize;
        let mut dropped_relevant = 0usize;
        let mut dropped_irrelevant = 0usize;
        let mut control_drops = 0usize;
        for j in &judged {
            let served = matches!(
                classify_verdict(&j.label, j.confidence, act, review),
                super::filter::RowKind::Keep | super::filter::RowKind::Demote
            );
            if served {
                served_total += 1;
                if j.expected == Expected::Relevant {
                    served_relevant += 1;
                }
            } else if j.expected == Expected::Relevant {
                dropped_relevant += 1;
            } else {
                dropped_irrelevant += 1;
            }
            if !served && j.control.is_some() {
                control_drops += 1;
            }
        }
        let judged_relevant = judged
            .iter()
            .filter(|j| j.expected == Expected::Relevant)
            .count();
        candidates.push(SweepRow {
            act,
            review,
            judged: judged.len(),
            served_relevant,
            served_total,
            dropped_relevant,
            dropped_irrelevant,
            control_drops,
            precision: if served_total > 0 {
                Some(served_relevant as f32 / served_total as f32)
            } else {
                None
            },
            recall: if judged_relevant > 0 {
                Some(served_relevant as f32 / judged_relevant as f32)
            } else {
                None
            },
        });
    }

    let control_drops = candidates.iter().map(|c| c.control_drops).max().unwrap_or(0);
    let selected = candidates
        .iter()
        .find(|row| bars_hold(row, BASELINE_RECALL))
        .map(|row| ThresholdPair {
            act: row.act,
            review: row.review,
        });
    let bars_met = selected.is_some();
    let postmortem = if judged.is_empty() {
        "no live judgments: the backend produced zero verdicts, so no pair \
         can prove task value; thresholds stay shipped defaults and no \
         enforcement change ships"
            .to_string()
    } else if !bars_met {
        "no candidate pair held baseline recall with silent controls and \
         measured junk-drop lift; the pair is discarded and thresholds \
         stay shipped defaults"
            .to_string()
    } else {
        String::new()
    };

    CalibrationReport {
        version: 1,
        backend: backend_label.to_string(),
        model: model.to_string(),
        goldens: goldens.pairs.len(),
        relevant_total,
        irrelevant_total,
        controls_exact,
        controls_provenance,
        attempted,
        judged: judged.len(),
        control_drops,
        baseline_recall: BASELINE_RECALL,
        candidates,
        selected,
        bars_met,
        postmortem,
        latency_ms,
    }
}
