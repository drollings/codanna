//! Frozen-golden scorecard for recall: precision/recall/FPR plus silence.
//!
//! Harness only: no serving caller, no persistence, timings excluded.

use serde::{Deserialize, Serialize};

/// Checked-in golden set; the only scorer input.
pub const GOLDENS_JSON: &str = include_str!("goldens.json");

/// Frozen scorecard ratchet; baselines move only with a recorded reason.
pub const SCORECARD_BASELINE_JSON: &str = include_str!("scorecard_baseline.json");

/// Ratchet metrics over the frozen suites.
#[derive(Debug, Clone, Deserialize)]
pub struct ScorecardMetrics {
    /// Fraction of frozen queries routed to their expected intent.
    pub intent_accuracy: f32,
    /// Frozen symbol top-1 accuracy for the capability table.
    pub capability_symbol_top1: f32,
    /// Frozen query top-1 accuracy for the capability table.
    pub capability_query_top1: f32,
    /// Control queries that reached the card plane; always zero.
    pub control_card_fires: usize,
}

/// Reason-gated scorecard baseline with replay detection.
#[derive(Debug, Clone, Deserialize)]
pub struct ScorecardBaseline {
    /// Baseline schema version.
    pub version: u32,
    /// Sub-MDE deltas stay diagnostic; the bar never moves silently.
    pub tolerance: f32,
    /// Expected hash of the frozen golden set.
    pub goldens_sha256: String,
    /// Expected hash of the frozen capability goldens.
    pub capability_goldens_sha256: String,
    /// Frozen metric values.
    pub metrics: ScorecardMetrics,
}

/// Load and validate the checked-in scorecard baseline.
pub fn load_scorecard_baseline() -> Result<ScorecardBaseline, String> {
    serde_json::from_str(SCORECARD_BASELINE_JSON)
        .map_err(|e| format!("scorecard baseline parse: {e}"))
}

/// Sub-0.05 deltas are diagnostic, never claims.
pub const MDE: f32 = 0.05;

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
    /// Authoritative excerpt for its query, never dropped at any pair.
    Provenance,
}

/// One frozen golden pair.
#[derive(Debug, Clone)]
pub struct GoldenPair {
    /// Stable id for the report.
    pub id: String,
    /// Natural-language query.
    pub query: String,
    /// Query class: definition, caller, conceptual, orientation, control.
    pub class: String,
    /// Expected routing target.
    pub expected_intent: String,
    /// Excerpts that answer it.
    pub relevant: Vec<String>,
    /// Plausible junk excerpts.
    pub irrelevant: Vec<String>,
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
    class: String,
    expected_intent: String,
    relevant: Vec<String>,
    irrelevant: Vec<String>,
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
        let control = match entry.control.as_deref() {
            None => None,
            Some("exact") => Some(Control::Exact),
            Some("provenance") => Some(Control::Provenance),
            Some(other) => return Err(format!("golden {} bad control: {other:?}", entry.id)),
        };
        if entry.query.trim().is_empty() {
            return Err(format!("golden {} has blank query", entry.id));
        }
        if control != Some(Control::Exact) && entry.relevant.is_empty() {
            return Err(format!("golden {} has no relevant excerpt", entry.id));
        }
        pairs.push(GoldenPair {
            id: entry.id,
            query: entry.query,
            class: entry.class,
            expected_intent: entry.expected_intent,
            relevant: entry.relevant,
            irrelevant: entry.irrelevant,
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

/// One scored excerpt: expected label plus whether it stayed served.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScoredCase {
    /// Relevant excerpts must stay served; irrelevant should lift out.
    pub expected: Expected,
    /// Controls must never fire.
    pub control: bool,
    /// True when the excerpt stayed in the served set.
    pub kept: bool,
}

/// Scorecard over scored cases; timings stay out of the stable view.
#[derive(Debug, Clone, Serialize)]
pub struct EvalReport {
    /// Harness version.
    pub version: u32,
    /// Cases scored.
    pub judged: usize,
    /// Relevant cases still served.
    pub served_relevant: usize,
    /// All cases still served.
    pub served_total: usize,
    /// Relevant cases withheld.
    pub dropped_relevant: usize,
    /// Plausible junk withheld.
    pub dropped_irrelevant: usize,
    /// Controls withheld at any pair.
    pub control_fires: usize,
    /// Relevant served over all served, if anything served.
    pub precision: Option<f32>,
    /// Relevant served over relevant judged.
    pub recall: Option<f32>,
    /// Irrelevant served over irrelevant judged (junk served).
    pub fpr: Option<f32>,
    /// Deterministic baseline the gate must match.
    pub baseline_recall: f32,
    /// Whether any pair earned enforcement.
    pub bars_met: bool,
    /// Why nothing was selected, when nothing was.
    pub postmortem: String,
    /// Wall-clock cost, excluded from golden compares.
    #[serde(skip)]
    pub latency_ms: u128,
}

impl EvalReport {
    /// Deterministic view for golden diffs; timings excluded by convention.
    #[must_use]
    pub fn stable_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_string())
    }
}

/// A delta counts only past the minimum detectable effect.
#[must_use]
pub fn significant(old: f32, new: f32) -> bool {
    (old - new).abs() >= MDE
}

/// Score cases into a report; pure and deterministic.
#[must_use]
pub fn eval_report(cases: &[ScoredCase]) -> EvalReport {
    let started = std::time::Instant::now();
    let mut served_relevant = 0usize;
    let mut served_total = 0usize;
    let mut dropped_relevant = 0usize;
    let mut dropped_irrelevant = 0usize;
    let mut control_fires = 0usize;
    let mut relevant_total = 0usize;
    let mut irrelevant_total = 0usize;
    for case in cases {
        match case.expected {
            Expected::Relevant => relevant_total += 1,
            Expected::Irrelevant => irrelevant_total += 1,
        }
        if case.kept {
            served_total += 1;
            if case.expected == Expected::Relevant {
                served_relevant += 1;
            }
        } else {
            match case.expected {
                Expected::Relevant => dropped_relevant += 1,
                Expected::Irrelevant => dropped_irrelevant += 1,
            }
            if case.control {
                control_fires += 1;
            }
        }
    }
    let latency_ms = started.elapsed().as_millis();
    EvalReport {
        version: 1,
        judged: cases.len(),
        served_relevant,
        served_total,
        dropped_relevant,
        dropped_irrelevant,
        control_fires,
        precision: if served_total > 0 {
            Some(served_relevant as f32 / served_total as f32)
        } else {
            None
        },
        recall: if relevant_total > 0 {
            Some(served_relevant as f32 / relevant_total as f32)
        } else {
            None
        },
        fpr: if irrelevant_total > 0 {
            Some((irrelevant_total - dropped_irrelevant) as f32 / irrelevant_total as f32)
        } else {
            None
        },
        baseline_recall: BASELINE_RECALL,
        bars_met: false,
        postmortem: "harness only: no filtering measured".to_string(),
        latency_ms,
    }
}

/// Pre-registered bar for one candidate: recall held, controls silent,
// junk lift measured.
#[must_use]
pub fn bars_hold(
    recall: Option<f32>,
    control_fires: usize,
    dropped_irrelevant: usize,
    baseline_recall: f32,
) -> bool {
    recall.unwrap_or(0.0) >= baseline_recall && control_fires == 0 && dropped_irrelevant > 0
}

/// Steering bars bracketing the shipped default on both sides.
pub const SWEEP_STEER: [f32; 3] = [0.6, 0.7, 0.8];

/// Gate margins bracketing the shipped default on both sides.
pub const SWEEP_MARGIN: [f32; 3] = [0.1, 0.2, 0.3];

/// One swept configuration: steering bar plus gate margin.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct SweepCandidate {
    /// Steering confidence bar.
    pub steer: f32,
    /// Relative vector margin.
    pub margin: f32,
}

/// One sweep row over frozen goldens with live rule outcomes.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct RecallSweepRow {
    /// Steering bar under test.
    pub steer: f32,
    /// Gate margin under test.
    pub margin: f32,
    /// Golden excerpts judged.
    pub judged: usize,
    /// Relevant excerpts still served.
    pub served_relevant: usize,
    /// All excerpts still served.
    pub served_total: usize,
    /// Relevant excerpts withheld (abstained counts as withheld).
    pub dropped_relevant: usize,
    /// Plausible junk withheld.
    pub dropped_irrelevant: usize,
    /// Controls withheld at this pair.
    pub control_drops: usize,
    /// Goldens steered exactly at this bar.
    pub steered_exact: usize,
    /// Goldens steered anywhere at this bar.
    pub steered_total: usize,
    /// Queries where the strict gate abstained.
    pub abstained_queries: usize,
    /// Relevant served over all served, if anything served.
    pub precision: Option<f32>,
    /// Relevant served over relevant judged.
    pub recall: Option<f32>,
    /// Irrelevant served over irrelevant judged (junk served).
    pub fpr: Option<f32>,
}

/// Calibration report for recall; timings stay out of the stable view.
#[derive(Debug, Clone, Serialize)]
pub struct RecallReport {
    /// Harness version.
    pub version: u32,
    /// Backend label for the judged evidence (`lexical`: no vectors scored).
    pub backend: String,
    /// Golden pairs in file.
    pub goldens: usize,
    /// Relevant excerpts in file.
    pub relevant_total: usize,
    /// Irrelevant excerpts in file.
    pub irrelevant_total: usize,
    /// Exact-id controls in file.
    pub controls_exact: usize,
    /// Provenance controls in file.
    pub controls_provenance: usize,
    /// Golden excerpts offered.
    pub attempted: usize,
    /// Golden excerpts judged.
    pub judged: usize,
    /// Worst control drops across the sweep.
    pub control_drops: usize,
    /// Deterministic baseline the gate must match.
    pub baseline_recall: f32,
    /// One row per candidate pair.
    pub candidates: Vec<RecallSweepRow>,
    /// At most one pair, only when bars hold.
    pub selected: Option<SweepCandidate>,
    /// Whether any pair earned enforcement.
    pub bars_met: bool,
    /// Why nothing was selected, when nothing was.
    pub postmortem: String,
    /// Wall-clock cost, excluded from golden compares.
    #[serde(skip)]
    pub latency_ms: u128,
}

impl RecallReport {
    /// Deterministic view for golden diffs; timings excluded by convention.
    #[must_use]
    pub fn stable_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_string())
    }
}

/// Sweep grid in fixed order: steer-major, margin-minor.
#[must_use]
pub fn sweep_candidates() -> Vec<(f32, f32)> {
    let mut out = Vec::with_capacity(9);
    for steer in SWEEP_STEER {
        for margin in SWEEP_MARGIN {
            out.push((steer, margin));
        }
    }
    out
}

fn expected_intent_of(name: &str) -> super::intent::Intent {
    match name {
        "exact" => super::intent::Intent::Exact,
        "definition" => super::intent::Intent::Definition,
        "caller_seeking" => super::intent::Intent::CallerSeeking,
        "conceptual" => super::intent::Intent::Conceptual,
        "orientation" => super::intent::Intent::Orientation,
        _ => super::intent::Intent::Unknown,
    }
}

/// Judge the frozen goldens once per backend shape and sweep the rule.
///
/// Exact-id controls bypass judging structurally; everything else runs the
/// real intent rule and the real grounding rule with lexical evidence only.
pub fn run_recall_sweep(goldens: &GoldenSet) -> RecallReport {
    use super::gate::{GatePolicy, GroundedHit, apply_gate};
    use super::intent::classify;
    use super::vocabulary::significant_terms;

    let started = std::time::Instant::now();
    let mut relevant_total = 0usize;
    let mut irrelevant_total = 0usize;
    let mut controls_exact = 0usize;
    let mut controls_provenance = 0usize;
    let mut attempted = 0usize;
    for pair in &goldens.pairs {
        if pair.control == Some(Control::Exact) {
            controls_exact += 1;
            continue;
        }
        if pair.control == Some(Control::Provenance) {
            controls_provenance += 1;
        }
        relevant_total += pair.relevant.len();
        irrelevant_total += pair.irrelevant.len();
        attempted += pair.relevant.len() + pair.irrelevant.len();
    }

    let mut candidates = Vec::new();
    for (steer, margin) in sweep_candidates() {
        let mut served_relevant = 0usize;
        let mut served_total = 0usize;
        let mut dropped_relevant = 0usize;
        let mut dropped_irrelevant = 0usize;
        let mut control_drops = 0usize;
        let mut steered_exact = 0usize;
        let mut steered_total = 0usize;
        let mut abstained_queries = 0usize;
        let mut judged = 0usize;
        let mut judged_relevant = 0usize;
        let mut judged_irrelevant = 0usize;
        for pair in &goldens.pairs {
            if pair.control == Some(Control::Exact) {
                continue;
            }
            let verdict = classify(&pair.query);
            let steered = verdict.confidence >= steer;
            if steered {
                steered_total += 1;
                if verdict.intent == expected_intent_of(&pair.expected_intent) {
                    steered_exact += 1;
                }
            }
            let terms = significant_terms(&pair.query);
            let mut hits: Vec<GroundedHit> = Vec::new();
            let mut relevance: Vec<Expected> = Vec::new();
            let mut controls: Vec<bool> = Vec::new();
            for excerpt in pair.relevant.iter().chain(pair.irrelevant.iter()) {
                let first_line = excerpt.lines().next().unwrap_or("").trim();
                let name: String = first_line.chars().take(80).collect();
                hits.push(GroundedHit {
                    id: format!("{}:{}", pair.id, hits.len()),
                    name,
                    content: excerpt.clone(),
                    doc: String::new(),
                    vector_score: None,
                    edge_names: Vec::new(),
                });
            }
            for _ in &pair.relevant {
                relevance.push(Expected::Relevant);
                controls.push(pair.control.is_some());
            }
            for _ in &pair.irrelevant {
                relevance.push(Expected::Irrelevant);
                controls.push(false);
            }
            let decision = apply_gate(
                &hits,
                &terms,
                margin,
                &GatePolicy {
                    fail_open: false,
                    strict: true,
                },
                &[super::recall::Rung::Precise],
            );
            for (pos, expected) in relevance.iter().enumerate() {
                judged += 1;
                match expected {
                    Expected::Relevant => judged_relevant += 1,
                    Expected::Irrelevant => judged_irrelevant += 1,
                }
                if decision.kept.contains(&pos) {
                    served_total += 1;
                    if *expected == Expected::Relevant {
                        served_relevant += 1;
                    }
                } else {
                    match expected {
                        Expected::Relevant => dropped_relevant += 1,
                        Expected::Irrelevant => dropped_irrelevant += 1,
                    }
                    if controls[pos] {
                        control_drops += 1;
                    }
                }
            }
            if decision.would_abstain {
                abstained_queries += 1;
            }
        }
        candidates.push(RecallSweepRow {
            steer,
            margin,
            judged,
            served_relevant,
            served_total,
            dropped_relevant,
            dropped_irrelevant,
            control_drops,
            steered_exact,
            steered_total,
            abstained_queries,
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
            fpr: if judged_irrelevant > 0 {
                Some(
                    (judged_irrelevant - dropped_irrelevant) as f32
                        / judged_irrelevant as f32,
                )
            } else {
                None
            },
        });
    }
    let latency_ms = started.elapsed().as_millis();

    let control_drops = candidates.iter().map(|c| c.control_drops).max().unwrap_or(0);
    let selected = candidates
        .iter()
        .find(|row| {
            bars_hold(
                row.recall,
                row.control_drops,
                row.dropped_irrelevant,
                BASELINE_RECALL,
            )
        })
        .map(|row| SweepCandidate {
            steer: row.steer,
            margin: row.margin,
        });
    let bars_met = selected.is_some();
    let postmortem = if bars_met {
        String::new()
    } else {
        "no candidate pair held baseline recall with silent controls and \
         measured junk-drop lift; the pair is discarded and thresholds \
         stay shipped defaults"
            .to_string()
    };

    RecallReport {
        version: 1,
        backend: "lexical".to_string(),
        goldens: goldens.pairs.len(),
        relevant_total,
        irrelevant_total,
        controls_exact,
        controls_provenance,
        attempted,
        judged: candidates.first().map_or(0, |c| c.judged),
        control_drops,
        baseline_recall: BASELINE_RECALL,
        candidates,
        selected,
        bars_met,
        postmortem,
        latency_ms,
    }
}
