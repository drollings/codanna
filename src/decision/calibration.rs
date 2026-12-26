//! Frozen-golden calibration harness with per-backend bars.
//!
//! Judges once per backend, sweeps the shared rule, selects at most
//! one pair; without live judgments nothing is selected or persisted.

use serde::{Deserialize, Serialize};

use super::client::DecideBackend;
use super::filter::classify_verdict;
use super::points::DecisionPoint;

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
        let point = DecisionPoint::RecallRelevance;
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
    // One packed row per state: verdicts stay ordered, and judging
    // never repeats a state the endpoint may have cached.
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
        let refs: Vec<(&str, &[String])> = owned
            .iter()
            .map(|(q, e)| (q.as_str(), e.as_slice()))
            .collect();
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

    let control_drops = candidates
        .iter()
        .map(|c| c.control_drops)
        .max()
        .unwrap_or(0);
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

/// Frozen choice battery; the only scorer input for `recall.rerank`.
pub const CHOICE_BATTERY_JSON: &str = include_str!("choice_battery.json");

/// Confidence brackets swept for the choice point.
pub const CHOICE_ACTS: [f32; 7] = [0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9];

/// One frozen best-of-N choice pool.
#[derive(Debug, Clone)]
pub struct ChoiceGoldenCase {
    /// Stable case id.
    pub id: String,
    /// Question/state sent to the choice point.
    pub query: String,
    /// Candidate excerpts in served order.
    pub excerpts: Vec<String>,
    /// Acceptable winner indices.
    pub acceptable: Vec<usize>,
    /// Must-not-fire control (baseline first row is acceptable).
    pub control: bool,
}

/// Frozen choice battery.
#[derive(Debug, Clone)]
pub struct ChoiceGoldenSet {
    /// Schema version.
    pub version: u32,
    /// Cases in file order.
    pub cases: Vec<ChoiceGoldenCase>,
}

#[derive(Deserialize)]
struct ChoiceBatteryFile {
    version: u32,
    cases: Vec<ChoiceBatteryEntry>,
}

#[derive(Deserialize)]
struct ChoiceBatteryEntry {
    id: String,
    query: String,
    excerpts: Vec<String>,
    acceptable: Vec<usize>,
    #[serde(default)]
    control: bool,
}

/// Load and validate the frozen choice battery.
pub fn load_choice_goldens() -> Result<ChoiceGoldenSet, String> {
    let file: ChoiceBatteryFile = serde_json::from_str(CHOICE_BATTERY_JSON)
        .map_err(|e| format!("choice battery parse: {e}"))?;
    if file.version != 1 {
        return Err(format!(
            "choice battery version {} unsupported",
            file.version
        ));
    }
    if file.cases.is_empty() {
        return Err("choice battery is empty".to_string());
    }
    let mut seen = std::collections::HashSet::new();
    let mut cases = Vec::with_capacity(file.cases.len());
    for entry in file.cases {
        if entry.id.trim().is_empty() || !seen.insert(entry.id.clone()) {
            return Err(format!("choice battery bad or duplicate id {:?}", entry.id));
        }
        if entry.query.trim().is_empty() || entry.excerpts.len() < 2 {
            return Err(format!(
                "choice case {} needs query and at least two excerpts",
                entry.id
            ));
        }
        if entry.acceptable.is_empty()
            || entry.acceptable.iter().any(|i| *i >= entry.excerpts.len())
        {
            return Err(format!(
                "choice case {} has invalid acceptable indices",
                entry.id
            ));
        }
        cases.push(ChoiceGoldenCase {
            id: entry.id,
            query: entry.query,
            excerpts: entry.excerpts,
            acceptable: entry.acceptable,
            control: entry.control,
        });
    }
    Ok(ChoiceGoldenSet {
        version: file.version,
        cases,
    })
}

/// Threshold pair selected for the choice point.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ChoiceThreshold {
    /// Float when the selected winner's confidence reaches this bar.
    pub act: f32,
    /// Review bar (ordered below `act`; choice floats only on `act`).
    pub review: f32,
}

/// One swept act bar over fixed observed winner verdicts.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ChoiceSweepRow {
    /// Candidate act bar.
    pub act: f32,
    /// Cases with an observed winner.
    pub judged: usize,
    /// Total target cases.
    pub target_cases: usize,
    /// Target top-1 hits before any float.
    pub baseline_top1: usize,
    /// Target top-1 hits with floats allowed at this bar.
    pub top1: usize,
    /// Correct non-first winners floated.
    pub helpful_floats: usize,
    /// Baseline-acceptable winners displaced by a float.
    pub harmful_floats: usize,
    /// Must-not-fire control cases.
    pub control_cases: usize,
    /// Controls displaced from their acceptable baseline top-1.
    pub control_fires: usize,
}

/// Choice calibration report; timings stay out of the stable view.
#[derive(Debug, Clone, Serialize)]
pub struct ChoiceCalibrationReport {
    /// Harness version.
    pub version: u32,
    /// Backend label.
    pub backend: String,
    /// Judge model name.
    pub model: String,
    /// Cases in frozen battery.
    pub cases: usize,
    /// Observed winner verdicts.
    pub judged: usize,
    /// Controls in frozen battery.
    pub controls: usize,
    /// Target baseline top-1 hits.
    pub baseline_top1: usize,
    /// One row per swept act.
    pub candidates: Vec<ChoiceSweepRow>,
    /// Selected thresholds when bars hold.
    pub selected: Option<ChoiceThreshold>,
    /// Whether a candidate pair earned the point.
    pub bars_met: bool,
    /// Why nothing was selected, when nothing was.
    pub postmortem: String,
    /// Wall-clock judging cost, excluded from golden compares.
    #[serde(skip)]
    pub latency_ms: u128,
}

impl ChoiceCalibrationReport {
    /// Deterministic view for golden diffs; timings excluded by convention.
    #[must_use]
    pub fn stable_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_string())
    }
}

/// Sweep observed choice verdicts `(winner_position, confidence)` over the
/// frozen battery. Pure: no model calls, deterministic ordering.
#[must_use]
pub fn sweep_choice_report(
    goldens: &ChoiceGoldenSet,
    observed: &[Option<(usize, f32)>],
    backend_label: &str,
    model: &str,
) -> ChoiceCalibrationReport {
    let mut candidates = Vec::with_capacity(CHOICE_ACTS.len());
    for act in CHOICE_ACTS {
        let mut target_cases = 0usize;
        let mut baseline_top1 = 0usize;
        let mut top1 = 0usize;
        let mut helpful_floats = 0usize;
        let mut harmful_floats = 0usize;
        let mut control_cases = 0usize;
        let mut control_fires = 0usize;
        let mut judged = 0usize;
        for (case, observation) in goldens.cases.iter().zip(observed.iter()) {
            let Some((position, confidence)) = observation else {
                continue;
            };
            if !confidence.is_finite() {
                continue;
            }
            judged += 1;
            let baseline_ok = case.acceptable.contains(&0);
            let applied = *position != 0 && *confidence >= act;
            let landed_ok = if applied {
                case.acceptable.contains(position)
            } else {
                baseline_ok
            };
            if case.control {
                control_cases += 1;
                if applied && baseline_ok && !landed_ok {
                    control_fires += 1;
                }
            } else {
                target_cases += 1;
                if baseline_ok {
                    baseline_top1 += 1;
                }
                if landed_ok {
                    top1 += 1;
                }
            }
            if applied && !baseline_ok && landed_ok {
                helpful_floats += 1;
            }
            if applied && baseline_ok && !landed_ok {
                harmful_floats += 1;
            }
        }
        candidates.push(ChoiceSweepRow {
            act,
            judged,
            target_cases,
            baseline_top1,
            top1,
            helpful_floats,
            harmful_floats,
            control_cases,
            control_fires,
        });
    }
    let selected = candidates
        .iter()
        .find(|row| {
            row.judged == goldens.cases.len()
                && row.harmful_floats == 0
                && row.control_fires == 0
                && row.helpful_floats > 0
                && row.top1 >= row.baseline_top1 + row.helpful_floats
        })
        .map(|row| ChoiceThreshold {
            act: row.act,
            review: row.act * 0.5,
        });
    let judged = observed.iter().filter(|o| o.is_some()).count();
    let baseline_top1 = goldens
        .cases
        .iter()
        .filter(|case| !case.control && case.acceptable.contains(&0))
        .count();
    let controls = goldens.cases.iter().filter(|case| case.control).count();
    let bars_met = selected.is_some();
    let postmortem = if judged == 0 {
        "no choice verdicts observed; thresholds stay unearned".to_string()
    } else if !bars_met {
        "no act bar held zero harmful/control fires with net-positive target floats; thresholds stay unearned".to_string()
    } else {
        String::new()
    };
    ChoiceCalibrationReport {
        version: 1,
        backend: backend_label.to_string(),
        model: model.to_string(),
        cases: goldens.cases.len(),
        judged,
        controls,
        baseline_top1,
        candidates,
        selected,
        bars_met,
        postmortem,
        latency_ms: 0,
    }
}

/// Run the choice calibration report against a live backend.
#[must_use]
pub fn run_choice_report(
    goldens: &ChoiceGoldenSet,
    backend: &super::endpoints::JudgeBackend,
    settings: &crate::config::Settings,
    backend_label: &str,
    model: &str,
) -> ChoiceCalibrationReport {
    let started = std::time::Instant::now();
    let observed: Vec<Option<(usize, f32)>> = goldens
        .cases
        .iter()
        .map(|case| {
            super::endpoints::judge_choice_best_verdict(
                backend,
                settings,
                &case.query,
                &case.excerpts,
            )
            .map(|(position, verdict)| (position, verdict.confidence))
        })
        .collect();
    let mut report = sweep_choice_report(goldens, &observed, backend_label, model);
    report.latency_ms = started.elapsed().as_millis();
    report
}
