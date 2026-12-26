//! Promotion mechanics over the shared calibration registry.
//!
//! The registry file lives beside the index, never inside it. Entries are
//! assembled from codanna's own sweep bars plus a live canary probe; the
//! shared [`CalibrationRegistry`] owns storage, lookup, and the
//! fail-closed [`authorize`] triple-key. No serving path reads the file
//! until enforcement earns it.

use std::path::PathBuf;

use fluent_decision::decision::{
    CalibratedGate, CalibrationRegistry, CanaryCase, DecisionKind, DecisionOption,
    DecisionTransport, RegistryEntry, SystemOneBackend, ThresholdSet, anonymize_hook, canary_suite,
    verify_canary,
};

use super::calibration::{
    CHOICE_BATTERY_JSON, CalibrationReport, ChoiceCalibrationReport, GOLDENS_JSON,
};
use super::client::model_fingerprint;
use super::points::DecisionPoint;
use crate::config::{DecisionModelConfig, Settings};

/// Registry filename beside the index directory.
const REGISTRY_FILENAME: &str = "decision-registry.json";

/// Frozen per-model canary profiles. Models without a profile use the shared
/// suite expectations; a profile pins the calibrated model's measured baseline
/// so an alias weight swap still fails closed loudly.
const CANARY_PROFILE_JSON: &str = include_str!("canary_profile.json");

#[derive(serde::Deserialize)]
struct CanaryProfileFile {
    version: u32,
    profiles: Vec<CanaryProfile>,
}

#[derive(serde::Deserialize)]
struct CanaryProfile {
    model: String,
    tolerance: f64,
    cases: Vec<CanaryProfileCase>,
}

#[derive(serde::Deserialize)]
struct CanaryProfileCase {
    id: String,
    expected: Vec<CanaryProfileExpectation>,
}

#[derive(serde::Deserialize)]
struct CanaryProfileExpectation {
    label: String,
    mass: f64,
}

fn canary_cases_for_model(model: &str) -> Result<Vec<CanaryCase>, String> {
    let parsed: CanaryProfileFile =
        serde_json::from_str(CANARY_PROFILE_JSON).map_err(|error| error.to_string())?;
    if parsed.version != 1 {
        return Err(format!(
            "canary profile version {} unsupported",
            parsed.version
        ));
    }
    let Some(profile) = parsed.profiles.iter().find(|entry| entry.model == model) else {
        return Ok(canary_suite());
    };
    if !profile.tolerance.is_finite() || !(0.0..=1.0).contains(&profile.tolerance) {
        return Err(format!(
            "model {model:?} canary tolerance {} invalid",
            profile.tolerance
        ));
    }
    let mut suite = canary_suite();
    for case in &mut suite {
        let Some(pinned) = profile.cases.iter().find(|entry| entry.id == case.id) else {
            return Err(format!(
                "model {model:?} canary profile missing case {:?}",
                case.id
            ));
        };
        let mut expected = Vec::with_capacity(pinned.expected.len());
        for item in &pinned.expected {
            if !item.mass.is_finite() || !(0.0..=1.0).contains(&item.mass) {
                return Err(format!(
                    "model {model:?} case {:?} mass {} invalid",
                    case.id, item.mass
                ));
            }
            expected.push((item.label.clone(), item.mass));
        }
        if expected.is_empty() {
            return Err(format!(
                "model {model:?} case {:?} has no expected labels",
                case.id
            ));
        }
        case.expected = expected;
        case.tolerance = profile.tolerance;
    }
    let unknown: Vec<&str> = profile
        .cases
        .iter()
        .filter(|entry| !suite.iter().any(|case| case.id == entry.id))
        .map(|entry| entry.id.as_str())
        .collect();
    if !unknown.is_empty() {
        return Err(format!(
            "model {model:?} canary profile has unknown cases {unknown:?}"
        ));
    }
    Ok(suite)
}

/// Registry path: beside the index, never inside it.
#[must_use]
pub fn registry_path(settings: &Settings) -> PathBuf {
    let index_dir = match &settings.workspace_root {
        Some(root) => root.join(&settings.index_path),
        None => settings.index_path.clone(),
    };
    index_dir.parent().map_or_else(
        || PathBuf::from(REGISTRY_FILENAME),
        |dir| dir.join(REGISTRY_FILENAME),
    )
}

/// Stable hash of the frozen golden inputs; pins the calibrated dataset.
#[must_use]
pub fn goldens_hash() -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(GOLDENS_JSON.as_bytes()))
}

/// Stable hash of the frozen choice battery; pins the choice points.
#[must_use]
pub fn choice_battery_hash() -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(CHOICE_BATTERY_JSON.as_bytes()))
}

/// Dataset pin for one decision point: relevance goldens for scoring points,
/// the frozen choice battery for choice points.
#[must_use]
pub fn point_dataset_hash(point: DecisionPoint) -> String {
    match point {
        DecisionPoint::RecallRerank | DecisionPoint::SteerDisambiguate => choice_battery_hash(),
        DecisionPoint::RecallRelevance | DecisionPoint::TriageClass => goldens_hash(),
    }
}

/// Canary probe outcome; drift fails closed, never silent.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct CanaryOutcome {
    /// True only when every fixed case verified within tolerance.
    pub green: bool,
    /// One entry per failed case (or the probe fault itself).
    pub drifts: Vec<String>,
}

/// Judge the fixed canary suite through the native endpoint. A transport
/// fault, a decode fault, or a drifted distribution all fail closed.
#[must_use]
pub fn probe_canary(base_url: &str, model: &str, timeout_ms: u64) -> CanaryOutcome {
    let cases = match canary_cases_for_model(model) {
        Ok(cases) => cases,
        Err(detail) => {
            return CanaryOutcome {
                green: false,
                drifts: vec![format!("canary profile: {detail}")],
            };
        }
    };
    let transport = DecisionTransport::local_only()
        .with_allow_remote(true)
        .with_redact(anonymize_hook());
    let backend = SystemOneBackend::new(base_url.to_string(), transport);
    let timeout = std::time::Duration::from_millis(timeout_ms.max(1));
    let requests: Vec<fluent_decision::decision::DecideRequest> = cases
        .iter()
        .map(|case| fluent_decision::decision::DecideRequest {
            prompt: case.prompt.clone(),
            state: String::new(),
            question: String::new(),
            instructions: String::new(),
            redacted_policy: None,
            question_id: case.id.to_string(),
            options: case
                .options
                .iter()
                .map(|label| DecisionOption {
                    label: label.clone(),
                    description: label.clone(),
                })
                .collect(),
            kind: DecisionKind::Choice,
            version: 0,
            timeout,
            model: model.to_string(),
        })
        .collect();
    let outcomes = crate::semantic::remote::run_async(async move {
        use fluent_decision::decision::DecideBackend as _;
        backend.decide_batch(requests).await
    });
    let mut drifts = Vec::new();
    for (case, outcome) in cases.iter().zip(outcomes.iter()) {
        match outcome {
            Ok(decided) => {
                if let Err(drift) = verify_canary(decided, case) {
                    drifts.push(format!("{}: {}", drift.case_id, drift.detail));
                }
            }
            Err(error) => drifts.push(format!("{}: judge {error}", case.id)),
        }
    }
    // A short reply leaves cases unjudged: claim nothing for them.
    if outcomes.len() < cases.len() {
        drifts.push("canary short reply: unjudged cases".to_string());
    }
    CanaryOutcome {
        green: drifts.is_empty() && outcomes.len() == cases.len(),
        drifts,
    }
}

/// Assemble a registry entry from an earned report. Fails closed: unmet
/// bars or a red canary produce an error, never an entry.
pub fn promote_entry(
    report: &CalibrationReport,
    fingerprint: &str,
    canary: &CanaryOutcome,
    goldens_version: u32,
) -> Result<RegistryEntry, String> {
    if !report.bars_met {
        return Err(format!("no promotion: bars unmet ({})", report.postmortem));
    }
    if !canary.green {
        return Err(format!("no promotion: canary red ({:?})", canary.drifts));
    }
    let selected = report
        .selected
        .as_ref()
        .ok_or_else(|| "no promotion: bars met but no threshold pair selected".to_string())?;
    let row = report
        .candidates
        .iter()
        .find(|row| {
            (row.act - selected.act).abs() < f32::EPSILON
                && (row.review - selected.review).abs() < f32::EPSILON
        })
        .ok_or_else(|| "no promotion: selected pair has no sweep row".to_string())?;
    let thresholds = ThresholdSet {
        act: f64::from(selected.act),
        review: f64::from(selected.review),
    };
    thresholds
        .validate()
        .map_err(|detail| format!("no promotion: {detail}"))?;
    let served_irrelevant = row.served_total.saturating_sub(row.served_relevant);
    let fpr = if served_irrelevant + row.dropped_irrelevant == 0 {
        0.0
    } else {
        served_irrelevant as f64 / (served_irrelevant + row.dropped_irrelevant) as f64
    };
    let point = DecisionPoint::RecallRelevance;
    let stamp = format!("goldens-v{goldens_version}");
    Ok(RegistryEntry {
        point: point.id().to_string(),
        model_fingerprint: fingerprint.to_string(),
        question_version: point.version(),
        thresholds,
        gate: fluent_decision::decision::GateReport {
            threshold: f64::from(selected.act),
            precision: f64::from(row.precision.unwrap_or(0.0)),
            recall: f64::from(row.recall.unwrap_or(0.0)),
            fpr,
            support: row.judged,
            control_fires: row.control_drops,
            passed: true,
            date: stamp.clone(),
        },
        provenance: fluent_decision::decision::CorpusProvenance {
            source: "codanna frozen goldens".to_string(),
            labeller: "golden set".to_string(),
            date: stamp,
            dataset: goldens_hash(),
        },
        dataset: goldens_hash(),
    })
}

/// Assemble a choice-point registry entry from a passing choice report and
/// a green canary. Fails closed on unmet bars, a red canary, or a non-choice
/// point; returns the pinned entry over the frozen choice battery dataset.
pub fn promote_choice_entry(
    point: DecisionPoint,
    report: &ChoiceCalibrationReport,
    fingerprint: &str,
    canary: &CanaryOutcome,
) -> Result<RegistryEntry, String> {
    if !matches!(
        point,
        DecisionPoint::RecallRerank | DecisionPoint::SteerDisambiguate
    ) {
        return Err(format!(
            "no promotion: {} is not a choice point",
            point.id()
        ));
    }
    if !report.bars_met {
        return Err(format!("no promotion: bars unmet ({})", report.postmortem));
    }
    if !canary.green {
        return Err(format!("no promotion: canary red ({:?})", canary.drifts));
    }
    let selected = report
        .selected
        .as_ref()
        .ok_or_else(|| "no promotion: bars met but no threshold selected".to_string())?;
    let row = report
        .candidates
        .iter()
        .find(|row| (row.act - selected.act).abs() < f32::EPSILON)
        .ok_or_else(|| "no promotion: selected act has no sweep row".to_string())?;
    let thresholds = ThresholdSet {
        act: f64::from(selected.act),
        review: f64::from(selected.review),
    };
    thresholds
        .validate()
        .map_err(|detail| format!("no promotion: {detail}"))?;
    let judged = row.judged.max(1) as f64;
    let targets = row.target_cases.max(1) as f64;
    let precision = (row.top1 as f64 / targets).clamp(0.0, 1.0);
    let recall = if row.target_cases > 0 {
        (row.top1 as f64 / row.target_cases as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fpr = (row.harmful_floats as f64 / judged).clamp(0.0, 1.0);
    let dataset = choice_battery_hash();
    Ok(RegistryEntry {
        point: point.id().to_string(),
        model_fingerprint: fingerprint.to_string(),
        question_version: point.version(),
        thresholds,
        gate: fluent_decision::decision::GateReport {
            threshold: f64::from(selected.act),
            precision,
            recall,
            fpr,
            support: row.judged,
            control_fires: row.control_fires,
            passed: true,
            date: "choice-v1".to_string(),
        },
        provenance: fluent_decision::decision::CorpusProvenance {
            source: "codanna frozen choice battery".to_string(),
            labeller: "golden set".to_string(),
            date: "choice-v1".to_string(),
            dataset: dataset.clone(),
        },
        dataset,
    })
}

/// Load the registry beside the index, if one was ever promoted.
pub fn load_registry(settings: &Settings) -> Option<CalibrationRegistry> {
    CalibrationRegistry::load(&registry_path(settings)).ok()
}

/// Fingerprint helper for promotion call sites.
#[must_use]
pub fn fingerprint_for(model: &str) -> String {
    model_fingerprint(model)
}

/// Per-point enforcement authority: earned thresholds or shadow-only.
#[derive(Debug, Clone, PartialEq)]
pub enum AuthOutcome {
    /// Enforce with the earned pair; thresholds replace the config's.
    Authorized { act: f32, review: f32 },
    /// Measure only: the point stays shadow, never enforced.
    Shadow { reason: String },
}

/// Authorize one point against the promoted registry (pinned to the
/// frozen golden dataset). Missing registry, unknown triple, model
/// swap, prompt bump, or dataset rotation all fail closed to shadow.
#[must_use]
pub fn authorize_point(
    registry: Option<&CalibrationRegistry>,
    point: DecisionPoint,
    fingerprint: &str,
) -> AuthOutcome {
    authorize_versioned_point(registry, point, point.version(), fingerprint)
}

/// Per-point authority summary for serving stages: the registry-earned
/// thresholds plus the pinned gate that authorizes decisions for the point.
#[derive(Debug, Clone)]
pub struct PointAuthority {
    /// Authorized decision point.
    pub point: DecisionPoint,
    /// Earned act threshold.
    pub act: f32,
    /// Earned review threshold.
    pub review: f32,
    /// Pinned calibrated gate over the same registry snapshot.
    pub gate: CalibratedGate,
}

/// Build one point's calibrated gate when the registry holds a passing,
/// dataset-pinned entry for its exact triple. Anything else is shadow.
#[must_use]
pub fn authorize_gate(
    registry: Option<&CalibrationRegistry>,
    point: DecisionPoint,
    version: u64,
    fingerprint: &str,
) -> Option<PointAuthority> {
    let registry = registry?;
    let AuthOutcome::Authorized { act, review } =
        authorize_versioned_point(Some(registry), point, version, fingerprint)
    else {
        return None;
    };
    let gate = CalibratedGate::new(
        point.id().to_string(),
        fingerprint.to_string(),
        version,
        registry.clone(),
    )
    .with_dataset(point_dataset_hash(point));
    Some(PointAuthority {
        point,
        act,
        review,
        gate,
    })
}

/// Versioned authorization: the registry triple must match the exact
/// question/prompt version requested; an older version's entry fails
/// closed to shadow for a newer spec.
#[must_use]
pub fn authorize_versioned_point(
    registry: Option<&CalibrationRegistry>,
    point: DecisionPoint,
    version: u64,
    fingerprint: &str,
) -> AuthOutcome {
    use fluent_decision::decision::CalibrationStatus;
    let Some(registry) = registry else {
        return AuthOutcome::Shadow {
            reason: "no registry promoted".to_string(),
        };
    };
    let dataset = point_dataset_hash(point);
    match fluent_decision::decision::authorize_pinned(
        registry,
        point.id(),
        fingerprint,
        version,
        &dataset,
    ) {
        CalibrationStatus::Calibrated(thresholds) => AuthOutcome::Authorized {
            act: thresholds.act as f32,
            review: thresholds.review as f32,
        },
        CalibrationStatus::Advisory(_) => AuthOutcome::Shadow {
            reason: "advisory is not enforcement authority".to_string(),
        },
        CalibrationStatus::ShadowOnly { reason } => AuthOutcome::Shadow { reason },
    }
}

/// Effective gate config: authorized thresholds replace the config's and
/// the mode stands; anything else forces shadow (thresholds kept so
/// shadow tallies stay comparable). Disabled stays disabled. Backend
/// validity stays with the callers' pre-checks and the degraded-open
/// fault path — this decides authority, not reachability.
#[must_use]
pub fn effective_config(base: &DecisionModelConfig, auth: &AuthOutcome) -> DecisionModelConfig {
    match auth {
        AuthOutcome::Authorized { act, review } if base.enabled => DecisionModelConfig {
            threshold_act: *act,
            threshold_review: *review,
            ..base.clone()
        },
        _ => DecisionModelConfig {
            mode: "shadow".to_string(),
            ..base.clone()
        },
    }
}
