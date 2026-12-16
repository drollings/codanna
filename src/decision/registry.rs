//! Promotion mechanics over the shared calibration registry.
//!
//! The registry file lives beside the index, never inside it. Entries are
//! assembled from codanna's own sweep bars plus a live canary probe; the
//! shared [`CalibrationRegistry`] owns storage, lookup, and the
//! fail-closed [`authorize`] triple-key. No serving path reads the file
//! until enforcement earns it.

use std::path::PathBuf;

use fluent_decision::decision::{
    CalibrationRegistry, DecisionKind, DecisionOption, DecisionTransport, RegistryEntry,
    SystemOneBackend, ThresholdSet, anonymize_hook, canary_suite, verify_canary,
};

use super::calibration::{CalibrationReport, GOLDENS_JSON};
use super::client::model_fingerprint;
use super::points::DecisionPoint;
use crate::config::{DecisionModelConfig, Settings};

/// Registry filename beside the index directory.
const REGISTRY_FILENAME: &str = "decision-registry.json";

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
    let transport = DecisionTransport::local_only()
        .with_allow_remote(true)
        .with_redact(anonymize_hook());
    let backend = SystemOneBackend::new(base_url.to_string(), transport);
    let timeout = std::time::Duration::from_millis(timeout_ms.max(1));
    let requests: Vec<fluent_decision::decision::DecideRequest> = canary_suite()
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
    for (case, outcome) in canary_suite().iter().zip(outcomes.iter()) {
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
    if outcomes.len() < canary_suite().len() {
        drifts.push("canary short reply: unjudged cases".to_string());
    }
    CanaryOutcome {
        green: drifts.is_empty() && outcomes.len() == canary_suite().len(),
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
    match fluent_decision::decision::authorize_pinned(
        registry,
        point.id(),
        fingerprint,
        version,
        &goldens_hash(),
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
