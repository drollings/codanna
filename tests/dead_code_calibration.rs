//! Frozen calibration battery for the dead-code report.
//!
//! The corpus under `tests/dead_code_fixtures/` is the frozen adversarial
//! set: ambiguous names (same-name decoy in another module), nested
//! `#[cfg(test)]` modules, re-export chains, cross-crate same-name
//! collisions, and macro-adjacent definitions. This file replays that
//! battery with pre-registered numeric bars and fails the build on any
//! regression: change the expectations only with a stated reason, never
//! silently.
//!
//! Bars: 100% recall on the planted dead set with zero false-dead on the
//! must-never-fire controls, in both single-crate and dependent modes.
//! Heuristic posture: trait-dispatch indeterminacy never reports dead,
//! harness/test code is never a candidate, and the cross-crate sidecar
//! carries raw use-rows only (no verdicts, nothing cached for suppression).

use codanna::dead_code::{
    Severity, collect_report, collect_report_with_crate, exit_code, record_external_uses,
    sidecar_path_for_index,
};
use codanna::indexing::IndexFacade;
use codanna::{Settings, SymbolKind};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("dead_code_fixtures")
}

fn index_fixture(crate_dir: &str) -> (tempfile::TempDir, IndexFacade) {
    let dir = tempfile::tempdir().expect("tempdir");
    let settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: None,
        ..Default::default()
    };
    let mut facade = IndexFacade::new(Arc::new(settings)).expect("facade");
    let root = fixture_root().join(crate_dir);
    facade
        .index_directory(&root, false)
        .expect("index fixture crate");
    facade.add_indexed_path(&root);
    (dir, facade)
}

/// File-qualified candidate identity, independent of absolute temp roots.
fn candidate_key(symbol_name: &str, file_path: &str) -> String {
    let normalized = file_path.replace('\\', "/");
    let suffix = normalized
        .find("dead_code_fixtures/a/")
        .map(|i| &normalized[i + "dead_code_fixtures/a/".len()..])
        .unwrap_or(&normalized);
    format!("{symbol_name}@{suffix}")
}

fn keys_by_severity(
    facade: &IndexFacade,
    dependents: &[PathBuf],
) -> HashMap<Severity, Vec<String>> {
    let report = collect_report(facade, dependents, None).expect("report");
    let mut out: HashMap<Severity, Vec<String>> = HashMap::new();
    for candidate in &report.candidates {
        out.entry(candidate.severity)
            .or_default()
            .push(candidate_key(
                &candidate.symbol.name,
                &candidate.symbol.file_path,
            ));
    }
    for keys in out.values_mut() {
        keys.sort();
    }
    out
}

/// Planted dead, file-qualified: every item must be recalled with its
/// exact severity when no dependents are registered.
fn planted_dead_single_crate() -> HashMap<Severity, Vec<String>> {
    let mut out: HashMap<Severity, Vec<String>> = HashMap::new();
    out.entry(Severity::DeadPrivate)
        .or_default()
        .push("dead_private_helper@src/lib.rs".to_string());
    out
        .entry(Severity::UnusedPublicApi)
        .or_default()
        .extend(
            [
                "reexported_api@src/inner.rs",
                "shared_api@src/lib.rs",
                "shared_api@src/other.rs",
                "unused_public_api@src/lib.rs",
            ]
            .iter()
            .map(|s| s.to_string()),
        );
    out
        .entry(Severity::TestOnlyCalled)
        .or_default()
        .push("test_only_api@src/lib.rs".to_string());
    out
        .entry(Severity::DispatchedUnknown)
        .or_default()
        .extend(
            [
                "dispatched_only@src/lib.rs",
                "dispatched_only@src/lib.rs",
            ]
            .iter()
            .map(|s| s.to_string()),
        );
    for keys in out.values_mut() {
        keys.sort();
    }
    out
}

/// Symbols that must never appear as candidates in any mode.
fn never_dead_controls() -> HashSet<String> {
    [
        "production_helper",
        "production_caller",
        "main",
        "used_macro",
        "harness_check",
        "calls_test_only",
        "nested_helper",
        "nested_check",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

#[test]
fn calibration_bars_hold_on_frozen_corpus() {
    let (_dir, facade) = index_fixture("a");
    let got = keys_by_severity(&facade, &[]);
    let want = planted_dead_single_crate();

    let mut recalled = 0usize;
    let mut planted = 0usize;
    for (severity, names) in &want {
        let have = got.get(severity).cloned().unwrap_or_default();
        for name in names {
            planted += 1;
            assert!(
                have.contains(name),
                "recall miss: {name} not reported as {severity:?}; got {have:?}"
            );
            recalled += 1;
        }
    }
    let recall = recalled as f64 / planted.max(1) as f64;

    let all: HashSet<String> = got.values().flatten().cloned().collect();
    let controls = never_dead_controls();
    let false_dead: Vec<&String> = all
        .iter()
        .filter(|key| {
            let name = key.split('@').next().unwrap_or("");
            controls.contains(name)
        })
        .collect();

    assert!(
        (recall - 1.0).abs() < f64::EPSILON,
        "measured recall {recalled}/{planted} must be 1.0"
    );
    assert!(
        false_dead.is_empty(),
        "measured false-dead {} must be 0; got {false_dead:?}",
        false_dead.len()
    );
}

#[test]
fn calibration_bars_hold_with_dependent() {
    let (_dir, facade) = index_fixture("a");
    let dep = fixture_root().join("b");
    let got = keys_by_severity(&facade, &[dep]);

    // Exact rescue set: the crate-root API and the re-export path go live;
    // the decoy and everything else stay exactly where they were.
    let flat: HashSet<String> = got.values().flatten().cloned().collect();
    assert!(
        !flat.iter().any(|k| k == "shared_api@src/lib.rs"),
        "crate-root shared_api must be rescued; got {flat:?}"
    );
    assert!(
        !flat.contains("reexported_api@src/inner.rs"),
        "re-export path must be rescued; got {flat:?}"
    );
    for name in [
        "dead_private_helper@src/lib.rs",
        "unused_public_api@src/lib.rs",
        "shared_api@src/other.rs",
        "test_only_api@src/lib.rs",
    ] {
        assert!(
            flat.contains(name),
            "remaining dead {name} must stay reported; got {flat:?}"
        );
    }

    let controls = never_dead_controls();
    let false_dead: Vec<&String> = flat
        .iter()
        .filter(|key| {
            let name = key.split('@').next().unwrap_or("");
            controls.contains(name)
        })
        .collect();
    assert!(
        false_dead.is_empty(),
        "measured false-dead with dependent must be 0; got {false_dead:?}"
    );
}

#[test]
fn ratchet_replays_exact_candidate_sets() {
    // Any added, removed, or re-bucketed candidate fails here. Update the
    // frozen sets below only with a stated reason, never silently.
    let (_dir, facade) = index_fixture("a");
    let got = keys_by_severity(&facade, &[]);
    let want = planted_dead_single_crate();
    assert_eq!(
        got, want,
        "single-crate candidate sets drifted from the frozen battery"
    );

    let dep = fixture_root().join("b");
    let got_dep = keys_by_severity(&facade, &[dep]);
    let mut want_dep = want;
    want_dep
        .get_mut(&Severity::UnusedPublicApi)
        .unwrap()
        .retain(|k| k != "shared_api@src/lib.rs" && k != "reexported_api@src/inner.rs");
    assert_eq!(
        got_dep, want_dep,
        "dependent-mode candidate sets drifted from the frozen battery"
    );
}

#[test]
fn heuristic_posture_stays_conservative() {
    let (_dir, facade) = index_fixture("a");
    let report = collect_report(&facade, &[], None).expect("report");

    // Trait-dispatch indeterminacy never reports dead: every Method
    // candidate is dispatched-unknown, never dead-private or unused API.
    for candidate in &report.candidates {
        if candidate.symbol.kind == SymbolKind::Method {
            assert_eq!(
                candidate.severity,
                Severity::DispatchedUnknown,
                "method {} must stay indeterminate, never dead",
                candidate.symbol.name
            );
            assert!(
                !candidate.gaps.is_empty(),
                "indeterminate verdicts must carry a named gap"
            );
        }
    }

    // Harness and test-module code is never a candidate, even though the
    // nested helper carries no attribute of its own.
    let names: HashSet<String> = report
        .candidates
        .iter()
        .map(|c| c.symbol.name.to_string())
        .collect();
    for control in [
        "harness_check",
        "calls_test_only",
        "nested_helper",
        "nested_check",
        "main",
        "used_macro",
    ] {
        assert!(
            !names.contains(control),
            "test/harness control {control} must never be a candidate"
        );
    }

    // Test-only verdicts are never silent: every one carries callers and
    // every caller is test-attributed.
    for candidate in &report.candidates {
        if candidate.severity == Severity::TestOnlyCalled {
            assert!(
                !candidate.callers.is_empty(),
                "test-only {} must carry caller evidence",
                candidate.symbol.name
            );
            assert!(
                candidate.callers.iter().all(|c| c.is_test),
                "test-only callers must all read as test"
            );
        }
    }

    // Exit posture mirrors the sibling read-only surface: actionable dead
    // is nonzero, unknown-only is clean.
    assert_eq!(
        exit_code(&report),
        codanna::io::ExitCode::GeneralError,
        "planted actionable dead must exit nonzero"
    );
}

#[test]
fn sidecar_round_trip_carries_raw_evidence_only() {
    // Recording writes raw use-rows (identity only); judgments are never
    // cached, persisted, or spent to suppress findings.
    let index_dir = tempfile::tempdir().expect("tempdir");
    let b_root = fixture_root().join("b");
    record_external_uses(index_dir.path(), &b_root);
    let text = std::fs::read_to_string(sidecar_path_for_index(index_dir.path()))
        .expect("sidecar written");
    let rows: Vec<serde_json::Value> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("row parses"))
        .collect();
    assert!(
        rows.len() >= 2,
        "sidecar must record B's cross-crate uses; got {rows:?}"
    );
    for row in &rows {
        let obj = row.as_object().expect("row is an object");
        for key in ["target_crate", "target_path", "target_name"] {
            assert!(obj.contains_key(key), "row must carry {key}; got {row}");
        }
        for forbidden in [
            "severity",
            "candidate",
            "verdict",
            "judgment",
            "confidence",
            "score",
        ] {
            assert!(
                !obj.contains_key(forbidden),
                "sidecar must not persist {forbidden}; got {row}"
            );
        }
    }

    // And the recorded rows drive the join through the sidecar path
    // (no live-scan fallback gap for this dependent).
    let (_dir, facade) = index_fixture("a");
    let dep_sidecar_dir = tempfile::tempdir().expect("tempdir");
    let dep_root = dep_sidecar_dir.path().join("dep");
    std::fs::create_dir_all(&dep_root).expect("mkdir");
    std::fs::write(
        dep_root.join("external-uses.jsonl"),
        rows.iter()
            .filter(|r| r["target_crate"] == "fixture_a")
            .map(|r| serde_json::to_string(r).expect("row serializes"))
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .expect("write sidecar");
    let report = collect_report_with_crate(
        &facade,
        std::slice::from_ref(&dep_root),
        None,
        None,
    )
    .expect("report");
    let flat: HashSet<String> = report
        .candidates
        .iter()
        .map(|c| {
            candidate_key(
                &c.symbol.name,
                &c.symbol.file_path,
            )
        })
        .collect();
    assert!(
        !flat.contains("shared_api@src/lib.rs"),
        "sidecar rows must rescue through the recorded path; got {flat:?}"
    );
    assert!(
        report
            .gaps
            .iter()
            .all(|g| !g.contains(&dep_root.to_string_lossy().to_string())),
        "recorded dependent must not raise a missing-sidecar gap; got {:?}",
        report.gaps
    );
}
