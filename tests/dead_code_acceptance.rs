//! Dead-code acceptance battery: frozen fixtures plus per-category asserts.
//!
//! Fixtures live in `tests/dead_code_fixtures/`:
//! - `a/` is the evaluated lib crate (one planted case per severity bucket
//!   plus every control).
//! - `b/` is the dependent crate calling a strict subset of A (direct plus
//!   re-export path, with a same-name-different-module decoy that must not
//!   rescue).
//!
//! Red-first: this harness enumerates the corpus and asserts
//! per-category sets. It fails on missing implementation, not on harness
//! errors.

use codanna::dead_code::{CallerInfo, Severity, collect_report};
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

fn names_by_severity(
    facade: &IndexFacade,
    dependents: &[PathBuf],
) -> HashMap<Severity, HashSet<String>> {
    let report = collect_report(facade, dependents, None).expect("report");
    let mut out: HashMap<Severity, HashSet<String>> = HashMap::new();
    for candidate in &report.candidates {
        // Key on (name, file) so the crate-root `shared_api` (src/lib.rs)
        // and the `other::shared_api` decoy (src/other.rs) do not collapse,
        // even when the index carries no module path (old indexes).
        let key = format!("{} @ {}", candidate.symbol.name, candidate.symbol.file_path);
        out.entry(candidate.severity).or_default().insert(key);
    }
    out
}

fn contains_named(set: &HashSet<String>, name: &str) -> bool {
    set.iter().any(|key| key.starts_with(name))
}

fn contains_file(set: &HashSet<String>, name: &str, file_fragment: &str) -> bool {
    set.iter()
        .any(|key| key.starts_with(name) && key.contains(file_fragment))
}

#[test]
fn single_crate_taxonomy_partitions_planted_cases() {
    let (_dir, facade) = index_fixture("a");
    assert!(
        facade.symbol_count() > 5,
        "fixture A must index symbols, got {}",
        facade.symbol_count()
    );
    let by_severity = names_by_severity(&facade, &[]);

    let dead_private = by_severity
        .get(&Severity::DeadPrivate)
        .cloned()
        .unwrap_or_default();
    assert!(
        contains_named(&dead_private, "dead_private_helper"),
        "dead-private must contain the planted helper; got {dead_private:?}"
    );

    let unused_api = by_severity
        .get(&Severity::UnusedPublicApi)
        .cloned()
        .unwrap_or_default();
    assert!(
        contains_named(&unused_api, "unused_public_api"),
        "unused-public-api must contain the planted API; got {unused_api:?}"
    );

    let test_only = by_severity
        .get(&Severity::TestOnlyCalled)
        .cloned()
        .unwrap_or_default();
    assert!(
        contains_named(&test_only, "test_only_api"),
        "test-only must contain the tests/-only API; got {test_only:?}"
    );

    let unknown = by_severity
        .get(&Severity::DispatchedUnknown)
        .cloned()
        .unwrap_or_default();
    assert!(
        contains_named(&unknown, "dispatched_only"),
        "dispatched-unknown must contain the trait method; got {unknown:?}"
    );

    // Controls: entry points, test harnesses, macros, and live production
    // symbols must never appear as dead in any bucket.
    let all_dead: HashSet<String> = by_severity.values().flatten().cloned().collect();
    for control in [
        "production_helper",
        "production_caller",
        "main",
        "used_macro",
        "harness_check",
    ] {
        assert!(
            !contains_named(&all_dead, control),
            "control {control} must not appear as dead; got {all_dead:?}"
        );
    }
    // Methods live behind dispatch: the impl body must not be dead-private.
    let dead_names: HashSet<String> = dead_private.clone();
    assert!(
        !contains_named(&dead_names, "dispatched_only"),
        "dispatched method must not be dead-private; got {dead_names:?}"
    );
}

#[test]
fn cross_crate_join_rescues_exact_api_only() {
    let (_dir_a, facade_a) = index_fixture("a");
    let dep = fixture_root().join("b");
    let by_severity = names_by_severity(&facade_a, &[dep]);

    let all_dead: HashSet<String> = by_severity.values().flatten().cloned().collect();
    // B calls `fixture_a::shared_api` (crate root, src/lib.rs) and the
    // re-export path. The root must be rescued; the decoy (src/other.rs)
    // must stay dead (checked in the decoy test).
    assert!(
        !contains_file(&all_dead, "shared_api", "src/lib.rs"),
        "crate-root shared_api rescued by B must not be dead; got {all_dead:?}"
    );
    assert!(
        contains_file(&all_dead, "shared_api", "src/other.rs"),
        "decoy other::shared_api must stay dead; got {all_dead:?}"
    );

    let unused_api = by_severity
        .get(&Severity::UnusedPublicApi)
        .cloned()
        .unwrap_or_default();
    assert!(
        contains_named(&unused_api, "unused_public_api"),
        "unregistered dead API must stay dead with dependents; got {unused_api:?}"
    );
    let dead_private = by_severity
        .get(&Severity::DeadPrivate)
        .cloned()
        .unwrap_or_default();
    assert!(
        contains_named(&dead_private, "dead_private_helper"),
        "dead-private must stay dead with dependents; got {dead_private:?}"
    );
}

#[test]
fn unregistered_dependent_does_not_rescue() {
    let (_dir_a, facade_a) = index_fixture("a");
    // No dependents registered: the cross-crate API stays dead locally.
    let by_severity = names_by_severity(&facade_a, &[]);
    let all_dead: HashSet<String> = by_severity.values().flatten().cloned().collect();
    assert!(
        contains_named(&all_dead, "shared_api"),
        "without dependents, shared_api has no in-crate callers and stays dead; got {all_dead:?}"
    );
}

#[test]
fn caller_partition_marks_test_only_evidence() {
    let (_dir, facade) = index_fixture("a");
    let report = collect_report(&facade, &[], None).expect("report");
    let target = report
        .candidates
        .iter()
        .find(|c| {
            c.symbol.name.as_ref() == "test_only_api" && c.severity == Severity::TestOnlyCalled
        })
        .expect("test_only_api as test-only");
    assert!(
        !target.callers.is_empty(),
        "test-only candidate must carry caller evidence"
    );
    assert!(
        target.callers.iter().all(CallerInfo::is_test),
        "every caller of test_only_api must be test-attributed; got {:?}",
        target.callers
    );
    assert!(
        target.symbol.kind == SymbolKind::Function,
        "candidate must carry its kind for the taxonomy"
    );
}

#[test]
fn decoy_same_name_different_module_stays_dead() {
    use codanna::dead_code::collect_report_with_crate;
    let (_dir_a, facade_a) = index_fixture("a");
    let dep = fixture_root().join("b");
    let report = collect_report_with_crate(&facade_a, &[dep], None, None).expect("report");
    // B calls `fixture_a::shared_api` (crate root, src/lib.rs) and the
    // re-export path. The `other::shared_api` decoy (src/other.rs) must stay
    // dead while the root is rescued.
    let shared: Vec<_> = report
        .candidates
        .iter()
        .filter(|c| c.symbol.name.as_ref() == "shared_api")
        .collect();
    assert_eq!(
        shared.len(),
        1,
        "exactly the decoy must remain; got {:?}",
        shared
            .iter()
            .map(|c| c.symbol.file_path.to_string())
            .collect::<Vec<_>>()
    );
    assert!(
        shared[0]
            .symbol
            .file_path
            .to_string()
            .contains("src/other.rs"),
        "remaining shared_api must be the decoy; got {}",
        shared[0].symbol.file_path
    );
}

#[test]
fn missing_sidecar_dependent_yields_gap_not_failure() {
    let (_dir_a, facade_a) = index_fixture("a");
    let empty = tempfile::tempdir().expect("tempdir");
    let empty_root = empty.path().join("empty_dep");
    std::fs::create_dir_all(empty_root.join("src")).expect("mkdir");
    std::fs::write(
        empty_root.join("src").join("lib.rs"),
        "pub fn unrelated() {}\n",
    )
    .expect("write");
    std::fs::write(
        empty_root.join("Cargo.toml"),
        "[package]\nname = \"empty_dep\"\nversion = \"0.1.0\"\n",
    )
    .expect("write");
    let report =
        codanna::dead_code::collect_report(&facade_a, std::slice::from_ref(&empty_root), None)
            .expect("report");
    assert!(
        !report.gaps.is_empty(),
        "registered dependent with no recorded edges must yield a named gap"
    );
    assert!(
        report
            .gaps
            .iter()
            .any(|g| g.contains(&empty_root.to_string_lossy().to_string())),
        "gap must name the dependent; got {:?}",
        report.gaps
    );
}

#[test]
fn attribute_harvest_prefers_production_test_prefix() {
    // Production helper merely named `test_*` must NOT be test-attributed;
    // nested `#[cfg(test)]` modules must be caught via the index field.
    use codanna::types::SymbolCounter;
    use codanna::{FileId, parsing::RustParser};
    let code = "fn test_helper_prod() {}\n#[cfg(test)]\nmod outer {\n    #[cfg(test)]\n    mod inner {\n        fn nested_helper() {}\n    }\n}\n#[test]\nfn harness() {}\n";
    let mut parser = RustParser::new().expect("parser");
    let mut counter = SymbolCounter::new();
    let symbols = parser.parse(code, FileId::new(1).unwrap(), &mut counter);
    let prod = symbols
        .iter()
        .find(|s| s.name.as_ref() == "test_helper_prod")
        .expect("prod helper");
    assert_eq!(
        prod.is_test,
        Some(false),
        "production test_*-named helper must not be flagged"
    );
    let nested = symbols
        .iter()
        .find(|s| s.name.as_ref() == "nested_helper")
        .expect("nested helper");
    assert_eq!(
        nested.is_test,
        Some(true),
        "nested cfg(test) helper must be caught"
    );
    let harness = symbols
        .iter()
        .find(|s| s.name.as_ref() == "harness")
        .expect("harness");
    assert_eq!(harness.is_test, Some(true), "#[test] fn must be flagged");
}

#[test]
fn exit_code_matrix_mirrors_check() {
    use codanna::dead_code::{Candidate, Report, Severity, exit_code};
    use codanna::io::ExitCode;
    // Clean -> 0.
    let clean = Report {
        candidates: Vec::new(),
        excluded: 1,
        live: 2,
        gaps: Vec::new(),
    };
    assert_eq!(exit_code(&clean), ExitCode::Success);
    // Unknown-only -> 0 with gaps.
    let unknown_only = Report {
        candidates: vec![Candidate {
            symbol: test_symbol("dispatched_only"),
            severity: Severity::DispatchedUnknown,
            callers: Vec::new(),
            caller_count: 0,
            external_rescues: Vec::new(),
            gaps: vec!["dispatch".to_string()],
        }],
        excluded: 0,
        live: 0,
        gaps: Vec::new(),
    };
    assert_eq!(exit_code(&unknown_only), ExitCode::Success);
    // Dead-only -> nonzero.
    let dead_only = Report {
        candidates: vec![Candidate {
            symbol: test_symbol("dead_private_helper"),
            severity: Severity::DeadPrivate,
            callers: Vec::new(),
            caller_count: 0,
            external_rescues: Vec::new(),
            gaps: Vec::new(),
        }],
        excluded: 0,
        live: 0,
        gaps: Vec::new(),
    };
    assert_eq!(exit_code(&dead_only), ExitCode::GeneralError);
}

fn test_symbol(name: &str) -> codanna::Symbol {
    use codanna::{FileId, Range, Symbol, SymbolId, SymbolKind};
    Symbol::new(
        SymbolId::new(1).unwrap(),
        name,
        SymbolKind::Function,
        FileId::new(1).unwrap(),
        Range::new(0, 0, 0, 10),
    )
}

#[test]
fn golden_report_is_stable() {
    use codanna::dead_code::{render_json, render_text};
    let (_dir, facade) = index_fixture("a");
    let report = collect_report(&facade, &[], None).expect("report");
    // Deterministic order: severity, file, name.
    let mut last: Option<(u8, String, String)> = None;
    for candidate in &report.candidates {
        let key = (
            candidate.severity as u8,
            candidate.symbol.file_path.to_string(),
            candidate.symbol.name.to_string(),
        );
        if let Some(prev) = last {
            assert!(prev <= key, "candidates must be sorted; {prev:?} > {key:?}");
        }
        last = Some(key);
    }
    let text = render_text(&report);
    for needle in [
        "dead-private",
        "dead_private_helper",
        "unused-public-api",
        "unused_public_api",
        "test-only-called",
        "test_only_api",
        "dispatched-unknown",
    ] {
        assert!(
            text.contains(needle),
            "golden text must contain {needle}; got:\n{text}"
        );
    }
    let json = render_json(&report);
    let names: Vec<String> = json["candidates"]
        .as_array()
        .expect("candidates array")
        .iter()
        .map(|c| c["symbol"]["name"].as_str().unwrap_or("").to_string())
        .collect();
    for needle in [
        "dead_private_helper",
        "unused_public_api",
        "test_only_api",
        "dispatched_only",
    ] {
        assert!(
            names.iter().any(|n| n == needle),
            "golden json must contain {needle}; got {names:?}"
        );
    }
}
