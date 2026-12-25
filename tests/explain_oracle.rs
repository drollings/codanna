//! Independent oracle validation and scoring helpers.
//!
//! The fixture under `tests/fixtures/` is a frozen, tree-verified corpus of
//! authoring expectations; this test never derives expectations from a tool
//! run. It validates fixture integrity, independent row/claim expectations,
//! and the must-not-fire control catalogue.

use std::collections::HashSet;
use std::path::Path;

use regex::Regex;
use serde::Deserialize;

const ORACLE_JSON: &str = include_str!("fixtures/explain_oracle_v3.json");
const CONTROLS_JSON: &str = include_str!("fixtures/explain_controls.json");

#[derive(Debug, Deserialize)]
struct OracleFixture {
    version: String,
    #[allow(dead_code)]
    authoring_protocol: String,
    questions: Vec<OracleQuestion>,
}

#[derive(Debug, Deserialize)]
struct OracleQuestion {
    id: String,
    stratum: String,
    question: String,
    paraphrase: String,
    answerable: serde_json::Value,
    scored_on: String,
    expect: OracleExpect,
}

#[derive(Debug, Deserialize)]
struct OracleExpect {
    rows: Vec<OracleRow>,
    #[serde(default)]
    min_acceptable: usize,
    #[serde(default)]
    claims_all: Vec<String>,
    #[serde(default)]
    claims_any: Vec<String>,
    #[serde(default)]
    claims_none: Vec<String>,
    #[serde(default)]
    decisive_evidence: Option<String>,
    #[serde(default)]
    open_set: bool,
    derivation: String,
    authored_blind: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct OracleRow {
    file: String,
    #[serde(default)]
    symbol: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ControlFixture {
    version: u32,
    controls: Vec<ControlEntry>,
}

#[derive(Debug, Deserialize)]
struct ControlEntry {
    id: String,
    category: String,
    input: String,
    expected: String,
    must_not: String,
}

fn answerable_is_false(value: &serde_json::Value) -> bool {
    value.as_bool() == Some(false)
}

fn check_patterns(question: &str, patterns: &[String]) {
    for pattern in patterns {
        Regex::new(pattern)
            .unwrap_or_else(|error| panic!("{question}: invalid regex {pattern:?}: {error}"));
    }
}

#[test]
fn explain_oracle_fixture_is_tree_verified_and_balanced() {
    let fixture: OracleFixture = serde_json::from_str(ORACLE_JSON).expect("oracle parses");
    assert_eq!(fixture.version, "v3", "fixture version is explicit");
    assert!(!fixture.questions.is_empty(), "oracle cannot be empty");
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut ids = HashSet::new();
    let mut strata = HashSet::new();
    let mut rows_checked = 0usize;
    for question in &fixture.questions {
        assert!(ids.insert(question.id.clone()), "duplicate {}", question.id);
        assert!(!question.question.trim().is_empty(), "{}", question.id);
        assert!(!question.paraphrase.trim().is_empty(), "{}", question.id);
        assert_ne!(
            question.question.trim(),
            question.paraphrase.trim(),
            "{}",
            question.id
        );
        strata.insert(question.stratum.clone());
        assert!(
            matches!(
                question.scored_on.as_str(),
                "rows" | "claims" | "abstention"
            ),
            "{}",
            question.id
        );
        let expect = &question.expect;
        for patterns in [&expect.claims_all, &expect.claims_any, &expect.claims_none] {
            check_patterns(&question.id, patterns);
        }
        if let Some(pattern) = &expect.decisive_evidence {
            check_patterns(&question.id, std::slice::from_ref(pattern));
        }
        assert!(
            !expect.derivation.trim().is_empty(),
            "{} must name its tree derivation",
            question.id
        );
        assert!(
            expect.authored_blind.is_some(),
            "{} must declare blind authoring",
            question.id
        );
        assert!(
            expect.min_acceptable <= expect.rows.len(),
            "{}",
            question.id
        );
        if answerable_is_false(&question.answerable) {
            assert!(
                expect.rows.is_empty(),
                "{} unanswerable must not carry acceptable rows",
                question.id
            );
        }
        if question.scored_on == "rows" {
            assert!(
                !expect.rows.is_empty(),
                "{} row-scored needs acceptable rows",
                question.id
            );
        }
        if question.scored_on == "abstention" {
            assert!(
                answerable_is_false(&question.answerable),
                "{} abstention must be unanswerable",
                question.id
            );
        }
        for row in &expect.rows {
            let path = root.join(&row.file);
            assert!(
                path.is_file(),
                "{}: expected file missing: {}",
                question.id,
                row.file
            );
            if let Some(symbol) = &row.symbol {
                let text = std::fs::read_to_string(&path).expect("expected row readable");
                assert!(
                    text.contains(symbol),
                    "{}: symbol {symbol:?} not found in {}",
                    question.id,
                    row.file
                );
            }
            rows_checked += 1;
        }
        if expect.open_set {
            assert!(
                question.scored_on != "rows" || !expect.rows.is_empty(),
                "{}",
                question.id
            );
        }
    }
    for required in [
        "how-does-y-work",
        "where-does-x-live",
        "documentation-only",
        "unanswerable",
        "false-premise",
        "adversarial",
        "ambiguous-names",
    ] {
        assert!(strata.contains(required), "stratum {required} missing");
    }
    assert!(
        rows_checked >= 20,
        "oracle should carry independently verified row expectations"
    );
    let unanswerable = fixture
        .questions
        .iter()
        .filter(|q| answerable_is_false(&q.answerable))
        .count();
    assert!(unanswerable >= 2, "unanswerable controls stay represented");
}

#[test]
fn explain_controls_catalogue_covers_must_not_fire_shapes() {
    let fixture: ControlFixture = serde_json::from_str(CONTROLS_JSON).expect("controls parse");
    assert_eq!(fixture.version, 1);
    assert!(!fixture.controls.is_empty());
    let mut ids = HashSet::new();
    let mut categories = HashSet::new();
    for control in &fixture.controls {
        assert!(ids.insert(control.id.clone()), "duplicate {}", control.id);
        assert!(!control.input.trim().is_empty() || control.category == "empty-evidence");
        assert!(!control.expected.trim().is_empty(), "{}", control.id);
        assert!(!control.must_not.trim().is_empty(), "{}", control.id);
        categories.insert(control.category.clone());
    }
    for required in [
        "exact",
        "path",
        "document-path",
        "ambiguity",
        "card",
        "stale",
        "out-of-scope",
        "multilingual",
        "cjk",
        "unanswerable",
        "false-premise",
        "injection",
        "empty-evidence",
        "negative-substring",
    ] {
        assert!(
            categories.contains(required),
            "must-not-fire category missing: {required}"
        );
    }
}

#[test]
fn explain_oracle_scoring_keeps_identity_and_claims_independent() {
    let fixture: OracleFixture = serde_json::from_str(ORACLE_JSON).expect("oracle parses");
    let by_id = |id: &str| {
        fixture
            .questions
            .iter()
            .find(|question| question.id == id)
            .unwrap_or_else(|| panic!("question {id} missing"))
    };
    // File-only expectations match any symbol in the named file; symbol
    // expectations require that exact symbol.
    let file_only = by_id("ambig-walk");
    assert!(matches_expected_row(
        file_only,
        "src/indexing/walker.rs",
        Some("walk")
    ));
    assert!(matches_expected_row(
        file_only,
        "src/indexing/walker.rs",
        Some("any_symbol")
    ));
    let symbol_scoped = by_id("adv-mandarin-config");
    assert!(matches_expected_row(
        symbol_scoped,
        "src/config/mod.rs",
        Some("load")
    ));
    assert!(!matches_expected_row(
        symbol_scoped,
        "src/config/mod.rs",
        Some("other")
    ));
    assert!(!matches_expected_row(
        symbol_scoped,
        "src/query/eval.rs",
        Some("load")
    ));
    // Row claims stay separate from prose claims: a matching row does not
    // make an empty prose answer pass a claims question.
    let claims_only = by_id("doc-install");
    assert!(!claim_answer(claims_only, ""));
    assert!(claim_answer(
        claims_only,
        "Install with `brew install codanna` or `curl -fsSL https://install.codanna.sh | sh`."
    ));
    // Unanswerable rows never satisfy a claim check by accident.
    let unanswerable = by_id("unans-slack");
    assert!(!claim_answer(
        unanswerable,
        "Set a Slack webhook in settings."
    ));
}

fn matches_expected_row(question: &OracleQuestion, file: &str, symbol: Option<&str>) -> bool {
    question.expect.rows.iter().any(|expected| {
        expected.file == file
            && expected
                .symbol
                .as_deref()
                .is_none_or(|want| symbol == Some(want))
    })
}

fn claim_answer(question: &OracleQuestion, answer: &str) -> bool {
    let all = question
        .expect
        .claims_all
        .iter()
        .all(|pattern| Regex::new(pattern).expect("valid pattern").is_match(answer));
    let any = question.expect.claims_any.is_empty()
        || question
            .expect
            .claims_any
            .iter()
            .any(|pattern| Regex::new(pattern).expect("valid pattern").is_match(answer));
    let none = !question
        .expect
        .claims_none
        .iter()
        .any(|pattern| Regex::new(pattern).expect("valid pattern").is_match(answer));
    all && any && none
}

#[test]
fn degenerate_golden_artifacts_are_absent_and_unpinned() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for removed in [
        "src/decision/calibration_report_golden.json",
        "src/query/recall_report_golden.json",
        "src/query/eval_report_golden.json",
        "src/query/enforce_report_golden.json",
        "src/decision/point_baseline.json",
        "src/query/scorecard_baseline.json",
        "src/decision/choice_goldens.json",
    ] {
        assert!(
            !root.join(removed).exists(),
            "degenerate golden artifact remains: {removed}"
        );
    }
    let forbidden = [
        "decision_calibration_golden_report_diff",
        "decision_calibration_recall_golden_report_diff",
        "decision_eval_golden_report_diff",
        "decision_enforce_recall_golden_twin_diff",
        "decision_ratchet_point_planes_hold_frozen_battery",
        "decision_ratchet_scorecard_holds_frozen_baselines",
        "choice_goldens_live_agree_with_frozen_winners",
        "GoldenCorrect",
    ];
    let tests = root.join("tests");
    for entry in std::fs::read_dir(&tests).expect("tests dir") {
        let path = entry.expect("entry").path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("rs") {
            continue;
        }
        if path.file_name().and_then(|name| name.to_str()) == Some("explain_oracle.rs") {
            continue;
        }
        let body = std::fs::read_to_string(&path).expect("test file readable");
        for needle in forbidden {
            assert!(
                !body.contains(needle),
                "{} still contains degenerate test marker {needle}",
                path.display()
            );
        }
    }
}
