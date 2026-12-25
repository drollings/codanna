//! Candidate budgets and shared retrieval helpers: default parity,
//! explicit caps, edge hydration, doctrine merge, and test-ask terms.

mod common;

use std::sync::Arc;

use codanna::config::Settings;
use codanna::explain::evidence::{enrich_item_edges, merge_leg_doctrine};
use codanna::explain::retrieval::{
    CandidateBudgets, retrieve_candidates, retrieve_candidates_with_budgets,
};
use codanna::indexing::IndexFacade;
use codanna::query::{Freshness, Intent, query_asks_for_tests};

struct Fixture {
    _dir: tempfile::TempDir,
    settings: Arc<Settings>,
    facade: IndexFacade,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("alpha.rs"),
        "/// Alpha telemetry engine runs the alpha step.\npub fn alpha_engine() { alpha_step(); }\n/// Alpha telemetry step does the work.\npub fn alpha_step() {}\n/// Caller of the alpha engine.\npub fn caller_one() { alpha_engine(); }\n",
    )
    .expect("write alpha");
    std::fs::write(
        dir.path().join("README.md"),
        "# Alpha\n\nalpha telemetry notes\n",
    )
    .expect("write readme");
    let settings = Arc::new(Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    });
    let mut facade = IndexFacade::new(Arc::clone(&settings)).expect("facade");
    facade
        .index_file(dir.path().join("alpha.rs").to_str().expect("utf8"))
        .expect("index");
    Fixture {
        _dir: dir,
        settings,
        facade,
    }
}

#[test]
fn default_budgets_reproduce_the_plain_retrieval_bundle() {
    let fixture = fixture();
    let query = "how does alpha telemetry work";
    let plain = retrieve_candidates(
        &fixture.facade,
        &fixture.settings,
        Intent::Conceptual,
        query,
        8,
    );
    let budgeted = retrieve_candidates_with_budgets(
        &fixture.facade,
        &fixture.settings,
        Intent::Conceptual,
        query,
        8,
        CandidateBudgets::default(),
    );
    let row_ids = |rows: &Vec<(
        codanna::explain::evidence::EvidenceItem,
        codanna::query::Citation,
    )>| {
        rows.iter()
            .map(|(item, _)| item.symbol_id)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        row_ids(&plain.rows),
        row_ids(&budgeted.rows),
        "default budgets keep row identity/order"
    );
    assert_eq!(
        plain
            .docs
            .iter()
            .map(|doc| doc.citation())
            .collect::<Vec<_>>(),
        budgeted
            .docs
            .iter()
            .map(|doc| doc.citation())
            .collect::<Vec<_>>(),
        "default budgets keep doc candidates"
    );
    assert_eq!(
        plain
            .gaps
            .iter()
            .map(|gap| gap.kind.clone())
            .collect::<Vec<_>>(),
        budgeted
            .gaps
            .iter()
            .map(|gap| gap.kind.clone())
            .collect::<Vec<_>>(),
        "default budgets keep gap accounting"
    );
    assert_eq!(plain.graph_ids, budgeted.graph_ids);
    assert_eq!(plain.name_ids, budgeted.name_ids);
}

#[test]
fn explicit_budgets_cap_rows_and_disable_lanes() {
    let fixture = fixture();
    let query = "how does alpha telemetry work";

    let capped = retrieve_candidates_with_budgets(
        &fixture.facade,
        &fixture.settings,
        Intent::Conceptual,
        query,
        8,
        CandidateBudgets {
            max_rows: 1,
            ..CandidateBudgets::default()
        },
    );
    assert!(
        capped.rows.len() <= 1,
        "row cap holds: {}",
        capped.rows.len()
    );
    assert!(
        capped.gaps.iter().any(|gap| gap.kind == "recall-capped"),
        "cap holdback is named: {:?}",
        capped.gaps.iter().map(|g| &g.kind).collect::<Vec<_>>()
    );

    let probe = retrieve_candidates_with_budgets(
        &fixture.facade,
        &fixture.settings,
        Intent::Conceptual,
        query,
        8,
        CandidateBudgets::bounded_probe(2, 3),
    );
    assert!(probe.rows.len() <= 3, "probe row cap holds");
    assert!(probe.graph_ids.is_empty(), "probe disables graph fan-out");
    assert!(
        probe.name_ids.is_empty(),
        "probe disables the name supplement"
    );

    let no_docs = retrieve_candidates_with_budgets(
        &fixture.facade,
        &fixture.settings,
        Intent::Conceptual,
        query,
        8,
        CandidateBudgets {
            enable_docs: false,
            ..CandidateBudgets::default()
        },
    );
    assert!(no_docs.docs.is_empty(), "docs lane disabled by budget");

    let defaults = CandidateBudgets::default();
    assert_eq!(defaults.depth_for(1000), defaults.recall_depth);
    assert_eq!(CandidateBudgets::bounded_probe(0, 1).recall_depth, 1);
}

#[test]
fn per_item_edge_hydration_fills_only_missing_edges() {
    let fixture = fixture();
    let bundle = retrieve_candidates(
        &fixture.facade,
        &fixture.settings,
        Intent::Conceptual,
        "how does alpha telemetry work",
        8,
    );
    let engine = bundle
        .rows
        .iter()
        .find(|(item, _)| item.symbol == "alpha_engine")
        .expect("alpha_engine row");
    let mut item = engine.0.clone();
    item.callers.clear();
    item.callees.clear();
    enrich_item_edges(&fixture.facade, &mut item);
    assert!(
        item.callers.contains(&"caller_one".to_string()),
        "callers filled: {:?}",
        item.callers
    );
    assert!(
        item.callees.contains(&"alpha_step".to_string()),
        "callees filled: {:?}",
        item.callees
    );

    // Fully populated edges stand untouched, even when fabricated.
    let mut stamped = item.clone();
    stamped.callers = vec!["already_there".to_string()];
    stamped.callees = vec!["already_called".to_string()];
    enrich_item_edges(&fixture.facade, &mut stamped);
    assert_eq!(stamped.callers, vec!["already_there".to_string()]);
    assert_eq!(stamped.callees, vec!["already_called".to_string()]);

    // Partially populated: only the missing side fills.
    let mut partial = item.clone();
    partial.callers = vec!["already_there".to_string()];
    partial.callees.clear();
    enrich_item_edges(&fixture.facade, &mut partial);
    assert_eq!(partial.callers, vec!["already_there".to_string()]);
    assert!(partial.callees.contains(&"alpha_step".to_string()));

    // Unknown id: unchanged, no panic.
    let mut unknown = common::make_item(
        "src/x.rs",
        "ghost",
        0,
        1,
        "Function",
        "fn ghost()",
        "ghost",
        Freshness::Fresh,
        0,
        None,
        false,
    );
    enrich_item_edges(&fixture.facade, &mut unknown);
    assert!(unknown.callers.is_empty() && unknown.callees.is_empty());
}

#[test]
fn doctrine_merge_is_or_with_ordered_unique_reasons() {
    let mut rng = common::FixedSeedRng::new(1234);
    for _ in 0..64 {
        let pick = |rng: &mut common::FixedSeedRng| -> Vec<String> {
            (0..rng.below(4))
                .map(|i| format!("reason-{}-{}", rng.below(3), i))
                .collect()
        };
        let a_reasons = pick(&mut rng);
        let b_reasons = pick(&mut rng);
        let a_abs = rng.below(2) == 1;
        let b_abs = rng.below(2) == 1;
        let (abs, reasons) = merge_leg_doctrine(a_abs, &a_reasons, b_abs, &b_reasons);
        assert_eq!(abs, a_abs || b_abs);
        let mut expected: Vec<String> = Vec::new();
        for reason in a_reasons.iter().chain(&b_reasons) {
            if !expected.contains(reason) {
                expected.push(reason.clone());
            }
        }
        assert_eq!(reasons, expected, "first-seen order, duplicates removed");
        // Empty merge is an identity on either side.
        assert_eq!(
            merge_leg_doctrine(abs, &reasons, false, &[]),
            (abs, reasons.clone())
        );
        assert_eq!(
            merge_leg_doctrine(false, &[], abs, &reasons),
            (abs, reasons)
        );
    }
}

#[test]
fn test_ask_terms_match_exactly_the_shared_word_list() {
    for word in [
        "test",
        "tests",
        "fixture",
        "fixtures",
        "example",
        "examples",
        "benchmark",
        "benchmarks",
        "generated",
        "Test",
        "TESTS",
    ] {
        assert!(
            query_asks_for_tests(&[word.to_string()]),
            "{word} is an ask"
        );
    }
    for word in [
        "bound",
        "inbound",
        "testing",
        "testament",
        "protest",
        "examplesque",
        "",
    ] {
        assert!(
            !query_asks_for_tests(&[word.to_string()]),
            "{word:?} is not an ask"
        );
    }
    assert!(!query_asks_for_tests(&[]));
    let terms = vec!["alpha".to_string(), "tests".to_string()];
    assert!(query_asks_for_tests(&terms));
}
