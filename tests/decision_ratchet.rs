use codanna::query::{
    Intent, apply_budget, budget_for, classify, finalize_output, load_capabilities,
    load_capability_goldens, load_goldens, load_scorecard_baseline, should_serve_card,
    significant_terms, GAP_TRUNCATED,
};

fn sha_hex(body: &str) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(body.as_bytes()))
}

#[test]
fn decision_ratchet_scorecard_holds_frozen_baselines() {
    let baseline = load_scorecard_baseline().expect("baseline parses");
    // Replay detection: goldens changing without a reason-gated baseline
    // update fails here, not silently downstream.
    assert_eq!(
        sha_hex(codanna::query::GOLDENS_JSON),
        baseline.goldens_sha256,
        "goldens changed: record the reason in the roadmap, then update the baseline"
    );
    assert_eq!(
        sha_hex(codanna::query::CAPABILITY_GOLDENS_JSON),
        baseline.capability_goldens_sha256,
        "capability goldens changed: record the reason, then update the baseline"
    );
    let goldens = load_goldens().expect("goldens parse");
    let table = load_capabilities().expect("capabilities parse");
    let expect = |name: &str| match name {
        "exact" => Intent::Exact,
        "definition" => Intent::Definition,
        "caller_seeking" => Intent::CallerSeeking,
        "conceptual" => Intent::Conceptual,
        "orientation" => Intent::Orientation,
        _ => Intent::Unknown,
    };
    let mut intent_hit = 0usize;
    let mut card_fires = 0usize;
    for pair in &goldens.pairs {
        if classify(&pair.query).intent == expect(&pair.expected_intent) {
            intent_hit += 1;
        }
        if pair.control.is_some()
            && should_serve_card(&codanna::config::RecallConfig::default(), &pair.query)
        {
            card_fires += 1;
        }
    }
    let intent_accuracy = intent_hit as f32 / goldens.pairs.len().max(1) as f32;
    let (sym_goldens, query_goldens) = load_capability_goldens().expect("cap goldens");
    let sym_top1 = sym_goldens
        .iter()
        .filter(|g| {
            codanna::query::classify_symbol(&table, &g.name, &g.module, &g.doc)
                .first()
                .map(|(id, _)| id.as_str())
                == g.expected.first().map(String::as_str)
        })
        .count() as f32
        / sym_goldens.len().max(1) as f32;
    let judged_queries: Vec<_> = query_goldens.iter().filter(|g| !g.expected.is_empty()).collect();
    let query_top1 = judged_queries
        .iter()
        .filter(|g| {
            let terms = significant_terms(&g.query);
            codanna::query::capability_of_query(&table, &terms)
                .first()
                .map(|(id, _)| id.as_str())
                == g.expected.first().map(String::as_str)
        })
        .count() as f32
        / judged_queries.len().max(1) as f32;
    let tol = baseline.tolerance;
    assert!(
        intent_accuracy + tol >= baseline.metrics.intent_accuracy,
        "intent accuracy regressed: {intent_accuracy:.2}"
    );
    assert!(
        sym_top1 + tol >= baseline.metrics.capability_symbol_top1,
        "capability symbol top-1 regressed: {sym_top1:.2}"
    );
    assert!(
        query_top1 + tol >= baseline.metrics.capability_query_top1,
        "capability query top-1 regressed: {query_top1:.2}"
    );
    assert_eq!(card_fires, baseline.metrics.control_card_fires);
}

#[test]
fn decision_ratchet_recall_docs_cover_keys_and_contracts() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("settings.toml");
    codanna::config::Settings::default()
        .save(&path)
        .expect("save with comments");
    let text = std::fs::read_to_string(&path).expect("read back");
    for key in [
        "[recall]",
        "enabled",
        "mode",
        "intent",
        "ladder",
        "gate",
        "steer_threshold",
        "vector_margin",
        "max_candidates",
    ] {
        assert!(text.contains(key), "generated config documents {key}");
    }
    for contract in [
        "CI_RECALL__",
        "Fail-closed",
        "shadow",
        "enforce",
        "symbol_id:",
        "Degraded:",
        "Budgets:",
        "Cards:",
        "Calibration:",
        "14/14",
    ] {
        assert!(text.contains(contract), "generated config documents {contract}");
    }
}

#[test]
fn decision_ratchet_budgets_enforced_at_choke_point() {
    for intent in [
        Intent::Exact,
        Intent::Definition,
        Intent::CallerSeeking,
        Intent::Conceptual,
        Intent::Orientation,
        Intent::Unknown,
    ] {
        let cap = budget_for(intent);
        assert!(cap > 0, "every intent has a budget");
        if cap == usize::MAX {
            // Exact lookups serve whole rows; nothing to cap.
            let (same, gap) = apply_budget(&"y".repeat(10_000), intent);
            assert_eq!(same.chars().count(), 10_000);
            assert!(gap.is_none());
            continue;
        }
        let over = "y".repeat(cap.saturating_add(50));
        let (cut, gap) = apply_budget(&over, intent);
        assert_eq!(cut.chars().count(), cap);
        assert_eq!(gap.expect("overflow is labelled").kind, GAP_TRUNCATED);
        let (same, gap) = apply_budget("small", intent);
        assert_eq!(same, "small");
        assert!(gap.is_none());
    }
    // One cap function does the cutting; the budget never reimplements it.
    let over = "z".repeat(budget_for(Intent::Orientation) + 7);
    let (cut, _) = apply_budget(&over, Intent::Orientation);
    assert_eq!(
        cut,
        codanna::decision::truncate_excerpt(&over, budget_for(Intent::Orientation))
    );
    // Under-budget renders pass through byte-identical on every intent.
    let body = "Found 1 result(s) for 'helper':\n\n1. helper\n";
    for intent in [Intent::Orientation, Intent::Definition, Intent::Unknown] {
        let query = match intent {
            Intent::Orientation => "project layout overview",
            Intent::Definition => "what is helper",
            _ => "helper overhaul",
        };
        assert_eq!(finalize_output(body.to_string(), query), body);
    }
    // Overflow is labelled in place, never silently dropped.
    let big = "w".repeat(budget_for(Intent::Definition) + 3);
    let capped = finalize_output(big, "what is helper");
    assert!(capped.contains(GAP_TRUNCATED));
}
