use codanna::query::{
    GAP_TRUNCATED, Intent, apply_budget, budget_for, classify, finalize_output, load_capabilities,
    load_capability_goldens, load_goldens, load_scorecard_baseline, should_serve_card,
    significant_terms,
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
    let judged_queries: Vec<_> = query_goldens
        .iter()
        .filter(|g| !g.expected.is_empty())
        .collect();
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
        assert!(
            text.contains(contract),
            "generated config documents {contract}"
        );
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

const POINT_BASELINE_JSON: &str = include_str!("../src/decision/point_baseline.json");

fn point_sha_hex(body: &str) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(body.as_bytes()))
}

/// Scripted judge answering every golden excerpt correctly and confidently.
struct GoldenCorrect {
    map: std::collections::HashMap<String, (String, f32)>,
}

impl GoldenCorrect {
    fn scripted() -> Self {
        use codanna::decision::load_goldens;
        let goldens = load_goldens().expect("goldens parse");
        let mut map = std::collections::HashMap::new();
        for pair in &goldens.pairs {
            let (label, confidence) = match pair.expected {
                codanna::decision::Expected::Relevant => ("relevant", 0.93),
                codanna::decision::Expected::Irrelevant => ("irrelevant", 0.91),
            };
            map.insert(pair.excerpt.clone(), (label.to_string(), confidence));
        }
        Self { map }
    }
}

impl codanna::decision::DecideBackend for GoldenCorrect {
    fn judge(
        &self,
        _state: &str,
        excerpts: &[String],
    ) -> Result<codanna::decision::JudgeOutput, codanna::decision::DecisionFault> {
        use codanna::decision::{AuditRecord, ScoreVerdict, model_fingerprint};
        Ok(codanna::decision::JudgeOutput {
            verdicts: excerpts
                .iter()
                .map(|e| {
                    let (label, confidence) = self.map.get(e).cloned().unwrap();
                    ScoreVerdict {
                        label: label.clone(),
                        confidence,
                        distribution: vec![(label, confidence)],
                    }
                })
                .collect(),
            audit: AuditRecord {
                call_id: 1,
                model: "decision".to_string(),
                host: "stub".to_string(),
                request_bytes: 0,
                response_bytes: 0,
                point: "recall.relevance".to_string(),
                spec_version: 1,
                model_fingerprint: model_fingerprint("decision"),
            },
        })
    }
    fn backend_name(&self) -> &'static str {
        "script"
    }
}

#[test]
fn decision_ratchet_point_planes_hold_frozen_battery() {
    use codanna::decision::{load_goldens, run_report};
    let baseline: serde_json::Value = serde_json::from_str(POINT_BASELINE_JSON).unwrap();
    // Replay detection: goldens rotating without a reason-gated baseline
    // update fail here.
    assert_eq!(
        point_sha_hex(include_str!("../src/decision/goldens.json")),
        baseline["goldens_sha256"].as_str().unwrap(),
        "decision goldens changed: record the reason, then update the baseline"
    );
    assert!(
        !baseline["reason"].as_str().unwrap_or("").is_empty(),
        "baseline updates carry their reason"
    );
    let mde = baseline["mde"].as_f64().unwrap();
    assert!(mde > 0.0, "MDE tolerance stays positive");
    // One scorer only: the calibration report measures the point.
    let report = run_report(
        &load_goldens().unwrap(),
        &GoldenCorrect::scripted(),
        "script",
        "decision",
    );
    assert!(
        report.bars_met,
        "scripted-correct earns: {}",
        report.postmortem
    );
    let selected = report.selected.clone().expect("a pair selected");
    let row = report
        .candidates
        .iter()
        .find(|r| (r.act, r.review) == (selected.act, selected.review))
        .expect("selected row present");
    for (key, measured) in [
        ("precision", row.precision.unwrap_or(0.0)),
        ("recall", row.recall.unwrap_or(0.0)),
    ] {
        let frozen = baseline["recall"][key].as_f64().unwrap() as f32;
        assert!(
            (measured - frozen).abs() <= mde as f32,
            "{key} drifted past MDE: measured={measured} frozen={frozen}"
        );
    }
    let drops = report.control_drops;
    assert_eq!(
        drops,
        baseline["recall"]["control_drops"].as_u64().unwrap() as usize
    );
}

#[test]
fn decision_ratchet_ladder_honesty_and_breaker_silence() {
    use codanna::decision::{DecisionPoint, Ladder, LadderCtx, load_goldens};
    let baseline: serde_json::Value = serde_json::from_str(POINT_BASELINE_JSON).unwrap();
    let goldens = load_goldens().unwrap();
    let ladder = Ladder::new().unwrap();
    let backend = GoldenCorrect::scripted();
    let ctx = LadderCtx {
        point: DecisionPoint::RecallRelevance,
        model: "decision",
        endpoint: "stub",
        bypass: false,
        spec_version: 1,
    };
    let mut first_labels = Vec::new();
    let mut groups = 0;
    let mut states: Vec<(String, Vec<String>)> = Vec::new();
    for pair in goldens.pairs.iter().filter(|p| {
        p.control.is_none() || p.control == Some(codanna::decision::Control::Provenance)
    }) {
        match states.iter_mut().find(|(q, _)| q == &pair.query) {
            Some((_, members)) => members.push(pair.excerpt.clone()),
            None => states.push((pair.query.clone(), vec![pair.excerpt.clone()])),
        }
    }
    for (state, excerpts) in &states {
        let first = ladder.judge_rows(&backend, &ctx, state, excerpts);
        assert!(
            first
                .rungs
                .iter()
                .all(|r| *r == codanna::decision::Rung::Judged)
        );
        first_labels.push(
            first
                .verdicts
                .iter()
                .map(|v| v.as_ref().unwrap().label.clone())
                .collect::<Vec<_>>(),
        );
        let second = ladder.judge_rows(&backend, &ctx, state, excerpts);
        assert!(
            second
                .rungs
                .iter()
                .all(|r| *r == codanna::decision::Rung::Cache)
        );
        let relabelled = second
            .verdicts
            .iter()
            .map(|v| v.as_ref().unwrap().label.clone())
            .collect::<Vec<_>>();
        assert_eq!(
            first_labels[groups], relabelled,
            "cache serves identical verdicts"
        );
        groups += 1;
    }
    assert!(groups > 0);
    assert!(!ladder.breaker_open(), "golden battery never trips");
    let _ = baseline;
}

#[test]
fn decision_ratchet_redaction_covers_secret_shapes() {
    use fluent_decision::decision::anonymize_hook;
    let hook = anonymize_hook();
    let baseline: serde_json::Value = serde_json::from_str(POINT_BASELINE_JSON).unwrap();
    let shapes = baseline["redaction"]["shapes"].as_array().unwrap();
    assert!(shapes.iter().any(|s| s == "ipv4"));
    assert!(shapes.iter().any(|s| s == "api_key"));
    assert!(shapes.iter().any(|s| s == "email"));
    let mut misses = 0;
    for (raw, marker) in [
        ("server 192.168.1.1 is down", "[IP_ADDRESS]"),
        (&format!("api_key={}", "A".repeat(32)), "[REDACTED]"),
        ("mail user@example.com today", "[EMAIL]"),
    ] {
        let scrubbed = hook(raw);
        if !scrubbed.contains(marker) || scrubbed.contains("192.168.1.1") {
            misses += 1;
        }
    }
    assert_eq!(
        misses,
        baseline["redaction"]["misses"].as_u64().unwrap() as usize
    );
}
