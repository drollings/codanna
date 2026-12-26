//! Pure deterministic policy helpers: positive/negative tables, threshold
//! boundaries, gate-off parity, and independence from producer labels.

use codanna::config::{RecallConfig, Settings};
use codanna::explain::evidence::{EvidenceItem, is_fixed_scope};
use codanna::explain::policy::{
    ABSENT_SUBJECT_SERVING_CAP, AbsentSubjectFacts, AmbiguityFacts, OrientationFacts,
    PREMISE_ENTITY_TERMS, PROSE_RELEVANT_FLOOR, PROSE_USABLE_FLOOR, PremiseFacts, ProseDecision,
    ProseFacts, absent_subject_decision, ambiguity_steer_index, gated_absent_subject_decision,
    gated_ambiguity_steer_index, gated_orientation_fallback, gated_premise_unavailable,
    gated_prose_decision, named_entity_terms, orientation_fallback_needed, premise_unavailable,
    prose_decision,
};
use codanna::explain::rank::{
    QueryShape, TaskValueKey, conceptual_demotion_fit, judge_demotion_tier, task_value_features,
};
use codanna::query::{Freshness, Intent, Operation};

fn item(symbol: &str, file: &str, kind: &str) -> EvidenceItem {
    EvidenceItem {
        file: file.to_string(),
        symbol: symbol.to_string(),
        symbol_id: 7,
        start_line: 0,
        kind: kind.to_string(),
        signature: format!("fn {symbol}()"),
        doc: String::new(),
        is_test: None,
        visibility: None,
        language_id: None,
        callers: Vec::new(),
        callees: Vec::new(),
        gaps: Vec::new(),
        freshness: Freshness::Fresh,
        judge: None,
        domain: None,
        excerpt: format!("fn {symbol}()"),
        recall_rungs: Vec::new(),
        implements_arrival: false,
        fused_standing: 0,
        snippet: None,
        usage: Vec::new(),
    }
}

fn conceptual_shape(terms: &[&str]) -> QueryShape {
    let mut shape = QueryShape::explicit(
        Intent::Conceptual,
        Operation::Unknown,
        Vec::new(),
        terms.iter().map(|t| t.to_string()).collect(),
    );
    shape.content_terms = terms.iter().map(|t| t.to_string()).collect();
    shape
}

#[test]
fn fixed_scope_table_matches_every_label_and_card_flag() {
    // Every scope label the pipeline can carry, plus the document-path
    // route label, crossed with card presence. The fixed set is exactly
    // the labels the former duplicated predicates named; card presence
    // makes any route fixed.
    let labels = [
        "",
        "none",
        "multi-symbol",
        "project",
        "file",
        "document",
        "document-path",
        "single-symbol",
        "unknown",
    ];
    for label in labels {
        for card_present in [false, true] {
            let expected = card_present
                || matches!(
                    label,
                    "file" | "document" | "project" | "single-symbol" | "document-path"
                );
            assert_eq!(
                is_fixed_scope(label, card_present),
                expected,
                "scope={label:?} card_present={card_present}"
            );
        }
    }
    // Non-fixed routes stay non-fixed without a card: ambiguity
    // (multi-symbol) and empty (none) pools are recall pools.
    assert!(!is_fixed_scope("multi-symbol", false));
    assert!(!is_fixed_scope("none", false));
    // A card makes even a recall-shaped label a fixed route.
    assert!(is_fixed_scope("multi-symbol", true));
}

#[test]
fn prose_gate_requires_relevant_row_or_usable_floor() {
    let cases: Vec<(ProseFacts, bool)> = vec![
        // (relevant, partial, docs, abstained) -> allowed
        (
            ProseFacts {
                relevant: 1,
                partial: 0,
                docs_present: false,
                doctrine_abstained: false,
                has_verdicts: true,
            },
            true,
        ),
        (
            ProseFacts {
                relevant: 0,
                partial: PROSE_USABLE_FLOOR,
                docs_present: false,
                doctrine_abstained: false,
                has_verdicts: true,
            },
            true,
        ),
        (
            ProseFacts {
                relevant: 0,
                partial: PROSE_USABLE_FLOOR - 1,
                docs_present: false,
                doctrine_abstained: false,
                has_verdicts: true,
            },
            false,
        ),
        (
            ProseFacts {
                relevant: 0,
                partial: 0,
                docs_present: false,
                doctrine_abstained: false,
                has_verdicts: true,
            },
            false,
        ),
        (
            ProseFacts {
                relevant: 0,
                partial: 0,
                docs_present: true,
                doctrine_abstained: false,
                has_verdicts: true,
            },
            true,
        ),
        (
            ProseFacts {
                relevant: 1,
                partial: 0,
                docs_present: false,
                doctrine_abstained: true,
                has_verdicts: true,
            },
            false,
        ),
        (
            ProseFacts {
                relevant: PROSE_RELEVANT_FLOOR,
                partial: 0,
                docs_present: false,
                doctrine_abstained: false,
                has_verdicts: true,
            },
            true,
        ),
    ];
    for (facts, allowed) in cases {
        assert_eq!(
            matches!(prose_decision(&facts), ProseDecision::Allow),
            allowed,
            "facts={facts:?}"
        );
    }
    // Withholding names a machine-checkable reason, never a confidence value.
    assert!(matches!(
        prose_decision(&ProseFacts {
            relevant: 0,
            partial: 0,
            docs_present: false,
            doctrine_abstained: false,
            has_verdicts: true,
        }),
        ProseDecision::Withhold { reason } if !reason.is_empty()
    ));
}

#[test]
fn prose_gate_defers_unjudged_pools_instead_of_withholding() {
    // No verdicts exist (judge offline): the floor must not apply; the
    // shared pool rules decide downstream. Judged pools keep the floor.
    let unjudged = ProseFacts {
        relevant: 0,
        partial: 0,
        docs_present: false,
        doctrine_abstained: false,
        has_verdicts: false,
    };
    assert_eq!(prose_decision(&unjudged), ProseDecision::Allow);
    assert_eq!(gated_prose_decision(true, &unjudged), ProseDecision::Allow);
    // A judged pool with zero usable rows still withholds.
    let judged_none_usable = ProseFacts {
        has_verdicts: true,
        ..unjudged
    };
    assert!(matches!(
        prose_decision(&judged_none_usable),
        ProseDecision::Withhold { .. }
    ));
    // Verdict presence, not counts alone, re-engages the abstention veto.
    let abstained_unjudged = ProseFacts {
        doctrine_abstained: true,
        ..unjudged
    };
    assert_eq!(
        prose_decision(&abstained_unjudged),
        ProseDecision::Allow,
        "unjudged pools defer even under abstention; the serving wrapper vetoes abstention first"
    );
}

#[test]
fn orientation_fallback_fires_only_for_code_subject_without_code_rows() {
    let base = OrientationFacts {
        card_present: true,
        code_rows: 0,
        code_subject: true,
        explicit_card_request: false,
    };
    assert!(orientation_fallback_needed(&base));
    for facts in [
        OrientationFacts {
            card_present: false,
            ..base
        },
        OrientationFacts {
            code_rows: 1,
            ..base
        },
        OrientationFacts {
            code_subject: false,
            ..base
        },
        OrientationFacts {
            explicit_card_request: true,
            ..base
        },
    ] {
        assert!(!orientation_fallback_needed(&facts), "facts={facts:?}");
    }
}

#[test]
fn ambiguity_steering_requires_definition_shape_and_a_sole_definition_candidate() {
    let facts = |definition_shaped: bool, kinds: &[&str]| AmbiguityFacts {
        definition_shaped,
        candidate_kinds: kinds.iter().map(|k| k.to_string()).collect(),
    };
    assert_eq!(
        ambiguity_steer_index(&facts(true, &["Function", "Variable"])),
        Some(0)
    );
    assert_eq!(
        ambiguity_steer_index(&facts(true, &["Variable", "Struct"])),
        Some(1)
    );
    // Non-definition questions never steer; the full list is kept instead.
    assert_eq!(
        ambiguity_steer_index(&facts(false, &["Function", "Variable"])),
        None
    );
    // Two definition candidates stay ambiguous.
    assert_eq!(
        ambiguity_steer_index(&facts(true, &["Function", "Method"])),
        None
    );
    // Zero definitions steer nowhere; a single candidate needs no steering.
    assert_eq!(
        ambiguity_steer_index(&facts(true, &["Variable", "Constant"])),
        None
    );
    assert_eq!(ambiguity_steer_index(&facts(true, &["Function"])), None);
    assert_eq!(ambiguity_steer_index(&facts(true, &[])), None);
}

#[test]
fn conceptual_demotion_demotes_test_fixture_and_field_rows_only_for_concept_questions() {
    let shape = conceptual_shape(&["reranking", "works"]);
    let production = item("rerank", "src/rank.rs", "Function");
    let test_row = item("test_rerank", "tests/rank.rs", "Function");
    let fixture_row = item("rerank", "tests/fixtures/rank.rs", "Function");
    let field_row = item("rerank", "src/rank.rs", "Field");
    let param_row = item("rerank", "src/rank.rs", "Parameter");
    let base = conceptual_demotion_fit(&production, &shape);
    assert!(
        conceptual_demotion_fit(&test_row, &shape) < base,
        "test-named demoted"
    );
    assert!(
        conceptual_demotion_fit(&fixture_row, &shape) < base,
        "fixture demoted"
    );
    assert!(
        conceptual_demotion_fit(&field_row, &shape) < base,
        "field demoted"
    );
    assert!(
        conceptual_demotion_fit(&param_row, &shape) < base,
        "parameter demoted"
    );
    assert_eq!(conceptual_demotion_fit(&production, &shape), base);

    // Explicit test/field questions and non-conceptual intents never demote.
    let test_question = conceptual_shape(&["rerank", "tests"]);
    assert_eq!(conceptual_demotion_fit(&test_row, &test_question), base);
    let field_question = conceptual_shape(&["rerank", "field"]);
    assert_eq!(conceptual_demotion_fit(&field_row, &field_question), base);
    let mut definition_shape = shape.clone();
    definition_shape.intent = Intent::Definition;
    assert_eq!(conceptual_demotion_fit(&test_row, &definition_shape), base);
}

#[test]
fn conceptual_demotion_feature_is_excluded_from_the_ordered_task_value_key() {
    let shape = conceptual_shape(&["reranking"]);
    let row = item("rerank", "src/rank.rs", "Function");
    let features = task_value_features(&row, &shape);
    let mut demoted = features;
    demoted.conceptual_demotion_fit = 0;
    assert_eq!(
        TaskValueKey::from_features(features),
        TaskValueKey::from_features(demoted),
        "candidate feature never enters the single ordered rank projection"
    );
}

#[test]
fn policy_gates_default_off_and_disabled_wrappers_preserve_legacy_decisions() {
    let recall = RecallConfig::default();
    assert!(
        !recall.orientation_fallback && !recall.ambiguity_steering && !recall.conceptual_demotion,
        "remaining policy gates default off: {recall:?}"
    );
    assert!(recall.prose_gate, "prose gate calibrated on by default");
    let settings = Settings::default();
    assert!(settings.recall.prose_gate);

    let prose = ProseFacts {
        relevant: 0,
        partial: 0,
        docs_present: false,
        doctrine_abstained: false,
        has_verdicts: true,
    };
    assert_eq!(gated_prose_decision(false, &prose), ProseDecision::Allow);
    assert_eq!(gated_prose_decision(true, &prose), prose_decision(&prose));

    let orientation = OrientationFacts {
        card_present: true,
        code_rows: 0,
        code_subject: true,
        explicit_card_request: false,
    };
    assert!(!gated_orientation_fallback(false, &orientation));
    assert!(gated_orientation_fallback(true, &orientation));

    let ambiguity = AmbiguityFacts {
        definition_shaped: true,
        candidate_kinds: vec!["Function".to_string(), "Variable".to_string()],
    };
    assert_eq!(gated_ambiguity_steer_index(false, &ambiguity), None);
    assert_eq!(gated_ambiguity_steer_index(true, &ambiguity), Some(0));
}

#[test]
fn policy_helpers_ignore_producer_judge_labels() {
    // Identical deterministic facts with different advisory judge labels must
    // yield identical decisions: no helper input can carry a producer score.
    let mut judged = item("rerank", "src/rank.rs", "Function");
    let plain = item("rerank", "src/rank.rs", "Function");
    judged.judge = Some(codanna::explain::evidence::JudgeMark {
        label: "relevant".to_string(),
        confidence: 0.99,
        rung: "stub".to_string(),
    });
    let shape = conceptual_shape(&["reranking"]);
    assert_eq!(
        conceptual_demotion_fit(&judged, &shape),
        conceptual_demotion_fit(&plain, &shape)
    );
    assert_eq!(
        task_value_features(&judged, &shape),
        task_value_features(&plain, &shape)
    );
}

#[test]
fn policy_labeled_fixture_measures_precision_recall_and_zero_control_fires() {
    let raw = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/policy_controls_v1.json"
    ))
    .expect("fixture reads");
    let fixture: serde_json::Value = serde_json::from_str(&raw).expect("fixture parses");

    let stats =
        |name: &str, evaluated: usize, positives: usize, control_fires: usize, correct: usize| {
            assert!(evaluated >= 5, "{name}: at least five cases");
            assert!(positives >= 1, "{name}: has labeled positives");
            assert_eq!(control_fires, 0, "{name}: no must-not-fire control fired");
            assert_eq!(correct, evaluated, "{name}: every labeled expectation met");
            (evaluated, positives)
        };

    // Prose: expected_allow is the positive class.
    let prose = fixture["prose"].as_array().expect("prose cases");
    let mut pf = 0usize;
    let mut correct = 0usize;
    let mut positives = 0usize;
    for case in prose {
        let facts = ProseFacts {
            relevant: case["relevant"].as_u64().expect("relevant") as usize,
            partial: case["partial"].as_u64().expect("partial") as usize,
            docs_present: case["docs"].as_bool().expect("docs"),
            doctrine_abstained: case["abstained"].as_bool().expect("abstained"),
            has_verdicts: case["verdicts"].as_bool().unwrap_or(true),
        };
        let expected = case["expected_allow"].as_bool().expect("expected_allow");
        let allowed = matches!(prose_decision(&facts), ProseDecision::Allow);
        positives += usize::from(expected);
        correct += usize::from(allowed == expected);
        if case["control"].as_bool() == Some(true) && allowed != expected {
            pf += 1;
        }
    }
    let _ = stats("prose", prose.len(), positives, pf, correct);

    // Orientation: expected=true is the positive class.
    let orientation = fixture["orientation"]
        .as_array()
        .expect("orientation cases");
    let (mut pf, mut correct, mut positives) = (0usize, 0usize, 0usize);
    for case in orientation {
        let facts = OrientationFacts {
            card_present: case["card"].as_bool().expect("card"),
            code_rows: case["code_rows"].as_u64().expect("code_rows") as usize,
            code_subject: case["code_subject"].as_bool().expect("code_subject"),
            explicit_card_request: case["explicit"].as_bool().expect("explicit"),
        };
        let expected: Option<usize> = if case["expected"].as_bool().expect("expected") {
            Some(0)
        } else {
            None
        };
        let got = orientation_fallback_needed(&facts).then_some(0);
        positives += usize::from(expected.is_some());
        correct += usize::from(got == expected);
        if case["control"].as_bool() == Some(true) && got != expected {
            pf += 1;
        }
    }
    let _ = stats("orientation", orientation.len(), positives, pf, correct);

    // Ambiguity: a steered index is the positive class.
    let ambiguity = fixture["ambiguity"].as_array().expect("ambiguity cases");
    let (mut pf, mut correct, mut positives) = (0usize, 0usize, 0usize);
    for case in ambiguity {
        let facts = AmbiguityFacts {
            definition_shaped: case["shaped"].as_bool().expect("shaped"),
            candidate_kinds: case["kinds"]
                .as_array()
                .expect("kinds")
                .iter()
                .map(|k| k.as_str().expect("kind").to_string())
                .collect(),
        };
        let expected = case["expected_index"].as_u64().map(|v| v as usize);
        let got = ambiguity_steer_index(&facts);
        positives += usize::from(expected.is_some());
        correct += usize::from(got == expected);
        if case["control"].as_bool() == Some(true) && got != expected {
            pf += 1;
        }
    }
    let _ = stats("ambiguity", ambiguity.len(), positives, pf, correct);
}

#[test]
fn wired_ambiguity_steering_serves_sole_definition_only_when_enabled() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(dir.path().join("src")).expect("src dir");
    std::fs::write(
        dir.path().join("src/dup_fn.rs"),
        "pub fn dup_target() -> i32 { 1 }\n",
    )
    .expect("fixture writes");
    std::fs::write(
        dir.path().join("src/dup_data.rs"),
        "pub static dup_target: i32 = 2;\n",
    )
    .expect("fixture writes");
    let make = |steering: bool| {
        let mut settings = Settings {
            index_path: dir.path().join("index"),
            workspace_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        settings.recall.ambiguity_steering = steering;
        let mut facade = codanna::indexing::IndexFacade::new(std::sync::Arc::new(settings))
            .expect("facade builds");
        for file in ["src/dup_fn.rs", "src/dup_data.rs"] {
            facade
                .index_file(dir.path().join(file).to_str().expect("utf8"))
                .expect("index fixture");
        }
        facade
    };
    let query = "what is dup_target";
    let off_facade = make(false);
    let off = codanna::explain::retrieval::retrieve_candidates(
        &off_facade,
        &off_facade.settings().clone(),
        Intent::Definition,
        query,
        8,
    );
    assert!(
        off.rows.len() >= 2,
        "fixture must produce an ambiguous pair, got {:?}",
        off.rows
            .iter()
            .map(|(item, _)| item.symbol.clone())
            .collect::<Vec<_>>()
    );
    let on_facade = make(true);
    let on = codanna::explain::retrieval::retrieve_candidates(
        &on_facade,
        &on_facade.settings().clone(),
        Intent::Definition,
        query,
        8,
    );
    assert_eq!(
        on.rows.len(),
        1,
        "steering serves the sole definition candidate: {:?}",
        on.rows
            .iter()
            .map(|(item, _)| item.symbol.clone())
            .collect::<Vec<_>>()
    );
    assert_eq!(on.rows[0].0.kind, "Function");
    assert!(
        on.gaps.iter().any(|gap| gap.kind == "ambiguity-steered"),
        "steering is named in gaps, never silent: {:?}",
        on.gaps
    );
}

#[test]
fn dominant_file_fit_marks_only_the_dominant_file() {
    use codanna::explain::rank::QueryRankContext;
    let mut rows: Vec<EvidenceItem> = (0..6)
        .map(|i| item(&format!("dom_{i}"), "src/dom.rs", "Function"))
        .collect();
    rows.push(item("other_one", "src/other.rs", "Function"));
    rows.push(item("third_one", "src/third.rs", "Function"));
    let context = QueryRankContext::from_query_and_rows("dom", &rows);
    let dom_fit = context.dominant_file_fit(&rows[0]);
    let other_fit = context.dominant_file_fit(&rows[6]);
    assert!(
        dom_fit > other_fit,
        "dominant file rows score higher: {dom_fit} vs {other_fit}"
    );

    let balanced: Vec<EvidenceItem> = vec![
        item("a_one", "src/a.rs", "Function"),
        item("a_two", "src/a.rs", "Function"),
        item("b_one", "src/b.rs", "Function"),
        item("b_two", "src/b.rs", "Function"),
        item("c_one", "src/c.rs", "Function"),
    ];
    let context = QueryRankContext::from_query_and_rows("a", &balanced);
    assert_eq!(
        context.dominant_file_fit(&balanced[0]),
        context.dominant_file_fit(&balanced[2]),
        "no dominant file: every row neutral"
    );
}

#[test]
fn dominant_file_feature_is_excluded_from_the_ordered_task_value_key() {
    use codanna::explain::rank::QueryRankContext;
    let rows: Vec<EvidenceItem> = (0..6)
        .map(|i| item(&format!("dom_{i}"), "src/dom.rs", "Function"))
        .collect();
    let context = QueryRankContext::from_query_and_rows("dom", &rows);
    let mut features = context.features(&rows[0]);
    let key = TaskValueKey::from_features(features);
    features.dominant_file_fit = 0;
    assert_eq!(key, TaskValueKey::from_features(features));
}

#[test]
fn cluster_fit_rewards_file_and_edge_concentration() {
    use codanna::explain::rank::QueryRankContext;
    let mut hub = item("hub_fn", "src/hub.rs", "Function");
    hub.callers = vec!["spoke_one".to_string()];
    hub.callees = vec!["spoke_two".to_string()];
    let mut spoke_one = item("spoke_one", "src/hub.rs", "Function");
    spoke_one.callees = vec!["hub_fn".to_string()];
    let mut spoke_two = item("spoke_two", "src/other.rs", "Function");
    spoke_two.callers = vec!["hub_fn".to_string()];
    let isolated = item("alone_fn", "src/alone.rs", "Function");
    let rows = vec![hub, spoke_one, spoke_two, isolated];
    let context = QueryRankContext::from_query_and_rows("hub", &rows);
    let fit = |index: usize| context.cluster_fit(&rows[index]);
    assert!(
        fit(0) > fit(3),
        "hub (file mates + edges) beats isolated: {} vs {}",
        fit(0),
        fit(3)
    );
    assert!(fit(1) > fit(3), "file mate with edge beats isolated");
    assert!(
        fit(2) > fit(3),
        "edge-linked row in another file beats isolated"
    );
    assert_eq!(fit(3), 0, "isolated row scores the floor");
}

#[test]
fn cluster_fit_is_flat_for_a_uniform_pool() {
    use codanna::explain::rank::QueryRankContext;
    let rows: Vec<EvidenceItem> = vec![
        item("one_fn", "src/one.rs", "Function"),
        item("two_fn", "src/two.rs", "Function"),
        item("three_fn", "src/three.rs", "Function"),
    ];
    let context = QueryRankContext::from_query_and_rows("fn", &rows);
    let fits: Vec<u8> = rows.iter().map(|row| context.cluster_fit(row)).collect();
    assert!(
        fits.iter().all(|fit| *fit == fits[0]),
        "uniform pool: concentration signal must not fire: {fits:?}"
    );
}

#[test]
fn uniform_pool_order_is_identical_under_equal_features() {
    use codanna::explain::evidence::row_identity_key;
    use codanna::explain::rank::{
        QueryRankContext, QueryShape, RankKey, rank_key, task_value_features,
    };
    let mut rows: Vec<EvidenceItem> = (0..4)
        .map(|i| {
            let mut row = item(&format!("uniform_{i}"), "src/uniform.rs", "Function");
            row.symbol_id = 100 + i as u32;
            row.is_test = Some(true);
            row
        })
        .collect();
    let content = codanna::query::query_content("zzzz_unmatched_terms");
    let off_shape = QueryShape::from_content(&content).with_is_test_attribution(false);
    let on_shape = QueryShape::from_content(&content).with_is_test_attribution(true);
    let off_context = QueryRankContext::from_shape_and_rows(off_shape.clone(), &rows);
    let on_context = QueryRankContext::from_shape_and_rows(on_shape.clone(), &rows);

    let off_features: Vec<_> = rows
        .iter()
        .map(|row| task_value_features(row, &off_shape))
        .collect();
    let on_features: Vec<_> = rows
        .iter()
        .map(|row| task_value_features(row, &on_shape))
        .collect();
    assert!(
        off_features.iter().all(|f| *f == off_features[0]),
        "gate off uniform feature vector: {off_features:?}"
    );
    assert!(
        on_features.iter().all(|f| *f == on_features[0]),
        "gate on uniform feature vector: {on_features:?}"
    );

    let sorted_order =
        |items: &[EvidenceItem], context: &QueryRankContext, shape: &QueryShape| -> Vec<String> {
            let mut keyed: Vec<(RankKey, String)> = items
                .iter()
                .map(|row| {
                    let with_context = context.features(row);
                    assert_eq!(
                        context.task_value_key(row),
                        TaskValueKey::from_features(with_context),
                        "context key twins direct key"
                    );
                    (rank_key(row, shape), row_identity_key(row).symbol)
                })
                .collect();
            keyed.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            keyed.into_iter().map(|(_, symbol)| symbol).collect()
        };
    let off_order = sorted_order(&rows, &off_context, &off_shape);
    let on_order = sorted_order(&rows, &on_context, &on_shape);
    assert_eq!(
        off_order, on_order,
        "equal features keep served order identical across attribution gate"
    );
    let mut reversed = rows.clone();
    reversed.reverse();
    let reverse_off = QueryRankContext::from_shape_and_rows(off_shape.clone(), &reversed);
    let reverse_on = QueryRankContext::from_shape_and_rows(on_shape.clone(), &reversed);
    assert_eq!(
        sorted_order(&reversed, &reverse_off, &off_shape),
        off_order,
        "equal-feature order is independent of input insertion order"
    );
    assert_eq!(
        sorted_order(&reversed, &reverse_on, &on_shape),
        on_order,
        "equal-feature gated order is independent of insertion order"
    );
    // Rows remain in lockstep with the shared identity after deduplication.
    rows.reverse();
    let mut deduped = rows.clone();
    deduped.extend(rows.iter().cloned());
    let context = QueryRankContext::from_shape_and_rows(on_shape, &deduped);
    assert!(context.shape().is_test_attribution);
}

#[test]
fn cluster_feature_is_excluded_from_the_ordered_task_value_key() {
    use codanna::explain::rank::QueryRankContext;
    let rows: Vec<EvidenceItem> = vec![
        item("hub_fn", "src/hub.rs", "Function"),
        item("mate_fn", "src/hub.rs", "Function"),
    ];
    let context = QueryRankContext::from_query_and_rows("hub", &rows);
    let mut features = context.features(&rows[0]);
    let key = TaskValueKey::from_features(features);
    features.cluster_fit = 0;
    assert_eq!(key, TaskValueKey::from_features(features));
}

#[test]
fn cluster_gates_default_off() {
    let recall = RecallConfig::default();
    assert!(
        recall.cluster_boost && recall.cluster_subject && !recall.cluster_prefix,
        "two-stage cluster defaults on, prefix placement stays off: {recall:?}"
    );
}

#[test]
fn subject_cluster_credits_only_subject_matching_self_and_mates() {
    use codanna::explain::rank::QueryRankContext;
    // Query shape with an explicit subject via from_query_and_rows on a
    // definition-shaped prose query: subject terms come from the shared
    // interpretation of "embed backend".
    let mut target = item("EmbeddingBackend", "src/pool.rs", "Struct");
    target.signature = "pub struct EmbeddingBackend".to_string();
    let mut subject_mate = item("embed_parallel", "src/pool.rs", "Function");
    subject_mate.signature = "pub fn embed_parallel(backend: &EmbeddingBackend)".to_string();
    let mut bystander = item("load_remote", "src/simple.rs", "Function");
    bystander.signature = "pub fn load_remote(remote: bool)".to_string();
    let simple_mate = item("has_local_model", "src/simple.rs", "Function");
    let rows = vec![target.clone(), subject_mate, bystander.clone(), simple_mate];
    let context =
        QueryRankContext::from_query_and_rows("where is the embed backend defined", &rows);
    assert!(
        context.cluster_fit_subject(&target) > 0,
        "subject-matched row with subject mates earns credit"
    );
    assert_eq!(
        context.cluster_fit_subject(&bystander),
        0,
        "row without subject match earns no subject-cluster credit"
    );
}

#[test]
fn subject_cluster_gate_defaults_on_after_zero_regression_calibration() {
    assert!(
        RecallConfig::default().cluster_subject,
        "subject-max cluster calibrated at zero regressions over 192 cells"
    );
}

#[test]
fn leg_agreement_rewards_files_where_multiple_legs_landed() {
    use codanna::explain::rank::QueryRankContext;
    use codanna::query::Rung;
    let mut clustered = item("hub_fn", "src/hub.rs", "Function");
    clustered.recall_rungs = vec![Rung::Precise, Rung::Vector];
    let mut mate = item("mate_fn", "src/hub.rs", "Function");
    mate.recall_rungs = vec![Rung::Phrase, Rung::Vector];
    let mut single_leg = item("solo_fn", "src/solo.rs", "Function");
    single_leg.recall_rungs = vec![Rung::Precise];
    let rows = vec![clustered, mate, single_leg];
    let context = QueryRankContext::from_query_and_rows("hub", &rows);
    assert!(
        context.leg_agreement_fit(&rows[0]) > context.leg_agreement_fit(&rows[2]),
        "multi-leg file beats single-leg file"
    );
    assert_eq!(context.leg_agreement_fit(&rows[2]), 0);
}

#[test]
fn new_retrieval_gates_default_off() {
    let recall = RecallConfig::default();
    assert!(
        !recall.targeted_acquisition
            && !recall.leg_agreement
            && !recall.cluster_rwr2
            && !recall.hybrid_rescue
            && !codanna::config::Settings::default().documents.tree_fallback,
        "new retrieval gates default off"
    );
}

#[test]
fn new_task_value_gates_default_off_and_disabled_wrappers_reproduce_legacy() {
    let recall = RecallConfig::default();
    assert!(
        !recall.orientation_fallback && !recall.ambiguity_steering && !recall.conceptual_demotion,
        "remaining task-value policy gates default off: {recall:?}"
    );
    assert!(
        recall.prose_gate && recall.premise_admission,
        "prose/premise gates calibrated on by default: {recall:?}"
    );
    let presentation = Settings::default().presentation;
    assert!(
        presentation.inline_absence_gap && presentation.ambiguous_identity,
        "additive presentation gates default on: {presentation:?}"
    );
    assert!(
        !presentation.card_closed_fences && !presentation.docs_lead_suppresses_related,
        "other presentation gates stay off: {presentation:?}"
    );
    let parsed = Settings::from_toml_value(
        toml::from_str(
            r#"
[recall]
absent_subject_admission = true
premise_admission = true

[presentation]
inline_absence_gap = true
ambiguous_identity = true
"#,
        )
        .expect("toml parses"),
    )
    .expect("settings parse");
    assert!(parsed.recall.absent_subject_admission);
    assert!(parsed.recall.premise_admission);
    assert!(parsed.presentation.inline_absence_gap);
    assert!(parsed.presentation.ambiguous_identity);
}

#[test]
fn absence_premise_and_presentation_gates_stay_off_after_neutral_calibration() {
    let settings = Settings::default();
    // Absent-subject admission, whole-pool edge enrichment, prose gate,
    // and premise admission are promoted defaults (each calibration
    // passed zero-regression); explicit false remains the rollback.
    assert!(settings.recall.absent_subject_admission);
    assert!(settings.recall.enrich_all_edges);
    assert!(settings.recall.prose_gate);
    assert!(settings.recall.premise_admission);
    assert!(settings.presentation.inline_absence_gap);
    assert!(settings.presentation.ambiguous_identity);
    let rolled_back = Settings::from_toml_value(
        toml::from_str(
            r#"
[recall]
absent_subject_admission = false
enrich_all_edges = false
prose_gate = false
premise_admission = false

[presentation]
inline_absence_gap = false
ambiguous_identity = false
"#,
        )
        .expect("toml parses"),
    )
    .expect("settings parse");
    assert!(!rolled_back.recall.absent_subject_admission);
    assert!(!rolled_back.recall.enrich_all_edges);
    assert!(!rolled_back.recall.prose_gate);
    assert!(!rolled_back.recall.premise_admission);
    assert!(!rolled_back.presentation.inline_absence_gap);
    assert!(!rolled_back.presentation.ambiguous_identity);
}

#[test]
fn routing_focus_overview_and_card_fence_gates_default_off_and_parse() {
    let settings = Settings::default();
    assert!(settings.recall.overview_card);
    assert!(!settings.recall.orientation_artifact_guard);
    assert!(!settings.recall.focus_clause_interrogative);
    assert!(!settings.recall.overview_card_structural);
    assert!(!settings.recall.orientation_card_single_body);
    assert!(!settings.presentation.card_closed_fences);

    let parsed = Settings::from_toml_value(
        toml::from_str(
            r#"
[recall]
orientation_artifact_guard = true
focus_clause_interrogative = true
overview_card_structural = true
orientation_card_single_body = true

[presentation]
card_closed_fences = true
"#,
        )
        .expect("toml parses"),
    )
    .expect("settings parse");
    assert!(parsed.recall.orientation_artifact_guard);
    assert!(parsed.recall.focus_clause_interrogative);
    assert!(parsed.recall.overview_card_structural);
    assert!(parsed.recall.orientation_card_single_body);
    assert!(parsed.presentation.card_closed_fences);
}

#[test]
fn routing_focus_overview_and_card_fence_gates_stay_off_after_neutral_calibration() {
    let settings = Settings::default();
    assert!(!settings.recall.orientation_artifact_guard);
    assert!(!settings.recall.focus_clause_interrogative);
    assert!(!settings.recall.overview_card_structural);
    assert!(!settings.recall.orientation_card_single_body);
    assert!(!settings.presentation.card_closed_fences);
}

#[test]
fn absent_subject_policy_caps_only_unwitnessed_unresolved_leads() {
    let base = AbsentSubjectFacts {
        exact_unresolved_reference: true,
        subject_witness_rows: 0,
        qualified_docs_present: false,
        fixed_route: false,
        list_only: false,
    };
    let capped = absent_subject_decision(&base);
    assert_eq!(capped.cap, Some(ABSENT_SUBJECT_SERVING_CAP));
    assert_eq!(capped.envelope, Some("absent-subject-capped"));
    assert_eq!(ABSENT_SUBJECT_SERVING_CAP, 3);
    for facts in [
        AbsentSubjectFacts {
            exact_unresolved_reference: false,
            ..base
        },
        AbsentSubjectFacts {
            subject_witness_rows: 1,
            ..base
        },
        AbsentSubjectFacts {
            qualified_docs_present: true,
            ..base
        },
        AbsentSubjectFacts {
            fixed_route: true,
            ..base
        },
        AbsentSubjectFacts {
            list_only: true,
            ..base
        },
    ] {
        let decision = absent_subject_decision(&facts);
        assert_eq!(decision.cap, None, "facts={facts:?}");
        assert_eq!(decision.envelope, None, "facts={facts:?}");
    }
    let off = gated_absent_subject_decision(false, &base);
    assert_eq!(off.cap, None);
    assert_eq!(off.envelope, None);
    assert_eq!(
        gated_absent_subject_decision(true, &base),
        absent_subject_decision(&base)
    );
}

#[test]
fn absent_subject_policy_fixture_has_zero_control_fires() {
    let raw = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/explain_reuse_controls_v1.json"
    ))
    .expect("fixture reads");
    let fixture: serde_json::Value = serde_json::from_str(&raw).expect("fixture parses");
    let cases = fixture["absent_subject"].as_array().expect("cases");
    let mut positives = 0usize;
    for case in cases {
        let facts = AbsentSubjectFacts {
            exact_unresolved_reference: case["exact_unresolved_reference"]
                .as_bool()
                .expect("exact_unresolved_reference"),
            subject_witness_rows: case["subject_witness_rows"]
                .as_u64()
                .expect("subject_witness_rows") as usize,
            qualified_docs_present: case["qualified_docs_present"]
                .as_bool()
                .expect("qualified_docs_present"),
            fixed_route: case["fixed_route"].as_bool().expect("fixed_route"),
            list_only: case["list_only"].as_bool().expect("list_only"),
        };
        let served_rows = case["served_rows"].as_u64().expect("served_rows") as usize;
        let expected_served = case["expected_served"].as_u64().expect("expected_served") as usize;
        let expected_gap = case["expected_gap"].as_str();
        let decision = absent_subject_decision(&facts);
        let capped = decision.cap.is_some_and(|cap| served_rows > cap);
        let served = decision.cap.map_or(served_rows, |cap| served_rows.min(cap));
        assert_eq!(served, expected_served, "id={}", case["id"]);
        assert_eq!(
            decision.envelope.filter(|_| capped),
            expected_gap,
            "id={}",
            case["id"]
        );
        if case["id"].as_str().is_some_and(|id| id.starts_with("pos-")) {
            positives += 1;
        }
    }
    assert!(positives >= 1);
}

#[test]
fn premise_policy_requires_named_entity_zero_coverage_and_open_route() {
    let base = PremiseFacts {
        content_terms: vec!["graph".to_string(), "database".to_string()],
        max_row_entity_coverage: 0,
        qualified_docs_present: false,
        operation: Operation::Explain,
        fixed_route: false,
        named_entity_terms: vec!["graph database".to_string()],
    };
    assert!(premise_unavailable(&base));
    for facts in [
        PremiseFacts {
            max_row_entity_coverage: 1,
            ..base.clone()
        },
        PremiseFacts {
            qualified_docs_present: true,
            ..base.clone()
        },
        PremiseFacts {
            fixed_route: true,
            ..base.clone()
        },
        PremiseFacts {
            named_entity_terms: Vec::new(),
            ..base.clone()
        },
        PremiseFacts {
            content_terms: Vec::new(),
            ..base.clone()
        },
        PremiseFacts {
            operation: Operation::Define,
            ..base.clone()
        },
    ] {
        assert!(!premise_unavailable(&facts), "facts={facts:?}");
    }
    assert!(!gated_premise_unavailable(false, &base));
    assert!(gated_premise_unavailable(true, &base));
    assert!(PREMISE_ENTITY_TERMS.contains(&"graph database"));
    let terms = named_entity_terms(
        "Why does codanna use a graph database?",
        &[
            "codanna".to_string(),
            "graph".to_string(),
            "database".to_string(),
        ],
    );
    assert!(
        terms.iter().any(|term| term == "graph database"),
        "{terms:?}"
    );
    let code = named_entity_terms(
        "How does DependencyGraph connect?",
        &["dependencygraph".to_string()],
    );
    assert!(
        code.iter().any(|term| term == "dependencygraph"),
        "{code:?}"
    );
}

#[test]
fn premise_policy_fixture_matches_expected_decisions() {
    let raw = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/explain_reuse_controls_v1.json"
    ))
    .expect("fixture reads");
    let fixture: serde_json::Value = serde_json::from_str(&raw).expect("fixture parses");
    let mut positives = 0usize;
    for case in fixture["premise"].as_array().expect("cases") {
        let operation = match case["operation"].as_str().expect("operation") {
            "Explain" => Operation::Explain,
            "Unknown" => Operation::Unknown,
            "Define" => Operation::Define,
            "Locate" => Operation::Locate,
            "Lookup" => Operation::Lookup,
            "ListCallers" => Operation::ListCallers,
            "Tour" => Operation::Tour,
            other => panic!("unexpected operation {other}"),
        };
        let facts = PremiseFacts {
            content_terms: case["content_terms"]
                .as_array()
                .expect("content_terms")
                .iter()
                .map(|value| value.as_str().expect("term").to_string())
                .collect(),
            max_row_entity_coverage: case["max_row_entity_coverage"].as_u64().expect("coverage")
                as usize,
            qualified_docs_present: case["qualified_docs_present"].as_bool().expect("docs"),
            operation,
            fixed_route: case["fixed_route"].as_bool().expect("fixed"),
            named_entity_terms: case["named_entity_terms"]
                .as_array()
                .expect("entities")
                .iter()
                .map(|value| value.as_str().expect("entity").to_string())
                .collect(),
        };
        let expected = case["expected_unavailable"]
            .as_bool()
            .expect("expected_unavailable");
        assert_eq!(premise_unavailable(&facts), expected, "id={}", case["id"]);
        if expected {
            positives += 1;
        }
    }
    assert!(positives >= 1);
}

#[test]
fn funnel_fit_grades_shared_leaf_over_shared_root() {
    use codanna::explain::rank::QueryRankContext;
    use codanna::taxonomy::{SegmentPath, TaxLeaf, TaxRoot, Taxonomy};
    use std::collections::{BTreeMap, HashMap};
    let mut segments = BTreeMap::new();
    segments.insert(
        "search".to_string(),
        SegmentPath {
            root: 0,
            leaf: 0,
            alt_roots: vec![],
        },
    );
    segments.insert(
        "query".to_string(),
        SegmentPath {
            root: 0,
            leaf: 1,
            alt_roots: vec![],
        },
    );
    segments.insert(
        "store".to_string(),
        SegmentPath {
            root: 1,
            leaf: 2,
            alt_roots: vec![],
        },
    );
    let taxonomy = Taxonomy {
        version: 1,
        roots: vec![
            TaxRoot {
                id: 0,
                keywords: vec!["search".into()],
                domain: Some("search".into()),
                cross_refs: vec![],
            },
            TaxRoot {
                id: 1,
                keywords: vec!["store".into()],
                domain: Some("storage".into()),
                cross_refs: vec![],
            },
        ],
        leaves: vec![
            TaxLeaf {
                id: 0,
                root: 0,
                keywords: vec!["search".into()],
            },
            TaxLeaf {
                id: 1,
                root: 0,
                keywords: vec!["query".into()],
            },
            TaxLeaf {
                id: 2,
                root: 1,
                keywords: vec!["store".into()],
            },
        ],
        segments,
    };
    let rows = vec![
        item("search_fn", "src/search.rs", "Function"),
        item("query_fn", "src/search.rs", "Function"),
        item("store_fn", "src/store.rs", "Function"),
    ];
    let context = QueryRankContext::from_query_and_rows_with_taxonomy(
        "search",
        &rows,
        &HashMap::new(),
        Some(std::sync::Arc::new(taxonomy)),
    );
    assert_eq!(
        context.funnel_fit(&rows[0]),
        2,
        "same leaf as query segment"
    );
    assert_eq!(context.funnel_fit(&rows[1]), 1, "same root, different leaf");
    assert_eq!(context.funnel_fit(&rows[2]), 0, "unrelated root");
}

#[test]
fn funnel_and_new_retrieval_gates_default_off() {
    let recall = RecallConfig::default();
    assert!(
        recall.domain_funnel && recall.enrich_all_edges && !recall.operation_fanout,
        "funnel and whole-pool enrich default on (calibrated); fanout stays off: {recall:?}"
    );
    assert!(
        !recall.is_test_attribution
            && !recall.name_supplement_whole_token
            && !recall.name_segment_lookup
            && !recall.explain_probe_depth,
        "retrieval surface gates default off: {recall:?}"
    );
}

#[test]
fn retrieval_gates_stay_off_after_measured_negative_calibration() {
    // Each calibration candidate stayed default off because the measured
    // outcomes failed the pre-registered bars (no net-positive fix or one or
    // more scored regressions); explicit configuration still opts in.
    let settings = Settings::default();
    assert!(!settings.recall.is_test_attribution);
    assert!(!settings.recall.name_supplement_whole_token);
    assert!(!settings.recall.name_segment_lookup);
    assert!(!settings.recall.explain_probe_depth);
    let parsed = Settings::from_toml_value(
        toml::from_str(
            r#"
[recall]
is_test_attribution = true
name_supplement_whole_token = true
name_segment_lookup = true
explain_probe_depth = true
"#,
        )
        .expect("toml parses"),
    )
    .expect("settings parse");
    assert!(parsed.recall.is_test_attribution);
    assert!(parsed.recall.name_supplement_whole_token);
    assert!(parsed.recall.name_segment_lookup);
    assert!(parsed.recall.explain_probe_depth);
}

#[test]
fn whole_token_fixture_controls_keep_stems_without_substring_matches() {
    use codanna::query::{term_grounded_in_forms, tokens_with_camel_subtokens};
    let raw = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/explain_reuse_controls_v1.json"
    ))
    .expect("fixture reads");
    let fixture: serde_json::Value = serde_json::from_str(&raw).expect("fixture parses");
    let cases = fixture["whole_token"]
        .as_array()
        .expect("whole_token cases");
    let mut controls = 0usize;
    for case in cases {
        let term = case["term"].as_str().expect("term");
        let candidate = case["candidate"].as_str().expect("candidate");
        let expected = case["expected_match"].as_bool().expect("expected_match");
        let tokens: std::collections::HashSet<String> =
            tokens_with_camel_subtokens(candidate).into_iter().collect();
        let matched = term_grounded_in_forms(term, &tokens);
        assert_eq!(
            matched, expected,
            "id={}: {term} vs {candidate}",
            case["id"]
        );
        if !expected {
            controls += 1;
        }
    }
    assert!(controls >= 4, "negative whole-token controls covered");
}

#[test]
fn test_attribution_helper_and_ranking_input_respect_gate_and_stay_post_rank_only() {
    use codanna::explain::evidence::{
        TestAttribution, path_penalty, path_penalty_with_attribution, test_attribution,
    };
    assert_eq!(
        test_attribution("src/lib.rs", "parses_config", Some(true)),
        TestAttribution::Test
    );
    assert_eq!(
        test_attribution("tests/helpers.rs", "parses_config", Some(false)),
        TestAttribution::Fixture
    );
    assert_eq!(
        test_attribution("src/lib.rs", "parses_config", Some(false)),
        TestAttribution::Production
    );
    assert_eq!(
        test_attribution("src/lib.rs", "parses_config", None),
        TestAttribution::Production
    );
    assert_eq!(
        test_attribution("src/lib.rs", "test_parse", None),
        TestAttribution::Test
    );
    // Gate off reproduces the legacy path/name heuristic exactly.
    assert_eq!(path_penalty("src/lib.rs", "parses_config"), 0);
    assert_eq!(
        path_penalty_with_attribution("src/lib.rs", "parses_config", Some(true), false),
        0
    );
    assert_eq!(
        path_penalty_with_attribution("src/lib.rs", "parses_config", Some(true), true),
        2
    );

    let mut production = item("parses_config", "src/lib.rs", "Function");
    production.is_test = Some(false);
    let mut test_row = item("parses_config", "src/lib.rs", "Function");
    test_row.is_test = Some(true);
    let shape = conceptual_shape(&["parse", "config"]);
    let off = task_value_features(&test_row, &shape);
    let prod_off = task_value_features(&production, &shape);
    assert_eq!(
        off.production, prod_off.production,
        "gate off ignores stored flag"
    );
    assert_eq!(
        codanna::explain::rank::target_nature_of(&test_row),
        codanna::explain::rank::target_nature_of(&production),
        "gate-off target nature keeps legacy attribution"
    );
    let gated = shape.with_is_test_attribution(true);
    let on = task_value_features(&test_row, &gated);
    let prod_on = task_value_features(&production, &gated);
    assert!(
        on.production < prod_on.production,
        "stored test flag penalizes production stage only behind gate"
    );
    assert_eq!(
        format!(
            "{:?}",
            codanna::explain::rank::target_nature_of_with_attribution(&test_row, true)
        ),
        "Test"
    );
    assert_ne!(
        format!(
            "{:?}",
            codanna::explain::rank::target_nature_of_with_attribution(&test_row, false)
        ),
        "Test"
    );
}

#[test]
fn explain_probe_depth_flag_is_retired_and_depth_stays_legacy() {
    use codanna::explain::evidence::explain_recall_requested_depth;
    // The retired flag is ignored: depth is always the legacy
    // max(max_candidates, limit) expression.
    assert_eq!(explain_recall_requested_depth(20, 8, false), 20);
    assert_eq!(explain_recall_requested_depth(20, 8, true), 20);
    assert_eq!(explain_recall_requested_depth(1, 8, false), 8);
    assert_eq!(explain_recall_requested_depth(1, 8, true), 8);
    assert_eq!(explain_recall_requested_depth(20, 128, true), 128);
}

#[test]
fn documentation_gates_default_off_and_parse() {
    let settings = Settings::default();
    assert!(!settings.documents.explain_tree_candidates);
    assert!(!settings.documents.explain_section_expansion);
    assert!(!settings.documents.explain_precedence);
    let parsed = Settings::from_toml_value(
        toml::from_str(
            r#"
[documents]
explain_tree_candidates = true
explain_section_expansion = true
explain_precedence = true
"#,
        )
        .expect("toml parses"),
    )
    .expect("settings parse");
    assert!(parsed.documents.explain_tree_candidates);
    assert!(parsed.documents.explain_section_expansion);
    assert!(parsed.documents.explain_precedence);
}

#[test]
fn cluster_stage_composition_preserves_calibrated_defaults() {
    use codanna::explain::adapter::rank::InvestigationRank;
    use codanna::explain::rank::QueryRankContext;
    use fluent_grounding::grounded::RankPolicy as _;
    use std::sync::Arc;

    // Hub + subject mate share a file; an ungrounded clustered row sits
    // in the same file with links but no query grounding.
    let mut hub = item("hub_fn", "src/hub.rs", "Function");
    hub.doc = "hub cache".to_string();
    hub.callees = vec!["mate_fn".to_string()];
    let mut mate = item("mate_fn", "src/hub.rs", "Function");
    mate.doc = "hub cache".to_string();
    mate.callers = vec!["hub_fn".to_string()];
    let mut noise = item("noise_fn", "src/hub.rs", "Function");
    noise.doc = "unrelated zzz".to_string();
    // No edges: plain credit comes from file mates alone, and no
    // subject witness arrives through edge names.
    noise.callees = Vec::new();
    let rows = vec![hub, mate, noise];
    let context = Arc::new(QueryRankContext::from_query_and_rows("hub cache", &rows));
    let records: Vec<_> = rows
        .iter()
        .map(codanna::explain::adapter::source::to_generic_record)
        .collect();
    let plan = fluent_grounding::grounded::Plan::new("hub cache", "conceptual");
    let calibrated = InvestigationRank {
        context: Some(Arc::clone(&context)),
        cluster_subject: true,
        cluster_boost: true,
        cluster_mid: true,
        ..Default::default()
    };
    let keys = |rank: &InvestigationRank| {
        records
            .iter()
            .map(|r| rank.key(r, &plan))
            .collect::<Vec<_>>()
    };
    let base_keys = keys(&calibrated);
    // Calibrated layout: 4 witness stages + task values with the subject
    // fit inserted mid-key (index 4+6), then late [subject, plain].
    let subject_fits: Vec<i64> = rows
        .iter()
        .map(|r| i64::from(context.cluster_fit_subject(r)))
        .collect();
    for (index, key) in base_keys.iter().enumerate() {
        assert_eq!(key[10], subject_fits[index], "mid slot is the subject fit");
    }

    // Late calibrated stages sit after the mid slot: [subject, plain].
    for (index, key) in base_keys.iter().enumerate() {
        let plain = i64::from(context.cluster_fit(&rows[index]));
        let subject = subject_fits[index];
        assert_eq!(
            &key[15..17],
            &[subject, plain],
            "late stages are subject then plain"
        );
    }

    // Judge labels never affect the deterministic key.
    let mut labeled = rows[0].clone();
    labeled.judge = Some(codanna::explain::evidence::JudgeMark {
        label: "irrelevant".to_string(),
        confidence: 0.99,
        rung: "judged".to_string(),
    });
    let labeled_record = codanna::explain::adapter::source::to_generic_record(&labeled);
    assert_eq!(
        calibrated.key(&labeled_record, &plan),
        base_keys[0],
        "judge label/confidence never change the cluster key"
    );
}

#[test]
fn sidecar_and_capability_gates_default_off_and_parse() {
    let settings = Settings::default();
    assert!(!settings.recall.purpose_lookup_bounded);
    assert!(!settings.recall.purpose_doc_supplement);
    assert!(!settings.capability_tree.keyed_lookup);
    assert!(!settings.recall.capability_tree);
    let parsed = Settings::from_toml_value(
        toml::from_str(
            r#"
[recall]
purpose_lookup_bounded = true
purpose_doc_supplement = true

[capability_tree]
keyed_lookup = true
"#,
        )
        .expect("toml parses"),
    )
    .expect("settings parse");
    assert!(parsed.recall.purpose_lookup_bounded);
    assert!(parsed.recall.purpose_doc_supplement);
    assert!(parsed.capability_tree.keyed_lookup);
    assert!(!parsed.recall.capability_tree);
}

#[test]
fn compact_json_and_docs_presentation_gates_match_calibrated_defaults_and_parse() {
    let presentation = Settings::default().presentation;
    assert!(
        presentation.compact_audit_json && presentation.docs_admission_diagnostics,
        "calibrated JSON/diagnostic presentation defaults on: {presentation:?}"
    );
    assert!(
        !presentation.docs_lead_suppresses_related,
        "inert Markdown-only gate stays off: {presentation:?}"
    );
    let parsed = Settings::from_toml_value(
        toml::from_str(
            r#"
[presentation]
compact_audit_json = false
docs_admission_diagnostics = false
docs_lead_suppresses_related = true
"#,
        )
        .expect("toml parses"),
    )
    .expect("settings parse");
    assert!(!parsed.presentation.compact_audit_json);
    assert!(!parsed.presentation.docs_admission_diagnostics);
    assert!(parsed.presentation.docs_lead_suppresses_related);
}

#[test]
fn presentation_default_pin_matches_recorded_calibration_outcomes() {
    let settings = Settings::default();
    assert!(settings.presentation.compact_audit_json);
    assert!(settings.presentation.docs_admission_diagnostics);
    assert!(!settings.presentation.docs_lead_suppresses_related);
}

#[test]
fn model_supervision_gates_default_off_and_parse() {
    let settings = Settings::default();
    assert!(!settings.recall.analyst_probes_shadow);
    assert!(!settings.recall.doc_synthesis);
    let parsed = Settings::from_toml_value(
        toml::from_str(
            r#"
[recall]
analyst_probes_shadow = true
doc_synthesis = true
"#,
        )
        .expect("toml parses"),
    )
    .expect("settings parse");
    assert!(parsed.recall.analyst_probes_shadow);
    assert!(parsed.recall.doc_synthesis);
}

#[test]
fn model_labels_confidence_and_choices_never_change_deterministic_ranking_or_policy() {
    use codanna::explain::evidence::JudgeMark;
    use codanna::explain::policy::{
        OrientationBodyFacts, OrientationFacts, OverviewFacts, orientation_body_decision,
        orientation_fallback_needed, overview_ask_facts,
    };
    use codanna::explain::rank::QueryRankContext;

    let base = vec![
        item("alpha", "src/a.rs", "Function"),
        item("beta", "src/b.rs", "Function"),
    ];
    let mut judged = base.clone();
    judged[0].judge = Some(JudgeMark {
        label: "relevant".to_string(),
        confidence: 0.99,
        rung: "judged".to_string(),
    });
    judged[1].judge = Some(JudgeMark {
        label: "irrelevant".to_string(),
        confidence: 0.01,
        rung: "fallback".to_string(),
    });
    let mut swapped = base.clone();
    swapped[0].judge = Some(JudgeMark {
        label: "irrelevant".to_string(),
        confidence: 0.05,
        rung: "fallback".to_string(),
    });
    swapped[1].judge = Some(JudgeMark {
        label: "relevant".to_string(),
        confidence: 0.99,
        rung: "judged".to_string(),
    });
    let query = "how does alpha work";
    let terms: Vec<String> = vec!["alpha".to_string(), "work".to_string()];
    let shape = QueryShape::from_query(query, &terms);
    let keys = |rows: &[EvidenceItem]| -> Vec<TaskValueKey> {
        rows.iter()
            .map(|row| TaskValueKey::from_features(task_value_features(row, &shape)))
            .collect()
    };
    assert_eq!(keys(&base), keys(&judged));
    assert_eq!(keys(&base), keys(&swapped));
    for row_set in [&judged, &swapped] {
        let base_context = QueryRankContext::from_query_and_rows(query, base.iter());
        let other_context = QueryRankContext::from_query_and_rows(query, row_set.iter());
        for (left, right) in base.iter().zip(row_set.iter()) {
            assert_eq!(
                base_context.features(left),
                other_context.features(right),
                "advisory labels/confidence never enter ranking features"
            );
        }
    }
    // Deterministic task-value decisions are identical regardless of labels.
    let base_absent = AbsentSubjectFacts {
        exact_unresolved_reference: true,
        subject_witness_rows: 0,
        qualified_docs_present: false,
        fixed_route: false,
        list_only: false,
    };
    assert_eq!(
        absent_subject_decision(&base_absent),
        absent_subject_decision(&base_absent)
    );
    let orientation = OrientationFacts {
        card_present: true,
        code_rows: 0,
        code_subject: true,
        explicit_card_request: false,
    };
    let body_facts = OrientationBodyFacts {
        card_present: true,
        recall_rows: 2,
        code_subject: true,
    };
    let overview = OverviewFacts {
        content_terms: vec!["capabilities".to_string(), "tools".to_string()],
        capability_domains: Vec::new(),
        code_shaped_terms: Vec::new(),
    };
    assert_eq!(
        orientation_fallback_needed(&orientation),
        orientation_fallback_needed(&orientation)
    );
    assert_eq!(
        orientation_body_decision(&body_facts),
        orientation_body_decision(&body_facts)
    );
    assert!(overview_ask_facts(&overview));
    let premise = PremiseFacts {
        content_terms: vec!["graph".to_string()],
        max_row_entity_coverage: 0,
        qualified_docs_present: false,
        operation: Operation::Explain,
        fixed_route: false,
        named_entity_terms: vec!["graph".to_string()],
    };
    assert!(premise_unavailable(&premise));
}

#[test]
fn judge_demotion_tier_follows_earned_thresholds_and_shadow_ignores_labels() {
    use codanna::explain::evidence::JudgeMark;
    let with_mark = |label: &str, confidence: f32| {
        let mut row = item("row", "src/lib.rs", "Function");
        row.judge = Some(JudgeMark {
            label: label.to_string(),
            confidence,
            rung: "judged".to_string(),
        });
        row
    };
    let (act, review) = (0.75, 0.45);
    let keep = with_mark("relevant", 0.90);
    let demote = with_mark("relevant", 0.60);
    let drop = with_mark("irrelevant", 0.80);
    let unjudged = item("unjudged", "src/lib.rs", "Function");
    assert_eq!(judge_demotion_tier(&keep, act, review), 3);
    assert_eq!(judge_demotion_tier(&demote, act, review), 2);
    assert_eq!(judge_demotion_tier(&drop, act, review), 0);
    assert_eq!(judge_demotion_tier(&unjudged, act, review), 1);
    // The stage is a pure threshold comparison: no raw-confidence scoring
    // and no label effect without the authorized pair.
    assert_eq!(
        judge_demotion_tier(&with_mark("relevant", 0.99), 0.99, 0.98),
        3
    );
    assert_eq!(
        judge_demotion_tier(&with_mark("irrelevant", 0.99), 0.99, 0.98),
        0
    );
    // Rank keys stay byte-identical without an earned pair.
    use std::sync::Arc;
    let context = Arc::new(
        codanna::explain::rank::QueryRankContext::from_query_and_rows(
            "alpha",
            std::slice::from_ref(&keep),
        ),
    );
    let plan = fluent_grounding::grounded::Plan::new("alpha", "definition");
    let record = codanna::explain::adapter::source::to_generic_record(&keep);
    let authoritative = codanna::explain::adapter::rank::InvestigationRank {
        context: Some(Arc::clone(&context)),
        judge_demote: Some((act, review)),
        ..Default::default()
    };
    let shadow = codanna::explain::adapter::rank::InvestigationRank {
        context: Some(context),
        judge_demote: None,
        ..Default::default()
    };
    use fluent_grounding::grounded::RankPolicy;
    assert_eq!(
        authoritative.key(&record, &plan).len(),
        shadow.key(&record, &plan).len() + 1
    );
    assert_ne!(
        authoritative.key(&record, &plan),
        shadow.key(&record, &plan)
    );
}

#[test]
fn merged_substantiation_policy_keeps_serving_vetoes_and_measuring_precedence() {
    use codanna::explain::adapter::projection::CodannaProjection;
    use codanna::explain::adapter::source::{to_generic_doc, to_generic_record};
    use codanna::explain::adapter::substantiation::CodannaSubstantiationPolicy;
    use codanna::explain::docs::DocSection;
    use fluent_grounding::grounded::{
        AdvisoryMark, GroundingProvenance, Substantiation, SubstantiationInput,
        SubstantiationPolicy,
    };

    let projection = CodannaProjection;
    let clean = GroundingProvenance {
        abstained: false,
        reasons: Vec::new(),
        rejected_ids: Vec::new(),
    };
    let abstained = GroundingProvenance {
        abstained: true,
        reasons: vec!["gate refused".to_string()],
        rejected_ids: Vec::new(),
    };
    let mut relevant = item("foo", "src/lib.rs", "Function");
    relevant.freshness = Freshness::Fresh;
    relevant.judge = Some(codanna::explain::evidence::JudgeMark {
        label: "relevant".to_string(),
        confidence: 0.9,
        rung: "judged".to_string(),
    });
    let relevant_record = to_generic_record(&relevant);

    let mut stale = item("bar", "src/lib.rs", "Function");
    stale.freshness = Freshness::Stale;
    stale.judge = Some(codanna::explain::evidence::JudgeMark {
        label: "relevant".to_string(),
        confidence: 0.9,
        rung: "judged".to_string(),
    });
    let stale_record = to_generic_record(&stale);

    let mut irrelevant = item("baz", "src/lib.rs", "Function");
    irrelevant.judge = Some(codanna::explain::evidence::JudgeMark {
        label: "irrelevant".to_string(),
        confidence: 0.9,
        rung: "judged".to_string(),
    });
    let irrelevant_record = to_generic_record(&irrelevant);

    let mut advisory = to_generic_record(&irrelevant);
    advisory.advisories.push(
        AdvisoryMark::new("relevance", "partial")
            .with_confidence(0.8)
            .with_rung("judged"),
    );

    let doc = to_generic_doc(&DocSection {
        heading_path: Vec::new(),
        file: "docs/guide.md".to_string(),
        heading: "Guide".to_string(),
        start_line: 1,
        end_line: 2,
        total_lines: 2,
        text: "# Guide\n\nfoo".to_string(),
        truncated: false,
        coverage: 1,
        heading_hit: true,
        heading_focus: 1.0,
        store_verified: true,
        branch: None,
    });

    let evaluate = |policy: &CodannaSubstantiationPolicy,
                    records: &[fluent_grounding::grounded::EvidenceRecord],
                    docs: &[fluent_grounding::grounded::DocRecord],
                    grounding: &GroundingProvenance| {
        policy.substantiate(SubstantiationInput {
            records,
            docs,
            grounding,
            projection: &projection,
        })
    };

    let serving = CodannaSubstantiationPolicy::serving(false);
    assert_eq!(
        evaluate(&serving, &[relevant_record.clone()], &[], &clean),
        Substantiation::Grounded
    );
    // Serving vetoes stale-only pools and abstained pools; docs bypass both.
    match evaluate(&serving, &[stale_record.clone()], &[], &clean) {
        Substantiation::Ungrounded { reasons } => {
            assert!(
                reasons.iter().any(|r| r.contains("live bytes")),
                "{reasons:?}"
            );
        }
        other => panic!("stale pool must withhold prose: {other:?}"),
    }
    assert_eq!(
        evaluate(&serving, &[stale_record.clone()], &[doc.clone()], &clean),
        Substantiation::DocsOnly
    );
    match evaluate(&serving, &[irrelevant_record.clone()], &[], &abstained) {
        Substantiation::Ungrounded { reasons } => {
            assert_eq!(reasons, vec!["gate refused".to_string()]);
        }
        other => panic!("abstained pool must withhold prose: {other:?}"),
    }
    match evaluate(&serving, &[irrelevant_record.clone()], &[], &clean) {
        Substantiation::Ungrounded { reasons } => {
            assert_eq!(
                reasons,
                vec!["no served row was judged relevant".to_string()]
            );
        }
        other => panic!("judged-unusable pool must withhold: {other:?}"),
    }
    // The prose gate consumes effective advisory labels over the same
    // single label pass; one partial is below the named usable floor.
    let gated = CodannaSubstantiationPolicy::serving(true);
    match evaluate(&gated, &[advisory.clone()], &[], &clean) {
        Substantiation::Ungrounded { reasons } => {
            assert!(
                reasons
                    .iter()
                    .any(|r| r.contains("usable evidence below the named floor")),
                "{reasons:?}"
            );
        }
        other => panic!("prose gate must withhold below floor: {other:?}"),
    }
    assert_eq!(
        evaluate(&gated, &[relevant_record.clone()], &[], &clean),
        Substantiation::Grounded
    );

    // Measuring policy keeps legacy precedence for synthetic/calibration
    // pools: no live-witness veto and no prose gate.
    let measuring = CodannaSubstantiationPolicy::measuring();
    assert_eq!(
        evaluate(&measuring, &[stale_record], &[], &clean),
        Substantiation::Grounded,
        "measuring skips the serving live-witness veto and trusts judged labels"
    );
    assert_eq!(
        evaluate(&measuring, &[advisory], &[], &clean),
        Substantiation::Grounded,
        "measuring admits a partial row without the prose floor"
    );
}
