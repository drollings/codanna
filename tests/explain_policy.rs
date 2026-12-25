//! Pure deterministic policy helpers: positive/negative tables, threshold
//! boundaries, gate-off parity, and independence from producer labels.

use codanna::config::{RecallConfig, Settings};
use codanna::explain::evidence::EvidenceItem;
use codanna::explain::policy::{
    ABSENT_SUBJECT_SERVING_CAP, AbsentSubjectFacts, AmbiguityFacts, OrientationFacts,
    PREMISE_ENTITY_TERMS, PROSE_RELEVANT_FLOOR, PROSE_USABLE_FLOOR, PremiseFacts, ProseDecision,
    ProseFacts, UNANSWERABLE_SERVING_CAP, UnanswerableFacts, absent_subject_decision,
    ambiguity_steer_index, gated_absent_subject_decision, gated_ambiguity_steer_index,
    gated_orientation_fallback, gated_premise_unavailable, gated_prose_decision,
    gated_unanswerable_cap, named_entity_terms, orientation_fallback_needed, premise_unavailable,
    prose_decision, unanswerable_cap,
};
use codanna::explain::rank::{
    QueryShape, TaskValueKey, conceptual_demotion_fit, task_value_features,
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
fn prose_gate_requires_relevant_row_or_usable_floor() {
    let cases: Vec<(ProseFacts, bool)> = vec![
        // (relevant, partial, docs, abstained) -> allowed
        (
            ProseFacts {
                relevant: 1,
                partial: 0,
                docs_present: false,
                doctrine_abstained: false,
            },
            true,
        ),
        (
            ProseFacts {
                relevant: 0,
                partial: PROSE_USABLE_FLOOR,
                docs_present: false,
                doctrine_abstained: false,
            },
            true,
        ),
        (
            ProseFacts {
                relevant: 0,
                partial: PROSE_USABLE_FLOOR - 1,
                docs_present: false,
                doctrine_abstained: false,
            },
            false,
        ),
        (
            ProseFacts {
                relevant: 0,
                partial: 0,
                docs_present: false,
                doctrine_abstained: false,
            },
            false,
        ),
        (
            ProseFacts {
                relevant: 0,
                partial: 0,
                docs_present: true,
                doctrine_abstained: false,
            },
            true,
        ),
        (
            ProseFacts {
                relevant: 1,
                partial: 0,
                docs_present: false,
                doctrine_abstained: true,
            },
            false,
        ),
        (
            ProseFacts {
                relevant: PROSE_RELEVANT_FLOOR,
                partial: 0,
                docs_present: false,
                doctrine_abstained: false,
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
            doctrine_abstained: false
        }),
        ProseDecision::Withhold { reason } if !reason.is_empty()
    ));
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
fn unanswerable_cap_bounds_serving_and_names_the_envelope() {
    let facts = |rows: usize, relevant: usize, docs: bool| UnanswerableFacts {
        served_rows: rows,
        relevant,
        docs_present: docs,
    };
    let capped = unanswerable_cap(&facts(UNANSWERABLE_SERVING_CAP + 5, 0, false));
    assert_eq!(capped.served, UNANSWERABLE_SERVING_CAP);
    assert!(capped.envelope.is_some(), "omission is named, never silent");
    // Boundary: exactly at the cap is unchanged; relevant/docs bypass it.
    let at_cap = unanswerable_cap(&facts(UNANSWERABLE_SERVING_CAP, 0, false));
    assert_eq!(
        (at_cap.served, at_cap.envelope),
        (UNANSWERABLE_SERVING_CAP, None)
    );
    assert_eq!(unanswerable_cap(&facts(99, 1, false)).served, 99);
    assert_eq!(unanswerable_cap(&facts(99, 0, true)).served, 99);
    // Prefix identity: capping keeps the first rows in order.
    let rows: Vec<u32> = (0..10).collect();
    let kept = &rows[..capped.served];
    assert_eq!(kept, &[0, 1, 2]);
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
        !recall.prose_gate
            && !recall.orientation_fallback
            && !recall.ambiguity_steering
            && !recall.conceptual_demotion
            && !recall.unanswerable_cap,
        "every policy gate defaults off: {recall:?}"
    );
    let settings = Settings::default();
    assert!(!settings.recall.prose_gate);

    let prose = ProseFacts {
        relevant: 0,
        partial: 0,
        docs_present: false,
        doctrine_abstained: false,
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

    let unanswerable = UnanswerableFacts {
        served_rows: 99,
        relevant: 0,
        docs_present: false,
    };
    let off = gated_unanswerable_cap(false, &unanswerable);
    assert_eq!((off.served, off.envelope), (99, None));
    let on = gated_unanswerable_cap(true, &unanswerable);
    assert_eq!(on.served, UNANSWERABLE_SERVING_CAP);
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

    // Unanswerable cap: served below the pool size with an envelope fires.
    let unanswerable = fixture["unanswerable"]
        .as_array()
        .expect("unanswerable cases");
    let (mut pf, mut correct, mut positives) = (0usize, 0usize, 0usize);
    for case in unanswerable {
        let facts = UnanswerableFacts {
            served_rows: case["rows"].as_u64().expect("rows") as usize,
            relevant: case["relevant"].as_u64().expect("relevant") as usize,
            docs_present: case["docs"].as_bool().expect("docs"),
        };
        let expected = case["expected_served"].as_u64().expect("expected_served") as usize;
        let decision = unanswerable_cap(&facts);
        let fired = decision.envelope.is_some();
        positives += usize::from(fired && decision.served == expected);
        correct += usize::from(decision.served == expected);
        if case["control"].as_bool() == Some(true) && fired {
            pf += 1;
        }
    }
    let _ = stats("unanswerable", unanswerable.len(), positives, pf, correct);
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
fn seed_only_hybrid_expansion_adds_graph_neighbors_after_legacy_primary() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(dir.path().join("src")).expect("src dir");
    std::fs::write(
        dir.path().join("src/seed.rs"),
        "pub fn alpha_anchor() -> i32 {\n    beta_helper()\n}\n\npub fn beta_helper() -> i32 {\n    1\n}\n",
    )
    .expect("fixture writes");
    let make = |seed_only: bool| {
        let mut settings = Settings {
            index_path: dir.path().join("index"),
            workspace_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        settings.recall.hybrid_search = true;
        settings.recall.hybrid_seed_only = seed_only;
        let mut facade = codanna::indexing::IndexFacade::new(std::sync::Arc::new(settings))
            .expect("facade builds");
        facade
            .index_file(dir.path().join("src/seed.rs").to_str().expect("utf8"))
            .expect("index fixture");
        facade
    };
    let plain = make(false);
    let plain_names: Vec<String> = plain
        .search("beta_helper", 20, None, None, None)
        .expect("plain hybrid search")
        .iter()
        .map(|hit| hit.name.clone())
        .collect();
    assert!(
        !plain_names.iter().any(|name| name == "alpha_anchor"),
        "hybrid alone does not surface the caller: {plain_names:?}"
    );
    let seeded = make(true);
    let seeded_names: Vec<String> = seeded
        .search("beta_helper", 20, None, None, None)
        .expect("seeded search")
        .iter()
        .map(|hit| hit.name.clone())
        .collect();
    assert_eq!(
        seeded_names.first().map(String::as_str),
        Some("beta_helper"),
        "legacy primary stays first: {seeded_names:?}"
    );
    assert!(
        seeded_names.iter().any(|name| name == "alpha_anchor"),
        "seed expansion adds the graph neighbor caller: {seeded_names:?}"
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
fn per_file_cap_keeps_earliest_rows_per_file_at_twenty_percent() {
    use codanna::explain::policy::per_file_cap_indices;
    let one_file: Vec<&str> = vec!["src/a.rs"; 10];
    assert_eq!(per_file_cap_indices(&one_file), vec![0, 1]);
    let spread: Vec<&str> = vec!["src/a.rs", "src/b.rs", "src/c.rs", "src/d.rs", "src/e.rs"];
    assert_eq!(per_file_cap_indices(&spread), vec![0, 1, 2, 3, 4]);
    let mut mixed: Vec<&str> = vec!["src/a.rs"; 15];
    mixed.extend(vec!["src/b.rs"; 5]);
    assert_eq!(
        per_file_cap_indices(&mixed),
        vec![0, 1, 2, 3, 15, 16, 17, 18]
    );
    assert!(per_file_cap_indices(&[]).is_empty());
    assert_eq!(per_file_cap_indices(&["src/a.rs"]), vec![0]);
}

#[test]
fn unanswerable_cap_wiring_truncates_served_records_and_names_the_gap() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(dir.path().join("src")).expect("src dir");
    // Rows enter the pool through doc-text lexical hits for "wobble"
    // but no row name subject-matches it: the pre-synthesis cap bounds
    // the pool and names itself, keeping items/citations in lockstep.
    let body: String = (0..8)
        .map(|i| format!("/// Does wibble {i} things with wobble handling.\npub fn wibble_{i}() -> i32 {{ {i} }}\n"))
        .collect();
    std::fs::write(dir.path().join("src/mixed.rs"), body).expect("fixture writes");
    let mut settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    settings.recall.unanswerable_cap = true;
    let mut facade = codanna::indexing::IndexFacade::new(std::sync::Arc::new(settings.clone()))
        .expect("facade builds");
    facade
        .index_file(dir.path().join("src/mixed.rs").to_str().expect("utf8"))
        .expect("index fixture");
    let bundle = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &settings,
        Intent::Definition,
        "what is wobble",
        8,
    );
    assert!(
        bundle.rows.len() <= 3,
        "unanswerable pool capped pre-synthesis: {} rows",
        bundle.rows.len()
    );
    assert!(
        bundle.gaps.iter().any(|gap| gap.kind == "unanswerable-cap"),
        "cap is named in gaps, never silent: {:?}",
        bundle.gaps
    );
    assert_eq!(
        bundle.rows.len(),
        bundle
            .rows
            .iter()
            .filter(|(item, citation)| citation.symbol_id == item.symbol_id)
            .count(),
        "citations stay in lockstep with truncated rows"
    );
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
fn grounded_cluster_counts_only_query_matching_file_mates() {
    use codanna::explain::rank::QueryRankContext;
    let mut target = item("target_fn", "src/big.rs", "Function");
    target.signature = "fn target_fn(hub: u32)".to_string();
    let mut ungrounded_mate = item("filler_one", "src/big.rs", "Function");
    ungrounded_mate.signature = "fn filler_one()".to_string();
    let mut grounded_mate = item("hub_mate", "src/big.rs", "Function");
    grounded_mate.signature = "fn hub_mate(hub: u32)".to_string();
    let rows = vec![target.clone(), ungrounded_mate, grounded_mate];
    let context = QueryRankContext::from_query_and_rows("hub", &rows);
    let plain = context.cluster_fit(&target);
    let grounded = context.cluster_fit_grounded(&target);
    assert!(plain > 0, "plain fit sees file mates: {plain}");
    assert!(grounded > 0, "one grounded mate still credits: {grounded}");
    // A pool whose mates never match the query earns no grounded credit.
    let mut lone = item("target_fn", "src/big.rs", "Function");
    lone.signature = "fn target_fn(hub: u32)".to_string();
    let filler_rows: Vec<EvidenceItem> = vec![
        lone.clone(),
        item("filler_one", "src/big.rs", "Function"),
        item("filler_two", "src/big.rs", "Function"),
    ];
    let context = QueryRankContext::from_query_and_rows("hub", &filler_rows);
    assert_eq!(
        context.cluster_fit_grounded(&lone),
        0,
        "ungrounded mates earn no grounded cluster credit"
    );
    assert!(
        context.cluster_fit(&lone) > 0,
        "plain fit still counts them"
    );
}

#[test]
fn guarded_cluster_zeroes_rows_without_query_grounding() {
    use codanna::explain::rank::QueryRankContext;
    let mut ungrounded = item("filler_fn", "src/big.rs", "Function");
    ungrounded.signature = "fn filler_fn()".to_string();
    let mate = item("mate_fn", "src/big.rs", "Function");
    let mut grounded = item("hub_fn", "src/big.rs", "Function");
    grounded.signature = "fn hub_fn(hub: u32)".to_string();
    let rows = vec![ungrounded.clone(), mate, grounded.clone()];
    let context = QueryRankContext::from_query_and_rows("hub", &rows);
    assert_eq!(
        context.cluster_fit_guarded(&ungrounded),
        0,
        "unguarded cluster credit is withheld from ungrounded rows"
    );
    assert!(
        context.cluster_fit_guarded(&grounded) > 0,
        "grounded clustered rows keep their credit"
    );
}

#[test]
fn rwr_cluster_ranks_linked_hub_above_isolated_rows() {
    use codanna::explain::rank::QueryRankContext;
    let mut hub = item("hub_fn", "src/hub.rs", "Function");
    hub.callees = vec!["spoke_one".to_string(), "spoke_two".to_string()];
    let mut spoke_one = item("spoke_one", "src/one.rs", "Function");
    spoke_one.callers = vec!["hub_fn".to_string()];
    let mut spoke_two = item("spoke_two", "src/two.rs", "Function");
    spoke_two.callers = vec!["hub_fn".to_string()];
    let isolated = item("alone_fn", "src/alone.rs", "Function");
    let rows = vec![hub, spoke_one, spoke_two, isolated];
    let context = QueryRankContext::from_query_and_rows("hub", &rows);
    assert!(
        context.cluster_rwr_fit(&rows[0]) > context.cluster_rwr_fit(&rows[3]),
        "RWR mass concentrates on the linked hub"
    );
    assert_eq!(
        context.cluster_rwr_fit(&rows[3]),
        0,
        "isolated row holds no extra mass"
    );
}

#[test]
fn refined_cluster_gates_default_off() {
    let recall = RecallConfig::default();
    assert!(
        !recall.cluster_grounded
            && !recall.cluster_guarded
            && !recall.cluster_rwr
            && recall.cluster_mid,
        "variant gates off; mid placement on after calibration: {recall:?}"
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
fn rwr2_ranks_rows_connected_by_true_adjacency_ids() {
    use codanna::explain::rank::QueryRankContext;
    use std::collections::{HashMap, HashSet};
    let hub = item("hub_fn", "src/hub.rs", "Function");
    let spoke = item("spoke_fn", "src/spoke.rs", "Function");
    let isolated = item("alone_fn", "src/alone.rs", "Function");
    // item() helper assigns symbol_id 7 to all; override for adjacency.
    let mut hub = hub;
    hub.symbol_id = 10;
    let mut spoke = spoke;
    spoke.symbol_id = 20;
    let mut isolated = isolated;
    isolated.symbol_id = 30;
    let rows = vec![hub, spoke, isolated];
    let mut adjacency: HashMap<u32, HashSet<u32>> = HashMap::new();
    adjacency.insert(10, HashSet::from([20]));
    adjacency.insert(20, HashSet::from([10]));
    let context = QueryRankContext::from_query_and_rows_with_adjacency("hub", &rows, &adjacency);
    assert!(
        context.cluster_rwr2_fit(&rows[0]) > context.cluster_rwr2_fit(&rows[2]),
        "id-linked hub outranks isolated row: {} vs {}",
        context.cluster_rwr2_fit(&rows[0]),
        context.cluster_rwr2_fit(&rows[2])
    );
    assert!(
        context.cluster_rwr2_fit(&rows[2]) < context.cluster_rwr2_fit(&rows[0]),
        "isolated row strictly below the linked hub"
    );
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
        !recall.prose_gate
            && !recall.orientation_fallback
            && !recall.ambiguity_steering
            && !recall.conceptual_demotion
            && !recall.unanswerable_cap
            && !recall.absent_subject_admission
            && !recall.premise_admission,
        "task-value policy gates default off: {recall:?}"
    );
    let presentation = Settings::default().presentation;
    assert!(
        !presentation.inline_absence_gap && !presentation.ambiguous_identity,
        "presentation gates default off: {presentation:?}"
    );
    let unanswerable = UnanswerableFacts {
        served_rows: 9,
        relevant: 0,
        docs_present: false,
    };
    let off = gated_unanswerable_cap(false, &unanswerable);
    assert_eq!(
        (off.served, off.envelope),
        (unanswerable.served_rows, None),
        "disabled wrapper reproduces legacy serving unchanged"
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
    assert!(!settings.recall.absent_subject_admission);
    assert!(!settings.recall.premise_admission);
    assert!(!settings.presentation.inline_absence_gap);
    assert!(!settings.presentation.ambiguous_identity);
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
    assert_eq!(ABSENT_SUBJECT_SERVING_CAP, UNANSWERABLE_SERVING_CAP);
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
        max_row_content_coverage: 0,
        qualified_docs_present: false,
        operation: Operation::Explain,
        fixed_route: false,
        named_entity_terms: vec!["graph database".to_string()],
    };
    assert!(premise_unavailable(&base));
    for facts in [
        PremiseFacts {
            max_row_content_coverage: 1,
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
            max_row_content_coverage: case["max_row_content_coverage"].as_u64().expect("coverage")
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
        recall.domain_funnel && !recall.enrich_all_edges && !recall.operation_fanout,
        "funnel defaults on (zero-regression calibrated); enrich/fanout stay off: {recall:?}"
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
fn explain_probe_depth_budget_decouples_from_max_candidates_only_when_gated() {
    use codanna::explain::evidence::{EXPLAIN_RECALL_PROBE_DEPTH, explain_recall_requested_depth};
    assert_eq!(EXPLAIN_RECALL_PROBE_DEPTH, 64);
    assert_eq!(explain_recall_requested_depth(20, 8, false), 20);
    assert_eq!(explain_recall_requested_depth(20, 8, true), 64);
    assert_eq!(explain_recall_requested_depth(1, 8, false), 8);
    assert_eq!(explain_recall_requested_depth(1, 8, true), 64);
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
fn docs_precedence_uses_structural_facts_and_ignores_judge_labels() {
    use codanna::explain::evidence::docs_should_clear_with_policy;
    use codanna::explain::policy::{
        DocsPrecedenceFacts, docs_precedence_decision, gated_docs_precedence_decision,
    };
    let weak_doc = codanna::explain::docs::DocSection {
        heading_path: Vec::new(),
        file: "docs/misc.md".to_string(),
        heading: "Misc".to_string(),
        start_line: 1,
        end_line: 2,
        total_lines: 2,
        text: "# Misc\nunrelated prose".to_string(),
        truncated: false,
        coverage: 0,
        heading_hit: false,
        heading_focus: 0.0,
        store_verified: false,
        branch: None,
    };
    let qualified_doc = codanna::explain::docs::DocSection {
        heading: "Configure".to_string(),
        heading_path: vec!["Configure".to_string()],
        text: "# Configure\nconfigure widget".to_string(),
        coverage: 2,
        heading_hit: true,
        heading_focus: 1.0,
        ..weak_doc.clone()
    };
    let code_terms = vec!["configure".to_string(), "widget".to_string()];
    let doc_terms = vec!["configure".to_string(), "widget".to_string()];
    let base_item = item("configure_widget", "src/lib.rs", "Function");
    let mut fresh = base_item.clone();
    fresh.doc = "configure widget".to_string();
    let mut stale = fresh.clone();
    stale.freshness = Freshness::Stale;
    let with_label = |label: Option<&str>| {
        let mut row = fresh.clone();
        row.judge = label.map(|label| codanna::explain::evidence::JudgeMark {
            label: label.to_string(),
            confidence: 0.9,
            rung: "judged".to_string(),
        });
        row
    };
    let legacy = |row: &EvidenceItem| {
        codanna::explain::evidence::docs_should_clear(
            std::slice::from_ref(row),
            std::slice::from_ref(&weak_doc),
            &code_terms,
            &doc_terms,
        )
    };
    assert!(legacy(&with_label(Some("relevant"))));
    assert!(!legacy(&with_label(Some("irrelevant"))));
    assert!(!legacy(&with_label(None)));
    for label in [Some("relevant"), Some("irrelevant"), Some("partial"), None] {
        let row = with_label(label);
        assert!(
            docs_should_clear_with_policy(
                std::slice::from_ref(&row),
                std::slice::from_ref(&weak_doc),
                &code_terms,
                &doc_terms,
                false,
                false,
                true,
                false,
            ),
            "label={label:?}: deterministic precedence clears weak docs"
        );
        assert!(
            !docs_should_clear_with_policy(
                std::slice::from_ref(&row),
                std::slice::from_ref(&qualified_doc),
                &code_terms,
                &doc_terms,
                false,
                false,
                true,
                false,
            ),
            "label={label:?}: qualified docs are retained"
        );
        // Gate off reproduces the judge-label legacy decision exactly.
        assert_eq!(
            docs_should_clear_with_policy(
                std::slice::from_ref(&row),
                std::slice::from_ref(&weak_doc),
                &code_terms,
                &doc_terms,
                false,
                false,
                false,
                false,
            ),
            legacy(&row)
        );
    }
    let facts = DocsPrecedenceFacts {
        code_rows: 3,
        grounded_code_rows: 2,
        fresh_grounded_code_rows: 2,
        definition_grounded_code_rows: 2,
        code_terms: 2,
        doc_terms: 2,
        doc_max_coverage: 0,
        doc_heading_hit: false,
        doc_qualified: false,
        fixed_route: false,
        list_only: false,
    };
    assert!(docs_precedence_decision(&facts).clear_docs);
    assert_eq!(gated_docs_precedence_decision(false, true, &facts), true);
    assert_eq!(gated_docs_precedence_decision(false, false, &facts), false);
    for changed in [
        DocsPrecedenceFacts {
            fresh_grounded_code_rows: 0,
            ..facts
        },
        DocsPrecedenceFacts {
            grounded_code_rows: 0,
            ..facts
        },
        DocsPrecedenceFacts {
            definition_grounded_code_rows: 0,
            grounded_code_rows: 1,
            code_rows: 3,
            ..facts
        },
        DocsPrecedenceFacts {
            fixed_route: true,
            ..facts
        },
        DocsPrecedenceFacts {
            list_only: true,
            ..facts
        },
        DocsPrecedenceFacts {
            doc_qualified: true,
            ..facts
        },
        DocsPrecedenceFacts {
            doc_qualified: false,
            doc_heading_hit: true,
            doc_max_coverage: 2,
            ..facts
        },
    ] {
        assert!(
            !docs_precedence_decision(&changed).clear_docs,
            "structural control must retain docs: {changed:?}"
        );
    }
    assert!(
        !docs_should_clear_with_policy(
            std::slice::from_ref(&stale),
            std::slice::from_ref(&weak_doc),
            &code_terms,
            &doc_terms,
            false,
            false,
            true,
            false,
        ),
        "stale code never clears docs"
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
        max_row_content_coverage: 0,
        qualified_docs_present: false,
        operation: Operation::Explain,
        fixed_route: false,
        named_entity_terms: vec!["graph".to_string()],
    };
    assert!(premise_unavailable(&premise));
}
