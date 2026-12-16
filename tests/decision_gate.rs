use codanna::query::{
    GatePolicy, GroundedHit, Rung, apply_gate, grounded_atoms, is_exact_id_query,
    significant_terms, subject_coverage, term_floor,
};

fn hit(name: &str, content: &str, doc: &str, vector_score: Option<f32>) -> GroundedHit {
    GroundedHit {
        id: name.to_string(),
        name: name.to_string(),
        content: content.to_string(),
        doc: doc.to_string(),
        vector_score,
        edge_names: Vec::new(),
    }
}

fn open_policy() -> GatePolicy {
    GatePolicy {
        fail_open: true,
        strict: false,
    }
}

fn strict_policy() -> GatePolicy {
    GatePolicy {
        fail_open: false,
        strict: true,
    }
}

#[test]
fn decision_gate_term_floor_half_clamped() {
    assert_eq!(term_floor(&[]), 0);
    assert_eq!(term_floor(&["a".to_string()]), 1);
    assert_eq!(term_floor(&["a".to_string(), "b".to_string()]), 1);
    assert_eq!(
        term_floor(
            &["a", "b", "c", "d"]
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
        ),
        2
    );
    let six: Vec<String> = ["a", "b", "c", "d", "e", "f"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert_eq!(term_floor(&six), 3);
    let ten: Vec<String> = (0..10).map(|i| format!("t{i}")).collect();
    assert_eq!(term_floor(&ten), 3);
}

#[test]
fn decision_gate_grounding_uses_camel_subtokens() {
    let terms = significant_terms("authenticate user session");
    let grounded = hit("authenticate_user", "", "", None);
    assert_eq!(grounded_atoms(&terms, &grounded), 2);
    let partial = hit("authenticate_helper", "", "", None);
    assert_eq!(grounded_atoms(&terms, &partial), 1);
    let bare = hit("widget", "fn widget()", "", None);
    assert_eq!(grounded_atoms(&terms, &bare), 0);
}

#[test]
fn decision_gate_margin_drops_far_vector_only() {
    // Floor 1 (two terms); all rows ground it, margin decides the vector row.
    let terms = vec!["authenticate".to_string(), "user".to_string()];
    let hits = vec![
        hit("authenticate_user", "", "", None),
        hit("authenticate_helper", "", "", Some(0.5)),
        hit("user_manager", "", "", Some(0.8)),
    ];
    let decision = apply_gate(&hits, &terms, 0.2, &strict_policy(), &[Rung::Vector]);
    // best 0.8, floor 0.6: middle vector row drops, best and lexical keep.
    assert_eq!(decision.kept, vec![0, 2]);
    assert_eq!(decision.dropped, vec![1]);
    assert!(!decision.would_abstain);
}

#[test]
fn decision_gate_best_vector_hit_immune() {
    let terms = vec!["authenticate".to_string(), "user".to_string()];
    let hits = vec![hit("user_manager", "", "", Some(0.9))];
    let decision = apply_gate(&hits, &terms, 0.2, &strict_policy(), &[Rung::Vector]);
    assert_eq!(decision.kept, vec![0]);
}

#[test]
fn decision_gate_shadow_keeps_all_with_tallies() {
    let terms = vec!["zzz".to_string(), "qqq".to_string()];
    let hits = vec![hit("aaa", "", "", None), hit("bbb", "", "", None)];
    let decision = apply_gate(&hits, &terms, 0.2, &open_policy(), &[Rung::Precise]);
    assert_eq!(decision.kept, vec![0, 1]);
    assert_eq!(decision.dropped, vec![0, 1]);
    assert!(decision.grounded_counts.iter().all(|c| *c == 0));
}

#[test]
fn decision_gate_naming_zero_abstains_with_reasons() {
    // Content grounds the floor, but no row names the subject.
    let terms = vec!["parse".to_string(), "json".to_string()];
    let hits = vec![hit("helper", "parse json payload here", "", None)];
    let shadow = apply_gate(&hits, &terms, 0.2, &open_policy(), &[Rung::Precise]);
    assert_eq!(shadow.kept, vec![0]);
    assert!(shadow.would_abstain, "shadow tallies the refusal");
    assert!(shadow.abstain_reasons.iter().any(|r| r.contains("subject")));
    assert!(
        shadow
            .abstain_reasons
            .iter()
            .any(|r| r.contains("attempted"))
    );
    let strict = apply_gate(&hits, &terms, 0.2, &strict_policy(), &[Rung::Precise]);
    assert!(strict.kept.is_empty());
    assert!(strict.would_abstain);
}

#[test]
fn decision_gate_filler_subject_falls_through() {
    assert_eq!(subject_coverage(&[], &[&hit("a", "", "", None)]), 1.0);
    assert_eq!(subject_coverage(&["x".to_string()], &[]), 1.0);
}

#[test]
fn decision_gate_exact_paths_bypass() {
    assert!(is_exact_id_query("symbol_id:42"));
    assert!(is_exact_id_query("  symbol_id:7  "));
    assert!(!is_exact_id_query("parse json output"));
    assert!(!is_exact_id_query(""));
}

#[test]
fn decision_gate_shadow_serves_bytes_identical() {
    use codanna::config::Settings;
    let dir = tempfile::tempdir().expect("tempdir");
    let make = |gate: bool| {
        let recall = codanna::config::RecallConfig {
            gate,
            ..Default::default()
        };
        let settings = Settings {
            index_path: dir.path().join("index"),
            workspace_root: None,
            recall,
            ..Default::default()
        };
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
            .expect("facade builds")
    };
    let on = make(true);
    let off = make(false);
    for query in ["authenticate", "symbol_id:42", "how does login work"] {
        let a = on.search(query, 5, None, None, None);
        let b = off.search(query, 5, None, None, None);
        assert_eq!(
            format!("{a:?}"),
            format!("{b:?}"),
            "shadow changes nothing: {query}"
        );
        let a = on.semantic_search_docs(query, 5);
        let b = off.semantic_search_docs(query, 5);
        assert_eq!(
            format!("{a:?}"),
            format!("{b:?}"),
            "degraded path identical: {query}"
        );
    }
}
