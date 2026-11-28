use codanna::query::{
    DEFAULT_VECTOR_RANK_FLOOR, RRF_K, RecallHit, Rung, apply_rank_floor, recall_with, rrf_fuse,
};
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

fn hit(id: &str, score: f32) -> RecallHit {
    RecallHit {
        id: id.to_string(),
        score,
    }
}

#[test]
fn decision_ladder_precise_suppresses_later_rungs() {
    let phrase_ran = Arc::new(AtomicBool::new(false));
    let vector_ran = Arc::new(AtomicBool::new(false));
    let (hits, audit) = recall_with(
        vec![hit("a", 1.0)],
        {
            let flag = Arc::clone(&phrase_ran);
            move || {
                flag.store(true, Ordering::SeqCst);
                vec![hit("b", 0.9)]
            }
        },
        {
            let flag = Arc::clone(&vector_ran);
            move || {
                flag.store(true, Ordering::SeqCst);
                vec![hit("c", 0.8)]
            }
        },
    );
    assert_eq!(hits, vec![hit("a", 1.0)]);
    assert!(!phrase_ran.load(Ordering::SeqCst));
    assert!(!vector_ran.load(Ordering::SeqCst));
    assert_eq!(audit.attempted, vec![Rung::Precise]);
    assert_eq!(audit.fired, Some(Rung::Precise));
    assert_eq!(audit.suppressed, vec![Rung::Phrase, Rung::Vector]);
    assert!(!audit.abstained());
}

#[test]
fn decision_ladder_phrase_fires_when_precise_empty() {
    let (hits, audit) = recall_with(
        vec![],
        || vec![hit("b", 0.9)],
        || panic!("vector must stay suppressed"),
    );
    assert_eq!(hits, vec![hit("b", 0.9)]);
    assert_eq!(audit.attempted, vec![Rung::Precise, Rung::Phrase]);
    assert_eq!(audit.fired, Some(Rung::Phrase));
    assert_eq!(audit.suppressed, vec![Rung::Vector]);
}

#[test]
fn decision_ladder_vector_fires_last_and_abstains_when_dry() {
    let (hits, audit) = recall_with(vec![], Vec::new, || vec![hit("c", 0.4)]);
    assert_eq!(hits, vec![hit("c", 0.4)]);
    assert_eq!(audit.fired, Some(Rung::Vector));
    assert!(audit.suppressed.is_empty());
    let (empty, audit) =
        recall_with(Vec::new(), Vec::new, Vec::new);
    assert!(empty.is_empty());
    assert!(audit.abstained());
    assert_eq!(
        audit.attempted,
        vec![Rung::Precise, Rung::Phrase, Rung::Vector]
    );
}

#[test]
fn decision_ladder_rrf_deterministic_across_orders() {
    let a = rrf_fuse(&[vec!["x".to_string(), "y".to_string()], vec!["y".to_string()]]);
    let b = rrf_fuse(&[vec!["y".to_string()], vec!["x".to_string(), "y".to_string()]]);
    assert_eq!(a, b, "identical multisets fuse bitwise identically");
    // Hand-computed: x = 1/61, y = 1/62 + 1/61.
    let expected_y = (1.0 / (RRF_K + 2.0) + 1.0 / (RRF_K + 1.0)) as f32;
    let expected_x = (1.0 / (RRF_K + 1.0)) as f32;
    assert_eq!(a[0].0, "y");
    assert!((a[0].1 - expected_y).abs() < 1e-6);
    assert_eq!(a[1].0, "x");
    assert!((a[1].1 - expected_x).abs() < 1e-6);
}

#[test]
fn decision_ladder_rrf_ties_break_by_id() {
    // Mirrored lists tie every id; order must fall back to id-asc.
    let out = rrf_fuse(&[vec!["b".to_string(), "a".to_string()], vec![
        "a".to_string(),
        "b".to_string(),
    ]]);
    assert_eq!(out.len(), 2);
    assert!((out[0].1 - out[1].1).abs() < 1e-9);
    assert_eq!(out[0].0, "a");
    assert_eq!(out[1].0, "b");
}

#[test]
fn decision_ladder_rank_floor_drops_backed_deep_votes() {
    let lexical: HashSet<String> = ["s1".to_string()].into_iter().collect();
    let mut vector: Vec<String> = (2..=60).map(|i| format!("s{i}")).collect();
    vector.push("s1".to_string());
    let dropped = apply_rank_floor(&vector, &lexical, DEFAULT_VECTOR_RANK_FLOOR);
    assert_eq!(dropped, vec!["s1".to_string()]);
    let kept = apply_rank_floor(&vector, &HashSet::new(), DEFAULT_VECTOR_RANK_FLOOR);
    assert!(kept.is_empty(), "unbacked deep votes stay decisive");
    let shallow: Vec<String> = vec!["s1".to_string(), "s2".to_string()];
    assert!(apply_rank_floor(&shallow, &lexical, DEFAULT_VECTOR_RANK_FLOOR).is_empty());
}

#[test]
fn decision_ladder_search_and_requires_every_term() {
    use codanna::storage::DocumentIndex;
    let dir = tempfile::tempdir().expect("tempdir");
    let settings = codanna::config::Settings::default();
    let index = DocumentIndex::new(dir.path(), &settings).expect("index builds");
    index.start_batch().expect("batch starts");
    let sym = codanna::Symbol::new(
        codanna::SymbolId::new(1).expect("id"),
        "parse_json",
        codanna::SymbolKind::Function,
        codanna::FileId::new(1).expect("file"),
        codanna::Range::new(42, 5, 50, 0),
    )
    .with_doc("Parse JSON string into a Value")
    .with_visibility(codanna::Visibility::Public)
    .with_scope(codanna::ScopeContext::Module);
    index.add_document(&sym, "src/parser.rs").expect("doc added");
    index.commit_batch().expect("batch commits");

    let both = vec!["parse".to_string(), "json".to_string()];
    let hits = index.search_and(&both, 10, None, None, None).expect("and runs");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].name, "parse_json");
    let missing = vec!["parse".to_string(), "zzzqqq".to_string()];
    assert!(index.search_and(&missing, 10, None, None, None).expect("and runs").is_empty());
    let empty: Vec<String> = Vec::new();
    assert!(index.search_and(&empty, 10, None, None, None).expect("and runs").is_empty());
}

#[test]
fn decision_ladder_shadow_serves_bytes_identical() {
    use codanna::config::Settings;
    let dir = tempfile::tempdir().expect("tempdir");
    let make = |recall: codanna::config::RecallConfig| {
        let settings = Settings {
            index_path: dir.path().join("index"),
            workspace_root: None,
            recall,
            ..Default::default()
        };
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
            .expect("facade builds")
    };
    let on = make(Default::default());
    let off = make(codanna::config::RecallConfig {
        enabled: false,
        ..Default::default()
    });
    for query in ["authenticate", "symbol_id:42", "how does login work"] {
        let a = on.search(query, 5, None, None, None);
        let b = off.search(query, 5, None, None, None);
        assert_eq!(format!("{a:?}"), format!("{b:?}"), "shadow changes nothing: {query}");
    }
}
