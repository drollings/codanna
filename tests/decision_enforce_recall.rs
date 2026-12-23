use codanna::query::{DEMOTED_MARKER, GroundedHit, Rung, enforce_ranking};

fn terms() -> Vec<String> {
    vec!["parse".to_string(), "json".to_string()]
}

fn hit(name: &str, content: &str, vector: Option<f32>) -> GroundedHit {
    GroundedHit {
        id: name.to_string(),
        name: name.to_string(),
        content: content.to_string(),
        doc: String::new(),
        vector_score: vector,
        edge_names: Vec::new(),
    }
}

fn fixture() -> Vec<GroundedHit> {
    vec![
        hit("parse_json", "fn parse_json parses input", None),
        hit("helper", "parse json payload here", None),
        hit("zzz", "nothing relevant", None),
        hit("json_tail", "json tail here", None),
    ]
}

#[test]
fn decision_enforce_recall_demote_before_drop() {
    let hits = vec![
        hit("parse_json", "fn parse_json parses input", None),
        hit("helper", "parse json payload here", None),
        hit("zzz", "nothing relevant", None),
    ];
    let out = enforce_ranking(
        &hits,
        &terms(),
        0.2,
        10,
        &[Rung::Precise],
        &[],
        &[vec![], vec![], vec![]],
        true,
    );
    // Firm first, demoted tail, dropped vanish — input-relative order kept.
    assert_eq!(out.firm, vec![0]);
    assert_eq!(out.demoted, vec![1]);
    assert_eq!(out.dropped, vec![2]);
    assert!(out.unjudged.is_empty());
    assert!(!out.abstained);
    assert_eq!(out.grounded, vec![2, 2, 0]);
    assert!(DEMOTED_MARKER.contains("partial"));
}

#[test]
fn decision_enforce_recall_unwired_serves_all_with_markers() {
    let hits = vec![
        hit("parse_json", "fn parse_json parses input", None),
        hit("helper", "parse json payload here", None),
        hit("zzz", "nothing relevant", None),
    ];
    let out = enforce_ranking(
        &hits,
        &terms(),
        0.2,
        10,
        &[Rung::Precise],
        &[],
        &[vec![], vec![], vec![]],
        false,
    );
    // Drops unwired: everything serves; naming still demotes.
    assert!(!out.abstained);
    assert!(out.dropped.is_empty());
    assert_eq!(out.firm, vec![0]);
    assert_eq!(out.demoted, vec![1, 2]);
    assert!(!out.doctrine_abstained);
}

#[test]
fn decision_enforce_recall_naming_abstains_with_reasons() {
    let hits = vec![
        hit("aaa", "parse json here", None),
        hit("bbb", "json parse there", None),
    ];
    let out = enforce_ranking(
        &hits,
        &terms(),
        0.2,
        10,
        &[Rung::Precise],
        &[],
        &[vec![], vec![]],
        true,
    );
    assert!(out.abstained);
    assert!(out.firm.is_empty());
    assert!(out.reasons.iter().any(|r| r.contains("subject")));
    assert!(out.reasons.iter().any(|r| r.contains("attempted")));
}

#[test]
fn decision_enforce_recall_unjudged_tail_keeps_ladder_order() {
    let hits = fixture();
    let out = enforce_ranking(
        &hits,
        &terms(),
        0.2,
        2,
        &[Rung::Precise],
        &[],
        &[vec![], vec![], vec![], vec![]],
        false,
    );
    // Cap 2 judges the first two; the rest pass at the tail in order.
    assert_eq!(out.firm, vec![0]);
    assert_eq!(out.demoted, vec![1]);
    assert_eq!(out.unjudged, vec![2, 3]);
    assert!(out.dropped.is_empty());
}

#[test]
fn decision_enforce_recall_capability_floats_domain_rows() {
    let hits = vec![
        hit("parse_one", "parse alpha", None),
        hit("parse_two", "parse beta", None),
        hit("parse_indexer", "parse indexing pipeline", None),
    ];
    let row_caps = vec![vec![], vec![], vec!["indexing".to_string()]];
    let out = enforce_ranking(
        &hits,
        &["parse".to_string()],
        0.2,
        2,
        &[Rung::Precise],
        &["indexing".to_string()],
        &row_caps,
        false,
    );
    // Index 2 floats into the judged set despite ladder-last position.
    assert_eq!(out.unjudged, vec![1]);
    assert!(out.firm.contains(&2) || out.demoted.contains(&2));
}

#[test]
fn decision_enforce_recall_naming_helper_mirrors_filter() {
    let named = hit("parse_json", "fn parse_json", None);
    let unnamed = hit("zzz", "unrelated blob", None);
    assert!(codanna::query::row_names_subject(&terms(), &named));
    assert!(!codanna::query::row_names_subject(&terms(), &unnamed));
    assert!(codanna::query::row_names_subject(&[], &unnamed));
}

#[test]
fn decision_enforce_recall_parity_text_json_row_sets() {
    let hits = fixture();
    let out = enforce_ranking(
        &hits,
        &terms(),
        0.2,
        10,
        &[Rung::Precise],
        &[],
        &[vec![], vec![], vec![], vec![]],
        true,
    );
    let text_order: Vec<usize> = out
        .firm
        .iter()
        .chain(out.demoted.iter())
        .chain(out.unjudged.iter())
        .copied()
        .collect();
    let json_value = serde_json::to_value(&text_order).expect("json projection round-trips order");
    let json_order: Vec<usize> = serde_json::from_value(json_value).expect("array of indices");
    assert_eq!(text_order, json_order);
    assert_eq!(text_order, vec![0, 3, 1]);
}

#[test]
fn decision_enforce_recall_report_fields_hold_directly() {
    let hits = fixture();
    let out = enforce_ranking(
        &hits,
        &terms(),
        0.2,
        10,
        &[Rung::Precise, Rung::Phrase],
        &[],
        &[vec![], vec![], vec![], vec![]],
        true,
    );
    assert_eq!(out.firm, vec![0, 3]);
    assert_eq!(out.demoted, vec![1]);
    assert_eq!(out.dropped, vec![2]);
    assert!(out.unjudged.is_empty());
    assert!(!out.abstained);
    assert!(out.reasons.is_empty());
    assert!(!out.doctrine_abstained);
    assert!(out.doctrine_reasons.is_empty());
    assert_eq!(out.grounded, vec![2, 2, 0, 1]);
    assert!(out.stable_json().contains("\"dropped\": [\n    2\n  ]"));
}

#[test]
fn decision_enforce_recall_search_gated_serves_all_when_unenforced() {
    use codanna::config::Settings;
    let dir = tempfile::tempdir().expect("tempdir");
    let make = |enforce: bool| {
        let mut recall = codanna::config::RecallConfig::default();
        if enforce {
            recall.mode = "enforce".to_string();
        }
        let settings = Settings {
            index_path: dir.path().join("index"),
            workspace_root: None,
            recall,
            ..Default::default()
        };
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
            .expect("facade builds")
    };
    let shadow = make(false);
    let enforced = make(true);
    // Empty index: both serve empty; enforced path must not error or abstain loudly.
    let a = shadow
        .search_gated("authenticate", 5, None, None, None)
        .expect("shadow gated");
    let b = enforced
        .search_gated("authenticate", 5, None, None, None)
        .expect("enforced gated");
    assert!(a.kept.is_empty() && a.demoted.is_empty());
    assert!(b.kept.is_empty() && b.demoted.is_empty());
    // Exact-id form bypasses the gate entirely in both modes.
    let c = enforced
        .search_gated("symbol_id:42", 5, None, None, None)
        .expect("bypass gated");
    assert!(c.doctrine_reasons.is_empty());
}
