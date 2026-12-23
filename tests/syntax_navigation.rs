//! AST/syntax containment navigation over indexed symbols.

use std::sync::Arc;

use codanna::config::Settings;
use codanna::explain::retrieval::retrieve_candidates;
use codanna::explain::syntax::{
    build_outline, find_node, member_ids, syntax_kind_path, syntax_path, syntax_scope,
    wants_members,
};
use codanna::indexing::IndexFacade;
use codanna::query::classify;
use tempfile::TempDir;

const SOURCE: &str = r#"
pub mod outer {
    pub struct WidgetStore {
        pub count: u32,
    }
    impl WidgetStore {
        pub fn start(&self) {}
        pub fn stop(&self) {}
    }
    pub fn helper() {}
}
"#;

fn workspace() -> (TempDir, Arc<Settings>, IndexFacade) {
    workspace_with_syntax(true)
}

fn workspace_with_syntax(enabled: bool) -> (TempDir, Arc<Settings>, IndexFacade) {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(dir.path().join("src")).expect("src dir");
    std::fs::write(dir.path().join("src/lib.rs"), SOURCE).expect("lib writes");
    let mut settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    settings.recall.syntax_navigation = enabled;
    let settings = Arc::new(settings);
    let mut facade = IndexFacade::new(Arc::clone(&settings)).expect("facade builds");
    facade
        .index_file(dir.path().join("src/lib.rs").to_str().expect("utf8"))
        .expect("index file");
    (dir, settings, facade)
}

#[test]
fn outline_nests_range_contained_declarations() {
    let (_dir, _settings, facade) = workspace();
    let file_id = facade
        .get_file_id_for_path("src/lib.rs")
        .expect("indexed path");
    let symbols = facade.get_symbols_by_file(file_id);
    let tree = build_outline("src/lib.rs", &symbols);
    let module = tree
        .roots
        .iter()
        .find(|node| node.name == "outer" && node.kind == "Module")
        .unwrap_or_else(|| panic!("module root: {:?}", tree.roots));
    assert!(
        module
            .children
            .iter()
            .any(|child| child.name == "WidgetStore"),
        "struct nests under module: {:?}",
        module.children
    );
    let widget = find_node(&tree.roots, module.symbol_id)
        .and_then(|node| {
            node.children
                .iter()
                .find(|child| child.name == "WidgetStore")
        })
        .expect("widget child");
    assert!(
        widget.children.iter().any(|child| child.name == "count"),
        "field nests inside struct: {:?}",
        widget.children
    );
}

#[test]
fn container_question_expands_verified_members_and_impl_methods() {
    let (_dir, settings, facade) = workspace();
    let query = "what fields does WidgetStore have?";
    let intent = classify(query).intent;
    let bundle = retrieve_candidates(&facade, &settings, intent, query, 8);
    let names: Vec<&str> = bundle
        .rows
        .iter()
        .map(|(item, _)| item.symbol.as_str())
        .collect();
    assert_eq!(
        names.first().copied(),
        Some("WidgetStore"),
        "anchor first: {names:?}"
    );
    for expected in ["count", "start", "stop"] {
        assert!(
            names.contains(&expected),
            "member {expected} served through syntax containment/Defines: {names:?}"
        );
    }
    assert!(
        bundle
            .rows
            .iter()
            .any(|(item, _)| item.symbol == "WidgetStore"
                && item.freshness == codanna::query::Freshness::Fresh),
        "anchor remains fresh"
    );
    assert!(
        bundle.rows.iter().any(|(item, _)| item.symbol == "start"
            && item.freshness == codanna::query::Freshness::Fresh),
        "linked impl method is live-verified"
    );
}

#[test]
fn definition_question_without_member_cue_keeps_single_anchor() {
    let (_dir, settings, facade) = workspace();
    let query = "what is WidgetStore?";
    let intent = classify(query).intent;
    let bundle = retrieve_candidates(&facade, &settings, intent, query, 8);
    assert_eq!(bundle.rows.len(), 1, "cue-gated: no member expansion");
    assert_eq!(bundle.rows[0].0.symbol, "WidgetStore");
}

#[test]
fn outline_cue_expands_nested_subtree() {
    let (_dir, settings, facade) = workspace();
    let query = "show outline of `outer`";
    let intent = classify(query).intent;
    let bundle = retrieve_candidates(&facade, &settings, intent, query, 8);
    let names: Vec<&str> = bundle
        .rows
        .iter()
        .map(|(item, _)| item.symbol.as_str())
        .collect();
    assert_eq!(
        names.first().copied(),
        Some("outer"),
        "module anchor: {names:?}"
    );
    assert!(
        names.contains(&"WidgetStore") && names.contains(&"helper"),
        "outline includes nested declarations: {names:?}"
    );
}

#[test]
fn syntax_path_scope_and_kind_path_reconstruct_containment() {
    let (_dir, _settings, facade) = workspace();
    let file_id = facade
        .get_file_id_for_path("src/lib.rs")
        .expect("indexed path");
    let symbols = facade.get_symbols_by_file(file_id);
    let tree = build_outline("src/lib.rs", &symbols);
    let find = |name: &str| {
        symbols
            .iter()
            .find(|symbol| symbol.name.as_ref() == name)
            .expect("symbol exists")
    };
    let outer = find("outer").id.value();
    let widget = find("WidgetStore").id.value();
    let count = find("count").id.value();
    let path = syntax_path(&tree, count);
    assert_eq!(path.first().copied(), Some(outer), "root first: {path:?}");
    assert!(path.contains(&widget), "container on path: {path:?}");
    assert_eq!(path.last().copied(), Some(count), "target last: {path:?}");
    assert_eq!(syntax_scope(&tree, count), Some(widget));
    assert_eq!(syntax_scope(&tree, outer), None);
    let kinds = syntax_kind_path(&tree, count);
    assert_eq!(kinds.first().map(String::as_str), Some("Module"));
    assert!(kinds.len() >= 3, "kind path includes ancestors: {kinds:?}");
    assert!(syntax_path(&tree, u32::MAX).is_empty());
    assert_eq!(syntax_scope(&tree, u32::MAX), None);
}

#[test]
fn member_ids_merge_range_containment_and_defines_edges_deterministically() {
    let (_dir, _settings, facade) = workspace();
    let widget = facade.find_symbol("WidgetStore").expect("WidgetStore");
    let first = member_ids(&facade, widget, false);
    let second = member_ids(&facade, widget, false);
    assert_eq!(first, second, "member order is deterministic");
    let names: Vec<String> = first
        .iter()
        .filter_map(|id| {
            codanna::SymbolId::new(*id)
                .and_then(|symbol_id| facade.get_symbol(symbol_id))
                .map(|symbol| symbol.name.to_string())
        })
        .collect();
    for expected in ["count", "start", "stop"] {
        assert!(names.iter().any(|name| name == expected), "{names:?}");
    }
    let outer = facade.find_symbol("outer").expect("outer");
    let shallow = member_ids(&facade, outer, false);
    let deep = member_ids(&facade, outer, true);
    assert!(
        shallow.len() < deep.len(),
        "deep traversal includes subtree"
    );
}

#[test]
fn syntax_navigation_gate_off_preserves_default_rows() {
    let (_dir, settings, facade) = workspace_with_syntax(false);
    let query = "what fields does WidgetStore have?";
    let intent = classify(query).intent;
    let bundle = retrieve_candidates(&facade, &settings, intent, query, 8);
    let names: Vec<&str> = bundle
        .rows
        .iter()
        .map(|(item, _)| item.symbol.as_str())
        .collect();
    assert_eq!(names, vec!["WidgetStore"], "cue disabled keeps anchor only");
}

#[test]
fn cue_detection_is_whole_word_and_specific() {
    assert!(wants_members("what fields does Foo have"));
    assert!(wants_members("outline the module"));
    assert!(!wants_members("what is multiply"));
    assert!(!wants_members("how does the linter work"));
}

#[test]
fn file_outline_question_walks_syntax_preorder() {
    let (_dir, settings, facade) = workspace();
    let query = "outline of src/lib.rs";
    let intent = classify(query).intent;
    let bundle = retrieve_candidates(&facade, &settings, intent, query, 12);
    let names: Vec<&str> = bundle
        .rows
        .iter()
        .map(|(item, _)| item.symbol.as_str())
        .collect();
    let pos = |name: &str| names.iter().position(|candidate| *candidate == name);
    assert_eq!(
        names.first().copied(),
        Some("outer"),
        "syntax root first: {names:?}"
    );
    assert!(
        pos("WidgetStore").is_some_and(|widget| pos("count").is_some_and(|count| widget < count)),
        "field follows its struct: {names:?}"
    );
    assert!(
        pos("count").is_some_and(|count| pos("start").is_some_and(|start| count < start)),
        "nested field precedes later sibling methods: {names:?}"
    );
}

#[test]
fn ast_cue_calibration_measures_positives_controls_and_rank_one_non_eviction() {
    let (_dir, settings, facade) = workspace_with_syntax(true);
    let mut off = (*settings).clone();
    off.recall.syntax_navigation = false;
    let on = (*settings).clone();
    let positives: [(&str, &str, &[&str]); 2] = [
        (
            "what fields does WidgetStore have?",
            "WidgetStore",
            &["count", "start", "stop"],
        ),
        (
            "show outline of `outer`",
            "outer",
            &["WidgetStore", "count", "start", "stop", "helper"],
        ),
    ];
    let controls = [
        "what is WidgetStore?",
        "how does WidgetStore start work?",
        "who calls helper?",
        "WidgetStore",
        "src/lib.rs",
        "how do I configure settings?",
        "what is start?",
        "why does a quantum ledger parse symbols?",
        "Wo wird die Konfiguration gelesen?",
    ];
    let mut positives_total = 0usize;
    let mut predicted = 0usize;
    let mut true_positives = 0usize;
    let mut rank_one_preserved = 0usize;
    let started = std::time::Instant::now();
    let mut bytes = 0usize;
    for (query, anchor, expected) in positives {
        let intent = classify(query).intent;
        let base = retrieve_candidates(&facade, &off, intent, query, 12);
        let trial = retrieve_candidates(&facade, &on, intent, query, 12);
        let base_names: Vec<&str> = base
            .rows
            .iter()
            .map(|(item, _)| item.symbol.as_str())
            .collect();
        let trial_names: Vec<&str> = trial
            .rows
            .iter()
            .map(|(item, _)| item.symbol.as_str())
            .collect();
        assert_eq!(
            base_names.first().copied(),
            Some(anchor),
            "baseline anchor first: {base_names:?}"
        );
        assert_eq!(
            trial_names.first().copied(),
            base_names.first().copied(),
            "rank-1 non-eviction for {query:?}: {trial_names:?}"
        );
        rank_one_preserved += 1;
        let added: Vec<&str> = trial_names
            .iter()
            .copied()
            .filter(|name| !base_names.contains(name))
            .collect();
        positives_total += expected.len();
        for name in &added {
            predicted += 1;
            if expected.contains(name) {
                true_positives += 1;
            }
        }
        for expected_name in expected {
            assert!(
                trial_names.contains(expected_name),
                "expected member {expected_name} for {query:?}: {trial_names:?}"
            );
        }
        bytes += trial
            .rows
            .iter()
            .map(|(item, _)| item.excerpt.len())
            .sum::<usize>();
    }
    let latency_ms = started.elapsed().as_millis();
    let mut control_regressions = 0usize;
    for query in controls {
        let intent = classify(query).intent;
        let base = retrieve_candidates(&facade, &off, intent, query, 8);
        let trial = retrieve_candidates(&facade, &on, intent, query, 8);
        let shape = |bundle: &codanna::explain::retrieval::RetrievalBundle| {
            (
                bundle
                    .rows
                    .iter()
                    .map(|(item, citation)| {
                        (
                            item.symbol.clone(),
                            item.file.clone(),
                            citation.file.clone(),
                            citation.symbol.clone(),
                            citation.symbol_id,
                            citation.kind.clone(),
                            citation.freshness.as_str().to_string(),
                        )
                    })
                    .collect::<Vec<_>>(),
                bundle
                    .gaps
                    .iter()
                    .map(|gap| (gap.kind.clone(), gap.detail.clone()))
                    .collect::<Vec<_>>(),
            )
        };
        if shape(&base) != shape(&trial)
            || trial
                .gaps
                .iter()
                .any(|gap| gap.kind == "syntax-members-capped")
        {
            control_regressions += 1;
            eprintln!("AST control regression {query:?}");
        }
    }
    let precision = true_positives as f32 / predicted.max(1) as f32;
    let recall = true_positives as f32 / positives_total.max(1) as f32;
    eprintln!(
        "AST CALIBRATION precision={precision:.3} recall={recall:.3} controls_regressed={control_regressions} rank1_preserved={rank_one_preserved}/{} bytes={bytes} latency_ms={latency_ms}",
        positives.len()
    );
    assert_eq!(recall, 1.0, "all authored AST member positives acquired");
    assert_eq!(precision, 1.0, "no non-member noise added");
    assert_eq!(control_regressions, 0, "must-not-fire controls stay exact");
}
