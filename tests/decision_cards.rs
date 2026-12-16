use codanna::query::{
    Intent, apply_budget, budget_for, build_card, load_goldens, should_serve_card,
};

fn fixture_root(files: &[(&str, &str)]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    for (rel, body) in files {
        let path = dir.path().join(rel);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("fixture dirs");
        }
        std::fs::write(&path, body).expect("fixture file");
    }
    dir
}

fn full_fixture() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "Cargo.toml",
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
        ),
        ("README.md", "# Demo\n\nA demo workspace for card tests.\n"),
        ("src/main.rs", "fn main() {}\n"),
        ("src/lib.rs", "pub fn help() {}\n"),
    ]
}

#[test]
fn decision_cards_build_deterministic_without_abs_paths() {
    let a = fixture_root(&full_fixture());
    let b = fixture_root(&full_fixture());
    let first = build_card(a.path());
    let second = build_card(a.path());
    assert_eq!(first.stable_json(), second.stable_json());
    let other = build_card(b.path());
    assert_eq!(first.stable_json(), other.stable_json());
    assert!(
        !first
            .stable_json()
            .contains(&a.path().display().to_string())
    );
    assert_eq!(first.name, "demo");
    assert!(first.layout.contains(&"src".to_string()));
}

#[test]
fn decision_cards_missing_sources_render_gaps() {
    let dir = fixture_root(&[("src/main.rs", "fn main() {}\n")]);
    let card = build_card(dir.path());
    assert_eq!(card.name, dir.path().file_name().unwrap().to_str().unwrap());
    assert!(!card.gaps.is_empty(), "missing sources are explicit gaps");
    let kinds: Vec<&str> = card.gaps.iter().map(|g| g.kind.as_str()).collect();
    assert!(kinds.contains(&codanna::query::GAP_NO_MANIFEST));
    assert!(kinds.contains(&codanna::query::GAP_NO_README));
}

#[test]
fn decision_cards_orientation_routes_never_code_recall() {
    let goldens = load_goldens().expect("goldens parse");
    assert!(!goldens.pairs.is_empty());
    let mut routed = 0usize;
    for pair in &goldens.pairs {
        let cfg = codanna::config::RecallConfig::default();
        let fire = should_serve_card(&cfg, &pair.query);
        if pair.class == "orientation" {
            assert!(fire, "orientation answers from cards: {}", pair.id);
            routed += 1;
        } else {
            assert!(!fire, "never starves code recall: {}", pair.id);
        }
        if pair.control.is_some() {
            assert!(!fire, "controls never fire: {}", pair.id);
        }
    }
    assert!(routed >= 3, "frozen orientation coverage");
}

#[test]
fn decision_cards_budgets_truncate_deterministically() {
    let over = "x".repeat(budget_for(Intent::Orientation) + 50);
    let (first, gap_first) = apply_budget(&over, Intent::Orientation);
    let (second, gap_second) = apply_budget(&over, Intent::Orientation);
    assert_eq!(first, second);
    assert!(gap_first.is_some() && gap_second.is_some());
    assert!(first.chars().count() <= budget_for(Intent::Orientation));
    let under = "small";
    let (same, gap) = apply_budget(under, Intent::Orientation);
    assert_eq!(same, under);
    assert!(gap.is_none());
    assert!(budget_for(Intent::Exact) >= budget_for(Intent::Orientation));
}

#[test]
fn decision_cards_flags_restore_legacy() {
    let query = "project layout overview";
    let on = codanna::config::RecallConfig::default();
    assert!(should_serve_card(&on, query));
    let off = codanna::config::RecallConfig {
        intent: false,
        ..Default::default()
    };
    assert!(!should_serve_card(&off, query));
    let disabled = codanna::config::RecallConfig {
        enabled: false,
        ..Default::default()
    };
    assert!(!should_serve_card(&disabled, query));
    // Ladder/gate flags govern code recall, never the intent plane.
    for flag in ["ladder", "gate"] {
        let mut cfg = codanna::config::RecallConfig::default();
        if flag == "ladder" {
            cfg.ladder = false;
        } else {
            cfg.gate = false;
        }
        assert!(should_serve_card(&cfg, query), "{flag} off keeps cards");
    }
    // Untouched code-recall path serves identical bytes either way.
    let dir = tempfile::tempdir().expect("tempdir");
    let settings = |recall: codanna::config::RecallConfig| codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: None,
        recall,
        ..Default::default()
    };
    let a = codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings(
        codanna::config::RecallConfig::default(),
    )))
    .expect("facade builds");
    let b = codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings(
        codanna::config::RecallConfig {
            intent: false,
            ..Default::default()
        },
    )))
    .expect("facade builds");
    let left = a.search_gated(query, 5, None, None, None).expect("gated");
    let right = b.search_gated(query, 5, None, None, None).expect("gated");
    assert_eq!(format!("{left:?}"), format!("{right:?}"));
}

#[tokio::test(flavor = "current_thread")]
async fn decision_cards_serve_without_semantic_search() {
    use codanna::mcp::CodeIntelligenceServer;
    use rmcp::handler::server::wrapper::Parameters;
    let dir = fixture_root(&full_fixture());
    let settings = codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let facade = codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade builds");
    let server = CodeIntelligenceServer::new(facade);
    let out = server
        .semantic_search_with_context(Parameters(
            codanna::mcp::requests::SemanticSearchWithContextRequest {
                query: "project layout overview".to_string(),
                limit: 5,
                threshold: None,
                lang: None,
            },
        ))
        .await
        .expect("handler succeeds");
    let text = out
        .content
        .iter()
        .filter_map(|c| match c {
            rmcp::model::ContentBlock::Text(b) => Some(b.text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("demo"), "card serves the project: {text}");
    assert!(!text.contains("Semantic search is not enabled"));
}

#[test]
fn decision_cards_readme_lead_drops_markup_keeps_prose_fresh() {
    let dir = fixture_root(&[
        (
            "Cargo.toml",
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
        ),
        (
            "README.md",
            "<div align=\"center\">\n\n[![badge](https://img.shields.io/x)](#)\n\n# Demo\n\nA demo workspace for card tests.\n",
        ),
        ("src/lib.rs", "pub fn help() {}\n"),
    ]);
    let card = build_card(dir.path());
    assert!(
        card.readme_lead.contains("# Demo"),
        "title prose kept: {}",
        card.readme_lead
    );
    assert!(
        card.readme_lead.contains("A demo workspace"),
        "lead prose kept: {}",
        card.readme_lead
    );
    assert!(
        !card.readme_lead.contains("<div"),
        "markup dropped: {}",
        card.readme_lead
    );
    assert!(
        !card.readme_lead.contains("shields.io"),
        "badges dropped: {}",
        card.readme_lead
    );
    assert_eq!(
        card.freshness.as_str(),
        "fresh",
        "kept lines verify verbatim"
    );
}
