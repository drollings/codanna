//! Whole-answer capability/overview asks route to the project card behind
//! a default-off gate; concrete-target questions never fire.

use std::sync::Arc;

use codanna::config::Settings;
use codanna::explain::policy::{
    OVERVIEW_ACTOR_TERMS, OVERVIEW_ASK_TERMS, OrientationBodyFacts, OverviewFacts,
    gated_orientation_body_decision, gated_overview_ask_facts, orientation_body_decision,
    overview_ask, overview_ask_facts,
};
use codanna::explain::retrieval::retrieve_candidates;
use codanna::indexing::IndexFacade;
use codanna::query::Intent;

struct Fixture {
    _dir: tempfile::TempDir,
    facade: IndexFacade,
    settings: Arc<Settings>,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(dir.path().join("src")).expect("src");
    std::fs::write(
        dir.path().join("Cargo.toml"),
        "[package]\nname = \"fixture\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .expect("manifest");
    std::fs::write(
        dir.path().join("README.md"),
        "# Fixture tool\n\nFixture is a local semantic code search and symbol lookup tool with call graph and impact analysis. One call returns the right primitive.\n",
    )
    .expect("readme");
    std::fs::write(
        dir.path().join("src/lib.rs"),
        "/// Configuration loader.\npub fn load_config() -> usize { 1 }\n",
    )
    .expect("source");
    let settings = Arc::new(Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    });
    let mut facade = IndexFacade::new(Arc::clone(&settings)).expect("facade");
    facade
        .index_file(dir.path().join("src/lib.rs").to_str().expect("utf8"))
        .expect("index");
    Fixture {
        _dir: dir,
        facade,
        settings,
    }
}

#[test]
fn overview_ask_is_closed_vocabulary_and_domain_free() {
    assert!(Settings::default().recall.overview_card);
    assert!(!overview_ask(&["capabilities".to_string()], true));
    assert!(!overview_ask(&[], false));
    for term in OVERVIEW_ASK_TERMS {
        assert!(overview_ask(&[(*term).to_string()], false), "{term}");
    }
    assert!(!overview_ask(
        &["capabilities".to_string(), "config".to_string()],
        false
    ));
    assert!(!overview_ask(&["watcher".to_string()], false));
}

#[test]
fn structural_overview_predicate_accepts_actor_asks_and_rejects_witnesses() {
    assert!(!Settings::default().recall.overview_card_structural);
    assert!(OVERVIEW_ACTOR_TERMS.contains(&"tool"));
    assert!(OVERVIEW_ACTOR_TERMS.contains(&"agent"));
    let actor_ask = OverviewFacts {
        content_terms: vec!["tool".to_string(), "agent".to_string()],
        capability_domains: Vec::new(),
        code_shaped_terms: Vec::new(),
    };
    assert!(overview_ask_facts(&actor_ask));
    assert!(!gated_overview_ask_facts(false, &actor_ask));
    assert!(gated_overview_ask_facts(true, &actor_ask));
    for facts in [
        OverviewFacts {
            content_terms: vec!["capabilities".to_string()],
            capability_domains: Vec::new(),
            code_shaped_terms: Vec::new(),
        },
        OverviewFacts {
            content_terms: vec![
                "capabilities".to_string(),
                "tool".to_string(),
                "agent".to_string(),
            ],
            capability_domains: Vec::new(),
            code_shaped_terms: Vec::new(),
        },
    ] {
        assert!(overview_ask_facts(&facts), "frame ask: {facts:?}");
    }
    for facts in [
        OverviewFacts {
            content_terms: Vec::new(),
            capability_domains: Vec::new(),
            code_shaped_terms: Vec::new(),
        },
        OverviewFacts {
            content_terms: vec!["tool".to_string()],
            capability_domains: vec!["mcp".to_string()],
            code_shaped_terms: Vec::new(),
        },
        OverviewFacts {
            content_terms: vec!["tool".to_string()],
            capability_domains: Vec::new(),
            code_shaped_terms: vec!["IndexFacade".to_string()],
        },
        OverviewFacts {
            content_terms: vec!["config".to_string()],
            capability_domains: Vec::new(),
            code_shaped_terms: Vec::new(),
        },
    ] {
        assert!(!overview_ask_facts(&facts), "control: {facts:?}");
    }
}

#[test]
fn orientation_body_decision_keeps_one_body_only_when_gated() {
    let both_with_subject = OrientationBodyFacts {
        card_present: true,
        recall_rows: 4,
        code_subject: true,
    };
    let off = gated_orientation_body_decision(false, &both_with_subject);
    assert!(off.keep_card && off.keep_rows, "gate off keeps both");
    let on = gated_orientation_body_decision(true, &both_with_subject);
    assert!(
        !on.keep_card && on.keep_rows,
        "code subject keeps recall rows"
    );
    let card_only = orientation_body_decision(&OrientationBodyFacts {
        card_present: true,
        recall_rows: 4,
        code_subject: false,
    });
    assert!(card_only.keep_card && !card_only.keep_rows, "card alone");
    let single_source = orientation_body_decision(&OrientationBodyFacts {
        card_present: true,
        recall_rows: 0,
        code_subject: false,
    });
    assert!(single_source.keep_card && !single_source.keep_rows);
    let rows_only = orientation_body_decision(&OrientationBodyFacts {
        card_present: false,
        recall_rows: 2,
        code_subject: true,
    });
    assert!(!rows_only.keep_card && rows_only.keep_rows);
}

#[test]
fn structural_overview_gate_routes_actor_ask_only_when_enabled() {
    let fixture = fixture();
    let query = "what can an agent do with this tool?";
    let actor_ask = OverviewFacts {
        content_terms: vec!["can".to_string(), "agent".to_string(), "tool".to_string()],
        capability_domains: Vec::new(),
        code_shaped_terms: Vec::new(),
    };
    assert!(overview_ask_facts(&actor_ask), "natural actor ask fires");
    let off_settings = Arc::new((*fixture.settings).clone());
    let off = retrieve_candidates(&fixture.facade, &off_settings, Intent::Unknown, query, 8);
    assert!(
        !off.investigation.rounds.contains(&"project-overview"),
        "legacy predicate does not fire on actor ask"
    );
    assert!(off.card_text.is_none());
    let mut on_settings = (*fixture.settings).clone();
    on_settings.recall.overview_card_structural = true;
    let on_settings = Arc::new(on_settings);
    let on = retrieve_candidates(&fixture.facade, &on_settings, Intent::Unknown, query, 8);
    assert!(on.head_complete);
    assert!(on.investigation.rounds.contains(&"project-overview"));
    assert!(on.card_text.is_some());
    assert!(on.rows.is_empty());
    for control in [
        "what features does the watcher configuration have?",
        "which module reads the toml configuration?",
        "what capabilities does IndexFacade provide?",
    ] {
        let bundle =
            retrieve_candidates(&fixture.facade, &on_settings, Intent::Unknown, control, 8);
        assert!(
            !bundle.investigation.rounds.contains(&"project-overview"),
            "structural control must not fire: {control}"
        );
    }
}

#[test]
fn orientation_single_body_serves_recall_rows_without_card_related_mix() {
    let fixture = fixture();
    let query = "How is the configuration module organized in this codebase?";
    let off = retrieve_candidates(
        &fixture.facade,
        &fixture.settings,
        Intent::Orientation,
        query,
        8,
    );
    assert!(
        off.card_text.is_some() && !off.rows.is_empty(),
        "legacy orientation can carry card plus recall rows"
    );
    let mut on_settings = (*fixture.settings).clone();
    on_settings.recall.orientation_card_single_body = true;
    let on_settings = Arc::new(on_settings);
    let on = retrieve_candidates(&fixture.facade, &on_settings, Intent::Orientation, query, 8);
    assert!(on.card_text.is_none(), "card body dropped in favor of rows");
    assert!(!on.rows.is_empty(), "named code subject keeps recall rows");
    assert_eq!(on.facts.scope, "multi-symbol");
    assert_eq!(
        off.rows
            .iter()
            .map(|(item, _)| (item.file.clone(), item.symbol.clone()))
            .collect::<Vec<_>>(),
        on.rows
            .iter()
            .map(|(item, _)| (item.file.clone(), item.symbol.clone()))
            .collect::<Vec<_>>(),
        "recall rows stay identical while the card body is dropped"
    );
}

#[test]
fn overview_gate_routes_capability_ask_to_card_and_never_fires_on_targets() {
    let fixture = fixture();
    let query = "what capabilities?";
    let mut off_settings = (*fixture.settings).clone();
    off_settings.recall.overview_card = false;
    let off_settings = Arc::new(off_settings);
    let off = retrieve_candidates(&fixture.facade, &off_settings, Intent::Unknown, query, 8);
    assert!(off.card_text.is_none(), "gate off keeps symbol retrieval");
    assert!(
        !off.investigation.rounds.contains(&"project-overview"),
        "gate off runs no overview route"
    );

    let on = retrieve_candidates(
        &fixture.facade,
        &fixture.settings,
        Intent::Unknown,
        query,
        8,
    );
    assert!(on.head_complete, "overview route is a head-complete answer");
    assert!(on.rows.is_empty(), "card answer serves no symbol noise");
    let card = on.card_text.expect("card text");
    assert!(
        card.contains("semantic"),
        "card carries live README: {card}"
    );
    assert!(card.contains("symbol"), "card carries live README: {card}");
    assert!(on.investigation.rounds.contains(&"project-overview"));

    for (control, intent) in [
        (
            "which module reads the toml configuration?",
            Intent::Unknown,
        ),
        (
            "what can a developer build with this project?",
            Intent::Unknown,
        ),
        (
            "what features does the watcher configuration have?",
            Intent::Unknown,
        ),
        ("how does semantic search rank results?", Intent::Conceptual),
    ] {
        let off_bundle = retrieve_candidates(&fixture.facade, &off_settings, intent, control, 8);
        let bundle = retrieve_candidates(&fixture.facade, &fixture.settings, intent, control, 8);
        assert!(
            !bundle.investigation.rounds.contains(&"project-overview"),
            "must-not-fire control routed to overview card: {control}"
        );
        assert!(
            bundle.card_text.is_none(),
            "control keeps normal route: {control}"
        );
        let off_rows: Vec<_> = off_bundle
            .rows
            .iter()
            .map(|(item, _)| (item.file.clone(), item.symbol.clone()))
            .collect();
        let on_rows: Vec<_> = bundle
            .rows
            .iter()
            .map(|(item, _)| (item.file.clone(), item.symbol.clone()))
            .collect();
        assert_eq!(
            off_rows, on_rows,
            "uniform-pool neutrality on non-overview asks: {control}"
        );
    }
}
