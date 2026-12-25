use codanna::config::{RecallConfig, Settings};
use codanna::query::{Intent, STEER_THRESHOLD, classify, load_goldens, significant_terms};

static RECALL_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn clear_recall_env() {
    for key in [
        "CI_RECALL__ENABLED",
        "CI_RECALL__MODE",
        "CI_RECALL__INTENT",
        "CI_RECALL__LADDER",
        "CI_RECALL__GATE",
        "CI_RECALL__STEER_THRESHOLD",
        "CI_RECALL__VECTOR_MARGIN",
        "CI_RECALL__MAX_CANDIDATES",
    ] {
        unsafe {
            std::env::remove_var(key);
        }
    }
}

fn expected_intent(name: &str) -> Intent {
    match name {
        "exact" => Intent::Exact,
        "definition" => Intent::Definition,
        "caller_seeking" => Intent::CallerSeeking,
        "conceptual" => Intent::Conceptual,
        "orientation" => Intent::Orientation,
        _ => Intent::Unknown,
    }
}

#[test]
fn decision_intent_defaults_participate_enforce() {
    let cfg = RecallConfig::default();
    assert!(cfg.enabled);
    // Enforce is the shipped default; drops stay unwired inside it.
    assert_eq!(cfg.mode, "enforce");
    assert!(cfg.intent && cfg.ladder && cfg.gate);
    assert!((cfg.steer_threshold - 0.7).abs() < f32::EPSILON);
    assert!((cfg.vector_margin - 0.2).abs() < f32::EPSILON);
    assert_eq!(cfg.max_candidates, 20);
    assert!(cfg.validate().is_ok());
    assert!(cfg.is_active() && cfg.is_enforce());
    assert_eq!(STEER_THRESHOLD, 0.7);

    let settings = Settings::default();
    assert!(settings.recall.enabled);
    assert!(settings.validate().is_ok());
}

#[test]
fn decision_intent_battery_matches_frozen_goldens() {
    let goldens = load_goldens().expect("goldens parse");
    let mut misses = Vec::new();
    for pair in &goldens.pairs {
        let verdict = classify(&pair.query);
        if verdict.intent != expected_intent(&pair.expected_intent) {
            misses.push(format!("{}: got {:?}", pair.id, verdict.intent));
        }
    }
    assert!(misses.is_empty(), "intent battery misses: {misses:?}");
}

#[test]
fn decision_intent_unknown_fallback_never_guesses() {
    for query in [
        "flibbertigibbet wobble quark",
        "the and of",
        "",
        "   ",
        "xyzzy plugh",
    ] {
        let verdict = classify(query);
        assert_eq!(
            verdict.intent,
            Intent::Unknown,
            "unprobed phrasing falls through: {query:?}"
        );
        assert_eq!(verdict.confidence, 0.0);
    }
}

#[test]
fn decision_intent_exact_paths_resolve() {
    let verdict = classify("symbol_id:101");
    assert_eq!(verdict.intent, Intent::Exact);
    assert_eq!(verdict.confidence, 1.0);
    let single = classify("authenticate_user");
    assert_eq!(single.intent, Intent::Definition);
    let caller = classify("who calls authenticate_user");
    assert_eq!(caller.intent, Intent::CallerSeeking);
    assert!(caller.subject.contains(&"authenticate_user".to_string()));
    assert!(!caller.subject.iter().any(|t| t == "calls" || t == "who"));
}

#[test]
fn decision_intent_vocabulary_pins() {
    assert_eq!(
        codanna::query::split_camel_token("createWriterWithRetry"),
        vec!["create", "Writer", "With", "Retry"]
    );
    assert_eq!(
        codanna::query::split_camel_token("HTTPServer"),
        vec!["HTTP", "Server"]
    );
    assert!(codanna::query::is_filler("the"));
    assert!(!codanna::query::is_filler("parse"));
    let terms = significant_terms("Where does the AuthenticateUser live?");
    assert!(
        terms.contains(&"authenticateuser".to_string())
            || terms.contains(&"authenticate".to_string())
    );
    assert!(
        !terms
            .iter()
            .any(|t| t == "the" || t == "where" || t == "does")
    );
}

#[test]
fn decision_intent_stems_reach_code_roots() {
    use codanna::query::stem_variants;
    // Question inflections reach the roots code is named in.
    assert!(stem_variants("reranking").contains(&"rerank".to_string()));
    assert!(stem_variants("configuration").contains(&"config".to_string()));
    assert!(stem_variants("implementations").contains(&"implement".to_string()));
    assert!(stem_variants("callers").contains(&"caller".to_string()));
    assert!(stem_variants("queries").contains(&"query".to_string()));
    // The cascade stops before shredding a word into noise.
    assert!(!stem_variants("parser").contains(&"par".to_string()));
    assert!(stem_variants("index").iter().all(|stem| stem != "ind"));
}

#[test]
fn decision_intent_env_overrides_pin() {
    let _guard = RECALL_ENV_LOCK.lock().expect("env lock");
    clear_recall_env();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("settings.toml");
    std::fs::write(&path, "version = 1\n").expect("write minimal config");
    unsafe {
        std::env::set_var("CI_RECALL__ENABLED", "true");
        std::env::set_var("CI_RECALL__MODE", "enforce");
        std::env::set_var("CI_RECALL__STEER_THRESHOLD", "0.8");
        std::env::set_var("CI_RECALL__VECTOR_MARGIN", "0.15");
        std::env::set_var("CI_RECALL__MAX_CANDIDATES", "7");
    }
    let settings = Settings::load_from(&path).expect("env layered load");
    clear_recall_env();
    assert!(settings.recall.enabled);
    assert_eq!(settings.recall.mode, "enforce");
    assert!((settings.recall.steer_threshold - 0.8).abs() < 1e-6);
    assert!((settings.recall.vector_margin - 0.15).abs() < 1e-6);
    assert_eq!(settings.recall.max_candidates, 7);
    assert!(settings.recall.validate().is_ok());
}

#[test]
fn decision_intent_validation_names_fields() {
    let bad_mode = RecallConfig {
        mode: "sometimes".to_string(),
        ..Default::default()
    };
    let err = bad_mode.validate().expect_err("bad mode must fail");
    assert!(err.contains("mode"), "names mode: {err}");
    let bad_threshold = RecallConfig {
        steer_threshold: 1.5,
        ..Default::default()
    };
    let err = bad_threshold
        .validate()
        .expect_err("bad threshold must fail");
    assert!(err.contains("steer_threshold"), "names threshold: {err}");
    let nan_cfg = RecallConfig {
        vector_margin: f32::NAN,
        ..Default::default()
    };
    assert!(nan_cfg.validate().is_err());
    let off = RecallConfig {
        enabled: false,
        mode: "bogus".to_string(),
        ..Default::default()
    };
    assert!(off.validate().is_ok(), "disabled stays inert");
}

#[test]
fn decision_intent_shadow_serves_bytes_unchanged() {
    let dir = tempfile::tempdir().expect("tempdir");
    let make = |recall: RecallConfig| {
        let settings = Settings {
            index_path: dir.path().join("index"),
            workspace_root: None,
            recall,
            ..Default::default()
        };
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
            .expect("facade builds")
    };
    let on = make(RecallConfig::default());
    let off = make(RecallConfig {
        enabled: false,
        ..Default::default()
    });
    let a = on.search("authenticate", 5, None, None, None);
    let b = off.search("authenticate", 5, None, None, None);
    assert_eq!(
        format!("{a:?}"),
        format!("{b:?}"),
        "shadow changes no served bytes"
    );
}

#[test]
fn decision_intent_orientation_outranks_generic_definition_phrasing() {
    // "what is" is the weakest signal: topic words route to the card plane.
    for query in [
        "who owns this project and what is the layout",
        "what is the layout",
        "where does authentication live",
    ] {
        let verdict = classify(query);
        assert_eq!(verdict.intent, Intent::Orientation, "card plane: {query}");
    }
}

#[test]
fn decision_intent_single_identifier_stays_definition() {
    // A lone token names a symbol even when it reads like a topic word.
    for query in ["layout_manager", "owner", "authenticate_user"] {
        let verdict = classify(query);
        assert_eq!(verdict.intent, Intent::Definition, "symbol lookup: {query}");
    }
}

#[test]
fn decision_intent_steering_target_extracts_name() {
    use codanna::query::steering_target;
    assert_eq!(
        steering_target("who calls authenticate_user"),
        Some("authenticate_user".to_string())
    );
    assert_eq!(
        steering_target("what is load_from"),
        Some("load_from".to_string())
    );
    assert_eq!(steering_target("symbol_id:42"), None);
    // Intent-agnostic extraction: the caller only steers caller/definition intents.
    assert_eq!(
        steering_target("how does login work"),
        Some("login".to_string())
    );
    assert_eq!(steering_target(""), None);
    assert_eq!(steering_target("who calls"), None);
}

#[test]
fn decision_intent_steering_target_skips_articles_and_demonstratives() {
    use codanna::query::steering_target;
    assert_eq!(
        steering_target("what is the parser"),
        Some("parser".to_string())
    );
    assert_eq!(
        steering_target("what is this project about"),
        Some("project".to_string())
    );
}

#[test]
fn decision_intent_this_project_orients_to_card() {
    for query in ["what is this project about", "what does this project do?"] {
        assert_eq!(
            classify(query).intent,
            Intent::Orientation,
            "card plane: {query}"
        );
    }
}

#[test]
fn decision_intent_steer_subject_separates_bare_names_from_incidental_mentions() {
    use codanna::query::steer_is_subject;
    let control = [
        ("what does walk do?", true),
        ("what is dup_fn", true),
        ("collect", true),
        ("IndexFacade", true),
        // A snake_case steered token counts by its identifier parts, not
        // its glued length: this whole question is about that symbol.
        ("who calls resolve_symbol_or_id?", true),
    ];
    for (query, expected) in control {
        assert_eq!(
            steer_is_subject(query),
            expected,
            "control (list must stay): {query}"
        );
    }
    let positive = [
        ("where is the settings file parsed?", false),
        ("which module reads the toml configuration?", false),
        (
            "where is the index stored on disk and what writes it?",
            false,
        ),
        ("which module persists the search index?", false),
        // One incidental snake_case mention in five terms stays incidental.
        ("how does the module handle dup_fn errors", false),
    ];
    for (query, expected) in positive {
        assert_eq!(
            steer_is_subject(query),
            expected,
            "positive (must fall through to recall): {query}"
        );
    }
}

#[test]
fn decision_intent_task_shape_separates_code_location_from_orientation() {
    use codanna::query::task_shape_with;
    use std::collections::HashMap;
    // Candidate-count snapshot from the workspace index at calibration time.
    // Only existence matters (`Some` resolves, `None` does not): counts
    // drift on every rebuild, so the rule never reads them. The subject
    // check carries the decision — genuine orientation revolves around
    // its steered token, code-location questions merely mention theirs.
    let counts: HashMap<&str, Option<usize>> = [
        ("auth", Some(2)),
        ("live", Some(2)),
        ("project", Some(4)),
        ("cli", Some(4)),
        ("decision", Some(4)),
        ("owns", None),
        ("fix", Some(2)),
        ("loop", None),
        ("decide", Some(2)),
        ("between", None),
        ("local", Some(6)),
        ("remote", Some(2)),
        ("embeddings", Some(4)),
        ("error", Some(24)),
        ("handling", None),
        ("convention", None),
        ("codebase", None),
        ("use", None),
        ("module", Some(6)),
        ("writes", None),
        ("index", Some(21)),
        ("disk", None),
    ]
    .into_iter()
    .collect();
    let resolve = |term: &str| counts.get(term).copied().flatten();
    let control = [
        "where does auth live",
        "what does this project do?",
        "where does the CLI live?",
        "where does the decision code live?",
        "who owns the fix loop?",
    ];
    for query in control {
        assert!(
            !task_shape_with(query, resolve),
            "genuine orientation must not fire: {query}"
        );
    }
    let positive = [
        "where does it decide between local and remote embeddings?",
        "what error-handling convention does this codebase use?",
        "which module writes the index to disk?",
    ];
    for query in positive {
        assert!(
            task_shape_with(query, resolve),
            "code-location orientation must fire: {query}"
        );
    }
    // Text-only signals in isolation: no identifier-shaped token in any of
    // these queries; the code-noun alone covers only the module question.
    assert!(!codanna::query::task_shape("where does auth live"));
    assert!(codanna::query::task_shape(
        "which module writes the index to disk?"
    ));
}

#[test]
fn decision_intent_caller_ask_phrases_route_but_topic_nouns_do_not() {
    use codanna::query::{Intent, classify};
    for query in [
        "who calls process_file",
        "what calls process_file",
        "callers of process_file",
        "process_file called by main",
        "used by process_file",
        "usages of process_file",
    ] {
        assert_eq!(
            classify(query).intent,
            Intent::CallerSeeking,
            "ask phrase routes: {query}"
        );
    }
    for query in [
        "explain the call graph",
        "show the call-graph layout",
        "what is a callee",
        "list the callees",
        "why does codanna store the call graph in a graph database?",
    ] {
        assert_ne!(
            classify(query).intent,
            Intent::CallerSeeking,
            "topic noun never routes alone: {query}"
        );
    }
}

#[test]
fn frozen_ask_subject_cases_pin_original_behavior() {
    use codanna::query::{Intent, classify, is_path_query, steering_target};
    // File watcher vs literal file: original steering takes the first token.
    assert_eq!(
        steering_target("where is the file watcher?"),
        Some("file".to_string()),
        "original takes first surviving token"
    );
    // Exact access: symbol_id, path, qualified names route Exact.
    assert_eq!(classify("symbol_id:42").intent, Intent::Exact);
    assert!(is_path_query("src/explain/mod.rs"));
    assert!(is_path_query("simple.rs"));
    assert_eq!(classify("IndexFacade::search").intent, Intent::Definition);
    // Incidental identifiers do not confer subject (one of two terms is not enough alone).
    // "Where is the file watcher?" mentions file but is about the watcher.
    assert_eq!(
        classify("where is the file watcher?").intent,
        Intent::Definition
    );
    // "where does it decide…" is a code-location question, not a card.
    assert_eq!(
        classify("where does it decide between local and remote embeddings?").intent,
        Intent::Orientation,
        "original orientation phrase (task_shape separates elsewhere)"
    );
    // Genuine ownership stays on the card; tour/start-reading currently
    // fall through to Unknown (pinned original behavior, fixed later).
    assert_eq!(
        classify("who owns this project").intent,
        Intent::Orientation
    );
    assert_eq!(
        classify("give me a tour of this repository").intent,
        Intent::Orientation
    );
    // Behavior change recorded in the roadmap: onboarding/tour wording now
    // routes through the shared Tour rule to the card plane instead of
    // falling through to Unknown/recall.
    assert_eq!(
        classify("I am new here - what are the main pieces and where should I start reading?")
            .intent,
        Intent::Orientation,
        "onboarding tour wording routes to the card"
    );
    // Caller pairs: ask phrases route, topic nouns do not.
    assert_eq!(
        classify("who calls resolve_symbol_or_id?").intent,
        Intent::CallerSeeking
    );
    assert_eq!(
        classify("what calls apply_budget?").intent,
        Intent::CallerSeeking
    );
    assert_eq!(
        classify("which call sites use the output budget helper?").intent,
        Intent::CallerSeeking,
        "behavioral caller wording routes"
    );
    assert_ne!(
        classify("how are call sites discovered?").intent,
        Intent::CallerSeeking,
        "a how-question about sites is not a caller ask"
    );
    assert_ne!(
        classify("which graph database does it use for relationships?").intent,
        Intent::CallerSeeking
    );
    assert_ne!(
        classify("how are call relationships extracted and resolved?").intent,
        Intent::CallerSeeking
    );
    // Token-boundary: punctuation inside a longer phrase never confers exactness.
    assert_ne!(classify("what is foo(bar)?").intent, Intent::Exact);
    assert_ne!(classify("see (file) for details").intent, Intent::Exact);
    // Unicode offsets: non-ASCII queries never become exact paths.
    assert!(!is_path_query("Де розбирається файл конфігурації?"));
    assert!(!is_path_query("設定ファイルはどこで解析されますか?"));
}

#[test]
fn structured_operation_and_subject_stay_separate() {
    use codanna::query::{Operation, Subject, interpret_structure};
    // File watcher keeps both terms; literal file stays exact.
    let watcher = interpret_structure("where is the file watcher?");
    assert_eq!(watcher.operation, Operation::Locate);
    assert_eq!(
        watcher.subject,
        Subject::Descriptive(vec!["file".to_string(), "watcher".to_string()]),
        "descriptive subject, not first-token file"
    );
    let literal = interpret_structure("simple.rs");
    assert_eq!(literal.operation, Operation::Lookup);
    assert!(matches!(literal.subject, Subject::Exact(_)));
    // Exact addresses win regardless of verbs.
    for query in ["symbol_id:42", "src/explain/mod.rs", "authenticate_user"] {
        let parsed = interpret_structure(query);
        assert!(
            matches!(parsed.subject, Subject::Exact(_)),
            "exact: {query}"
        );
    }
    // Caller asks vs topic nouns.
    assert_eq!(
        interpret_structure("who calls resolve_symbol_or_id?").operation,
        Operation::ListCallers
    );
    let budget = interpret_structure("which call sites use the output budget helper?");
    assert_eq!(budget.operation, Operation::ListCallers);
    assert_eq!(
        budget.subject,
        Subject::Descriptive(vec!["output".to_string(), "budget".to_string()]),
        "asking frame stripped, target terms kept"
    );
    assert_ne!(
        interpret_structure("how are call relationships extracted and resolved?").operation,
        Operation::ListCallers
    );
    assert_ne!(
        interpret_structure("how are call relationships extracted and resolved?").operation,
        Operation::ListCallers
    );
    assert_ne!(
        interpret_structure("how are call sites discovered?").operation,
        Operation::ListCallers
    );
    assert_ne!(
        interpret_structure("which graph database does it use for relationships?").operation,
        Operation::ListCallers
    );
    // Where-does-it-decide is a locate with a descriptive subject.
    let decide = interpret_structure("where does it decide between local and remote embeddings?");
    assert_eq!(decide.operation, Operation::Locate);
    assert!(matches!(decide.subject, Subject::Descriptive(_)));
    // Tour stays tour; start-reading is a descriptive tour subject, not exact.
    assert_eq!(
        interpret_structure("give me a tour of this repository").operation,
        Operation::Tour
    );
    // Punctuation inside a longer phrase never confers exactness.
    assert!(!matches!(
        interpret_structure("what is foo(bar)?").subject,
        Subject::Exact(_)
    ));
    assert!(!matches!(
        interpret_structure("see (file) for details").subject,
        Subject::Exact(_)
    ));
    // Unicode never becomes exact.
    assert!(!matches!(
        interpret_structure("Де розбирається файл конфігурації?").subject,
        Subject::Exact(_)
    ));
}

#[test]
fn what_uses_is_a_caller_ask() {
    use codanna::query::{Intent, Operation, Subject, classify, interpret_structure};
    // Fronted usage asks route like their `calls` twins; the verb is
    // asking frame, never subject vocabulary.
    for query in ["what uses fluent-llm?", "who uses the cache?"] {
        let parsed = interpret_structure(query);
        assert_eq!(parsed.operation, Operation::ListCallers, "{query}");
        let verdict = classify(query);
        assert_eq!(verdict.intent, Intent::CallerSeeking, "{query}");
        assert!(
            !verdict.subject.iter().any(|term| term == "uses"),
            "uses stripped from verdict subject: {query}: {:?}",
            verdict.subject
        );
        match &parsed.subject {
            Subject::Descriptive(terms) => assert!(
                !terms.iter().any(|term| term == "uses"),
                "uses stripped from subject: {query}: {terms:?}"
            ),
            other => panic!("descriptive subject expected for {query}: {other:?}"),
        }
    }
    // Content terms (recall/rank vocabulary) strip the frame too.
    let content = codanna::query::query_content("what uses fluent-llm?");
    assert!(
        !content
            .content_terms
            .iter()
            .any(|term| term == "uses" || term == "what"),
        "frame stripped from content terms: {:?}",
        content.content_terms
    );
    // Transitive mechanism asks keep their conceptual route.
    assert_ne!(
        interpret_structure("how does the indexer use the walker?").operation,
        Operation::ListCallers
    );
}

#[test]
fn structured_controls_never_confer_exactness_or_caller_route() {
    use codanna::query::{Operation, Subject, interpret_structure};
    // Exact/file requests stay exact; descriptive never collapses.
    for query in ["symbol_id:99", "src/main.rs", "authenticate_user"] {
        let parsed = interpret_structure(query);
        assert!(
            matches!(parsed.subject, Subject::Exact(_)),
            "exact stays exact: {query}"
        );
    }
    // Genuine cards and topic-noun graph questions never become caller asks.
    for query in [
        "give me a tour of this repository",
        "explain the call graph",
        "how are call relationships extracted and resolved?",
        "does `codanna serve --https` work out of the box?",
        "what do I need in order to compile it?",
        "where do the integration tests live?",
    ] {
        let parsed = interpret_structure(query);
        assert_ne!(
            parsed.operation,
            Operation::ListCallers,
            "never caller: {query}"
        );
    }
    // Unresolved subjects abstain from resolution.
    let empty = interpret_structure("the and of");
    assert_eq!(empty.subject, Subject::Unresolved);
    assert_eq!(empty.operation, Operation::Unknown);
}

#[test]
fn topic_words_alone_never_force_card_on_task_questions() {
    use codanna::query::Intent;
    for query in [
        "what error-handling convention does this codebase use?",
        "how does the layout affect retrieval?",
        "what architecture does ParseStage use?",
        "which module builds the directory overview?",
        "how are folder conventions enforced?",
        "what is the layout of the indexing pipeline?",
    ] {
        assert_ne!(
            classify(query).intent,
            Intent::Orientation,
            "task question must not route to card: {query}"
        );
    }
    for query in [
        "what is this project about",
        "what does this project do?",
        "describe this codebase",
        "where does auth live",
        "where does the CLI live?",
        "where does it decide between local and remote embeddings?",
        "who owns this project",
        "who owns this project and what is the layout",
        "project layout overview",
        "what is the layout",
    ] {
        assert_eq!(
            classify(query).intent,
            Intent::Orientation,
            "pinned orientation control: {query}"
        );
    }
}

#[test]
fn tour_and_mechanism_frames_expose_operation_and_target() {
    use codanna::query::{
        Intent, Operation, Subject, interpret_structure, mechanism_action_target,
    };
    let tour = interpret_structure(
        "I am new here - what are the main pieces and where should I start reading?",
    );
    assert_eq!(tour.operation, Operation::Tour);
    assert_eq!(tour.subject, Subject::Unresolved);
    assert_eq!(
        classify("I am new here - what are the main pieces and where should I start reading?")
            .intent,
        Intent::Orientation
    );
    let explicit_tour = interpret_structure("give me a tour of this repository");
    assert_eq!(explicit_tour.operation, Operation::Tour);
    assert_eq!(explicit_tour.subject, Subject::Unresolved);

    let walkthrough = interpret_structure("walk me through what happens when I run index");
    assert_eq!(walkthrough.operation, Operation::Explain);
    assert_eq!(
        walkthrough.subject,
        Subject::Descriptive(vec!["index".to_string()])
    );
    assert_eq!(
        classify("walk me through what happens when I run index").intent,
        Intent::Conceptual
    );
    assert_eq!(
        mechanism_action_target("walk me through what happens when I run index"),
        Some(Subject::Descriptive(vec!["index".to_string()]))
    );
    let action = interpret_structure("what happens when I run build");
    assert_eq!(action.operation, Operation::Explain);
    assert_eq!(
        action.subject,
        Subject::Descriptive(vec!["build".to_string()])
    );
    assert_eq!(
        mechanism_action_target("what happens if a model endpoint is misconfigured?"),
        Some(Subject::Descriptive(vec![
            "model".to_string(),
            "endpoint".to_string(),
            "misconfigured".to_string()
        ]))
    );
    // Ordinary mechanism questions without an action frame expose the
    // structured subject but do not opt into action-target routing.
    assert_eq!(
        mechanism_action_target("how does indexing work end to end?"),
        None
    );
}

#[test]
fn procedure_frame_shape_has_one_shared_owner() {
    use codanna::query::{is_procedure_frame, is_procedure_frame_query};
    for term in [
        "way", "ways", "method", "methods", "step", "steps", "option", "options",
    ] {
        assert!(is_procedure_frame(term), "frame term: {term}");
    }
    assert!(!is_procedure_frame("install"));
    assert!(is_procedure_frame_query("what are the ways to install it?"));
    assert!(is_procedure_frame_query("steps to configure the tool"));
    assert!(!is_procedure_frame_query(
        "how does indexing work end to end?"
    ));
    // The docs owner re-exports the same predicate, no duplicate table.
    assert!(codanna::explain::docs::is_procedure_frame("steps"));
}

#[test]
fn route_controls_fixture_has_zero_regressions() {
    use codanna::query::{Operation, Subject, classify, classify_with_gates, interpret_structure};
    #[derive(serde::Deserialize)]
    struct Case {
        id: String,
        cohort: String,
        query: String,
        #[serde(default)]
        gate: Option<String>,
        #[serde(default)]
        legacy_intent: Option<String>,
        expected_intent: String,
        expected_operation: String,
        #[serde(default)]
        expected_subject: Option<Vec<String>>,
    }
    #[derive(serde::Deserialize)]
    struct Fixture {
        version: u32,
        cases: Vec<Case>,
    }
    let body = std::fs::read_to_string("tests/fixtures/route_controls.json")
        .expect("route control fixture reads");
    let fixture: Fixture = serde_json::from_str(&body).expect("route control fixture parses");
    assert_eq!(fixture.version, 1);
    let intent_name = |intent: Intent| match intent {
        Intent::Exact => "exact",
        Intent::Definition => "definition",
        Intent::CallerSeeking => "caller_seeking",
        Intent::Conceptual => "conceptual",
        Intent::Orientation => "orientation",
        Intent::Unknown => "unknown",
    };
    let operation_name = |operation: Operation| format!("{operation:?}");
    let mut target_matches = 0usize;
    let mut target_total = 0usize;
    let mut control_mismatches = Vec::new();
    for case in &fixture.cases {
        let verdict = match case.gate.as_deref() {
            Some("orientation_artifact_guard") => classify_with_gates(&case.query, true, true),
            Some(other) => panic!("unexpected route gate {other}"),
            None => classify(&case.query),
        };
        if let Some(legacy_intent) = case.legacy_intent.as_deref() {
            assert_eq!(
                intent_name(classify_with_gates(&case.query, true, false).intent),
                legacy_intent,
                "{}: gate-off intent preserved",
                case.id
            );
        }
        let parsed = interpret_structure(&case.query);
        let intent_ok = intent_name(verdict.intent) == case.expected_intent;
        let operation_ok = operation_name(parsed.operation) == case.expected_operation;
        let subject_ok =
            case.expected_subject
                .as_ref()
                .is_none_or(|expected| match &parsed.subject {
                    Subject::Descriptive(terms) => terms == expected,
                    Subject::Exact(term) => expected.len() == 1 && expected[0] == *term,
                    Subject::Unresolved => expected.is_empty(),
                });
        let ok = intent_ok && operation_ok && subject_ok;
        if case.cohort == "target" {
            target_total += 1;
            if ok {
                target_matches += 1;
            } else {
                panic!(
                    "target route mismatch {}: got {:?}/{:?}/{:?}, expected {}/{}/{:?}",
                    case.id,
                    verdict.intent,
                    parsed.operation,
                    parsed.subject,
                    case.expected_intent,
                    case.expected_operation,
                    case.expected_subject
                );
            }
        } else if !ok {
            control_mismatches.push(format!(
                "{}: got {:?}/{:?}/{:?}",
                case.id, verdict.intent, parsed.operation, parsed.subject
            ));
        }
    }
    assert!(target_total > 0, "target cohort is nonempty");
    assert_eq!(
        target_matches, target_total,
        "all target routes must match after calibration"
    );
    assert!(
        control_mismatches.is_empty(),
        "must-not-fire controls moved: {control_mismatches:?}"
    );
}
