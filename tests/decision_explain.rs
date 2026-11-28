use codanna::cli::commands::explain::evidence::{
    EvidenceItem, collect, domain_of, scope_of,
};
use codanna::cli::commands::explain::synthesize::{
    deterministic_digest, prompt_evidence, reply_cites_evidence, synthesize,
};
use codanna::cli::commands::explain::{
    ExplainArgs, intent_label, plan, planned_searches, render_json, render_text, run,
};
use codanna::cli::commands::explain::render::{
    Answer, Provenance, render_answer_json, render_markdown,
};
use codanna::config::{RecallConfig, Settings};
use codanna::io::ExitCode;
use codanna::query::{Freshness, Intent};
use std::sync::{Arc, Mutex};

fn words(question: &str) -> Vec<String> {
    question.split_whitespace().map(str::to_string).collect()
}

fn facade() -> codanna::indexing::facade::IndexFacade {
    let dir = tempfile::tempdir().expect("tempdir");
    // Leaked on purpose: the facade reads the index path after return.
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    facade_with(Settings {
        index_path: dir.path().join("index"),
        workspace_root: None,
        recall: RecallConfig::default(),
        ..Default::default()
    })
}

fn facade_with(settings: Settings) -> codanna::indexing::facade::IndexFacade {
    codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade builds")
}

/// Temp workspace with the simple fixture indexed (lexical only, hermetic).
fn workspace_fixture() -> (std::path::PathBuf, codanna::indexing::facade::IndexFacade) {
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::copy(
        "tests/fixtures/simple.rs",
        dir.path().join("simple.rs"),
    )
    .expect("copy fixture");
    let settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        recall: RecallConfig::default(),
        ..Default::default()
    };
    let mut indexer =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
            .expect("facade builds");
    indexer
        .index_file(dir.path().join("simple.rs").to_str().expect("utf8"))
        .expect("index fixture");
    (dir.path().to_path_buf(), indexer)
}

fn synthetic_item(symbol: &str) -> EvidenceItem {
    EvidenceItem {
        file: "src/demo.rs".to_string(),
        symbol: symbol.to_string(),
        symbol_id: 7,
        kind: "Function".to_string(),
        signature: format!("fn {symbol}()"),
        doc: format!("Does {symbol} things."),
        callers: vec!["caller_one".to_string()],
        callees: Vec::new(),
        freshness: Freshness::Fresh,
        judge: None,
        domain: None,
        excerpt: format!("fn {symbol}()"),
    }
}

#[test]
fn decision_explain_plans_route_each_intent() {
    let cases: &[(&str, Intent, &[&str])] = &[
        ("symbol_id:42", Intent::Exact, &["find_symbol"]),
        ("what is IndexFacade", Intent::Definition, &["find_symbol", "search_symbols"]),
        ("who calls process_file", Intent::CallerSeeking, &["find_callers", "get_calls"]),
        ("how does the ladder work", Intent::Conceptual, &["semantic_search_with_context"]),
        ("where does auth live", Intent::Orientation, &["project_card"]),
        (
            "flibbertigibbet wobble quark",
            Intent::Unknown,
            &["search_symbols", "semantic_search_with_context"],
        ),
    ];
    for (question, intent, searches) in cases {
        let planned = plan(&words(question)).expect("question plans");
        assert_eq!(planned.intent, intent_label(*intent), "intent: {question:?}");
        let expected: Vec<String> = searches.iter().map(|s| s.to_string()).collect();
        assert_eq!(planned.planned_searches, expected, "searches: {question:?}");
        assert!(!planned.planned_searches.is_empty(), "never plans nothing");
        // Same question always plans the same bytes.
        let repeat = plan(&words(question)).expect("repeat plans");
        assert_eq!(planned, repeat, "deterministic: {question:?}");
        // One label per intent; the table covers every routing target.
        assert_eq!(planned_searches(*intent).len(), searches.len());
    }
}

#[test]
fn decision_explain_corpus_routes_frozen_questions() {
    #[derive(serde::Deserialize)]
    struct Case {
        id: String,
        question: String,
        intent: String,
        searches: Vec<String>,
    }
    #[derive(serde::Deserialize)]
    struct Corpus {
        version: u32,
        cases: Vec<Case>,
    }
    let body = std::fs::read_to_string("tests/fixtures/explain_corpus.json")
        .expect("corpus reads");
    let corpus: Corpus = serde_json::from_str(&body).expect("corpus parses");
    assert_eq!(corpus.version, 1);
    assert!(!corpus.cases.is_empty(), "corpus is never empty");
    for case in &corpus.cases {
        let planned = plan(&words(&case.question)).expect("case plans");
        assert_eq!(planned.intent, case.intent, "intent: {}", case.id);
        assert_eq!(planned.planned_searches, case.searches, "searches: {}", case.id);
    }
}

#[test]
fn decision_explain_blank_question_is_a_usage_error() {
    for empty in [vec![], words(""), words("   ")] {
        let err = plan(&empty).expect_err("blank must not plan");
        assert!(err.contains("question"), "names the fix: {err}");
    }
    let indexer = facade();
    for plan_only in [false, true] {
        let code = run(
            ExplainArgs {
                query: vec![],
                json: false,
                plan_only,
                limit: None,
                no_chat: true,
                trace: false,
            },
            &indexer,
        );
        assert_eq!(code, ExitCode::GeneralError);
    }
}

#[test]
fn decision_explain_renders_are_twins() {
    let planned = plan(&words("who calls process_file")).expect("plans");
    let text = render_text(&planned);
    assert!(text.contains("caller_seeking"), "text names intent:\n{text}");
    for search in &planned.planned_searches {
        assert!(text.contains(search.as_str()), "text names {search}:\n{text}");
    }
    let json = render_json(&planned);
    assert_eq!(json["intent"], serde_json::json!("caller_seeking"));
    assert_eq!(json["query"], serde_json::json!("who calls process_file"));
    let confidence = json["confidence"].as_f64().expect("number");
    assert!((confidence - 0.9).abs() < 1e-6, "rounded: {confidence}");
    let json_searches = json["planned_searches"].as_array().expect("array");
    assert_eq!(json_searches.len(), planned.planned_searches.len());
    for (value, search) in json_searches.iter().zip(planned.planned_searches.iter()) {
        assert_eq!(value.as_str(), Some(search.as_str()));
    }
}

#[test]
fn decision_explain_run_succeeds_without_dialing() {
    // No endpoint is configured here; planning must still succeed.
    let settings = Settings::default();
    assert!(codanna::decision::ChatClient::for_settings(&settings).is_none());
    let indexer = facade();
    for json in [false, true] {
        let code = run(
            ExplainArgs {
                query: words("what is IndexFacade"),
                json,
                plan_only: true,
                limit: None,
                no_chat: true,
                trace: false,
            },
            &indexer,
        );
        assert_eq!(code, ExitCode::Success);
    }
}

#[test]
fn decision_explain_flag_parses() {
    use codanna::cli::args::Commands;
    use clap::Parser;
    #[derive(clap::Parser)]
    struct Probe {
        #[command(subcommand)]
        command: Commands,
    }
    let probe = Probe::try_parse_from([
        "codanna", "explain", "who", "calls", "foo", "--json", "--no-chat", "--trace",
        "--limit", "4", "--plan",
    ])
    .expect("flag parses");
    match probe.command {
        Commands::Explain { query, json, plan, limit, no_chat, trace } => {
            assert_eq!(query, vec!["who", "calls", "foo"]);
            assert!(json && plan && no_chat && trace);
            assert_eq!(limit, Some(4));
        }
        _ => panic!("explain subcommand"),
    }
}

#[test]
fn decision_explain_scope_and_domain_rank_deterministically() {
    assert_eq!(scope_of(Intent::Orientation, 0, false), "project");
    assert_eq!(scope_of(Intent::Exact, 0, false), "none");
    assert_eq!(scope_of(Intent::Exact, 1, true), "single-symbol");
    assert_eq!(scope_of(Intent::Definition, 1, false), "multi-symbol");
    assert_eq!(scope_of(Intent::CallerSeeking, 3, true), "multi-symbol");
    assert_eq!(domain_of(&[]), "general");
    assert!(!domain_of(&["process".to_string(), "file".to_string()]).is_empty());
    // Same terms always rank the same domain.
    let terms = vec!["caller".to_string(), "graph".to_string()];
    assert_eq!(domain_of(&terms), domain_of(&terms));
}

#[test]
fn decision_explain_evidence_bar_binds_claims() {
    assert!(reply_cites_evidence("See `process_file` for details.", &["process_file".to_string()]));
    assert!(reply_cites_evidence("PROCESS_FILE scaled.", &["process_file".to_string()]));
    assert!(!reply_cites_evidence("The code is fine.", &["process_file".to_string()]));
    assert!(!reply_cites_evidence("Anything.", &[]));
    assert!(!reply_cites_evidence("Anything.", &["".to_string()]));
}

#[test]
fn decision_explain_prompt_budget_labels_overflow() {
    let items: Vec<EvidenceItem> = (0..60).map(|i| synthetic_item(&format!("symbol_{i}"))).collect();
    let (text, dropped) = prompt_evidence(&items);
    assert!(text.len() <= 2_500 + 600, "budget holds: {}", text.len());
    assert!(dropped > 0, "overflow is labelled, never silent");
    assert_eq!(dropped + text.matches("[src/demo.rs").count(), items.len());
    // Small sets fit whole.
    let few = vec![synthetic_item("only")];
    let (whole, missed) = prompt_evidence(&few);
    assert_eq!(missed, 0);
    assert!(whole.contains("only"));
}

#[test]
fn decision_explain_digest_serves_citations_without_dialing() {
    let items = vec![synthetic_item("multiply")];
    let digest = deterministic_digest(&items);
    assert!(digest.contains("`src/demo.rs :: multiply`"), "cites file and symbol:\n{digest}");
    assert!(digest.contains("fn multiply()"), "carries the signature:\n{digest}");
    assert!(digest.contains("caller_one"), "names callers:\n{digest}");
}

#[test]
fn decision_explain_collect_abstains_honestly_on_empty_index() {
    let indexer = facade();
    let evidence = collect(&indexer, &Settings::default(), Intent::Unknown, "xyzzy unseen", 8);
    assert!(evidence.items.is_empty());
    assert_eq!(evidence.scope, "none");
    let code = run(
        ExplainArgs {
            query: words("xyzzy unseen thing"),
            json: false,
            plan_only: false,
            limit: None,
            no_chat: false,
            trace: false,
        },
        &indexer,
    );
    assert_eq!(code, ExitCode::Success, "abstention is an honest answer");
}

#[test]
fn decision_explain_collect_resolves_single_symbol() {
    let (_root, indexer) = workspace_fixture();
    let config = Settings {
        workspace_root: Some(_root.clone()),
        ..Default::default()
    };
    let evidence = collect(&indexer, &config, Intent::Definition, "what is multiply", 8);
    assert!(!evidence.items.is_empty(), "fixture symbol resolves");
    assert_eq!(evidence.scope, "single-symbol");
    assert!(evidence.answer_keys.iter().any(|key| key == "multiply"));
    let first = &evidence.items[0];
    assert_eq!(first.symbol, "multiply");
    assert!(first.file.ends_with("simple.rs"));
    assert_eq!(first.freshness, Freshness::Fresh);
    // Citations mirror rows one for one.
    assert_eq!(evidence.citations.len(), evidence.items.len());
}

#[test]
fn decision_explain_collect_recovers_original_case() {
    let (_root, indexer) = workspace_fixture();
    let config = Settings {
        workspace_root: Some(_root.clone()),
        ..Default::default()
    };
    // Steering lowercases the target; the original-case retry recovers it.
    let evidence = collect(&indexer, &config, Intent::Definition, "what is Rectangle", 8);
    assert!(!evidence.items.is_empty(), "CamelCase symbol resolves");
    assert_eq!(evidence.scope, "single-symbol");
    assert_eq!(evidence.items[0].symbol, "Rectangle");
}

#[test]
fn decision_explain_answer_renders_carry_citations() {
    let (_root, indexer) = workspace_fixture();
    let config = Settings {
        workspace_root: Some(_root.clone()),
        ..Default::default()
    };
    let evidence = collect(&indexer, &config, Intent::Definition, "what is multiply", 8);
    let answer = Answer {
        query: "what is multiply".to_string(),
        intent: "definition".to_string(),
        confidence: 0.85,
        subject: vec!["multiply".to_string()],
        domain: evidence.domain.clone(),
        scope: evidence.scope.clone(),
        planned_searches: vec!["find_symbol".to_string(), "search_symbols".to_string()],
        body: "FALLBACK BODY".to_string(),
        evidence: evidence.items.clone(),
        gaps: evidence.gaps.clone(),
        provenance: Provenance {
            route: "steer single-symbol".to_string(),
            auth: evidence.auth.clone(),
            judged: 0,
            rungs: Vec::new(),
            degraded: false,
            model: None,
        },
    };
    let text = render_markdown(&answer, true);
    assert!(text.starts_with("# explain: what is multiply"), "markdown header:\n{text}");
    assert!(text.contains("simple.rs :: multiply"), "cites evidence:\n{text}");
    assert!(text.contains("multiply"), "names the symbol:\n{text}");
    assert!(text.contains("## Provenance"), "trace renders provenance:\n{text}");
    let json = render_answer_json(&answer);
    assert_eq!(json["scope"], serde_json::json!("single-symbol"));
    let rows = json["evidence"].as_array().expect("array");
    assert_eq!(rows.len(), answer.evidence.len(), "twins share rows");
    assert_eq!(rows[0]["symbol"], serde_json::json!("multiply"));
}

/// Scripted OpenAI-compatible stub: fixed reply, counts requests.
struct Stub {
    url: String,
    hits: Arc<Mutex<usize>>,
}

fn stub_server(reply: &'static str) -> Stub {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind stub");
    let addr = listener.local_addr().expect("stub addr");
    let hits: Arc<Mutex<usize>> = Arc::new(Mutex::new(0));
    let seen = Arc::clone(&hits);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.expect("stub accept");
            *seen.lock().unwrap() += 1;
            let mut buf = vec![0u8; 8192];
            let _ = stream.read(&mut buf);
            let payload =
                serde_json::json!({"choices": [{"message": {"role": "assistant", "content": reply}}]})
                    .to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    Stub { url: format!("http://{addr}"), hits }
}

fn chat_settings(url: &str) -> Settings {
    let mut settings = Settings::default();
    settings.models.chat.enabled = true;
    settings.models.chat.base_url = url.to_string();
    settings.models.chat.model = "probe-model".to_string();
    settings.models.chat.timeout_ms = 5_000;
    settings
}

#[test]
fn decision_explain_synthesize_serves_cited_prose() {
    let stub = stub_server("`multiply` in simple.rs scales its inputs.");
    let settings = chat_settings(&stub.url);
    let synthesis = synthesize(
        &settings,
        "what is multiply",
        "evidence",
        &["multiply".to_string()],
        "FALLBACK",
    );
    assert_eq!(synthesis.body, "`multiply` in simple.rs scales its inputs.");
    let model = synthesis.model.expect("model composed");
    assert_eq!(model.model, "probe-model");
    assert!(model.redacted);
    assert!(synthesis.gap.is_none());
    assert_eq!(*stub.hits.lock().unwrap(), 1);
}

#[test]
fn decision_explain_synthesize_falls_back_when_uncited() {
    let stub = stub_server("The code is fine and fast.");
    let settings = chat_settings(&stub.url);
    let synthesis = synthesize(
        &settings,
        "what is multiply",
        "evidence",
        &["multiply".to_string()],
        "FALLBACK",
    );
    assert_eq!(synthesis.body, "FALLBACK", "uncited prose never serves");
    assert!(synthesis.model.is_none());
    let gap = synthesis.gap.expect("names the fall back");
    assert_eq!(gap.kind, "synthesis-uncited");
}

#[test]
fn decision_explain_abstention_never_dials() {
    let stub = stub_server("`multiply` does things.");
    // Empty temp index: recall runs dry, so the stub must see nothing.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    let mut settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: None,
        recall: RecallConfig::default(),
        ..Default::default()
    };
    settings.models.chat.enabled = true;
    settings.models.chat.base_url = stub.url.clone();
    settings.models.chat.model = "probe-model".to_string();
    settings.models.chat.timeout_ms = 5_000;
    let indexer = facade_with(settings);
    let code = run(
        ExplainArgs {
            query: words("xyzzy unseen thing"),
            json: false,
            plan_only: false,
            limit: None,
            no_chat: false,
            trace: false,
        },
        &indexer,
    );
    assert_eq!(code, ExitCode::Success);
    assert_eq!(*stub.hits.lock().unwrap(), 0, "abstention dials nothing");
}
