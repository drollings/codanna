use codanna::cli::commands::explain::evidence::{
    EvidenceItem, collect, domain_of, scope_of,
};
use codanna::cli::commands::explain::interpret::ground_terms;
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
        gaps: Vec::new(),
        freshness: Freshness::Fresh,
        judge: None,
        domain: None,
        excerpt: format!("fn {symbol}()"),
    }
}

fn bare_item(symbol: &str) -> EvidenceItem {
    let mut item = synthetic_item(symbol);
    item.signature.clear();
    item.doc.clear();
    item
}

fn citation_for(symbol: &str) -> codanna::query::Citation {
    codanna::query::Citation {
        file: "src/demo.rs".to_string(),
        symbol: symbol.to_string(),
        symbol_id: 7,
        kind: "Function".to_string(),
        freshness: Freshness::Fresh,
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
fn decision_explain_order_prefers_content_and_trims() {
    use codanna::cli::commands::explain::evidence::order_and_trim;
    let mut items = vec![bare_item("b1"), synthetic_item("f1"), bare_item("b2")];
    let mut cites = vec![citation_for("b1"), citation_for("f1"), citation_for("b2")];
    order_and_trim(&mut items, &mut cites, 2, &["f".to_string(), "b".to_string()]);
    // Contentful floats above bare names; the trim keeps citations aligned.
    let names: Vec<&str> = items.iter().map(|item| item.symbol.as_str()).collect();
    assert_eq!(names, vec!["f1", "b1"]);
    let cited: Vec<&str> = cites.iter().map(|cite| cite.symbol.as_str()).collect();
    assert_eq!(cited, names);
}

#[test]
fn decision_explain_order_prefers_wider_coverage() {
    use codanna::cli::commands::explain::evidence::order_and_trim;
    let mut narrow = synthetic_item("parser");
    narrow.doc = "parses things".to_string();
    let mut wide = synthetic_item("python_parser");
    wide.doc = "python parser frontend".to_string();
    let mut items = vec![narrow, wide];
    let mut cites = vec![citation_for("parser"), citation_for("python_parser")];
    order_and_trim(&mut items, &mut cites, 8, &["python".to_string(), "parser".to_string()]);
    let names: Vec<&str> = items.iter().map(|item| item.symbol.as_str()).collect();
    assert_eq!(names, vec!["python_parser", "parser"]);
    assert_eq!(cites[0].symbol, "python_parser");
}

#[test]
fn decision_explain_order_floats_judged_relevant() {
    use codanna::cli::commands::explain::evidence::{JudgeMark, order_and_trim};
    let mut judged = bare_item("rel");
    judged.judge = Some(JudgeMark {
        label: "relevant".to_string(),
        confidence: 0.9,
        rung: "judged".to_string(),
    });
    let mut items = vec![synthetic_item("full"), judged];
    let mut cites = vec![citation_for("full"), citation_for("rel")];
    order_and_trim(&mut items, &mut cites, 8, &["rel".to_string(), "full".to_string()]);
    // Advisory relevance outranks content; input order breaks remaining ties.
    let names: Vec<&str> = items.iter().map(|item| item.symbol.as_str()).collect();
    assert_eq!(names, vec!["rel", "full"]);
    assert_eq!(cites[0].symbol, "rel");
}

#[test]
fn decision_explain_name_supplement_selects_and_dedups() {
    use codanna::cli::commands::explain::evidence::supplement_names;
    use std::collections::HashSet;
    let (_root, indexer) = workspace_fixture();
    let config = Settings {
        workspace_root: Some(_root.clone()),
        ..Default::default()
    };
    // Selection: names containing a subject term are recovered with excerpts.
    let mut seen = HashSet::new();
    let mut rows = Vec::new();
    let added = supplement_names(&indexer, &config, "what is Rectangle", &[], &mut seen, 2000, &mut rows);
    assert!(!added.is_empty(), "name matches serve");
    assert_eq!(added.len(), rows.len(), "rows track ids");
    for (item, citation) in &rows {
        assert!(item.symbol.to_lowercase().contains("rectangle"), "name binds: {}", item.symbol);
        assert_eq!(item.symbol_id, citation.symbol_id, "citation aligned");
        assert!(!item.excerpt.is_empty(), "judge input built");
    }
    // Dedup: a second pass over the same pool adds nothing.
    let mut again = Vec::new();
    let redone = supplement_names(&indexer, &config, "what is Rectangle", &[], &mut seen, 2000, &mut again);
    assert!(redone.is_empty() && again.is_empty(), "seen rows never re-serve");
}

#[test]
fn decision_explain_choice_floats_winner() {
    use codanna::decision::{DecideClient, JudgeBackend, judge_choice_best};
    use std::io::{Read, Write};
    // Scripted choice endpoint: always picks the second candidate.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind stub");
    let addr = listener.local_addr().expect("stub addr");
    let hits = std::sync::Arc::new(Mutex::new(0usize));
    let seen = std::sync::Arc::clone(&hits);
    std::thread::spawn(move || {
        for stream in listener.incoming().take(1) {
            let mut stream = stream.expect("stub accept");
            *seen.lock().unwrap() += 1;
            let mut buf = vec![0u8; 8192];
            let _ = stream.read(&mut buf);
            let payload = serde_json::json!({"answers": {"q1": {
                "type": "choice", "choice": "second",
                "probabilities": {"first": 0.2, "second": 0.8},
                "confidence": 0.8,
            }}})
            .to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    let backend = JudgeBackend::Remote(
        DecideClient::new(&format!("http://{addr}"), "probe-model", 2000).unwrap(),
    );
    let choice = judge_choice_best(
        &backend,
        &Settings::default(),
        "which candidate",
        &["first one".to_string(), "second one".to_string()],
    );
    assert_eq!(choice, Some(1), "winner position serves");
    assert_eq!(*hits.lock().unwrap(), 1, "one bulk call");
    // A single candidate is not a choice: no dial, no winner.
    let before = *hits.lock().unwrap();
    let none = judge_choice_best(&backend, &Settings::default(), "q", &["only".to_string()]);
    assert_eq!(none, None);
    assert_eq!(*hits.lock().unwrap(), before, "never dials a non-choice");
}

#[test]
fn decision_explain_grounding_keeps_only_cited_terms() {
    let context = "Project: calc\ncalculator arithmetic tools\ncalc.py :: calculator — calculate numbers";
    // Verbatim terms survive, in sorted order; the rest is dropped.
    assert_eq!(
        ground_terms("calculator, arithmetic, zebra", context),
        vec!["arithmetic".to_string(), "calculator".to_string()]
    );
    // Case-insensitive match against the context as shown.
    assert_eq!(
        ground_terms("Calculator", context),
        vec!["calculator".to_string()]
    );
    // Nothing cited, nothing kept.
    assert!(ground_terms("zebra, quantum", context).is_empty());
    assert!(ground_terms("", context).is_empty());
    assert!(ground_terms("calculator", "").is_empty());
}

#[test]
fn decision_explain_followup_rescues_thin_evidence() {
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("README.md"),
        "# Calc\ncalculator arithmetic tools\n",
    )
    .expect("write readme");
    std::fs::write(
        dir.path().join("calc.py"),
        "def calculator(x):\n    \"\"\"Calculate a number.\"\"\"\n    return x\n",
    )
    .expect("write fixture");
    let stub = stub_server("calculator, arithmetic");
    let mut settings = chat_settings(&stub.url);
    settings.index_path = dir.path().join("index");
    settings.workspace_root = Some(dir.path().to_path_buf());
    let mut indexer =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone()))
            .expect("facade builds");
    indexer
        .index_file(dir.path().join("calc.py").to_str().expect("utf8"))
        .expect("index fixture");
    let evidence = collect(&indexer, &settings, Intent::Unknown, "xyzzy unseen", 8, true);
    assert_eq!(evidence.followup_terms, vec!["arithmetic".to_string(), "calculator".to_string()]);
    assert!(
        evidence.items.iter().any(|item| item.symbol == "calculator"),
        "second recall serves the grounded term"
    );
    assert!(!evidence.doctrine_abstained || !evidence.items.is_empty());
    assert_eq!(*stub.hits.lock().unwrap(), 1, "one interpretation call");
}

#[test]
fn decision_explain_followup_drops_uncited_terms() {
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    let stub = stub_server("zebra, quantum");
    let mut settings = chat_settings(&stub.url);
    settings.index_path = dir.path().join("index");
    settings.workspace_root = Some(dir.path().to_path_buf());
    let indexer = facade_with(settings.clone());
    let evidence = collect(&indexer, &settings, Intent::Unknown, "xyzzy unseen", 8, true);
    assert!(evidence.followup_terms.is_empty(), "nothing cited, nothing kept");
    assert!(evidence.items.is_empty(), "still abstains");
    assert!(
        evidence.gaps.iter().any(|gap| gap.kind == "followup-uncited"),
        "names the refusal"
    );
}

#[test]
fn decision_explain_followup_respects_no_chat() {
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    let stub = stub_server("calculator");
    let mut settings = chat_settings(&stub.url);
    settings.index_path = dir.path().join("index");
    settings.workspace_root = Some(dir.path().to_path_buf());
    let indexer = facade_with(settings.clone());
    // allow_model=false: the pool stays as recalled, no dial, no terms.
    let evidence = collect(&indexer, &settings, Intent::Unknown, "xyzzy unseen", 8, false);
    assert!(evidence.followup_terms.is_empty());
    assert_eq!(*stub.hits.lock().unwrap(), 0, "never dials");
}

#[test]
fn decision_explain_interpretation_caches_across_runs() {
    use codanna::cli::commands::explain::interpret::cache_path;
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("README.md"),
        "# Calc\ncalculator arithmetic tools\n",
    )
    .expect("write readme");
    std::fs::write(
        dir.path().join("calc.py"),
        "def calculator(x):\n    \"\"\"Calculate a number.\"\"\"\n    return x\n",
    )
    .expect("write fixture");
    let stub = stub_server("calculator, arithmetic");
    let mut settings = chat_settings(&stub.url);
    settings.index_path = dir.path().join("index");
    settings.workspace_root = Some(dir.path().to_path_buf());
    let mut indexer =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone()))
            .expect("facade builds");
    indexer
        .index_file(dir.path().join("calc.py").to_str().expect("utf8"))
        .expect("index fixture");
    let run = |indexer: &codanna::indexing::facade::IndexFacade| {
        run(
            ExplainArgs {
                query: words("xyzzy unseen"),
                json: false,
                plan_only: false,
                limit: None,
                no_chat: false,
                trace: false,
            },
            indexer,
        )
    };
    // First run dials for interpretation plus synthesis; the cache file
    // lands beside the index.
    assert_eq!(run(&indexer), ExitCode::Success);
    assert_eq!(*stub.hits.lock().unwrap(), 2);
    assert!(cache_path(&settings).is_file(), "cache persists beside the index");
    // A direct collect reuses the cached interpretation with no new dial.
    let before = *stub.hits.lock().unwrap();
    let evidence = collect(&indexer, &settings, Intent::Unknown, "xyzzy unseen", 8, true);
    assert_eq!(*stub.hits.lock().unwrap(), before, "cached interpretation redials nothing");
    assert_eq!(evidence.followup_terms, vec!["arithmetic".to_string(), "calculator".to_string()]);
    assert!(evidence.items.iter().any(|item| item.symbol == "calculator"));
}

#[test]
fn decision_explain_collect_lists_file_members() {
    let (_root, indexer) = workspace_fixture();
    let config = Settings {
        workspace_root: Some(_root.clone()),
        ..Default::default()
    };
    let evidence = collect(&indexer, &config, Intent::Exact, "simple.rs", 8, false);
    assert!(!evidence.items.is_empty(), "file members serve");
    assert_eq!(evidence.scope, "file");
    assert!(evidence.items.iter().all(|item| item.file.ends_with("simple.rs")));
    assert!(evidence.items.iter().any(|item| item.symbol == "add"));
    let missing = collect(&indexer, &config, Intent::Exact, "src/nope.rs", 8, false);
    assert!(missing.items.is_empty());
    assert_eq!(missing.scope, "none");
    assert!(missing.gaps.iter().any(|gap| gap.detail.contains("not an indexed file")));
}

#[test]
fn decision_explain_graph_expansion_reaches_callees() {
    // Caller/callee pair sharing no other term: the callee is reachable
    // only through the relationship graph, never through lexical overlap.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("mechanism.rs"),
        "fn orchestrator() {\n    worker_step();\n    worker_step();\n}\nfn worker_step() {}\n",
    )
    .expect("write fixture");
    let settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        recall: RecallConfig::default(),
        ..Default::default()
    };
    let mut indexer =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone()))
            .expect("facade builds");
    indexer
        .index_file(dir.path().join("mechanism.rs").to_str().expect("utf8"))
        .expect("index fixture");
    let evidence = collect(&indexer, &settings, Intent::Conceptual, "orchestrator", 8, false);
    let names: Vec<&str> = evidence.items.iter().map(|item| item.symbol.as_str()).collect();
    assert!(names.contains(&"orchestrator"), "seed serves: {names:?}");
    assert!(names.contains(&"worker_step"), "graph expansion serves callees: {names:?}");
    assert!(evidence.items.len() <= 8, "serving limit holds");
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
    let evidence = collect(&indexer, &Settings::default(), Intent::Unknown, "xyzzy unseen", 8, false);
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
fn decision_explain_ranking_reply_parses_positions_only() {
    use codanna::cli::commands::explain::synthesize::parse_ranking;
    assert_eq!(parse_ranking("3, 1, 2", 3), Some(vec![2, 0, 1]));
    assert_eq!(parse_ranking("2,1", 2), Some(vec![1, 0]));
    // Anything else declines: prose, gaps, dupes, out-of-range, empties.
    assert_eq!(parse_ranking("the first one", 2), None);
    assert_eq!(parse_ranking("1, 3", 3), None);
    assert_eq!(parse_ranking("1, 1, 2", 3), None);
    assert_eq!(parse_ranking("1, 5", 2), None);
    assert_eq!(parse_ranking("", 2), None);
    assert_eq!(parse_ranking("1", 0), None);
}

#[test]
fn decision_explain_rerank_applies_valid_permutations() {
    use codanna::cli::commands::explain::evidence::apply_permutation;
    let mut items = vec![synthetic_item("a"), synthetic_item("b")];
    let mut cites = vec![citation_for("a"), citation_for("b")];
    apply_permutation(&mut items, &mut cites, &[1, 0]);
    assert_eq!(items[0].symbol, "b");
    assert_eq!(cites[0].symbol, "b");
    // Broken permutations never orphan citations.
    let mut items = vec![synthetic_item("a"), synthetic_item("b")];
    let mut cites = vec![citation_for("a"), citation_for("b")];
    apply_permutation(&mut items, &mut cites, &[0, 0]);
    assert_eq!(items[0].symbol, "a");
    assert_eq!(cites[0].symbol, "a");
}

#[test]
fn decision_explain_rerank_orders_and_falls_back() {
    use codanna::cli::commands::explain::synthesize::rerank;
    // Valid permutation reorders; the stub names positions, never content.
    let stub = stub_server("2, 1");
    let settings = chat_settings(&stub.url);
    let items = vec![synthetic_item("alpha"), synthetic_item("beta")];
    let (order, gap) = rerank(&settings, "which one", "definition", &items);
    assert_eq!(order, Some(vec![1, 0]));
    assert!(gap.is_none());
    assert_eq!(*stub.hits.lock().unwrap(), 1);
    // Garbage keeps deterministic order with a named gap.
    let stub = stub_server("the second one looks best");
    let settings = chat_settings(&stub.url);
    let (order, gap) = rerank(&settings, "which one", "definition", &items);
    assert_eq!(order, None);
    assert_eq!(gap.map(|g| g.kind), Some("rerank-ignored".to_string()));
    // A single row never dials: nothing to order.
    let stub = stub_server("1");
    let settings = chat_settings(&stub.url);
    let (order, _) = rerank(&settings, "which one", "definition", &items[..1]);
    assert_eq!(order, None);
    assert_eq!(*stub.hits.lock().unwrap(), 0);
}

#[test]
fn decision_explain_collect_resolves_single_symbol() {
    let (_root, indexer) = workspace_fixture();
    let config = Settings {
        workspace_root: Some(_root.clone()),
        ..Default::default()
    };
    let evidence = collect(&indexer, &config, Intent::Definition, "what is multiply", 8, false);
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
    let evidence = collect(&indexer, &config, Intent::Definition, "what is Rectangle", 8, false);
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
    let evidence = collect(&indexer, &config, Intent::Definition, "what is multiply", 8, false);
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
            reranked: false,
        followup: Vec::new(),
        interpreted: false,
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
        "definition",
        "single-symbol",
        "general",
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
        "definition",
        "single-symbol",
        "general",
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
fn decision_explain_synthesize_declines_tool_calls() {
    use codanna::cli::commands::explain::synthesize::is_tool_call_hallucination;
    assert!(is_tool_call_hallucination("[bash(command='grep -rn foo .')]"));
    assert!(is_tool_call_hallucination("[tool(search='foo')]"));
    assert!(!is_tool_call_hallucination("`multiply` in simple.rs scales."));
    let stub = stub_server("[bash(command='grep -rn multiply .')]");
    let settings = chat_settings(&stub.url);
    let synthesis = synthesize(
        &settings,
        "who calls multiply",
        "caller_seeking",
        "multi-symbol",
        "general",
        "evidence",
        &["multiply".to_string()],
        "FALLBACK",
    );
    assert_eq!(synthesis.body, "FALLBACK", "tool calls never serve");
    assert!(synthesis.model.is_none());
    assert_eq!(synthesis.gap.map(|g| g.kind), Some("synthesis-toolcall".to_string()));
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
    // --no-chat: the pool stays as recalled, nothing dials, abstention stands.
    let code = run(
        ExplainArgs {
            query: words("xyzzy unseen thing"),
            json: false,
            plan_only: false,
            limit: None,
            no_chat: true,
            trace: false,
        },
        &indexer,
    );
    assert_eq!(code, ExitCode::Success);
    assert_eq!(*stub.hits.lock().unwrap(), 0, "abstention dials nothing");
}

#[test]
fn decision_explain_abstention_allows_one_rescue_dial() {
    let stub = stub_server("calculator, arithmetic");
    // Empty temp index with chat on: at most the single interpretation
    // call dials; the second recall still runs dry, so abstention stands.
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
    assert_eq!(*stub.hits.lock().unwrap(), 1, "only the rescue attempt dials");
}
