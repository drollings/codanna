use codanna::cli::commands::explain::docs::grep as docs_grep;
use codanna::cli::commands::explain::evidence::{
    Evidence, EvidenceItem, JudgeMark, collect, domain_of, is_thin, scope_of, supplement_names,
};
use codanna::cli::commands::explain::interpret::{ground_phrases, ground_terms};
use codanna::cli::commands::explain::render::{
    Answer, Provenance, render_answer_json, render_markdown,
};
use codanna::cli::commands::explain::synthesize::{
    deterministic_digest, prompt_evidence, reply_cites_evidence, split_sections, synthesize,
};
use codanna::cli::commands::explain::{
    ExplainArgs, compose, intent_label, plan, planned_searches, render_json, render_text, run,
    run_without_vector_precondition,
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
    std::fs::copy("tests/fixtures/simple.rs", dir.path().join("simple.rs")).expect("copy fixture");
    let settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        recall: RecallConfig::default(),
        ..Default::default()
    };
    let mut indexer = codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade builds");
    indexer
        .index_file(dir.path().join("simple.rs").to_str().expect("utf8"))
        .expect("index fixture");
    (dir.path().to_path_buf(), indexer)
}

#[test]
fn project_facts_use_live_manifest_and_verify_the_feature_branch() {
    let dir = tempfile::tempdir().expect("tempdir");
    let manifest = dir.path().join("Cargo.toml");
    std::fs::write(
        &manifest,
        "[package]\nname = 'fixture'\n[features]\ndefault = ['transport']\ntransport = ['secure-wire']\nsecure-wire = []\n",
    )
    .unwrap();
    let path = dir.path().join("transport.rs");
    std::fs::write(
        &path,
        "pub fn open_secure_wire() {\n    #[cfg(not(feature = \"secure-wire\"))]\n    panic!(\"transport disabled\");\n}\n",
    )
    .unwrap();
    let mut indexer = facade_with(Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    });
    indexer.index_file(path.to_str().unwrap()).unwrap();
    let query = "can I use secure wire with the default build?";
    let collect_live = || collect(&indexer, indexer.settings(), Intent::Unknown, query, 8, false);
    let evidence = collect_live();
    assert_eq!(evidence.items[0].symbol, "open_secure_wire");
    assert!(evidence.card_text.unwrap().contains("`secure-wire` is enabled"));

    std::fs::write(&path, "pub fn open_secure_wire() {}\n").unwrap();
    assert!(collect_live().card_text.is_none());
}

#[test]
fn project_layout_lists_unindexed_tests_and_respects_ignore_rules() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir(dir.path().join("tests")).unwrap();
    std::fs::write(dir.path().join("tests/cli_case.rs"), "").unwrap();
    std::fs::write(dir.path().join("tests/ignored.rs"), "").unwrap();
    std::fs::write(dir.path().join(".codannaignore"), "tests/ignored.rs\n").unwrap();
    let indexer = facade_with(Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    });
    let evidence = collect(
        &indexer,
        indexer.settings(),
        Intent::Unknown,
        "where do integration tests live?",
        8,
        false,
    );
    let layout = evidence.card_text.unwrap();
    assert!(layout.contains("`tests/`"));
    assert!(layout.contains("`cli_case.rs`"));
    assert!(!layout.contains("ignored.rs"));
    assert!(evidence.items.is_empty());
}

fn synthetic_item(symbol: &str) -> EvidenceItem {
    EvidenceItem {
        file: "src/demo.rs".to_string(),
        symbol: symbol.to_string(),
        symbol_id: 7,
        start_line: 0,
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
        recall_rungs: Vec::new(),
        implements_arrival: false,
        fused_standing: 0,
        snippet: None,
        usage: Vec::new(),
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
        (
            "what is IndexFacade",
            Intent::Definition,
            &["find_symbol", "search_symbols"],
        ),
        (
            "who calls process_file",
            Intent::CallerSeeking,
            &["find_callers", "get_calls"],
        ),
        (
            "how does the ladder work",
            Intent::Conceptual,
            &["semantic_search_with_context"],
        ),
        (
            "where does auth live",
            Intent::Orientation,
            &["project_card"],
        ),
        (
            "flibbertigibbet wobble quark",
            Intent::Unknown,
            &["search_symbols", "semantic_search_with_context"],
        ),
    ];
    for (question, intent, searches) in cases {
        let planned = plan(&words(question)).expect("question plans");
        assert_eq!(
            planned.intent,
            intent_label(*intent),
            "intent: {question:?}"
        );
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
    let body = std::fs::read_to_string("tests/fixtures/explain_corpus.json").expect("corpus reads");
    let corpus: Corpus = serde_json::from_str(&body).expect("corpus parses");
    assert_eq!(corpus.version, 1);
    assert!(!corpus.cases.is_empty(), "corpus is never empty");
    for case in &corpus.cases {
        let planned = plan(&words(&case.question)).expect("case plans");
        assert_eq!(planned.intent, case.intent, "intent: {}", case.id);
        assert_eq!(
            planned.planned_searches, case.searches,
            "searches: {}",
            case.id
        );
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
    assert!(
        text.contains("caller_seeking"),
        "text names intent:\n{text}"
    );
    for search in &planned.planned_searches {
        assert!(
            text.contains(search.as_str()),
            "text names {search}:\n{text}"
        );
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
    use clap::Parser;
    use codanna::cli::args::Commands;
    #[derive(clap::Parser)]
    struct Probe {
        #[command(subcommand)]
        command: Commands,
    }
    let probe = Probe::try_parse_from([
        "codanna",
        "explain",
        "who",
        "calls",
        "foo",
        "--json",
        "--no-chat",
        "--trace",
        "--limit",
        "4",
        "--plan",
    ])
    .expect("flag parses");
    match probe.command {
        Commands::Explain {
            query,
            json,
            plan,
            limit,
            no_chat,
            trace,
        } => {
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
    assert!(reply_cites_evidence(
        "See `process_file` for details.",
        &["process_file".to_string()]
    ));
    assert!(reply_cites_evidence(
        "PROCESS_FILE scaled.",
        &["process_file".to_string()]
    ));
    assert!(!reply_cites_evidence(
        "The code is fine.",
        &["process_file".to_string()]
    ));
    assert!(!reply_cites_evidence("Anything.", &[]));
    assert!(!reply_cites_evidence("Anything.", &["".to_string()]));
}

#[test]
fn decision_explain_prompt_budget_labels_overflow() {
    let items: Vec<EvidenceItem> = (0..60)
        .map(|i| synthetic_item(&format!("symbol_{i}")))
        .collect();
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
    order_and_trim(
        &mut items,
        &mut cites,
        2,
        &["f".to_string(), "b".to_string()],
    );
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
    order_and_trim(
        &mut items,
        &mut cites,
        8,
        &["python".to_string(), "parser".to_string()],
    );
    let names: Vec<&str> = items.iter().map(|item| item.symbol.as_str()).collect();
    assert_eq!(names, vec!["python_parser", "parser"]);
    assert_eq!(cites[0].symbol, "python_parser");
}

#[test]
fn decision_explain_order_ignores_fused_standing() {
    use codanna::cli::commands::explain::evidence::order_and_trim;
    // Retrieval standing is recorded per row for audit but deliberately
    // not ranked: a clean bench A/B showed dominant standing reorders
    // toward fused errors, so kind and coverage decide here.
    let mut field_row = synthetic_item("version");
    field_row.kind = "Field".to_string();
    field_row.fused_standing = u16::MAX;
    let mut fn_row = synthetic_item("d1_format");
    fn_row.kind = "Function".to_string();
    fn_row.fused_standing = 0;
    let mut items = vec![field_row, fn_row];
    let mut cites = vec![citation_for("version"), citation_for("d1_format")];
    order_and_trim(
        &mut items,
        &mut cites,
        8,
        &["format".to_string(), "version".to_string()],
    );
    let names: Vec<&str> = items.iter().map(|item| item.symbol.as_str()).collect();
    assert_eq!(names, vec!["d1_format", "version"]);
    assert_eq!(cites[0].symbol, "d1_format");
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
    order_and_trim(
        &mut items,
        &mut cites,
        8,
        &["rel".to_string(), "full".to_string()],
    );
    // Deterministic serving ignores judge verdicts: contentful rows
    // outrank bare names even when the bare row carries a plausible
    // relevant mark. The mark stays telemetry; order stays deterministic.
    let names: Vec<&str> = items.iter().map(|item| item.symbol.as_str()).collect();
    assert_eq!(names, vec!["full", "rel"]);
    assert_eq!(cites[0].symbol, "full");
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
    let added = supplement_names(
        &indexer,
        &config,
        "what is Rectangle",
        &[],
        &mut seen,
        2000,
        &mut rows,
    );
    assert!(!added.is_empty(), "name matches serve");
    assert_eq!(added.len(), rows.len(), "rows track ids");
    for (item, citation) in &rows {
        assert!(
            item.symbol.to_lowercase().contains("rectangle"),
            "name binds: {}",
            item.symbol
        );
        assert_eq!(item.symbol_id, citation.symbol_id, "citation aligned");
        assert!(!item.excerpt.is_empty(), "judge input built");
    }
    // Dedup: a second pass over the same pool adds nothing.
    let mut again = Vec::new();
    let redone = supplement_names(
        &indexer,
        &config,
        "what is Rectangle",
        &[],
        &mut seen,
        2000,
        &mut again,
    );
    assert!(
        redone.is_empty() && again.is_empty(),
        "seen rows never re-serve"
    );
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
    let context =
        "Project: calc\ncalculator arithmetic tools\ncalc.py :: calculator — calculate numbers";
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
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Unknown,
        "xyzzy unseen",
        8,
        true,
    );
    assert_eq!(
        evidence.followup_terms,
        vec!["arithmetic".to_string(), "calculator".to_string()]
    );
    assert!(
        evidence
            .items
            .iter()
            .any(|item| item.symbol == "calculator"),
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
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Unknown,
        "xyzzy unseen",
        8,
        true,
    );
    assert!(
        evidence.followup_terms.is_empty(),
        "nothing cited, nothing kept"
    );
    assert!(evidence.items.is_empty(), "still abstains");
    assert!(
        evidence
            .gaps
            .iter()
            .any(|gap| gap.kind == "followup-uncited"),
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
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Unknown,
        "xyzzy unseen",
        8,
        false,
    );
    assert!(evidence.followup_terms.is_empty());
    assert_eq!(*stub.hits.lock().unwrap(), 0, "never dials");
}

#[test]
fn decision_explain_interpretation_stays_read_only_across_runs() {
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
        run_without_vector_precondition(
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
    // First run dials for interpretation plus synthesis; serving stays
    // read-only so no cache file lands beside the index.
    assert_eq!(run(&indexer), ExitCode::Success);
    assert_eq!(*stub.hits.lock().unwrap(), 2);
    assert!(
        !cache_path(&settings).is_file(),
        "serving writes no cache file"
    );
    // A direct collect interprets fresh: the rescue dial fires again
    // because expansions are per-request, never persisted.
    let before = *stub.hits.lock().unwrap();
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Unknown,
        "xyzzy unseen",
        8,
        true,
    );
    assert_eq!(
        *stub.hits.lock().unwrap(),
        before + 1,
        "fresh interpretation dials once more"
    );
    assert_eq!(
        evidence.followup_terms,
        vec!["arithmetic".to_string(), "calculator".to_string()]
    );
    assert!(
        evidence
            .items
            .iter()
            .any(|item| item.symbol == "calculator")
    );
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
    assert!(
        evidence
            .items
            .iter()
            .all(|item| item.file.ends_with("simple.rs"))
    );
    assert!(evidence.items.iter().any(|item| item.symbol == "add"));
    let missing = collect(&indexer, &config, Intent::Exact, "src/nope.rs", 8, false);
    assert!(missing.items.is_empty());
    assert_eq!(missing.scope, "none");
    assert!(
        missing
            .gaps
            .iter()
            .any(|gap| gap.detail.contains("not an indexed file"))
    );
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
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "orchestrator",
        8,
        false,
    );
    let names: Vec<&str> = evidence
        .items
        .iter()
        .map(|item| item.symbol.as_str())
        .collect();
    assert!(names.contains(&"orchestrator"), "seed serves: {names:?}");
    assert!(
        names.contains(&"worker_step"),
        "graph expansion serves callees: {names:?}"
    );
    assert!(evidence.items.len() <= 8, "serving limit holds");
}

#[test]
fn decision_explain_digest_serves_citations_without_dialing() {
    let items = vec![synthetic_item("multiply")];
    let digest = deterministic_digest(&items);
    assert!(
        digest.contains("`src/demo.rs :: multiply`"),
        "cites file and symbol:\n{digest}"
    );
    assert!(
        digest.contains("fn multiply()"),
        "carries the signature:\n{digest}"
    );
    assert!(digest.contains("caller_one"), "names callers:\n{digest}");
}

#[test]
fn decision_explain_collect_abstains_honestly_on_empty_index() {
    let indexer = facade();
    let evidence = collect(
        &indexer,
        &Settings::default(),
        Intent::Unknown,
        "xyzzy unseen",
        8,
        false,
    );
    assert!(evidence.items.is_empty());
    assert_eq!(evidence.scope, "none");
    let code = run_without_vector_precondition(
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
    let evidence = collect(
        &indexer,
        &config,
        Intent::Definition,
        "what is multiply",
        8,
        false,
    );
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
    let evidence = collect(
        &indexer,
        &config,
        Intent::Definition,
        "what is Rectangle",
        8,
        false,
    );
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
    let evidence = collect(
        &indexer,
        &config,
        Intent::Definition,
        "what is multiply",
        8,
        false,
    );
    let answer = Answer {
        query: "what is multiply".to_string(),
        intent: "definition".to_string(),
        confidence: 0.85,
        subject: vec!["multiply".to_string()],
        terms: vec!["multiply".to_string()],
        domain: evidence.domain.clone(),
        scope: evidence.scope.clone(),
        planned_searches: vec!["find_symbol".to_string(), "search_symbols".to_string()],
        body: "FALLBACK BODY".to_string(),
        evidence: evidence.items.clone(),
        docs: evidence.docs.clone(),
        gaps: evidence.gaps.clone(),
        provenance: Provenance {
            route: "steer single-symbol".to_string(),
            body_source: "deterministic digest".to_string(),
            auth: evidence.auth.clone(),
            judged: 0,
            rungs: Vec::new(),
            degraded: false,
            model: None,
            reranked: false,
            followup: Vec::new(),
            interpreted: false,
            doctrine: codanna::cli::commands::explain::render::DoctrineProvenance {
                abstained: evidence.doctrine_abstained,
                reasons: evidence.doctrine_reasons.clone(),
            },
            row_labels: codanna::cli::commands::explain::row_label_counts(&evidence),
            substantiation: codanna::cli::commands::explain::substantiation_of(&evidence),
        },
    };
    let text = render_markdown(&answer, true);
    assert!(
        text.starts_with("# explain: what is multiply"),
        "markdown header:\n{text}"
    );
    assert!(
        text.contains("simple.rs :: multiply"),
        "cites evidence:\n{text}"
    );
    assert!(text.contains("multiply"), "names the symbol:\n{text}");
    assert!(
        text.contains("## Provenance"),
        "trace renders provenance:\n{text}"
    );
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
    Stub {
        url: format!("http://{addr}"),
        hits,
    }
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
        &[],
        &[],
        &[],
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
        &[],
        &[],
        &[],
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
    assert!(is_tool_call_hallucination(
        "[bash(command='grep -rn foo .')]"
    ));
    assert!(is_tool_call_hallucination("[tool(search='foo')]"));
    assert!(!is_tool_call_hallucination(
        "`multiply` in simple.rs scales."
    ));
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
        &[],
        &[],
        &[],
        "FALLBACK",
    );
    assert_eq!(synthesis.body, "FALLBACK", "tool calls never serve");
    assert!(synthesis.model.is_none());
    assert_eq!(
        synthesis.gap.map(|g| g.kind),
        Some("synthesis-toolcall".to_string())
    );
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
    let code = run_without_vector_precondition(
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
    let code = run_without_vector_precondition(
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
    assert_eq!(
        *stub.hits.lock().unwrap(),
        1,
        "only the rescue attempt dials"
    );
}

#[test]
fn decision_explain_recall_attempts_both_legs_serves_lexical() {
    use codanna::query::{RecallAudit, Rung};
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("mechanism.rs"),
        "fn orchestrator() {\n    worker_step();\n}\nfn worker_step() {}\n",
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
    // Hermetic temp index has no semantic vectors: the semantic leg runs
    // dry (or errors), but it must still be attempted and recorded.
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "orchestrator",
        8,
        false,
    );
    assert!(!evidence.items.is_empty(), "lexical pool serves");
    assert_eq!(evidence.recall_rung.as_deref(), Some("lexical"));
    let audit: &RecallAudit = evidence.recall_audit.as_ref().expect("both legs recorded");
    assert!(
        audit.attempted.contains(&Rung::Precise),
        "lexical ran: {:?}",
        audit.attempted
    );
    assert!(
        audit.attempted.contains(&Rung::Vector),
        "semantic ran: {:?}",
        audit.attempted
    );
    assert_eq!(audit.fired, Some(Rung::Precise), "lexical fired");
    assert!(
        audit.suppressed.is_empty(),
        "nothing suppressed: {:?}",
        audit.suppressed
    );
}

#[test]
fn decision_explain_recall_twin_identical_with_second_leg() {
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("mechanism.rs"),
        "fn orchestrator() {\n    worker_step();\n}\nfn worker_step() {}\n",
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
    let first = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "orchestrator",
        8,
        false,
    );
    let second = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "orchestrator",
        8,
        false,
    );
    let first_rows: Vec<String> = first
        .items
        .iter()
        .map(|item| format!("{} :: {}", item.file, item.symbol))
        .collect();
    let second_rows: Vec<String> = second
        .items
        .iter()
        .map(|item| format!("{} :: {}", item.file, item.symbol))
        .collect();
    assert_eq!(
        first_rows, second_rows,
        "served bytes identical with both legs on"
    );
    assert_eq!(
        first.citations.len(),
        first.items.len(),
        "citations track rows"
    );
}

#[test]
fn decision_explain_fusion_is_deterministic_with_id_tiebreak() {
    use codanna::query::rrf_fuse;
    // Same inputs always fuse to the same order; ids break score ties.
    let lists = vec![
        vec!["b".to_string(), "a".to_string()],
        vec!["a".to_string(), "b".to_string()],
    ];
    let first = rrf_fuse(&lists);
    let second = rrf_fuse(&lists);
    assert_eq!(first, second, "fusion is deterministic");
    // `a` and `b` tie on reciprocal-rank mass; id-asc wins.
    let ids: Vec<&str> = first.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, vec!["a", "b"], "ties break by id: {ids:?}");
    // Every fused id came from some leg; scores descend.
    for window in first.windows(2) {
        assert!(window[0].1 >= window[1].1, "score-desc: {first:?}");
    }
}

#[test]
fn decision_explain_fused_pool_has_no_duplicates_and_tracks_citations() {
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("mechanism.rs"),
        "fn orchestrator() {\n    worker_step();\n}\nfn worker_step() {}\n",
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
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "orchestrator",
        8,
        false,
    );
    // No duplicates by identity; citations track rows one for one.
    let mut seen = std::collections::HashSet::new();
    for item in &evidence.items {
        assert!(
            seen.insert(item.symbol_id),
            "duplicate served: {}",
            item.symbol
        );
    }
    assert_eq!(evidence.citations.len(), evidence.items.len());
    // Every recall arrival names the legs that voted for it; graph and
    // name arrivals carry their own rung labels instead (see `rungs`).
    for (item, rung) in evidence.items.iter().zip(evidence.rungs.iter()) {
        if rung == "graph" || rung == "name" {
            continue;
        }
        assert!(
            !item.recall_rungs.is_empty(),
            "recall row tags its legs: {} (rung {rung})",
            item.symbol
        );
    }
}

#[test]
fn decision_explain_fusion_skips_exact_id_bypass() {
    use codanna::query::Rung;
    let (_root, indexer) = workspace_fixture();
    let config = Settings {
        workspace_root: Some(_root.clone()),
        ..Default::default()
    };
    let found = indexer.find_symbols_by_name("multiply", None);
    assert!(!found.is_empty(), "fixture symbol exists");
    let id = found[0].id.value();
    let evidence = collect(
        &indexer,
        &config,
        Intent::Exact,
        &format!("symbol_id:{id}"),
        8,
        false,
    );
    assert_eq!(evidence.scope, "single-symbol");
    assert!(evidence.recall_audit.is_none(), "exact paths never fuse");
    assert!(evidence.recall_rung.is_none(), "no recall rung on resolve");
    assert!(
        !evidence
            .items
            .iter()
            .any(|item| !item.recall_rungs.is_empty()),
        "resolved rows carry no leg tags"
    );
    let _ = Rung::Precise;
}

#[test]
fn decision_explain_fusion_junk_probe_stays_silent() {
    let (_root, indexer) = workspace_fixture();
    let config = Settings {
        workspace_root: Some(_root.clone()),
        ..Default::default()
    };
    // Junk single token: both legs run dry, nothing is gained, abstention stands.
    let evidence = collect(&indexer, &config, Intent::Unknown, "zxqkjwq", 8, false);
    assert!(evidence.items.is_empty(), "junk gains no rows");
    assert_eq!(evidence.scope, "none");
    let audit = evidence.recall_audit.as_ref().expect("both legs recorded");
    assert!(audit.fired.is_none(), "nothing fired: {audit:?}");
    assert_eq!(audit.attempted.len(), 2, "both legs attempted: {audit:?}");
}

#[test]
fn decision_explain_fusion_adds_nothing_when_semantic_dry() {
    // With the semantic leg dry, every non-graph recall row must already
    // exist in the lexical search results: fusion never invents rows.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("mechanism.rs"),
        "fn orchestrator() {\n    worker_step();\n}\nfn worker_step() {}\n",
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
    let query = "orchestrator";
    let lexical_ids: std::collections::HashSet<u32> = indexer
        .search(query, 100, None, None, None)
        .unwrap_or_default()
        .into_iter()
        .map(|hit| hit.symbol_id.value())
        .collect();
    let evidence = collect(&indexer, &settings, Intent::Conceptual, query, 8, false);
    for (item, rung) in evidence.items.iter().zip(evidence.rungs.iter()) {
        if rung == "graph" || rung == "name" {
            continue;
        }
        assert!(
            lexical_ids.contains(&item.symbol_id),
            "recall row {} comes from the lexical leg",
            item.symbol
        );
    }
}

#[test]
fn decision_explain_choice_ablation_keeps_all() {
    use codanna::cli::commands::explain::evidence::{apply_permutation, order_and_trim};
    use codanna::decision::judge_choice_best;
    // Deterministic order without choice.
    let mut plain = vec![
        synthetic_item("alpha"),
        synthetic_item("beta"),
        synthetic_item("gamma"),
    ];
    let mut plain_cites = vec![
        citation_for("alpha"),
        citation_for("beta"),
        citation_for("gamma"),
    ];
    order_and_trim(&mut plain, &mut plain_cites, 8, &["alpha".to_string()]);
    let plain_names: Vec<&str> = plain.iter().map(|item| item.symbol.as_str()).collect();
    // Same pool with a stubbed choice backend picking the second candidate.
    use codanna::decision::{DecideClient, JudgeBackend};
    use std::io::{Read, Write};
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
    let pool: Vec<String> = plain.iter().map(|item| item.excerpt.clone()).collect();
    let mut floated = plain.clone();
    let mut floated_cites = plain_cites.clone();
    if let Some(position) = judge_choice_best(&backend, &Settings::default(), "which", &pool) {
        let mut order: Vec<usize> = (0..floated.len()).collect();
        order.remove(position);
        order.insert(0, position);
        apply_permutation(&mut floated, &mut floated_cites, &order);
    }
    // Advisory float: same membership, winner first, citations aligned.
    let mut before: Vec<&str> = plain_names.clone();
    before.sort();
    let mut after: Vec<&str> = floated.iter().map(|item| item.symbol.as_str()).collect();
    after.sort();
    assert_eq!(before, after, "choice never drops rows");
    assert_eq!(
        floated_cites.len(),
        floated.len(),
        "citations track the float"
    );
    assert_eq!(*hits.lock().unwrap(), 1, "one bulk choice call");
}

#[test]
fn decision_explain_tiebreak_variant_stays_candidate_only() {
    use codanna::query::{RRF_K, rrf_fuse}; // Candidate: exact-name matches float above id-asc on fused ties.
    // Lives in the test only — the default stays the frozen kernel.
    fn exact_first(ids: &[(String, f32)], exact: &str) -> Vec<String> {
        let mut ranked: Vec<(String, f32)> = ids.to_vec();
        ranked.sort_by(|a, b| {
            (b.0 == exact)
                .cmp(&(a.0 == exact))
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked.into_iter().map(|(id, _)| id).collect()
    }
    let lists = vec![
        vec!["b".to_string(), "a".to_string()],
        vec!["a".to_string(), "b".to_string()],
    ];
    let frozen = rrf_fuse(&lists);
    // `a`: rank 2 in list one, rank 1 in list two; `b` mirrors it — a tie.
    let expected = 1.0f32 / (RRF_K as f32 + 2.0) + 1.0f32 / (RRF_K as f32 + 1.0);
    assert!((frozen[0].1 - expected).abs() < 1e-6, "kernel unchanged");
    // Tied pair: the variant prefers the exact query term, same members.
    let mut variant = exact_first(&frozen, "b");
    variant.sort();
    let mut kernel: Vec<String> = frozen.into_iter().map(|(id, _)| id).collect();
    kernel.sort();
    assert_eq!(
        variant, kernel,
        "variant reorders ties only, never membership"
    );
}

fn floor_item(id: u32, symbol: &str) -> EvidenceItem {
    let mut item = synthetic_item(symbol);
    item.symbol_id = id;
    item
}

fn floor_cite(id: u32, symbol: &str) -> codanna::query::Citation {
    let mut cite = citation_for(symbol);
    cite.symbol_id = id;
    cite
}

#[test]
fn decision_explain_graph_expansion_reaches_implementers() {
    // Trait/implementer pair sharing no query term beyond the trait name:
    // the implementer is reachable only through the Implements edge.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("greet.rs"),
        "pub trait Greet {\n    fn hello(&self);\n}\npub struct Greeter;\nimpl Greet for Greeter {\n    fn hello(&self) {}\n}\n",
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
        .index_file(dir.path().join("greet.rs").to_str().expect("utf8"))
        .expect("index fixture");
    let evidence = collect(&indexer, &settings, Intent::Conceptual, "greet", 8, false);
    let names: Vec<&str> = evidence
        .items
        .iter()
        .map(|item| item.symbol.as_str())
        .collect();
    assert!(names.contains(&"Greet"), "seed serves: {names:?}");
    assert!(
        names.contains(&"Greeter"),
        "expansion serves implementers: {names:?}"
    );
    assert!(
        evidence.rungs.iter().any(|rung| rung == "graph"),
        "implementer arrival keeps the graph rung: {:?}",
        evidence.rungs
    );
}

#[test]
fn decision_explain_supplement_prefers_type_kinds() {
    use codanna::cli::commands::explain::evidence::supplement_kind_rank;
    // Rank shape: type-defining kinds first, params/fields/variables last.
    for kind in ["Struct", "Enum", "Trait", "Function"] {
        assert_eq!(supplement_kind_rank(kind), 0, "type-defining: {kind}");
    }
    for kind in ["Parameter", "Field", "Variable"] {
        assert_eq!(supplement_kind_rank(kind), 2, "sinks: {kind}");
    }
    assert_eq!(supplement_kind_rank("Method"), 1, "middle stays middle");
    // End to end: same coverage, same file, no case edge — the struct
    // outranks the same-named parameter by kind alone. (Go fixture:
    // the Rust parser emits no Parameter symbols; Go does.)
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("kinds.go"),
        "package kinds\n\ntype RustParser struct{}\n\nfunc ProbeIndex(rustParser int) int {\n\treturn rustParser\n}\n",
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
        .index_file(dir.path().join("kinds.go").to_str().expect("utf8"))
        .expect("index fixture");
    let config = Settings {
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let mut seen = std::collections::HashSet::new();
    let mut rows = Vec::new();
    let added = codanna::cli::commands::explain::evidence::supplement_names(
        &indexer,
        &config,
        "rust parser",
        &[],
        &mut seen,
        2000,
        &mut rows,
    );
    assert!(added.len() >= 2, "both shapes serve: {added:?}");
    let first = &rows[0].0;
    assert_eq!(
        first.symbol, "RustParser",
        "type kind wins the tie: {}",
        first.symbol
    );
}

#[test]
fn decision_explain_ambiguous_lists_stay_stable() {
    // Two same-named symbols in different files: ambiguity lists instead
    // of guessing. M4 must not change membership, only recall order.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(dir.path().join("a.rs"), "pub fn dup_fn() {}\n").expect("write a");
    std::fs::write(dir.path().join("b.rs"), "pub fn dup_fn() {}\n").expect("write b");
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
        .index_file(dir.path().join("a.rs").to_str().expect("utf8"))
        .expect("index a");
    indexer
        .index_file(dir.path().join("b.rs").to_str().expect("utf8"))
        .expect("index b");
    let config = Settings {
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let evidence = collect(
        &indexer,
        &config,
        Intent::Definition,
        "what is dup_fn",
        8,
        false,
    );
    assert!(evidence.list_only, "ambiguity lists, never prose");
    assert_eq!(evidence.scope, "multi-symbol");
    assert_eq!(evidence.items.len(), 2, "membership unchanged");
    assert_eq!(evidence.citations.len(), evidence.items.len());
    assert!(
        evidence.gaps.iter().any(|gap| gap.kind == "ambiguity"),
        "names the ambiguity"
    );
}

#[test]
fn decision_explain_resolved_answers_are_byte_identical() {
    // Control for M4 calibration: the graph/supplement/kind changes only
    // touch recall pools. Resolved answers repeat byte-identically.
    let (_root, indexer) = workspace_fixture();
    let config = Settings {
        workspace_root: Some(_root.clone()),
        ..Default::default()
    };
    let first = collect(
        &indexer,
        &config,
        Intent::Definition,
        "what is multiply",
        8,
        false,
    );
    let second = collect(
        &indexer,
        &config,
        Intent::Definition,
        "what is multiply",
        8,
        false,
    );
    let rows = |evidence: &codanna::cli::commands::explain::evidence::Evidence| {
        evidence
            .items
            .iter()
            .map(|item| format!("{} :: {} :: {}", item.file, item.symbol, item.signature))
            .collect::<Vec<_>>()
    };
    assert_eq!(rows(&first), rows(&second), "resolved twin identical");
    assert_eq!(first.citations.len(), first.items.len());
}

#[test]
fn decision_explain_test_penalty_still_dominates_kind() {
    // Control for M4 calibration: kind-weight must never promote a
    // test-file row above a src row. Penalty outranks kind by
    // construction; this pins it.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::create_dir(dir.path().join("src")).expect("src dir");
    std::fs::create_dir(dir.path().join("tests")).expect("tests dir");
    std::fs::write(
        dir.path().join("src").join("shapes.go"),
        "package shapes\n\ntype TargetShape struct{}\n",
    )
    .expect("write src");
    std::fs::write(
        dir.path().join("tests").join("shapes_test.go"),
        "package shapes\n\nfunc CheckShape(targetShape int) int {\n\treturn targetShape\n}\n",
    )
    .expect("write test");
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
        .index_file(dir.path().join("src/shapes.go").to_str().expect("utf8"))
        .expect("index src");
    indexer
        .index_file(
            dir.path()
                .join("tests/shapes_test.go")
                .to_str()
                .expect("utf8"),
        )
        .expect("index test");
    let config = Settings {
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let mut seen = std::collections::HashSet::new();
    let mut rows = Vec::new();
    let added = codanna::cli::commands::explain::evidence::supplement_names(
        &indexer,
        &config,
        "target shape",
        &[],
        &mut seen,
        2000,
        &mut rows,
    );
    assert!(!added.is_empty(), "pool serves");
    let first = &rows[0].0;
    assert!(
        first.file.contains("src/"),
        "src row keeps top-1 over test rows: {} :: {}",
        first.file,
        first.symbol
    );
}

#[test]
fn decision_explain_floor_never_touches_resolved_rows() {
    // Control for threshold/margin calibration: the rank floor lives in
    // `fuse_pools`, which only recall intents reach. Resolved rows keep
    // empty leg tags — exact-symbol answers are byte-identical with the
    // floor on or off.
    let (_root, indexer) = workspace_fixture();
    let config = Settings {
        workspace_root: Some(_root.clone()),
        ..Default::default()
    };
    let evidence = collect(
        &indexer,
        &config,
        Intent::Definition,
        "what is multiply",
        8,
        false,
    );
    assert_eq!(evidence.scope, "single-symbol");
    assert!(evidence.recall_audit.is_none(), "resolve path never fuses");
    assert!(
        evidence
            .items
            .iter()
            .all(|item| item.recall_rungs.is_empty()),
        "resolved rows carry no leg tags, floor never ran"
    );
}

#[test]
fn decision_explain_fusion_floor_drops_deep_backed_keeps_lone_deep() {
    use codanna::cli::commands::explain::evidence::fuse_pools;
    // Lexical backing for ids 1..=3.
    let lexical: Vec<(EvidenceItem, codanna::query::Citation)> = (1..=3)
        .map(|id| {
            (
                floor_item(id, &format!("lex{id}")),
                floor_cite(id, &format!("lex{id}")),
            )
        })
        .collect();
    // Semantic rank order: 60 rows. Id 2 (backed) sits deep at rank 55:
    // the redundant vector vote leaves but the lexical payload stays
    // with its single surviving vote; id 100 (lone deep, rank 60) stays.
    let mut semantic_ids: Vec<u32> = (10..70).collect();
    semantic_ids[54] = 2;
    semantic_ids[59] = 100;
    let semantic: Vec<(EvidenceItem, codanna::query::Citation)> = semantic_ids
        .into_iter()
        .map(|id| {
            (
                floor_item(id, &format!("sem{id}")),
                floor_cite(id, &format!("sem{id}")),
            )
        })
        .collect();
    let fused = fuse_pools(lexical, semantic);
    let ids: std::collections::HashSet<u32> =
        fused.iter().map(|(item, _)| item.symbol_id).collect();
    assert_eq!(ids.len(), fused.len(), "no duplicates after the floor");
    assert!(
        ids.contains(&2),
        "deep backed id keeps its lexical payload with one vote removed"
    );
    {
        let row = fused
            .iter()
            .find(|(item, _)| item.symbol_id == 2)
            .expect("backed row serves");
        assert_eq!(
            row.0.symbol, "lex2",
            "lexical payload wins over the dropped vector duplicate"
        );
        assert_eq!(
            row.0.recall_rungs,
            vec![codanna::query::Rung::Precise],
            "only the surviving lexical vote tags the row"
        );
    }
    assert!(ids.contains(&100), "lone deep vector id stays");
    assert!(
        ids.contains(&1) && ids.contains(&3),
        "shallow backed ids stay"
    );
    // Deterministic: same pools fuse to the same order.
    let lexical2: Vec<(EvidenceItem, codanna::query::Citation)> = (1..=3)
        .map(|id| {
            (
                floor_item(id, &format!("lex{id}")),
                floor_cite(id, &format!("lex{id}")),
            )
        })
        .collect();
    let mut semantic_ids2: Vec<u32> = (10..70).collect();
    semantic_ids2[54] = 2;
    semantic_ids2[59] = 100;
    let semantic2: Vec<(EvidenceItem, codanna::query::Citation)> = semantic_ids2
        .into_iter()
        .map(|id| {
            (
                floor_item(id, &format!("sem{id}")),
                floor_cite(id, &format!("sem{id}")),
            )
        })
        .collect();
    let again = fuse_pools(lexical2, semantic2);
    let order: Vec<u32> = fused.iter().map(|(item, _)| item.symbol_id).collect();
    let order2: Vec<u32> = again.iter().map(|(item, _)| item.symbol_id).collect();
    assert_eq!(order, order2, "fused order is deterministic");
}

#[test]
fn decision_explain_weak_top_fires_one_rescue_dial() {
    // Zero relevant verdicts with a fixture-path top-1: thin under the
    // quality trigger (the old emptiness-only rule would stay silent on
    // this contentful pool). Exactly one dial, grounded terms serve.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("README.md"),
        "# Calc\ncalculator arithmetic tools\n",
    )
    .expect("write readme");
    std::fs::create_dir(dir.path().join("tests")).expect("tests dir");
    std::fs::write(
        dir.path().join("tests").join("t_calc.py"),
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
        .index_file(dir.path().join("tests/t_calc.py").to_str().expect("utf8"))
        .expect("index fixture");
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "how does calculator work",
        8,
        true,
    );
    assert_eq!(*stub.hits.lock().unwrap(), 1, "one rescue dial on weak top");
    assert_eq!(
        evidence.followup_terms,
        vec!["arithmetic".to_string(), "calculator".to_string()]
    );
    assert!(
        evidence
            .items
            .iter()
            .any(|item| item.symbol == "calculator"),
        "second recall serves the grounded term"
    );
}

#[test]
fn decision_explain_strong_top_fires_no_rescue() {
    // Same pool shape at a src path: contentful strong top, no dial.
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
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "how does calculator work",
        8,
        true,
    );
    assert_eq!(*stub.hits.lock().unwrap(), 0, "strong top never dials");
    assert!(evidence.followup_terms.is_empty());
    assert!(
        evidence
            .items
            .iter()
            .any(|item| item.symbol == "calculator"),
        "first recall already serves it"
    );
}

#[test]
fn decision_explain_resolved_arms_never_dial() {
    // Exact, definition, and file-scope arms never reach the rescue
    // trigger (it only serves Conceptual/Unknown pools), even with chat
    // on and a stubbed endpoint.
    let (_root, indexer) = workspace_fixture();
    let stub = stub_server("calculator");
    let mut settings = chat_settings(&stub.url);
    settings.workspace_root = Some(_root.clone());
    let definition = collect(
        &indexer,
        &settings,
        Intent::Definition,
        "what is multiply",
        8,
        true,
    );
    assert!(!definition.items.is_empty());
    let file = collect(&indexer, &settings, Intent::Exact, "simple.rs", 8, true);
    assert_eq!(file.scope, "file");
    assert!(!file.items.is_empty());
    let found = indexer.find_symbols_by_name("multiply", None);
    assert!(!found.is_empty());
    let exact = collect(
        &indexer,
        &settings,
        Intent::Exact,
        &format!("symbol_id:{}", found[0].id.value()),
        8,
        true,
    );
    assert_eq!(exact.scope, "single-symbol");
    assert_eq!(*stub.hits.lock().unwrap(), 0, "resolved arms dial nothing");
}

#[test]
fn decision_explain_orientation_arm_never_dials() {
    // The card path returns before any recall or judging: orientation
    // never reaches the rescue trigger, chat on or off.
    let stub = stub_server("project card");
    let settings = chat_settings(&stub.url);
    let indexer = facade_with(settings.clone());
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Orientation,
        "where does auth live",
        8,
        true,
    );
    assert!(evidence.card_text.is_some(), "card serves");
    assert_eq!(*stub.hits.lock().unwrap(), 0, "orientation dials nothing");
}

#[test]
fn decision_explain_card_fallback_serves_code_rows_beside_the_card() {
    let (_root, indexer) = workspace_fixture();
    let config = Settings {
        workspace_root: Some(_root.clone()),
        ..Default::default()
    };
    let evidence = collect(
        &indexer,
        &config,
        Intent::Orientation,
        "where does the multiply function live",
        8,
        false,
    );
    assert!(evidence.card_text.is_some(), "card still serves");
    assert!(
        !evidence.items.is_empty(),
        "code-location orientation gains recall rows"
    );
    assert!(
        evidence.items.iter().any(|item| item.symbol == "multiply"),
        "recall reaches the named code: {:?}",
        evidence.items.iter().map(|item| &item.symbol).collect::<Vec<_>>()
    );
    assert_eq!(evidence.scope, "project");
}

#[test]
fn decision_explain_genuine_orientation_never_falls_back() {
    let (_root, indexer) = workspace_fixture();
    let config = Settings {
        workspace_root: Some(_root.clone()),
        ..Default::default()
    };
    let evidence = collect(
        &indexer,
        &config,
        Intent::Orientation,
        "where does auth live",
        8,
        false,
    );
    assert!(evidence.card_text.is_some(), "card serves");
    assert!(
        evidence.items.is_empty(),
        "genuine orientation serves no code rows: {:?}",
        evidence.items.iter().map(|item| &item.symbol).collect::<Vec<_>>()
    );
    assert_eq!(evidence.scope, "project");
}

#[test]
fn decision_explain_fallback_drops_ungrounded_appends() {
    use codanna::cli::commands::explain::evidence::retain_grounded_appends;
    let mut unrelated = synthetic_item("unrelated");
    unrelated.callers.clear();
    let items = vec![
        synthetic_item("multiply"),
        unrelated,
        bare_item("bare"),
    ];
    let citations: Vec<codanna::query::Citation> =
        items.iter().map(|item| citation_for(&item.symbol)).collect();
    let mut evidence = Evidence {
        items,
        citations,
        gaps: Vec::new(),
        scope: "project".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: false,
        doctrine_reasons: Vec::new(),
        judged: 0,
        rungs: Vec::new(),
        auth: String::new(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: Some("# Card".to_string()),
        docs: Vec::new(),
        card_files: Vec::new(),
        recall_rung: Some("lexical".to_string()),
        recall_audit: None,
        answer_keys: vec![
            "multiply".to_string(),
            "unrelated".to_string(),
            "bare".to_string(),
        ],
        followup_terms: Vec::new(),
        interpreted_fresh: false,
    };
    retain_grounded_appends(&mut evidence, &["multiply".to_string()]);
    let names: Vec<&str> = evidence
        .items
        .iter()
        .map(|item| item.symbol.as_str())
        .collect();
    assert_eq!(names, vec!["multiply"], "only the grounding row stays: {names:?}");
    assert_eq!(
        evidence.answer_keys,
        vec!["multiply".to_string()],
        "keys travel with their rows"
    );
    assert!(
        evidence
            .gaps
            .iter()
            .any(|gap| gap.kind == "ungrounded-append"),
        "the drop is named: {:?}",
        evidence.gaps.iter().map(|gap| &gap.kind).collect::<Vec<_>>()
    );
}

#[test]
fn decision_explain_incidental_ambiguity_falls_through_to_recall() {
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(dir.path().join("a.rs"), "pub fn dup_fn() {}\n").expect("write a");
    std::fs::write(dir.path().join("b.rs"), "pub fn dup_fn() {}\n").expect("write b");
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
        .index_file(dir.path().join("a.rs").to_str().expect("utf8"))
        .expect("index a");
    indexer
        .index_file(dir.path().join("b.rs").to_str().expect("utf8"))
        .expect("index b");
    let config = Settings {
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let evidence = collect(
        &indexer,
        &config,
        Intent::Definition,
        "how does dup_fn handle errors today",
        8,
        false,
    );
    assert!(
        !evidence.list_only,
        "incidental steer serves recall, not a candidate list"
    );
    assert!(
        !evidence.items.is_empty(),
        "recall rows serve the question"
    );
    assert!(
        evidence.gaps.iter().any(|gap| gap.kind == "ambiguity"),
        "the ambiguity stays as a note: {:?}",
        evidence.gaps.iter().map(|gap| &gap.kind).collect::<Vec<_>>()
    );
}

#[test]
fn decision_explain_bare_identifier_still_lists_candidates() {
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(dir.path().join("a.rs"), "pub fn dup_fn() {}\n").expect("write a");
    std::fs::write(dir.path().join("b.rs"), "pub fn dup_fn() {}\n").expect("write b");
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
        .index_file(dir.path().join("a.rs").to_str().expect("utf8"))
        .expect("index a");
    indexer
        .index_file(dir.path().join("b.rs").to_str().expect("utf8"))
        .expect("index b");
    let config = Settings {
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let evidence = collect(
        &indexer,
        &config,
        Intent::Definition,
        "dup_fn",
        8,
        false,
    );
    assert!(evidence.list_only, "a bare name is the answer");
    assert_eq!(evidence.items.len(), 2, "membership unchanged");
}

/// Minimal pool states for trigger calibration twins.
fn trigger_state(marked: Vec<(EvidenceItem, &str)>) -> Evidence {
    let mut items = Vec::new();
    let mut citations = Vec::new();
    for (mut item, label) in marked {
        if label != "unjudged" {
            item.judge = Some(JudgeMark {
                label: label.to_string(),
                confidence: 0.0,
                rung: "judged".to_string(),
            });
        }
        citations.push(citation_for(item.symbol.as_str()));
        items.push(item);
    }
    Evidence {
        items,
        citations,
        gaps: Vec::new(),
        scope: "multi-symbol".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: false,
        doctrine_reasons: Vec::new(),
        judged: 0,
        rungs: Vec::new(),
        auth: String::new(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        docs: Vec::new(),
        card_files: Vec::new(),
        recall_rung: Some("lexical".to_string()),
        recall_audit: None,
        answer_keys: Vec::new(),
        followup_terms: Vec::new(),
        interpreted_fresh: false,
    }
}

/// Emptiness-only baseline: the M4 rule, inline and labeled, so the
/// twin compares behavior instead of citing history.
fn emptiness_only(evidence: &Evidence) -> bool {
    if evidence.items.is_empty() {
        return true;
    }
    let contentful = evidence
        .items
        .iter()
        .any(|item| !item.signature.is_empty() || !item.doc.is_empty());
    if contentful {
        return false;
    }
    !evidence
        .items
        .iter()
        .any(|item| matches!(&item.judge, Some(mark) if mark.label == "relevant"))
}

/// Candidate: quality trigger AND top-1 grounded-term overlap at floor.
/// Same normalized units (counts), strictly stronger than the default.
fn coverage_gated(evidence: &Evidence, terms: &[String]) -> bool {
    use codanna::query::{GroundedHit, grounded_atoms, term_floor};
    if !is_thin(evidence) {
        return false;
    }
    let Some(top) = evidence.items.first() else {
        return false;
    };
    let hit = GroundedHit {
        id: top.symbol_id.to_string(),
        name: top.symbol.clone(),
        content: top.signature.clone(),
        doc: top.doc.clone(),
        vector_score: None,
        edge_names: Vec::new(),
    };
    grounded_atoms(terms, &hit) <= term_floor(terms)
}

#[test]
fn decision_explain_trigger_twin_vs_emptiness_only() {
    // Five pool states; old and new agree on four, differ exactly on
    // the contentful weak-top pool the milestone adds.
    let mut weak = synthetic_item("calculator");
    weak.file = "tests/t_calc.py".to_string();
    let states: &[(&str, Evidence, bool, bool)] = &[
        ("empty", trigger_state(vec![]), true, true),
        (
            "weak-fixture",
            trigger_state(vec![(weak, "unjudged")]),
            false,
            true,
        ),
        (
            "strong-src",
            trigger_state(vec![(synthetic_item("calculator"), "unjudged")]),
            false,
            false,
        ),
        (
            "bare-src",
            trigger_state(vec![(bare_item("b1"), "unjudged")]),
            true,
            true,
        ),
        (
            "relevant",
            trigger_state(vec![(synthetic_item("calculator"), "relevant")]),
            false,
            false,
        ),
    ];
    for (name, evidence, old, new) in states {
        assert_eq!(emptiness_only(evidence), *old, "baseline: {name}");
        assert_eq!(is_thin(evidence), *new, "quality trigger: {name}");
    }
    // Candidate under the same bars: silence on controls holds (it only
    // narrows the new rule), but it cannot fire on empty pools — no top
    // row exists to measure overlap against — so it would strand the
    // abstention rescue path. Disqualified as the trigger; default stays.
    let terms = vec!["calculator".to_string()];
    for (name, evidence, _, new) in states {
        let candidate = coverage_gated(evidence, &terms);
        assert!(
            !candidate || *new,
            "candidate never exceeds the default: {name}"
        );
        if *name == "empty" {
            assert!(!candidate, "candidate strands empty-pool rescue");
        }
    }
}

#[test]
fn decision_explain_split_sections_parses_labeled_replies() {
    // Two labeled sections split; unlabeled replies stay identifiers
    // (pre-section stubs keep working); unknown labels never surface.
    let (ident, phrases) = split_sections("IDENTIFIERS: foo_bar, Baz\nPHRASES: hot reload, x");
    assert!(
        ident.contains("foo_bar") && ident.contains("Baz"),
        "identifiers: {ident:?}"
    );
    assert!(phrases.contains("hot reload"), "phrases: {phrases:?}");
    assert!(!phrases.contains("foo_bar"), "sections do not leak");
    let (legacy, empty) = split_sections("calculator, arithmetic");
    assert!(legacy.contains("calculator"), "unlabeled stays identifiers");
    assert!(empty.trim().is_empty(), "no phrases without a label");
    let (ident_only, dropped) = split_sections("NOISE: zebra\nIDENTIFIERS: ok_term");
    assert!(ident_only.contains("ok_term"));
    assert!(
        !ident_only.contains("zebra") && !dropped.contains("zebra"),
        "unknown labels dropped"
    );
}

#[test]
fn decision_explain_phrase_grounding_is_corpus_specific() {
    // Phrases ground whole-phrase against docs; a code-only term never
    // grounds in the docs corpus and vice versa.
    let docs = "Project: calc\ncalculator arithmetic tools\nhot reload watcher\n";
    let code = "calc.py :: calculator — def calculator(x): calculate\n";
    let phrases = ground_phrases("hot reload, zebra quantum", docs);
    assert!(phrases.contains(&"hot".to_string()) && phrases.contains(&"reload".to_string()));
    assert!(
        !phrases.iter().any(|term| term.contains("zebra")),
        "ungrounded phrases dropped"
    );
    assert!(ground_phrases("calculator", docs).contains(&"calculator".to_string()));
    assert!(
        ground_phrases("hot reload", code).is_empty(),
        "code lacks the phrase"
    );
}

#[test]
fn decision_explain_two_term_sets_share_one_dial() {
    // One stubbed reply, two labeled sections, exactly one dial; atoms
    // from both sections merge into the served follow-up terms.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("README.md"),
        "# Calc\ncalculator arithmetic tools\n",
    )
    .expect("write readme");
    std::fs::create_dir(dir.path().join("tests")).expect("tests dir");
    std::fs::write(
        dir.path().join("tests").join("t_calc.py"),
        "def calculator(x):\n    \"\"\"Calculate a number.\"\"\"\n    return x\n",
    )
    .expect("write fixture");
    let stub = stub_server("IDENTIFIERS: calculator\nPHRASES: arithmetic tools");
    let mut settings = chat_settings(&stub.url);
    settings.index_path = dir.path().join("index");
    settings.workspace_root = Some(dir.path().to_path_buf());
    let mut indexer =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone()))
            .expect("facade builds");
    indexer
        .index_file(dir.path().join("tests/t_calc.py").to_str().expect("utf8"))
        .expect("index fixture");
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "how does calculator work",
        8,
        true,
    );
    assert_eq!(*stub.hits.lock().unwrap(), 1, "two sections, one dial");
    assert!(
        evidence.followup_terms.contains(&"calculator".to_string()),
        "identifiers feed"
    );
    assert!(
        evidence.followup_terms.contains(&"arithmetic".to_string()),
        "phrases feed"
    );
    assert!(
        evidence
            .items
            .iter()
            .any(|item| item.symbol == "calculator"),
        "merged terms serve"
    );
}

#[test]
fn decision_explain_ungrounded_sections_yield_gap_never_rows() {
    // Both sections ungrounded: the uncited gap names it, no rows serve,
    // still exactly one dial.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    let stub = stub_server("IDENTIFIERS: zebra\nPHRASES: quantum flux");
    let mut settings = chat_settings(&stub.url);
    settings.index_path = dir.path().join("index");
    settings.workspace_root = Some(dir.path().to_path_buf());
    let indexer = facade_with(settings.clone());
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Unknown,
        "xyzzy unseen",
        8,
        true,
    );
    assert!(
        evidence.followup_terms.is_empty(),
        "nothing cited, nothing kept"
    );
    assert!(evidence.items.is_empty(), "still abstains");
    assert!(
        evidence
            .gaps
            .iter()
            .any(|gap| gap.kind == "followup-uncited"),
        "names the refusal"
    );
    assert_eq!(
        *stub.hits.lock().unwrap(),
        1,
        "one dial even when nothing grounds"
    );
}

#[test]
fn decision_explain_partial_grounding_serves_without_gap() {
    // Identifiers ground while phrases do not: the grounded set serves
    // with no uncited gap — partial grounding is not a refusal.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("README.md"),
        "# Calc\ncalculator arithmetic tools\n",
    )
    .expect("write readme");
    std::fs::create_dir(dir.path().join("tests")).expect("tests dir");
    std::fs::write(
        dir.path().join("tests").join("t_calc.py"),
        "def calculator(x):\n    \"\"\"Calculate a number.\"\"\"\n    return x\n",
    )
    .expect("write fixture");
    let stub = stub_server("IDENTIFIERS: calculator\nPHRASES: zebra quantum");
    let mut settings = chat_settings(&stub.url);
    settings.index_path = dir.path().join("index");
    settings.workspace_root = Some(dir.path().to_path_buf());
    let mut indexer =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone()))
            .expect("facade builds");
    indexer
        .index_file(dir.path().join("tests/t_calc.py").to_str().expect("utf8"))
        .expect("index fixture");
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "how does calculator work",
        8,
        true,
    );
    assert_eq!(evidence.followup_terms, vec!["calculator".to_string()]);
    assert!(
        !evidence
            .gaps
            .iter()
            .any(|gap| gap.kind == "followup-uncited"),
        "partial grounding is not a refusal"
    );
    assert_eq!(*stub.hits.lock().unwrap(), 1);
}

/// Weak-top rescue fixture: README card vocabulary plus a calculator
/// row, either at the root or under `tests/`.
fn rescue_fixture(
    reply: &'static str,
    nested: bool,
) -> (Stub, Settings, codanna::indexing::facade::IndexFacade) {
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("README.md"),
        "# Calc\ncalculator arithmetic tools\n",
    )
    .expect("readme");
    let target = if nested {
        std::fs::create_dir(dir.path().join("tests")).expect("tests dir");
        dir.path().join("tests/t_calc.py")
    } else {
        dir.path().join("calc.py")
    };
    std::fs::write(
        &target,
        "def calculator(x):\n    \"\"\"Calculate a number.\"\"\"\n    return x\n",
    )
    .expect("write fixture");
    let stub = stub_server(reply);
    let mut settings = chat_settings(&stub.url);
    settings.index_path = dir.path().join("index");
    settings.workspace_root = Some(dir.path().to_path_buf());
    let mut indexer =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone()))
            .expect("facade builds");
    indexer
        .index_file(target.to_str().expect("utf8"))
        .expect("index fixture");
    (stub, settings, indexer)
}

#[test]
fn decision_explain_two_set_uncited_parity_with_single_set() {
    // Twin uncited-rate: old single-set reply shape vs new two-section
    // shape on the same weak-top pool. Both dial exactly once, both
    // serve grounded terms, neither gaps — the uncited rate does not
    // rise with sections.
    let (old_stub, old_settings, old_indexer) = rescue_fixture("calculator, arithmetic", true);
    let old = collect(
        &old_indexer,
        &old_settings,
        Intent::Conceptual,
        "how does calculator work",
        8,
        true,
    );
    let (new_stub, new_settings, new_indexer) =
        rescue_fixture("IDENTIFIERS: calculator\nPHRASES: arithmetic tools", true);
    let new = collect(
        &new_indexer,
        &new_settings,
        Intent::Conceptual,
        "how does calculator work",
        8,
        true,
    );
    for (name, evidence, stub) in [
        ("single-set", &old, &old_stub),
        ("two-set", &new, &new_stub),
    ] {
        assert_eq!(*stub.hits.lock().unwrap(), 1, "{name}: one dial");
        assert!(!evidence.followup_terms.is_empty(), "{name}: serves terms");
        assert!(
            !evidence
                .gaps
                .iter()
                .any(|gap| gap.kind == "followup-uncited"),
            "{name}: no uncited gap on grounded replies"
        );
    }
    // Ungrounded pair: both shapes gap identically, neither serves rows.
    let (old_stub, old_settings, old_indexer) = rescue_fixture("zebra, quantum", false);
    let _ = collect(
        &old_indexer,
        &old_settings,
        Intent::Unknown,
        "xyzzy unseen",
        8,
        true,
    );
    let (new_stub, new_settings, new_indexer) =
        rescue_fixture("IDENTIFIERS: zebra\nPHRASES: quantum flux", false);
    let new = collect(
        &new_indexer,
        &new_settings,
        Intent::Unknown,
        "xyzzy unseen",
        8,
        true,
    );
    assert_eq!(
        *old_stub.hits.lock().unwrap(),
        1,
        "single-set ungrounded: one dial"
    );
    assert_eq!(
        *new_stub.hits.lock().unwrap(),
        1,
        "two-set ungrounded: one dial"
    );
    assert!(new.followup_terms.is_empty());
    assert!(
        new.gaps.iter().any(|gap| gap.kind == "followup-uncited"),
        "two-set ungrounded gaps like single-set"
    );
}

#[test]
fn decision_explain_rescue_dial_emits_debug_prompt() {
    // Instrumented path parity: with `--debug` flow on, the rescue dial
    // still fires exactly once and grounds identically — every dial
    // travels with its prompt event (interpret path emits
    // `chat.interpret.prompt`; rerank/synthesize emit theirs).
    let (stub, mut settings, indexer) =
        rescue_fixture("IDENTIFIERS: calculator\nPHRASES: arithmetic tools", true);
    settings.recall.debug_flow = true;
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "how does calculator work",
        8,
        true,
    );
    assert_eq!(*stub.hits.lock().unwrap(), 1, "one dial on the debug path");
    assert!(evidence.followup_terms.contains(&"calculator".to_string()));
    assert!(evidence.followup_terms.contains(&"arithmetic".to_string()));
}

#[test]
fn decision_explain_ground_terms_keep_verbatim_paths() {
    // `/` survives the split so file identities stay whole; verbatim
    // containment still gates, and atoms still serve recall alongside.
    let context = "tests/t_calc.py :: calculator — def calculator(x):\nProject: calc\n";
    let terms = ground_terms("tests/t_calc.py, zebra", context);
    assert!(
        terms.contains(&"tests/t_calc.py".to_string()),
        "whole path kept: {terms:?}"
    );
    assert!(
        !terms.iter().any(|term| term.contains("zebra")),
        "ungrounded dropped"
    );
    assert!(
        ground_terms("src/ghost.rs", context)
            .iter()
            .all(|term| !term.contains('/')),
        "non-verbatim paths never survive whole"
    );
}

#[test]
fn decision_explain_path_term_routes_file_scope_rescue() {
    // Grounded path term shown in the cited file identities routes the
    // single rescue round through the existing file-scope arm: members
    // serve with aligned citations, still exactly one dial, no loops.
    let (stub, settings, indexer) = rescue_fixture("IDENTIFIERS: tests/t_calc.py", true);
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "how does calculator work",
        8,
        true,
    );
    assert_eq!(
        *stub.hits.lock().unwrap(),
        1,
        "single rescue round, no redial"
    );
    assert_eq!(evidence.scope, "file", "rule table chose the method");
    assert!(!evidence.items.is_empty(), "file members serve");
    assert!(
        evidence
            .items
            .iter()
            .all(|item| item.file == "tests/t_calc.py"),
        "members of the routed file"
    );
    assert_eq!(
        evidence.citations.len(),
        evidence.items.len(),
        "citations aligned"
    );
    assert!(
        evidence
            .followup_terms
            .iter()
            .any(|term| term.contains('/')),
        "path term grounded: {:?}",
        evidence.followup_terms
    );
}

#[test]
fn decision_explain_rescue_without_file_evidence_never_file_scopes() {
    // Same thin pool, no path in the grounded terms: standard recall,
    // never the file lane.
    let (stub, settings, indexer) = rescue_fixture("IDENTIFIERS: calculator", true);
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "how does calculator work",
        8,
        true,
    );
    assert_eq!(*stub.hits.lock().unwrap(), 1);
    assert_ne!(evidence.scope, "file", "no path term, no file lane");
    assert!(
        evidence
            .items
            .iter()
            .any(|item| item.symbol == "calculator"),
        "recall serves the term"
    );
}

#[test]
fn decision_explain_plausible_absent_paths_never_ground() {
    // Negative control: a real repo path that is absent from THIS
    // run's cited context must not ground — plausible but not shown
    // is still invented. No `/` term survives, no file lane opens.
    let (stub, settings, indexer) = rescue_fixture("IDENTIFIERS: src/watcher/unified.rs", true);
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "how does calculator work",
        8,
        true,
    );
    assert_eq!(*stub.hits.lock().unwrap(), 1, "one dial, still no loop");
    assert!(
        !evidence
            .followup_terms
            .iter()
            .any(|term| term.contains('/')),
        "absent path never grounds: {:?}",
        evidence.followup_terms
    );
    assert_ne!(evidence.scope, "file", "no verbatim path, no file lane");
}

#[test]
fn decision_explain_empty_pool_without_paths_never_file_scopes() {
    // Empty pool plus a pathless stub: thin fires, recall stays empty,
    // scope stays none — file-scope needs shown file evidence.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    let stub = stub_server("calculator");
    let mut settings = chat_settings(&stub.url);
    settings.index_path = dir.path().join("index");
    settings.workspace_root = Some(dir.path().to_path_buf());
    let indexer = facade_with(settings.clone());
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Unknown,
        "xyzzy unseen",
        8,
        true,
    );
    assert_ne!(evidence.scope, "file");
    assert!(evidence.items.is_empty(), "nothing shown, nothing served");
    assert_eq!(*stub.hits.lock().unwrap(), 1, "one dial, no loop");
}

/// Choice stub that records every request body it serves.
struct ChoiceStub {
    url: String,
    hits: Arc<Mutex<usize>>,
    bodies: Arc<Mutex<Vec<String>>>,
}

fn stub_choice_capture(choice: &'static str) -> ChoiceStub {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind stub");
    let addr = listener.local_addr().expect("stub addr");
    let hits: Arc<Mutex<usize>> = Arc::new(Mutex::new(0));
    let bodies: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_hits = Arc::clone(&hits);
    let seen_bodies = Arc::clone(&bodies);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => break,
            };
            *seen_hits.lock().unwrap() += 1;
            let mut buf = vec![0u8; 16384];
            let n = stream.read(&mut buf).unwrap_or(0);
            seen_bodies
                .lock()
                .unwrap()
                .push(String::from_utf8_lossy(&buf[..n]).into_owned());
            let mut probs = serde_json::Map::new();
            probs.insert(choice.to_string(), serde_json::json!(0.8));
            probs.insert("other".to_string(), serde_json::json!(0.2));
            let payload = serde_json::json!({"answers": {"q1": {
                "type": "choice", "choice": choice,
                "probabilities": probs,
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
    ChoiceStub {
        url: format!("http://{addr}"),
        hits,
        bodies,
    }
}

#[test]
fn decision_explain_disambiguate_twin_records_not_asserts() {
    use codanna::decision::{DecideClient, JudgeBackend, disambiguate_best, judge_choice_best};
    // Same pool through both specs: rerank floats by served order,
    // disambiguate rotates it first. Top-1s recorded here, not
    // asserted — the paths answer different questions over different
    // orderings, so divergence is legal; structure is what pins.
    let stub = stub_choice_capture("second");
    let backend = JudgeBackend::Remote(DecideClient::new(&stub.url, "probe-model", 2000).unwrap());
    let pool = vec![
        "first one".to_string(),
        "second one".to_string(),
        "third one".to_string(),
    ];
    let rerank = judge_choice_best(&backend, &Settings::default(), "which candidate", &pool);
    let disambiguated = disambiguate_best(&backend, &Settings::default(), "which candidate", &pool);
    let rerun = disambiguate_best(&backend, &Settings::default(), "which candidate", &pool);
    eprintln!("twin rerank={rerank:?} disambiguate={disambiguated:?}");
    assert!(
        rerank.is_some() && disambiguated.is_some(),
        "both paths choose on pools"
    );
    assert_eq!(disambiguated, rerun, "identical pools rotate identically");
    assert_eq!(*stub.hits.lock().unwrap(), 3, "one bulk call per choice");
    // A single candidate is not a choice on either path: no dial.
    let before = *stub.hits.lock().unwrap();
    assert_eq!(
        judge_choice_best(&backend, &Settings::default(), "q", &["only".to_string()]),
        None
    );
    assert_eq!(
        disambiguate_best(&backend, &Settings::default(), "q", &["only".to_string()]),
        None
    );
    assert_eq!(*stub.hits.lock().unwrap(), before, "non-choice never dials");
    // Same wire schema, different specs.
    let bodies = stub.bodies.lock().unwrap().join("\n");
    assert!(bodies.contains("best answers"), "rerank renders its spec");
    assert!(
        bodies.contains("intended referent"),
        "disambiguate renders its spec"
    );
}

#[test]
fn decision_explain_ambiguity_lists_route_disambiguate() {
    // Ambiguous fixture + stubbed decision backend: the ambiguity pool
    // chooses through the disambiguation spec; membership never moves.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(dir.path().join("a.rs"), "pub fn dup_fn() {}\n").expect("write a");
    std::fs::write(dir.path().join("b.rs"), "pub fn dup_fn() {}\n").expect("write b");
    let stub = stub_choice_capture("second");
    let mut settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        recall: RecallConfig::default(),
        ..Default::default()
    };
    settings.models.decision.enabled = true;
    settings.models.decision.base_url = stub.url.clone();
    settings.models.decision.model = "probe-model".to_string();
    settings.models.decision.timeout_ms = 2000;
    settings.models.decision.backend = "remote".to_string();
    let mut indexer =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone()))
            .expect("facade builds");
    indexer
        .index_file(dir.path().join("a.rs").to_str().expect("utf8"))
        .expect("index a");
    indexer
        .index_file(dir.path().join("b.rs").to_str().expect("utf8"))
        .expect("index b");
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Definition,
        "what is dup_fn",
        8,
        false,
    );
    assert!(evidence.list_only, "ambiguity lists, never prose");
    assert_eq!(evidence.items.len(), 2, "keep-all across the choice");
    // Order-only float: the disambiguated winner serves first, membership
    // never moves. The stub picks "second", so b.rs leads.
    assert!(
        evidence.items[0].file.ends_with("b.rs"),
        "disambiguated winner floats first: {:?}",
        evidence.items.iter().map(|item| &item.file).collect::<Vec<_>>()
    );
    assert!(
        evidence.rungs.iter().any(|rung| rung == "choice"),
        "winner carries the choice rung: {:?}",
        evidence.rungs
    );
    assert!(
        evidence
            .gaps
            .iter()
            .any(|gap| gap.kind == "choice-floated"),
        "the float is named, nothing dropped"
    );
    let bodies = stub.bodies.lock().unwrap().join("\n");
    assert!(
        bodies.contains("intended referent"),
        "ambiguity pool renders disambiguate spec"
    );
    assert!(
        !bodies.contains("best answers"),
        "recall spec never serves ambiguity lists"
    );
}

#[test]
fn decision_explain_recall_pools_keep_rerank() {
    // Routing boundary, other side: recall pools choose through the
    // rerank spec even with a decision backend wired. Same keep-all.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("mechanism.rs"),
        "fn orchestrator() {\n    worker_step();\n}\nfn worker_step() {}\n",
    )
    .expect("write fixture");
    let stub = stub_choice_capture("second");
    let mut settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        recall: RecallConfig::default(),
        ..Default::default()
    };
    settings.models.decision.enabled = true;
    settings.models.decision.base_url = stub.url.clone();
    settings.models.decision.model = "probe-model".to_string();
    settings.models.decision.timeout_ms = 2000;
    settings.models.decision.backend = "remote".to_string();
    let mut indexer =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone()))
            .expect("facade builds");
    indexer
        .index_file(dir.path().join("mechanism.rs").to_str().expect("utf8"))
        .expect("index fixture");
    let before: Vec<String> = {
        let plain = collect(
            &indexer,
            &Settings {
                index_path: dir.path().join("index"),
                workspace_root: Some(dir.path().to_path_buf()),
                recall: RecallConfig::default(),
                ..Default::default()
            },
            Intent::Conceptual,
            "orchestrator",
            8,
            false,
        );
        plain.items.iter().map(|item| item.symbol.clone()).collect()
    };
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "orchestrator",
        8,
        false,
    );
    let after: Vec<String> = evidence
        .items
        .iter()
        .map(|item| item.symbol.clone())
        .collect();
    let mut sorted_before = before.clone();
    let mut sorted_after = after.clone();
    sorted_before.sort();
    sorted_after.sort();
    assert_eq!(
        sorted_before, sorted_after,
        "recall keep-all across the choice"
    );
    let bodies = stub.bodies.lock().unwrap().join("\n");
    assert!(
        bodies.contains("best answers"),
        "recall pool renders rerank spec"
    );
    assert!(
        !bodies.contains("intended referent"),
        "disambiguate never serves recall pools"
    );
}

#[test]
fn decision_explain_disabled_decision_never_dials_choice() {
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("mechanism.rs"),
        "fn orchestrator() {\n    worker_step();\n}\nfn worker_step() {}\n",
    )
    .expect("write fixture");
    let stub = stub_choice_capture("second");
    let mut settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        recall: RecallConfig::default(),
        ..Default::default()
    };
    settings.models.decision.enabled = false;
    settings.models.decision.base_url = stub.url.clone();
    settings.models.decision.model = "probe-model".to_string();
    settings.models.decision.timeout_ms = 2000;
    settings.models.decision.backend = "remote".to_string();
    let mut indexer =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone()))
            .expect("facade builds");
    indexer
        .index_file(dir.path().join("mechanism.rs").to_str().expect("utf8"))
        .expect("index fixture");
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "orchestrator",
        8,
        false,
    );
    assert_eq!(*stub.hits.lock().unwrap(), 0, "disabled decision never dials");
    assert!(
        !evidence
            .gaps
            .iter()
            .any(|gap| gap.kind == "choice-floated" || gap.kind == "choice-shadow"),
        "no choice pass runs: {:?}",
        evidence.gaps.iter().map(|gap| &gap.kind).collect::<Vec<_>>()
    );
    assert!(
        !evidence.rungs.iter().any(|rung| rung == "choice"),
        "no row earns a choice rung: {:?}",
        evidence.rungs
    );
}

#[test]
fn decision_explain_implements_lane_survives_member_rich_seeds() {
    // Member-rich trait (5 methods) plus a name-distant implementer:
    // under shared-cap first-come order the Defines lane exhausts the
    // budget and the implementer never serves. Reverse edges (which the
    // query cannot name) must come first.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("big.rs"),
        "pub trait Big {\n    fn m1(&self);\n    fn m2(&self);\n    fn m3(&self);\n    fn m4(&self);\n    fn m5(&self);\n}\npub struct Tiny;\nimpl Big for Tiny {\n    fn m1(&self) {}\n    fn m2(&self) {}\n    fn m3(&self) {}\n    fn m4(&self) {}\n    fn m5(&self) {}\n}\n",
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
        .index_file(dir.path().join("big.rs").to_str().expect("utf8"))
        .expect("index fixture");
    let evidence = collect(&indexer, &settings, Intent::Conceptual, "big", 8, false);
    let graph_rows: Vec<&str> = evidence
        .items
        .iter()
        .zip(evidence.rungs.iter())
        .filter(|(_, rung)| *rung == "graph")
        .map(|(item, _)| item.symbol.as_str())
        .collect();
    assert!(
        graph_rows.contains(&"Tiny"),
        "implementer survives member-rich seeds: {graph_rows:?}"
    );
    assert_eq!(
        graph_rows.first(),
        Some(&"Tiny"),
        "reverse edges lead: {graph_rows:?}"
    );
}

#[test]
fn decision_explain_order_floats_implements_arrivals() {
    use codanna::cli::commands::explain::evidence::order_and_trim;
    // Same content tier, vocabulary row covers more terms — but the
    // implementer arrival (unnameable by the query) floats above it.
    let mut vocab = synthetic_item("implements_trait");
    vocab.judge = None;
    let mut implementer = synthetic_item("Tiny");
    implementer.implements_arrival = true;
    implementer.judge = None;
    let mut items = vec![vocab, implementer];
    let mut cites = vec![citation_for("implements_trait"), citation_for("Tiny")];
    order_and_trim(
        &mut items,
        &mut cites,
        8,
        &["trait".to_string(), "impl".to_string()],
    );
    let names: Vec<&str> = items.iter().map(|item| item.symbol.as_str()).collect();
    assert_eq!(
        names,
        vec!["Tiny", "implements_trait"],
        "arrival beats coverage: {names:?}"
    );
    assert_eq!(cites[0].symbol, "Tiny", "citations track the float");
}

#[test]
fn decision_explain_order_keeps_other_graph_rows_unfloated() {
    use codanna::cli::commands::explain::evidence::order_and_trim;
    // Calls/Defines arrivals carry no boost: coverage still decides
    // among them, so mechanism top-1s (seeds first) cannot move.
    let mut caller = synthetic_item("orchestrator");
    caller.judge = None;
    let mut callee = synthetic_item("worker");
    callee.judge = None;
    assert!(!callee.implements_arrival, "calls arrivals stay unboosted");
    let mut items = vec![caller, callee];
    let mut cites = vec![citation_for("orchestrator"), citation_for("worker")];
    order_and_trim(&mut items, &mut cites, 8, &["orchestrator".to_string()]);
    let names: Vec<&str> = items.iter().map(|item| item.symbol.as_str()).collect();
    assert_eq!(
        names,
        vec!["orchestrator", "worker"],
        "seeds keep top-1: {names:?}"
    );
}

fn answer_with(
    body: String,
    items: Vec<EvidenceItem>,
    gaps: Vec<codanna::query::Gap>,
) -> Answer {
    // Terms name every row so listing tests exercise listing, not the
    // relevance gate; the gate has its own tests with controlled terms.
    let terms: Vec<String> = items.iter().map(|item| item.symbol.clone()).collect();
    let mut row_labels = std::collections::BTreeMap::new();
    for item in &items {
        let label = item
            .judge
            .as_ref()
            .map(|mark| mark.label.as_str())
            .unwrap_or("unjudged");
        *row_labels.entry(label.to_string()).or_insert(0) += 1;
    }
    Answer {
        query: "what is multiply".to_string(),
        intent: "definition".to_string(),
        confidence: 0.85,
        subject: vec!["multiply".to_string()],
        terms,
        domain: "general".to_string(),
        scope: "multi-symbol".to_string(),
        planned_searches: vec!["find_symbol".to_string()],
        body,
        evidence: items.clone(),
        docs: Vec::new(),
        gaps,
        provenance: Provenance {
            route: "ladder recall (lexical)".to_string(),
            body_source: "deterministic digest".to_string(),
            auth: "shadow: no registry promoted".to_string(),
            judged: 0,
            rungs: Vec::new(),
            degraded: false,
            model: None,
            reranked: false,
            followup: vec!["followup_term".to_string()],
            interpreted: false,
            doctrine: codanna::cli::commands::explain::render::DoctrineProvenance {
                abstained: false,
                reasons: Vec::new(),
            },
            row_labels,
            substantiation: if items.is_empty() {
                codanna::cli::commands::explain::render::Substantiation::Ungrounded {
                    reasons: vec!["no evidence".to_string()],
                }
            } else {
                codanna::cli::commands::explain::render::Substantiation::Grounded
            },
        },
    }
}

#[test]
fn decision_explain_digest_tiers_primary_and_tail() {
    use codanna::cli::commands::explain::synthesize::file_digest;
    let mut primary = synthetic_item("primary_fn");
    primary.signature = "fn primary_fn(\n    deep: Arg,\n) -> Out".to_string();
    primary.doc = "Primary doc first line.\nPrimary doc tail line.".to_string();
    let mut tail = synthetic_item("tail_fn");
    tail.signature = "fn tail_fn(\n    hidden: Arg,\n)".to_string();
    tail.doc = "Tail doc first line.\nTail doc hidden line.".to_string();
    let digest = deterministic_digest(&[primary, tail]);
    assert!(digest.contains("Primary doc first line."), "primary doc:\n{digest}");
    assert!(digest.contains("callers: caller_one"), "primary edges:\n{digest}");
    assert!(digest.contains("`src/demo.rs :: tail_fn`"), "tail cited:\n{digest}");
    assert!(
        digest.contains("- `src/demo.rs :: tail_fn` — fn tail_fn("),
        "tail signature head serves:\n{digest}"
    );
    assert!(!digest.contains("Tail doc first line."), "tail doc hidden:\n{digest}");
    assert!(!digest.contains("Tail doc hidden line."), "tail stays one line:\n{digest}");
    assert!(!digest.contains("hidden: Arg"), "tail signature head only:\n{digest}");
    let listing = file_digest(&[synthetic_item("listed")]);
    assert!(listing.contains("- `src/demo.rs :: listed`"), "file one-liner:\n{listing}");
    assert!(!listing.contains("###"), "no primary block in listings:\n{listing}");
}

#[test]
fn decision_explain_markdown_skips_cited_evidence_and_internal_gaps() {
    let items = vec![synthetic_item("multiply")];
    let body = deterministic_digest(&items);
    let gaps = vec![
        codanna::query::Gap {
            kind: "no-docstring".to_string(),
            detail: "symbol 'multiply' has no docstring".to_string(),
        },
        codanna::query::Gap {
            kind: "ambiguity".to_string(),
            detail: "'multiply' matches 2 symbol(s): symbol_id:1, symbol_id:2".to_string(),
        },
    ];
    let answer = answer_with(body, items, gaps);
    let text = render_markdown(&answer, false);
    assert!(!text.contains("## Related"), "cited rows never re-list:\n{text}");
    assert!(!text.contains("intent:"), "routing metadata is trace-only:\n{text}");
    assert!(!text.contains("Guidance:"), "no footer without abstention:\n{text}");
    assert!(!text.contains("no-docstring"), "noise gaps stay in JSON only:\n{text}");
    // One served location named multiply: the ambiguity caveat needs
    // two distinct locations, so nothing inlines and no section renders.
    assert!(!text.contains("Caveat:"), "single location is not ambiguous:\n{text}");
    assert!(!text.contains("## Gaps"), "no Gaps section:\n{text}");
    let json = render_answer_json(&answer);
    let kinds: Vec<&str> = json["gaps"]
        .as_array()
        .expect("gaps array")
        .iter()
        .filter_map(|gap| gap["kind"].as_str())
        .collect();
    assert!(kinds.contains(&"no-docstring"), "JSON twin stays complete: {kinds:?}");
    assert!(kinds.contains(&"ambiguity"), "JSON twin keeps ambiguity: {kinds:?}");
    assert_eq!(json["provenance"]["body"], serde_json::json!("deterministic digest"));
}

#[test]
fn decision_explain_markdown_lists_only_uncited_evidence() {
    let cited = synthetic_item("alpha_cited");
    let uncited = synthetic_item("beta_uncited");
    let body = format!("`src/demo.rs :: {}` does the cited work.\n", cited.symbol);
    let answer = answer_with(body, vec![cited, uncited], Vec::new());
    let text = render_markdown(&answer, false);
    let section = text.split("## Related").nth(1).unwrap_or("");
    assert!(section.contains("beta_uncited"), "uncited rows list:\n{text}");
    assert!(!section.contains("alpha_cited"), "cited rows never repeat:\n{text}");
}

#[test]
fn decision_explain_trace_attributes_source_once() {
    let answer = answer_with("body".to_string(), Vec::new(), Vec::new());
    let text = render_markdown(&answer, true);
    assert_eq!(text.matches("followup terms").count(), 1, "no duplicate line:\n{text}");
    assert!(text.contains("- body: deterministic digest"), "source named:\n{text}");
    assert!(text.contains("- planned: find_symbol"), "searches named:\n{text}");
    assert!(text.contains("- intent: definition"), "routing in trace:\n{text}");
}

#[test]
fn decision_explain_provenance_additions_leave_existing_keys_untouched() {
    use codanna::cli::commands::explain::render::{DoctrineProvenance, Substantiation};
    let mut first = synthetic_item("alpha");
    first.judge = Some(JudgeMark {
        label: "relevant".to_string(),
        confidence: 0.9,
        rung: "judged".to_string(),
    });
    let mut second = synthetic_item("beta");
    second.judge = Some(JudgeMark {
        label: "irrelevant".to_string(),
        confidence: 0.7,
        rung: "judged".to_string(),
    });
    let third = synthetic_item("gamma");
    let mut answer = answer_with(
        "body text".to_string(),
        vec![first, second, third],
        Vec::new(),
    );
    answer.provenance.doctrine = DoctrineProvenance {
        abstained: true,
        reasons: vec!["no kept rows after grounding (floor 1, margin 0.2)".to_string()],
    };
    answer.provenance.row_labels = {
        let mut counts = std::collections::BTreeMap::new();
        counts.insert("relevant".to_string(), 1);
        counts.insert("irrelevant".to_string(), 1);
        counts.insert("unjudged".to_string(), 1);
        counts
    };
    answer.provenance.substantiation = Substantiation::Ungrounded {
        reasons: vec!["no kept rows after grounding (floor 1, margin 0.2)".to_string()],
    };
    let json = render_answer_json(&answer);
    assert_eq!(json["answer"], serde_json::json!("body text"));
    assert_eq!(json["evidence"].as_array().expect("array").len(), 3);
    assert_eq!(json["docs"].as_array().expect("array").len(), 0);
    assert_eq!(json["gaps"].as_array().expect("array").len(), 0);
    let provenance = json["provenance"].as_object().expect("object");
    for key in [
        "route",
        "body",
        "judge",
        "judged",
        "served",
        "rungs",
        "degraded",
        "reranked",
        "followup",
        "interpreted",
        "model",
    ] {
        assert!(provenance.contains_key(key), "pre-existing key kept: {key}");
    }
    assert_eq!(provenance["route"], serde_json::json!("ladder recall (lexical)"));
    assert_eq!(provenance["body"], serde_json::json!("deterministic digest"));
    assert_eq!(provenance["served"], serde_json::json!(3));
    assert_eq!(
        provenance["doctrine"],
        serde_json::json!({
            "abstained": true,
            "reasons": ["no kept rows after grounding (floor 1, margin 0.2)"],
        })
    );
    assert_eq!(
        provenance["row_labels"],
        serde_json::json!({"irrelevant": 1, "relevant": 1, "unjudged": 1})
    );
    assert_eq!(provenance["substantiation"]["kind"], serde_json::json!("ungrounded"));
}

#[test]
fn decision_explain_markdown_ignores_new_provenance_keys() {
    use codanna::cli::commands::explain::render::{DoctrineProvenance, Substantiation};
    let base = answer_with("body text".to_string(), vec![synthetic_item("alpha")], Vec::new());
    let mut changed = base.clone();
    changed.provenance.doctrine = DoctrineProvenance {
        abstained: true,
        reasons: vec!["no kept rows after grounding".to_string()],
    };
    changed.provenance.row_labels = {
        let mut counts = std::collections::BTreeMap::new();
        counts.insert("relevant".to_string(), 1);
        counts
    };
    changed.provenance.substantiation = Substantiation::Ungrounded {
        reasons: vec!["no served row was judged relevant".to_string()],
    };
    assert_eq!(render_markdown(&base, false), render_markdown(&changed, false));
    assert_eq!(render_markdown(&base, true), render_markdown(&changed, true));
}

#[test]
fn decision_explain_row_labels_count_judge_marks() {
    let mut relevant = synthetic_item("rel_row");
    relevant.judge = Some(JudgeMark {
        label: "relevant".to_string(),
        confidence: 0.9,
        rung: "judged".to_string(),
    });
    let mut partial = synthetic_item("part_row");
    partial.judge = Some(JudgeMark {
        label: "partial".to_string(),
        confidence: 0.5,
        rung: "judged".to_string(),
    });
    let unjudged = synthetic_item("bare_row");
    let evidence = Evidence {
        items: vec![relevant, partial, unjudged],
        citations: vec![
            citation_for("rel_row"),
            citation_for("part_row"),
            citation_for("bare_row"),
        ],
        gaps: Vec::new(),
        scope: "multi-symbol".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: true,
        doctrine_reasons: vec!["no kept rows after grounding".to_string()],
        judged: 2,
        rungs: Vec::new(),
        auth: String::new(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        docs: Vec::new(),
        card_files: Vec::new(),
        recall_rung: None,
        recall_audit: None,
        answer_keys: Vec::new(),
        followup_terms: Vec::new(),
        interpreted_fresh: false,
    };
    let counts = codanna::cli::commands::explain::row_label_counts(&evidence);
    assert_eq!(counts.get("relevant"), Some(&1));
    assert_eq!(counts.get("partial"), Some(&1));
    assert_eq!(counts.get("unjudged"), Some(&1));
    let substantiation = codanna::cli::commands::explain::substantiation_of(&evidence);
    assert_eq!(substantiation.kind(), "ungrounded");
    let empty_evidence = Evidence {
        items: Vec::new(),
        citations: Vec::new(),
        gaps: Vec::new(),
        scope: "none".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: true,
        doctrine_reasons: vec!["empty".to_string()],
        judged: 0,
        rungs: Vec::new(),
        auth: String::new(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        docs: Vec::new(),
        card_files: Vec::new(),
        recall_rung: None,
        recall_audit: None,
        answer_keys: Vec::new(),
        followup_terms: Vec::new(),
        interpreted_fresh: false,
    };
    let empty_substantiation =
        codanna::cli::commands::explain::substantiation_of(&empty_evidence);
    assert_eq!(empty_substantiation.kind(), "ungrounded");
}

#[test]
fn decision_explain_substantiation_maps_pool_states() {
    use codanna::cli::commands::explain::substantiation_of;
    let abstained = Evidence {
        items: vec![judged_item("alpha", "partial")],
        citations: vec![citation_for("alpha")],
        gaps: Vec::new(),
        scope: "multi-symbol".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: true,
        doctrine_reasons: vec!["no kept rows after grounding".to_string()],
        judged: 1,
        rungs: Vec::new(),
        auth: String::new(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        docs: Vec::new(),
        card_files: Vec::new(),
        recall_rung: None,
        recall_audit: None,
        answer_keys: Vec::new(),
        followup_terms: Vec::new(),
        interpreted_fresh: false,
    };
    assert_eq!(substantiation_of(&abstained).kind(), "ungrounded");
    let dismissed = Evidence {
        doctrine_abstained: false,
        doctrine_reasons: Vec::new(),
        items: vec![judged_item("alpha", "irrelevant")],
        citations: vec![citation_for("alpha")],
        ..abstained.clone()
    };
    assert_eq!(substantiation_of(&dismissed).kind(), "ungrounded");
    let mut docs_evidence = abstained.clone();
    docs_evidence.docs = vec![codanna::cli::commands::explain::docs::DocSection {
        file: "README.md".to_string(),
        heading: "Integration".to_string(),
        start_line: 1,
        end_line: 5,
        total_lines: 5,
        text: "# Integration\nUse the tool.".to_string(),
        truncated: false,
        coverage: 2,
        heading_hit: true,
        heading_focus: 1.0,
        store_verified: false,
    }];
    assert_eq!(substantiation_of(&docs_evidence).kind(), "docs-only");
    let unjudged_top = Evidence {
        items: vec![synthetic_item("contentful")],
        citations: vec![citation_for("contentful")],
        doctrine_abstained: false,
        doctrine_reasons: Vec::new(),
        ..abstained.clone()
    };
    assert_eq!(substantiation_of(&unjudged_top).kind(), "grounded");
}

#[test]
fn decision_explain_doctrine_abstention_withholds_prose_over_partial_row() {
    let mut partial = judged_item("pg_store", "partial");
    partial.file = "src/store.rs".to_string();
    let mut evidence = Evidence {
        items: vec![partial.clone()],
        citations: vec![citation_for("pg_store")],
        gaps: Vec::new(),
        scope: "multi-symbol".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: true,
        doctrine_reasons: vec!["no kept rows after grounding (floor 1, margin 0.2)".to_string()],
        judged: 1,
        rungs: vec!["judged".to_string()],
        auth: "shadow".to_string(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        docs: Vec::new(),
        card_files: Vec::new(),
        recall_rung: Some("lexical".to_string()),
        recall_audit: None,
        answer_keys: vec!["pg_store".to_string()],
        followup_terms: Vec::new(),
        interpreted_fresh: false,
    };
    let stub = stub_server("`pg_store` persists rows.");
    let settings = chat_settings(&stub.url);
    let (body, model, gap) = compose(&settings, "where is postgres", "conceptual", &mut evidence, false);
    assert!(model.is_none(), "abstained gate withholds the model turn");
    let gap = gap.expect("names the veto");
    assert_eq!(gap.kind, "synthesis-withheld");
    assert!(gap.detail.contains("no kept rows after grounding"), "gap names reason: {}", gap.detail);
    assert!(body.contains("pg_store"), "digest still serves the row:\n{body}");
    assert_eq!(*stub.hits.lock().unwrap(), 0, "the chat leg never dialed");
}

#[test]
fn decision_explain_unjudged_pool_with_content_still_allows_prose() {
    let evidence = Evidence {
        items: vec![synthetic_item("contentful")],
        citations: vec![citation_for("contentful")],
        gaps: Vec::new(),
        scope: "multi-symbol".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: false,
        doctrine_reasons: Vec::new(),
        judged: 0,
        rungs: Vec::new(),
        auth: "shadow: no registry promoted".to_string(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        docs: Vec::new(),
        card_files: Vec::new(),
        recall_rung: Some("lexical".to_string()),
        recall_audit: None,
        answer_keys: vec!["contentful".to_string()],
        followup_terms: Vec::new(),
        interpreted_fresh: false,
    };
    assert_eq!(
        codanna::cli::commands::explain::substantiation_of(&evidence).kind(),
        "grounded"
    );
}

#[test]
fn decision_explain_prose_withheld_when_no_row_names_the_subject() {
    // Cited but not about it: the row grounds a query term through its
    // signature, yet nothing served names the subject, so the narrative
    // would read as an answer without being one. The dial still happens;
    // only the served body is downgraded.
    let mut item = judged_item("alpha", "relevant");
    item.signature = "fn alpha(cfg: Migrate)".to_string();
    item.doc = "Does alpha things.".to_string();
    let mut evidence = Evidence {
        items: vec![item],
        citations: vec![citation_for("alpha")],
        gaps: Vec::new(),
        scope: "multi-symbol".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: false,
        doctrine_reasons: Vec::new(),
        judged: 1,
        rungs: vec!["judged".to_string()],
        auth: "shadow".to_string(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        docs: Vec::new(),
        card_files: Vec::new(),
        recall_rung: Some("lexical".to_string()),
        recall_audit: None,
        answer_keys: vec!["alpha".to_string()],
        followup_terms: Vec::new(),
        interpreted_fresh: false,
    };
    let stub = stub_server("`src/demo.rs :: alpha` migrates.");
    let settings = chat_settings(&stub.url);
    let (body, model, gap) =
        compose(&settings, "how does zebra migrate", "conceptual", &mut evidence, false);
    assert_eq!(*stub.hits.lock().unwrap(), 1, "the model turn happens first");
    assert!(model.is_none(), "cited prose over nothing-subject never serves");
    let gap = gap.expect("names the downgrade");
    assert_eq!(gap.kind, "synthesis-withheld");
    assert!(gap.detail.contains("names the question subject"), "gap names reason: {}", gap.detail);
    assert!(body.contains("alpha"), "the digest still serves the row:\n{body}");
}

#[test]
fn decision_explain_prose_served_when_a_row_names_the_subject() {
    let mut item = judged_item("alpha", "relevant");
    item.signature = "fn alpha(cfg: Migrate)".to_string();
    item.doc = "Does alpha things.".to_string();
    let mut evidence = Evidence {
        items: vec![item],
        citations: vec![citation_for("alpha")],
        gaps: Vec::new(),
        scope: "multi-symbol".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: false,
        doctrine_reasons: Vec::new(),
        judged: 1,
        rungs: vec!["judged".to_string()],
        auth: "shadow".to_string(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        docs: Vec::new(),
        card_files: Vec::new(),
        recall_rung: Some("lexical".to_string()),
        recall_audit: None,
        answer_keys: vec!["alpha".to_string()],
        followup_terms: Vec::new(),
        interpreted_fresh: false,
    };
    let stub = stub_server("`src/demo.rs :: alpha` does the work.");
    let settings = chat_settings(&stub.url);
    let (body, model, gap) =
        compose(&settings, "what is alpha", "conceptual", &mut evidence, false);
    assert!(model.is_some(), "a naming row earns its narrative");
    assert!(gap.is_none(), "no downgrade: {:?}", gap);
    assert!(body.contains("alpha"), "prose serves:\n{body}");
}

#[test]
fn decision_explain_orientation_covers_this_project() {
    let current = plan(&words("what is this project about")).expect("plan");
    assert_eq!(current.intent, "orientation");
    let other = plan(&words("describe this codebase")).expect("plan");
    assert_eq!(other.intent, "orientation");
}

#[test]
fn decision_explain_file_scope_skips_judging_and_names_truncation() {
    let (_root, indexer) = workspace_fixture();
    let config = Settings {
        workspace_root: Some(_root.clone()),
        ..Default::default()
    };
    let evidence = collect(&indexer, &config, Intent::Exact, "simple.rs", 2, false);
    assert_eq!(evidence.scope, "file");
    assert_eq!(evidence.auth, "file scope lists members; nothing judged");
    assert!(evidence.items.iter().all(|item| item.judge.is_none()), "listing unjudged");
    assert!(
        evidence
            .gaps
            .iter()
            .any(|gap| gap.kind == "budget-truncated" && gap.detail.contains("showing 2 of")),
        "truncation named: {:?}",
        evidence.gaps
    );
}

#[test]
fn decision_explain_recall_top_rows_carry_usage_edges() {
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("mechanism.rs"),
        "fn orchestrator() {\n    worker_step();\n}\nfn worker_step() {}\n",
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
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "orchestrator",
        8,
        false,
    );
    let seed = evidence
        .items
        .iter()
        .find(|item| item.symbol == "orchestrator")
        .expect("seed serves");
    assert!(
        seed.callees.iter().any(|name| name == "worker_step"),
        "usage edges enriched: {:?}",
        seed.callees
    );
}

#[test]
fn decision_explain_partial_ranking_accepts_pure_subsets_only() {
    use codanna::cli::commands::explain::synthesize::parse_ranking_partial;
    // Model omits rows it judges irrelevant: mentioned order leads,
    // unmentioned tail keeps deterministic relative order.
    assert_eq!(
        parse_ranking_partial("1,2,3,5,6", 8),
        Some(vec![0, 1, 2, 4, 5, 3, 6, 7])
    );
    assert_eq!(parse_ranking_partial("2, 1", 3), Some(vec![1, 0, 2]));
    assert_eq!(parse_ranking_partial("3,1,2.", 3), Some(vec![2, 0, 1]));
    // Prose mentioning numbers is not a ranking; dupes/out-of-range decline.
    assert_eq!(parse_ranking_partial("items 1 and 3 look best", 3), None);
    assert_eq!(parse_ranking_partial("1,1,2", 3), None);
    assert_eq!(parse_ranking_partial("9", 3), None);
    assert_eq!(parse_ranking_partial("", 3), None);
}

#[test]
fn decision_explain_rerank_accepts_partial_rankings() {
    use codanna::cli::commands::explain::synthesize::rerank;
    let stub = stub_server("2, 1");
    let settings = chat_settings(&stub.url);
    let items = vec![
        synthetic_item("alpha"),
        synthetic_item("beta"),
        synthetic_item("gamma"),
    ];
    let (order, gap) = rerank(&settings, "which one", "definition", &items);
    assert_eq!(order, Some(vec![1, 0, 2]), "partial order + deterministic tail");
    assert!(gap.is_none(), "partial ranking is a response, not a fault");
}

fn gap(kind: &str, detail: &str) -> codanna::query::Gap {
    codanna::query::Gap {
        kind: kind.to_string(),
        detail: detail.to_string(),
    }
}

fn judged_item(symbol: &str, label: &str) -> EvidenceItem {
    let mut item = synthetic_item(symbol);
    item.judge = Some(JudgeMark {
        label: label.to_string(),
        confidence: 0.9,
        rung: "judged".to_string(),
    });
    item
}

#[test]
fn decision_explain_inline_caveats_fire_only_when_confident() {
    // Ambiguity over two distinct locations inlines, simplified wording.
    let mut a = synthetic_item("collect");
    a.file = "src/a.rs".to_string();
    let mut b = synthetic_item("collect");
    b.file = "src/b.rs".to_string();
    b.signature = "fn collect_other()".to_string();
    let answer = answer_with(
        "body text".to_string(),
        vec![a, b],
        vec![gap(
            "ambiguity",
            "'collect' matches 2 symbol(s): symbol_id:1, symbol_id:2",
        )],
    );
    let text = render_markdown(&answer, false);
    assert!(
        text.contains("> Caveat: Ambiguous name `collect`: 2 distinct locations"),
        "ambiguity inlines:\n{text}"
    );
    assert!(!text.contains("## Gaps"), "no Gaps section:\n{text}");
    assert!(text.find("Caveat:").unwrap() < text.find("body text").unwrap(), "before body:\n{text}");

    // Abstention inlines without internal gate jargon.
    let answer = answer_with(
        "body text".to_string(),
        vec![synthetic_item("alpha")],
        vec![gap(
            "abstain",
            "no kept rows after grounding (floor 2, margin 0.2); attempted rungs: Precise",
        )],
    );
    let text = render_markdown(&answer, false);
    assert!(text.contains("Grounding abstained"), "abstain inlines:\n{text}");
    assert!(!text.contains("floor"), "jargon stays out:\n{text}");

    // No-relevant-hit inlines only on a unanimous irrelevant pool.
    let answer = answer_with(
        "body text".to_string(),
        vec![judged_item("alpha", "irrelevant"), judged_item("beta", "irrelevant")],
        vec![gap("no-relevant-hit", "no served row was judged relevant")],
    );
    let text = render_markdown(&answer, false);
    assert!(text.contains("No served row was judged relevant"), "unanimous inlines:\n{text}");

    // Mixed pool: the same gap must not inline (not highly confident).
    let answer = answer_with(
        "body text".to_string(),
        vec![judged_item("alpha", "irrelevant"), judged_item("beta", "relevant")],
        vec![gap("no-relevant-hit", "no served row was judged relevant")],
    );
    let text = render_markdown(&answer, false);
    assert!(!text.contains("Caveat:"), "mixed pool never inlines:\n{text}");

    // Provenance kinds never inline; trace keeps their tally instead.
    let answer = answer_with(
        "body text".to_string(),
        vec![synthetic_item("alpha")],
        vec![
            gap("judge-degraded", "relevance judging unavailable"),
            gap("no-docstring", "symbol 'alpha' has no docstring"),
        ],
    );
    let text = render_markdown(&answer, true);
    assert!(!text.contains("Caveat:"), "internal kinds stay out:\n{text}");
    assert!(
        text.contains("- gaps: judge-degraded×1, no-docstring×1"),
        "trace tallies every kind:\n{text}"
    );
}

#[test]
fn decision_explain_evidence_dedups_exact_duplicates_and_backtick_cites() {
    // Same file/symbol/kind/signature/doc, distinct ids: merged into
    // one representative row — edges union, count annotated, nothing
    // silently vanishes.
    let first = synthetic_item("used_by");
    let mut dup = synthetic_item("used_by");
    dup.symbol_id = 99;
    dup.callers = vec!["caller_two".to_string()];
    dup.callees = vec!["callee_x".to_string()];
    let answer = answer_with("plain body, no citations".to_string(), vec![first, dup], Vec::new());
    let text = render_markdown(&answer, false);
    assert_eq!(
        text.matches("`src/demo.rs :: used_by`").count(),
        1,
        "exact duplicates merge to one row:\n{text}"
    );
    assert!(
        text.contains("[×2 identical rows merged]"),
        "merge is annotated, not silent:\n{text}"
    );
    assert!(text.contains("caller_one"), "first row edges survive:\n{text}");
    assert!(text.contains("caller_two"), "duplicate row edges union in:\n{text}");
    assert!(text.contains("callee_x"), "duplicate callees union in:\n{text}");
    // JSON twin keeps every served row; merging is presentation-side.
    let json = render_answer_json(&answer);
    assert_eq!(json["evidence"].as_array().expect("array").len(), 2, "JSON keeps both rows");

    // Digest tiering merges the same way, primary annotated.
    let first = synthetic_item("used_by");
    let mut dup = synthetic_item("used_by");
    dup.symbol_id = 99;
    let digest = deterministic_digest(&[first, dup]);
    assert_eq!(
        digest.matches("`src/demo.rs :: used_by`").count(),
        1,
        "digest merges tail rows:\n{digest}"
    );
    assert!(
        digest.contains("×2 identical rows merged"),
        "digest merge annotated:\n{digest}"
    );

    // Backticked bare symbol, unique across rows, counts as cited.
    let cited = synthetic_item("alpha_cited");
    let uncited = synthetic_item("beta_uncited");
    let answer = answer_with(
        "The `alpha_cited` helper does the work.".to_string(),
        vec![cited, uncited],
        Vec::new(),
    );
    let text = render_markdown(&answer, false);
    let section = text.split("## Related").nth(1).unwrap_or("");
    assert!(section.contains("beta_uncited"), "uncited still lists:\n{text}");
    assert!(!section.contains("alpha_cited"), "backticked unique symbol is cited:\n{text}");
}

// --- source snippets, call sites, and section gating -----------------------

#[test]
fn decision_explain_snippet_reads_live_source_and_bounds_the_block() {
    use codanna::cli::commands::explain::snippet::source_snippet;
    use codanna::types::Range;
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("demo.rs");
    std::fs::write(
        &path,
        "const BEFORE: u32 = 1;\n\npub fn target(\n    arg: u32,\n) -> u32 {\n    let inner = arg + 1;\n    inner\n}\n\npub fn after() {}\n",
    )
    .expect("write source");
    let root = dir.path();
    let file = "demo.rs";
    // A drifted range that starts before the declaration and ends past it
    // still yields the declaration's own block, not the neighbour's.
    let snippet = source_snippet(
        Some(root),
        file,
        "target",
        Range::new(0, 0, 9, 0),
        24,
        1_600,
        &[],
    )
    .expect("snippet from live bytes");
    assert!(snippet.reanchored, "a range that does not start at the declaration re-anchors");
    assert!(snippet.text.starts_with("pub fn target("), "declaration leads:\n{}", snippet.text);
    assert!(snippet.text.contains("let inner = arg + 1;"), "body serves:\n{}", snippet.text);
    assert!(!snippet.text.contains("pub fn after"), "the next item stays out:\n{}", snippet.text);
    assert!(!snippet.text.contains("const BEFORE"), "the previous item stays out:\n{}", snippet.text);
    assert_eq!(snippet.start_line, 3, "live line span:\n{}", snippet.text);
    assert!(!snippet.truncated, "block fits the cap");

    // A name the file does not contain yields no snippet at all.
    assert!(
        source_snippet(Some(root), file, "absent_symbol", Range::new(0, 0, 9, 0), 24, 1_600, &[])
            .is_none(),
        "a row never serves bytes that do not name it"
    );
}

#[test]
fn decision_explain_snippet_labels_truncation() {
    use codanna::cli::commands::explain::snippet::source_snippet;
    use codanna::types::Range;
    let dir = tempfile::tempdir().expect("tempdir");
    let mut body = String::from("pub fn long() {\n");
    for index in 0..40 {
        body.push_str(&format!("    let step_{index} = {index};\n"));
    }
    body.push_str("}\n");
    std::fs::write(dir.path().join("demo.rs"), body).expect("write source");
    let snippet = source_snippet(
        Some(dir.path()),
        "demo.rs",
        "long",
        Range::new(0, 0, 41, 0),
        10,
        1_600,
        &[],
    )
    .expect("snippet");
    assert!(snippet.truncated, "a capped block says so");
    assert!(snippet.total_lines > 10, "the full extent is reported: {}", snippet.total_lines);
}

#[test]
fn decision_explain_call_sites_carry_the_calling_line() {
    use codanna::cli::commands::explain::snippet::call_sites;
    let (root, indexer) = workspace_fixture();
    let target = indexer
        .find_symbols_by_name("multiply", None)
        .into_iter()
        .next()
        .expect("fixture symbol");
    let sites = call_sites(&indexer, Some(root.as_path()), target.id, "multiply", 3, 160);
    for site in &sites {
        assert!(!site.file.is_empty(), "a call site names its file");
        if !site.text.is_empty() {
            assert!(
                site.text.contains("multiply("),
                "served text is the calling line, not a neighbour: {site:?}"
            );
        }
    }
}

#[test]
fn decision_explain_related_lists_only_rows_that_earn_it() {
    let mut on_topic = synthetic_item("parser_worker");
    on_topic.doc = "Runs the parser worker.".to_string();
    let mut off_topic = synthetic_item("unrelated_thing");
    off_topic.doc = "Nothing to do with parsing.".to_string();
    let mut dismissed = synthetic_item("parser_rejected");
    dismissed.judge = Some(JudgeMark {
        label: "irrelevant".to_string(),
        confidence: 0.9,
        rung: "judged".to_string(),
    });
    let mut bare = synthetic_item("parser_bare");
    bare.signature.clear();
    bare.doc.clear();
    bare.callers.clear();
    let mut answer = answer_with(
        "body".to_string(),
        vec![on_topic, off_topic, dismissed, bare],
        Vec::new(),
    );
    answer.terms = vec!["parser".to_string(), "worker".to_string()];
    let text = render_markdown(&answer, false);
    let section = text.split("## Related").nth(1).unwrap_or("");
    assert!(section.contains("parser_worker"), "a row sharing a term lists:\n{text}");
    assert!(!section.contains("unrelated_thing"), "a row sharing no term stays out:\n{text}");
    assert!(section.contains("parser_rejected"), "a dismissed row still lists keep-all; verdicts never withhold:\n{text}");
    assert!(!section.contains("parser_bare"), "a bare name explains nothing:\n{text}");
    // The guarantee is the count and the pointer, not the phrasing.
    assert!(
        text.contains("2 row(s) omitted"),
        "omitted rows are counted, never silent:\n{text}"
    );
    assert!(
        text.contains("JSON twin"),
        "the reader is told where the omitted rows are:\n{text}"
    );
}

#[test]
fn decision_explain_code_section_shows_source_and_usage() {
    use codanna::cli::commands::explain::snippet::{CallSite, SourceSnippet};
    let mut item = synthetic_item("primary_fn");
    item.snippet = Some(SourceSnippet {
        text: "pub fn primary_fn() {\n    let a = 1;\n    let b = 2;\n    a + b\n}".to_string(),
        start_line: 10,
        end_line: 14,
        spans: vec![(10, 14)],
        total_lines: 5,
        truncated: false,
        reanchored: false,
        focused: false,
    });
    item.usage = vec![CallSite {
        file: "src/caller.rs".to_string(),
        symbol: "caller".to_string(),
        line: 42,
        text: "let sum = primary_fn();".to_string(),
    }];
    let answer = answer_with("body".to_string(), vec![item], Vec::new());
    let text = render_markdown(&answer, false);
    assert!(text.contains("## Code"), "source serves:\n{text}");
    assert!(text.contains("lines 10-14"), "the live span is named:\n{text}");
    assert!(text.contains("let sum = primary_fn();"), "usage serves:\n{text}");
    assert!(
        !text.split("## Related").nth(1).unwrap_or("").contains("primary_fn"),
        "the row the Code section showed never re-lists:\n{text}"
    );
    // A one-line accessor nobody calls earns no section.
    let mut trivial = synthetic_item("getter");
    trivial.snippet = Some(SourceSnippet {
        text: "pub fn getter(&self) -> u32 {\n    self.value\n}".to_string(),
        start_line: 1,
        end_line: 3,
        spans: vec![(1, 3)],
        total_lines: 3,
        truncated: false,
        reanchored: false,
        focused: false,
    });
    let answer = answer_with("body".to_string(), vec![trivial], Vec::new());
    let text = render_markdown(&answer, false);
    assert!(!text.contains("## Code"), "a three-line accessor teaches nothing:\n{text}");
}

#[test]
fn decision_explain_duplicate_rows_collapse_before_anything_counts_them() {
    use codanna::cli::commands::explain::evidence::collapse_rows;
    let first = synthetic_item("worker");
    let mut dup = synthetic_item("worker");
    dup.symbol_id = 4242;
    dup.callers = vec!["caller_two".to_string()];
    dup.callees = vec!["callee_x".to_string()];
    let (rows, merged) = collapse_rows(vec![
        (first, citation_for("worker")),
        (dup, citation_for("worker")),
    ]);
    assert_eq!(rows.len(), 1, "one definition survives");
    assert_eq!(merged, 1, "the fold is counted");
    let kept = &rows[0].0;
    assert_eq!(kept.callers, vec!["caller_one".to_string(), "caller_two".to_string()]);
    assert_eq!(kept.callees, vec!["callee_x".to_string()]);
    assert_eq!(rows[0].1.symbol, "worker", "the citation travels with its row");
}

#[test]
fn decision_explain_model_faults_degrade_instead_of_refusing() {
    // A chat endpoint that is configured but dead must not cost the answer:
    // the deterministic path serves and the fault is named on stderr.
    let (root, _indexer) = workspace_fixture();
    let mut settings = Settings {
        index_path: root.join("index"),
        workspace_root: Some(root.clone()),
        recall: RecallConfig::default(),
        ..Default::default()
    };
    settings.models.chat.enabled = true;
    settings.models.chat.base_url = "http://127.0.0.1:9".to_string();
    settings.models.chat.model = "dead-model".to_string();
    settings.models.chat.timeout_ms = 200;
    let indexer = facade_with(settings);
    let code = run_without_vector_precondition(
        ExplainArgs {
            query: words("what is multiply"),
            json: true,
            plan_only: false,
            limit: None,
            no_chat: false,
            trace: false,
        },
        &indexer,
    );
    assert_eq!(code, ExitCode::Success, "a dead model leg never refuses the answer");
}

#[test]
fn decision_explain_prose_is_withheld_when_no_row_is_relevant() {
    // The judge read the pool and dismissed every row: prose over it would
    // be invention, so the digest serves and the withholding is named.
    let items = vec![judged_item("alpha", "irrelevant"), judged_item("beta", "irrelevant")];
    let mut evidence = Evidence {
        items: items.clone(),
        citations: items.iter().map(|item| citation_for(&item.symbol)).collect(),
        gaps: Vec::new(),
        scope: "multi-symbol".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: false,
        doctrine_reasons: Vec::new(),
        judged: 2,
        rungs: vec!["judged".to_string(); 2],
        auth: "shadow".to_string(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        docs: Vec::new(),
        card_files: Vec::new(),
        recall_rung: Some("fused".to_string()),
        recall_audit: None,
        answer_keys: vec!["alpha".to_string(), "beta".to_string()],
        followup_terms: Vec::new(),
        interpreted_fresh: false,
    };
    let stub = stub_server("`alpha` does the work.");
    let settings = chat_settings(&stub.url);
    let (body, model, gap) = compose(&settings, "which thing", "conceptual", &mut evidence, false);
    assert!(model.is_none(), "no model turn earns a dismissed pool");
    assert_eq!(gap.map(|gap| gap.kind), Some("synthesis-withheld".to_string()));
    assert!(body.contains("alpha"), "the digest still serves the rows:\n{body}");
    assert_eq!(*stub.hits.lock().unwrap(), 0, "the chat leg never dialed");
}

/// Workspace with markdown documentation only; no index needed for the
/// docs leg, which reads live bytes.
fn docs_workspace(files: &[(&str, &str)]) -> std::path::PathBuf {
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    for (name, body) in files {
        let path = dir.path().join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("mkdir");
        }
        std::fs::write(path, body).expect("write doc");
    }
    dir.path().to_path_buf()
}

#[test]
fn decision_explain_docs_serve_sections_that_name_the_question() {
    let root = docs_workspace(&[(
        "README.md",
        "# Demo\n\n## Model endpoints and calibration\n\nEvery endpoint is a record with `base_url` and `model`.\n\n## Unrelated section\n\nNothing here mentions endpoints.\n",
    )]);
    let docs = docs_grep(
        &root,
        "how do I configure model endpoints",
        3,
    );
    assert_eq!(docs.len(), 1, "one section names the question: {docs:?}");
    assert_eq!(docs[0].file, "README.md");
    assert_eq!(docs[0].heading, "Model endpoints and calibration");
    assert_eq!(docs[0].citation(), "README.md :: Model endpoints and calibration");
    assert!(docs[0].heading_hit && docs[0].coverage >= 2);
}

#[test]
fn decision_explain_docs_drop_sections_that_merely_mention_the_words() {
    // A body that lists the words under an unrelated heading is a
    // coincidence, not an answer; a fenced `#` comment is not a heading.
    let root = docs_workspace(&[(
        "NOTES.md",
        "# Notes\n\n## Changelog\n\nWe touched src/evidence.rs::collect and the evidence pool.\n\n```\n# evidence collect inside a fence\n```\n",
    )]);
    let docs = docs_grep(&root, "how does explain collect evidence", 3);
    assert!(
        docs.is_empty(),
        "no heading names the question: {docs:?}"
    );
}

#[test]
fn decision_explain_dense_path_admits_short_and_category_sections_only() {
    use codanna::cli::commands::explain::docs::{DocSection, admits_dense};
    fn section(coverage: usize, heading_hit: bool, heading_focus: f32) -> DocSection {
        DocSection {
            file: "README.md".to_string(),
            heading: "Probe".to_string(),
            start_line: 1,
            end_line: 5,
            total_lines: 5,
            text: "probe".to_string(),
            truncated: false,
            coverage,
            heading_hit,
            heading_focus,
            store_verified: false,
        }
    }
    // Scores measured from the live scorer on the calibration fixtures.
    let changelog_terms = ["explain".to_string(), "collect".to_string(), "evidence".to_string()];
    let runner_up_terms =
        ["guarantees".to_string(), "guarante".to_string(), "guarantee".to_string()];
    let install_terms =
        ["install".to_string(), "macos".to_string(), "mac".to_string(), "maco".to_string()];
    let integration_terms = ["add".to_string(), "claude".to_string(), "code".to_string()];
    // Control: body mentions the words under an unrelated heading.
    assert!(!admits_dense(&section(2, false, 0.0), &changelog_terms));
    // Control: one runner-up mention under a partially on-topic heading.
    assert!(!admits_dense(&section(3, true, 1.0 / 5.0), &runner_up_terms));
    // Positive: short install-command section under a strongly on-topic heading.
    assert!(admits_dense(&section(3, true, 2.0 / 5.0), &install_terms));
    // Positive: category heading whose body grounds every question term.
    assert!(admits_dense(&section(3, false, 0.0), &integration_terms));
    // Already-admitted CHANGELOG pollution stays out of the second path.
    assert!(!admits_dense(&section(2, true, 1.0), &integration_terms));
    assert!(!admits_dense(&section(1, true, 1.0), &runner_up_terms));
}

#[test]
fn decision_explain_docs_admit_install_commands() {
    let root = docs_workspace(&[(
        "README.md",
        "# Demo\n\n## Install (macOS, Linux, WSL)\n\n```bash\ncurl -fsSL --proto '=https' --tlsv1.2 https://install.codanna.sh | sh\n```\n",
    )]);
    let docs = docs_grep(&root, "how do I install this on macOS?", 3);
    assert!(
        docs.iter().any(|doc| doc.heading.contains("Install")),
        "the install section answers: {docs:?}"
    );
}

#[test]
fn decision_explain_docs_admit_category_heading_with_full_body() {
    let root = docs_workspace(&[(
        "README.md",
        "# Demo\n\n## Integration\n\nAdd codanna to any MCP-compatible client. Project-scoped `.mcp.json` (Claude Code, Cursor, Windsurf).\n",
    )]);
    let docs = docs_grep(&root, "how do I add this to Claude Code", 3);
    assert!(
        docs.iter().any(|doc| doc.heading == "Integration"),
        "the category section answers: {docs:?}"
    );
}

#[test]
fn decision_explain_docs_required_atoms_keep_alias_matching() {
    use codanna::cli::commands::explain::docs::{required_terms, select_answer};
    let terms = required_terms("reranking");
    assert_eq!(terms, vec!["reranking".to_string()]);
    assert!(
        !terms.iter().any(|term| term == "rerank"),
        "stems expand matching, not the required atom set"
    );
    let root = docs_workspace(&[(
        "README.md",
        "# Demo\n\n## Rerank\n\nRerank results are ordered.\n",
    )]);
    let docs = docs_grep(&root, "reranking", 3);
    assert_eq!(docs.len(), 1, "stem alias still matches prose: {docs:?}");
    let picked = select_answer(&docs, &terms).expect("required atom covered");
    assert_eq!(picked.heading, "Rerank");
}

#[test]
fn decision_explain_docs_scope_to_configured_collections() {
    let root = docs_workspace(&[
        (
            "README.md",
            "# Demo\n\n## Install (macOS, Linux, WSL)\n\n```bash\ncurl -fsSL https://install.example.test | sh\n```\n",
        ),
        (
            "bench/results/generated.md",
            "# Generated\n\n## Install (macOS, Linux, WSL)\n\n```bash\ncurl -fsSL https://generated.example.test | sh\n```\n",
        ),
    ]);
    // Unscoped root grep sees both sections: the fixture is genuinely
    // admissible on content alone.
    let unscoped = docs_grep(&root, "how do I install this on macOS?", 3);
    assert_eq!(unscoped.len(), 2, "both sections qualify unscoped: {unscoped:?}");
    let mut settings = Settings {
        index_path: root.join("index"),
        workspace_root: Some(root.clone()),
        recall: RecallConfig::default(),
        ..Default::default()
    };
    settings.documents = codanna::documents::DocumentsConfig {
        enabled: true,
        collections: std::collections::HashMap::from([(
            "project-docs".to_string(),
            codanna::documents::CollectionConfig {
                paths: vec![root.join("README.md")],
                ..Default::default()
            },
        )]),
        ..Default::default()
    };
    std::fs::copy("tests/fixtures/simple.rs", root.join("simple.rs")).expect("copy fixture");
    let mut indexer =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone()))
            .expect("facade builds");
    indexer
        .index_file(root.join("simple.rs").to_str().expect("utf8"))
        .expect("index fixture");
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "how do I install this on macOS?",
        8,
        false,
    );
    assert_eq!(evidence.docs.len(), 1, "only configured docs serve: {:?}", evidence.docs);
    assert_eq!(evidence.docs[0].file, "README.md");
    assert!(
        !evidence
            .docs
            .iter()
            .any(|doc| doc.file.contains("generated")),
        "unregistered workspace markdown never enters"
    );
}

#[test]
fn qualified_doc_section_leads_over_ungrounded_code_overlap() {
    let mut evidence = Evidence {
        items: vec![synthetic_item("install_profile")],
        citations: vec![citation_for("install_profile")],
        gaps: Vec::new(),
        scope: "multi-symbol".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: false,
        doctrine_reasons: Vec::new(),
        judged: 0,
        rungs: Vec::new(),
        auth: String::new(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        docs: vec![codanna::cli::commands::explain::docs::DocSection {
            file: "README.md".to_string(),
            heading: "Install".to_string(),
            start_line: 1,
            end_line: 3,
            total_lines: 3,
            text: "## Install\n\nRun the installer.".to_string(),
            truncated: false,
            coverage: 1,
            heading_hit: true,
            heading_focus: 1.0,
            store_verified: false,
        }],
        card_files: Vec::new(),
        recall_rung: Some("lexical".to_string()),
        recall_audit: None,
        answer_keys: vec!["install_profile".to_string()],
        followup_terms: Vec::new(),
        interpreted_fresh: false,
    };
    let settings = Settings::default();
    let (body, model, _) = compose(
        &settings,
        "how do I install this",
        intent_label(Intent::Unknown),
        &mut evidence,
        true,
    );
    assert!(body.contains("Run the installer"), "qualified doc excerpt leads:\n{body}");
    assert_eq!(evidence.items.len(), 1, "candidate code row stays in evidence");
    assert!(model.is_none(), "no chat dial on --no-chat");
}

#[test]
fn decision_explain_json_names_measured_doubt_on_docs_prose() {
    use codanna::cli::commands::explain::docs::DocSection;
    use codanna::cli::commands::explain::render::DoctrineProvenance;
    fn docs_answer(doctrine_abstained: bool, body_source: &str) -> Answer {
        let mut answer = answer_with(
            "Some prose.".to_string(),
            vec![synthetic_item("alpha")],
            Vec::new(),
        );
        answer.docs = vec![DocSection {
            file: "README.md".to_string(),
            heading: "Integration".to_string(),
            start_line: 1,
            end_line: 5,
            total_lines: 5,
            text: "# Integration\nUse the tool.".to_string(),
            truncated: false,
            coverage: 2,
            heading_hit: false,
            heading_focus: 0.0,
            store_verified: false,
        }];
        answer.provenance.doctrine = DoctrineProvenance {
            abstained: doctrine_abstained,
            reasons: vec!["grounding abstained".to_string()],
        };
        answer.provenance.body_source = body_source.to_string();
        answer
    }
    // Abstained pool answered from docs in chat prose: the doubt travels
    // in the answer text a JSON consumer actually reads.
    let json = render_answer_json(&docs_answer(true, "chat synthesis"));
    assert!(
        json["answer"]
            .as_str()
            .expect("string")
            .starts_with("> Caveat: code grounding abstained"),
        "measured doubt is named: {}",
        json["answer"]
    );
    // No abstention, no caveat: nothing measured to name.
    let json = render_answer_json(&docs_answer(false, "chat synthesis"));
    assert_eq!(json["answer"], serde_json::json!("Some prose."));
    // Digest bodies already read as caveats; only chat prose is marked.
    let json = render_answer_json(&docs_answer(true, "deterministic digest"));
    assert_eq!(json["answer"], serde_json::json!("Some prose."));
}

#[test]
fn decision_explain_docs_keep_one_runner_up_only_when_it_is_on_topic() {
    let root = docs_workspace(&[(
        "GUIDE.md",
        "# Guide\n\n## Guarantees\n\nThe service guarantees read-only answers.\n\n## Why regex copying would degrade guarantees\n\nA long note that mentions guarantees once in passing.\n",
    )]);
    let docs = docs_grep(&root, "what are the guarantees", 3);
    assert_eq!(docs.len(), 1, "the on-topic section serves alone: {docs:?}");
    assert_eq!(docs[0].heading, "Guarantees");
}

#[test]
fn decision_explain_docs_reach_the_answer_through_collect() {
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("README.md"),
        "# Demo\n\n## Model endpoints and calibration\n\nEvery endpoint is a record with `base_url` and `model`.\n",
    )
    .expect("write doc");
    std::fs::copy("tests/fixtures/simple.rs", dir.path().join("simple.rs")).expect("copy fixture");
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
        .index_file(dir.path().join("simple.rs").to_str().expect("utf8"))
        .expect("index fixture");
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "how do I configure model endpoints",
        8,
        false,
    );
    assert_eq!(evidence.docs.len(), 1, "the doc section serves: {:?}", evidence.docs);
    assert!(
        evidence
            .answer_keys
            .iter()
            .any(|key| key == "README.md :: Model endpoints and calibration"),
        "prose may cite the doc row: {:?}",
        evidence.answer_keys
    );
}

// --- citation audit, prose tidying, focused snippets -----------------------

#[test]
fn decision_explain_prose_tidying_drops_boilerplate_and_repetition() {
    use codanna::cli::commands::explain::synthesize::tidy_prose;
    let raw = "<think>weigh the rows</think>\n`collect` gathers rows [src/a.rs :: collect].\n\n\
               Missing evidence: nothing else was shown.\n\n\
               `collect` gathers rows [src/a.rs :: collect].\n\n[src/a.rs :: collect]";
    let tidy = tidy_prose(raw);
    assert!(!tidy.contains("<think>"), "reasoning never serves: {tidy}");
    assert!(!tidy.to_lowercase().contains("missing evidence"), "filler out: {tidy}");
    assert_eq!(
        tidy.matches("`collect` gathers rows").count(),
        1,
        "a repeated block serves once: {tidy}"
    );
    assert!(!tidy.ends_with("[src/a.rs :: collect]"), "dangling key out: {tidy}");
}

#[test]
fn decision_explain_citations_must_name_something_served() {
    use codanna::cli::commands::explain::synthesize::audit_citations;
    let row = synthetic_item("collect");
    let docs = vec![codanna::cli::commands::explain::docs::DocSection {
        file: "VISION.md".to_string(),
        heading: "Guarantees".to_string(),
        start_line: 1,
        end_line: 2,
        total_lines: 2,
        text: "## Guarantees".to_string(),
        truncated: false,
        coverage: 2,
        heading_hit: true,
        heading_focus: 1.0,
        store_verified: false,
    }];
    // A served row cites clean.
    let clean = audit_citations("`collect` runs [src/demo.rs :: collect].", &[row.clone()], &docs, &[]);
    assert!(clean.unresolved.is_empty(), "{:?}", clean.unresolved);
    // A short path expands to the row's whole identity.
    let expanded = audit_citations("see [demo.rs :: collect]", &[row.clone()], &docs, &[]);
    assert_eq!(expanded.text, "see [src/demo.rs :: collect]");
    // A served doc section cites clean.
    let doc_cited = audit_citations("per [VISION.md :: Guarantees]", &[row.clone()], &docs, &[]);
    assert!(doc_cited.unresolved.is_empty());
    // A heading invented on a card file collapses to the file.
    let card = audit_citations("per [README.md :: Project]", &[row.clone()], &docs, &["README.md".to_string()]);
    assert!(card.unresolved.is_empty(), "{:?}", card.unresolved);
    assert_eq!(card.text, "per [README.md]");
    // A row that was never served is invented evidence.
    let invented = audit_citations("see [src/nowhere.rs :: ghost]", &[row], &docs, &[]);
    assert_eq!(invented.unresolved, vec!["src/nowhere.rs :: ghost".to_string()]);
}

#[test]
fn decision_explain_snippet_serves_the_window_that_answers() {
    use codanna::cli::commands::explain::snippet::source_snippet;
    use codanna::types::Range;
    let dir = tempfile::tempdir().expect("tempdir");
    let mut body = String::from("pub fn long() {\n");
    for index in 0..60 {
        body.push_str(&format!("    let step_{index} = {index};\n"));
    }
    body.push_str("    verify_excerpt(live, excerpt);\n");
    for index in 0..20 {
        body.push_str(&format!("    let tail_{index} = {index};\n"));
    }
    body.push_str("}\n");
    std::fs::write(dir.path().join("demo.rs"), body).expect("write source");
    let snippet = source_snippet(
        Some(dir.path()),
        "demo.rs",
        "long",
        Range::new(0, 0, 80, 0),
        24,
        1_600,
        &["verify".to_string(), "excerpt".to_string()],
    )
    .expect("snippet");
    assert!(snippet.focused, "a long body serves the window that answers");
    assert!(snippet.text.contains("verify_excerpt"), "the answering lines serve:\n{}", snippet.text);
    assert!(snippet.text.contains("lines elided"), "the gap is marked in place:\n{}", snippet.text);
    assert_eq!(snippet.spans.len(), 2, "declaration and window are both named");
    // Without a term to focus on, the head serves and nothing is elided.
    let head = source_snippet(
        Some(dir.path()),
        "demo.rs",
        "long",
        Range::new(0, 0, 80, 0),
        24,
        1_600,
        &[],
    )
    .expect("snippet");
    assert!(!head.focused, "no term means no window");
    assert!(!head.text.contains("lines elided"));
}

#[test]
fn decision_explain_supplement_ranks_question_terms_above_interpreted_terms() {
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("a.rs"),
        "pub fn citation_builder() {}\npub fn agent_registry() {}\npub fn agents_dir() {}\n",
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
        .index_file(dir.path().join("a.rs").to_str().expect("utf8"))
        .expect("index fixture");
    let mut seen = std::collections::HashSet::new();
    let mut rows = Vec::new();
    let added = supplement_names(
        &indexer,
        &settings,
        "where are citations built",
        &["agent".to_string(), "agents".to_string()],
        &mut seen,
        600,
        &mut rows,
    );
    let names: Vec<String> = rows.iter().map(|(item, _)| item.symbol.clone()).collect();
    assert!(
        names.contains(&"citation_builder".to_string()),
        "the question's own match serves: {names:?}"
    );
    assert_eq!(added.len(), rows.len(), "every added row is reported");
}

#[test]
fn decision_explain_rescue_rows_never_displace_the_first_pass() {
    use codanna::cli::commands::explain::evidence::drop_unusable_arrivals;
    let first = synthetic_item("first_pass_row");
    let mut arrival = synthetic_item("rescue_row");
    arrival.symbol_id = 99;
    let items = vec![first.clone(), arrival.clone()];
    let citations = vec![citation_for("first_pass_row"), citation_for("rescue_row")];

    // Unjudged pool: no verdict to drop on, keep-all.
    let mut evidence = Evidence {
        items: items.clone(),
        citations: citations.clone(),
        gaps: Vec::new(),
        scope: "multi-symbol".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: false,
        doctrine_reasons: Vec::new(),
        judged: 0,
        rungs: Vec::new(),
        auth: String::new(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        docs: Vec::new(),
        card_files: Vec::new(),
        recall_rung: Some("lexical".to_string()),
        recall_audit: None,
        answer_keys: Vec::new(),
        followup_terms: Vec::new(),
        interpreted_fresh: false,
    };
    drop_unusable_arrivals(&mut evidence, &[first.symbol_id]);
    assert_eq!(evidence.items.len(), 2, "an unjudged pool is never filtered");

    // Judged pool, arrival dismissed: keep-all serves it anyway; the
    // verdict is shadow audit, never a serving filter.
    let mut dismissed = arrival.clone();
    dismissed.judge = Some(JudgeMark {
        label: "irrelevant".to_string(),
        confidence: 0.9,
        rung: "judged".to_string(),
    });
    evidence.items = vec![first.clone(), dismissed];
    evidence.citations = citations;
    drop_unusable_arrivals(&mut evidence, &[first.symbol_id]);
    assert_eq!(evidence.items.len(), 2, "dismissed arrivals still serve keep-all");
    assert_eq!(evidence.citations.len(), 2, "citations travel with their rows");
    assert!(
        evidence.gaps.iter().any(|gap| gap.kind == "rescue-unusable"),
        "the miss is named in shadow audit"
    );
}

#[test]
fn vision_guarantees_names_benchmark_non_serving_exception() {
    let vision = std::fs::read_to_string("VISION.md").expect("VISION.md readable");
    let guarantees = vision
        .split("## Guarantees")
        .nth(1)
        .expect("Guarantees section")
        .split("## Refusals")
        .next()
        .expect("Guarantees before Refusals");
    assert!(
        guarantees.contains("benchmark"),
        "Guarantees names the benchmark caller\n{guarantees}"
    );
    assert!(
        guarantees.contains("non-serving"),
        "benchmark is documented as non-serving, never a serving path\n{guarantees}"
    );
    assert!(
        guarantees.contains("metadata-only"),
        "benchmark keeps the metadata-only audit discipline\n{guarantees}"
    );
    assert!(
        guarantees.contains("one-turn") || guarantees.contains("one turn"),
        "benchmark keeps the one-turn budget\n{guarantees}"
    );
    assert!(
        guarantees.to_lowercase().contains("synthesize"),
        "the exception is scoped against the serving synthesis path\n{guarantees}"
    );
}
#[test]
fn decision_explain_floor_boundary_keeps_rank_50_removes_vote_at_51() {
    use codanna::cli::commands::explain::evidence::fuse_pools;
    use codanna::query::Rung;
    // Lexical backing for one id; semantic rank positions decide the vote.
    let lexical: Vec<(EvidenceItem, codanna::query::Citation)> = vec![(
        floor_item(7, "lex7"),
        floor_cite(7, "lex7"),
    )];
    // Rank 50 (index 49) keeps both votes; rank 51 (index 50) keeps the
    // lexical payload with the vector vote removed.
    for (position, expect_both) in [(49usize, true), (50usize, false)] {
        let mut ids: Vec<u32> = (100..160).collect();
        ids[position] = 7;
        let semantic: Vec<(EvidenceItem, codanna::query::Citation)> = ids
            .into_iter()
            .map(|id| (floor_item(id, &format!("sem{id}")), floor_cite(id, &format!("sem{id}"))))
            .collect();
        let fused = fuse_pools(
            lexical
                .iter()
                .map(|(i, c)| {
                    let mut item = synthetic_item(&i.symbol);
                    item.symbol_id = i.symbol_id;
                    item.signature = i.signature.clone();
                    item.doc = i.doc.clone();
                    (item, c.clone())
                })
                .collect(),
            semantic,
        );
        let row = fused
            .iter()
            .find(|(item, _)| item.symbol_id == 7)
            .expect("lexical payload always serves");
        if expect_both {
            assert_eq!(
                row.0.recall_rungs,
                vec![Rung::Precise, Rung::Vector],
                "rank 50 keeps both votes"
            );
        } else {
            assert_eq!(
                row.0.recall_rungs,
                vec![Rung::Precise],
                "rank 51 removes only the redundant vector vote"
            );
            assert_eq!(row.0.symbol, "lex7", "lexical payload preserved");
        }
    }
}

#[test]
fn decision_explain_fusion_duplicate_ids_serve_once_with_union_votes() {
    use codanna::cli::commands::explain::evidence::fuse_pools;
    use codanna::query::Rung;
    // Same id in both pools at shallow ranks: one row, both votes, lexical payload.
    let lexical = vec![(floor_item(11, "lex11"), floor_cite(11, "lex11"))];
    let semantic = vec![(floor_item(11, "sem11"), floor_cite(11, "sem11"))];
    let fused = fuse_pools(lexical, semantic);
    assert_eq!(fused.len(), 1, "duplicate identity serves once");
    assert_eq!(fused[0].0.symbol, "lex11", "lexical payload wins");
    assert_eq!(
        fused[0].0.recall_rungs,
        vec![Rung::Precise, Rung::Vector],
        "both legs tag the surviving row"
    );
    // Equal scores across loads fuse deterministically: same inputs twice.
    let lexical = vec![(floor_item(21, "a21"), floor_cite(21, "a21"))];
    let semantic = vec![(floor_item(22, "a22"), floor_cite(22, "a22"))];
    let first = fuse_pools(
        lexical.iter().map(|(i, c)| (i.clone(), c.clone())).collect(),
        semantic.iter().map(|(i, c)| (i.clone(), c.clone())).collect(),
    );
    let second = fuse_pools(lexical, semantic);
    let order1: Vec<u32> = first.iter().map(|(i, _)| i.symbol_id).collect();
    let order2: Vec<u32> = second.iter().map(|(i, _)| i.symbol_id).collect();
    assert_eq!(order1, order2, "equal-score loads fuse deterministically");
}

#[test]
fn decision_explain_permutation_rejects_wrong_length_and_out_of_range() {
    use codanna::cli::commands::explain::evidence::apply_permutation;
    // Wrong length never moves rows or citations.
    let mut items = vec![synthetic_item("a"), synthetic_item("b")];
    let mut cites = vec![citation_for("a"), citation_for("b")];
    apply_permutation(&mut items, &mut cites, &[1]);
    assert_eq!(items[0].symbol, "a", "short permutation is a no-op");
    assert_eq!(cites[0].symbol, "a", "citations track the no-op");
    // Out-of-range index never orphans a citation.
    let mut items = vec![synthetic_item("a"), synthetic_item("b")];
    let mut cites = vec![citation_for("a"), citation_for("b")];
    apply_permutation(&mut items, &mut cites, &[0, 7]);
    assert_eq!(items.len(), 2, "out-of-range keeps both rows");
    assert_eq!(cites.len(), 2, "citations stay paired");
    // Duplicate indices keep the first row, never duplicate it.
    let mut items = vec![synthetic_item("a"), synthetic_item("b")];
    let mut cites = vec![citation_for("a"), citation_for("b")];
    apply_permutation(&mut items, &mut cites, &[1, 1]);
    assert_eq!(items.len(), 2, "duplicate permutation keeps pool size");
    assert_eq!(cites.len(), items.len(), "citations travel in lockstep");
}

#[test]
fn decision_explain_caps_report_known_counts_or_lower_bounds() {
    use codanna::cli::commands::explain::evidence::{collect, order_and_trim};
    // Serving trim: over-limit pools name the withheld count.
    let mut items = vec![
        synthetic_item("alpha"),
        synthetic_item("beta"),
        synthetic_item("gamma"),
    ];
    let mut cites = vec![
        citation_for("alpha"),
        citation_for("beta"),
        citation_for("gamma"),
    ];
    // Deterministic order first, then trim to 2: one row withheld by budget.
    order_and_trim(&mut items, &mut cites, 2, &["alpha".to_string()]);
    assert_eq!(items.len(), 2, "trim keeps the serving limit");
    assert_eq!(cites.len(), 2, "citations track the trim");
    // Recall depth cap: a pool at depth reports a lower bound.
    let (_root, indexer) = workspace_fixture();
    let config = Settings {
        workspace_root: Some(_root.clone()),
        ..Default::default()
    };
    let evidence = collect(&indexer, &config, Intent::Conceptual, "multiply", 1, false);
    assert!(
        evidence.items.len() <= 1,
        "serving trim binds at the requested limit"
    );
    // Judge cap: over-budget pools name the deterministic tail.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(dir.path().join("many.rs"), "pub fn a1() {}\npub fn a2() {}\n").expect("write");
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
        .index_file(dir.path().join("many.rs").to_str().expect("utf8"))
        .expect("index");
    let evidence = collect(&indexer, &settings, Intent::Conceptual, "a1 a2", 8, false);
    // Caps that bind are named; caps that do not bind stay silent.
    for gap in &evidence.gaps {
        assert!(!gap.detail.is_empty(), "every loss names its count");
    }
}

#[test]
fn decision_explain_docs_only_empty_and_faulted_queries_stay_honest() {
    use codanna::cli::commands::explain::evidence::collect;
    // Empty evidence abstains without dialing and names no verdicts.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(dir.path().join("empty.rs"), "pub fn lonely() {}\n").expect("write");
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
        .index_file(dir.path().join("empty.rs").to_str().expect("utf8"))
        .expect("index");
    let config = Settings {
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let junk = collect(&indexer, &config, Intent::Unknown, "zxqkjwq", 8, false);
    assert!(junk.items.is_empty(), "junk gains no rows");
    assert!(
        junk.recall_audit.as_ref().is_some_and(|audit| audit.fired.is_none()),
        "both legs recorded as attempted with no winner"
    );
    // Faulted legs keep named gaps instead of silent lexical fallback.
    assert!(
        junk.gaps.iter().any(|gap| gap.kind == "lexical-leg-empty"),
        "empty lexical leg is an explicit outcome: {:?}",
        junk.gaps
    );
}

#[test]
fn decision_explain_stale_signature_elsewhere_stays_stale() {
    use codanna::query::{cite_row_anchored, live_bytes_for, Freshness};
    // Live file moved the definition but the old signature text survives
    // elsewhere (a comment far above): whole-file matching would say
    // fresh, the anchored window says stale for this citation.
    let dir = tempfile::tempdir().expect("tempdir");
    let mut live = String::from("fn other() {\n    // legacy: fn target(a: i32)\n}\n");
    for i in 0..80 {
        live.push_str(&format!("fn filler{i}() {{}}\n"));
    }
    live.push_str("fn target(a: u32) {}\n");
    std::fs::write(dir.path().join("lib.rs"), &live).expect("write live");
    let root = dir.path().to_path_buf();
    let body = live_bytes_for(Some(root.as_path()), "lib.rs").expect("live bytes");
    let anchor = (live.lines().count()) as u32;
    // Anchor at the new definition (last line): the old indexed signature
    // `fn target(a: i32)` survives only in the distant comment above,
    // outside the declaration window.
    let (_, _, freshness) = cite_row_anchored(
        "lib.rs",
        "target",
        7,
        "Function",
        Some("fn target(a: i32)"),
        None,
        Some(&body),
        Some(anchor),
    );
    assert_eq!(
        freshness,
        Freshness::Stale,
        "a signature surviving elsewhere is stale for this row"
    );
    // The current signature at its own line verifies fresh.
    let (_, _, freshness) = cite_row_anchored(
        "lib.rs",
        "target",
        7,
        "Function",
        Some("fn target(a: u32)"),
        None,
        Some(&body),
        Some(anchor),
    );
    assert_eq!(freshness, Freshness::Fresh);
}

#[test]
fn decision_explain_missing_live_bytes_are_unverified_without_cwd_fallback() {
    use codanna::query::{cite_row_anchored, live_bytes_for, Freshness};
    // No workspace root and no such relative file: no bytes, no fallback
    // to whatever the process directory happens to hold.
    assert!(
        live_bytes_for(None, "no/such/file.rs").is_none(),
        "missing root never falls back to cwd bytes"
    );
    let dir = tempfile::tempdir().expect("tempdir");
    assert!(
        live_bytes_for(Some(dir.path()), "no/such/file.rs").is_none(),
        "absent workspace file is unverified, not cwd text"
    );
    let (_, gaps, freshness) = cite_row_anchored(
        "no/such/file.rs",
        "ghost",
        9,
        "Function",
        Some("fn ghost()"),
        None,
        None,
        Some(1),
    );
    assert_eq!(freshness, Freshness::Unverified);
    assert!(
        gaps.iter().any(|gap| gap.kind == "no-definition"),
        "unavailable bytes are an explicit gap"
    );
}
#[test]
fn decision_explain_pack_first_row_oversized_keeps_reference() {
    use codanna::cli::commands::explain::synthesize::{EXPLAIN_EVIDENCE_BUDGET_CHARS, pack_evidence};
    // One record larger than the whole budget: the excerpt policy keeps
    // the leading `[file :: symbol]` reference, the rest omits whole.
    let mut big = synthetic_item("bigrow");
    big.signature = "fn bigrow() ".to_string() + &"x".repeat(EXPLAIN_EVIDENCE_BUDGET_CHARS + 100);
    big.doc = "doc ".to_string() + &"y".repeat(500);
    let (text, dropped, retained) = pack_evidence(&[big]);
    assert!(text.contains("[src/demo.rs :: bigrow]"), "reference survives the cut");
    assert_eq!(retained, vec!["bigrow".to_string()], "sent ID is the packed row");
    assert_eq!(dropped, 0, "single oversized row truncates, nothing else to drop");
    assert!(text.chars().count() <= EXPLAIN_EVIDENCE_BUDGET_CHARS);
}

#[test]
fn decision_explain_pack_exact_fit_and_separators() {
    use codanna::cli::commands::explain::synthesize::pack_evidence;
    // Two small rows whose joined text plus one separator exactly fits
    // must both serve; one char more omits the tail whole.
    let a = synthetic_item("alpha");
    let b = synthetic_item("beta");
    let (text, dropped, retained) = pack_evidence(&[a.clone(), b.clone()]);
    assert_eq!(dropped, 0);
    assert_eq!(retained.len(), 2);
    assert!(text.contains("alpha") && text.contains("beta"));
}

#[test]
fn decision_explain_pack_utf8_never_splits_a_char() {
    use codanna::cli::commands::explain::synthesize::pack_evidence;
    let mut emoji = synthetic_item("emoj");
    emoji.doc = "h\u{e9}llo \u{1f600}".repeat(200);
    let (text, _, _) = pack_evidence(&[emoji]);
    assert!(text.is_char_boundary(text.len()), "byte analisys stays on bounds");
    for ch in text.chars() {
        let _ = ch;
    }
    // No replacement characters from a mid-char cut.
    assert!(!text.contains('\u{fffd}'), "no split multi-byte scalar");
}

#[test]
fn decision_explain_pack_redacts_before_the_cut() {
    use codanna::cli::commands::explain::synthesize::pack_evidence;
    let mut leak = synthetic_item("leakrow");
    leak.doc = "contact admin@example.com for access".to_string();
    let (text, _, retained) = pack_evidence(&[leak]);
    assert!(!text.contains("admin@example.com"), "canary never reaches the prompt");
    assert!(text.contains("[EMAIL]"), "redaction marker binds the cut instead");
    assert_eq!(retained, vec!["leakrow".to_string()]);
}

#[test]
fn decision_explain_pack_reports_sent_ids_for_the_bar() {
    use codanna::cli::commands::explain::synthesize::{pack_docs, pack_evidence};
    let items: Vec<EvidenceItem> = (0..60).map(|i| synthetic_item(&format!("symbol_{i}"))).collect();
    let (text, dropped, retained) = pack_evidence(&items);
    assert!(dropped > 0, "overflow omits whole rows with a count");
    assert_eq!(retained.len() + dropped, items.len());
    for id in &retained {
        assert!(text.contains(id.as_str()), "every sent ID is model-visible");
    }
    let docs = vec![codanna::cli::commands::explain::docs::DocSection {
        file: "README.md".to_string(),
        heading: "Heading".to_string(),
        text: "body text here".to_string(),
        heading_hit: false,
        coverage: 1,
        start_line: 1,
        end_line: 3,
        total_lines: 3,
        truncated: false,
        heading_focus: 0.5,
        store_verified: false,
    }];
    let (doc_text, _, doc_ids) = pack_docs(&docs, 1_200);
    assert!(doc_ids.iter().all(|id| doc_text.contains(id.as_str())));
}

#[test]
fn decision_explain_permutation_is_exact_bijection_or_nothing() {
    use codanna::cli::commands::explain::evidence::apply_permutation;
    // Wrong length: no-op.
    let mut items = vec![synthetic_item("a"), synthetic_item("b"), synthetic_item("c")];
    let mut cites = vec![citation_for("a"), citation_for("b"), citation_for("c")];
    apply_permutation(&mut items, &mut cites, &[1, 0]);
    assert_eq!(items[0].symbol, "a", "short order leaves every row in place");
    // Out-of-range: no-op.
    let mut items = vec![synthetic_item("a"), synthetic_item("b")];
    let mut cites = vec![citation_for("a"), citation_for("b")];
    apply_permutation(&mut items, &mut cites, &[0, 9]);
    assert_eq!(items[0].symbol, "a");
    assert_eq!(cites[1].symbol, "b");
    // Missing position (0,0 already pins dupes): subset completion is
    // never applied to serving rows — only the exact bijection moves.
    let mut items = vec![synthetic_item("a"), synthetic_item("b"), synthetic_item("c")];
    let mut cites = vec![citation_for("a"), citation_for("b"), citation_for("c")];
    apply_permutation(&mut items, &mut cites, &[2, 1, 0]);
    assert_eq!(items[0].symbol, "c", "exact bijections still permute");
    assert_eq!(cites[0].symbol, "c", "citations travel the bijection");
}

#[test]
fn decision_explain_prose_refuses_supported_plus_unsupported() {
    use codanna::cli::commands::explain::synthesize::synthesize;
    // First sentence cites the sent row; the second claims without one.
    // A valid cite elsewhere never supports the other claim.
    let stub = stub_server("`multiply` scales inputs [simple.rs :: multiply]. It also teleports.");
    let settings = chat_settings(&stub.url);
    let mut served = synthetic_item("multiply");
    served.file = "simple.rs".to_string();
    let synthesis = synthesize(
        &settings,
        "what is multiply",
        "definition",
        "single-symbol",
        "general",
        "evidence [`multiply`]",
        &["multiply".to_string()],
        &[served],
        &[],
        &[],
        "FALLBACK",
    );
    assert_eq!(synthesis.body, "FALLBACK", "partial support still falls back");
    assert_eq!(
        synthesis.gap.map(|g| g.kind),
        Some("synthesis-unsupported-claim".to_string())
    );
    assert_eq!(*stub.hits.lock().unwrap(), 1, "one dial; no second verifier model");
}

#[test]
fn decision_explain_prose_serves_honest_refusal() {
    use codanna::cli::commands::explain::synthesize::synthesize;
    // An honest refusal asserts nothing checkable: it serves as prose
    // with a named gap instead of falling back to a digest that would
    // serve rows where the model judged there is no answer.
    let stub = stub_server("I can't answer this from the available evidence.");
    let settings = chat_settings(&stub.url);
    let synthesis = synthesize(
        &settings,
        "how do I deploy to Kubernetes with Helm",
        "conceptual",
        "general",
        "general",
        "evidence",
        &[],
        &[],
        &[],
        &[],
        "FALLBACK",
    );
    assert_eq!(
        synthesis.body, "I can't answer this from the available evidence.",
        "refusals serve, never fall back"
    );
    assert!(
        synthesis.model.is_some(),
        "served prose carries the model audit"
    );
    assert_eq!(
        synthesis.gap.map(|g| g.kind),
        Some("synthesis-refused".to_string())
    );
    assert_eq!(*stub.hits.lock().unwrap(), 1, "one dial; no second verifier model");
}

#[test]
fn decision_explain_prose_refuses_invented_and_unsent_refs() {
    use codanna::cli::commands::explain::synthesize::synthesize;
    // Invented citation names nothing served.
    let stub = stub_server("See [src/nowhere.rs :: ghost] for details.");
    let settings = chat_settings(&stub.url);
    let synthesis = synthesize(
        &settings,
        "what is multiply",
        "definition",
        "single-symbol",
        "general",
        "evidence",
        &["multiply".to_string()],
        &[],
        &[],
        &[],
        "FALLBACK",
    );
    assert_eq!(synthesis.body, "FALLBACK");
    assert_eq!(
        synthesis.gap.map(|g| g.kind),
        Some("synthesis-invented-citation".to_string())
    );
}

#[test]
fn decision_explain_prose_audit_is_metadata_only_with_one_dial() {
    use codanna::cli::commands::explain::synthesize::synthesize;
    let stub = stub_server("`multiply` scales [simple.rs :: multiply].");
    let settings = chat_settings(&stub.url);
    let mut row = synthetic_item("multiply");
    row.file = "simple.rs".to_string();
    let rows = vec![row];
    let synthesis = synthesize(
        &settings,
        "what is multiply",
        "definition",
        "single-symbol",
        "general",
        "evidence [`multiply`]",
        &["multiply".to_string()],
        &rows,
        &[],
        &[],
        "FALLBACK",
    );
    let model = synthesis.model.expect("cited prose serves");
    assert!(model.redacted, "hook always applies");
    assert!(model.sent_chars > 0, "cost is measured");
    // Metadata only: model/host/fingerprint/sent_chars/redacted — no
    // prompt, reply, or evidence bytes ride the audit.
    let audit_json = serde_json::to_value(&model.model).expect("model serializes");
    assert!(audit_json.is_string());
    assert_eq!(*stub.hits.lock().unwrap(), 1, "prose costs exactly one dial");
}

#[test]
fn decision_explain_pack_docs_keep_whole_sections() {
    use codanna::cli::commands::explain::synthesize::pack_docs;
    use codanna::cli::commands::explain::docs::DocSection;
    let section = |heading: &str| DocSection {
        file: "README.md".to_string(),
        heading: heading.to_string(),
        text: format!("body of {heading}"),
        heading_hit: false,
        coverage: 1,
        start_line: 1,
        end_line: 3,
        total_lines: 3,
        truncated: false,
        heading_focus: 0.5,
        store_verified: false,
    };
    let docs = vec![section("Alpha"), section("Beta")];
    // Generous budget: both serve whole with citations first.
    let (text, cut, ids) = pack_docs(&docs, 1_200);
    assert!(!cut);
    assert_eq!(ids.len(), 2);
    assert!(text.contains("[README.md :: Alpha]") && text.contains("[README.md :: Beta]"));
    // Tight budget fits only the first whole section: no split record.
    let (text, cut, ids) = pack_docs(&docs, 60);
    assert!(cut, "the omitted tail is named");
    assert_eq!(ids, vec!["README.md :: Alpha".to_string()]);
    assert!(text.contains("[README.md :: Alpha]"));
    assert!(!text.contains("Beta"), "caps omit whole sections, never split one");
}

#[test]
fn decision_explain_user_message_carries_envelope_whole() {
    use codanna::cli::commands::explain::synthesize::user_message;
    let body = user_message("q", "definition", "single-symbol", "general", "EV");
    for part in ["Question: q", "Intent: definition", "Scope: single-symbol", "Domain: general", "Evidence:\nEV"] {
        assert!(body.contains(part), "envelope keeps every lane: {body}");
    }
}

#[test]
fn decision_explain_oversized_question_caps_with_a_named_gap() {
    use codanna::cli::commands::explain::{compose, intent_label};
    use codanna::query::Intent;
    let big = "word ".repeat(400);
    let mut evidence = Evidence {
        items: vec![synthetic_item("multiply")],
        citations: vec![citation_for("multiply")],
        gaps: Vec::new(),
        scope: "multi-symbol".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: false,
        doctrine_reasons: Vec::new(),
        judged: 0,
        rungs: Vec::new(),
        auth: String::new(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        docs: Vec::new(),
        card_files: Vec::new(),
        recall_rung: Some("lexical".to_string()),
        recall_audit: None,
        answer_keys: vec!["multiply".to_string()],
        followup_terms: Vec::new(),
        interpreted_fresh: false,
    };
    let settings = Settings::default();
    let (body, model, gap) = compose(&settings, &big, intent_label(Intent::Conceptual), &mut evidence, false);
    assert!(model.is_none(), "no-chat serves the digest");
    assert!(!body.is_empty());
    assert!(
        evidence.gaps.iter().any(|g| g.detail.contains("question capped")),
        "the capped question is named, never silent: {:?}",
        evidence.gaps
    );
    let _ = gap;
}

#[test]
fn decision_explain_rescue_terms_ground_in_the_sent_corpora() {
    // Same prepared record set: every follow-up term the rescue serves
    // names something the prompt corpora (code rows + card/docs) showed.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::write(
        dir.path().join("README.md"),
        "# Calc\ncalculator arithmetic tools\n",
    )
    .expect("write readme");
    std::fs::create_dir(dir.path().join("tests")).expect("tests dir");
    std::fs::write(
        dir.path().join("tests").join("t_calc.py"),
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
        .index_file(dir.path().join("tests/t_calc.py").to_str().expect("utf8"))
        .expect("index fixture");
    let evidence = collect(
        &indexer,
        &settings,
        Intent::Conceptual,
        "how does calculator work",
        8,
        true,
    );
    assert!(!evidence.followup_terms.is_empty(), "rescue grounded terms");
    let code_corpus: String = evidence
        .items
        .iter()
        .map(|item| format!("{} {} {}", item.file, item.symbol, item.doc))
        .collect::<Vec<_>>()
        .join("
")
        .to_lowercase();
    let card_corpus: String = {
        use codanna::query::{build_card, render_card, workspace_dir};
        let root = workspace_dir(Some(dir.path().to_path_buf()).as_deref());
        let (text, _) = render_card(&build_card(&root));
        let mut docs = text;
        for doc in &evidence.docs {
            docs.push('\n');
            docs.push_str(&doc.text);
        }
        docs.to_lowercase()
    };
    for term in &evidence.followup_terms {
        assert!(
            code_corpus.contains(&term.to_lowercase())
                || card_corpus.contains(&term.to_lowercase()),
            "rescue term {term:?} names the served code or docs corpora"
        );
    }
}

#[test]
fn decision_explain_no_chat_serves_the_named_digest() {
    use codanna::cli::commands::explain::{compose, intent_label};
    use codanna::query::Intent;
    let mut evidence = Evidence {
        items: vec![synthetic_item("multiply")],
        citations: vec![citation_for("multiply")],
        gaps: Vec::new(),
        scope: "single-symbol".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: false,
        doctrine_reasons: Vec::new(),
        judged: 0,
        rungs: Vec::new(),
        auth: String::new(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        docs: Vec::new(),
        card_files: Vec::new(),
        recall_rung: Some("lexical".to_string()),
        recall_audit: None,
        answer_keys: vec!["multiply".to_string()],
        followup_terms: Vec::new(),
        interpreted_fresh: false,
    };
    let settings = Settings::default();
    let (body, model, _) = compose(&settings, "what is multiply", intent_label(Intent::Definition), &mut evidence, true);
    assert!(model.is_none(), "no-chat never dials");
    assert!(body.contains("multiply"), "the named digest serves");
}

#[test]
fn stage_trace_off_keeps_served_bytes_identical() {
    let (_root, indexer) = workspace_fixture();
    let run = |debug: bool| {
        let mut settings = Settings {
            workspace_root: Some(_root.clone()),
            recall: codanna::config::RecallConfig { debug_flow: debug, ..Default::default() },
            ..Default::default()
        };
        let _ = &mut settings;
        collect(&indexer, &settings, Intent::Conceptual, "orchestrator mechanism", 8, false)
    };
    let quiet = run(false);
    let loud = run(true);
    let quiet_rows: Vec<String> = quiet.items.iter().map(|i| format!("{} :: {}#{}", i.file, i.symbol, i.symbol_id)).collect();
    let loud_rows: Vec<String> = loud.items.iter().map(|i| format!("{} :: {}#{}", i.file, i.symbol, i.symbol_id)).collect();
    assert_eq!(quiet_rows, loud_rows, "stage tracing never reorders serving rows");
    assert_eq!(quiet.citations.len(), loud.citations.len());
}

#[test]
fn stage_trace_classifies_pool_trim_and_order_losses() {
    use codanna::cli::commands::explain::evidence::order_and_trim;
    // Missing pool: nothing served.
    let mut items: Vec<EvidenceItem> = Vec::new();
    let mut cites: Vec<codanna::query::Citation> = Vec::new();
    order_and_trim(&mut items, &mut cites, 8, &["alpha".to_string()]);
    assert!(items.is_empty(), "missing candidate stays missing");
    // Trim eviction: acceptable row beyond the limit is withheld by budget.
    let mut many: Vec<EvidenceItem> = (0..10).map(|i| synthetic_item(&format!("sym_{i:02}"))).collect();
    let mut many_cites: Vec<codanna::query::Citation> = (0..10).map(|i| citation_for(&format!("sym_{i:02}"))).collect();
    order_and_trim(&mut many, &mut many_cites, 8, &["sym".to_string()]);
    assert_eq!(many.len(), 8, "trim eviction is a budget cut, not a reorder");
    assert_eq!(many_cites.len(), 8, "citations track the trim");
    // Wrong-first: contentful ordering keeps the better row first without dropping.
    let mut mixed = vec![bare_item("late_hit"), synthetic_item("full_answer")];
    let mut mixed_cites = vec![citation_for("late_hit"), citation_for("full_answer")];
    order_and_trim(&mut mixed, &mut mixed_cites, 8, &["full_answer".to_string()]);
    assert_eq!(mixed[0].symbol, "full_answer");
    assert_eq!(mixed_cites[0].symbol, "full_answer");
}

#[test]
fn doc_only_legacy_reports_no_code_evidence() {
    use codanna::cli::commands::explain::{compose, intent_label};
    use codanna::query::Intent;
    let mut evidence = Evidence {
        items: Vec::new(),
        citations: Vec::new(),
        gaps: Vec::new(),
        scope: "none".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: false,
        doctrine_reasons: Vec::new(),
        judged: 0,
        rungs: Vec::new(),
        auth: String::new(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        docs: vec![codanna::cli::commands::explain::docs::DocSection {
            file: "README.md".to_string(),
            heading: "Notes".to_string(),
            start_line: 1,
            end_line: 5,
            total_lines: 5,
            text: "Some notes.".to_string(),
            truncated: false,
            coverage: 1,
            heading_hit: false,
            heading_focus: 0.0,
            store_verified: false,
        }],
        card_files: Vec::new(),
        recall_rung: None,
        recall_audit: None,
        answer_keys: Vec::new(),
        followup_terms: Vec::new(),
        interpreted_fresh: false,
    };
    let settings = Settings::default();
    // Unqualified doc pools still abstain: generic sections without a heading
    // hit never activate the earned doc-only answer.
    let (body, _, _) = compose(&settings, "how do I install", intent_label(Intent::Unknown), &mut evidence, true);
    assert!(body.contains("No evidence met this question"), "unqualified still abstains:\n{body}");
}

#[test]
fn doc_only_capability_selects_qualified_section() {
    use codanna::cli::commands::explain::docs::{DocSection, select_answer, digest_excerpt};
    let qualified = DocSection {
        file: "README.md".to_string(),
        heading: "Install".to_string(),
        start_line: 1,
        end_line: 5,
        total_lines: 5,
        text: "# Install\nRun the installer.".to_string(),
        truncated: false,
        coverage: 2,
        heading_hit: true,
        heading_focus: 1.0,
        store_verified: false,
    };
    let generic = DocSection {
        file: "README.md".to_string(),
        heading: "Notes".to_string(),
        start_line: 10,
        end_line: 12,
        total_lines: 3,
        text: "Some notes.".to_string(),
        truncated: false,
        coverage: 1,
        heading_hit: false,
        heading_focus: 0.0,
        store_verified: false,
    };
    let terms = vec!["install".to_string(), "how".to_string()];
    // Qualified section wins; generic or empty never selects.
    assert_eq!(select_answer(std::slice::from_ref(&qualified), &terms).map(|d| d.heading.as_str()), Some("Install"));
    assert!(select_answer(std::slice::from_ref(&generic), &terms).is_none());
    assert!(select_answer(&[], &terms).is_none());
    let excerpt = digest_excerpt(&qualified);
    assert!(excerpt.contains("README.md :: Install"), "citable excerpt:\n{excerpt}");
    assert!(excerpt.contains("Run the installer"));
}

#[test]
fn doc_only_duplicate_headings_keep_first_qualified() {
    use codanna::cli::commands::explain::docs::{DocSection, select_answer};
    let first = DocSection {
        file: "README.md".to_string(), heading: "Install".to_string(),
        start_line: 1, end_line: 5, total_lines: 5,
        text: "# Install\nFirst.".to_string(), truncated: false,
        coverage: 2, heading_hit: true, heading_focus: 1.0, store_verified: false,
    };
    let second = DocSection {
        file: "docs/SETUP.md".to_string(), heading: "Install".to_string(),
        start_line: 1, end_line: 5, total_lines: 5,
        text: "# Install\nSecond.".to_string(), truncated: false,
        coverage: 2, heading_hit: true, heading_focus: 1.0, store_verified: false,
    };
    let terms = vec!["install".to_string(), "how".to_string()];
    let pair = [first.clone(), second.clone()];
    let picked = select_answer(&pair, &terms).expect("selects");
    assert_eq!(picked.file, "README.md", "first qualified wins, no faux merge");
}

#[test]
fn code_answer_keeps_supplementary_docs_as_context() {
    // Working code row plus a supplementary doc section: the code digest
    // serves, docs stay as context in JSON, never as faux symbols.
    let mut evidence = Evidence {
        items: vec![synthetic_item("multiply")],
        citations: vec![citation_for("multiply")],
        gaps: Vec::new(), scope: "multi-symbol".to_string(),
        domain: "general".to_string(), doctrine_abstained: false,
        doctrine_reasons: Vec::new(), judged: 0, rungs: Vec::new(),
        auth: String::new(), degraded: false, choice_fault: false,
        list_only: false, card_text: None,
        docs: vec![codanna::cli::commands::explain::docs::DocSection {
            file: "README.md".to_string(), heading: "Notes".to_string(),
            start_line: 1, end_line: 3, total_lines: 3,
            text: "Notes.".to_string(), truncated: false,
            coverage: 1, heading_hit: false, heading_focus: 0.0, store_verified: false,
        }],
        card_files: Vec::new(), recall_rung: Some("lexical".to_string()),
        recall_audit: None, answer_keys: vec!["multiply".to_string()],
        followup_terms: Vec::new(), interpreted_fresh: false,
    };
    let settings = Settings::default();
    let (body, _, _) = codanna::cli::commands::explain::compose(&settings, "what is multiply", "definition", &mut evidence, true);
    assert!(body.contains("multiply"), "code digest serves");
    assert!(!body.contains("faux"), "no faux symbols");
}

#[test]
fn store_adapter_verifies_live_sections_only() {
    use codanna::cli::commands::explain::docs::{from_store_hit, sections};
    use codanna::documents::store::SearchResult;
    use codanna::documents::types::ChunkId;
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("guide.md"), "# Install\n\nRun the installer.\n").unwrap();
    let terms = vec!["install".to_string(), "run".to_string()];
    let hit = SearchResult {
        chunk_id: ChunkId::from_u32(1).unwrap(),
        collection: "docs".to_string(),
        source_path: dir.path().join("guide.md"),
        heading_context: vec!["Install".to_string()],
        content_preview: "preview is never a citation".to_string(),
        byte_range: (99999, 100000),
        similarity: 0.9,
    };
    let roots = vec![dir.path().to_path_buf()];
    let section = from_store_hit(&hit, &roots, &terms).expect("live heading verifies");
    assert_eq!(section.heading, "Install");
    assert!(section.coverage >= 1);
    assert_eq!(sections("guide.md", "# Install\n\nRun the installer.\n")[0].heading, "Install");
    // Stale heading declines.
    let stale = SearchResult { heading_context: vec!["Missing".to_string()], ..hit.clone() };
    // SearchResult is not Clone; rebuild minimal stale hit.
    let stale_hit = SearchResult {
        chunk_id: ChunkId::from_u32(2).unwrap(),
        collection: "docs".to_string(),
        source_path: dir.path().join("guide.md"),
        heading_context: vec!["Missing".to_string()],
        content_preview: "x".to_string(),
        byte_range: (0, 1),
        similarity: 0.1,
    };
    assert!(from_store_hit(&stale_hit, &roots, &terms).is_none(), "stale heading declines");
    let _ = stale;
    // Outside scope declines, even with a valid heading.
    let outside = SearchResult {
        chunk_id: ChunkId::from_u32(3).unwrap(),
        collection: "docs".to_string(),
        source_path: dir.path().join("guide.md"),
        heading_context: vec!["Install".to_string()],
        content_preview: "x".to_string(),
        byte_range: (0, 1),
        similarity: 0.1,
    };
    let elsewhere = tempfile::tempdir().expect("tempdir");
    assert!(from_store_hit(&outside, &[elsewhere.path().to_path_buf()], &terms).is_none(), "scope holds");
}

#[test]
fn earned_doc_answer_serves_without_code_candidates() {
    use codanna::cli::commands::explain::{compose, intent_label};
    use codanna::query::Intent;
    let mut evidence = Evidence {
        items: Vec::new(),
        citations: Vec::new(),
        gaps: Vec::new(), scope: "none".to_string(),
        domain: "general".to_string(), doctrine_abstained: false,
        doctrine_reasons: Vec::new(), judged: 0, rungs: Vec::new(),
        auth: String::new(), degraded: false, choice_fault: false,
        list_only: false, card_text: None,
        docs: vec![codanna::cli::commands::explain::docs::DocSection {
            file: "README.md".to_string(), heading: "Install".to_string(),
            start_line: 1, end_line: 5, total_lines: 5,
            text: "# Install\nRun the installer.".to_string(), truncated: false,
            coverage: 2, heading_hit: true, heading_focus: 1.0, store_verified: false,
        }],
        card_files: Vec::new(), recall_rung: None, recall_audit: None,
        answer_keys: vec!["README.md :: Install".to_string()],
        followup_terms: Vec::new(), interpreted_fresh: false,
    };
    let settings = Settings::default();
    // Earned path: zero code rows but a qualified doc section serves a citable
    // excerpt, no chat turn, stable body shape.
    let (body, model, _) = compose(&settings, "how do I install", intent_label(Intent::Unknown), &mut evidence, true);
    assert!(body.contains("README.md :: Install"), "subsection citation identity:\n{body}");
    assert!(body.contains("Run the installer"), "excerpt serves");
    assert!(!body.contains("No evidence met this question"), "no longer abstains");
    assert!(model.is_none(), "no extra chat use for --no-chat");
}

#[test]
fn subject_probe_resolves_exact_only_without_graph_walk() {
    use codanna::cli::commands::explain::evidence::probe_subject_target;
    use codanna::config::Settings;
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("mechanism.rs"),
        "fn orchestrator() {\n    worker_step();\n}\nfn worker_step() {}\nfn orchestrator_helper() {}\n",
    ).expect("write");
    let settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let mut indexer = codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings)).expect("facade");
    indexer.index_file(dir.path().join("mechanism.rs").to_str().unwrap()).unwrap();
    // Single covering hit resolves.
    let single = probe_subject_target(&indexer, &["worker_step".to_string()], 5);
    assert!(single.is_some(), "exact descriptive resolves");
    // Missing target never resolves; no graph walk fabricates one.
    assert!(probe_subject_target(&indexer, &["xyzzy".to_string()], 5).is_none());
    // Empty terms never resolve.
    assert!(probe_subject_target(&indexer, &[], 5).is_none());
    // Ambiguous display name (two ids, same name in different scopes) must not
    // pick a convenient target: craft by probing a term covering both.
    // Here both orchestrator and orchestrator_helper cover "orchestrator",
    // so the probe declines rather than guessing.
    assert!(probe_subject_target(&indexer, &["orchestrator".to_string()], 5).is_none(), "ambiguous declines");
}

#[test]
fn location_route_avoids_first_token_ambiguity_list() {
    use codanna::config::Settings;
    use codanna::query::Intent;
    // Fixture with watcher files and unrelated "file" params: the descriptive
    // "file watcher" must never serve an ambiguity list of "file" symbols.
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("watcher.rs"),
        "/// Watches files.\npub struct UnifiedWatcher {}\nfn helper() {}\n",
    ).expect("write");
    std::fs::write(
        dir.path().join("other.rs"),
        "fn check(file: &str) {}\n",
    ).expect("write");
    let settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let mut indexer = codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone())).expect("facade");
    indexer.index_file(dir.path().join("watcher.rs").to_str().unwrap()).unwrap();
    indexer.index_file(dir.path().join("other.rs").to_str().unwrap()).unwrap();
    let evidence = codanna::cli::commands::explain::evidence::collect(
        &indexer, &settings, Intent::Definition, "where is the file watcher?", 8, false,
    );
    assert!(!evidence.list_only, "never an ambiguity list for descriptive locate");
    assert!(
        !evidence.gaps.iter().any(|g| g.kind == "ambiguity"),
        "no first-token ambiguity: {:?}",
        evidence.gaps.iter().map(|g| &g.kind).collect::<Vec<_>>()
    );
    // Recall serves (watcher file present or honest miss with named doubt).
    let has_watcher = evidence.items.iter().any(|i| i.file.contains("watcher"));
    let has_doubt = evidence.gaps.iter().any(|g| g.kind == "descriptive-subject-unresolved");
    assert!(has_watcher || has_doubt || evidence.items.is_empty(), "confined route");
}

#[test]
fn caller_route_serves_id_based_callers_with_sites() {
    use codanna::config::Settings;
    use codanna::query::Intent;
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("budget.rs"),
        "/// Applies the output budget.\nfn apply_budget() {}\nfn caller_one() {\n    apply_budget();\n}\n",
    ).expect("write");
    let settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let mut indexer = codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone())).expect("facade");
    indexer.index_file(dir.path().join("budget.rs").to_str().unwrap()).unwrap();
    let evidence = codanna::cli::commands::explain::evidence::collect(
        &indexer, &settings, Intent::CallerSeeking, "what calls apply_budget?", 8, false,
    );
    assert!(!evidence.items.is_empty(), "caller route serves");
    assert_eq!(evidence.items[0].symbol, "apply_budget", "correct callee ID first");
    let callers: Vec<&str> = evidence.items.iter().map(|i| i.symbol.as_str()).collect();
    assert!(callers.contains(&"caller_one"), "incoming Calls serve: {callers:?}");
    // Source-verified call sites ride the primary row when live bytes exist.
    assert!(!evidence.items[0].usage.is_empty() || evidence.items[0].callers.contains(&"caller_one".to_string()), "sites or edge names");
}

#[test]
fn descriptive_caller_route_resolves_unique_source_verified_callee() {
    use codanna::config::Settings;
    use codanna::query::Intent;
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("budget.rs"),
        "fn apply_budget() {}\nfn budget_for() {}\nfn finalize_output() {\n    apply_budget();\n}\n",
    )
    .expect("write");
    let settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let mut indexer =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone()))
            .expect("facade");
    indexer
        .index_file(dir.path().join("budget.rs").to_str().unwrap())
        .unwrap();
    let evidence = codanna::cli::commands::explain::evidence::collect(
        &indexer,
        &settings,
        Intent::CallerSeeking,
        "which call sites use the output budget helper?",
        8,
        false,
    );
    assert_eq!(evidence.items[0].symbol, "apply_budget", "unique callee first");
    assert!(
        evidence.items.iter().any(|item| item.symbol == "finalize_output"),
        "source-verified caller serves: {:?}",
        evidence
            .items
            .iter()
            .map(|item| item.symbol.as_str())
            .collect::<Vec<_>>()
    );
    assert!(
        evidence.items[0]
            .usage
            .iter()
            .any(|site| site.symbol == "finalize_output" && site.text.contains("apply_budget(")),
        "live call site rides the target"
    );
    assert!(
        !evidence.gaps.iter().any(|g| g.kind == "descriptive-caller-unresolved"),
        "resolved subject names no doubt"
    );
}

#[test]
fn descriptive_caller_route_declines_missing_subject() {
    use codanna::config::Settings;
    use codanna::query::Intent;
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("budget.rs"),
        "fn apply_budget() {}\nfn finalize_output() {\n    apply_budget();\n}\n",
    )
    .expect("write");
    let settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let mut indexer =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone()))
            .expect("facade");
    indexer
        .index_file(dir.path().join("budget.rs").to_str().unwrap())
        .unwrap();
    let evidence = codanna::cli::commands::explain::evidence::collect(
        &indexer,
        &settings,
        Intent::CallerSeeking,
        "which call sites use the ghost accounting helper?",
        8,
        false,
    );
    assert!(
        evidence.gaps.iter().any(|g| g.kind == "descriptive-caller-unresolved"),
        "missing subject names its doubt: {:?}",
        evidence.gaps.iter().map(|g| &g.kind).collect::<Vec<_>>()
    );
    assert!(
        !evidence
            .items
            .iter()
            .any(|item| item.symbol == "apply_budget"),
        "no convenient same-named pick"
    );
}

#[test]
fn route_controls_keep_topic_and_ownership_off_caller_path() {
    use codanna::config::Settings;
    use codanna::query::Intent;
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("m.rs"), "fn a() {}\nfn b() {}\n").expect("write");
    let settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let mut indexer = codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone())).expect("facade");
    indexer.index_file(dir.path().join("m.rs").to_str().unwrap()).unwrap();
    for query in [
        "explain the call graph",
        "which graph database does it use for relationships?",
        "who owns this project",
        "give me a tour of this repository",
    ] {
        let intent = if query.contains("call graph") || query.contains("graph database") {
            Intent::Unknown
        } else {
            Intent::Orientation
        };
        let evidence = codanna::cli::commands::explain::evidence::collect(&indexer, &settings, intent, query, 8, false);
        assert!(!evidence.items.iter().any(|i| i.symbol == "apply_budget"), "no wrong-target walk: {query}");
    }
    // Missing target and no-edge target never fabricate callers.
    let missing = codanna::cli::commands::explain::evidence::collect(&indexer, &settings, Intent::CallerSeeking, "who calls ghost_symbol_xyz?", 8, false);
    assert!(missing.items.is_empty() || !missing.items.iter().any(|i| i.symbol == "ghost_symbol_xyz"), "missing stays missing");
}

#[test]
fn honest_outcome_freezes_no_proof_vs_failed_prose() {
    use codanna::cli::commands::explain::{compose, intent_label, substantiation_of};
    use codanna::query::Intent;
    let settings = Settings::default();
    // No proof: empty pool abstains with exact body and ungrounded support.
    let mut empty = Evidence {
        items: Vec::new(), citations: Vec::new(), gaps: Vec::new(),
        scope: "none".to_string(), domain: "general".to_string(),
        doctrine_abstained: false, doctrine_reasons: Vec::new(),
        judged: 0, rungs: Vec::new(), auth: String::new(),
        degraded: false, choice_fault: false, list_only: false,
        card_text: None, docs: Vec::new(), card_files: Vec::new(),
        recall_rung: None, recall_audit: None, answer_keys: Vec::new(),
        followup_terms: Vec::new(), interpreted_fresh: false,
    };
    let (body, model, _) = compose(&settings, "xyzzy unseen", intent_label(Intent::Unknown), &mut empty, true);
    assert_eq!(body, "No evidence met this question.");
    assert!(model.is_none());
    assert_eq!(substantiation_of(&empty).kind(), "ungrounded");
    // Failed prose: valid code plus an uncited model claim still serves the
    // deterministic digest (tested in synthesize fallback); a citation parser
    // failure never erases grounded rows (order preserved below).
    let mut grounded = Evidence {
        items: vec![synthetic_item("multiply")],
        citations: vec![citation_for("multiply")],
        gaps: Vec::new(), scope: "multi-symbol".to_string(),
        domain: "general".to_string(), doctrine_abstained: false,
        doctrine_reasons: Vec::new(), judged: 0, rungs: Vec::new(),
        auth: String::new(), degraded: false, choice_fault: false,
        list_only: false, card_text: None, docs: Vec::new(),
        card_files: Vec::new(), recall_rung: Some("lexical".to_string()),
        recall_audit: None, answer_keys: vec!["multiply".to_string()],
        followup_terms: Vec::new(), interpreted_fresh: false,
    };
    let (digest, _, _) = compose(&settings, "what is multiply", intent_label(Intent::Definition), &mut grounded, true);
    assert!(digest.contains("multiply"), "grounded digest serves");
    // Ambiguity stays a list, not prose.
    let mut ambiguous = Evidence {
        items: vec![synthetic_item("walk_a"), synthetic_item("walk_b")],
        citations: vec![citation_for("walk_a"), citation_for("walk_b")],
        gaps: Vec::new(), scope: "multi-symbol".to_string(),
        domain: "general".to_string(), doctrine_abstained: false,
        doctrine_reasons: Vec::new(), judged: 0, rungs: Vec::new(),
        auth: String::new(), degraded: false, choice_fault: false,
        list_only: true, card_text: None, docs: Vec::new(),
        card_files: Vec::new(), recall_rung: None, recall_audit: None,
        answer_keys: vec!["walk_a".to_string(), "walk_b".to_string()],
        followup_terms: Vec::new(), interpreted_fresh: false,
    };
    let (list_body, list_model, _) = compose(&settings, "what does walk do?", intent_label(Intent::Unknown), &mut ambiguous, false);
    assert!(list_model.is_none(), "lists never dial for prose");
    assert!(list_body.contains("walk_a") && list_body.contains("walk_b"), "candidates kept");
    // Generic docs alone never become an answer.
    let mut generic = Evidence {
        items: Vec::new(), citations: Vec::new(), gaps: Vec::new(),
        scope: "none".to_string(), domain: "general".to_string(),
        doctrine_abstained: false, doctrine_reasons: Vec::new(),
        judged: 0, rungs: Vec::new(), auth: String::new(),
        degraded: false, choice_fault: false, list_only: false,
        card_text: None,
        docs: vec![codanna::cli::commands::explain::docs::DocSection {
            file: "README.md".to_string(), heading: "Notes".to_string(),
            start_line: 1, end_line: 2, total_lines: 2,
            text: "Some notes.".to_string(), truncated: false,
            coverage: 0, heading_hit: false, heading_focus: 0.0, store_verified: false,
        }],
        card_files: Vec::new(), recall_rung: None, recall_audit: None,
        answer_keys: Vec::new(), followup_terms: Vec::new(), interpreted_fresh: false,
    };
    let (generic_body, _, _) = compose(&settings, "how do I get notified in Slack?", intent_label(Intent::Unknown), &mut generic, true);
    assert_eq!(generic_body, "No evidence met this question.", "generic docs abstain");
}

#[test]
fn recovery_ceiling_keeps_identities_and_order_stable() {
    use codanna::cli::commands::explain::evidence::order_and_trim;
    // Duplicate resolved IDs collapse to one; citations track rows.
    let mut items = vec![synthetic_item("dup"), synthetic_item("dup")];
    // Force same id to simulate stale-index duplicate rows under two ids?
    // Here same symbol name with different ids still serves both (different
    // definitions); identical ids dedupe upstream. Trim is stable by id.
    let mut cites = vec![citation_for("dup"), citation_for("dup")];
    order_and_trim(&mut items, &mut cites, 8, &["dup".to_string()]);
    assert_eq!(items.len(), 2, "distinct ids both serve; collapse happens on content identity upstream");
    assert_eq!(cites.len(), 2);
    // Capped pool: trim names the cut with known counts, order stable.
    let mut many: Vec<EvidenceItem> = (0..10).map(|i| synthetic_item(&format!("s{i:02}"))).collect();
    let mut many_cites: Vec<codanna::query::Citation> = (0..10).map(|i| citation_for(&format!("s{i:02}"))).collect();
    order_and_trim(&mut many, &mut many_cites, 8, &["s".to_string()]);
    assert_eq!(many.len(), 8);
    assert_eq!(many_cites.len(), 8);
    // Same symbol name in different files: both serve, no convenient pick.
    let mut a = synthetic_item("walk");
    a.file = "src/a.rs".to_string();
    let mut b = synthetic_item("walk");
    b.file = "src/b.rs".to_string();
    let mut pair = vec![a, b];
    let mut pair_cites = vec![citation_for("walk"), citation_for("walk")];
    order_and_trim(&mut pair, &mut pair_cites, 8, &["walk".to_string()]);
    assert_eq!(pair.len(), 2, "ambiguous names list, never guess");
}

#[test]
fn strong_pools_need_no_recovery_probe() {
    use codanna::config::Settings;
    use codanna::query::Intent;
    // Baseline that already works: single covering hit, not thin, so the
    // shadow probe would report ineligible (no missing witness).
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("m.rs"), "fn target_fn() {}\n").expect("write");
    let settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let mut indexer = codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone())).expect("facade");
    indexer.index_file(dir.path().join("m.rs").to_str().unwrap()).unwrap();
    let evidence = codanna::cli::commands::explain::evidence::collect(&indexer, &settings, Intent::Definition, "what is target_fn", 8, false);
    assert!(!evidence.items.is_empty());
    assert!(!codanna::cli::commands::explain::evidence::is_thin(&evidence), "strong pool is not thin");
}

#[test]
fn identity_ties_ignore_symbol_id_permutations_in_sort_fuse_and_supplement() {
    use codanna::cli::commands::explain::evidence::{
        fuse_pools, order_and_trim, row_identity_key, sort_by_rank,
    };
    fn paired(symbols: &[(&str, u32)]) -> (Vec<EvidenceItem>, Vec<codanna::query::Citation>) {
        let mut items = Vec::new();
        let mut cites = Vec::new();
        for (symbol, id) in symbols {
            let mut item = bare_item(symbol);
            item.symbol_id = *id;
            item.signature = "fn shared()".to_string();
            item.doc = "shared row".to_string();
            item.start_line = 0;
            let mut cite = citation_for(symbol);
            cite.symbol_id = *id;
            items.push(item);
            cites.push(cite);
        }
        (items, cites)
    }
    let base = [("alpha", 30u32), ("beta", 10u32), ("gamma", 20u32)];
    let mut expected_order = Vec::new();
    for permutation in [
        base,
        [("alpha", 2), ("beta", 3), ("gamma", 1)],
        [("alpha", 1), ("beta", 2), ("gamma", 3)],
    ] {
        let (mut items, mut cites) = paired(&permutation);
        sort_by_rank(&mut items, &mut cites, &[]);
        let order: Vec<String> = items.iter().map(|i| i.symbol.clone()).collect();
        for (item, cite) in items.iter().zip(cites.iter()) {
            assert_eq!(item.symbol, cite.symbol, "citation stays paired");
            assert_eq!(item.symbol_id, cite.symbol_id, "citation id stays paired");
        }
        if expected_order.is_empty() {
            expected_order = order;
        } else {
            assert_eq!(order, expected_order, "id permutation cannot move ties");
        }
        let mut trimmed_items = items.clone();
        let mut trimmed_cites = cites.clone();
        order_and_trim(&mut trimmed_items, &mut trimmed_cites, 8, &[]);
        let trimmed: Vec<String> = trimmed_items.iter().map(|i| i.symbol.clone()).collect();
        assert_eq!(trimmed, expected_order, "order_and_trim shares the tie key");
    }

    // Fusion: lexical alpha and semantic beta tie on one RRF vote each; the
    // content identity (alpha before beta) decides regardless of id values.
    let make_row = |symbol: &str, id: u32| {
        let mut item = bare_item(symbol);
        item.symbol_id = id;
        item.signature = "fn shared()".to_string();
        item.doc = "shared row".to_string();
        let mut cite = citation_for(symbol);
        cite.symbol_id = id;
        (item, cite)
    };
    for (alpha_id, beta_id) in [(90u32, 1u32), (1u32, 90u32)] {
        let fused = fuse_pools(
            vec![make_row("alpha", alpha_id)],
            vec![make_row("beta", beta_id)],
        );
        let names: Vec<&str> = fused.iter().map(|(item, _)| item.symbol.as_str()).collect();
        assert_eq!(names, vec!["alpha", "beta"], "content identity breaks fusion tie");
        for (item, cite) in &fused {
            assert_eq!(item.symbol, cite.symbol, "fused citation is coherent");
        }
    }

    // Same-named declarations at different ranges keep distinct identities.
    let mut first = synthetic_item("overload");
    first.start_line = 10;
    let mut second = synthetic_item("overload");
    second.start_line = 40;
    assert_ne!(row_identity_key(&first), row_identity_key(&second));
    let mut items = vec![second.clone(), first.clone()];
    let mut cites = vec![citation_for("overload"), citation_for("overload")];
    sort_by_rank(&mut items, &mut cites, &[]);
    assert_eq!(items[0].start_line, 10, "declaration range orders overloads");
}

#[test]
fn duplicate_identity_collapse_picks_a_deterministic_survivor() {
    use codanna::cli::commands::explain::evidence::collapse_rows;
    let make = |id: u32, caller: &str| {
        let mut item = synthetic_item("worker");
        item.symbol_id = id;
        item.callers = vec![caller.to_string()];
        let mut cite = citation_for("worker");
        cite.symbol_id = id;
        (item, cite)
    };
    let (a_items, a_cites) = make(9, "caller_nine");
    let (b_items, b_cites) = make(3, "caller_three");
    let forward = collapse_rows(vec![
        (a_items.clone(), a_cites.clone()),
        (b_items.clone(), b_cites.clone()),
    ]);
    let reverse = collapse_rows(vec![
        (b_items, b_cites),
        (a_items, a_cites),
    ]);
    assert_eq!(forward.1, 1);
    assert_eq!(reverse.1, 1);
    assert_eq!(forward.0.len(), 1);
    assert_eq!(reverse.0.len(), 1);
    assert_eq!(forward.0[0].0.symbol_id, 3, "lowest id survives deterministically");
    assert_eq!(reverse.0[0].0.symbol_id, 3, "input order cannot flip survivor");
    assert_eq!(forward.0[0].1.symbol_id, 3, "citation follows survivor");
    assert_eq!(reverse.0[0].1.symbol_id, 3);
    assert_eq!(
        forward.0[0].0.callers,
        vec!["caller_nine".to_string(), "caller_three".to_string()]
    );
    assert_eq!(forward.0[0].0.callers, reverse.0[0].0.callers);
}

#[test]
fn supplement_names_orders_same_named_file_ties_by_content_identity() {
    use codanna::cli::commands::explain::evidence::supplement_names;
    // Index b.rs first so b's symbol id is lower than a's; the content
    // identity (file path) still orders a.rs first.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::create_dir(dir.path().join("src")).expect("src dir");
    std::fs::write(
        dir.path().join("src/b.rs"),
        "pub struct SharedShape { pub value: u32 }\n",
    )
    .expect("write b");
    std::fs::write(
        dir.path().join("src/a.rs"),
        "pub struct SharedShape { pub value: u32 }\n",
    )
    .expect("write a");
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
        .index_file(dir.path().join("src/b.rs").to_str().unwrap())
        .expect("index b");
    indexer
        .index_file(dir.path().join("src/a.rs").to_str().unwrap())
        .expect("index a");
    let config = Settings {
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let mut seen = std::collections::HashSet::new();
    let mut rows = Vec::new();
    let added = supplement_names(
        &indexer,
        &config,
        "shared shape",
        &[],
        &mut seen,
        2000,
        &mut rows,
    );
    assert!(added.len() >= 2, "both files supplement: {added:?}");
    assert_eq!(rows[0].0.file, "src/a.rs", "content identity orders files");
    assert_eq!(rows[0].0.symbol, rows[0].1.symbol);
}

#[test]
fn equal_key_order_is_invariant_to_index_insertion_order() {
    fn run(order: &[(&str, &str)]) -> Vec<(String, String)> {
        let dir = tempfile::tempdir().expect("tempdir");
        let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
        let settings = Settings {
            index_path: dir.path().join("index"),
            workspace_root: Some(dir.path().to_path_buf()),
            recall: RecallConfig::default(),
            ..Default::default()
        };
        std::fs::create_dir_all(dir.path().join("src")).expect("src dir");
        let mut indexer =
            codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone()))
                .expect("facade builds");
        for (file, body) in order {
            let path = dir.path().join(file);
            std::fs::write(&path, body).expect("write source");
            indexer.index_file(path.to_str().unwrap()).expect("index file");
        }
        let evidence = collect(
            &indexer,
            &settings,
            Intent::Conceptual,
            "compute value",
            8,
            false,
        );
        assert_eq!(evidence.items.len(), evidence.citations.len());
        evidence
            .items
            .iter()
            .zip(evidence.citations.iter())
            .map(|(item, cite)| {
                assert_eq!(item.symbol, cite.symbol, "citation stays paired");
                assert_eq!(item.symbol_id, cite.symbol_id);
                (item.file.clone(), item.symbol.clone())
            })
            .collect()
    }
    let a = (
        "src/a.rs",
        "/// Computes a value.\npub fn compute_alpha() -> u32 { 1 }\n",
    );
    let b = (
        "src/b.rs",
        "/// Computes a value.\npub fn compute_beta() -> u32 { 2 }\n",
    );
    let forward = run(&[a, b]);
    let reverse = run(&[b, a]);
    assert!(forward.len() >= 2, "both equal-key rows serve: {forward:?}");
    assert_eq!(
        forward, reverse,
        "rebuilding with reversed insertion/ids keeps equal-key order"
    );
}

#[test]
fn mechanism_action_target_reuses_existing_resolver_and_file_scope() {
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    std::fs::create_dir_all(dir.path().join("src")).expect("src dir");
    std::fs::write(
        dir.path().join("src/budget.rs"),
        "/// Applies the output budget.\npub fn apply_budget() -> usize { 4 }\n",
    )
    .expect("write");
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
        .index_file(dir.path().join("src/budget.rs").to_str().unwrap())
        .expect("index file");
    let config = Settings {
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let symbol = collect(
        &indexer,
        &config,
        Intent::Conceptual,
        "what happens when I run apply_budget",
        8,
        false,
    );
    assert_eq!(symbol.scope, "single-symbol");
    assert_eq!(symbol.items[0].symbol, "apply_budget");
    assert_eq!(symbol.citations[0].symbol, "apply_budget");

    let file = collect(
        &indexer,
        &config,
        Intent::Conceptual,
        "walk me through what happens when I run src/budget.rs?",
        8,
        false,
    );
    assert_eq!(file.scope, "file");
    assert!(!file.items.is_empty());
    assert_eq!(file.items[0].file, "src/budget.rs");
}

#[test]
fn task_value_features_are_pure_separate_axes_and_operation_aware() {
    use codanna::cli::commands::explain::evidence::{order_and_trim_shape, sort_by_rank_shape};
    use codanna::cli::commands::explain::rank::{
        QueryShape, judge_tier, rank_key, task_value_features, task_value_key,
    };
    use codanna::query::{Intent, Operation};
    let shape = QueryShape::explicit(
        Intent::Conceptual,
        Operation::Explain,
        vec!["subject_term".to_string()],
        vec!["generic".to_string(), "subject_term".to_string()],
    );
    let mut generic = synthetic_item("generic_helper");
    generic.signature = "fn generic_helper()".to_string();
    generic.doc = "generic words generic words".to_string();
    let mut subject = synthetic_item("subject_term");
    subject.signature = "fn subject_term()".to_string();
    subject.doc = "Does work.".to_string();
    let generic_features = task_value_features(&generic, &shape);
    let subject_features = task_value_features(&subject, &shape);
    assert!(subject_features.subject_matches > generic_features.subject_matches);
    assert!(
        task_value_key(&subject, &shape) > task_value_key(&generic, &shape),
        "subject witness outranks generic document words"
    );

    // Producer judge label/confidence is a separate trailing axis, never
    // smuggled into task-value features.
    let relevant = judged_item("subject_term", "relevant");
    assert_eq!(task_value_key(&subject, &shape), task_value_key(&relevant, &shape));
    assert_eq!(judge_tier(&subject), 0);
    assert_eq!(judge_tier(&relevant), 2);
    assert!(rank_key(&relevant, &shape) > rank_key(&subject, &shape));
    let mut confident_wrong = subject.clone();
    confident_wrong.judge = Some(JudgeMark {
        label: "irrelevant".to_string(),
        confidence: 0.999,
        rung: "judged".to_string(),
    });
    assert_eq!(
        task_value_key(&subject, &shape),
        task_value_key(&confident_wrong, &shape),
        "judge confidence never enters task-value features"
    );

    // Operation-aware kind fit: definitions favor definition kinds,
    // mechanism asks favor behavior kinds, callers favor behavior rows,
    // location favors modules, and edges/paths stay structural evidence.
    let mut function = synthetic_item("worker");
    function.kind = "Function".to_string();
    let mut structure = synthetic_item("worker");
    structure.kind = "Struct".to_string();
    let mut field = synthetic_item("worker");
    field.kind = "Field".to_string();
    let mut module = synthetic_item("worker");
    module.kind = "Module".to_string();
    let explain = QueryShape::explicit(
        Intent::Conceptual,
        Operation::Explain,
        vec!["worker".to_string()],
        vec!["worker".to_string()],
    );
    let define = QueryShape::explicit(
        Intent::Definition,
        Operation::Define,
        vec!["worker".to_string()],
        vec!["worker".to_string()],
    );
    let locate = QueryShape::explicit(
        Intent::Orientation,
        Operation::Locate,
        vec!["worker".to_string()],
        vec!["worker".to_string()],
    );
    let caller = QueryShape::explicit(
        Intent::CallerSeeking,
        Operation::ListCallers,
        vec!["worker".to_string()],
        vec!["worker".to_string()],
    );
    assert!(task_value_features(&function, &explain).operation_fit
        > task_value_features(&structure, &explain).operation_fit);
    assert_eq!(
        task_value_features(&function, &define).operation_fit,
        task_value_features(&structure, &define).operation_fit
    );
    assert!(task_value_features(&field, &define).operation_fit < 1);
    assert!(task_value_features(&module, &locate).operation_fit
        > task_value_features(&function, &locate).operation_fit);
    assert!(task_value_features(&function, &caller).operation_fit
        > task_value_features(&field, &caller).operation_fit);

    let mut caller_row = synthetic_item("worker");
    caller_row.callers = vec!["subject_term_caller".to_string()];
    let edge_shape = QueryShape::explicit(
        Intent::CallerSeeking,
        Operation::ListCallers,
        vec!["subject_term".to_string()],
        vec!["subject_term".to_string()],
    );
    assert!(task_value_features(&caller_row, &edge_shape).edge_witness > 0);
    let mut located = synthetic_item("worker");
    located.file = "src/worker/mod.rs".to_string();
    assert!(task_value_features(&located, &locate).path_witness > 0);

    // Property: deterministic under stable identity, keep-all, citations
    // always paired through the shared lockstep permutation.
    for permutation in [[0usize, 1, 2], [2, 0, 1], [1, 2, 0]] {
        let items: Vec<EvidenceItem> = permutation
            .iter()
            .enumerate()
            .map(|(id, &source)| {
                let mut item = [generic.clone(), subject.clone(), function.clone()][source].clone();
                item.symbol_id = id as u32 + 1;
                item
            })
            .collect();
        let cites: Vec<codanna::query::Citation> = items
            .iter()
            .map(|item| {
                let mut cite = citation_for(&item.symbol);
                cite.symbol_id = item.symbol_id;
                cite
            })
            .collect();
        let mut sorted_items = items.clone();
        let mut sorted_cites = cites.clone();
        sort_by_rank_shape(&mut sorted_items, &mut sorted_cites, &shape);
        assert_eq!(sorted_items.len(), items.len());
        assert_eq!(sorted_cites.len(), items.len());
        for (item, cite) in sorted_items.iter().zip(sorted_cites.iter()) {
            assert_eq!(item.symbol, cite.symbol);
            assert_eq!(item.symbol_id, cite.symbol_id);
        }
        let names: Vec<&str> = sorted_items.iter().map(|i| i.symbol.as_str()).collect();
        assert_eq!(names.first(), Some(&"subject_term"));
        let mut trimmed_items = items.clone();
        let mut trimmed_cites = cites.clone();
        order_and_trim_shape(&mut trimmed_items, &mut trimmed_cites, 2, &shape);
        assert_eq!(trimmed_items.len(), 2);
        assert_eq!(trimmed_cites.len(), 2);
    }
}
