//! Hybrid search channel, filter, post-score, and default-off compatibility tests.

use codanna::config::Settings;
use codanna::parsing::registry::LanguageId;
use codanna::query::search::{
    HybridSearchConfig, SearchCandidate, SearchChannel, SearchFilters, SearchRequest,
    parse_search_filters, score_search_candidates,
};
use codanna::storage::DocumentIndex;
use codanna::{FileId, Range, Symbol, SymbolId, SymbolKind, Visibility};
use tempfile::TempDir;

fn symbol(
    id: u32,
    name: &str,
    kind: SymbolKind,
    _file: &str,
    module: &str,
    signature: &str,
    doc: &str,
) -> Symbol {
    Symbol::new(
        SymbolId::new(id).unwrap(),
        name,
        kind,
        FileId::new(1).unwrap(),
        Range::new(id, 0, id + 2, 0),
    )
    .with_signature(signature)
    .with_doc(doc)
    .with_module_path(module)
    .with_visibility(Visibility::Public)
    .with_language_id(LanguageId::new("rust"))
}

fn fixture_index() -> (TempDir, DocumentIndex) {
    let dir = TempDir::new().expect("tempdir");
    let index = DocumentIndex::new(dir.path(), &Settings::default()).expect("index opens");
    index.start_batch().expect("batch starts");
    let entries = [
        symbol(
            1,
            "HTTPServer",
            SymbolKind::Struct,
            "src/server/http_parser.rs",
            "crate::net::http",
            "pub struct HTTPServer",
            "handles HTTP requests",
        ),
        symbol(
            2,
            "parse_json",
            SymbolKind::Function,
            "src/parser.rs",
            "crate::json",
            "fn parse_json(&str) -> Value",
            "Parses JSON payload",
        ),
        symbol(
            3,
            "json_writer",
            SymbolKind::Function,
            "src/json/writer.rs",
            "crate::json",
            "fn json_writer(Value)",
            "Writes JSON output",
        ),
        symbol(
            4,
            "Observer",
            SymbolKind::Struct,
            "src/gui/observer.rs",
            "crate::gui",
            "pub struct Observer",
            "watches UI events",
        ),
        symbol(
            5,
            "InboundHandler",
            SymbolKind::Function,
            "src/net/inbound.rs",
            "crate::net",
            "fn inbound_handler()",
            "handles incoming packets",
        ),
        symbol(
            6,
            "test_parser",
            SymbolKind::Function,
            "tests/parser_test.rs",
            "crate::tests",
            "fn test_parser()",
            "test parser behavior",
        ),
        symbol(
            7,
            "RustParser",
            SymbolKind::Struct,
            "src/parsing/rust/parser.rs",
            "crate::parsing",
            "pub struct RustParser",
            "Rust parser implementation",
        ),
        symbol(
            8,
            "配置",
            SymbolKind::Function,
            "src/config/loader.rs",
            "crate::config",
            "fn load()",
            "配置文件加载 configuration loader",
        ),
        symbol(
            9,
            "ClientManager",
            SymbolKind::Struct,
            "src/client/manager.rs",
            "crate::client",
            "pub struct ClientManager",
            "manages clients",
        ),
    ];
    let files = [
        "src/server/http_parser.rs",
        "src/parser.rs",
        "src/json/writer.rs",
        "src/gui/observer.rs",
        "src/net/inbound.rs",
        "tests/parser_test.rs",
        "src/parsing/rust/parser.rs",
        "src/config/loader.rs",
        "src/client/manager.rs",
    ];
    for (entry, file) in entries.iter().zip(files) {
        index.add_document(entry, file).expect("add document");
    }
    index.commit_batch().expect("commit batch");
    (dir, index)
}

fn candidate_names(results: &[codanna::storage::SearchResult]) -> Vec<&str> {
    results.iter().map(|hit| hit.name.as_str()).collect()
}

#[test]
fn parse_search_filters_handles_quotes_aliases_and_unknown_fields() {
    let (text, filters) = parse_search_filters(
        r#"kind:function lang:rust path:"src/my dir" name:Auth foo:bar kind:nope authenticate"#,
    );
    assert_eq!(filters.kinds, vec!["Function".to_string()]);
    assert_eq!(filters.languages, vec!["rust".to_string()]);
    assert_eq!(filters.paths, vec!["src/my dir".to_string()]);
    assert_eq!(filters.names, vec!["Auth".to_string()]);
    assert_eq!(text, "foo:bar kind:nope authenticate");

    let (text, filters) = parse_search_filters("language:PYTHON path:src/query");
    assert_eq!(filters.languages, vec!["python".to_string()]);
    assert_eq!(filters.paths, vec!["src/query".to_string()]);
    assert!(text.is_empty());

    let request = SearchRequest::parse("kind:function parse JSON", 5);
    assert_eq!(request.filters.kinds, vec!["Function".to_string()]);
    assert_eq!(request.text, "parse JSON");
    assert!(request.terms.iter().any(|term| term == "parse"));
    assert!(SearchRequest::parse("   ", 5).is_empty());
}

#[test]
fn channels_acquire_expected_symbols_and_reject_substring_false_positives() {
    let (_dir, index) = fixture_index();
    let config = HybridSearchConfig::default();

    let exact = SearchRequest::parse("HTTPServer", 10);
    let exact_hits = index
        .search_hybrid_candidates(&exact, &config)
        .expect("hybrid exact");
    let exact_top = exact_hits.first().expect("exact hit");
    assert_eq!(exact_top.name, "HTTPServer");
    assert!(exact_top.channels.contains(&SearchChannel::Exact));

    let prefix = SearchRequest::parse("HTTP", 10);
    let prefix_hits = index
        .search_hybrid_candidates(&prefix, &config)
        .expect("hybrid prefix");
    let prefix_top = prefix_hits.first().expect("prefix hit");
    assert_eq!(prefix_top.name, "HTTPServer");
    assert!(prefix_top.channels.contains(&SearchChannel::Prefix));

    let segments = SearchRequest::parse("server", 10);
    let segment_hits = index
        .search_hybrid_candidates(&segments, &config)
        .expect("hybrid segments");
    assert!(
        segment_hits.iter().any(|hit| {
            hit.name == "HTTPServer" && hit.channels.contains(&SearchChannel::Segment)
        })
    );
    assert!(
        !candidate_names(&index.search_hybrid(&segments, &config).unwrap()).contains(&"Observer")
    );

    let compound = SearchRequest::parse("parse_json", 10);
    let compound_hits = index
        .search_hybrid_candidates(&compound, &config)
        .expect("hybrid compound");
    assert!(compound_hits.iter().any(|hit| {
        hit.name == "parse_json" && hit.channels.contains(&SearchChannel::Compound)
    }));

    let fts_request = SearchRequest::parse("incoming packets", 10);
    let fts_hits = index
        .search_hybrid_candidates(&fts_request, &config)
        .expect("hybrid FTS");
    assert!(
        fts_hits.iter().any(|hit| {
            hit.name == "InboundHandler" && hit.channels.contains(&SearchChannel::Fts)
        })
    );

    let infix = SearchRequest::parse("serv", 10);
    let infix_hits = index
        .search_hybrid_candidates(&infix, &config)
        .expect("hybrid infix");
    assert!(
        infix_hits.iter().any(|hit| {
            hit.name == "HTTPServer" && hit.channels.contains(&SearchChannel::Infix)
        })
    );
    assert!(!candidate_names(&index.search_hybrid(&infix, &config).unwrap()).contains(&"Observer"));

    // Negative substring controls: whole-segment semantics reject these.
    let bound = SearchRequest::parse("bound", 10);
    let bound_hits = index
        .search_hybrid_candidates(&bound, &config)
        .expect("hybrid bound");
    assert!(
        bound_hits.is_empty(),
        "bound must not acquire InboundHandler"
    );
    let cli = SearchRequest::parse("cli", 10);
    let cli_hits = index
        .search_hybrid_candidates(&cli, &config)
        .expect("hybrid cli");
    assert!(cli_hits.is_empty(), "cli must not acquire ClientManager");
    let blast = SearchRequest::parse("ast", 10);
    assert!(
        index
            .search_hybrid(&blast, &config)
            .expect("hybrid ast")
            .is_empty()
    );

    // CJK query reaches its symbol through exact/segment fields.
    let cjk = SearchRequest::parse("配置", 10);
    assert!(candidate_names(&index.search_hybrid(&cjk, &config).unwrap()).contains(&"配置"));
}

#[test]
fn filters_narrow_and_keep_identity_determinism() {
    let (_dir, index) = fixture_index();
    let config = HybridSearchConfig::default();

    let struct_only = SearchRequest::parse("kind:struct HTTP", 10);
    let hits = index.search_hybrid(&struct_only, &config).unwrap();
    assert!(!hits.is_empty());
    assert!(hits.iter().all(|hit| hit.kind == SymbolKind::Struct));

    let lang_only = SearchRequest::parse("lang:python HTTP", 10);
    assert!(index.search_hybrid(&lang_only, &config).unwrap().is_empty());

    let path_only = SearchRequest::parse(r#"path:"src/server" HTTP"#, 10);
    let hits = index.search_hybrid(&path_only, &config).unwrap();
    assert!(hits.iter().any(|hit| hit.name == "HTTPServer"));
    assert!(hits.iter().all(|hit| hit.file_path.contains("src/server")));

    let name_only = SearchRequest::parse("name:Parser parser", 10);
    let hits = index.search_hybrid(&name_only, &config).unwrap();
    assert!(hits.iter().any(|hit| hit.name == "RustParser"));
    assert!(
        hits.iter()
            .all(|hit| hit.name.to_lowercase().contains("parser"))
    );

    let request = SearchRequest::parse("json", 10);
    let a = index.search_hybrid(&request, &config).unwrap();
    let b = index.search_hybrid(&request, &config).unwrap();
    let order_a: Vec<u32> = a.iter().map(|hit| hit.symbol_id.value()).collect();
    let order_b: Vec<u32> = b.iter().map(|hit| hit.symbol_id.value()).collect();
    assert_eq!(order_a, order_b, "ordering is deterministic");
    assert_eq!(
        order_a
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        order_a.len(),
        "identities stay unique after channel merge"
    );
    assert!(
        index
            .search_hybrid(&SearchRequest::parse("   ", 10), &config)
            .unwrap()
            .is_empty()
    );
    assert!(
        index
            .search_hybrid(&SearchRequest::parse("interface{}", 10), &config)
            .unwrap()
            .len()
            <= 10
    );
}

#[test]
fn post_scoring_demotes_tests_and_honors_project_name_downweight() {
    let (_dir, index) = fixture_index();
    let config = HybridSearchConfig {
        project_name_tokens: vec!["acme".to_string()],
        ..Default::default()
    };
    let parser = SearchRequest::parse("parser", 10);
    let hits = index.search_hybrid(&parser, &config).unwrap();
    let rust_parser = hits.iter().position(|hit| hit.name == "RustParser");
    let test_parser = hits.iter().position(|hit| hit.name == "test_parser");
    assert!(rust_parser.is_some() && test_parser.is_some());
    assert!(
        rust_parser < test_parser,
        "production parser outranks test parser: {:?}",
        candidate_names(&hits)
    );

    let test_query = SearchRequest::parse("test parser", 10);
    let test_hits = index.search_hybrid(&test_query, &config).unwrap();
    assert!(candidate_names(&test_hits).contains(&"test_parser"));

    let mut candidates = vec![
        SearchCandidate {
            symbol_id: 1,
            name: "acme_helper".to_string(),
            kind: "Function".to_string(),
            file_path: "src/acme/helper.rs".to_string(),
            module_path: "acme::helper".to_string(),
            signature: String::new(),
            doc: String::new(),
            is_test: Some(false),
            visibility: 0,
            score: 10.0,
            channels: vec![],
        },
        SearchCandidate {
            symbol_id: 2,
            name: "gateway".to_string(),
            kind: "Function".to_string(),
            file_path: "src/gateway.rs".to_string(),
            module_path: "gateway".to_string(),
            signature: String::new(),
            doc: String::new(),
            is_test: Some(false),
            visibility: 0,
            score: 10.0,
            channels: vec![],
        },
    ];
    score_search_candidates(
        &SearchRequest::parse("acme gateway", 10),
        &mut candidates,
        &config,
    );
    assert_eq!(candidates[0].symbol_id, 2, "project name is downweighted");
    assert!(candidates[0].score >= candidates[1].score);
    let _ = SearchFilters::default();
}

#[test]
fn hybrid_is_read_only_and_default_flag_keeps_legacy_search_path() {
    let dir = TempDir::new().unwrap();
    let settings = Settings::default();
    assert!(
        !settings.recall.hybrid_search,
        "hybrid search flag defaults off"
    );
    let index_path = dir.path().join("tantivy");
    let index = DocumentIndex::new(&index_path, &settings).unwrap();
    index.start_batch().unwrap();
    let entry = symbol(
        1,
        "parse_json",
        SymbolKind::Function,
        "src/parser.rs",
        "crate::json",
        "fn parse_json()",
        "parses json",
    );
    index.add_document(&entry, "src/parser.rs").unwrap();
    index.commit_batch().unwrap();
    let before = std::fs::read_dir(dir.path()).unwrap().count();
    let legacy = index.search("json", 5, None, None, None).unwrap();
    let fixed = index
        .search_hybrid(
            &SearchRequest::parse("json", 5),
            &HybridSearchConfig::default(),
        )
        .unwrap();
    let after = std::fs::read_dir(dir.path()).unwrap().count();
    assert_eq!(before, after, "hybrid query opens no new index files");
    assert!(!legacy.is_empty());
    assert!(fixed.iter().any(|hit| hit.name == "parse_json"));
    let facade_settings = Settings {
        index_path: dir.path().join("facade-index"),
        ..Default::default()
    };
    let facade =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(facade_settings)).unwrap();
    let a = facade
        .search("parse_json", 5, None, None, None)
        .expect("legacy search");
    let b = facade
        .document_index()
        .search("parse_json", 5, None, None, None)
        .expect("raw search");
    let a_order: Vec<u32> = a.iter().map(|hit| hit.symbol_id.value()).collect();
    let b_order: Vec<u32> = b.iter().map(|hit| hit.symbol_id.value()).collect();
    assert_eq!(a_order, b_order, "default search path is unchanged");
}

#[test]
fn supplement_name_scan_and_segment_paths_agree() {
    use codanna::config::{RecallConfig, Settings};
    use codanna::explain::evidence::supplement_names;
    use codanna::indexing::facade::IndexFacade;
    use std::collections::HashSet;
    use std::sync::Arc;

    let run = |flag: bool| -> (Vec<u32>, usize) {
        let root = TempDir::new().unwrap();
        std::fs::create_dir_all(root.path().join("src")).unwrap();
        std::fs::write(
            root.path().join("src/sample.rs"),
            "pub fn parse_json_alpha() {}\npub fn parse_json_beta() {}\n",
        )
        .unwrap();
        let settings = Settings {
            index_path: root.path().join("index"),
            workspace_root: Some(root.path().to_path_buf()),
            recall: RecallConfig {
                name_segment_lookup: flag,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut facade = IndexFacade::new(Arc::new(settings.clone())).unwrap();
        facade
            .index_file(root.path().join("src/sample.rs").to_str().unwrap())
            .expect("index file");
        let mut seen = HashSet::new();
        let mut rows = Vec::new();
        let ids = supplement_names(
            &facade,
            &settings,
            "parse json",
            &[],
            &mut seen,
            2000,
            &mut rows,
        );
        (ids, rows.len())
    };
    let (scan_ids, scan_rows) = run(false);
    let (segment_ids, segment_rows) = run(true);
    assert_eq!(scan_rows, segment_rows);
    let a: HashSet<_> = scan_ids.into_iter().collect();
    let b: HashSet<_> = segment_ids.into_iter().collect();
    assert_eq!(a, b, "flag-gated segment path matches scan candidates");
    assert!(!a.is_empty());
}

#[test]
fn stored_test_attribution_gate_changes_post_score_only() {
    use codanna::query::search::test_attribution;
    assert_eq!(
        test_attribution("src/lib.rs", "test_parse", Some(false)),
        codanna::query::TestAttribution::Production,
        "stored production flag wins over name heuristic"
    );
    let request = SearchRequest::parse("parse config", 8);
    let make = |score: f32| SearchCandidate {
        symbol_id: 1,
        name: "test_parse_config".to_string(),
        kind: "Function".to_string(),
        file_path: "src/lib.rs".to_string(),
        module_path: "src".to_string(),
        signature: "fn test_parse_config()".to_string(),
        doc: "parse config".to_string(),
        is_test: Some(false),
        visibility: 0,
        score,
        channels: vec![SearchChannel::Fts],
    };
    let mut off = vec![make(10.0)];
    let config_off = HybridSearchConfig::default();
    score_search_candidates(&request, &mut off, &config_off);
    let mut on = vec![make(10.0)];
    let config_on = HybridSearchConfig {
        is_test_attribution: true,
        ..Default::default()
    };
    score_search_candidates(&request, &mut on, &config_on);
    assert!(
        on[0].score > off[0].score,
        "gated stored production attribution avoids the name penalty"
    );
    assert_eq!(off.len(), on.len(), "post-scoring never drops candidates");
}

#[test]
fn hybrid_supplement_preserves_legacy_prefix_and_gate_rows() {
    use codanna::config::RecallConfig;
    use codanna::indexing::facade::IndexFacade;
    use std::collections::HashSet;
    use std::sync::Arc;

    let run = |hybrid: bool, query: &str, limit: usize| {
        let root = TempDir::new().unwrap();
        std::fs::create_dir_all(root.path().join("src")).unwrap();
        std::fs::write(
            root.path().join("src/lib.rs"),
            "/// configuration settings configuration settings loaded from disk settings.\npub fn zeta_loader() {}\n/// configuration.\npub fn settings_reader() {}\n/// settings.\npub fn config_alpha() {}\n/// plain helper.\npub fn parse_json() {}\n/// json json json parsing.\npub fn other_beta() {}\n/// watches files for changes.\npub fn file_watcher() {}\n",
        )
        .unwrap();
        let settings = Settings {
            index_path: root.path().join("index"),
            workspace_root: Some(root.path().to_path_buf()),
            recall: RecallConfig {
                hybrid_search: hybrid,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut facade = IndexFacade::new(Arc::new(settings)).unwrap();
        facade
            .index_file(root.path().join("src/lib.rs").to_str().unwrap())
            .expect("index file");
        let hits = facade
            .search(query, limit, None, None, None)
            .expect("search");
        let gated = facade
            .search_gated(query, limit, None, None, None)
            .expect("gated search");
        (
            hits.iter().map(|h| h.symbol_id.value()).collect::<Vec<_>>(),
            gated.doctrine_abstained,
        )
    };

    for query in [
        "configuration settings",
        "settings",
        "parse json",
        "wobble nonexistent",
    ] {
        let limit = 16;
        let (legacy_ids, legacy_abstained) = run(false, query, limit);
        let (hybrid_ids, hybrid_abstained) = run(true, query, limit);
        // No displacement: every legacy row survives, legacy order is a
        // prefix of the hybrid-on result when the legacy pool fits the
        // primary budget.
        let legacy_set: HashSet<u32> = legacy_ids.iter().copied().collect();
        let hybrid_set: HashSet<u32> = hybrid_ids.iter().copied().collect();
        assert!(
            legacy_set.is_subset(&hybrid_set),
            "{query}: hybrid-on keeps every legacy row: legacy={legacy_ids:?} hybrid={hybrid_ids:?}"
        );
        let prefix_len = legacy_ids.len().min(hybrid_ids.len());
        assert_eq!(
            &hybrid_ids[..prefix_len.min(legacy_ids.len())],
            &legacy_ids[..prefix_len.min(legacy_ids.len())],
            "{query}: legacy prefix order preserved (no top-1 displacement)"
        );
        assert_eq!(
            hybrid_abstained, legacy_abstained,
            "{query}: gate/doctrine sees the same rows on both paths"
        );
    }
}

#[test]
fn hybrid_labeled_fixture_measures_channel_precision_and_controls() {
    let (_dir, index) = fixture_index();
    let config = HybridSearchConfig::default();
    let raw = include_str!("fixtures/hybrid_channels_v1.json");
    let fixture: serde_json::Value = serde_json::from_str(raw).expect("fixture parses");
    assert_eq!(fixture["version"], 1);
    let cases = fixture["cases"].as_array().expect("cases");
    let mut positive_hits = 0usize;
    let mut positive_total = 0usize;
    let mut control_fires = 0usize;
    let mut forbidden_fires = 0usize;
    for case in cases {
        let query = case["query"].as_str().unwrap();
        let control = case["control"].as_bool().unwrap();
        let hits = index
            .search_hybrid_candidates(&SearchRequest::parse(query, 8), &config)
            .expect("hybrid query");
        let names: Vec<&str> = hits.iter().map(|hit| hit.name.as_str()).collect();
        for forbidden in case["forbidden"].as_array().unwrap() {
            if names.contains(&forbidden.as_str().unwrap()) {
                forbidden_fires += 1;
            }
        }
        if control {
            if hits.iter().any(|hit| {
                hit.channels.iter().any(|ch| {
                    matches!(
                        ch,
                        SearchChannel::Exact
                            | SearchChannel::Prefix
                            | SearchChannel::Segment
                            | SearchChannel::Compound
                            | SearchChannel::Infix
                    )
                })
            }) {
                control_fires += 1;
            }
        } else {
            positive_total += 1;
            let expected: Vec<&str> = case["expected"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap())
                .collect();
            let hit = hits
                .first()
                .is_some_and(|top| expected.contains(&top.name.as_str()));
            if hit {
                positive_hits += 1;
            }
            if let Some(channel) = case["expected_channel"].as_str() {
                let want = match channel {
                    "Exact" => SearchChannel::Exact,
                    "Prefix" => SearchChannel::Prefix,
                    "Segment" => SearchChannel::Segment,
                    "Compound" => SearchChannel::Compound,
                    "Fts" => SearchChannel::Fts,
                    "Infix" => SearchChannel::Infix,
                    other => panic!("unknown channel {other}"),
                };
                assert!(
                    hits.iter().any(|candidate| {
                        expected.contains(&candidate.name.as_str())
                            && candidate.channels.contains(&want)
                    }),
                    "{} missing channel {channel}: {hits:?}",
                    case["id"]
                );
            }
        }
    }
    let precision = positive_hits as f32 / positive_total.max(1) as f32;
    let recall = positive_hits as f32 / positive_total.max(1) as f32;
    eprintln!(
        "hybrid channel fixture: precision={precision:.3} recall={recall:.3} control_fires={control_fires} forbidden_fires={forbidden_fires}"
    );
    assert_eq!(positive_hits, positive_total);
    assert_eq!(control_fires, 0);
    assert_eq!(forbidden_fires, 0);
}
