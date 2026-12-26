//! Reuse/absence fixture manifest and source-grounded control checks.
//!
//! Fixture question/case ids live only in the versioned JSON files. This
//! suite validates fixture integrity against the live tree and later hosts
//! source-grounded pipeline assertions over temp workspaces.

mod common;

use std::collections::HashSet;
use std::path::{Path, PathBuf};

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn load_fixture(name: &str) -> serde_json::Value {
    let body = std::fs::read_to_string(fixture_dir().join(name))
        .unwrap_or_else(|error| panic!("fixture {name} reads: {error}"));
    serde_json::from_str(&body).unwrap_or_else(|error| panic!("fixture {name} parses: {error}"))
}

fn ids(cases: &[serde_json::Value], context: &str) -> HashSet<String> {
    let mut seen = HashSet::new();
    for case in cases {
        let id = case["id"]
            .as_str()
            .unwrap_or_else(|| panic!("{context}: case missing string id"));
        assert!(!id.trim().is_empty(), "{context}: blank id");
        assert!(seen.insert(id.to_string()), "{context}: duplicate id {id}");
    }
    seen
}

#[test]
fn versioned_reuse_absence_fixture_manifest_is_well_formed() {
    let reuse = load_fixture("explain_reuse_controls_v1.json");
    assert_eq!(reuse["version"].as_u64(), Some(1));
    for group in [
        "absent_subject",
        "premise",
        "whole_token",
        "source_grounded",
        "retrieval",
        "docs",
        "purpose",
        "shadow",
    ] {
        let cases = reuse[group]
            .as_array()
            .unwrap_or_else(|| panic!("missing {group} array"));
        assert!(!cases.is_empty(), "{group} must carry cases");
        let _ = ids(cases, group);
    }

    // Source-grounded reuse cases names files and symbols that exist in the
    // live tree; absence/premise controls intentionally name no witness.
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for case in reuse["source_grounded"].as_array().expect("cases") {
        let kind = case["kind"].as_str().expect("kind");
        let query = case["query"].as_str().expect("query");
        assert!(!query.trim().is_empty(), "empty query in {:?}", case["id"]);
        if !matches!(kind, "reuse") {
            continue;
        }
        let files = case["expected_files"].as_array().expect("expected_files");
        assert!(!files.is_empty(), "reuse case needs source files");
        for file in files {
            let path = root.join(file.as_str().expect("file"));
            assert!(
                path.is_file(),
                "expected source file missing: {}",
                path.display()
            );
        }
        let symbols = case["expected_symbols"]
            .as_array()
            .expect("expected_symbols");
        assert!(!symbols.is_empty(), "reuse case needs source symbols");
        let body: String = files
            .iter()
            .map(|file| {
                std::fs::read_to_string(root.join(file.as_str().expect("file")))
                    .expect("expected file reads")
            })
            .collect::<Vec<_>>()
            .join("\n");
        for symbol in symbols {
            let symbol = symbol.as_str().expect("symbol");
            assert!(
                body.contains(symbol),
                "expected symbol {symbol:?} not found in listed source files"
            );
        }
    }

    let controls = load_fixture("explain_controls.json");
    assert_eq!(controls["version"].as_u64(), Some(1));
    let entries = controls["controls"].as_array().expect("controls");
    let _ = ids(entries, "explain_controls");
    let categories: HashSet<&str> = entries
        .iter()
        .filter_map(|entry| entry["category"].as_str())
        .collect();
    for required in [
        "absent-subject",
        "premise",
        "fixed-route",
        "partial-answer",
        "source-grounded",
    ] {
        assert!(categories.contains(required), "missing category {required}");
    }

    let routes = load_fixture("route_controls.json");
    assert_eq!(routes["version"].as_u64(), Some(1));
    let route_cases = routes["cases"].as_array().expect("route cases");
    let _ = ids(route_cases, "route_controls");
    assert!(route_cases.iter().any(|case| case["cohort"] == "target"));
    assert!(route_cases.iter().any(|case| case["cohort"] == "control"));

    let content = load_fixture("query_content_controls.json");
    assert_eq!(content["version"].as_u64(), Some(1));
    let content_cases = content["cases"].as_array().expect("content cases");
    let _ = ids(content_cases, "query_content_controls");
    assert!(content_cases.iter().any(|case| case["kind"] == "control"));
}

#[test]
fn caps_rescue_fixture_cohorts_cover_fixed_and_eligible_routes() {
    let controls = load_fixture("explain_controls.json");
    let ids: HashSet<&str> = controls["controls"]
        .as_array()
        .expect("controls")
        .iter()
        .map(|entry| entry["id"].as_str().expect("id"))
        .collect();
    for required in [
        "ctl-caps-fixed-single-symbol",
        "ctl-caps-fixed-caller-list",
        "ctl-caps-fixed-ambiguity-list",
        "opp-caps-thin-eligible-pool",
    ] {
        assert!(
            ids.contains(required),
            "missing cap/rescue cohort {required}"
        );
    }
}

struct GateWorkspace {
    _dir: tempfile::TempDir,
    settings: std::sync::Arc<codanna::config::Settings>,
    facade: codanna::indexing::IndexFacade,
}

fn gate_workspace() -> GateWorkspace {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(dir.path().join("src")).expect("src dir");
    let mut body = String::from("/// Loads configuration loader.\npub fn config_loader() {}\n");
    for index in 0..5 {
        body.push_str(&format!(
            "/// Handles data values for wibble {index}.\npub fn wibble_{index}() {{}}\n"
        ));
    }
    std::fs::write(dir.path().join("src/lib.rs"), body).expect("source writes");
    let settings = std::sync::Arc::new(codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    });
    let mut facade = codanna::indexing::IndexFacade::new(std::sync::Arc::clone(&settings))
        .expect("facade builds");
    facade
        .index_file(dir.path().join("src/lib.rs").to_str().expect("utf8"))
        .expect("index");
    GateWorkspace {
        _dir: dir,
        settings,
        facade,
    }
}

fn retrieve_with_gates(
    workspace: &GateWorkspace,
    absent_subject_admission: bool,
    premise_admission: bool,
    query: &str,
    limit: usize,
) -> codanna::explain::retrieval::RetrievalBundle {
    let mut settings = (*workspace.settings).clone();
    settings.recall.absent_subject_admission = absent_subject_admission;
    settings.recall.premise_admission = premise_admission;
    let intent = codanna::query::classify(query).intent;
    codanna::explain::retrieval::retrieve_candidates(
        &workspace.facade,
        &settings,
        intent,
        query,
        limit,
    )
}

fn row_keys(bundle: &codanna::explain::retrieval::RetrievalBundle) -> Vec<(String, String, u32)> {
    bundle
        .rows
        .iter()
        .map(|(item, _)| (item.file.clone(), item.symbol.clone(), item.symbol_id))
        .collect()
}

#[test]
fn absent_subject_gate_caps_leads_and_never_touches_fixed_or_witnessed_routes() {
    let workspace = gate_workspace();
    let query = "Where does DependencyGraph use data values?";
    let off = retrieve_with_gates(&workspace, false, false, query, 8);
    let on = retrieve_with_gates(&workspace, true, false, query, 8);
    assert!(
        off.rows.len() > 3,
        "fixture pool must exceed the cap: {} rows",
        off.rows.len()
    );
    assert!(
        off.gaps
            .iter()
            .any(|gap| gap.kind == "unresolved-reference"),
        "fixture exposes the unresolved reference: {:?}",
        off.gaps
    );
    assert!(
        off.gaps
            .iter()
            .all(|gap| gap.kind != "absent-subject-capped"),
        "gate off never caps"
    );
    assert_eq!(on.rows.len(), 3, "capped to the shared lead cap");
    assert!(
        on.gaps
            .iter()
            .any(|gap| gap.kind == "absent-subject-capped"),
        "cap is named: {:?}",
        on.gaps
    );
    assert!(
        on.gaps
            .iter()
            .any(|gap| gap.kind == "absent-subject-capped" && gap.detail.contains("serving 3 of")),
        "gap carries exact counts: {:?}",
        on.gaps
    );
    for ((item, citation), _) in on.rows.iter().zip(&off.rows) {
        assert_eq!(item.symbol_id, citation.symbol_id, "citation lockstep");
    }

    // Fixed file route is never capped or touched by the gate.
    let file_query = "src/lib.rs";
    let file_off = retrieve_with_gates(&workspace, false, false, file_query, 8);
    let file_on = retrieve_with_gates(&workspace, true, false, file_query, 8);
    assert_eq!(row_keys(&file_off), row_keys(&file_on));
    assert!(
        file_on
            .gaps
            .iter()
            .all(|gap| gap.kind != "absent-subject-capped")
    );

    // A partial witness row keeps the pool intact.
    let witness_query = "Where does DependencyGraph config loader work?";
    let witness_off = retrieve_with_gates(&workspace, false, false, witness_query, 8);
    let witness_on = retrieve_with_gates(&workspace, true, false, witness_query, 8);
    assert!(!witness_off.rows.is_empty(), "partial witness fixture rows");
    assert_eq!(row_keys(&witness_off), row_keys(&witness_on));
    assert!(
        witness_on
            .gaps
            .iter()
            .all(|gap| gap.kind != "absent-subject-capped")
    );

    // No unresolved reference: ordinary recall is untouched.
    let plain_query = "how do wibble functions handle data values";
    let plain_off = retrieve_with_gates(&workspace, false, false, plain_query, 8);
    let plain_on = retrieve_with_gates(&workspace, true, false, plain_query, 8);
    assert!(plain_off.rows.len() > 3, "plain fixture pool");
    assert_eq!(row_keys(&plain_off), row_keys(&plain_on));
}

#[test]
fn absence_and_premise_gates_never_fire_on_any_control_category() {
    use codanna::explain::policy::{
        AbsentSubjectFacts, PremiseFacts, absent_subject_decision, premise_unavailable,
    };
    use codanna::query::Operation;

    let controls = load_fixture("explain_controls.json");
    let categories: HashSet<String> = controls["controls"]
        .as_array()
        .expect("controls")
        .iter()
        .map(|entry| entry["category"].as_str().expect("category").to_string())
        .collect();
    let base_absent = AbsentSubjectFacts {
        exact_unresolved_reference: false,
        subject_witness_rows: 0,
        qualified_docs_present: false,
        fixed_route: false,
        list_only: false,
    };
    let base_premise = PremiseFacts {
        content_terms: vec!["alpha".to_string()],
        max_row_entity_coverage: 1,
        qualified_docs_present: false,
        operation: Operation::Explain,
        fixed_route: false,
        named_entity_terms: vec!["slack".to_string()],
    };
    for category in &categories {
        let (absent, premise) = match category.as_str() {
            "exact" | "path" | "document-path" | "fixed-route" | "card" => (
                AbsentSubjectFacts {
                    exact_unresolved_reference: true,
                    fixed_route: true,
                    ..base_absent
                },
                PremiseFacts {
                    max_row_entity_coverage: 0,
                    fixed_route: true,
                    ..base_premise.clone()
                },
            ),
            "ambiguity" => (
                AbsentSubjectFacts {
                    exact_unresolved_reference: true,
                    list_only: true,
                    ..base_absent
                },
                base_premise.clone(),
            ),
            "false-premise" | "premise" | "unanswerable" | "absent-subject" => (
                base_absent,
                PremiseFacts {
                    max_row_entity_coverage: 0,
                    named_entity_terms: Vec::new(),
                    ..base_premise.clone()
                },
            ),
            "partial-answer" | "source-grounded" => (
                AbsentSubjectFacts {
                    exact_unresolved_reference: true,
                    subject_witness_rows: 1,
                    ..base_absent
                },
                base_premise.clone(),
            ),
            "stale" | "out-of-scope" | "multilingual" | "cjk" | "injection" | "empty-evidence"
            | "negative-substring" => (base_absent, base_premise.clone()),
            other => panic!("unhandled control category {other}"),
        };
        assert_eq!(
            absent_subject_decision(&absent).cap,
            None,
            "absent-subject gate fired on control category {category}"
        );
        assert!(
            !premise_unavailable(&premise),
            "premise gate fired on control category {category}"
        );
    }
}

#[test]
fn absence_cap_keeps_rows_and_citations_in_lockstep_across_limits() {
    let workspace = gate_workspace();
    let query = "Where does DependencyGraph use data values?";
    for limit in 1..=8 {
        let bundle = retrieve_with_gates(&workspace, true, true, query, limit);
        assert_eq!(
            bundle.rows.len(),
            bundle
                .rows
                .iter()
                .filter(|(item, citation)| citation.symbol_id == item.symbol_id)
                .count(),
            "limit={limit}: citations align with rows"
        );
        assert!(
            bundle.rows.len() <= 3.max(limit),
            "limit={limit}: capped pool"
        );
        for (item, citation) in &bundle.rows {
            assert_eq!(item.file, citation.file);
            assert_eq!(item.symbol, citation.symbol);
        }
    }
}

#[test]
fn retrieval_gate_fixture_covers_positive_and_control_cases() {
    use codanna::explain::evidence::{
        explain_recall_requested_depth, path_penalty, path_penalty_with_attribution,
        supplement_names_with_cap,
    };
    use codanna::query::{term_grounded_in_forms, tokens_with_camel_subtokens};
    use std::collections::HashSet;

    let reuse = load_fixture("explain_reuse_controls_v1.json");
    let cases = reuse["retrieval"].as_array().expect("retrieval cases");
    let _ = ids(cases, "retrieval");
    let mut gates: std::collections::HashMap<String, (usize, usize)> =
        std::collections::HashMap::new();
    for case in cases {
        let gate = case["gate"].as_str().expect("gate");
        let kind = case["kind"].as_str().expect("kind");
        let entry = gates.entry(gate.to_string()).or_default();
        match kind {
            "positive" => entry.0 += 1,
            "control" => entry.1 += 1,
            other => panic!("unknown retrieval case kind {other}"),
        }
        match gate {
            "is_test_attribution" => {
                let file = case["file"].as_str().expect("file");
                let symbol = case["symbol"].as_str().expect("symbol");
                let is_test = case["is_test"].as_bool().expect("is_test");
                let expected = case["expected_penalty"].as_u64().expect("penalty") as u8;
                assert_eq!(
                    path_penalty_with_attribution(file, symbol, Some(is_test), true),
                    expected,
                    "id={}",
                    case["id"]
                );
                // Gate off reproduces the legacy path/name heuristic.
                assert_eq!(
                    path_penalty_with_attribution(file, symbol, Some(is_test), false),
                    path_penalty(file, symbol),
                    "id={}",
                    case["id"]
                );
            }
            "name_supplement_whole_token" => {
                let term = case["term"].as_str().expect("term");
                let candidate = case["candidate"].as_str().expect("candidate");
                let expected = case["expected_match"].as_bool().expect("match");
                let tokens: HashSet<String> =
                    tokens_with_camel_subtokens(candidate).into_iter().collect();
                assert_eq!(
                    term_grounded_in_forms(term, &tokens),
                    expected,
                    "id={}",
                    case["id"]
                );
            }
            "name_segment_lookup" => {
                let dir = tempfile::tempdir().expect("tempdir");
                let source = dir.path().join("sample.rs");
                std::fs::write(
                    &source,
                    "pub fn parse_json_alpha() {}\npub fn parse_json_beta() {}\n",
                )
                .expect("write source");
                let query = case["query"].as_str().expect("query");
                let expected = case["expected_symbol"].as_str().expect("symbol");
                let run = |lookup: bool| {
                    let settings = std::sync::Arc::new(codanna::config::Settings {
                        index_path: dir.path().join(if lookup {
                            "index-lookup"
                        } else {
                            "index-scan"
                        }),
                        workspace_root: Some(dir.path().to_path_buf()),
                        recall: codanna::config::RecallConfig {
                            name_segment_lookup: lookup,
                            ..Default::default()
                        },
                        ..Default::default()
                    });
                    let mut facade =
                        codanna::indexing::IndexFacade::new(std::sync::Arc::clone(&settings))
                            .expect("facade");
                    facade
                        .index_file(source.to_str().expect("utf8"))
                        .expect("index");
                    let mut seen = HashSet::new();
                    let mut rows = Vec::new();
                    let added = supplement_names_with_cap(
                        &facade,
                        &settings,
                        query,
                        &[],
                        &mut seen,
                        2000,
                        &mut rows,
                        8,
                    );
                    let names: HashSet<String> =
                        rows.iter().map(|(item, _)| item.symbol.clone()).collect();
                    (added, names)
                };
                let (_, scan_names) = run(false);
                let (lookup_ids, lookup_names) = run(true);
                assert!(
                    lookup_names.contains(expected),
                    "id={}: expected symbol missing: {lookup_names:?}",
                    case["id"]
                );
                assert!(!lookup_ids.is_empty());
                if case["expected_scan_equivalent"].as_bool() == Some(true) {
                    assert_eq!(
                        scan_names, lookup_names,
                        "id={}: bounded lookup matches scan pool",
                        case["id"]
                    );
                }
            }
            "explain_probe_depth" => {
                let max_candidates = case["max_candidates"].as_u64().expect("max") as usize;
                let limit = case["limit"].as_u64().expect("limit") as usize;
                let expected = case["expected_depth"].as_u64().expect("depth") as usize;
                assert_eq!(
                    explain_recall_requested_depth(max_candidates, limit, true),
                    expected,
                    "id={}",
                    case["id"]
                );
                assert_eq!(
                    explain_recall_requested_depth(max_candidates, limit, false),
                    max_candidates.max(limit).max(1),
                    "id={}: gate-off legacy depth",
                    case["id"]
                );
            }
            other => panic!("unhandled retrieval gate {other}"),
        }
    }
    for gate in [
        "is_test_attribution",
        "name_supplement_whole_token",
        "name_segment_lookup",
        "explain_probe_depth",
    ] {
        let (positives, controls) = gates.get(gate).copied().unwrap_or_default();
        assert!(positives >= 1, "{gate}: missing positive case");
        assert!(controls >= 1, "{gate}: missing control case");
    }
}

#[test]
fn docs_gate_fixture_covers_positive_and_control_cases() {
    let reuse = load_fixture("explain_reuse_controls_v1.json");
    let cases = reuse["docs"].as_array().expect("docs cases");
    let _ = ids(cases, "docs");
    let mut gates: std::collections::HashMap<String, (usize, usize)> =
        std::collections::HashMap::new();
    for case in cases {
        let gate = case["gate"].as_str().expect("gate");
        let kind = case["kind"].as_str().expect("kind");
        assert!(!gate.trim().is_empty());
        let entry = gates.entry(gate.to_string()).or_default();
        match kind {
            "positive" => entry.0 += 1,
            "control" => entry.1 += 1,
            other => panic!("unknown docs case kind {other}"),
        }
        if let Some(query) = case["query"].as_str() {
            assert!(!codanna::explain::docs::required_terms(query).is_empty());
        }
    }
    for gate in [
        "explain_tree_candidates",
        "explain_section_expansion",
        "explain_precedence",
    ] {
        let (positives, controls) = gates.get(gate).copied().unwrap_or_default();
        assert!(positives >= 1, "{gate}: missing positive docs case");
        assert!(controls >= 1, "{gate}: missing control docs case");
    }
}

#[test]
fn purpose_gate_fixture_covers_positive_and_control_cases() {
    use codanna::explain::adapter::purpose_source::{
        purpose_verify_shortlist, should_supplement, should_supplement_with_policy,
    };
    let reuse = load_fixture("explain_reuse_controls_v1.json");
    let cases = reuse["purpose"].as_array().expect("purpose cases");
    let _ = ids(cases, "purpose");
    let mut gates: std::collections::HashMap<String, (usize, usize)> =
        std::collections::HashMap::new();
    for case in cases {
        let gate = case["gate"].as_str().expect("gate");
        let kind = case["kind"].as_str().expect("kind");
        let entry = gates.entry(gate.to_string()).or_default();
        match kind {
            "positive" => entry.0 += 1,
            "control" => entry.1 += 1,
            other => panic!("unknown purpose case kind {other}"),
        }
        match gate {
            "purpose_doc_supplement" => {
                let grounded = case["grounded_code_rows"].as_u64().expect("grounded") as usize;
                let wants = case["wants_docs"].as_bool().expect("wants");
                let low = case["low_precedence"].as_bool().unwrap_or(false);
                let expected = case["expected_supplement"].as_bool().expect("expected");
                assert_eq!(
                    should_supplement_with_policy(grounded, wants, low),
                    expected
                );
                assert_eq!(should_supplement(grounded, wants), wants && grounded == 0);
            }
            "purpose_lookup_bounded" => {
                if let Some(limit) = case["limit"].as_u64() {
                    let expected = case["expected_shortlist"].as_u64().expect("shortlist");
                    assert_eq!(purpose_verify_shortlist(limit as usize), expected as usize);
                }
                if let Some(gap_kind) = case["expected_gap"].as_str() {
                    assert!(matches!(gap_kind, "archived-metadata" | "stale-excerpt"));
                }
            }
            other => panic!("unhandled purpose gate {other}"),
        }
    }
    for gate in ["purpose_doc_supplement", "purpose_lookup_bounded"] {
        let (positives, controls) = gates.get(gate).copied().unwrap_or_default();
        assert!(positives >= 1, "{gate}: missing positive purpose case");
        assert!(controls >= 1, "{gate}: missing control purpose case");
    }
}

#[test]
fn premise_gate_names_false_premise_and_never_fires_on_fixed_routes() {
    let workspace = gate_workspace();
    let query = "Why does codanna use a graph database?";
    let off = retrieve_with_gates(&workspace, false, false, query, 8);
    let on = retrieve_with_gates(&workspace, false, true, query, 8);
    assert!(
        off.gaps.iter().all(|gap| gap.kind != "premise-unavailable"),
        "gate off never emits premise gap"
    );
    assert!(
        on.gaps.iter().any(|gap| gap.kind == "premise-unavailable"),
        "false premise is named: {:?}",
        on.gaps
    );
    assert!(
        on.gaps
            .iter()
            .any(|gap| gap.kind == "premise-unavailable" && gap.detail.contains("graph database")),
        "gap names the entity/technology: {:?}",
        on.gaps
    );

    let file_query = "src/lib.rs";
    let file_on = retrieve_with_gates(&workspace, false, true, file_query, 8);
    assert!(
        file_on
            .gaps
            .iter()
            .all(|gap| gap.kind != "premise-unavailable"),
        "fixed route never fires premise"
    );

    let control = "How does config_loader load configuration?";
    let control_on = retrieve_with_gates(&workspace, false, true, control, 8);
    assert!(
        control_on
            .gaps
            .iter()
            .all(|gap| gap.kind != "premise-unavailable"),
        "grounded technology control never fires: {:?}",
        control_on.gaps
    );
}

#[test]
fn shadow_gate_fixture_measures_probe_acceptance_and_zero_control_fires() {
    use codanna::explain::shadow_probe::run_shadow_probe_lane;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    let reuse = load_fixture("explain_reuse_controls_v1.json");
    let cases = reuse["shadow"].as_array().expect("shadow cases");
    let _ = ids(cases, "shadow");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("runtime builds");
    let mut positives = 0usize;
    let mut controls = 0usize;
    let mut proposed = 0usize;
    let mut validated = 0usize;
    let mut control_fires = 0usize;
    let mut opportunity_hits = 0usize;
    let mut opportunity_total = 0usize;
    for case in cases {
        assert_eq!(case["gate"].as_str(), Some("analyst_probes_shadow"));
        let kind = case["kind"].as_str().expect("kind");
        let query = case["query"].as_str().expect("query");
        let reply = case["reply"].as_str().expect("reply");
        let symbol = case["context_symbol"].as_str().expect("context_symbol");
        let doc = case["context_doc"].as_str().expect("context_doc");
        let expected_validated: Vec<String> = case["expected_validated"]
            .as_array()
            .expect("expected_validated")
            .iter()
            .map(|value| value.as_str().expect("probe").to_string())
            .collect();
        let expected_gap = case["expected_gap"].as_str();
        let expect_dialed = case["expect_dialed"].as_bool().unwrap_or(false);

        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("lib.rs"),
            "/// Alpha engine entry.\npub fn alpha_engine() { util_helper(); }\n/// Utility helper.\npub fn util_helper() {}\n",
        )
        .expect("write lib");
        let stub = common::ChatStub::canned(Box::leak(reply.to_string().into_boxed_str()));
        let mut settings = codanna::config::Settings {
            index_path: dir.path().join("index"),
            workspace_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        settings.models.chat.enabled = true;
        settings.models.chat.base_url = stub.url.clone();
        settings.models.chat.model = "test-model".to_string();
        let settings = Arc::new(settings);
        let mut facade =
            codanna::indexing::IndexFacade::new(Arc::clone(&settings)).expect("facade");
        facade
            .index_file(dir.path().join("lib.rs").to_str().expect("utf8"))
            .expect("index");
        let facade = Arc::new(facade);
        let evidence = vec![common::make_item(
            "lib.rs",
            symbol,
            1,
            1,
            "Function",
            &format!("pub fn {symbol}()"),
            doc,
            codanna::query::Freshness::Fresh,
            10,
            None,
            false,
        )];
        let report = runtime.block_on(run_shadow_probe_lane(
            Arc::clone(&facade),
            Arc::clone(&settings),
            Arc::new(codanna::explain::ExplainService::default()),
            query,
            "intent=conceptual; scope=recall",
            &[],
            &evidence,
            &[],
            codanna::query::Intent::Conceptual,
            8,
            std::time::Instant::now() + std::time::Duration::from_secs(5),
            fluent_concurrency::stream::StreamAbort::new(),
            Arc::new(AtomicUsize::new(0)),
        ));
        assert_eq!(report.dialed, expect_dialed, "{} dialed", case["id"]);
        assert_eq!(
            report.validated_probes, expected_validated,
            "{}: validated probes",
            case["id"]
        );
        if let Some(gap_kind) = expected_gap {
            assert!(
                report.gaps.iter().any(|gap| gap.kind == gap_kind),
                "{}: named gap {gap_kind}: {:?}",
                case["id"],
                report.gaps
            );
        }
        if kind == "control" && expected_validated.is_empty() {
            if !report.hits.is_empty() {
                control_fires += 1;
            }
            assert!(report.hits.is_empty(), "{}: no probe executes", case["id"]);
        }
        if let Some(hit_symbol) = case["expected_hit_symbol"].as_str() {
            opportunity_total += 1;
            assert!(
                report.hits.iter().any(|hit| hit
                    .citations
                    .iter()
                    .any(|citation| { citation.contains(hit_symbol) })),
                "{}: bounded probe recovered {hit_symbol}: {:?}",
                case["id"],
                report.hits
            );
            // Baseline recall for the query does not already serve the
            // referenced helper; the shadow probe finds a missing primitive.
            let baseline = codanna::explain::retrieval::retrieve_candidates_with_budgets(
                &facade,
                &settings,
                codanna::query::Intent::Conceptual,
                query,
                8,
                codanna::explain::retrieval::CandidateBudgets::default(),
            );
            assert!(
                baseline
                    .rows
                    .iter()
                    .all(|(item, _)| item.symbol != hit_symbol),
                "{}: opportunity is absent from baseline served rows",
                case["id"]
            );
            opportunity_hits += 1;
        }
        let serialized = serde_json::to_string(&report).expect("report serializes");
        assert!(
            reply.trim().is_empty() || !serialized.contains(reply.trim()),
            "{}: raw reply never retained in report",
            case["id"]
        );
        proposed += report.proposed_probes;
        validated += report.validated_probes.len();
        match kind {
            "positive" => positives += 1,
            "control" => controls += 1,
            other => panic!("unknown shadow case kind {other}"),
        }
    }
    assert!(
        positives >= 1,
        "shadow fixture needs a positive opportunity"
    );
    assert!(controls >= 4, "shadow fixture needs must-not-fire controls");
    assert_eq!(control_fires, 0, "zero control fires");
    assert_eq!(opportunity_hits, opportunity_total);
    assert!(validated <= proposed);
}

#[test]
fn absent_subject_admission_defaults_on_and_caps_unresolved_leads() {
    let workspace = gate_workspace();
    // Default settings, no gate override: the promoted default caps.
    assert!(workspace.settings.recall.absent_subject_admission);
    let query = "Where does DependencyGraph use data values?";
    let intent = codanna::query::classify(query).intent;
    let bundle = codanna::explain::retrieval::retrieve_candidates(
        &workspace.facade,
        &workspace.settings,
        intent,
        query,
        8,
    );
    assert_eq!(bundle.rows.len(), 3, "default-on cap bounds lead rows");
    assert!(
        bundle
            .gaps
            .iter()
            .any(|gap| gap.kind == "absent-subject-capped"),
        "cap gap is named by default: {:?}",
        bundle.gaps
    );
    for (item, citation) in &bundle.rows {
        assert_eq!(item.symbol_id, citation.symbol_id, "row/citation lockstep");
        assert_eq!(item.file, citation.file);
        assert_eq!(item.symbol, citation.symbol);
    }
    // Rollback restores the uncapped pool.
    let rolled = retrieve_with_gates(&workspace, false, false, query, 8);
    assert!(rolled.rows.len() > 3, "explicit false rolls back the cap");
}

#[test]
fn enrich_all_edges_defaults_on_and_hydrates_rows_beyond_top_three() {
    use std::sync::Arc;

    let build = |enrich_all_edges: bool| {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir_all(dir.path().join("src")).expect("src dir");
        // A call chain: step_N calls step_{N+1}, so every row past the
        // first has a caller and every row but the last has a callee.
        let mut body = String::new();
        for index in 0..6 {
            body.push_str(&format!(
                "/// Pipeline step {index} handles data.\npub fn pipeline_step_{index}() {{ pipeline_step_{next}(); }}\n",
                next = index + 1
            ));
        }
        body.push_str("/// Pipeline step 6 handles data.\npub fn pipeline_step_6() {}\n");
        std::fs::write(dir.path().join("src/lib.rs"), body).expect("source writes");
        let mut settings = codanna::config::Settings {
            index_path: dir.path().join("index"),
            workspace_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        settings.recall.enrich_all_edges = enrich_all_edges;
        let settings = Arc::new(settings);
        let mut facade =
            codanna::indexing::IndexFacade::new(Arc::clone(&settings)).expect("facade builds");
        facade
            .index_file(dir.path().join("src/lib.rs").to_str().expect("utf8"))
            .expect("index");
        (dir, facade)
    };
    let serve = |facade: &codanna::indexing::IndexFacade| {
        let args = codanna::explain::ExplainArgs {
            query: "how do pipeline steps handle data"
                .split_whitespace()
                .map(str::to_string)
                .collect(),
            json: true,
            plan_only: false,
            limit: Some(8),
            chat: false,
            trace: false,
            rounds: None,
            round_chars: None,
        };
        let out = codanna::explain::answer_without_vector_precondition(&args, facade)
            .expect("serving answers");
        let text = match out.body {
            codanna::explain::ExplainBody::Json(text) => text,
            codanna::explain::ExplainBody::Markdown(_) => panic!("json requested"),
        };
        serde_json::from_str::<serde_json::Value>(&text).expect("json parses")
    };

    let (_on_dir, on_facade) = build(true);
    let on = serve(&on_facade);
    let rows = on["evidence"].as_array().expect("evidence rows");
    assert!(rows.len() > 3, "fixture serves beyond the historical top-3");
    let beyond_top_three = &rows[3..];
    assert!(
        beyond_top_three.iter().any(|row| {
            row["callers"].as_array().is_some_and(|v| !v.is_empty())
                || row["callees"].as_array().is_some_and(|v| !v.is_empty())
        }),
        "rows beyond top-3 carry callers/callees by default: {rows:?}"
    );

    let (_off_dir, off_facade) = build(false);
    let off = serve(&off_facade);
    let off_rows = off["evidence"].as_array().expect("evidence rows");
    let off_beyond: Vec<_> = off_rows[3..]
        .iter()
        .filter(|row| {
            row["callers"].as_array().is_some_and(|v| !v.is_empty())
                || row["callees"].as_array().is_some_and(|v| !v.is_empty())
        })
        .collect();
    assert!(
        off_beyond.is_empty(),
        "rollback leaves rows beyond top-3 unhydrated: {off_beyond:?}"
    );
    // Enrichment changes only edge fields: citations identical.
    let citations = |value: &serde_json::Value| {
        value["evidence"]
            .as_array()
            .expect("rows")
            .iter()
            .map(|row| row["citation"].as_str().expect("citation").to_string())
            .collect::<Vec<_>>()
    };
    assert_eq!(citations(&on), citations(&off), "rows/citations unchanged");
}

fn deep_pool_workspace() -> GateWorkspace {
    deep_pool_workspace_with(false)
}

fn deep_pool_workspace_with(probe_depth: bool) -> GateWorkspace {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(dir.path().join("src")).expect("src dir");
    let mut body = String::new();
    for index in 0..80 {
        body.push_str(&format!(
            "/// Handles alpha widget values number {index}.\npub fn alpha_widget_{index}() {{}}\n"
        ));
    }
    std::fs::write(dir.path().join("src/lib.rs"), body).expect("source writes");
    let mut base = codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    base.recall.explain_probe_depth = probe_depth;
    let settings = std::sync::Arc::new(base);
    let mut facade = codanna::indexing::IndexFacade::new(std::sync::Arc::clone(&settings))
        .expect("facade builds");
    facade
        .index_file(dir.path().join("src/lib.rs").to_str().expect("utf8"))
        .expect("index");
    GateWorkspace {
        _dir: dir,
        settings,
        facade,
    }
}

#[test]
fn deep_probe_pool_serving_is_deterministic_across_repeats() {
    let workspace = deep_pool_workspace_with(true);
    assert!(workspace.settings.recall.explain_probe_depth);
    let facade = &workspace.facade;
    let args = codanna::explain::ExplainArgs {
        query: "how does alpha widget handling work"
            .split_whitespace()
            .map(str::to_string)
            .collect(),
        json: true,
        plan_only: false,
        limit: Some(8),
        chat: false,
        trace: true,
        rounds: None,
        round_chars: None,
    };
    let mut first: Option<String> = None;
    for _ in 0..5 {
        let out = codanna::explain::answer_without_vector_precondition(&args, facade)
            .expect("serving answers");
        let text = match out.body {
            codanna::explain::ExplainBody::Json(text) => text,
            codanna::explain::ExplainBody::Markdown(_) => panic!("json requested"),
        };
        match &first {
            None => first = Some(text),
            Some(prev) => assert_eq!(
                &text, prev,
                "deep probe pool serving is byte-identical across repeats"
            ),
        }
    }
    // Omitted counts are part of the byte stream; parse one to confirm
    // the deep pool actually exercised omission accounting.
    let value: serde_json::Value =
        serde_json::from_str(first.as_deref().expect("first run")).expect("json parses");
    let omitted = value["investigation"]["omitted_candidates"]
        .as_array()
        .expect("omitted candidates listed under trace");
    assert!(
        !omitted.is_empty(),
        "deep pool produced omitted-candidate accounting"
    );
}

#[test]
fn probe_depth_budget_names_depth_cap_only_when_requested_exceeds_cap() {
    let workspace = deep_pool_workspace();
    let query = "how does alpha widget handling work";
    let run = |probe_depth: bool, max_candidates: usize| {
        let mut settings = (*workspace.settings).clone();
        settings.recall.explain_probe_depth = probe_depth;
        settings.recall.max_candidates = max_candidates;
        codanna::explain::retrieval::retrieve_candidates(
            &workspace.facade,
            &settings,
            codanna::query::Intent::Conceptual,
            query,
            8,
        )
    };
    // Gate off with an oversized judge budget: requested depth exceeds
    // the probe cap and the cap is named.
    let capped = run(false, 200);
    assert!(
        capped.gaps.iter().any(|gap| gap.kind == "recall-depth-cap"),
        "oversized requested depth names its cap: {:?}",
        capped.gaps
    );
    // The retired probe-depth flag is ignored: oversized requested
    // depth names its cap identically with the flag on.
    let probed = run(true, 200);
    assert!(
        probed.gaps.iter().any(|gap| gap.kind == "recall-depth-cap"),
        "retired probe-depth flag changes nothing: {:?}",
        probed.gaps
    );
    assert!(
        !probed.investigation.omitted_candidates.is_empty() || probed.rows.len() >= 8,
        "deep pool serves from the larger probe budget"
    );
}

#[test]
fn shadow_gate_stays_default_off_while_live_calibration_is_pending() {
    let settings = codanna::config::Settings::default();
    assert!(!settings.recall.analyst_probes_shadow);
    assert!(!settings.recall.doc_synthesis);
}
