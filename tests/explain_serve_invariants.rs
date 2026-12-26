//! Serving invariants: determinism, read-only snapshots, limit and
//! citation identity, and generated-fixture reproducibility.

mod common;

use std::sync::Arc;

use codanna::config::Settings;
use codanna::explain::render::{render_answer_json, render_markdown};
use codanna::explain::{ExplainArgs, ExplainBody, answer_without_vector_precondition};
use codanna::indexing::IndexFacade;
use codanna::query::Gap;

fn fixture() -> (tempfile::TempDir, Arc<Settings>, IndexFacade) {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(dir.path().join(".codanna")).expect("config dir");
    std::fs::write(
        dir.path().join("lib.rs"),
        "/// Alpha engine runs the alpha step.\npub fn alpha_engine() { alpha_step(); }\n/// Alpha step does the work.\npub fn alpha_step() {}\n",
    )
    .expect("write lib");
    std::fs::write(
        dir.path().join("README.md"),
        "# Alpha\n\nalpha engine notes\n",
    )
    .expect("write readme");
    std::fs::write(
        dir.path().join(".codanna/settings.toml"),
        "workspace_root = \".\"\nindex_path = \".codanna/index\"\n",
    )
    .expect("write settings");
    let settings = Arc::new(Settings {
        index_path: dir.path().join(".codanna/index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    });
    let mut facade = IndexFacade::new(Arc::clone(&settings)).expect("facade");
    facade
        .index_file(dir.path().join("lib.rs").to_str().expect("utf8"))
        .expect("index");
    (dir, settings, facade)
}

fn args(query: &str, rounds: Option<usize>, limit: Option<usize>, json: bool) -> ExplainArgs {
    ExplainArgs {
        query: query.split_whitespace().map(str::to_string).collect(),
        json,
        plan_only: false,
        limit,
        chat: false,
        trace: false,
        rounds,
        round_chars: None,
    }
}

fn body_text(out: codanna::explain::ExplainOutput) -> String {
    match out.body {
        ExplainBody::Json(text) | ExplainBody::Markdown(text) => text,
    }
}

#[test]
fn generated_fixtures_are_reproducible_for_a_fixed_seed() {
    let first = common::generated_items(42, 12);
    let second = common::generated_items(42, 12);
    assert_eq!(first.len(), 12);
    for (a, b) in first.iter().zip(&second) {
        assert_eq!(a.file, b.file);
        assert_eq!(a.symbol, b.symbol);
        assert_eq!(a.symbol_id, b.symbol_id);
        assert_eq!(a.freshness.as_str(), b.freshness.as_str());
    }
    let other = common::generated_items(7, 12);
    assert_ne!(
        first
            .iter()
            .map(|i| i.freshness.as_str())
            .collect::<Vec<_>>(),
        other
            .iter()
            .map(|i| i.freshness.as_str())
            .collect::<Vec<_>>(),
        "a different seed may vary freshness; same seed must not"
    );
    let docs_a = common::generated_docs(42, 4);
    let docs_b = common::generated_docs(42, 4);
    assert_eq!(
        docs_a.iter().map(|d| d.citation()).collect::<Vec<_>>(),
        docs_b.iter().map(|d| d.citation()).collect::<Vec<_>>()
    );
}

#[test]
fn generated_answer_twins_extract_the_same_caveats_and_citations() {
    let items = common::generated_items(9, 3);
    let docs = common::generated_docs(9, 1);
    let answer = common::make_answer(
        "conceptual",
        "### heading\n",
        items.clone(),
        docs,
        vec![Gap {
            kind: "source-unavailable".to_string(),
            detail: "documentation store unavailable; live docs used".to_string(),
        }],
    );
    let markdown = render_markdown(&answer, false);
    let json = render_answer_json(&answer);
    assert_eq!(
        common::markdown_caveat_lines(&markdown),
        common::json_caveat_lines(&json),
        "markdown caveat lines equal json caveats in order"
    );
    let served = common::served_citations(&items);
    let rows = common::markdown_row_citations(&markdown);
    for citation in &served {
        assert!(
            rows.contains(citation),
            "served row {citation} listed:\n{markdown}"
        );
        assert!(markdown.contains(citation), "citation present: {citation}");
    }
}

#[test]
fn repeated_serving_is_deterministic_and_single_round_matches_gate_off() {
    let (_dir, _settings, facade) = fixture();
    let query = "how does alpha engine work";
    let first = body_text(
        answer_without_vector_precondition(&args(query, None, Some(8), true), &facade)
            .expect("answer"),
    );
    for _ in 0..5 {
        let again = body_text(
            answer_without_vector_precondition(&args(query, None, Some(8), true), &facade)
                .expect("answer"),
        );
        assert_eq!(first, again, "repeated gate-off serving is byte-identical");
    }
    let one = body_text(
        answer_without_vector_precondition(&args(query, Some(1), Some(8), true), &facade)
            .expect("answer"),
    );
    assert_eq!(first, one, "explicit single round matches gate-off serving");
    let md_first = body_text(
        answer_without_vector_precondition(&args(query, None, Some(8), false), &facade)
            .expect("answer"),
    );
    let md_second = body_text(
        answer_without_vector_precondition(&args(query, None, Some(8), false), &facade)
            .expect("answer"),
    );
    assert_eq!(md_first, md_second, "markdown serving is deterministic");
}

#[test]
fn serving_is_read_only_respects_limit_and_citations_resolve_live() {
    let (dir, _settings, facade) = fixture();
    let before = common::snapshot_tree(dir.path());
    let text = body_text(
        answer_without_vector_precondition(
            &args("how does alpha engine work", None, Some(1), true),
            &facade,
        )
        .expect("answer"),
    );
    let after = common::snapshot_tree(dir.path());
    assert_eq!(before, after, "serving writes no workspace or index files");
    let value: serde_json::Value = serde_json::from_str(&text).expect("json parses");
    let evidence = value["evidence"].as_array().expect("evidence array");
    assert!(
        evidence.len() <= 1,
        "served rows respect the limit: {}",
        evidence.len()
    );
    for row in evidence {
        let citation = row["citation"].as_str().expect("citation");
        let (file, _symbol) = citation.split_once(" :: ").expect("citation shape");
        assert!(
            dir.path().join(file).exists() || std::path::Path::new(file).exists(),
            "cited file resolves on disk: {citation}"
        );
    }
}

#[test]
fn plan_only_serving_touches_no_index_files() {
    let (dir, _settings, facade) = fixture();
    let before = common::snapshot_tree(dir.path());
    let mut plan_args = args("how does alpha engine work", None, None, true);
    plan_args.plan_only = true;
    let _ = body_text(answer_without_vector_precondition(&plan_args, &facade).expect("plan"));
    assert_eq!(
        before,
        common::snapshot_tree(dir.path()),
        "plan-only writes nothing"
    );
}

#[test]
fn in_process_serving_snapshots_full_workspace_and_opens_no_writer() {
    let (dir, _settings, facade) = fixture();
    assert!(
        !facade.document_index().writer_open(),
        "indexing releases the Tantivy writer before serving"
    );
    let before = common::snapshot_tree_inventory(dir.path());
    assert!(
        !dir.path().join(".codanna/interpret-cache.json").exists(),
        "baseline starts without an interpretation cache"
    );
    for (query, json) in [
        ("how does alpha engine work", true),
        ("how does alpha engine work", false),
        ("where does alpha step live", true),
        ("README.md", true),
        ("README.md", false),
    ] {
        let _ = body_text(
            answer_without_vector_precondition(&args(query, None, Some(8), json), &facade)
                .expect("serving answers"),
        );
        assert!(
            !facade.document_index().writer_open(),
            "serving never opens a Tantivy writer: {query}"
        );
    }
    let after = common::snapshot_tree_inventory(dir.path());
    assert_eq!(
        before, after,
        "serving creates or mutates no workspace/.codanna path, file, or byte"
    );
    assert!(
        !dir.path().join(".codanna/interpret-cache.json").exists(),
        "serving never creates an interpretation cache"
    );
    assert!(
        !facade.document_index().writer_open(),
        "serving leaves no Tantivy writer open"
    );
}

#[test]
fn purpose_serving_creates_no_files_and_retired_capability_keys_are_noops() {
    use codanna::explain::adapter::payload::CodannaPayloadCodec;
    use codanna::indexing::freshness::{FreshnessStore, record_indexed_files};
    use codanna::purpose::{PurposeOrigin, PurposeRecord, PurposeReviewState, PurposeSubject};
    let (dir, base_settings, facade) = fixture();
    let mut settings = (*base_settings).clone();
    settings.recall.purpose_lookup_bounded = true;
    settings.recall.purpose_doc_supplement = true;
    let index = facade.document_index();
    // Index one purpose record through the explicit write path before
    // the serving snapshot begins.
    let lib_path = dir.path().join("lib.rs");
    let lib_text = std::fs::read_to_string(&lib_path).expect("lib reads");
    let record = PurposeRecord::new(
        PurposeSubject::File(std::path::PathBuf::from("lib.rs")),
        "Alpha engine runs the alpha step",
        PurposeOrigin::CommentDerived,
        PurposeReviewState::Unreviewed,
        codanna::purpose::source_hash_for_text(&lib_text),
    );
    let payload = CodannaPayloadCodec::encode_purpose(&record, 0, false);
    index.start_batch().expect("purpose batch");
    index
        .index_purpose(
            "lib.rs",
            "file",
            "Alpha engine runs the alpha step",
            &serde_json::to_string(&payload).expect("payload json"),
        )
        .expect("purpose written");
    index.commit_batch().expect("purpose commit");
    record_indexed_files(
        &settings.index_path,
        Some(dir.path()),
        index,
        &[std::path::PathBuf::from("lib.rs")],
    )
    .expect("freshness receipts");
    let before = common::snapshot_tree_inventory(dir.path());
    let _ = body_text(
        answer_without_vector_precondition(
            &args("how does alpha engine work", None, Some(8), true),
            &facade,
        )
        .expect("serving answers"),
    );
    let plain_bundle = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &settings,
        codanna::query::Intent::Conceptual,
        "install alpha engine",
        8,
    );
    // Retired capability keys still parse and are complete no-ops:
    // enabling both legacy keys changes nothing and emits no
    // capability lane rounds or gaps.
    let mut legacy = settings.clone();
    legacy.recall.capability_tree = true;
    legacy.capability_tree.keyed_lookup = true;
    let legacy_bundle = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &legacy,
        codanna::query::Intent::Conceptual,
        "install alpha engine",
        8,
    );
    let row_ids = |bundle: &codanna::explain::retrieval::RetrievalBundle| {
        bundle
            .rows
            .iter()
            .map(|(item, _)| item.symbol_id)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        row_ids(&legacy_bundle),
        row_ids(&plain_bundle),
        "retired capability keys never change served rows"
    );
    assert!(
        !legacy_bundle
            .investigation
            .rounds
            .contains(&"capability-tree")
            && legacy_bundle
                .gaps
                .iter()
                .all(|gap| !gap.kind.contains("capability")),
        "no dead capability lane rounds or gaps: rounds={:?} gaps={:?}",
        legacy_bundle.investigation.rounds,
        legacy_bundle.gaps
    );
    let _ = FreshnessStore::open(&settings.index_path, true);
    assert_eq!(
        before,
        common::snapshot_tree_inventory(dir.path()),
        "purpose serving creates or mutates no workspace or index files"
    );
    assert!(
        !dir.path().join(".codanna/interpret-cache.json").exists(),
        "sidecar serving never creates an interpretation cache"
    );
    assert!(!index.writer_open(), "sidecar serving opens no writer");
}

#[test]
fn equal_rank_keys_order_by_canonical_identity_regardless_of_input_order() {
    use fluent_grounding::grounded::RankPolicy as _;

    // Three rows with identical task-value features (same symbol, kind,
    // signature, doc, freshness); only file/symbol-id identity differs.
    // Their rank keys must still impose one total order independent of
    // pool insertion order.
    let files = [("src/c.rs", 30u32), ("src/a.rs", 10), ("src/b.rs", 20)];
    let records: Vec<_> = files
        .iter()
        .map(|(file, id)| {
            let item = common::make_item(
                file,
                "widget",
                *id,
                0,
                "Function",
                "fn widget()",
                "Widget doc.",
                codanna::query::Freshness::Fresh,
                0,
                None,
                false,
            );
            codanna::explain::adapter::source::to_generic_record(&item)
        })
        .collect();
    let plan = fluent_grounding::grounded::Plan::new("what is widget", "definition");
    let rank = codanna::explain::adapter::rank::InvestigationRank::default();
    // Confirm the rows really are quality-tied on the legacy stages:
    // stripping the trailing identity encoding must not be assumed, so
    // instead assert the key itself now separates them.
    let keys: Vec<_> = records.iter().map(|r| rank.key(r, &plan)).collect();
    assert_ne!(
        keys[0], keys[1],
        "equal rows must not share an identical key"
    );
    assert_ne!(
        keys[1], keys[2],
        "equal rows must not share an identical key"
    );

    let order_for = |mut pool: Vec<fluent_grounding::grounded::EvidenceRecord>| {
        pool.sort_by(|a, b| {
            rank.key(b, &plan)
                .cmp(&rank.key(a, &plan))
                .then_with(|| rank.advisory_tier(b).cmp(&rank.advisory_tier(a)))
        });
        pool.iter()
            .map(|r| r.citation.key.as_str().to_string())
            .collect::<Vec<_>>()
    };
    let forward = order_for(records.clone());
    let mut reversed = records.clone();
    reversed.reverse();
    let backward = order_for(reversed);
    let mut rotated = records.clone();
    rotated.rotate_left(1);
    let rotated_order = order_for(rotated);
    assert_eq!(forward, backward, "reversed input keeps canonical order");
    assert_eq!(
        forward, rotated_order,
        "rotated input keeps canonical order"
    );
    assert_eq!(
        forward,
        vec![
            "src/a.rs :: widget".to_string(),
            "src/b.rs :: widget".to_string(),
            "src/c.rs :: widget".to_string(),
        ],
        "ties resolve by ascending canonical identity"
    );
}

#[test]
fn omitted_candidates_project_in_canonical_order_regardless_of_assembly_order() {
    let candidate = |file: &str, id: u32| codanna::explain::investigation::Candidate {
        evidence_id: codanna::explain::adapter::source::canonical_evidence_id(file, id),
        citation: format!("{file} :: widget"),
        symbol_id: id,
        kind: "Function".to_string(),
        freshness: "fresh",
        phase: "rank-trim",
        reason: "serving-limit",
    };
    let shuffled = vec![
        candidate("src/c.rs", 30),
        candidate("src/a.rs", 10),
        candidate("src/b.rs", 20),
        candidate("src/a.rs", 5),
    ];
    let mut answer = common::make_answer(
        "conceptual",
        "body\n",
        vec![common::make_item(
            "src/a.rs",
            "widget",
            10,
            0,
            "Function",
            "fn widget()",
            "",
            codanna::query::Freshness::Fresh,
            0,
            None,
            false,
        )],
        Vec::new(),
        Vec::new(),
    );
    answer.investigation.omitted_candidates = shuffled;
    // Production presentation (config defaults carry the compact audit
    // projection): the capped prefix must be canonical even when an
    // answer was assembled out of order.
    let policy = codanna::explain::render::presentation_policy(
        false,
        &codanna::config::PresentationConfig::default(),
    );
    assert!(policy.compact_audit_json, "default presentation is compact");
    let json = codanna::explain::render::render_answer_json_with_policy(&answer, &policy);
    let omitted: Vec<&str> = json["investigation"]["omitted_candidates"]
        .as_array()
        .expect("omitted array")
        .iter()
        .map(|c| c["evidence_id"].as_str().expect("evidence id"))
        .collect();
    let mut sorted = omitted.clone();
    sorted.sort_unstable();
    assert_eq!(omitted, sorted, "omitted audit order is canonical");
    assert_eq!(
        omitted.first().copied(),
        Some("src/a.rs:0000000005"),
        "canonical prefix starts at the smallest identity"
    );
}
