//! Hierarchical documentation tree, preamble capture, and layered search.

use std::collections::HashMap;
use std::sync::Arc;

use codanna::config::Settings;
use codanna::documents::config::{ChunkingConfig, CollectionConfig, DocumentsConfig};
use codanna::documents::{DocumentStore, TreeSearchQuery, parse_markdown};
use codanna::explain::adapter::payload::CodannaPayloadCodec;
use codanna::explain::adapter::prompts::PromptFacts;
use codanna::explain::docs::{
    DocSection, admit_verified_section, admits, admits_section_policy, branch_context_summary,
    collect_tree_candidates, frame_admitted, from_tree_hit_with_workspace, grep_scoped, qualifies,
    required_terms, sections,
};
use codanna::query::classify;
use codanna::vector::VectorDimension;
use tempfile::TempDir;

fn docs_tree_fixture() -> TempDir {
    let root = TempDir::new().expect("tempdir");
    std::fs::create_dir_all(root.path().join("docs")).expect("docs dir");
    std::fs::write(
        root.path().join("docs").join("README.md"),
        "<h1 align=\"center\">Codanna</h1>\n\nWritten in Rust. 15 languages.\n\n# Guide\n\nIntro paragraph.\n\n## Install (macOS, Linux, WSL)\n\nRun the installer script to install the widget.\n\n## Usage\n\nUse the widget after installing.\n",
    )
    .expect("README writes");
    root
}

fn tree_settings(root: &TempDir) -> Settings {
    tree_settings_with_flag(root, false)
}

fn tree_settings_with_flag(root: &TempDir, tree_primary: bool) -> Settings {
    Settings {
        index_path: root.path().join("index"),
        workspace_root: Some(root.path().to_path_buf()),
        documents: DocumentsConfig {
            enabled: true,
            tree_primary,
            collections: HashMap::from([(
                "docs".to_string(),
                CollectionConfig {
                    paths: vec![root.path().join("docs")],
                    patterns: vec!["**/*.md".to_string()],
                    ..Default::default()
                },
            )]),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tree_first_fixture() -> TempDir {
    let root = TempDir::new().expect("tempdir");
    std::fs::create_dir_all(root.path().join("docs")).expect("docs dir");
    let pad = "Padding sentence to keep the chunk above the minimum size threshold. ".repeat(6);
    std::fs::write(
        root.path().join("docs/guide.md"),
        format!(
            "# Widget Guide\n\nWidget guide introduction.\n\n## Initialize Widget\n\nRun the installer to initialize the widget component.\n\n{pad}\n"
        ),
    )
    .expect("guide writes");
    std::fs::write(
        root.path().join("sample.rs"),
        "pub fn parse_input(text: &str) -> usize { text.len() }\n",
    )
    .expect("sample writes");
    root
}

fn index_collection(settings: &Settings) {
    let store_path = settings.index_path.join("documents");
    let mut store = DocumentStore::new(&store_path, VectorDimension::new(4).expect("dimension"))
        .expect("store opens");
    let collection = settings
        .documents
        .collections
        .get("docs")
        .expect("collection");
    store
        .index_collection("docs", collection, &ChunkingConfig::default())
        .expect("index collection");
}

fn build_facade(root: &TempDir, settings: &Settings) -> codanna::indexing::IndexFacade {
    let mut indexer =
        codanna::indexing::IndexFacade::new(Arc::new(settings.clone())).expect("facade builds");
    let sample = root.path().join("sample.rs");
    if sample.exists() {
        indexer
            .index_file(sample.to_str().expect("utf8 path"))
            .expect("index code");
    }
    indexer
}

fn retrieve_docs(
    settings: &Settings,
    indexer: &codanna::indexing::IndexFacade,
    query: &str,
) -> codanna::explain::retrieval::RetrievalBundle {
    let verdict = classify(query);
    codanna::explain::retrieval::retrieve_candidates(indexer, settings, verdict.intent, query, 8)
}

fn snapshot_tree(root: &std::path::Path) -> Vec<(String, Vec<u8>)> {
    fn walk(dir: &std::path::Path, out: &mut Vec<(String, Vec<u8>)>) {
        let mut entries: Vec<_> = std::fs::read_dir(dir)
            .expect("read")
            .filter_map(Result::ok)
            .collect();
        entries.sort_by_key(|entry| entry.path());
        for entry in entries {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, out);
            } else {
                out.push((
                    path.to_string_lossy().to_string(),
                    std::fs::read(&path).expect("read file"),
                ));
            }
        }
    }
    let mut out = Vec::new();
    walk(root, &mut out);
    out
}

fn strip_tree_nodes(store_path: &std::path::Path) {
    let index = tantivy::Index::open_in_dir(store_path.join("tantivy")).expect("open raw index");
    let schema = index.schema();
    let doc_type = schema.get_field("doc_type").expect("doc_type field");
    let mut writer: tantivy::IndexWriter<tantivy::TantivyDocument> =
        index.writer(20_000_000).expect("raw writer");
    writer.delete_term(tantivy::Term::from_field_text(doc_type, "section"));
    writer.delete_term(tantivy::Term::from_field_text(doc_type, "preamble"));
    writer.commit().expect("commit raw delete");
}

#[test]
fn preamble_is_preserved_with_document_title() {
    let root = docs_tree_fixture();
    let body = std::fs::read_to_string(root.path().join("docs/README.md")).expect("read");
    let tree = parse_markdown("docs/README.md", &body);
    assert_eq!(tree.title.as_deref(), Some("Codanna"));
    let preamble = &tree.sections[0];
    assert!(preamble.preamble);
    assert_eq!(preamble.heading, "Codanna");
    assert!(preamble.text.contains("Written in Rust. 15 languages."));
    let install = tree
        .sections
        .iter()
        .find(|section| section.heading.starts_with("Install"))
        .expect("install section");
    assert_eq!(
        install.heading_path,
        vec!["Guide", "Install (macOS, Linux, WSL)"]
    );
    let docs = sections("docs/README.md", &body);
    assert!(
        docs.iter()
            .any(|section| section.heading == "Codanna" && section.text.contains("15 languages")),
        "explain sections share the tree parser: {docs:?}"
    );
}

#[test]
fn live_grep_reaches_readme_preamble_for_language_question() {
    let root = docs_tree_fixture();
    let docs = grep_scoped(
        root.path(),
        None,
        "which programming languages does codanna support",
        3,
    );
    assert!(
        docs.iter().any(|section| {
            section.file == "docs/README.md"
                && section.heading == "Codanna"
                && section.text.contains("15 languages")
        }),
        "preamble answers the language question: {docs:?}"
    );
}

#[test]
fn layered_tree_index_returns_branches_outline_and_live_verified_sections() {
    let root = docs_tree_fixture();
    let settings = tree_settings(&root);
    let store_path = settings.index_path.join("documents");
    let mut store = DocumentStore::new(&store_path, VectorDimension::new(4).expect("dimension"))
        .expect("store opens");
    let collection = settings
        .documents
        .collections
        .get("docs")
        .expect("collection");
    store
        .index_collection("docs", collection, &ChunkingConfig::default())
        .expect("collection indexes");
    let result = store
        .search_tree(&TreeSearchQuery {
            text: "install widget".to_string(),
            collection: Some("docs".to_string()),
            limit: 3,
            ..Default::default()
        })
        .expect("tree search");
    assert_eq!(result.branches.len(), 1, "one document branch: {result:?}");
    let branch = &result.branches[0];
    assert_eq!(branch.collection, "docs");
    assert!(
        branch
            .outline
            .iter()
            .any(|line| line.contains("Guide > Install")),
        "branch carries heading path outline: {:?}",
        branch.outline
    );
    assert!(
        branch
            .matched
            .iter()
            .any(|hit| hit.heading.starts_with("Install") && hit.score > 0.0),
        "matched section ranks: {:?}",
        branch.matched
    );
    let roots = vec![root.path().join("docs")];
    let workspace = root.path();
    let terms = required_terms("how do I install the widget?");
    let hit = branch
        .matched
        .iter()
        .find(|hit| hit.heading.starts_with("Install"))
        .expect("install hit");
    let section = from_tree_hit_with_workspace(hit, &roots, Some(workspace), &terms)
        .expect("tree hit verifies against live bytes");
    assert_eq!(section.file, "docs/README.md");
    assert!(section.heading.starts_with("Install"));
    assert!(section.text.contains("install the widget"));
}

#[test]
fn tree_preamble_hit_verifies_and_serves_read_only() {
    let root = docs_tree_fixture();
    let settings = tree_settings(&root);
    let store_path = settings.index_path.join("documents");
    let mut store = DocumentStore::new(&store_path, VectorDimension::new(4).expect("dimension"))
        .expect("store opens");
    let collection = settings
        .documents
        .collections
        .get("docs")
        .expect("collection");
    store
        .index_collection("docs", collection, &ChunkingConfig::default())
        .expect("collection indexes");
    drop(store);
    let terms = required_terms("which programming languages does codanna support");
    let collections = vec![(
        "docs".to_string(),
        vec![root.path().join("docs").canonicalize().expect("canonical")],
    )];
    let snapshot = |dir: &std::path::Path| -> Vec<(String, Vec<u8>)> {
        fn walk(dir: &std::path::Path, out: &mut Vec<(String, Vec<u8>)>) {
            let mut entries: Vec<_> = std::fs::read_dir(dir)
                .expect("read")
                .filter_map(Result::ok)
                .collect();
            entries.sort_by_key(|entry| entry.path());
            for entry in entries {
                let path = entry.path();
                if path.is_dir() {
                    walk(&path, out);
                } else {
                    out.push((
                        path.to_string_lossy().to_string(),
                        std::fs::read(&path).expect("read file"),
                    ));
                }
            }
        }
        let mut out = Vec::new();
        walk(dir, &mut out);
        out
    };
    let before = snapshot(&settings.index_path);
    let store = DocumentStore::open_existing(&store_path).expect("open existing");
    let candidates = collect_tree_candidates(
        &store,
        &collections,
        Some(root.path()),
        "which programming languages does codanna support",
        &terms,
        3,
    );
    assert!(
        candidates
            .iter()
            .any(|section| section.heading == "Codanna" && section.text.contains("15 languages")),
        "tree candidate serves the preamble: {candidates:?}"
    );
    assert_eq!(
        before,
        snapshot(&settings.index_path),
        "tree reads are read-only"
    );
}

#[test]
fn tree_index_reindex_replaces_sections_without_duplicates() {
    let root = docs_tree_fixture();
    let settings = tree_settings(&root);
    let store_path = settings.index_path.join("documents");
    let mut store = DocumentStore::new(&store_path, VectorDimension::new(4).expect("dimension"))
        .expect("store opens");
    let collection = settings
        .documents
        .collections
        .get("docs")
        .expect("collection");
    store
        .index_collection("docs", collection, &ChunkingConfig::default())
        .expect("index");
    let first = store
        .search_tree(&TreeSearchQuery {
            text: "install widget".to_string(),
            collection: Some("docs".to_string()),
            limit: 3,
            ..Default::default()
        })
        .expect("search");
    assert_eq!(first.branches.len(), 1);
    let path = root.path().join("docs/README.md");
    store
        .reindex_file(&path, &ChunkingConfig::default())
        .expect("reindex");
    let second = store
        .search_tree(&TreeSearchQuery {
            text: "install widget".to_string(),
            collection: Some("docs".to_string()),
            limit: 3,
            ..Default::default()
        })
        .expect("search");
    let install_hits = second.branches[0]
        .matched
        .iter()
        .filter(|hit| hit.heading.starts_with("Install"))
        .count();
    assert_eq!(install_hits, 1, "reindex leaves one canonical section");
}

#[test]
fn document_collection_source_uses_tree_index_for_verified_docs() {
    let root = docs_tree_fixture();
    let settings = Arc::new(tree_settings(&root));
    let store_path = settings.index_path.join("documents");
    let mut store = DocumentStore::new(&store_path, VectorDimension::new(4).expect("dimension"))
        .expect("store opens");
    let collection = settings
        .documents
        .collections
        .get("docs")
        .expect("collection");
    store
        .index_collection("docs", collection, &ChunkingConfig::default())
        .expect("index");
    let source = codanna::explain::adapter::document_source::DocumentCollectionSource::new(
        Arc::clone(&settings),
    );
    let terms = required_terms("which programming languages does codanna support");
    let (sections, gaps) = source.collect(
        "which programming languages does codanna support",
        &terms,
        5,
    );
    assert!(gaps.is_empty(), "present store has no gap: {gaps:?}");
    assert!(
        sections.iter().any(|section| {
            section.file == "docs/README.md"
                && section.heading == "Codanna"
                && section.store_verified
        }),
        "tree-backed collection source serves verified preamble: {sections:?}"
    );
}

#[test]
fn tree_metadata_survives_empty_heading_paths_gracefully() {
    let root = TempDir::new().expect("tempdir");
    let settings = Settings {
        index_path: root.path().join("index"),
        workspace_root: Some(root.path().to_path_buf()),
        ..Default::default()
    };
    let _ = settings;
    let doc = parse_markdown("empty.md", "\n\n");
    assert!(doc.sections.is_empty());
    let doc = parse_markdown("plain.txt", "Only plain text.\n");
    assert_eq!(doc.sections.len(), 1);
    assert_eq!(doc.sections[0].heading, "plain");
}

#[tokio::test(flavor = "multi_thread")]
async fn explain_answers_language_question_from_readme_preamble() {
    let root = docs_tree_fixture();
    let settings = Arc::new(tree_settings(&root));
    let facade = codanna::indexing::IndexFacade::new(Arc::clone(&settings)).expect("facade");
    let question = "which programming languages does codanna support";
    let args = codanna::explain::ExplainArgs {
        query: question.split_whitespace().map(str::to_string).collect(),
        json: true,
        plan_only: false,
        limit: Some(8),
        chat: false,
        trace: false,
        rounds: None,
        round_chars: None,
    };
    let out = codanna::explain::answer_generic_without_vector_precondition(&args, &facade)
        .await
        .expect("answer");
    let codanna::explain::ExplainBody::Json(body) = out.body else {
        panic!("json requested");
    };
    let value: serde_json::Value = serde_json::from_str(&body).expect("json");
    let docs = value["docs"].as_array().expect("docs");
    assert!(
        docs.iter().any(|doc| doc["file"] == "docs/README.md"
            && doc["heading"] == "Codanna"
            && doc["text"].as_str().unwrap_or("").contains("15 languages")),
        "README preamble answers the language question: {value}"
    );
}

#[test]
fn tree_search_returns_deterministic_branch_title_outline_and_matched_order() {
    let root = docs_tree_fixture();
    let settings = tree_settings(&root);
    index_collection(&settings);
    let store =
        DocumentStore::open_existing(settings.index_path.join("documents")).expect("open existing");
    let query = TreeSearchQuery {
        text: "install widget".to_string(),
        collection: Some("docs".to_string()),
        limit: 3,
        ..Default::default()
    };
    let first = store.search_tree(&query).expect("tree search");
    let second = store.search_tree(&query).expect("tree search repeat");
    assert_eq!(first, second, "branch/matched order is deterministic");
    assert_eq!(first.branches.len(), 1);
    let branch = &first.branches[0];
    assert_eq!(branch.title.as_deref(), Some("Codanna"));
    assert_eq!(
        branch.outline,
        vec![
            "Codanna".to_string(),
            "Guide".to_string(),
            "Guide > Install (macOS, Linux, WSL)".to_string(),
            "Guide > Usage".to_string(),
        ]
    );
    let headings: Vec<_> = branch
        .matched
        .iter()
        .map(|hit| hit.heading.as_str())
        .collect();
    assert!(
        headings
            .iter()
            .any(|heading| heading.starts_with("Install")),
        "matched section present: {headings:?}"
    );
    assert!(
        branch
            .matched
            .windows(2)
            .all(|pair| pair[0].score >= pair[1].score),
        "matched sections are best first"
    );
}

#[test]
fn tree_lifecycle_delete_and_rename_leave_no_duplicate_nodes() {
    let root = TempDir::new().expect("tempdir");
    std::fs::create_dir_all(root.path().join("docs")).expect("docs dir");
    let body = "# Guide\n\n## Install Widget\n\nRun the installer to install the widget.\n";
    let path = root.path().join("docs/guide.md");
    std::fs::write(&path, body).expect("write guide");
    let settings = tree_settings(&root);
    let store_path = settings.index_path.join("documents");
    let mut store = DocumentStore::new(&store_path, VectorDimension::new(4).expect("dimension"))
        .expect("store");
    let collection = settings
        .documents
        .collections
        .get("docs")
        .expect("collection");
    store
        .index_collection("docs", collection, &ChunkingConfig::default())
        .expect("index");
    assert_eq!(
        store
            .search_tree(&TreeSearchQuery {
                text: "install widget".to_string(),
                collection: Some("docs".to_string()),
                limit: 3,
                ..Default::default()
            })
            .expect("search")
            .branches
            .len(),
        1
    );
    assert!(store.remove_file(&path).expect("remove"));
    assert!(
        store
            .search_tree(&TreeSearchQuery {
                text: "install widget".to_string(),
                collection: Some("docs".to_string()),
                limit: 3,
                ..Default::default()
            })
            .expect("search after remove")
            .branches
            .is_empty(),
        "delete removes tree nodes"
    );
    let renamed = root.path().join("docs/renamed.md");
    std::fs::write(&renamed, body).expect("write renamed");
    std::fs::remove_file(&path).expect("remove old path");
    store
        .index_collection("docs", collection, &ChunkingConfig::default())
        .expect("reindex renamed");
    let result = store
        .search_tree(&TreeSearchQuery {
            text: "install widget".to_string(),
            collection: Some("docs".to_string()),
            limit: 3,
            ..Default::default()
        })
        .expect("search after rename");
    assert_eq!(result.branches.len(), 1, "one file branch after rename");
    assert_eq!(
        result.branches[0].source_path, renamed,
        "old path nodes are gone and new path owns the branch"
    );
    assert_eq!(
        result.branches[0]
            .matched
            .iter()
            .filter(|hit| hit.heading == "Install Widget")
            .count(),
        1,
        "rename leaves one canonical section"
    );
}

#[test]
fn legacy_chunk_only_store_falls_back_to_flat_lexical_path() {
    let root = TempDir::new().expect("tempdir");
    std::fs::create_dir_all(root.path().join("docs")).expect("docs dir");
    std::fs::write(
        root.path().join("docs/guide.md"),
        "# Scheduling contract\n\nThe scheduling contract runs one step per request.\n",
    )
    .expect("guide writes");
    let settings = tree_settings(&root);
    index_collection(&settings);
    let store_path = settings.index_path.join("documents");
    strip_tree_nodes(&store_path);
    let store = DocumentStore::open_existing(&store_path).expect("reopen legacy store");
    assert!(
        store
            .search_tree(&TreeSearchQuery {
                text: "scheduling contract".to_string(),
                collection: Some("docs".to_string()),
                limit: 3,
                ..Default::default()
            })
            .expect("legacy tree search")
            .branches
            .is_empty(),
        "legacy store has no tree nodes"
    );
    let source = codanna::explain::adapter::document_source::DocumentCollectionSource::new(
        Arc::new(settings),
    );
    let terms = required_terms("scheduling contract");
    let (sections, gaps) = source.collect("scheduling contract", &terms, 5);
    assert!(
        gaps.is_empty(),
        "legacy fallback works without gaps: {gaps:?}"
    );
    assert!(
        sections
            .iter()
            .any(|section| section.heading.contains("Scheduling") && section.store_verified),
        "flat chunk lexical path still serves verified sections: {sections:?}"
    );
}

#[test]
fn shared_admission_truth_table_agrees_across_doc_paths() {
    let terms = required_terms("how do I initialize the widget?");
    let query = "how do I initialize the widget?";
    let base =
        |heading: &str, coverage: usize, heading_hit: bool, heading_focus: f32, text: &str| {
            DocSection {
                heading_path: Vec::new(),
                file: "docs/guide.md".to_string(),
                heading: heading.to_string(),
                start_line: 1,
                end_line: 3,
                total_lines: 3,
                text: text.to_string(),
                truncated: false,
                coverage,
                heading_hit,
                heading_focus,
                store_verified: false,
                branch: None,
            }
        };
    let qualifying = base(
        "Initialize Widget",
        2,
        true,
        1.0,
        "## Initialize Widget\n\nRun the installer to initialize the widget.",
    );
    assert!(admits(&qualifying, &terms));
    assert!(qualifies(&qualifying, &terms));
    assert!(frame_admitted(&qualifying, query, &terms));
    assert!(admits_section_policy(
        qualifying.coverage,
        qualifying.heading_hit,
        qualifying.heading_focus,
        qualifying.store_verified,
        &terms
    ));
    let mut indexed = qualifying.clone();
    assert!(admit_verified_section(&mut indexed, &terms));
    assert!(indexed.store_verified);

    let control = base(
        "Notes",
        1,
        false,
        0.0,
        "## Notes\n\nInitialize once in passing without the object.",
    );
    assert!(!admits(&control, &terms));
    assert!(!qualifies(&control, &terms));
    assert!(!frame_admitted(&control, query, &terms));
    assert!(!admits_section_policy(
        control.coverage,
        control.heading_hit,
        control.heading_focus,
        control.store_verified,
        &terms
    ));
    let mut indexed_control = control.clone();
    assert!(!admit_verified_section(&mut indexed_control, &terms));
    assert!(!indexed_control.store_verified);
}

#[test]
fn tree_primary_default_off_preserves_live_docs_and_empty_branch_state() {
    let root = tree_first_fixture();
    let settings = tree_settings(&root);
    index_collection(&settings);
    let indexer = build_facade(&root, &settings);
    let query = "how do I initialize the widget?";
    let bundle = retrieve_docs(&settings, &indexer, query);
    assert!(!bundle.docs.is_empty(), "live docs serve by default");
    assert!(
        bundle.docs.iter().all(|doc| doc.branch.is_none()),
        "default live docs carry no branch context: {:?}",
        bundle.docs
    );
    assert!(bundle.doc_branches.is_empty());
    assert!(bundle.investigation.document_branches.is_empty());
    let json = serde_json::to_value(&bundle.investigation).expect("investigation json");
    assert!(
        json.get("document_branches").is_none(),
        "empty branch field is omitted from JSON: {json}"
    );
    assert_eq!(
        bundle.docs.len(),
        grep_scoped(root.path(), None, query, 3).len().min(3),
        "flag-off docs match the live grep path"
    );
}

#[test]
fn tree_primary_uses_verified_tree_first_and_skips_live_grep_on_hit() {
    let root = tree_first_fixture();
    let settings = tree_settings_with_flag(&root, true);
    index_collection(&settings);
    // Add a matching live file after indexing: the unified flow serves
    // verified tree candidates first, then merges live-grep candidates
    // (deduped by identity) instead of skipping the live walk on a hit.
    std::fs::write(
        root.path().join("docs/extra.md"),
        "# Extra Guide\n\n## Initialize Widget\n\nRun the installer to initialize the widget component.\n",
    )
    .expect("extra writes");
    let store_before = snapshot_tree(&settings.index_path.join("documents"));
    let indexer = build_facade(&root, &settings);
    let query = "how do I initialize the widget?";
    let bundle = retrieve_docs(&settings, &indexer, query);
    assert!(!bundle.docs.is_empty(), "tree docs serve");
    assert!(
        bundle.docs.iter().any(|doc| doc.file == "docs/extra.md"),
        "live candidates merge after tree candidates: {:?}",
        bundle.docs
    );
    assert!(
        bundle.docs[0].file == "docs/guide.md",
        "verified tree candidates keep the lead: {:?}",
        bundle.docs
    );
    assert!(
        bundle
            .docs
            .iter()
            .filter(|doc| doc.store_verified)
            .all(|doc| doc.branch.is_some()),
        "tree docs are verified with branch context: {:?}",
        bundle.docs
    );
    let branch = bundle.docs[0].branch.as_ref().expect("branch context");
    assert_eq!(branch.title.as_deref(), Some("Widget Guide"));
    assert!(
        branch
            .outline
            .iter()
            .any(|line| line.contains("Widget Guide > Initialize Widget")),
        "outline path carried: {:?}",
        branch.outline
    );
    assert_eq!(bundle.doc_branches.len(), 1);
    assert_eq!(bundle.investigation.document_branches.len(), 1);
    assert_eq!(
        store_before,
        snapshot_tree(&settings.index_path.join("documents")),
        "tree-first reads are read-only"
    );
}

#[test]
fn tree_primary_falls_back_to_live_on_absent_store_and_stale_miss() {
    let root = tree_first_fixture();
    let settings = tree_settings_with_flag(&root, true);
    let indexer = build_facade(&root, &settings);
    let query = "how do I initialize the widget?";
    let absent = retrieve_docs(&settings, &indexer, query);
    assert!(
        !absent.docs.is_empty(),
        "absent store falls back to live grep"
    );
    assert!(absent.docs.iter().all(|doc| doc.branch.is_none()));
    assert!(!settings.index_path.join("documents").exists());

    // Index old bytes, then replace the live file so the stored heading and
    // preview bytes are stale but still match the query lexically.
    let old =
        "# Widget Guide\n\n## Initialize Widget\n\nConfigure the zorblax with the installer.\n";
    std::fs::write(root.path().join("docs/guide.md"), old).expect("old write");
    index_collection(&settings);
    let fresh =
        "# Zorblax Guide\n\n## Configure Zorblax\n\nRun the zorblax setup to configure it.\n";
    std::fs::write(root.path().join("docs/guide.md"), fresh).expect("fresh write");
    let stale_query = "how do I configure the zorblax?";
    let fallback = retrieve_docs(&settings, &indexer, stale_query);
    assert!(
        fallback
            .docs
            .iter()
            .any(|doc| doc.heading == "Configure Zorblax" && doc.branch.is_none()),
        "stale tree miss falls back to live grep: {:?}",
        fallback.docs
    );
}

#[test]
fn tree_primary_declines_out_of_scope_branches_and_keeps_live_scope() {
    let root = tree_first_fixture();
    let settings = tree_settings_with_flag(&root, true);
    index_collection(&settings);
    let other = root.path().join("other");
    std::fs::create_dir_all(&other).expect("other dir");
    std::fs::copy(root.path().join("docs/guide.md"), other.join("guide.md")).expect("copy doc");
    let mut narrowed = settings.clone();
    narrowed.documents.collections.insert(
        "docs".to_string(),
        CollectionConfig {
            paths: vec![other.clone()],
            patterns: vec!["**/*.md".to_string()],
            ..Default::default()
        },
    );
    let indexer = build_facade(&root, &narrowed);
    let query = "how do I initialize the widget?";
    let bundle = retrieve_docs(&narrowed, &indexer, query);
    assert!(
        bundle.docs.iter().all(|doc| doc.file.starts_with("other/")),
        "stored out-of-scope branch declines; live scope serves: {:?}",
        bundle.docs
    );
    assert!(bundle.docs.iter().all(|doc| doc.branch.is_none()));
}

#[test]
fn tree_primary_invalid_store_names_gap_without_writing() {
    let root = tree_first_fixture();
    let settings = tree_settings_with_flag(&root, true);
    let store_path = settings.index_path.join("documents");
    std::fs::create_dir_all(store_path.join("tantivy")).expect("fake store dir");
    std::fs::write(store_path.join("tantivy/meta.json"), b"not-json").expect("bad meta");
    let before_store = snapshot_tree(&store_path);
    let indexer = build_facade(&root, &settings);
    let query = "how do I initialize the widget?";
    let bundle = retrieve_docs(&settings, &indexer, query);
    assert!(!bundle.docs.is_empty(), "live grep still serves");
    assert!(
        bundle
            .doc_gaps
            .iter()
            .any(|gap| gap.kind == "docs-index-unavailable"),
        "corrupt store names its gap: {:?}",
        bundle.doc_gaps
    );
    assert_eq!(
        before_store,
        snapshot_tree(&store_path),
        "invalid store is never modified on read"
    );
}

#[test]
fn tree_primary_preserves_document_path_and_exact_routes_by_default() {
    let root = tree_first_fixture();
    let settings = tree_settings_with_flag(&root, true);
    index_collection(&settings);
    let indexer = build_facade(&root, &settings);
    let literal = retrieve_docs(&settings, &indexer, "docs/guide.md");
    assert_eq!(literal.facts.scope, "document");
    assert!(
        literal
            .docs
            .iter()
            .any(|doc| doc.heading == "Initialize Widget" && doc.branch.is_none()),
        "document path route serves live sections unchanged: {:?}",
        literal.docs
    );
    assert!(literal.doc_branches.is_empty());
    let exact = retrieve_docs(&settings, &indexer, "parse_input");
    assert!(
        exact.docs.is_empty(),
        "exact symbol lookups stay off the docs tree route: {:?}",
        exact.docs
    );
}

#[test]
fn branch_context_round_trips_payload_and_prompt_additively() {
    let branch = codanna::documents::tree::DocBranchContext {
        file: "docs/guide.md".to_string(),
        title: Some("Widget Guide".to_string()),
        outline: vec![
            "Widget Guide".to_string(),
            "Widget Guide > Initialize Widget".to_string(),
        ],
        matched: vec!["Widget Guide > Initialize Widget".to_string()],
    };
    let plain = DocSection {
        heading_path: Vec::new(),
        file: "docs/guide.md".to_string(),
        heading: "Initialize Widget".to_string(),
        start_line: 1,
        end_line: 3,
        total_lines: 3,
        text: "## Initialize Widget\n\nRun the installer.".to_string(),
        truncated: false,
        coverage: 1,
        heading_hit: true,
        heading_focus: 1.0,
        store_verified: false,
        branch: None,
    };
    let plain_json = CodannaPayloadCodec::encode_doc(&plain);
    assert!(
        plain_json.get("branch").is_none(),
        "default doc payload omits branch: {plain_json}"
    );
    let mut old_shape = plain_json.clone();
    old_shape.as_object_mut().expect("object").remove("branch");
    assert!(
        CodannaPayloadCodec::decode_doc(&old_shape).is_some(),
        "old payloads without branch still decode"
    );
    let mut branched = plain.clone();
    branched.branch = Some(branch.clone());
    let encoded = CodannaPayloadCodec::encode_doc(&branched);
    assert!(encoded["branch"]["outline"][1] == "Widget Guide > Initialize Widget");
    let decoded = CodannaPayloadCodec::decode_doc(&encoded).expect("decode branched");
    assert_eq!(decoded.branch.as_ref(), Some(&branch));

    let summary = branch_context_summary(std::slice::from_ref(&branch)).expect("summary");
    assert!(summary.contains("docs/guide.md"));
    assert!(summary.contains("Widget Guide > Initialize Widget"));
    assert!(branch_context_summary(&[]).is_none());
    let mut huge = branch.clone();
    huge.outline = (0..50).map(|i| format!("Heading {i}")).collect();
    let bounded = branch_context_summary(&vec![huge; 10]).expect("bounded");
    assert!(
        bounded.chars().count() <= 320,
        "summary is bounded: {bounded}"
    );

    use fluent_llm::chat_transport::{AttributionPresentation, WitnessCategory};
    let make_facts = || {
        PromptFacts::new(
            "q".to_string(),
            "conceptual".to_string(),
            "none".to_string(),
            "general".to_string(),
        )
    };
    let synthesis_user = |facts: &PromptFacts| -> String {
        let messages = facts.synthesis_presentation().compose(&[
            (WitnessCategory::Evidence, "evidence".to_string()),
            (WitnessCategory::Docs, "doc".to_string()),
        ]);
        messages[1].content.clone()
    };
    let interpret_user = |facts: &PromptFacts| -> String {
        let messages = facts
            .interpret_presentation()
            .compose(&[(WitnessCategory::Context, "ctx".to_string())]);
        messages[1].content.clone()
    };
    let baseline = synthesis_user(&make_facts());
    let empty_facts = make_facts().with_branch_context("   ");
    assert_eq!(
        baseline,
        synthesis_user(&empty_facts),
        "empty branch context leaves prompt bytes unchanged"
    );
    let facts = make_facts().with_branch_context(summary.clone());
    let prompt = synthesis_user(&facts);
    assert!(prompt.contains("Branches:"));
    assert!(prompt.contains("Widget Guide > Initialize Widget"));
    assert!(interpret_user(&facts).contains("Branches:"));
}

#[test]
fn docs_tree_labeled_fixture_measures_precision_recall_controls_and_read_only() {
    let raw = include_str!("fixtures/docs_tree_v1.json");
    let fixture: serde_json::Value = serde_json::from_str(raw).expect("fixture parses");
    assert_eq!(fixture["version"], 1);
    let root = TempDir::new().expect("tempdir");
    for (relative, body) in fixture["corpus"].as_object().expect("corpus") {
        let path = root.path().join(relative);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("mkdir");
        }
        std::fs::write(path, body.as_str().expect("file body")).expect("write corpus file");
    }
    let settings = tree_settings_with_flag(&root, true);
    index_collection(&settings);
    let indexer = build_facade(&root, &settings);
    let before = snapshot_tree(&settings.index_path);
    let cases = fixture["cases"].as_array().expect("cases");
    let mut positives = 0usize;
    let mut positive_hits = 0usize;
    let mut served_relevant = 0usize;
    let mut served_docs = 0usize;
    let mut control_fires = 0usize;
    for case in cases {
        let id = case["id"].as_str().unwrap();
        let query = case["query"].as_str().unwrap();
        let expected_files: Vec<&str> = case["expected_files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let expected_headings: Vec<&str> = case["expected_headings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let control = case["control"].as_bool().unwrap();
        let bundle = retrieve_docs(&settings, &indexer, query);
        let relevant: Vec<_> = bundle
            .docs
            .iter()
            .filter(|doc| expected_files.contains(&doc.file.as_str()))
            .collect();
        let expected_hit = bundle.docs.iter().any(|doc| {
            expected_files.contains(&doc.file.as_str())
                && (expected_headings.is_empty()
                    || expected_headings.contains(&doc.heading.as_str()))
        });
        if control {
            if !bundle.docs.is_empty() {
                control_fires += 1;
                eprintln!(
                    "control fire {id} query={query:?}: {:?}",
                    bundle
                        .docs
                        .iter()
                        .map(|doc| (doc.file.as_str(), doc.heading.as_str()))
                        .collect::<Vec<_>>()
                );
            }
        } else {
            positives += 1;
            served_docs += bundle.docs.len();
            served_relevant += relevant.len();
            if expected_hit {
                positive_hits += 1;
            } else {
                eprintln!(
                    "positive miss {id} query={query:?}: {:?}",
                    bundle
                        .docs
                        .iter()
                        .map(|doc| (doc.file.as_str(), doc.heading.as_str()))
                        .collect::<Vec<_>>()
                );
            }
        }
    }
    let precision = served_relevant as f32 / served_docs.max(1) as f32;
    let recall = positive_hits as f32 / positives.max(1) as f32;
    eprintln!(
        "docs tree fixture: precision={precision:.3} recall={recall:.3} control_fires={control_fires} served={served_docs} relevant={served_relevant}"
    );
    assert_eq!(positive_hits, positives, "all authored docs positives hit");
    assert_eq!(control_fires, 0, "no docs control may fire");
    assert!(precision >= 0.9, "served docs stay on-topic: {precision}");
    assert_eq!(
        before,
        snapshot_tree(&settings.index_path),
        "tree-first docs queries are read-only"
    );
}

#[test]
fn doc_expansion_admission_requires_content_coverage_and_ancestor_match() {
    use codanna::explain::docs::{
        DocExpansionFacts, admits_section_policy_with_expansion, admits_with_expansion,
        doc_expansion_admitted, doc_expansion_facts, qualifies_with_expansion,
        sibling_sections_under_parent,
    };
    let terms = vec![
        "install".to_string(),
        "macos".to_string(),
        "ways".to_string(),
    ];
    let seed = DocSection {
        heading_path: vec![
            "Guide".to_string(),
            "Install".to_string(),
            "Or via Homebrew".to_string(),
        ],
        file: "docs/README.md".to_string(),
        heading: "Or via Homebrew".to_string(),
        start_line: 10,
        end_line: 12,
        total_lines: 3,
        text: "### Or via Homebrew\n\nbrew install codanna".to_string(),
        truncated: false,
        coverage: 1,
        heading_hit: false,
        heading_focus: 0.0,
        store_verified: false,
        branch: None,
    };
    let facts = doc_expansion_facts(&seed, &terms);
    assert_eq!(facts.content_terms, 2, "frame term stripped: {facts:?}");
    assert!(facts.ancestor_hit, "parent path names install: {facts:?}");
    assert_eq!(facts.content_coverage, 1, "content coverage counted once");
    assert!(doc_expansion_admitted(&facts));
    let query = "what are the ways to install this on macOS?";
    assert!(!admits_with_expansion(&seed, query, &terms, false));
    assert!(!qualifies_with_expansion(&seed, &terms, false));
    assert!(admits_with_expansion(&seed, query, &terms, true));
    assert!(qualifies_with_expansion(&seed, &terms, true));
    assert!(admits_section_policy_with_expansion(&seed, &terms, true));
    assert!(!admits_section_policy_with_expansion(&seed, &terms, false));

    // No ancestor path term: expansion never admits.
    let control = DocSection {
        heading_path: vec![
            "Guide".to_string(),
            "Usage".to_string(),
            "Or via Homebrew".to_string(),
        ],
        ..seed.clone()
    };
    let control_facts = doc_expansion_facts(&control, &terms);
    assert!(!control_facts.ancestor_hit);
    assert!(!admits_with_expansion(&control, query, &terms, true));
    assert!(!qualifies_with_expansion(&control, &terms, true));
    // Single content term or frame-only terms never expand.
    assert!(!doc_expansion_admitted(&DocExpansionFacts {
        content_terms: 1,
        content_coverage: 1,
        heading_hit: true,
        ancestor_hit: true,
    }));
    let frame_only = doc_expansion_facts(&seed, &["ways".to_string(), "steps".to_string()]);
    assert_eq!(frame_only.content_terms, 0);
    assert!(!doc_expansion_admitted(&frame_only));

    // Sibling selection is bounded, same-parent, deduplicated, deterministic.
    let body = "# Guide\n\n## Install\n\n### Install (macOS, Linux, WSL)\n\nRun installer.\n\n### Or via Homebrew\n\nbrew install codanna\n\n### Or via Nix\n\nnix run codanna\n\n### Requirements\n\nmacOS Apple Silicon.\n";
    let all: Vec<DocSection> = sections("docs/README.md", body)
        .into_iter()
        .map(|section| codanna::explain::docs::frame_scored_section(&section, &terms))
        .collect();
    let install = all
        .iter()
        .find(|section| section.heading.contains("Install (macOS"))
        .expect("seed");
    let siblings = sibling_sections_under_parent(
        install,
        &all,
        &terms,
        codanna::explain::docs::EXPLAIN_DOC_SIBLING_LIMIT,
    );
    assert_eq!(
        siblings.len(),
        codanna::explain::docs::EXPLAIN_DOC_SIBLING_LIMIT
    );
    assert!(
        siblings
            .iter()
            .all(|doc| doc.identity_key() != install.identity_key()
                && doc.heading_path[..doc.heading_path.len() - 1]
                    == ["Guide".to_string(), "Install".to_string()])
    );
    let again = sibling_sections_under_parent(
        install,
        &all,
        &terms,
        codanna::explain::docs::EXPLAIN_DOC_SIBLING_LIMIT,
    );
    assert_eq!(
        siblings
            .iter()
            .map(DocSection::identity_key)
            .collect::<Vec<_>>(),
        again
            .iter()
            .map(DocSection::identity_key)
            .collect::<Vec<_>>()
    );
    assert!(
        sibling_sections_under_parent(install, &all, &terms, 0).is_empty(),
        "zero bound yields no siblings"
    );
}
