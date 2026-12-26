//! Hermetic tests for the bounded read-only indexed-document fallback in
//! explain: held-out documentation tree, live verification, admission,
//! and the must-not-fire controls.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use codanna::config::Settings;
use codanna::documents::DocumentStore;
use codanna::documents::config::{ChunkingConfig, CollectionConfig, DocumentsConfig};
use codanna::explain::docs::{DocSection, admits_store_direct, required_terms};
use codanna::explain::retrieval::retrieve_candidates;
use codanna::indexing::IndexFacade;
use codanna::query::classify;
use codanna::vector::VectorDimension;
use tempfile::TempDir;

fn docs_fixture(docs: &[(&str, &str)], code: &str) -> TempDir {
    let root = TempDir::new().expect("tempdir");
    std::fs::create_dir_all(root.path().join("docs")).expect("docs dir");
    for (name, body) in docs {
        let path = root.path().join("docs").join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("mkdir");
        }
        std::fs::write(path, body).expect("write doc");
    }
    std::fs::write(root.path().join("sample.rs"), code).expect("write code");
    root
}

fn settings_for(root: &TempDir, store_fallback: bool) -> Settings {
    let docs_path = root.path().join("docs");
    Settings {
        index_path: root.path().join("index"),
        workspace_root: Some(root.path().to_path_buf()),
        documents: DocumentsConfig {
            enabled: true,
            store_fallback,
            collections: HashMap::from([(
                "docs".to_string(),
                CollectionConfig {
                    paths: vec![docs_path],
                    patterns: vec!["**/*.md".to_string()],
                    ..Default::default()
                },
            )]),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn build_store(settings: &Settings) {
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

fn build_index(root: &TempDir, settings: &Settings) -> IndexFacade {
    let mut indexer = IndexFacade::new(Arc::new(settings.clone())).expect("facade builds");
    indexer
        .index_file(root.path().join("sample.rs").to_str().expect("utf8 path"))
        .expect("index code");
    indexer
}

fn padded(body: &str) -> String {
    let pad = "Padding sentence to keep the chunk above the minimum size threshold. ".repeat(6);
    format!("{body}\n\n{pad}\n")
}

fn doc_evidence(
    settings: &Settings,
    indexer: &IndexFacade,
    query: &str,
) -> Vec<codanna::explain::docs::DocSection> {
    let verdict = classify(query);
    retrieve_candidates(indexer, settings, verdict.intent, query, 8).docs
}

#[test]
fn store_direct_admission_requires_action_and_object() {
    let section = DocSection {
        heading_path: Vec::new(),
        file: "guide.md".to_string(),
        heading: "Initialize (Northwind, Contoso)".to_string(),
        start_line: 1,
        end_line: 6,
        total_lines: 6,
        text: "# Initialize (Northwind, Contoso)\n\n```bash\ncurl https://init.example.test/widget | sh\n```"
            .to_string(),
        truncated: false,
        coverage: 2,
        heading_hit: true,
        heading_focus: 1.0 / 3.0,
        store_verified: false,
        branch: None,
    };
    // Paraphrase frame noun ignored; action + object are grounded.
    let paraphrase = required_terms("what are the ways to initialize the widget?");
    assert!(admits_store_direct(&section, &paraphrase));

    // Missing object term declines even when the action is in the heading.
    let missing_object = required_terms("what are the ways to initialize the gadget?");
    assert!(!admits_store_direct(&section, &missing_object));

    // Category heading with full body grounds multi-term requirements.
    let category = DocSection {
        heading_path: Vec::new(),
        file: "guide.md".to_string(),
        heading: "Integration".to_string(),
        start_line: 1,
        end_line: 4,
        total_lines: 4,
        text: "# Integration\n\nAdd the client to your editor.".to_string(),
        truncated: false,
        coverage: 2,
        heading_hit: false,
        heading_focus: 0.0,
        store_verified: false,
        branch: None,
    };
    assert!(admits_store_direct(
        &category,
        &required_terms("how do I add this to the editor?")
    ));

    // A single ungrounded term or whole-query miss declines.
    assert!(!admits_store_direct(
        &category,
        &required_terms("xyzzy qqqqq")
    ));

    // A single-term requirement not in the heading needs more than a
    // coincidental body mention under an unrelated category heading.
    let single = DocSection {
        heading_path: Vec::new(),
        file: "guide.md".to_string(),
        heading: "Notes".to_string(),
        start_line: 1,
        end_line: 3,
        total_lines: 3,
        text: "# Notes\n\nMention initialize once in passing.".to_string(),
        truncated: false,
        coverage: 1,
        heading_hit: false,
        heading_focus: 0.0,
        store_verified: false,
        branch: None,
    };
    assert!(!admits_store_direct(&single, &required_terms("initialize")));
}

#[test]
fn indexed_fallback_stays_off_when_disabled() {
    let doc = padded(
        "# Widget guide\n\n## Initialize (Northwind, Contoso)\n\nRun `curl https://init.example.test/widget | sh` to initialize the widget.\n",
    );
    let root = docs_fixture(
        &[("guide.md", &doc)],
        "pub fn parse_input(text: &str) -> usize { text.len() }\n",
    );
    let settings = settings_for(&root, false);
    build_store(&settings);
    let indexer = build_index(&root, &settings);
    let query = "what are the ways to initialize the widget?";
    let evidence = doc_evidence(&settings, &indexer, query);
    assert!(
        evidence.iter().all(|section| !section.store_verified),
        "disabled index fallback never marks a section store-verified: {:?}",
        evidence
    );
}

#[test]
fn indexed_fallback_skips_absent_and_invalid_stores_without_creating() {
    let doc = padded(
        "# Widget guide\n\n## Initialize (Northwind, Contoso)\n\nRun `curl https://init.example.test/widget | sh` to initialize the widget.\n",
    );
    let root = docs_fixture(
        &[("guide.md", &doc)],
        "pub fn parse_input(text: &str) -> usize { text.len() }\n",
    );
    let settings = settings_for(&root, true);
    let store_path: PathBuf = settings.index_path.join("documents");
    let indexer = build_index(&root, &settings);
    let query = "what are the ways to initialize the widget?";
    let evidence = doc_evidence(&settings, &indexer, query);
    assert!(
        evidence.iter().all(|section| !section.store_verified),
        "missing store declines without claiming store verification: {:?}",
        evidence
    );
    assert!(!store_path.exists(), "missing store is never created");

    // An invalid store shape declines cleanly and still creates nothing.
    std::fs::create_dir_all(store_path.join("tantivy")).expect("fake store dir");
    std::fs::write(store_path.join("tantivy").join("meta.json"), b"not-json").expect("bad meta");
    let evidence = doc_evidence(&settings, &indexer, query);
    assert!(
        evidence.iter().all(|section| !section.store_verified),
        "invalid store declines without claiming store verification: {:?}",
        evidence
    );
}

#[test]
fn indexed_fallback_does_not_fire_for_exact_or_location_lookups() {
    let doc = padded(
        "# Widget guide\n\n## Initialize (Northwind, Contoso)\n\nRun `curl https://init.example.test/widget | sh` to initialize the widget.\n",
    );
    let root = docs_fixture(
        &[("guide.md", &doc)],
        "pub fn parse_input(text: &str) -> usize { text.len() }\n",
    );
    let settings = settings_for(&root, true);
    build_store(&settings);
    let indexer = build_index(&root, &settings);
    // A literal documentation path is the documented document route and
    // serves live sections without claiming index fallback.
    let literal = doc_evidence(&settings, &indexer, "docs/guide.md");
    assert!(
        !literal.is_empty(),
        "literal document path serves live sections"
    );
    assert!(literal.iter().all(|section| !section.store_verified));
    assert!(
        literal
            .iter()
            .any(|section| section.heading.contains("Initialize"))
    );
    for query in [
        "parse_input",
        "what is parse_input?",
        "where is the widget initializer defined?",
        "which module initializes the widget?",
        "who calls parse_input?",
    ] {
        let evidence = doc_evidence(&settings, &indexer, query);
        assert!(
            evidence.is_empty(),
            "must not fire for {query:?}: {:?}",
            evidence
        );
    }
}

#[test]
fn indexed_fallback_does_not_answer_unsupported_or_ungrounded_asks() {
    let doc = padded(
        "# Guide\n\n## Integration\n\nAdd the client to any editor through the extension folder.\n\n## Initialize (Northwind, Contoso)\n\nRun `curl https://init.example.test/widget | sh` to initialize the widget.\n",
    );
    let root = docs_fixture(
        &[("guide.md", &doc)],
        "pub fn parse_input(text: &str) -> usize { text.len() }\n",
    );
    let settings = settings_for(&root, true);
    build_store(&settings);
    let indexer = build_index(&root, &settings);
    for query in [
        "how do I connect this to Slack?",
        "how do I configure the zorblax?",
        "how do I fribble flux?",
    ] {
        let evidence = doc_evidence(&settings, &indexer, query);
        assert!(
            evidence.is_empty(),
            "must not admit for {query:?}: {:?}",
            evidence
        );
    }
}

#[test]
fn indexed_fallback_skips_stale_and_out_of_scope_sections() {
    let doc = padded(
        "# Widget guide\n\n## Initialize (Northwind, Contoso)\n\nRun `curl https://init.example.test/widget | sh` to initialize the widget.\n",
    );
    let root = docs_fixture(
        &[("guide.md", &doc)],
        "pub fn parse_input(text: &str) -> usize { text.len() }\n",
    );
    let settings = settings_for(&root, true);
    build_store(&settings);
    // Move the configured collection outside the indexed file's scope.
    let other = root.path().join("other");
    std::fs::create_dir_all(&other).expect("other dir");
    std::fs::write(other.join("guide.md"), &doc).expect("other doc");
    let mut narrowed = settings.clone();
    narrowed.documents.collections.insert(
        "docs".to_string(),
        CollectionConfig {
            paths: vec![other.clone()],
            patterns: vec!["**/*.md".to_string()],
            ..Default::default()
        },
    );
    let indexer = build_index(&root, &narrowed);
    let query = "what are the ways to initialize the widget?";
    let evidence = doc_evidence(&narrowed, &indexer, query);
    assert!(
        evidence
            .iter()
            .all(|section| !section.file.starts_with("docs/")),
        "out-of-scope indexed hit from the old collection root never serves: {:?}",
        evidence
    );
    assert!(
        evidence
            .iter()
            .all(|section| section.file.starts_with("other/")),
        "only live sections from the configured root may serve: {:?}",
        evidence
    );
}

fn snapshot_dir(dir: &std::path::Path) -> Vec<(String, Vec<u8>)> {
    fn walk(dir: &std::path::Path, out: &mut Vec<(String, Vec<u8>)>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<_> = entries.filter_map(Result::ok).collect();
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
}

fn bundle_for(
    settings: &Settings,
    indexer: &IndexFacade,
    query: &str,
) -> codanna::explain::retrieval::RetrievalBundle {
    let verdict = classify(query);
    retrieve_candidates(indexer, settings, verdict.intent, query, 8)
}

fn tree_doc_fixture() -> (TempDir, String) {
    let pad = "Padding sentence to keep the chunk above the minimum size threshold. ".repeat(6);
    let doc = format!(
        "# Widget Guide\n\nWidget guide introduction.\n\n## Initialize Widget\n\nRun the installer to initialize the widget component.\n\n{pad}\n"
    );
    let root = docs_fixture(
        &[("guide.md", &doc)],
        "pub fn parse_input(text: &str) -> usize { text.len() }\n",
    );
    (root, doc)
}

#[test]
fn explain_tree_candidates_gate_prefers_verified_store_and_stays_read_only() {
    let (root, _doc) = tree_doc_fixture();
    let mut off = settings_for(&root, false);
    off.documents.tree_primary = false;
    let indexer = build_index(&root, &off);
    // Gate off leaves the legacy live grep path with no store verification.
    let query = "how do I initialize the widget?";
    let off_docs = doc_evidence(&off, &indexer, query);
    assert!(
        !off_docs.is_empty() && off_docs.iter().all(|doc| !doc.store_verified),
        "gate off uses live docs only: {off_docs:?}"
    );
    assert!(off_docs.iter().all(|doc| doc.branch.is_none()));

    // Index an existing store, then add an unindexed live doc: the
    // unified tree path serves verified store candidates merged with
    // live-grep candidates (deduped by section identity), instead of
    // preempting live grep with the tree result alone.
    build_store(&off);
    std::fs::write(
        root.path().join("docs/extra.md"),
        "# Extra Guide\n\n## Initialize Widget\n\nRun the installer to initialize the widget component.\n",
    )
    .expect("extra doc");
    let mut on = off.clone();
    on.documents.explain_tree_candidates = true;
    let store_path = on.index_path.join("documents");
    let before = snapshot_dir(&store_path);
    let bundle = bundle_for(&on, &indexer, query);
    assert!(!bundle.docs.is_empty(), "gated store candidates serve");
    assert!(
        bundle
            .docs
            .iter()
            .any(|doc| doc.file == "docs/guide.md" && doc.store_verified),
        "verified indexed candidates serve first: {:?}",
        bundle.docs
    );
    assert!(
        bundle
            .docs
            .iter()
            .any(|doc| doc.file == "docs/extra.md" && !doc.store_verified),
        "live-grep candidates merge in instead of being preempted: {:?}",
        bundle.docs
    );
    let identities: std::collections::HashSet<String> =
        bundle.docs.iter().map(|doc| doc.identity_key()).collect();
    assert_eq!(
        identities.len(),
        bundle.docs.len(),
        "merged docs deduplicated"
    );
    assert!(
        bundle
            .docs
            .iter()
            .filter(|doc| doc.store_verified)
            .all(|doc| doc.branch.is_some()),
        "tree candidates carry branch context: {:?}",
        bundle.docs
    );
    assert_eq!(
        before,
        snapshot_dir(&store_path),
        "gated candidate reads never mutate the store"
    );

    // Canonical tree_primary selects the same unified flow as its
    // deprecated alias: identical merged candidates either way.
    let mut legacy_tree = on.clone();
    legacy_tree.documents.explain_tree_candidates = false;
    legacy_tree.documents.tree_primary = true;
    let legacy_docs = doc_evidence(&legacy_tree, &indexer, query);
    assert_eq!(
        legacy_docs
            .iter()
            .map(|doc| doc.identity_key())
            .collect::<Vec<_>>(),
        bundle
            .docs
            .iter()
            .map(|doc| doc.identity_key())
            .collect::<Vec<_>>(),
        "tree_primary and its alias select one unified flow: {legacy_docs:?}"
    );
}

#[test]
fn explain_tree_candidates_gate_falls_back_live_on_absent_or_invalid_store() {
    let (root, _doc) = tree_doc_fixture();
    let mut settings = settings_for(&root, false);
    settings.documents.explain_tree_candidates = true;
    let indexer = build_index(&root, &settings);
    let query = "how do I initialize the widget?";
    let absent = bundle_for(&settings, &indexer, query);
    assert!(
        !absent.docs.is_empty(),
        "absent store falls back to live grep"
    );
    assert!(absent.docs.iter().all(|doc| !doc.store_verified));
    assert!(
        absent
            .doc_gaps
            .iter()
            .all(|gap| gap.kind != "docs-index-unavailable" && gap.kind != "docs-index-stale"),
        "absent store did not fail an attempted path: {:?}",
        absent.doc_gaps
    );
    assert!(!settings.index_path.join("documents").exists());

    let store_path = settings.index_path.join("documents");
    std::fs::create_dir_all(store_path.join("tantivy")).expect("fake store dir");
    std::fs::write(store_path.join("tantivy/meta.json"), b"not-json").expect("bad meta");
    let before = snapshot_dir(&store_path);
    let invalid = bundle_for(&settings, &indexer, query);
    assert!(!invalid.docs.is_empty(), "invalid store falls back live");
    assert!(
        invalid
            .doc_gaps
            .iter()
            .any(|gap| gap.kind == "docs-index-unavailable"),
        "attempted invalid store names its gap: {:?}",
        invalid.doc_gaps
    );
    assert_eq!(
        before,
        snapshot_dir(&store_path),
        "invalid store is not modified on read"
    );
}

#[test]
fn explain_tree_candidates_gate_refuses_stale_and_out_of_scope_previews() {
    let (root, _doc) = tree_doc_fixture();
    let mut settings = settings_for(&root, false);
    settings.documents.explain_tree_candidates = true;
    // Index the original guide, then replace live bytes so the stored
    // heading anchor no longer exists anywhere in the file.
    build_store(&settings);
    let guide = root.path().join("docs/guide.md");
    std::fs::write(
        &guide,
        "# Zorblax Guide\n\n## Initialize Zorblax\n\nRun the zorblax setup.\n",
    )
    .expect("fresh bytes");
    let indexer = build_index(&root, &settings);
    let query = "how do I initialize the widget?";
    let stale = bundle_for(&settings, &indexer, query);
    assert!(
        stale
            .docs
            .iter()
            .all(
                |doc| doc.heading != "Initialize Widget" && doc.file != "docs/guide.md"
                    || doc.text.contains("zorblax")
            ),
        "stale stored heading never serves unverified: {:?}",
        stale.docs
    );
    assert!(
        stale
            .doc_gaps
            .iter()
            .any(|gap| gap.kind == "docs-index-stale"),
        "attempted stale candidate path names its gap: {:?}",
        stale.doc_gaps
    );

    // Out-of-scope stored differ: narrow the configured collection to
    // another directory and keep the old store; stored old-root hits decline.
    let (scope_root, doc) = tree_doc_fixture();
    let scoped_settings = settings_for(&scope_root, false);
    build_store(&scoped_settings);
    let other = scope_root.path().join("other");
    std::fs::create_dir_all(&other).expect("other dir");
    std::fs::write(other.join("guide.md"), &doc).expect("other doc");
    let mut narrowed = settings_for(&scope_root, false);
    narrowed.documents.explain_tree_candidates = true;
    narrowed.documents.collections.insert(
        "docs".to_string(),
        CollectionConfig {
            paths: vec![other],
            patterns: vec!["**/*.md".to_string()],
            ..Default::default()
        },
    );
    let scoped_indexer = build_index(&scope_root, &narrowed);
    let scoped = bundle_for(
        &narrowed,
        &scoped_indexer,
        "how do I initialize the widget?",
    );
    assert!(
        !scoped.docs.is_empty() && scoped.docs.iter().all(|doc| doc.file.starts_with("other/")),
        "out-of-scope stored previews decline; live configured scope serves: {:?}",
        scoped.docs
    );
    assert!(
        scoped
            .doc_gaps
            .iter()
            .all(|gap| gap.kind != "docs-index-unavailable"),
        "out-of-scope fallback is not a missing-index fault: {:?}",
        scoped.doc_gaps
    );
}

#[test]
fn explain_section_expansion_gate_adds_bounded_sibling_alternatives() {
    use codanna::explain::docs::{
        EXPLAIN_DOC_ROWS, EXPLAIN_DOC_SIBLING_LIMIT, grep_scoped_with_gate,
    };
    let root = TempDir::new().expect("tempdir");
    std::fs::create_dir_all(root.path().join("docs")).expect("docs dir");
    std::fs::write(
        root.path().join("docs/README.md"),
        "# Guide\n\nIntro.\n\n## Install\n\n### Install (macOS, Linux, WSL)\n\nRun the installer script.\n\n### Or via Homebrew\n\nbrew install codanna\n\n### Or via Nix\n\nnix run github:bartolli/codanna\n\n### Requirements\n\nmacOS Apple Silicon, Linux glibc, Rust 1.95+.\n",
    )
    .expect("readme writes");
    let query = "how do I install this on macOS?";
    let off = grep_scoped_with_gate(root.path(), None, query, EXPLAIN_DOC_ROWS, false);
    let on = grep_scoped_with_gate(root.path(), None, query, EXPLAIN_DOC_ROWS, true);
    assert!(
        off.iter().any(|doc| doc.heading.contains("Install")),
        "legacy admission serves the install heading: {off:?}"
    );
    assert!(
        !off.iter().any(|doc| doc.heading.contains("Homebrew")),
        "gate off never expands siblings: {off:?}"
    );
    assert!(
        on.len() <= EXPLAIN_DOC_ROWS,
        "doc row cap holds: {}",
        on.len()
    );
    assert!(
        on.len() >= 2,
        "bounded sibling expansion adds alternatives: {on:?}"
    );
    assert!(
        on.iter().any(|doc| doc.heading.contains("Homebrew")
            || doc.heading.contains("Nix")
            || doc.heading.contains("Requirements")),
        "sibling alternative surfaced: {on:?}"
    );
    let identities: std::collections::HashSet<String> =
        on.iter().map(|doc| doc.identity_key()).collect();
    assert_eq!(
        identities.len(),
        on.len(),
        "sibling identities deduplicated"
    );
    assert!(
        on.iter().all(|doc| doc.heading_path.len() >= 2
            && doc.heading_path[..doc.heading_path.len() - 1]
                == ["Guide".to_string(), "Install".to_string()]),
        "expanded sections share the matched parent path: {on:?}"
    );
    for doc in &on {
        assert!(
            root.path().join(&doc.file).is_file(),
            "expanded sections are live verified: {}",
            doc.file
        );
        assert!(doc.identity_key().contains(&doc.start_line.to_string()));
    }
    assert_eq!(
        on,
        grep_scoped_with_gate(root.path(), None, query, EXPLAIN_DOC_ROWS, true),
        "expansion order is deterministic"
    );
    assert!(std::hint::black_box(EXPLAIN_DOC_SIBLING_LIMIT) < EXPLAIN_DOC_ROWS);
}

#[test]
fn section_expansion_never_admits_unqualified_siblings_on_negative_controls() {
    use codanna::explain::docs::{EXPLAIN_DOC_ROWS, grep_scoped_with_gate};
    let root = TempDir::new().expect("tempdir");
    std::fs::create_dir_all(root.path().join("docs")).expect("docs dir");
    std::fs::write(
        root.path().join("docs/README.md"),
        "# Guide\n\n## Slack integration\n\n### Slack webhook\n\nCodanna slack webhook posts alerts to a channel.\n\n### Redis caching\n\nRedis cache layer for sessions.\n\n### Postgres storage\n\nPostgres storage for records.\n",
    )
    .expect("readme writes");

    // The Slack sibling qualifies on its own; its Redis/Postgres
    // siblings share the parent heading but ground no query term, so
    // expansion must not admit them merely for sharing the parent.
    let on = grep_scoped_with_gate(
        root.path(),
        None,
        "how does codanna integrate with slack?",
        EXPLAIN_DOC_ROWS,
        true,
    );
    assert!(
        on.iter().any(|doc| doc.heading.contains("Slack")),
        "qualified sibling serves: {on:?}"
    );
    assert!(
        on.iter()
            .all(|doc| !doc.heading.contains("Redis") && !doc.heading.contains("Postgres")),
        "unqualified siblings never expand in: {on:?}"
    );

    // Fully negative control: nothing grounds the asked entity, so no
    // section (seed or sibling) is admitted at all.
    let none = grep_scoped_with_gate(
        root.path(),
        None,
        "how does codanna integrate with telegram?",
        EXPLAIN_DOC_ROWS,
        true,
    );
    assert!(
        none.iter().all(|doc| !doc.heading.contains("Redis")
            && !doc.heading.contains("Postgres")
            && !doc.heading.contains("Slack")),
        "negative control admits no sibling by parentage: {none:?}"
    );
}

#[test]
fn docs_index_stale_gap_skips_admission_misses() {
    let (root, _doc) = tree_doc_fixture();
    let mut settings = settings_for(&root, false);
    settings.documents.explain_tree_candidates = true;
    build_store(&settings);
    let indexer = build_index(&root, &settings);
    // The store matches and live-verifies the guide (both tree hits
    // verify), but no section admits this query (torpedo/margin/pencil
    // ground nowhere): that is an admission miss, not a stale index,
    // so no stale gap may fire.
    let bundle = bundle_for(&settings, &indexer, "widget torpedo margin pencil");
    assert!(
        bundle
            .doc_gaps
            .iter()
            .all(|gap| gap.kind != "docs-index-stale"),
        "admission miss is not staleness: {:?}",
        bundle.doc_gaps
    );
}

#[test]
fn explain_section_expansion_gate_serves_old_index_changelog_and_env_docs() {
    use codanna::explain::docs::{EXPLAIN_DOC_ROWS, grep_scoped_with_gate};
    let root = TempDir::new().expect("tempdir");
    std::fs::create_dir_all(root.path().join("docs")).expect("docs dir");
    std::fs::write(
        root.path().join("docs/CHANGELOG.md"),
        "# Changelog\n\n## [0.18.0] - 2026-11-22\n\n### Changed\n\n- Existing indexes keep working without a rebuild; emission semantics version is unchanged (4) and so is the Tantivy index format.\n",
    )
    .expect("changelog writes");
    std::fs::write(
        root.path().join("docs/README.md"),
        "# Guide\n\n## Environment Variables\n\n### CODANNA_EMBED_URL configuration reference override notes\n\nThe embedding endpoint URL used by the client.\n",
    )
    .expect("readme writes");

    let changelog_query = "changelog emission version";
    let off = grep_scoped_with_gate(root.path(), None, changelog_query, EXPLAIN_DOC_ROWS, false);
    assert!(
        off.iter().all(|doc| !doc.file.ends_with("CHANGELOG.md")),
        "legacy admission misses old-index changelog section: {off:?}"
    );
    let on = grep_scoped_with_gate(root.path(), None, changelog_query, EXPLAIN_DOC_ROWS, true);
    assert!(
        on.iter().any(|doc| doc.file.ends_with("CHANGELOG.md")
            && doc.heading.contains("Changed")
            && doc.text.contains("emission semantics version")),
        "gated ancestor admission serves old-index changelog section: {on:?}"
    );

    let env_query = "environment variables embed url";
    let env_off = grep_scoped_with_gate(root.path(), None, env_query, EXPLAIN_DOC_ROWS, false);
    assert!(
        env_off
            .iter()
            .all(|doc| !doc.text.contains("CODANNA_EMBED_URL")),
        "legacy admission misses ancestor-nested env docs: {env_off:?}"
    );
    let env_on = grep_scoped_with_gate(root.path(), None, env_query, EXPLAIN_DOC_ROWS, true);
    assert!(
        env_on
            .iter()
            .any(|doc| doc.text.contains("CODANNA_EMBED_URL")
                && doc
                    .heading_path
                    .iter()
                    .any(|part| part.contains("Environment Variables"))),
        "gated ancestor admission serves env docs: {env_on:?}"
    );
}

#[test]
fn shadow_store_probe_uses_read_only_reader_and_preserves_served_bytes() {
    let doc = padded(
        "# Widget guide\n\n## Initialize (Northwind, Contoso)\n\nRun `curl https://init.example.test/widget | sh` to initialize the widget.\n",
    );
    let root = docs_fixture(
        &[("guide.md", &doc)],
        "pub fn parse_input(text: &str) -> usize { text.len() }\n",
    );
    let mut settings = settings_for(&root, true);
    build_store(&settings);
    let indexer = build_index(&root, &settings);
    let query = "what are the ways to initialize the widget?";
    let store_path = settings.index_path.join("documents");
    let before = snapshot_dir(&store_path);
    settings.recall.debug_flow = false;
    let quiet = doc_evidence(&settings, &indexer, query);
    settings.recall.debug_flow = true;
    let probed = doc_evidence(&settings, &indexer, query);
    assert_eq!(
        quiet
            .iter()
            .map(|section| (section.identity_key(), section.text.clone()))
            .collect::<Vec<_>>(),
        probed
            .iter()
            .map(|section| (section.identity_key(), section.text.clone()))
            .collect::<Vec<_>>(),
        "shadow probe telemetry never changes served docs"
    );
    assert_eq!(
        before,
        snapshot_dir(&store_path),
        "shadow probe shares the read-only store reader"
    );

    // Missing store: the probe declines without creating anything.
    let empty_root = docs_fixture(
        &[("guide.md", &doc)],
        "pub fn parse_input(text: &str) -> usize { text.len() }\n",
    );
    let empty_settings = settings_for(&empty_root, true);
    let mut debug_settings = empty_settings.clone();
    debug_settings.recall.debug_flow = true;
    let mut indexer =
        IndexFacade::new(std::sync::Arc::new(debug_settings.clone())).expect("facade builds");
    indexer
        .index_file(
            empty_root
                .path()
                .join("sample.rs")
                .to_str()
                .expect("utf8 path"),
        )
        .expect("index code");
    let missing = doc_evidence(&debug_settings, &indexer, query);
    assert!(
        missing.iter().all(|section| !section.store_verified),
        "absent store probe declines without creating a store"
    );
    assert!(!debug_settings.index_path.join("documents").exists());
}
