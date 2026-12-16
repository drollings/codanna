//! Hermetic tests for the bounded read-only indexed-document fallback in
//! explain: held-out documentation tree, live verification, admission,
//! and the must-not-fire controls.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use codanna::cli::commands::explain::docs::{
    DocSection, admits_store_direct, required_terms, select_answer,
};
use codanna::cli::commands::explain::evidence::{Evidence, collect};
use codanna::cli::commands::explain::{compose, intent_label};
use codanna::config::Settings;
use codanna::documents::config::{ChunkingConfig, CollectionConfig, DocumentsConfig};
use codanna::documents::DocumentStore;
use codanna::indexing::IndexFacade;
use codanna::query::{Intent, classify};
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
    let mut store =
        DocumentStore::new(&store_path, VectorDimension::new(4).expect("dimension"))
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
        .index_file(
            root.path()
                .join("sample.rs")
                .to_str()
                .expect("utf8 path"),
        )
        .expect("index code");
    indexer
}

fn padded(body: &str) -> String {
    let pad = "Padding sentence to keep the chunk above the minimum size threshold. ".repeat(6);
    format!("{body}\n\n{pad}\n")
}

fn doc_evidence(settings: &Settings, indexer: &IndexFacade, query: &str) -> Evidence {
    let verdict = classify(query);
    collect(indexer, settings, verdict.intent, query, 8, false)
}

#[test]
fn store_direct_admission_requires_action_and_object() {
    let section = DocSection {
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
    };
    // Paraphrase frame noun ignored; action + object are grounded.
    let paraphrase = required_terms("what are the ways to initialize the widget?");
    assert!(admits_store_direct(&section, &paraphrase));

    // Missing object term declines even when the action is in the heading.
    let missing_object = required_terms("what are the ways to initialize the gadget?");
    assert!(!admits_store_direct(&section, &missing_object));

    // Category heading with full body grounds multi-term requirements.
    let category = DocSection {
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
    };
    assert!(!admits_store_direct(
        &single,
        &required_terms("initialize")
    ));
}

#[test]
fn indexed_fallback_serves_held_out_documentation_tree() {
    let doc = padded(
        "# Widget guide\n\n## Initialize (Northwind, Contoso)\n\nRun the bootstrap command:\n\n```bash\ncurl -fsSL https://init.example.test/widget | sh\n```\n\nWidget setup completes locally.\n",
    );
    let root = docs_fixture(
        &[("guide.md", &doc)],
        "pub fn parse_input(text: &str) -> usize { text.len() }\n",
    );
    let settings = settings_for(&root, true);
    build_store(&settings);
    let indexer = build_index(&root, &settings);
    let query = "what are the ways to initialize the widget?";
    let evidence = doc_evidence(&settings, &indexer, query);
    assert_eq!(evidence.docs.len(), 1, "fallback section serves: {:?}", evidence.docs);
    assert_eq!(evidence.docs[0].heading, "Initialize (Northwind, Contoso)");
    assert_eq!(evidence.docs[0].file, "docs/guide.md");
    assert!(evidence.docs[0].store_verified);
    let terms = required_terms(query);
    assert!(select_answer(&evidence.docs, &terms).is_some());
    let mut composed = evidence.clone();
    let (body, model, _) = compose(
        &settings,
        query,
        intent_label(Intent::Unknown),
        &mut composed,
        true,
    );
    assert!(model.is_none(), "no chat dial");
    assert!(body.contains("docs/guide.md :: Initialize (Northwind, Contoso)"));
    assert!(body.contains("init.example.test/widget"));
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
    assert!(evidence.docs.is_empty(), "disabled path serves no fallback doc");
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
    assert!(evidence.docs.is_empty(), "missing store declines");
    assert!(!store_path.exists(), "missing store is never created");

    // An invalid store shape declines cleanly and still creates nothing.
    std::fs::create_dir_all(store_path.join("tantivy")).expect("fake store dir");
    std::fs::write(store_path.join("tantivy").join("meta.json"), b"not-json").expect("bad meta");
    let evidence = doc_evidence(&settings, &indexer, query);
    assert!(evidence.docs.is_empty(), "invalid store declines");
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
    for query in [
        "docs/guide.md",
        "parse_input",
        "what is parse_input?",
        "where is the widget initializer defined?",
        "which module initializes the widget?",
        "who calls parse_input?",
    ] {
        let evidence = doc_evidence(&settings, &indexer, query);
        assert!(
            evidence.docs.is_empty(),
            "must not fire for {query:?}: {:?}",
            evidence.docs
        );
    }
}

#[test]
fn indexed_fallback_does_not_override_healthy_code_answer() {
    let doc = padded(
        "# Guide\n\n## Deploy (Alpine, NixOS, FreeBSD)\n\nRun `deploy_widgets --now` to deploy widgets.\n",
    );
    let code = "/// Deploy widgets to the target host.\npub fn deploy_widgets() -> bool { true }\n";
    let root = docs_fixture(&[("guide.md", &doc)], code);
    let settings = settings_for(&root, true);
    build_store(&settings);
    let indexer = build_index(&root, &settings);
    let query = "how do I deploy widgets?";
    let evidence = doc_evidence(&settings, &indexer, query);
    assert!(
        !evidence
            .docs
            .iter()
            .any(|section| section.heading == "Deploy (Alpine, NixOS, FreeBSD)"),
        "healthy code answer blocks fallback: {:?}",
        evidence.docs
    );
    assert!(
        evidence
            .items
            .iter()
            .any(|item| item.symbol == "deploy_widgets"),
        "the confirmed code row still serves"
    );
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
            evidence.docs.is_empty(),
            "must not admit for {query:?}: {:?}",
            evidence.docs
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
        evidence.docs.iter().all(|section| !section.file.contains("guide.md")),
        "out-of-scope indexed hit never serves: {:?}",
        evidence.docs
    );
}
