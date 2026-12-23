//! Bare `explain` project introduction and query-time docs/card separation.

use std::sync::Arc;

use codanna::config::Settings;
use codanna::explain::project_intro::render_project_intro;
use codanna::explain::{ExplainArgs, ExplainBody, answer_without_vector_precondition};
use codanna::indexing::IndexFacade;

fn args_for(query: &str, json: bool) -> ExplainArgs {
    ExplainArgs {
        query: query.split_whitespace().map(str::to_string).collect(),
        json,
        plan_only: false,
        limit: Some(8),
        chat: false,
        trace: false,
        rounds: None,
        round_chars: None,
    }
}

fn write(root: &std::path::Path, rel: &str, body: &str) {
    let path = root.join(rel);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("mkdir");
    }
    std::fs::write(path, body).expect("write fixture");
}

fn fixture(files: &[(&str, &str)]) -> (tempfile::TempDir, Settings, IndexFacade) {
    let dir = tempfile::tempdir().expect("tempdir");
    for (rel, body) in files {
        write(dir.path(), rel, body);
    }
    let settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let mut facade = IndexFacade::new(Arc::new(settings.clone())).expect("facade builds");
    for path in codanna::indexing::walker::walk_files(dir.path(), &["rs".to_string()]) {
        facade
            .index_file(path.to_str().expect("utf8 path"))
            .expect("index fixture");
    }
    (dir, settings, facade)
}

fn body_text(out: &codanna::explain::ExplainOutput) -> String {
    match &out.body {
        ExplainBody::Json(body) => body.clone(),
        ExplainBody::Markdown(body) => body.clone(),
    }
}

#[test]
fn no_query_introduces_project_with_readme_docs_and_terms() {
    let files = [
        (
            "Cargo.toml",
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
        ),
        (
            "README.md",
            "# Demo\n\nWidget intelligence and dependency tracking.\n\n## Architecture\n\nPipeline overview.\n",
        ),
        (
            "doc/codanna/GUIDE.md",
            "# Guide\n\n## Dependency graph\n\nUses DependencyGraph to track relationships.\n",
        ),
        ("src/lib.rs", "pub fn demo() {}\n"),
    ];
    let (_dir, settings, facade) = fixture(&files);

    let markdown = render_project_intro(&settings, false, false);
    assert!(
        markdown.contains("# explain: project introduction"),
        "{markdown}"
    );
    assert!(markdown.contains("README snippet"), "{markdown}");
    assert!(markdown.contains("Widget intelligence"), "{markdown}");
    assert!(markdown.contains("Key documentation files"), "{markdown}");
    assert!(markdown.contains("`doc/codanna/GUIDE.md`"), "{markdown}");
    assert!(markdown.contains("README.md"), "{markdown}");
    assert!(markdown.contains("Terms to drill down into"), "{markdown}");
    assert!(
        markdown.contains("`architecture`") || markdown.contains("`dependency`"),
        "heading terms become drill-down terms:\n{markdown}"
    );

    let out = answer_without_vector_precondition(&args_for("", true), &facade)
        .expect("empty question introduces project");
    let value: serde_json::Value =
        serde_json::from_str(&body_text(&out)).expect("intro JSON parses");
    assert_eq!(value["query"], serde_json::json!(""));
    assert_eq!(value["scope"], serde_json::json!("project"));
    assert_eq!(
        value["provenance"]["route"],
        serde_json::json!("project intro")
    );
    let answer = value["answer"].as_str().expect("answer string");
    assert!(answer.contains("Project: demo"), "{answer}");
    assert!(answer.contains("doc/codanna/GUIDE.md"), "{answer}");
    assert!(answer.contains("Terms to drill down into"), "{answer}");
    let terms = value["terms"].as_array().expect("terms");
    assert!(
        terms
            .iter()
            .any(|term| term == "architecture" || term == "dependency"),
        "terms: {terms:?}"
    );
    assert!(value["evidence"].as_array().expect("evidence").is_empty());
}

#[test]
fn specific_code_query_skips_readme_project_card_and_routes_to_recall() {
    let files = [
        (
            "Cargo.toml",
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
        ),
        (
            "README.md",
            "# Demo\n\nA demo workspace for card tests. This project uses DependencyGraph structs for orchestration.\n",
        ),
        (
            "src/graph.rs",
            "/// Graph structure for dependency tracking.\npub struct DependencyGraph {\n    pub edges: Vec<u32>,\n}\n/// Reads a graph.\npub fn read_graph(graph: &DependencyGraph) -> usize {\n    graph.edges.len()\n}\n",
        ),
    ];
    let (_dir, _settings, facade) = fixture(&files);
    let query = "Where does this use DependencyGraph structs?";

    let out = answer_without_vector_precondition(&args_for(query, true), &facade)
        .expect("specific query answers");
    let value: serde_json::Value =
        serde_json::from_str(&body_text(&out)).expect("query JSON parses");
    assert_ne!(value["intent"], serde_json::json!("orientation"), "{value}");
    assert_ne!(value["scope"], serde_json::json!("project"), "{value}");
    assert_ne!(
        value["provenance"]["body"],
        serde_json::json!("project card"),
        "{value}"
    );
    assert!(
        value["docs"].as_array().expect("docs").is_empty(),
        "generic README body is not documentation evidence: {value}"
    );
    assert!(
        value["evidence"]
            .as_array()
            .expect("evidence")
            .iter()
            .any(|row| row["citation"] == "src/graph.rs :: DependencyGraph"
                || row["file"] == "src/graph.rs"),
        "code recall serves the DependencyGraph row: {value}"
    );
    let answer = value["answer"].as_str().expect("answer");
    assert!(!answer.contains("Project: demo"), "{answer}");
    assert!(!answer.contains("README snippet"), "{answer}");
    assert!(!answer.contains("card tests"), "{answer}");

    let markdown = body_text(
        &answer_without_vector_precondition(&args_for(query, false), &facade)
            .expect("markdown answers"),
    );
    assert!(!markdown.contains("README snippet"), "{markdown}");
    assert!(!markdown.contains("Project: demo"), "{markdown}");
    assert!(!markdown.contains("card tests"), "{markdown}");
    assert!(
        markdown.contains("src/graph.rs :: DependencyGraph"),
        "{markdown}"
    );
}

#[test]
fn query_docs_require_processed_specific_reference_drilldown() {
    let files = [
        (
            "Cargo.toml",
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
        ),
        (
            "README.md",
            "# Demo\n\n## Dependency graph\n\nThe dependency graph tracks edges through `src/graph.rs :: DependencyGraph` and stores them.\n",
        ),
        (
            "src/graph.rs",
            "/// DependencyGraph tracks edges.\npub struct DependencyGraph {\n    pub edges: Vec<u32>,\n}\n",
        ),
    ];
    let (_dir, _settings, facade) = fixture(&files);
    let query = "How does the dependency graph track edges?";

    let out = answer_without_vector_precondition(&args_for(query, true), &facade)
        .expect("doc-linked query answers");
    let value: serde_json::Value =
        serde_json::from_str(&body_text(&out)).expect("query JSON parses");
    assert!(
        value["docs"]
            .as_array()
            .expect("docs")
            .iter()
            .any(|doc| doc["citation"] == "README.md :: Dependency graph"),
        "specifically relevant doc section serves: {value}"
    );
    assert!(
        value["investigation"]["document_links"]
            .as_array()
            .expect("links")
            .iter()
            .any(|link| link["citation"] == "src/graph.rs :: DependencyGraph"),
        "document reference is drilled down to the code symbol: {value}"
    );
}
