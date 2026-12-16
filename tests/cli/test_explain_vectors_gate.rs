//! Embeddings-gate guarantee: `explain` refuses on a zero-vector index with a
//! count-naming message, stays exempt for `--plan`, and keeps the incompatible
//! stamp as a distinct fault.

use codanna::config::Settings;
use codanna::mcp::CodeIntelligenceServer;
use codanna::mcp::requests::ExplainRequest;
use rmcp::handler::server::wrapper::Parameters;

fn empty_facade() -> codanna::indexing::facade::IndexFacade {
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    let settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade builds")
}

fn explain_request(question: &str, plan: bool, format: &str) -> ExplainRequest {
    ExplainRequest {
        question: question.to_string(),
        limit: None,
        plan,
        no_chat: true,
        trace: false,
        format: if format == "json" {
            codanna::mcp::requests::ExplainFormat::Json
        } else {
            codanna::mcp::requests::ExplainFormat::Markdown
        },
    }
}

fn tool_text(out: &rmcp::model::CallToolResult) -> String {
    out.content
        .iter()
        .filter_map(|c| match c {
            rmcp::model::ContentBlock::Text(b) => Some(b.text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn zero_vector_index_refuses_naming_the_count() {
    let facade = empty_facade();
    assert!(
        !facade.has_usable_vectors(),
        "hermetic facade holds no vectors"
    );
    assert_eq!(facade.semantic_search_embedding_count(), 0);
    let err = codanna::cli::commands::explain::vectors_gate(&facade)
        .expect_err("zero vectors must refuse");
    assert!(
        err.contains("holds 0 vectors"),
        "refusal names the count, got: {err}"
    );
    assert!(
        err.contains("embeddings"),
        "refusal names the missing backend, got: {err}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn mcp_explain_refuses_with_the_same_body() {
    let facade = empty_facade();
    let expected = codanna::cli::commands::explain::vectors_gate(&facade).expect_err("must refuse");
    let server = CodeIntelligenceServer::new(facade);
    let out = server
        .explain(Parameters(explain_request(
            "what calls main",
            false,
            "markdown",
        )))
        .await
        .expect("handler responds");
    assert!(
        out.is_error.unwrap_or(false),
        "zero vectors is a tool error"
    );
    let body = tool_text(&out);
    assert!(
        body.contains(&expected),
        "MCP body matches the CLI gate body.\nCLI: {expected}\nMCP: {body}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn plan_still_serves_without_vectors() {
    let facade = empty_facade();
    let server = CodeIntelligenceServer::new(facade);
    let out = server
        .explain(Parameters(explain_request(
            "who calls main",
            true,
            "markdown",
        )))
        .await
        .expect("handler responds");
    assert!(
        !out.is_error.unwrap_or(false),
        "plan-only is exempt: {}",
        tool_text(&out)
    );
}

#[test]
fn incompatible_stamp_keeps_its_own_message() {
    // The gate checks incompatibility first with a distinct remedy
    // (re-index with --force) versus the empty-index remedy (build vectors).
    // A zero-vector refusal must never read as an incompatible stamp.
    let facade = empty_facade();
    assert!(
        !facade.is_semantic_incompatible(),
        "hermetic facade carries no stamp"
    );
    let err = codanna::cli::commands::explain::vectors_gate(&facade).expect_err("must refuse");
    assert!(
        !err.to_lowercase().contains("incompatible"),
        "empty-index refusal is a different fault from an incompatible stamp, got: {err}"
    );
    assert!(
        err.contains("codanna index"),
        "empty-index remedy names the build, got: {err}"
    );
}

#[test]
fn lexical_answer_without_semantics_carries_no_vector_leg_gap() {
    // Control group: hermetic lexical index answers from the deterministic
    // path with no vector-leg gap (the gap only fires when a semantic index
    // is loaded but contributes zero rows).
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
        ..Default::default()
    };
    let mut indexer =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone()))
            .expect("facade builds");
    indexer
        .index_file(dir.path().join("mechanism.rs").to_str().expect("utf8"))
        .expect("index fixture");
    let bundle = codanna::cli::commands::explain::retrieval::retrieve_candidates(
        &indexer,
        &settings,
        codanna::query::Intent::Conceptual,
        "orchestrator",
        8,
    );
    assert!(
        !bundle.rows.is_empty(),
        "lexical pool serves without vectors"
    );
    assert!(
        !bundle
            .gaps
            .iter()
            .any(|gap| gap.kind == "vector-leg-empty"),
        "no vector-leg gap when no semantic index is loaded: {:?}",
        bundle.gaps.iter().map(|g| &g.kind).collect::<Vec<_>>()
    );
}
