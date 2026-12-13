//! MCP `explain` tool: plan mode, error paths, and the embeddings gate.
//!
//! Plan mode never touches the index or the network, so these tests are
//! hermetic and fast. Full-evidence runs are covered by the
//! `decision_explain` battery; the handler itself is a thin shell over the
//! same `answer()` the CLI uses.

use codanna::mcp::CodeIntelligenceServer;
use codanna::mcp::requests::ExplainRequest;
use rmcp::handler::server::wrapper::Parameters;

fn tiny_setup() -> (tempfile::TempDir, codanna::indexing::facade::IndexFacade) {
    let dir = tempfile::tempdir().expect("tempdir");
    let settings = codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let facade =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
            .expect("facade builds");
    (dir, facade)
}

fn explain_text(out: &rmcp::model::CallToolResult) -> String {
    out.content
        .iter()
        .filter_map(|c| match c {
            rmcp::model::ContentBlock::Text(b) => Some(b.text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_tool_error(out: &rmcp::model::CallToolResult) -> bool {
    out.is_error.unwrap_or(false)
}

fn request(question: &str) -> ExplainRequest {
    ExplainRequest {
        question: question.to_string(),
        limit: None,
        plan: true,
        no_chat: false,
        trace: false,
        format: "markdown".to_string(),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn explain_plan_mode_needs_no_embeddings() {
    let (_dir, facade) = tiny_setup();
    let server = CodeIntelligenceServer::new(facade);
    let out = server
        .explain(Parameters(request("who calls main")))
        .await
        .expect("handler succeeds");
    assert!(!is_tool_error(&out), "plan serves: {}", explain_text(&out));
    let text = explain_text(&out);
    assert!(
        text.contains("who calls main"),
        "plan echoes the question: {text}"
    );
    assert!(
        text.contains("find_callers") || text.contains("caller"),
        "plan names the serving searches: {text}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn explain_plan_json_returns_machine_twin() {
    let (_dir, facade) = tiny_setup();
    let server = CodeIntelligenceServer::new(facade);
    let mut req = request("where does auth live");
    req.format = "json".to_string();
    let out = server
        .explain(Parameters(req))
        .await
        .expect("handler succeeds");
    assert!(!is_tool_error(&out));
    let text = explain_text(&out);
    let value: serde_json::Value =
        serde_json::from_str(&text).expect("json format parses");
    assert_eq!(
        value["query"].as_str(),
        Some("where does auth live"),
        "twin carries the question"
    );
    assert!(
        value["planned_searches"].is_array(),
        "twin carries the plan"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn explain_empty_question_is_a_tool_error() {
    let (_dir, facade) = tiny_setup();
    let server = CodeIntelligenceServer::new(facade);
    let mut req = request("   ");
    req.plan = true;
    let out = server
        .explain(Parameters(req))
        .await
        .expect("handler responds");
    assert!(is_tool_error(&out), "empty question fails closed");
    assert!(
        explain_text(&out).contains("requires a question"),
        "error names the usage fault: {}",
        explain_text(&out)
    );
}

#[tokio::test(flavor = "current_thread")]
async fn explain_full_mode_refuses_without_vectors() {
    let (_dir, facade) = tiny_setup();
    let server = CodeIntelligenceServer::new(facade);
    let mut req = request("what calls main");
    req.plan = false;
    let out = server
        .explain(Parameters(req))
        .await
        .expect("handler responds");
    assert!(is_tool_error(&out), "no silent lexical-only pool");
    assert!(
        explain_text(&out).contains("embeddings"),
        "refusal names the missing backend: {}",
        explain_text(&out)
    );
}

#[tokio::test(flavor = "current_thread")]
async fn explain_unknown_format_is_a_tool_error() {
    let (_dir, facade) = tiny_setup();
    let server = CodeIntelligenceServer::new(facade);
    let mut req = request("what calls main");
    req.format = "yaml".to_string();
    let out = server
        .explain(Parameters(req))
        .await
        .expect("handler responds");
    assert!(is_tool_error(&out));
    assert!(
        explain_text(&out).contains("markdown") && explain_text(&out).contains("json"),
        "rejection names the accepted values: {}",
        explain_text(&out)
    );
}

#[tokio::test(flavor = "current_thread")]
async fn explain_query_alias_asks_the_question() {
    let (_dir, facade) = tiny_setup();
    let server = CodeIntelligenceServer::new(facade);
    let req: ExplainRequest =
        serde_json::from_value(serde_json::json!({"query": "who calls main", "plan": true}))
            .expect("query aliases question");
    let out = server
        .explain(Parameters(req))
        .await
        .expect("handler succeeds");
    assert!(!is_tool_error(&out), "alias serves: {}", explain_text(&out));
}
