//! MCP `symbol_id` uniformity: every id spelling works in every id slot.
//!
//! Routing assertions need no indexed files — an empty facade distinguishes
//! "routed to id lookup" (`symbol_id:5` / `NotFoundById`) from "fell through
//! to name lookup" (`Function not found: ...`).

use codanna::mcp::CodeIntelligenceServer;
use rmcp::handler::server::wrapper::Parameters;

fn empty_setup() -> (tempfile::TempDir, CodeIntelligenceServer) {
    let dir = tempfile::tempdir().expect("tempdir");
    let settings = codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let facade =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
            .expect("facade builds");
    (dir, CodeIntelligenceServer::new(facade))
}

fn text(out: &rmcp::model::CallToolResult) -> String {
    out.content
        .iter()
        .filter_map(|c| match c {
            rmcp::model::ContentBlock::Text(b) => Some(b.text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_error(out: &rmcp::model::CallToolResult) -> bool {
    out.is_error.unwrap_or(false)
}

#[tokio::test(flavor = "current_thread")]
async fn prefixed_name_routes_to_id_lookup() {
    use codanna::mcp::requests::GetCallsRequest;
    let (_dir, server) = empty_setup();
    let out = server
        .get_calls(Parameters(GetCallsRequest {
            function_name: Some("symbol_id:5".to_string()),
            symbol_id: None,
        }))
        .await
        .expect("handler responds");
    // Id lookup on an empty index: NotFoundById, not a name miss.
    assert!(!is_error(&out));
    assert!(
        text(&out).contains("Symbol not found: symbol_id:5"),
        "prefixed name resolves by id: {}",
        text(&out)
    );
}

#[tokio::test(flavor = "current_thread")]
async fn unparseable_prefixed_name_fails_closed() {
    use codanna::mcp::requests::{AnalyzeImpactRequest, FindCallersRequest, GetCallsRequest};
    let (_dir, server) = empty_setup();
    let out = server
        .get_calls(Parameters(GetCallsRequest {
            function_name: Some("symbol_id:abc".to_string()),
            symbol_id: None,
        }))
        .await
        .expect("handler responds");
    assert!(is_error(&out));
    assert!(
        text(&out).contains("Invalid symbol_id format: abc"),
        "rejection names the form: {}",
        text(&out)
    );

    let out = server
        .find_callers(Parameters(FindCallersRequest {
            function_name: Some("symbol_id:abc".to_string()),
            symbol_id: None,
        }))
        .await
        .expect("handler responds");
    assert!(is_error(&out), "find_callers agrees: {}", text(&out));

    let out = server
        .analyze_impact(Parameters(AnalyzeImpactRequest {
            symbol_name: Some("symbol_id:abc".to_string()),
            symbol_id: None,
            max_depth: 3,
        }))
        .await
        .expect("handler responds");
    assert!(is_error(&out), "analyze_impact agrees: {}", text(&out));
}

#[tokio::test(flavor = "current_thread")]
async fn string_and_prefixed_ids_deserialize() {
    use codanna::mcp::requests::FindCallersRequest;
    let (_dir, server) = empty_setup();
    for id in ["5", "symbol_id:5"] {
        let req: FindCallersRequest =
            serde_json::from_value(serde_json::json!({"function_name": "f", "symbol_id": id}))
                .unwrap_or_else(|e| panic!("{id:?} deserializes: {e}"));
        let out = server
            .find_callers(Parameters(req))
            .await
            .expect("handler responds");
        assert!(
            text(&out).contains("Symbol not found: symbol_id:5"),
            "{id:?} routes to id lookup: {}",
            text(&out)
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn find_symbol_explicit_id_wins_empty_name() {
    use codanna::mcp::requests::FindSymbolRequest;
    let (_dir, server) = empty_setup();
    let out = server
        .find_symbol(Parameters(FindSymbolRequest {
            name: String::new(),
            symbol_id: Some(5),
            lang: None,
        }))
        .await
        .expect("handler responds");
    assert!(!is_error(&out));
    assert!(
        text(&out).contains("symbol_id:5"),
        "explicit id drives the lookup: {}",
        text(&out)
    );
}

#[tokio::test(flavor = "current_thread")]
async fn find_symbol_disagreement_fails_closed() {
    use codanna::mcp::requests::FindSymbolRequest;
    let (_dir, server) = empty_setup();
    let out = server
        .find_symbol(Parameters(FindSymbolRequest {
            name: "load_stack".to_string(),
            symbol_id: Some(999),
            lang: None,
        }))
        .await
        .expect("handler responds");
    assert!(is_error(&out));
    assert!(
        text(&out).contains("disagrees"),
        "conflict names itself: {}",
        text(&out)
    );
}
