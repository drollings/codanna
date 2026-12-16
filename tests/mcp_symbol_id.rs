//! One symbol-target vocabulary: every slot resolves every id spelling
//! identically, through one `SymbolTarget`.
//!
//! Routing assertions need no indexed files — an empty facade distinguishes
//! "routed to id lookup" (`NotFoundById`) from "fell through to name
//! lookup" (a name miss). Table-driven: every slot × every spelling
//! `parse_symbol_id_text` accepts must resolve the same way. This is the
//! test that would have caught the `"symbol_id: 3"` divergence.

use codanna::mcp::CodeIntelligenceServer;
use codanna::mcp::service::SymbolTarget;
use rmcp::handler::server::wrapper::Parameters;

fn empty_setup() -> (tempfile::TempDir, CodeIntelligenceServer) {
    let dir = tempfile::tempdir().expect("tempdir");
    let settings = codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let facade = codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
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

fn target(name: Option<&str>, symbol_id: Option<u32>) -> SymbolTarget {
    SymbolTarget {
        name: name.map(str::to_string),
        symbol_id: symbol_id.map(codanna::mcp::service::LenientId),
    }
}

/// Every id spelling in the dedicated slot routes to id lookup on all four
/// tools: number, numeric string (padded or not), and both `symbol_id:`
/// forms — all meaning id 5 on an empty index.
#[tokio::test(flavor = "current_thread")]
async fn every_slot_resolves_every_id_spelling_identically() {
    use codanna::mcp::requests::{
        AnalyzeImpactRequest, FindCallersRequest, FindSymbolRequest, GetCallsRequest,
    };
    let (_dir, server) = empty_setup();
    for value in [
        serde_json::json!(5),
        serde_json::json!("5"),
        serde_json::json!("  5  "),
        serde_json::json!("symbol_id:5"),
        serde_json::json!("symbol_id: 5"),
    ] {
        let label = value.to_string();
        // Dedicated slot, no name: every spelling is id 5.
        let out = server
            .get_calls(Parameters(
                serde_json::from_value::<GetCallsRequest>(serde_json::json!({"symbol_id": value}))
                    .unwrap_or_else(|e| panic!("get_calls accepts {label}: {e}")),
            ))
            .await
            .expect("handler responds");
        assert!(
            !is_error(&out) && text(&out).contains("Symbol not found: symbol_id:5"),
            "get_calls routes {label} to id lookup: {}",
            text(&out)
        );
        let out = server
            .find_callers(Parameters(
                serde_json::from_value::<FindCallersRequest>(
                    serde_json::json!({"symbol_id": value}),
                )
                .unwrap_or_else(|e| panic!("find_callers accepts {label}: {e}")),
            ))
            .await
            .expect("handler responds");
        assert!(
            !is_error(&out) && text(&out).contains("Symbol not found: symbol_id:5"),
            "find_callers routes {label} to id lookup: {}",
            text(&out)
        );
        let out = server
            .analyze_impact(Parameters(
                serde_json::from_value::<AnalyzeImpactRequest>(
                    serde_json::json!({"symbol_id": value}),
                )
                .unwrap_or_else(|e| panic!("analyze_impact accepts {label}: {e}")),
            ))
            .await
            .expect("handler responds");
        assert!(
            !is_error(&out) && text(&out).contains("Symbol not found: symbol_id:5"),
            "analyze_impact routes {label} to id lookup: {}",
            text(&out)
        );
        let out = server
            .find_symbol(Parameters(
                serde_json::from_value::<FindSymbolRequest>(
                    serde_json::json!({"symbol_id": value}),
                )
                .unwrap_or_else(|e| panic!("find_symbol accepts id alone ({label}): {e}")),
            ))
            .await
            .expect("handler responds");
        assert!(
            !is_error(&out) && text(&out).contains("symbol_id:5"),
            "find_symbol accepts id alone ({label}): {}",
            text(&out)
        );
    }
}

/// The name slot speaks the same id spellings on all four tools: the
/// `symbol_id:` forms and bare numeric strings resolve by id, never by
/// literal name.
#[tokio::test(flavor = "current_thread")]
async fn name_slot_id_spellings_resolve_by_id() {
    use codanna::mcp::requests::{
        AnalyzeImpactRequest, FindCallersRequest, FindSymbolRequest, GetCallsRequest,
    };
    let (_dir, server) = empty_setup();
    for name in ["symbol_id:5", "symbol_id: 5", "5"] {
        let out = server
            .get_calls(Parameters(GetCallsRequest {
                target: target(Some(name), None),
            }))
            .await
            .expect("handler responds");
        assert!(
            !is_error(&out) && text(&out).contains("Symbol not found: symbol_id:5"),
            "get_calls name {name:?} resolves by id: {}",
            text(&out)
        );
        let out = server
            .find_callers(Parameters(FindCallersRequest {
                target: target(Some(name), None),
            }))
            .await
            .expect("handler responds");
        assert!(
            !is_error(&out) && text(&out).contains("Symbol not found: symbol_id:5"),
            "find_callers name {name:?} resolves by id: {}",
            text(&out)
        );
        let out = server
            .analyze_impact(Parameters(AnalyzeImpactRequest {
                target: target(Some(name), None),
                max_depth: 3,
            }))
            .await
            .expect("handler responds");
        assert!(
            !is_error(&out) && text(&out).contains("Symbol not found: symbol_id:5"),
            "analyze_impact name {name:?} resolves by id: {}",
            text(&out)
        );
        let out = server
            .find_symbol(Parameters(FindSymbolRequest {
                target: target(Some(name), None),
                lang: None,
            }))
            .await
            .expect("handler responds");
        assert!(
            !is_error(&out) && text(&out).contains("symbol_id:5"),
            "find_symbol name {name:?} resolves by id: {}",
            text(&out)
        );
    }
}

/// An id miss reads the same on all four tools: no silent narrowing, one
/// wording for the same fault.
#[tokio::test(flavor = "current_thread")]
async fn id_miss_wording_agrees_across_tools() {
    use codanna::mcp::requests::{
        AnalyzeImpactRequest, FindCallersRequest, FindSymbolRequest, GetCallsRequest,
    };
    let (_dir, server) = empty_setup();
    for (tool, out) in [
        (
            "find_symbol",
            server
                .find_symbol(Parameters(FindSymbolRequest {
                    target: target(Some("symbol_id:5"), None),
                    lang: None,
                }))
                .await,
        ),
        (
            "get_calls",
            server
                .get_calls(Parameters(GetCallsRequest {
                    target: target(Some("symbol_id:5"), None),
                }))
                .await,
        ),
        (
            "find_callers",
            server
                .find_callers(Parameters(FindCallersRequest {
                    target: target(Some("symbol_id:5"), None),
                }))
                .await,
        ),
        (
            "analyze_impact",
            server
                .analyze_impact(Parameters(AnalyzeImpactRequest {
                    target: target(Some("symbol_id:5"), None),
                    max_depth: 3,
                }))
                .await,
        ),
    ] {
        let out = out.expect("handler responds");
        assert!(
            !is_error(&out) && text(&out).contains("Symbol not found: symbol_id:5"),
            "{tool} id miss reads the same: {}",
            text(&out)
        );
    }
}

/// An unparseable prefixed id fails closed with one error shape on all
/// four tools.
#[tokio::test(flavor = "current_thread")]
async fn unparseable_prefixed_id_fails_closed_everywhere() {
    use codanna::mcp::requests::{
        AnalyzeImpactRequest, FindCallersRequest, FindSymbolRequest, GetCallsRequest,
    };
    let (_dir, server) = empty_setup();
    for (tool, out) in [
        (
            "find_symbol",
            server
                .find_symbol(Parameters(FindSymbolRequest {
                    target: target(Some("symbol_id:abc"), None),
                    lang: None,
                }))
                .await,
        ),
        (
            "get_calls",
            server
                .get_calls(Parameters(GetCallsRequest {
                    target: target(Some("symbol_id:abc"), None),
                }))
                .await,
        ),
        (
            "find_callers",
            server
                .find_callers(Parameters(FindCallersRequest {
                    target: target(Some("symbol_id:abc"), None),
                }))
                .await,
        ),
        (
            "analyze_impact",
            server
                .analyze_impact(Parameters(AnalyzeImpactRequest {
                    target: target(Some("symbol_id:abc"), None),
                    max_depth: 3,
                }))
                .await,
        ),
    ] {
        let out = out.expect("handler responds");
        assert!(is_error(&out), "{tool} rejects: {}", text(&out));
        assert!(
            text(&out).contains("Invalid symbol_id format: abc"),
            "{tool} names the form: {}",
            text(&out)
        );
    }
}

/// Control group: agreeing name + id wins by id; disagreeing fails closed
/// naming both sides; an empty name with an id wins by id.
#[tokio::test(flavor = "current_thread")]
async fn agreement_disagreement_and_empty_name() {
    use codanna::mcp::requests::FindSymbolRequest;
    let (_dir, server) = empty_setup();
    // Agreeing spellings win by id.
    for name in ["symbol_id:5", "5", "  5  "] {
        let out = server
            .find_symbol(Parameters(FindSymbolRequest {
                target: target(Some(name), Some(5)),
                lang: None,
            }))
            .await
            .expect("handler responds");
        assert!(
            !is_error(&out) && text(&out).contains("symbol_id:5"),
            "agreeing {name:?} wins: {}",
            text(&out)
        );
    }
    // Empty name: the id carries the lookup.
    for name in ["", "   "] {
        let out = server
            .find_symbol(Parameters(FindSymbolRequest {
                target: target(Some(name), Some(5)),
                lang: None,
            }))
            .await
            .expect("handler responds");
        assert!(
            !is_error(&out) && text(&out).contains("symbol_id:5"),
            "empty name wins by id: {}",
            text(&out)
        );
    }
    // Disagreement fails closed naming both sides, on every tool.
    let out = server
        .find_symbol(Parameters(FindSymbolRequest {
            target: target(Some("load_stack"), Some(999)),
            lang: None,
        }))
        .await
        .expect("handler responds");
    assert!(is_error(&out));
    assert!(
        text(&out).contains("999") && text(&out).contains("load_stack"),
        "conflict names both sides: {}",
        text(&out)
    );
}

/// The dropped key aliases are unknown fields now: the schema carries one
/// canonical key and serde enforces it.
#[tokio::test(flavor = "current_thread")]
async fn dropped_aliases_reject_as_unknown_fields() {
    use codanna::mcp::requests::FindSymbolRequest;
    let err = serde_json::from_value::<FindSymbolRequest>(serde_json::json!({"symbol_name": "x"}))
        .unwrap_err();
    assert!(
        err.to_string().contains("symbol_name"),
        "rejection names the dropped alias: {err}"
    );
}
