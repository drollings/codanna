//! Explain tool: one-call composed answers over the recall machinery.

use rmcp::model::ErrorData as McpError;
use rmcp::model::*;
use rmcp::{handler::server::wrapper::Parameters, tool, tool_router};

use crate::mcp::requests::ExplainRequest;
use crate::mcp::server::CodeIntelligenceServer;

#[tool_router(router = explain_router, vis = "pub(crate)")]
impl CodeIntelligenceServer {
    #[tool(
        description = "Ask a natural-language question about the codebase and get a composed, cited answer in one call. Intent-routed retrieval with judged relevance: rows are cited (file :: symbol), gaps are named, abstention is explicit. Read-only. Use plan=true to preview the search plan without collecting evidence; no_chat=true serves the deterministic digest without model prose."
    )]
    pub async fn explain(
        &self,
        Parameters(req): Parameters<ExplainRequest>,
    ) -> Result<CallToolResult, McpError> {
        if req.format != "markdown" && req.format != "json" {
            return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                "Unknown format '{}' for explain (expected 'markdown' or 'json')",
                req.format
            ))]));
        }
        let indexer = self.facade.read().await;
        // Same fail-closed embeddings gate as the CLI: a silently
        // lexical-only pool would narrow the evidence without saying so.
        // Plan-only is exempt: it never collects evidence.
        if !req.plan {
            if let Err(detail) = crate::cli::commands::explain::vectors_gate(&indexer) {
                return Ok(CallToolResult::error(vec![ContentBlock::text(detail)]));
            }
        }
        let args = crate::cli::commands::explain::ExplainArgs {
            query: vec![req.question],
            json: req.format == "json",
            plan_only: req.plan,
            limit: req.limit.map(|l| l as usize),
            no_chat: req.no_chat,
            trace: req.trace,
        };
        match crate::cli::commands::explain::answer(&args, &indexer) {
            Err(detail) => Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                "Error: {detail}"
            ))])),
            Ok(out) => {
                let mut text = if req.format == "json" {
                    out.json
                } else {
                    out.markdown
                };
                if !out.notes.is_empty() {
                    text.push_str("\n\n---\nCapability notes:\n");
                    for note in &out.notes {
                        text.push_str(note);
                        text.push('\n');
                    }
                }
                Ok(CallToolResult::success(vec![ContentBlock::text(text)]))
            }
        }
    }
}
