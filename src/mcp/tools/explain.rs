//! Explain tool: one-call composed answers over the recall machinery.

use rmcp::model::ErrorData as McpError;
use rmcp::model::*;
use rmcp::{handler::server::wrapper::Parameters, tool, tool_router};

use std::sync::Arc;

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
        use crate::mcp::requests::ExplainFormat;
        // The closed `ExplainFormat` vocabulary rejects anything else at
        // deserialization, so no format check survives here: an unknown
        // `format` never reaches the handler.
        // Same fail-closed embeddings gate as the CLI: a silently
        // lexical-only pool would narrow the evidence without saying so.
        // Plan-only is exempt: it never collects evidence. The facade read
        // guard is never held across the activity wait: waiting under a
        // read guard would deadlock against the writer being waited for,
        // so the guard drops before the wait and re-acquires after.
        if !req.plan {
            let (lock_path, deadline) = {
                let indexer = self.facade.read().await;
                let deadline = std::time::Duration::from_millis(
                    indexer.settings().indexing.index_activity_wait_ms,
                );
                match crate::cli::commands::explain::gate_decision(&indexer) {
                    crate::cli::commands::explain::GateDecision::Ready => (None, deadline),
                    crate::cli::commands::explain::GateDecision::Incompatible => {
                        return Ok(CallToolResult::error(vec![ContentBlock::text(
                            "explain requires working embeddings, but the persisted semantic index is incompatible with the configured embedding backend.\nRe-index embeddings with: codanna index <path> --force".to_string(),
                        )]));
                    }
                    crate::cli::commands::explain::GateDecision::NoVectors { count } => {
                        return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                            "explain requires working embeddings, but the semantic index holds {count} vectors.\nEnable semantic search ([semantic_search].enabled = true with a configured embedding backend), then run 'codanna index' to build vectors."
                        ))]));
                    }
                    crate::cli::commands::explain::GateDecision::Io { error } => {
                        return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                            "explain cannot check whether an index operation is running: {error}.\nInspect the index directory permissions and retry; no degraded answer was served."
                        ))]));
                    }
                    crate::cli::commands::explain::GateDecision::Wait => (
                        Some(crate::cli::commands::explain::activity_lock_path(
                            indexer.settings(),
                        )),
                        deadline,
                    ),
                }
            };
            if let Some(path) = lock_path {
                let waited = tokio::task::spawn_blocking(move || {
                    matches!(
                        crate::io::file_lock::FileLock::wait_shared(&path, deadline),
                        crate::io::file_lock::SharedWaitOutcome::Free
                    )
                })
                .await
                .unwrap_or(false);
                // Recheck without waiting while the read guard is held:
                // the wait above already ran guard-free.
                let indexer = self.facade.read().await;
                match crate::cli::commands::explain::gate_decision(&indexer) {
                    crate::cli::commands::explain::GateDecision::Ready => {}
                    crate::cli::commands::explain::GateDecision::Wait => {
                        // The guard-free wait already ran (or failed to
                        // acquire): name the outcome without waiting again
                        // under the read guard. `waited` only records
                        // whether the shared acquisition succeeded.
                        let _ = waited;
                        let detail = format!(
                            "explain paused for an in-progress index operation (waited {}s) that is still running.\nWait for indexing to finish and retry, or investigate a stuck indexer; no degraded answer was served.",
                            deadline.as_secs()
                        );
                        return Ok(CallToolResult::error(vec![ContentBlock::text(detail)]));
                    }
                    other => {
                        if let Some(detail) =
                            crate::cli::commands::explain::refusal_for_gate(&indexer, other)
                        {
                            return Ok(CallToolResult::error(vec![ContentBlock::text(detail)]));
                        }
                    }
                }
            }
        }
        let indexer = self.facade.read().await;
        let args = crate::cli::commands::explain::ExplainArgs {
            query: vec![req.question],
            json: matches!(req.format, ExplainFormat::Json),
            plan_only: req.plan,
            limit: req.limit.map(|l| l as usize),
            no_chat: req.no_chat,
            trace: req.trace,
        };
        // Same serving path as the CLI; this async context awaits the
        // generic engine directly instead of blocking.
        let outcome = crate::cli::commands::explain::answer_generic_with_service(
            &args,
            &indexer,
            Arc::clone(&self.explain_service),
        )
        .await;
        match outcome {
            Err(detail) => Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                "Error: {detail}"
            ))])),
            Ok(out) => {
                // Body and notes travel as separate content blocks: the JSON
                // twin must stay parseable, never concatenated with prose.
                // Plan-only carries no notes by construction: one block.
                use crate::cli::commands::explain::ExplainBody;
                let body = match out.body {
                    ExplainBody::Markdown(text) => text,
                    ExplainBody::Json(text) => text,
                };
                if out.notes.is_empty() {
                    Ok(CallToolResult::success(vec![ContentBlock::text(body)]))
                } else {
                    Ok(CallToolResult::success(vec![
                        ContentBlock::text(body),
                        ContentBlock::text(out.notes.join("\n")),
                    ]))
                }
            }
        }
    }
}
