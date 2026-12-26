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
        description = "Ask a natural-language question about the codebase and get a composed, cited answer in one call. Intent-routed retrieval with judged relevance: rows are cited (file :: symbol), gaps are named, abstention is explicit. Read-only. Use plan=true to preview the search plan without collecting evidence; chat defaults to configured [models.chat] availability (true when configured, false otherwise) and chat=true requests model prose stages explicitly."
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
                match crate::explain::gate_decision(&indexer) {
                    crate::explain::GateDecision::Ready => (None, deadline),
                    crate::explain::GateDecision::Wait => (
                        Some(crate::explain::activity_lock_path(indexer.settings())),
                        deadline,
                    ),
                    other => {
                        // Documentation questions with an available
                        // non-code source bypass the vector refusal; the
                        // shared answer path names the diminished
                        // capability. All other refusals fail closed.
                        if crate::explain::source_policy::documentation_bypass_eligible(
                            indexer.settings(),
                            &req.question,
                        ) {
                            (None, deadline)
                        } else {
                            let detail = crate::explain::refusal_for_gate(other)
                                .expect("settled gate outcomes have a refusal");
                            return Ok(CallToolResult::error(vec![ContentBlock::text(detail)]));
                        }
                    }
                }
            };
            if let Some(path) = lock_path {
                let _waited = tokio::task::spawn_blocking(move || {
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
                match crate::explain::gate_decision(&indexer) {
                    crate::explain::GateDecision::Ready => {}
                    crate::explain::GateDecision::Wait => {
                        // The guard-free wait already ran; this recheck is
                        // authoritative whether lock acquisition succeeded.
                        let detail = crate::explain::activity_wait_refusal(deadline);
                        return Ok(CallToolResult::error(vec![ContentBlock::text(detail)]));
                    }
                    other => {
                        if !crate::explain::source_policy::documentation_bypass_eligible(
                            indexer.settings(),
                            &req.question,
                        ) {
                            let detail = crate::explain::refusal_for_gate(other)
                                .expect("settled gate outcomes have a refusal");
                            return Ok(CallToolResult::error(vec![ContentBlock::text(detail)]));
                        }
                    }
                }
            }
        }
        let indexer = self.facade.read().await;
        let chat = crate::explain::ChatExecutionPlan::resolve(indexer.settings(), req.chat)
            .serving_requested;
        let args = crate::explain::ExplainArgs {
            query: vec![req.question],
            json: matches!(req.format, ExplainFormat::Json),
            plan_only: req.plan,
            limit: req.limit.map(|l| l as usize),
            chat,
            trace: req.trace,
            rounds: req.rounds.map(|n| n as usize),
            round_chars: req.round_chars.map(|n| n as usize),
        };
        // Same serving path as the CLI; this async context awaits the
        // generic engine directly instead of blocking.
        let outcome = crate::explain::answer_generic_with_service(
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
                use crate::explain::ExplainBody;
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
