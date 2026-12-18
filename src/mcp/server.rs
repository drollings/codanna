//! CodeIntelligenceServer: construction, server plumbing, custom requests.

use rmcp::model::ErrorData as McpError;
use rmcp::model::*;
use rmcp::{
    ServerHandler,
    handler::server::router::tool::ToolRouter,
    service::{Peer, RequestContext, RoleServer, ServiceError},
    tool_handler,
};
use std::sync::Arc;
use tokio::sync::{Mutex, RwLock};

use crate::Settings;
use crate::documents::DocumentStore;
use crate::indexing::facade::IndexFacade;

/// Generate guidance for MCP tool responses
pub(crate) fn generate_mcp_guidance(
    settings: &Settings,
    tool: &str,
    result_count: usize,
) -> Option<String> {
    use crate::io::guidance_engine::generate_guidance_from_config;
    generate_guidance_from_config(&settings.guidance, tool, None, result_count)
}

/// Strip the serde schema detail from tool-argument errors. The router
/// converts a deserialization failure into an `isError` content block
/// whose text is `failed to deserialize parameters: {serde}`; the serde
/// half enumerates the accepted set. The field name stays so the caller
/// can self-correct; the enumeration goes, on every transport.
fn sanitize_call_tool_response(
    response: rmcp::model::CallToolResponse,
) -> rmcp::model::CallToolResponse {
    use rmcp::model::{CallToolResponse, ContentBlock};
    let CallToolResponse::Complete(mut result) = response else {
        return response;
    };
    for block in &mut result.content {
        if let ContentBlock::Text(text) = block
            && let Some(rest) = text.text.strip_prefix("failed to deserialize parameters:")
        {
            let sanitized = crate::mcp::service::sanitize_tool_param_error(rest.trim_start());
            text.text = format!("failed to deserialize parameters: {sanitized}");
        }
    }
    CallToolResponse::Complete(result)
}

/// Format a Unix timestamp as relative time (e.g., "2 hours ago")
pub fn format_relative_time(timestamp: u64) -> String {
    use chrono::{DateTime, Utc};

    let now = Utc::now();
    let then = DateTime::from_timestamp(timestamp as i64, 0).unwrap_or_else(Utc::now);

    let diff = (now.timestamp() - then.timestamp()) as u64;

    if diff < 60 {
        "just now".to_string()
    } else if diff < 3600 {
        let mins = diff / 60;
        format!("{} minute{} ago", mins, if mins == 1 { "" } else { "s" })
    } else if diff < 86400 {
        let hours = diff / 3600;
        format!("{} hour{} ago", hours, if hours == 1 { "" } else { "s" })
    } else if diff < 604800 {
        let days = diff / 86400;
        format!("{} day{} ago", days, if days == 1 { "" } else { "s" })
    } else {
        // For older dates, show the actual formatted date
        then.format("%Y-%m-%d").to_string()
    }
}

#[derive(Clone)]
pub struct CodeIntelligenceServer {
    pub facade: Arc<RwLock<IndexFacade>>,
    pub document_store: Option<Arc<RwLock<DocumentStore>>>,
    tool_router: ToolRouter<Self>,
    pub(super) peer: Arc<Mutex<Option<Peer<RoleServer>>>>,
    broadcaster: Option<Arc<crate::mcp::notifications::NotificationBroadcaster>>,
    /// Policy gate for index writes: the MCP surface is read-only except
    /// the contained, stdio-only `force-reindex`. Named after the policy,
    /// not the transport: stdio constructors set it true, the HTTP/HTTPS
    /// constructor sets it false.
    allow_index_writes: bool,
    /// Shared admission for blocking explain work across MCP requests.
    pub explain_service: Arc<crate::cli::commands::explain::ExplainService>,
}

impl CodeIntelligenceServer {
    pub fn new(facade: IndexFacade) -> Self {
        Self {
            facade: Arc::new(RwLock::new(facade)),
            document_store: None,
            tool_router: Self::symbols_router() + Self::search_router() + Self::explain_router(),
            peer: Arc::new(Mutex::new(None)),
            broadcaster: None,
            allow_index_writes: true,
            explain_service: Arc::new(crate::cli::commands::explain::ExplainService::default()),
        }
    }

    /// Create server from an already-loaded facade (most efficient)
    pub fn from_facade(facade: Arc<RwLock<IndexFacade>>) -> Self {
        Self {
            facade,
            document_store: None,
            tool_router: Self::symbols_router() + Self::search_router() + Self::explain_router(),
            peer: Arc::new(Mutex::new(None)),
            broadcaster: None,
            allow_index_writes: true,
            explain_service: Arc::new(crate::cli::commands::explain::ExplainService::default()),
        }
    }

    /// Create server with existing facade and settings (for HTTP server)
    pub fn new_with_facade(facade: Arc<RwLock<IndexFacade>>, _settings: Arc<Settings>) -> Self {
        Self {
            facade,
            document_store: None,
            tool_router: Self::symbols_router() + Self::search_router() + Self::explain_router(),
            peer: Arc::new(Mutex::new(None)),
            broadcaster: None,
            allow_index_writes: false,
            explain_service: Arc::new(crate::cli::commands::explain::ExplainService::default()),
        }
    }

    /// Wire the watch-lane broadcaster; enables `subscriptions/listen`.
    pub fn with_broadcaster(
        mut self,
        broadcaster: Arc<crate::mcp::notifications::NotificationBroadcaster>,
    ) -> Self {
        self.broadcaster = Some(broadcaster);
        self
    }

    /// Replace the shared explain admission service (tests/embedding callers).
    #[must_use]
    pub fn with_explain_service(
        mut self,
        service: Arc<crate::cli::commands::explain::ExplainService>,
    ) -> Self {
        self.explain_service = service;
        self
    }

    /// Add document store for document search capability
    pub fn with_document_store(mut self, store: DocumentStore) -> Self {
        self.document_store = Some(Arc::new(RwLock::new(store)));
        self
    }

    /// Add document store from existing Arc (for sharing with watcher)
    pub fn with_document_store_arc(mut self, store: Arc<RwLock<DocumentStore>>) -> Self {
        self.document_store = Some(store);
        self
    }

    /// Get a reference to the facade Arc for external management (e.g., hot-reload)
    pub fn get_facade_arc(&self) -> Arc<RwLock<IndexFacade>> {
        self.facade.clone()
    }

    /// Send a notification when a file is re-indexed
    pub async fn notify_file_reindexed(&self, file_path: &str) {
        let peer_guard = self.peer.lock().await;
        if let Some(peer) = peer_guard.as_ref() {
            // Send a resource updated notification
            let _ = peer
                .notify_resource_updated(ResourceUpdatedNotificationParam::new(format!(
                    "file://{file_path}"
                )))
                .await;

            // Also send a logging message for visibility. Logging is deprecated by
            // SEP-2577; keep emitting it for client compatibility until rmcp removes it.
            #[allow(deprecated)]
            let _ = peer
                .notify_logging_message(
                    LoggingMessageNotificationParam::new(
                        LoggingLevel::Info,
                        serde_json::json!({
                            "action": "re-indexed",
                            "file": file_path
                        }),
                    )
                    .with_logger("codanna"),
                )
                .await;
        }
    }
}

/// Cache lifetime for list results. The tool list is static per
/// binary; `toolsListChanged` covers upgrades.
pub(crate) const LIST_CACHE_TTL_MS: u64 = 3_600_000;

#[tool_handler(router = self.tool_router)]
impl ServerHandler for CodeIntelligenceServer {
    // Suppresses the tool_handler-generated list_tools, which leaves
    // ttl_ms/cache_scope unset; 2026-07-28 requires both on list results.
    async fn list_tools(
        &self,
        _request: Option<rmcp::model::PaginatedRequestParams>,
        _context: rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<rmcp::model::ListToolsResult, rmcp::ErrorData> {
        Ok(rmcp::model::ListToolsResult {
            result_type: Some(rmcp::model::ResultType::COMPLETE),
            tools: self.tool_router.list_all(),
            meta: None,
            next_cursor: None,
            ttl_ms: Some(LIST_CACHE_TTL_MS),
            cache_scope: Some(rmcp::model::CacheScope::Private),
        })
    }

    /// Tool dispatch through the shared router, with the tool-parameter
    /// schema detail stripped from argument errors. Serde names the
    /// offending field; the full accepted set lives in the hint line the
    /// handlers append, never in the serde detail — a bad argument must
    /// not leak the tool's internal schema on any transport.
    async fn call_tool(
        &self,
        request: rmcp::model::CallToolRequestParams,
        context: rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<rmcp::model::CallToolResponse, rmcp::ErrorData> {
        use rmcp::handler::server::tool::ToolCallContext;
        let ctx = ToolCallContext::new(self, request, context);
        let response = self.tool_router.call(ctx).await?;
        Ok(sanitize_call_tool_response(response))
    }

    // The watch lane emits resource-level changes only; tool and prompt
    // categories are never accepted.
    fn accepted_subscription_filter(
        &self,
        requested: &rmcp::model::SubscriptionFilter,
    ) -> Option<rmcp::model::SubscriptionFilter> {
        let mut accepted = requested.clone();
        accepted.tools_list_changed = None;
        accepted.prompts_list_changed = None;
        Some(accepted)
    }

    async fn listen(
        &self,
        context: rmcp::service::SubscriptionContext,
    ) -> Result<(), rmcp::ErrorData> {
        use rmcp::service::SubscriptionSendError;
        use tokio::sync::broadcast::error::RecvError;

        let Some(broadcaster) = self.broadcaster.as_ref() else {
            // No watch lane wired (serve without file watching): hold the
            // stream open until the client cancels; nothing will flow.
            context.cancelled().await;
            return Ok(());
        };
        let mut events = broadcaster.subscribe();
        let sink = context.sink();

        loop {
            let send_result = tokio::select! {
                _ = context.cancelled() => break,
                event = events.recv() => match event {
                    Ok(crate::mcp::notifications::FileChangeEvent::FileReindexed { path }) => {
                        sink.notify_resource_updated(crate::mcp::notifications::resource_uri(&path)).await
                    }
                    Ok(_) => sink.notify_resource_list_changed().await,
                    Err(RecvError::Lagged(_)) => continue,
                    Err(RecvError::Closed) => break,
                },
            };
            match send_result {
                Ok(()) => {}
                // The client did not opt in to this category or URI;
                // the filter is doing its job, keep the stream open.
                Err(SubscriptionSendError::NotificationNotAccepted(_)) => {}
                Err(SubscriptionSendError::SubscriptionClosed) => break,
                Err(e) => {
                    tracing::debug!(target: "mcp", "listen send failed: {e}");
                    break;
                }
            }
        }
        Ok(())
    }

    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(
            ServerCapabilities::builder()
                .enable_tools()
                .enable_resources()
                .enable_resources_list_changed()
                .enable_resources_subscribe()
                .build(),
        )
        .with_server_info(
            Implementation::new("codanna", env!("CARGO_PKG_VERSION"))
                .with_title("Codanna Code Intelligence")
                .with_website_url("https://github.com/bartolli/codanna"),
        )
        .with_instructions(
            "This server provides code intelligence tools for analyzing this codebase. \
            WORKFLOW: For a composed answer to a natural-language question, call 'explain' once. For manual retrieval, start with 'semantic_search_with_context' or 'semantic_search_docs' to anchor on the right files and APIs - they provide the highest-quality context. \
            Then use 'find_symbol' and 'search_symbols' to lock onto exact files and kinds. \
            Treat 'get_calls', 'find_callers', and 'analyze_impact' as hints; confirm with code reading or tighter queries (unique names, kind filters). \
            Use 'search_documents' to find relevant project documentation (markdown files). \
            Use 'get_index_info' to understand what's indexed.",
        )
    }

    /// The protocol versions this server implements: the stateless
    /// generation and the legacy handshake generation. Older revisions
    /// negotiate up through the handshake fallback; anything newer than
    /// the stateless generation is not advertised until it is implemented.
    fn supported_protocol_versions(
        &self,
    ) -> std::borrow::Cow<'static, [rmcp::model::ProtocolVersion]> {
        use rmcp::model::ProtocolVersion;
        std::borrow::Cow::Borrowed(&[ProtocolVersion::V_2026_07_28, ProtocolVersion::V_2025_11_25])
    }

    async fn initialize(
        &self,
        request: InitializeRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<InitializeResult, McpError> {
        // Register client capabilities (required for MCP handshake)
        if context.peer.peer_info().is_none() {
            context.peer.set_peer_info(request.clone());
        }

        // Store the peer reference for sending notifications
        let mut peer_guard = self.peer.lock().await;
        *peer_guard = Some(context.peer.clone());
        drop(peer_guard);

        // Negotiate against the advertised versions so an implemented
        // revision is agreed and anything else falls back or fails closed
        // instead of silently serving the default.
        self.negotiate_initialize(&request)
    }

    async fn on_custom_request(
        &self,
        request: CustomRequest,
        _context: RequestContext<RoleServer>,
    ) -> Result<CustomResult, McpError> {
        match request.method.as_str() {
            "requests/codanna/force-reindex" => {
                if !self.allow_index_writes {
                    return Err(McpError::new(
                        ErrorCode::METHOD_NOT_FOUND,
                        "force-reindex is only available over stdio".to_string(),
                        None,
                    ));
                }
                self.handle_force_reindex(request).await
            }
            "requests/codanna/index-stats" => self.handle_index_stats().await,
            _ => Err(McpError::new(
                ErrorCode::METHOD_NOT_FOUND,
                format!("Unknown method: {}", request.method),
                None,
            )),
        }
    }
}

// Custom request handlers
impl CodeIntelligenceServer {
    /// Handle force-reindex request
    async fn handle_force_reindex(&self, request: CustomRequest) -> Result<CustomResult, McpError> {
        use std::time::Instant;

        let start = Instant::now();

        // A malformed `paths` value is an explicit error: the old
        // `.ok()` coercion silently escalated it to a full reindex of
        // every root — maximum work on malformed input.
        let paths: Option<Vec<String>> = match request
            .params
            .as_ref()
            .and_then(|params| params.get("paths"))
        {
            None => None,
            Some(value) => match serde_json::from_value::<Vec<String>>(value.clone()) {
                Ok(list) => Some(list),
                Err(e) => {
                    return Err(McpError::new(
                        ErrorCode::INVALID_PARAMS,
                        format!(
                            "force-reindex: invalid 'paths' parameter (expected an array of path strings): {e}"
                        ),
                        None,
                    ));
                }
            },
        };

        // Activity guard spans the deferred/resolve pairs below so the
        // explain pause gate sees the whole operation, not each root.
        // Spawn-blocked acquire before the facade lock: no guard is held
        // during the acquire and no tokio worker parks while contended,
        // so contention serializes without deadlock. IO faults propagate;
        // the operation must not run invisible to the pause gate.
        let activity_path = {
            let indexer = self.facade.read().await;
            indexer.settings().index_path.clone()
        };
        let _activity =
            match crate::io::file_lock::IndexActivity::acquire_async(activity_path).await {
                Ok(guard) => guard,
                Err(e) => {
                    return Err(McpError::new(
                        ErrorCode::INTERNAL_ERROR,
                        format!("force-reindex cannot signal index activity: {e}"),
                        None,
                    ));
                }
            };

        // Scopes are fixed before any write: the single facade entry point
        // owns canonicalize → containment → deferred walk, and the write
        // lock is released between roots so a large reindex does not starve
        // every read tool and the watcher.
        let scopes: Vec<std::path::PathBuf> = match paths {
            Some(list) => list.into_iter().map(std::path::PathBuf::from).collect(),
            None => {
                let indexer = self.facade.read().await;
                indexer.settings().indexing.indexed_paths.clone()
            }
        };
        let mut pending = crate::indexing::pipeline::PendingResolution::default();
        let mut total_reindexed = 0;
        let mut failed_roots: Vec<serde_json::Value> = Vec::new();
        let mut outside: Option<std::path::PathBuf> = None;
        for scope in &scopes {
            // The facade guard drops at the end of each iteration:
            // containment is decided inside `index_scope_deferred` on the
            // canonical path that is actually walked, so releasing between
            // roots cannot reopen the TOCTOU window.
            let result = {
                let mut indexer = self.facade.write().await;
                indexer.index_scope_deferred(scope, false, &mut pending)
            };
            match result {
                Ok(stats) => {
                    total_reindexed += stats.files_indexed;
                }
                Err(crate::IndexError::OutsideIndexedRoots { scope }) => {
                    outside = Some(scope);
                    break;
                }
                Err(e) => {
                    failed_roots.push(serde_json::json!({
                        "scope": crate::parsing::paths::render_absolute_path(scope).display().to_string(),
                        "error": e.to_string(),
                    }));
                    continue;
                }
            }
        }
        // No transactional promise across roots: Phase-1 rows for roots
        // before a refusal are already committed, so resolve their deferred
        // work instead of stranding it; the outside root indexes nothing.
        // A resolution failure is a visible partial write: report the
        // committed phase-one counts with the named incomplete step
        // instead of claiming a clean reindex.
        let resolve_error = {
            let mut indexer = self.facade.write().await;
            indexer.resolve_deferred(&pending).err()
        };
        if let Some(error) = resolve_error {
            let duration_ms = start.elapsed().as_millis() as u64;
            let symbols = {
                let indexer = self.facade.read().await;
                indexer.symbol_count()
            };
            return Ok(CustomResult(serde_json::json!({
                "reindexed": total_reindexed,
                "symbols": symbols,
                "duration_ms": duration_ms,
                "failed_roots": failed_roots,
                "incomplete_step": "resolve-deferred",
                "error": error.to_string(),
            })));
        }
        if let Some(scope) = outside {
            return Err(McpError::new(
                ErrorCode::INVALID_PARAMS,
                format!(
                    "force-reindex refused: '{}' is outside the registered indexed roots",
                    crate::parsing::paths::render_absolute_path(&scope).display()
                ),
                None,
            ));
        }
        let symbols = {
            let indexer = self.facade.read().await;
            indexer.symbol_count()
        };

        let duration_ms = start.elapsed().as_millis() as u64;

        if failed_roots.is_empty() {
            return Ok(CustomResult(serde_json::json!({
                "reindexed": total_reindexed,
                "symbols": symbols,
                "duration_ms": duration_ms
            })));
        }
        Ok(CustomResult(serde_json::json!({
            "reindexed": total_reindexed,
            "symbols": symbols,
            "duration_ms": duration_ms,
            "failed_roots": failed_roots,
        })))
    }

    /// Handle index-stats request
    async fn handle_index_stats(&self) -> Result<CustomResult, McpError> {
        let indexer = self.facade.read().await;

        let semantic = if let Some(metadata) = indexer.get_semantic_metadata() {
            let live_count = indexer.semantic_search_embedding_count();
            serde_json::json!({
                "enabled": true,
                "model": metadata.model_name,
                "embeddings": live_count,
                "dimensions": metadata.dimension
            })
        } else {
            serde_json::json!({
                "enabled": false
            })
        };

        Ok(CustomResult(serde_json::json!({
            "symbols": indexer.symbol_count(),
            "files": indexer.file_count(),
            "relationships": indexer.relationship_count(),
            "semantic": semantic
        })))
    }

    /// Send a custom notification to the connected client
    pub async fn notify_custom(
        &self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<(), ServiceError> {
        let peer_guard = self.peer.lock().await;
        if let Some(peer) = peer_guard.as_ref() {
            peer.send_notification(ServerNotification::CustomNotification(
                CustomNotification::new(method, Some(params)),
            ))
            .await?;
        }
        Ok(())
    }
}
