//! HTTP hardening: bounds and failure mappings for the streamable HTTP transports.
//!
//! The streamable HTTP service comes from an external crate; its defaults
//! favour compatibility over containment (unbounded sessions, raw serde
//! messages, transport-closed mapped to 500). This module owns the bounds
//! the server actually enforces and the client-visible failure shapes, in
//! one place, so both transports mount identical policy.

use std::time::Duration;

// ---------------------------------------------------------------------------
// Bounds, set from the measured baseline (see the calibration report).
// ---------------------------------------------------------------------------

/// Concurrent `/mcp` requests served at once. The control workload (8
/// clients × 4 sequential calls, all `tools/list`) peaks at 8 in flight;
/// 64 leaves 8× headroom while bounding handler fan-out and per-request
/// allocations on target hardware.
pub const MAX_CONCURRENT_REQUESTS: usize = 64;

/// Wall-clock bound for one `/mcp` exchange, headers and body. The control
/// workload answers `tools/list` in under 200ms end to end; 30s is ~150×
/// that, so a hung handler or a stalled client cannot hold a slot forever
/// while never firing on a healthy orchestrator.
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Largest accepted POST body. The largest legitimate `tools/call` in the
/// corpus (an `explain` with a long question plus full `_meta`) is under
/// 8KiB; 1MiB leaves two orders of magnitude of headroom while keeping one
/// request's allocation bounded. Matches the transport default the service
/// already enforces, so the axum layer and the transport agree.
pub const MAX_BODY_BYTES: usize = 1024 * 1024;

/// Live legacy sessions held at once. The control workload holds 8
/// sessions; 128 leaves 16× headroom while bounding the per-session worker
/// and channel footprint. Past the cap the server refuses with 429, never
/// by degrading answers.
pub const MAX_SESSIONS: usize = 128;

// ---------------------------------------------------------------------------
// Request/response failure mappings.
// ---------------------------------------------------------------------------

/// JSON-RPC parse-error body for a body that is not JSON. The id is null:
/// nothing parsable named a request.
fn parse_error_body() -> serde_json::Value {
    serde_json::json!({
        "jsonrpc": "2.0",
        "id": null,
        "error": {
            "code": -32700,
            "message": "Parse error: request body is not valid JSON",
        },
    })
}

/// JSON-RPC invalid-params body for a malformed `initialize`. The id echoes
/// the request when it parses; otherwise null.
fn invalid_initialize_body(id: Option<serde_json::Value>) -> serde_json::Value {
    serde_json::json!({
        "jsonrpc": "2.0",
        "id": id.unwrap_or(serde_json::Value::Null),
        "error": {
            "code": -32602,
            "message": "Invalid params: malformed initialize request",
        },
    })
}

/// One truth for oversize: 413 with a JSON-RPC body, matching the outer
/// `RequestBodyLimitLayer` (tower-http) which also refuses with 413. The
/// middleware's own buffering bound uses the same value so legitimate
/// requests never see either.
fn oversize_response() -> (axum::http::StatusCode, serde_json::Value) {
    (
        axum::http::StatusCode::PAYLOAD_TOO_LARGE,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": null,
            "error": {
                "code": -32602,
                "message": "Invalid params: request body too large",
            },
        }),
    )
}

/// One JSON-RPC timeout shape for framed requests: 408 with `-32602`.
/// Written against rmcp 3.11.0, whose transport surfaces timeouts as plain
/// text or not at all; the middleware owns the client-visible shape so both
/// transports agree. (rmcp exposes no structured timeout code to match on.)
fn timeout_response() -> (axum::http::StatusCode, serde_json::Value) {
    (
        axum::http::StatusCode::REQUEST_TIMEOUT,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": null,
            "error": {
                "code": -32602,
                "message": "Request timed out",
            },
        }),
    )
}

/// Empty-body (GET/DELETE) timeouts use the same JSON-RPC shape as framed
/// requests: one status, one code, one message. No plain-text branch.
fn empty_timeout_response() -> (axum::http::StatusCode, serde_json::Value) {
    timeout_response()
}

/// Whether a top-level JSON-RPC value is a malformed `initialize`: the
/// method names it but `params.protocolVersion` is absent or not a string.
/// A well-formed initialize (or any other method) passes through to the
/// transport untouched.
fn is_malformed_initialize(value: &serde_json::Value) -> bool {
    if value.get("method").and_then(|m| m.as_str()) != Some("initialize") {
        return false;
    }
    !value
        .get("params")
        .and_then(|p| p.get("protocolVersion"))
        .and_then(|v| v.as_str())
        .is_some()
}

/// Hardening middleware around `/mcp`: client framing faults become client
/// status codes with JSON-RPC bodies, never raw transport text.
///
/// - Unreadable bodies (truncated `Content-Length`, reset streams) → 400.
/// - Bodies that are not JSON → 400 with `-32700`.
/// - Oversize bodies → 413 with `-32602` (same as the outer body-limit layer).
/// - A method-`initialize` body with malformed params → 400 with `-32602`,
///   instead of the transport's `Session ID is required`.
/// - Timeouts (empty-body and framed) → 408 with one JSON-RPC shape.
/// - Anything else passes through; the response mapper below handles the
///   transport's own failure shapes.
pub async fn hardening_request_middleware(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Result<axum::response::Response, axum::http::StatusCode> {
    use axum::body::{Body, to_bytes};

    let (mut parts, body) = req.into_parts();
    // Bound the buffering itself: the outer body-limit layer also enforces
    // this, but the middleware must not allocate unboundedly on the way
    // there. A declared `Content-Length` past the bound refuses 413
    // immediately, matching the outer layer; other buffering failures
    // (truncated frames, reset streams) are 400, never 413.
    if let Some(declared) = parts
        .headers
        .get(axum::http::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<usize>().ok())
    {
        if declared > MAX_BODY_BYTES {
            let (status, payload) = oversize_response();
            return Ok(axum::http::Response::builder()
                .status(status)
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(Body::from(payload.to_string()))
                .expect("hardening oversize builds"));
        }
    }
    // Deadline starts before ingress buffering and covers handler
    // response establishment, not the lifetime of a valid SSE stream:
    // a stalled sender cannot hold a slot past the bound while the
    // outer body-limit layer still agrees on the same 413 shape.
    let bytes = match tokio::time::timeout(REQUEST_TIMEOUT, to_bytes(body, MAX_BODY_BYTES)).await
    {
        Ok(Ok(b)) => b,
        Ok(Err(e)) => {
            let message = e.to_string();
            // The buffering bound itself reports the limit; anything else is
            // an unreadable body (truncated `Content-Length`, reset stream).
            if message.contains("limit") || message.contains("too large") {
                let (status, payload) = oversize_response();
                return Ok(axum::http::Response::builder()
                    .status(status)
                    .header(axum::http::header::CONTENT_TYPE, "application/json")
                    .body(Body::from(payload.to_string()))
                    .expect("hardening oversize builds"));
            }
            return Ok(axum::http::Response::builder()
                .status(axum::http::StatusCode::BAD_REQUEST)
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "jsonrpc": "2.0",
                        "id": null,
                        "error": {
                            "code": -32602,
                            "message": "Invalid params: request body could not be read",
                        },
                    })
                    .to_string(),
                ))
                .expect("hardening 400 builds"));
        }
        Err(_) => {
            let (status, payload) = timeout_response();
            return Ok(axum::http::Response::builder()
                .status(status)
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(Body::from(payload.to_string()))
                .expect("hardening 408 builds"));
        }
    };

    // Empty bodies (GET for SSE streams, DELETE for session close) carry no
    // JSON to validate; forward untouched, still under the timeout.
    if bytes.is_empty() {
        let req = axum::extract::Request::from_parts(parts, Body::from(bytes));
        let response = match tokio::time::timeout(REQUEST_TIMEOUT, next.run(req)).await {
            Ok(response) => response,
            Err(_) => {
                let (status, payload) = empty_timeout_response();
                return Ok(axum::http::Response::builder()
                    .status(status)
                    .header(axum::http::header::CONTENT_TYPE, "application/json")
                    .body(Body::from(payload.to_string()))
                    .expect("hardening 408 builds"));
            }
        };
        return Ok(response);
    }

    let value: serde_json::Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => {
            return Ok(axum::http::Response::builder()
                .status(axum::http::StatusCode::BAD_REQUEST)
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(Body::from(parse_error_body().to_string()))
                .expect("hardening 400 builds"));
        }
    };

    if is_malformed_initialize(&value) {
        let id = value.get("id").cloned();
        return Ok(axum::http::Response::builder()
            .status(axum::http::StatusCode::BAD_REQUEST)
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .body(Body::from(invalid_initialize_body(id).to_string()))
            .expect("hardening 400 builds"));
    }

    // Forward with the buffered body restored. The `Content-Length`
    // may no longer match after buffering; hyper recomputes framing
    // from the new body, so drop it to avoid a mismatch hang. The inner
    // service (transport + handlers) runs under the request timeout: a
    // hung handler becomes 408, never an unbounded slot hold. This is the
    // header/body timeout bound (the tower `TimeoutLayer` shape is not
    // used as a `Router` layer because its `BoxError` is incompatible
    // with axum's `Infallible` router error; the bound itself is what
    // the gate requires).
    parts.headers.remove(axum::http::header::CONTENT_LENGTH);
    let req = axum::extract::Request::from_parts(parts, Body::from(bytes));
    let response = match tokio::time::timeout(REQUEST_TIMEOUT, next.run(req)).await {
        Ok(response) => response,
        Err(_) => {
            let (status, payload) = timeout_response();
            return Ok(axum::http::Response::builder()
                .status(status)
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(Body::from(payload.to_string()))
                .expect("hardening 408 builds"));
        }
    };
    Ok(map_transport_failures(response).await)
}

/// Map the transport's own failure shapes to the client-visible contract.
/// Only buffered (non-streaming) responses are inspected; SSE streams pass
/// through untouched so subscriptions never block on buffering.
///
/// Written against rmcp 3.11.0, which surfaces framing faults as English
/// text with no structured code (500 with "session cap", 415 with "fail to
/// deserialize", 500 with "Failed to read request body", 400 with
/// "Session ID is required"). The match below is English-text based because
/// the transport exposes nothing else; no structured-code detection is
/// introduced here.
async fn map_transport_failures(response: axum::response::Response) -> axum::response::Response {
    use axum::body::{Body, to_bytes};

    let status = response.status();
    let content_type = response
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    if content_type.contains("text/event-stream") {
        return response;
    }

    // Only the transport's framing faults are mapped; everything else
    // (auth 401s, origin 403s, tool results) passes through byte-identical.
    let session_cap = status == axum::http::StatusCode::INTERNAL_SERVER_ERROR;
    let bad_request_shapes = status == axum::http::StatusCode::BAD_REQUEST
        || status == axum::http::StatusCode::UNSUPPORTED_MEDIA_TYPE
        || session_cap;
    if !bad_request_shapes {
        return response;
    }

    let (mut parts, body) = response.into_parts();
    let bytes = match to_bytes(body, MAX_BODY_BYTES).await {
        Ok(b) => b,
        Err(_) => {
            parts.status = axum::http::StatusCode::BAD_REQUEST;
            return axum::http::Response::from_parts(
                parts,
                Body::from(
                    serde_json::json!({
                        "jsonrpc": "2.0",
                        "id": null,
                        "error": {"code": -32602, "message": "Invalid params: response body could not be read"},
                    })
                    .to_string(),
                ),
            );
        }
    };
    let text = String::from_utf8_lossy(&bytes);

    // Session cap → 429 with a server-busy code, never 500 and never
    // Invalid-params. Only the bound and count travel; the transport's
    // English prefix stays out of the client-visible body.
    if session_cap && text.contains("session cap") {
        parts.status = axum::http::StatusCode::TOO_MANY_REQUESTS;
        parts.headers.insert(
            axum::http::header::CONTENT_TYPE,
            axum::http::HeaderValue::from_static("application/json"),
        );
        let counts = text
            .find('(')
            .and_then(|start| text[start..].find(')').map(|end| text[start..=start + end].to_string()))
            .unwrap_or_default();
        let message = if counts.is_empty() {
            "server busy: session cap reached".to_string()
        } else {
            format!("server busy: session cap reached {counts}")
        };
        return axum::http::Response::from_parts(
            parts,
            Body::from(
                serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": {
                        "code": -32000,
                        "message": message,
                    },
                })
                .to_string(),
            ),
        );
    }

    // Malformed JSON bodies the transport rejected with 415 → 400/-32700.
    if text.contains("fail to deserialize request body") || text.contains("fail to deserialize") {
        parts.status = axum::http::StatusCode::BAD_REQUEST;
        parts.headers.insert(
            axum::http::header::CONTENT_TYPE,
            axum::http::HeaderValue::from_static("application/json"),
        );
        return axum::http::Response::from_parts(parts, Body::from(parse_error_body().to_string()));
    }

    // Body-read failures the transport mapped to 500 → 400.
    if text.contains("Failed to read request body") {
        parts.status = axum::http::StatusCode::BAD_REQUEST;
        parts.headers.insert(
            axum::http::header::CONTENT_TYPE,
            axum::http::HeaderValue::from_static("application/json"),
        );
        return axum::http::Response::from_parts(
            parts,
            Body::from(
                serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": {"code": -32602, "message": "Invalid params: request body could not be read"},
                })
                .to_string(),
            ),
        );
    }

    // A malformed `initialize` the transport did not recognise as such
    // ("Session ID is required") → -32602. The request mapper above
    // already answers well-formed recognisable cases; this covers any
    // shape that slipped through (e.g. non-object bodies the JSON parse
    // accepted but the transport still routes as non-initialize).
    if text.contains("Session ID is required") {
        parts.status = axum::http::StatusCode::BAD_REQUEST;
        parts.headers.insert(
            axum::http::header::CONTENT_TYPE,
            axum::http::HeaderValue::from_static("application/json"),
        );
        return axum::http::Response::from_parts(
            parts,
            Body::from(invalid_initialize_body(None).to_string()),
        );
    }

    axum::http::Response::from_parts(parts, Body::from(bytes))
}

#[cfg(test)]
mod sanitizer_tests {
    use crate::mcp::service::sanitize_tool_param_error;

    #[test]
    fn strips_expected_one_of_from_unknown_field() {
        let raw = "unknown field `bogus`, expected one of `query`, `limit`, `kind`";
        assert_eq!(
            sanitize_tool_param_error(raw),
            "unknown field `bogus`",
            "schema detail is stripped, the field name stays"
        );
    }

    #[test]
    fn strips_expected_variants_from_enum() {
        let raw = "unknown variant `yaml`, expected `markdown` or `json`";
        assert_eq!(
            sanitize_tool_param_error(raw),
            "unknown variant `yaml`",
            "accepted variants are not leaked"
        );
    }

    #[test]
    fn leaves_plain_messages_untouched() {
        let raw = "unknown field `bogus`";
        assert_eq!(sanitize_tool_param_error(raw), raw);
        let raw = "invalid symbol_id `x`";
        assert_eq!(sanitize_tool_param_error(raw), raw);
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::map_transport_failures;
    use axum::body::{Body, to_bytes};

    async fn body_text(response: axum::response::Response) -> (axum::http::StatusCode, String) {
        let status = response.status();
        let (parts, body) = response.into_parts();
        let bytes = to_bytes(body, usize::MAX).await.expect("body reads");
        let _ = parts;
        (status, String::from_utf8_lossy(&bytes).to_string())
    }

    fn plain(status: axum::http::StatusCode, text: &str) -> axum::response::Response {
        axum::http::Response::builder()
            .status(status)
            .header(axum::http::header::CONTENT_TYPE, "text/plain")
            .body(Body::from(text.to_string()))
            .expect("test response builds")
    }

    #[tokio::test]
    async fn session_cap_500_becomes_429() {
        let response = plain(
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            "Encounter an error when create session: session cap reached (128/128 live sessions)",
        );
        let (status, body) = body_text(map_transport_failures(response).await).await;
        assert_eq!(
            status,
            axum::http::StatusCode::TOO_MANY_REQUESTS,
            "the cap refuses with 429, never 500\n{body}"
        );
        let payload: serde_json::Value =
            serde_json::from_str(&body).expect("cap body is JSON-RPC");
        assert_eq!(
            payload["error"]["code"], -32000,
            "capacity uses the server-busy code, never Invalid-params\n{body}"
        );
        assert!(
            body.contains("128/128"),
            "refusal carries bound + count\n{body}"
        );
        assert!(
            !body.contains("Encounter an error"),
            "transport prefix stays out of the client-visible body\n{body}"
        );
    }

    #[tokio::test]
    async fn malformed_json_415_becomes_400_parse_error() {
        let response = plain(
            axum::http::StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "fail to deserialize request body key must be a string at line 1 column 2",
        );
        let (status, body) = body_text(map_transport_failures(response).await).await;
        assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
        let payload: serde_json::Value =
            serde_json::from_str(&body).expect("mapped body is JSON-RPC");
        assert_eq!(payload["error"]["code"], -32700);
    }

    #[tokio::test]
    async fn body_read_500_becomes_400() {
        let response = plain(
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to read request body: connection reset",
        );
        let (status, body) = body_text(map_transport_failures(response).await).await;
        assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
        let payload: serde_json::Value =
            serde_json::from_str(&body).expect("mapped body is JSON-RPC");
        assert_eq!(payload["error"]["code"], -32602);
    }

    #[tokio::test]
    async fn session_required_becomes_invalid_params() {
        let response = plain(
            axum::http::StatusCode::BAD_REQUEST,
            "Bad Request: Session ID is required",
        );
        let (status, body) = body_text(map_transport_failures(response).await).await;
        assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
        let payload: serde_json::Value =
            serde_json::from_str(&body).expect("mapped body is JSON-RPC");
        assert_eq!(payload["error"]["code"], -32602);
        assert!(!body.contains("Session ID is required"));
    }

    #[tokio::test]
    async fn auth_and_tool_results_pass_through() {
        for (status, text) in [
            (
                axum::http::StatusCode::UNAUTHORIZED,
                "missing or invalid bearer token",
            ),
            (
                axum::http::StatusCode::OK,
                "failed to deserialize parameters: unknown field `bogus`",
            ),
        ] {
            let response = plain(status, text);
            let (mapped_status, mapped_body) =
                body_text(map_transport_failures(response).await).await;
            assert_eq!(mapped_status, status, "non-framing shapes are untouched");
            assert_eq!(mapped_body, text, "bodies pass through byte-identical");
        }
    }
}

// ---------------------------------------------------------------------------
// Session cap.
// ---------------------------------------------------------------------------

/// Error when the session cap is reached. Carried out of the session
/// manager and mapped to 429 by the hardening middleware; never a 500.
#[derive(Debug, thiserror::Error)]
#[error("session cap reached ({current}/{max} live sessions)")]
pub struct SessionCapError {
    current: usize,
    max: usize,
}

/// The session-manager error: either the inner manager failed, or the cap
/// refused the create. Carrying both keeps every delegated method honest:
///
/// only `create_session` can produce the cap variant.
#[derive(Debug, thiserror::Error)]
pub enum CappedSessionError {
    /// The live-session bound refused a new session.
    #[error(transparent)]
    Cap(#[from] SessionCapError),
    /// Anything the wrapped manager reports.
    #[error(transparent)]
    Inner(
        #[from] rmcp::transport::streamable_http_server::session::local::LocalSessionManagerError,
    ),
}

/// A `LocalSessionManager` with a bound on live sessions. Every method
/// delegates; `create_session` claims a local slot before delegating and
/// refuses past [`MAX_SESSIONS`] with a typed [`SessionCapError`] the response
/// mapper turns into 429. Slots release on delegation error and on the first
/// definitive `close_session` for a live session identity, so the bound is
/// hard without touching rmcp internals.
///
/// Release is by session identity, never by `Ok` count: the transport
/// reports a missing session as a successful close, so decrementing on
/// every `Ok` would recycle one slot twice and admit past the cap.
pub struct CappedSessionManager {
    inner: rmcp::transport::streamable_http_server::session::local::LocalSessionManager,
    max: usize,
    live: std::sync::atomic::AtomicUsize,
    live_ids: parking_lot::Mutex<std::collections::HashSet<rmcp::transport::common::server_side_http::SessionId>>,
}

impl Default for CappedSessionManager {
    fn default() -> Self {
        Self::new(MAX_SESSIONS)
    }
}

impl CappedSessionManager {
    /// Cap on live sessions.
    pub fn new(max: usize) -> Self {
        Self {
            inner: rmcp::transport::streamable_http_server::session::local::LocalSessionManager::default(),
            max,
            live: std::sync::atomic::AtomicUsize::new(0),
            live_ids: parking_lot::Mutex::new(std::collections::HashSet::new()),
        }
    }
}

impl rmcp::transport::streamable_http_server::session::SessionManager for CappedSessionManager {
    type Error = CappedSessionError;
    type Transport =
        <rmcp::transport::streamable_http_server::session::local::LocalSessionManager as rmcp::transport::streamable_http_server::session::SessionManager>::Transport;

    async fn create_session(
        &self,
    ) -> Result<
        (
            rmcp::transport::common::server_side_http::SessionId,
            Self::Transport,
        ),
        Self::Error,
    > {
        let claimed = self.live.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
        if claimed > self.max {
            self.live.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            return Err(CappedSessionError::Cap(SessionCapError {
                current: claimed - 1,
                max: self.max,
            }));
        }
        match self.inner.create_session().await {
            Ok((id, transport)) => {
                self.live_ids.lock().insert(id.clone());
                Ok((id, transport))
            }
            Err(e) => {
                self.live.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                Err(CappedSessionError::Inner(e))
            }
        }
    }

    async fn initialize_session(
        &self,
        id: &rmcp::transport::common::server_side_http::SessionId,
        message: rmcp::model::ClientJsonRpcMessage,
    ) -> Result<rmcp::model::ServerJsonRpcMessage, Self::Error> {
        Ok(self.inner.initialize_session(id, message).await?)
    }

    async fn has_session(
        &self,
        id: &rmcp::transport::common::server_side_http::SessionId,
    ) -> Result<bool, Self::Error> {
        Ok(self.inner.has_session(id).await?)
    }

    async fn close_session(
        &self,
        id: &rmcp::transport::common::server_side_http::SessionId,
    ) -> Result<(), Self::Error> {
        let result = self.inner.close_session(id).await.map_err(CappedSessionError::Inner);
        // Retire by identity exactly once: an unknown or already-closed
        // id reports `Ok` from the transport but never held a slot.
        if result.is_ok() && self.live_ids.lock().remove(id) {
            self.live.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        }
        result
    }

    async fn create_stream(
        &self,
        id: &rmcp::transport::common::server_side_http::SessionId,
        message: rmcp::model::ClientJsonRpcMessage,
    ) -> Result<
        impl futures::Stream<Item = rmcp::transport::common::server_side_http::ServerSseMessage>
        + Send
        + Sync
        + 'static,
        Self::Error,
    > {
        self.inner
            .create_stream(id, message)
            .await
            .map_err(Into::into)
    }

    async fn accept_message(
        &self,
        id: &rmcp::transport::common::server_side_http::SessionId,
        message: rmcp::model::ClientJsonRpcMessage,
    ) -> Result<(), Self::Error> {
        Ok(self.inner.accept_message(id, message).await?)
    }

    async fn create_standalone_stream(
        &self,
        id: &rmcp::transport::common::server_side_http::SessionId,
    ) -> Result<
        impl futures::Stream<Item = rmcp::transport::common::server_side_http::ServerSseMessage>
        + Send
        + Sync
        + 'static,
        Self::Error,
    > {
        self.inner
            .create_standalone_stream(id)
            .await
            .map_err(Into::into)
    }

    async fn resume(
        &self,
        id: &rmcp::transport::common::server_side_http::SessionId,
        last_event_id: String,
    ) -> Result<
        impl futures::Stream<Item = rmcp::transport::common::server_side_http::ServerSseMessage>
        + Send
        + Sync
        + 'static,
        Self::Error,
    > {
        self.inner
            .resume(id, last_event_id)
            .await
            .map_err(Into::into)
    }
}

#[cfg(test)]
mod session_cap_tests {
    use super::CappedSessionManager;
    use rmcp::transport::streamable_http_server::session::SessionManager as _;

    #[tokio::test]
    async fn refuses_past_the_cap_and_releases_on_close() {
        let manager = CappedSessionManager::new(1);
        let (id, _transport) = manager.create_session().await.expect("first fits");
        let err = match manager.create_session().await {
            Ok(_) => panic!("second past a cap of 1 refuses"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("session cap"),
            "refusal names the bound: {err}"
        );
        manager.close_session(&id).await.expect("close releases");
        manager
            .create_session()
            .await
            .expect("a released slot fits again");
    }

    #[tokio::test]
    async fn concurrent_burst_admits_exactly_to_cap() {
        let manager = std::sync::Arc::new(CappedSessionManager::new(5));
        let mut handles = Vec::new();
        for _ in 0..20 {
            let manager = std::sync::Arc::clone(&manager);
            handles.push(tokio::spawn(async move {
                manager.create_session().await.is_ok()
            }));
        }
        let mut admitted = 0;
        for handle in handles {
            if handle.await.expect("task joins") {
                admitted += 1;
            }
        }
        assert_eq!(
            admitted, 5,
            "burst admits exactly to cap, never overshoots"
        );
    }

    #[tokio::test]
    async fn duplicate_close_releases_exactly_once() {
        // The transport reports a missing session as success; the cap
        // must retire by identity, so a second close cannot recycle.
        let manager = CappedSessionManager::new(1);
        let (id, _transport) = manager.create_session().await.expect("first fits");
        assert!(manager.create_session().await.is_err(), "cap holds at one");
        manager.close_session(&id).await.expect("first close ok");
        // Duplicate and unknown closes succeed at the transport but free nothing.
        manager.close_session(&id).await.expect("duplicate close ok");
        let unknown: rmcp::transport::common::server_side_http::SessionId =
            "missing-session".into();
        manager.close_session(&unknown).await.expect("unknown close ok");
        // Exactly one slot freed: one new session fits, the next refuses.
        manager.create_session().await.expect("one slot freed");
        assert!(
            manager.create_session().await.is_err(),
            "no double recycle past the cap"
        );
    }
}

#[cfg(test)]
mod consistency_tests {
    #[tokio::test]
    async fn oversize_uses_one_truth() {
        let (status, _) = super::oversize_response();
        assert_eq!(
            status,
            axum::http::StatusCode::PAYLOAD_TOO_LARGE,
            "oversize is 413 everywhere the bound is enforced"
        );
    }

    #[tokio::test]
    async fn timeout_shapes_match() {
        let framed = super::timeout_response();
        let empty = super::empty_timeout_response();
        assert_eq!(framed.0, empty.0, "one status for timeouts");
        assert_eq!(
            framed.1["error"]["code"], empty.1["error"]["code"],
            "one JSON-RPC code for timeouts"
        );
    }
}
