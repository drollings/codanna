//! Self-describing bearer auth for the HTTP(S) transports.
//!
//! The OAuth surface exists for **discovery**, not authentication: the
//! metadata advertises the mode, and `/oauth/register`, `/oauth/authorize`
//! and `/oauth/token` **refuse to issue** — a token obtainable from the
//! server itself would be pointless. The bearer secret is the merged
//! `[server] token` after the config stack merge (env wins by merge order),
//! or randomly generated per process and printed once at startup; it is never
//! a compile-time constant and never obtainable from the server.
//!
//! One module serves both transports (DRY): the HTTP and HTTPS servers
//! mount the same OAuth router and the same middleware.

use std::sync::Arc;

use axum::{
    Json,
    extract::Query,
    http::{HeaderMap, HeaderValue, StatusCode},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
};

/// How the bearer secret was established. Self-described at every layer
/// before the client commits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthMode {
    /// Operator-configured via the merged `[server] token` (env wins by stack order).
    Configured,
    /// Randomly generated per process, printed once at startup.
    Ephemeral,
}

impl AuthMode {
    /// Stable wire value for `codanna_auth_mode`.
    pub fn name(self) -> &'static str {
        match self {
            AuthMode::Configured => "configured",
            AuthMode::Ephemeral => "ephemeral",
        }
    }

    /// Human line for banners and refusal bodies.
    pub fn describe(self) -> &'static str {
        match self {
            AuthMode::Configured => {
                "bearer token from operator configuration (merged [server] token)"
            }
            AuthMode::Ephemeral => {
                "per-process bearer token (printed once at startup, never issued over the wire)"
            }
        }
    }
}

/// Resolved bearer auth: the mode plus the secret. Cloned into every
/// middleware and handler that needs it.
#[derive(Debug, Clone)]
pub struct AuthState {
    mode: AuthMode,
    secret: String,
}

impl AuthState {
    /// Resolve the secret from the merged stack value only: `config.server.token`
    /// already reflects env-wins ordering via the merge, so no ambient read here.
    /// Never a compile-time constant.
    pub fn resolve(config: &crate::Settings) -> std::io::Result<Self> {
        if let Some(token) = config
            .server
            .token
            .as_deref()
            .filter(|t| !t.trim().is_empty())
        {
            return Ok(Self {
                mode: AuthMode::Configured,
                secret: token.to_string(),
            });
        }
        let secret = random_token().map_err(|e| {
            std::io::Error::new(
                e.kind(),
                format!("cannot mint ephemeral bearer token: {e}"),
            )
        })?;
        Ok(Self {
            mode: AuthMode::Ephemeral,
            secret,
        })
    }

    /// Test hook: fixed secret, configured mode.
    #[cfg(test)]
    pub fn for_tests(secret: &str) -> Self {
        Self {
            mode: AuthMode::Configured,
            secret: secret.to_string(),
        }
    }

    pub fn mode(&self) -> AuthMode {
        self.mode
    }

    fn verify(&self, header: Option<&str>) -> bool {
        match header.and_then(|h| h.strip_prefix("Bearer ")) {
            Some(presented) => {
                // Constant-time comparison: the secret is not a password,
                // but there is no reason to leak its prefix through timing.
                constant_time_eq(presented.as_bytes(), self.secret.as_bytes())
            }
            None => false,
        }
    }

    fn unauthorized(&self) -> Response {
        let body = serde_json::json!({
            "error": "unauthorized",
            "error_description": format!(
                "missing or invalid bearer token (auth mode: {}, {})",
                self.mode.name(),
                self.mode.describe(),
            ),
            "codanna_auth_mode": self.mode.name(),
        });
        let mut response = (StatusCode::UNAUTHORIZED, Json(body)).into_response();
        response.headers_mut().insert(
            axum::http::header::WWW_AUTHENTICATE,
            HeaderValue::from_static("Bearer realm=\"codanna\", error=\"invalid_token\""),
        );
        response
    }

    fn stub_refusal(&self, detail: &str) -> (StatusCode, Json<serde_json::Value>) {
        (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": "access_denied",
                "error_description": format!("{detail} (auth mode: {}, {})", self.mode.name(), self.mode.describe()),
                "codanna_auth_mode": self.mode.name(),
            })),
        )
    }
}

/// Generate a per-process secret. Not a password hash input — just
/// unguessable bytes rendered as text.
/// Generate a per-process secret: 256 bits from the OS, hex-rendered.
/// File locking is already Linux-only in this tree; so is this.
fn random_token() -> std::io::Result<String> {
    random_token_from(std::path::Path::new("/dev/urandom"))
}

/// Mint from an explicit entropy source so tests can inject a failure
/// without touching the real device.
fn random_token_from(path: &std::path::Path) -> std::io::Result<String> {
    #[cfg(unix)]
    {
        use std::io::Read as _;
        let mut bytes = [0u8; 32];
        std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut bytes))?;
        Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "per-process bearer tokens require a unix target",
        ))
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Escape caller-controlled text for the authorize page. Nothing
/// interpolated into HTML goes out raw.
fn escape_html(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Whether `redirect_uri` is usable for an OAuth error redirect: an
/// absolute http(s) URL. There are no registration records to check
/// against — registration is refused — so validation is syntactic.
fn usable_redirect_uri(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    (lower.starts_with("http://") || lower.starts_with("https://"))
        && !raw.contains(char::is_whitespace)
        && raw.len() < 2048
}

/// The OAuth surface both transports mount: discovery metadata plus
/// endpoints that refuse to issue.
pub fn oauth_router(auth: Arc<AuthState>, scheme: &str, issuer_base: String) -> axum::Router {
    let base = format!("{scheme}://{issuer_base}");
    axum::Router::new()
        .route(
            "/.well-known/oauth-authorization-server",
            get({
                let auth = Arc::clone(&auth);
                let base = base.clone();
                move || {
                    let auth = Arc::clone(&auth);
                    let base = base.clone();
                    async move { metadata(auth, base).await }
                }
            }),
        )
        .route(
            "/oauth/register",
            post({
                let auth = Arc::clone(&auth);
                move |payload: Json<serde_json::Value>| {
                    let auth = Arc::clone(&auth);
                    async move { register(auth, payload).await }
                }
            }),
        )
        .route(
            "/oauth/token",
            post({
                let auth = Arc::clone(&auth);
                move |body: String| {
                    let auth = Arc::clone(&auth);
                    async move { token(auth, body).await }
                }
            }),
        )
        .route(
            "/oauth/authorize",
            get({
                let auth = Arc::clone(&auth);
                move |params: Query<std::collections::HashMap<String, String>>| {
                    let auth = Arc::clone(&auth);
                    async move { authorize(auth, params).await }
                }
            }),
        )
}

async fn metadata(auth: Arc<AuthState>, base: String) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "issuer": base,
        "authorization_endpoint": format!("{base}/oauth/authorize"),
        "token_endpoint": format!("{base}/oauth/token"),
        "registration_endpoint": format!("{base}/oauth/register"),
        "scopes_supported": ["mcp"],
        "response_types_supported": ["code"],
        "grant_types_supported": ["authorization_code"],
        "code_challenge_methods_supported": ["S256", "plain"],
        "token_endpoint_auth_methods_supported": ["none"],
        "codanna_auth_mode": auth.mode().name(),
    }))
}

async fn register(
    auth: Arc<AuthState>,
    payload: Json<serde_json::Value>,
) -> (StatusCode, Json<serde_json::Value>) {
    tracing::warn!(
        target: "auth",
        "OAuth stub: refusing registration for {:?}",
        payload.get("client_name")
    );
    auth.stub_refusal("client registration is disabled: this server issues no credentials")
}

async fn token(auth: Arc<AuthState>, body: String) -> (StatusCode, Json<serde_json::Value>) {
    let params: std::collections::HashMap<String, String> =
        serde_urlencoded::from_str(&body).unwrap_or_default();
    tracing::warn!(
        target: "auth",
        "OAuth stub: refusing token grant {:?}",
        params.get("grant_type"),
    );
    auth.stub_refusal("token issuance is disabled: this server issues no credentials")
}

async fn authorize(
    auth: Arc<AuthState>,
    Query(params): Query<std::collections::HashMap<String, String>>,
) -> Response {
    let mode = auth.mode();
    // Prefer a 302 error redirect over inline script when the caller
    // supplies a usable redirect target; otherwise render the refusal page.
    // Query and fragment are preserved: existing `?a=b` stays, `#frag` stays
    // trailing, and the error triple appends as parameters. Targets that
    // cannot become a header value fall back to the page, never a
    // headerless 302.
    if let Some(target) = params
        .get("redirect_uri")
        .filter(|u| usable_redirect_uri(u))
    {
        let state = params.get("state").cloned().unwrap_or_default();
        let description = format!(
            "authorization is disabled: this server issues no credentials (auth mode: {})",
            mode.name(),
        );
        if let Some(location) =
            error_redirect_location(target, "access_denied", &description, &state)
        {
            let mut response = (StatusCode::FOUND, "").into_response();
            if let Ok(value) = location.parse::<HeaderValue>() {
                response
                    .headers_mut()
                    .insert(axum::http::header::LOCATION, value);
                insert_security_headers(response.headers_mut());
                return response;
            }
        }
        // Unparseable target: fall through to the page below.
    }
    let page = format!(
        r#"<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Authorization unavailable</title>
</head>
<body>
<h1>Authorization unavailable</h1>
<p>This server issues no credentials. Authentication uses a bearer token
(auth mode: {mode}, {describe}). Configure the token client-side; nothing
here will hand you one.</p>
</body>
</html>"#,
        mode = escape_html(mode.name()),
        describe = escape_html(mode.describe()),
    );
    let mut response = (StatusCode::OK, Html(page)).into_response();
    insert_security_headers(response.headers_mut());
    response
}

fn urlencode(text: &str) -> String {
    let mut out = String::new();
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || b"-_.~".contains(&byte) {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// Build an OAuth error redirect that preserves the caller's query and
/// fragment: `?existing=1` stays, `#frag` stays trailing, and the error
/// triple appends with `&` (or `?` when no query exists). Returns `None`
/// when the target cannot be split into a well-formed base (unclosed
/// bracket, empty host), letting the caller fall back to the refusal page.
fn error_redirect_location(
    target: &str,
    error: &str,
    error_description: &str,
    state: &str,
) -> Option<String> {
    if !usable_redirect_uri(target) || !target.is_ascii() {
        return None;
    }
    let (before_fragment, fragment) = match target.find('#') {
        Some(i) => (&target[..i], Some(&target[i + 1..])),
        None => (target, None),
    };
    let (base, existing) = match before_fragment.find('?') {
        Some(i) => (&before_fragment[..i], Some(&before_fragment[i + 1..])),
        None => (before_fragment, None),
    };
    if base.is_empty() {
        return None;
    }
    let tail = format!(
        "error={}&error_description={}&state={}",
        urlencode(error),
        urlencode(error_description),
        urlencode(state)
    );
    let query = match existing {
        Some(q) if !q.is_empty() => format!("{q}&{tail}"),
        _ => tail,
    };
    let mut location = format!("{base}?{query}");
    if let Some(frag) = fragment {
        location.push('#');
        location.push_str(frag);
    }
    Some(location)
}

fn insert_security_headers(headers: &mut HeaderMap) {
    headers.insert(
        "content-security-policy",
        HeaderValue::from_static("default-src 'none'"),
    );
    headers.insert(
        "x-content-type-options",
        HeaderValue::from_static("nosniff"),
    );
}

/// Bearer-token gate for `/mcp`: mount with `axum::middleware::from_fn`
/// closed over the [`AuthState`]; the decision lives in [`check_bearer`].
/// Every 401 carries `WWW-Authenticate` and a body naming the mode.
/// CORS preflight (`OPTIONS`) bypasses auth.
///
/// ```ignore
/// .layer(axum::middleware::from_fn({
///     let auth = Arc::clone(&auth);
///     move |req: axum::extract::Request, next: axum::middleware::Next| {
///         let auth = Arc::clone(&auth);
///         async move {
///             match crate::mcp::auth::check_bearer(&auth, req.headers(), req.method()).await {
///                 Ok(()) => Ok(next.run(req).await),
///                 Err(response) => Err(response),
///             }
///         }
///     }
/// }))
/// ```
/// Apply the bearer gate to a request. Split out of the middleware so unit
/// tests can drive the decision without a server.
pub async fn check_bearer(
    auth: &AuthState,
    headers: &HeaderMap,
    method: &axum::http::Method,
) -> Result<(), Response> {
    if method == axum::http::Method::OPTIONS {
        return Ok(());
    }
    let presented = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());
    if auth.verify(presented) {
        Ok(())
    } else {
        Err(auth.unauthorized())
    }
}

/// Origin validation, enabled by default: an explicit allowlist is
/// enforced when configured; otherwise a present `Origin` must match the
/// request `Host` (same-origin). Absent `Origin` (non-browser clients)
/// always passes. Mount like [`bearer_middleware`], deciding through
/// [`check_origin`]. Canonicalized via the shared `fluent_llm::url`
/// parser: default ports (`:80`/`:443`) and IPv6 brackets never cause a
/// false-403.
pub async fn check_origin(allowed: Option<&[String]>, headers: &HeaderMap) -> Result<(), Response> {
    let Some(origin) = headers.get("origin").and_then(|v| v.to_str().ok()) else {
        return Ok(());
    };
    let host = headers
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let permitted = match allowed {
        Some(list) => list.iter().any(|entry| origin_matches_allowlist(origin, entry)),
        None => same_origin(origin, host),
    };
    if permitted {
        Ok(())
    } else {
        let body = serde_json::json!({
            "error": "forbidden",
            "error_description": format!("cross-origin request rejected: Origin {origin:?} does not match Host {host:?}"),
        });
        Err((StatusCode::FORBIDDEN, Json(body)).into_response())
    }
}

/// Host allowlist gate for the same middleware layer: `None` means
/// loopback-only, `Some` means canonical host[:port] membership. Bracket-
/// and case-normalized through the shared parser so default ports never
/// false-403.
pub async fn check_host(allowed: Option<&[String]>, headers: &HeaderMap) -> Result<(), Response> {
    let host = headers
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let permitted = match allowed {
        Some(list) => list.iter().any(|entry| host_matches_allowlist(host, entry)),
        None => {
            let (name, _) = host_authority_parts(host);
            !name.is_empty()
                && fluent_llm::url::HostPolicy::Transport.is_local(&name)
        }
    };
    if permitted {
        Ok(())
    } else {
        let body = serde_json::json!({
            "error": "forbidden",
            "error_description": format!("cross-origin request rejected: Host {host:?} is not allowed"),
        });
        Err((StatusCode::FORBIDDEN, Json(body)).into_response())
    }
}

/// Canonical origin identity: lowercased `(scheme, host, port)` with the
/// scheme default (`:80`/`:443`) erased. Unparseable origins yield `None`
/// and never match.
fn canonical_origin(origin: &str) -> Option<(String, String, Option<String>)> {
    let scheme_end = origin.find("://")?;
    let scheme = origin[..scheme_end].to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return None;
    }
    let (host, port) = fluent_llm::url::extract_host_and_port(origin);
    if host.is_empty() {
        return None;
    }
    let host = host.to_ascii_lowercase();
    let port = match port {
        None => None,
        Some(p) if (scheme == "http" && p == "80") || (scheme == "https" && p == "443") => None,
        Some(p) => Some(p.to_string()),
    };
    Some((scheme, host, port))
}

/// Canonical host authority (`Host` header or bare allowlist entry):
/// lowercased host plus optional port, bracket-aware via the shared parser.
/// Empty hosts yield `None` and never match.
fn host_authority_parts(authority: &str) -> (String, Option<String>) {
    if authority.is_empty() {
        return (String::new(), None);
    }
    let probe = format!("http://{authority}");
    let (host, port) = fluent_llm::url::extract_host_and_port(&probe);
    if host.is_empty() {
        // The shared parser fails closed on unclosed brackets as ("", None):
        // surface that as an empty host that never matches.
        return (String::new(), None);
    }
    (host.to_ascii_lowercase(), port.map(str::to_string))
}

fn normalize_bare_port(port: Option<String>) -> Option<String> {
    match port.as_deref() {
        None => None,
        Some("80") | Some("443") => None,
        Some(_) => port,
    }
}

/// Whether an `Origin` URL matches one allowlist URL: scheme, host, and
/// default-erased port must all agree.
fn origin_matches_allowlist(origin: &str, entry: &str) -> bool {
    match (canonical_origin(origin), canonical_origin(entry)) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

/// Whether a `Host` header matches one bare host allowlist entry: host
/// case-folded, default ports (`:80`/`:443`) erased on both sides.
fn host_matches_allowlist(host: &str, entry: &str) -> bool {
    let (host_name, host_port) = host_authority_parts(host);
    if host_name.is_empty() {
        return false;
    }
    let (entry_name, entry_port) = host_authority_parts(entry);
    if entry_name.is_empty() {
        return false;
    }
    host_name == entry_name && normalize_bare_port(host_port) == normalize_bare_port(entry_port)
}

fn same_origin(origin: &str, host: &str) -> bool {
    let Some((scheme, origin_host, origin_port)) = canonical_origin(origin) else {
        return false;
    };
    let (host_name, host_port) = host_authority_parts(host);
    if host_name.is_empty() || origin_host != host_name {
        return false;
    }
    // The `Host` header carries no scheme: erase the origin scheme's
    // default on the host side before comparing, so `:80`/bare and
    // `:443`/bare never false-403 against their own scheme.
    let host_port = match host_port.as_deref() {
        Some("80") if scheme == "http" => None,
        Some("443") if scheme == "https" => None,
        Some(_) => host_port,
        None => None,
    };
    origin_port == host_port
}

/// Startup banner lines: the auth mode unconditionally, plus the secret
/// exactly once when it was generated for this process.
pub fn banner_lines(auth: &AuthState) -> Vec<String> {
    let mut lines = vec![format!("Auth mode: {}", auth.mode.describe())];
    if auth.mode() == AuthMode::Ephemeral {
        lines.push(format!(
            "MCP bearer token (printed once at startup): {}",
            auth.secret
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn configured() -> AuthState {
        AuthState::for_tests("test-secret")
    }

    #[test]
    fn bearer_accepts_configured_secret_only() {
        let auth = configured();
        assert!(auth.verify(Some("Bearer test-secret")));
        assert!(!auth.verify(Some("Bearer wrong")));
        assert!(!auth.verify(Some("test-secret")));
        assert!(!auth.verify(None));
    }

    #[test]
    fn unauthorized_carries_challenge_and_mode() {
        let response = configured().unauthorized();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        let challenge = response
            .headers()
            .get(axum::http::header::WWW_AUTHENTICATE)
            .expect("challenge present")
            .to_str()
            .expect("challenge is text");
        assert!(challenge.contains("Bearer") && challenge.contains("invalid_token"));
    }

    #[tokio::test]
    async fn stub_endpoints_issue_nothing() {
        let auth = Arc::new(configured());
        let (status, Json(body)) = register(
            Arc::clone(&auth),
            Json(serde_json::json!({"client_name": "t"})),
        )
        .await;
        assert!(status.is_client_error());
        assert!(!body.to_string().contains("client_secret"));

        let (status, Json(body)) = token(
            Arc::clone(&auth),
            "grant_type=authorization_code&code=x".to_string(),
        )
        .await;
        assert!(status.is_client_error());
        assert!(!body.to_string().contains("access_token"));
    }

    #[tokio::test]
    async fn authorize_escapes_caller_input() {
        let auth = Arc::new(configured());
        let mut params = std::collections::HashMap::new();
        params.insert(
            "client_id".to_string(),
            "<script>alert(1)</script>".to_string(),
        );
        params.insert("state".to_string(), "\"quoted\"".to_string());
        let response = authorize(auth, Query(params)).await;
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body reads");
        let text = String::from_utf8_lossy(&body);
        assert!(!text.contains("<script>"), "no unescaped input: {text}");
        assert!(!text.contains("access_token"));
    }

    #[tokio::test]
    async fn authorize_preserves_query_and_fragment() {
        let auth = Arc::new(configured());
        for target in [
            "https://app.example/cb?existing=1",
            "https://app.example/cb#section",
            "https://app.example/cb?existing=1#section",
        ] {
            let mut params = std::collections::HashMap::new();
            params.insert("redirect_uri".to_string(), target.to_string());
            params.insert("state".to_string(), "s".to_string());
            let response = authorize(auth.clone(), Query(params)).await;
            assert_eq!(response.status(), StatusCode::FOUND, "target {target}");
            let location = response
                .headers()
                .get(axum::http::header::LOCATION)
                .expect("302 carries Location")
                .to_str()
                .expect("location is text");
            assert!(
                location.contains("error=access_denied"),
                "names the error: {location}"
            );
            if target.contains('#') {
                let fragment = target.split('#').nth(1).unwrap();
                assert!(
                    location.ends_with(&format!("#{fragment}"))
                        || location.contains(&format!("#{fragment}")),
                    "fragment preserved: {location}"
                );
                let before_fragment = location.split('#').next().unwrap();
                assert!(
                    before_fragment.contains("error=access_denied"),
                    "error precedes fragment: {location}"
                );
            }
            if target.contains('?') {
                assert!(
                    location.contains("existing=1"),
                    "existing query preserved: {location}"
                );
                assert_eq!(
                    location.matches('?').count(),
                    1,
                    "single query delimiter: {location}"
                );
            }
        }
    }

    #[tokio::test]
    async fn authorize_unparseable_target_serves_page() {
        let auth = Arc::new(configured());
        let mut params = std::collections::HashMap::new();
        // Non-ASCII cannot become a header value: serve the page, not a
        // headerless 302, with the same lockdown headers.
        params.insert(
            "redirect_uri".to_string(),
            "https://app.example/cb\u{2603}".to_string(),
        );
        let response = authorize(auth, Query(params)).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            response.headers().get(axum::http::header::LOCATION).is_none(),
            "no headerless redirect"
        );
        assert!(
            response
                .headers()
                .get("content-security-policy")
                .is_some_and(|v| v.to_str().unwrap_or("").contains("default-src 'none'"))
        );
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body reads");
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("Authorization unavailable"));
    }

    #[tokio::test]
    async fn origin_defaults_to_same_origin() {
        let mut headers = HeaderMap::new();
        assert!(check_origin(None, &headers).await.is_ok());

        headers.insert("host", HeaderValue::from_static("127.0.0.1:1"));
        headers.insert("origin", HeaderValue::from_static("https://evil.example"));
        assert!(check_origin(None, &headers).await.is_err());

        headers.insert("origin", HeaderValue::from_static("http://127.0.0.1:1"));
        assert!(check_origin(None, &headers).await.is_ok());

        let allowed = vec!["https://app.example".to_string()];
        headers.insert("origin", HeaderValue::from_static("https://evil.example"));
        assert!(check_origin(Some(&allowed), &headers).await.is_err());
        headers.insert("origin", HeaderValue::from_static("https://app.example"));
        assert!(check_origin(Some(&allowed), &headers).await.is_ok());
    }

    #[tokio::test]
    async fn default_port_same_origin_passes() {
        let mut headers = HeaderMap::new();
        headers.insert("host", HeaderValue::from_static("127.0.0.1:80"));
        headers.insert("origin", HeaderValue::from_static("http://127.0.0.1"));
        assert!(
            check_origin(None, &headers).await.is_ok(),
            "default-port same-origin must not 403"
        );
        headers.insert("host", HeaderValue::from_static("127.0.0.1"));
        headers.insert("origin", HeaderValue::from_static("http://127.0.0.1:80"));
        assert!(
            check_origin(None, &headers).await.is_ok(),
            "explicit default port must match bare host"
        );
    }

    #[tokio::test]
    async fn ipv6_spellings_pass() {
        let mut headers = HeaderMap::new();
        headers.insert("host", HeaderValue::from_static("[::1]:80"));
        headers.insert("origin", HeaderValue::from_static("http://[::1]"));
        assert!(
            check_origin(None, &headers).await.is_ok(),
            "bracketed IPv6 default-port must not 403"
        );
    }

    #[tokio::test]
    async fn allowlist_default_ports_equivalent() {
        let mut headers = HeaderMap::new();
        headers.insert("host", HeaderValue::from_static("app.example"));
        headers.insert("origin", HeaderValue::from_static("https://app.example"));
        let allowed = vec!["https://app.example:443".to_string()];
        assert!(
            check_origin(Some(&allowed), &headers).await.is_ok(),
            "allowlist default port must match bare origin"
        );
    }

    #[tokio::test]
    async fn host_gate_loopback_default_and_allowlist() {
        let mut headers = HeaderMap::new();
        headers.insert("host", HeaderValue::from_static("127.0.0.1:8080"));
        assert!(
            check_host(None, &headers).await.is_ok(),
            "loopback host passes the default"
        );
        headers.insert("host", HeaderValue::from_static("evil.example"));
        assert!(
            check_host(None, &headers).await.is_err(),
            "non-loopback host fails the default"
        );
        let allowed = vec!["app.example".to_string()];
        headers.insert("host", HeaderValue::from_static("app.example:80"));
        assert!(
            check_host(Some(&allowed), &headers).await.is_ok(),
            "bare allowlist matches default-port host"
        );
        headers.insert("host", HeaderValue::from_static("evil.example"));
        assert!(
            check_host(Some(&allowed), &headers).await.is_err(),
            "allowlist rejects other hosts"
        );
    }

    #[test]
    fn resolve_uses_only_the_merged_token() {
        let mut settings = crate::Settings::default();
        settings.server.token = Some("a-merged-token-value-00000000000000000001".to_string());
        let auth = AuthState::resolve(&settings).expect("merged token resolves");
        assert_eq!(auth.mode(), AuthMode::Configured);
        assert!(auth.verify(Some(
            "Bearer a-merged-token-value-00000000000000000001"
        )));

        let ephemeral = AuthState::resolve(&crate::Settings::default())
            .expect("ephemeral mints without panic");
        assert_eq!(ephemeral.mode(), AuthMode::Ephemeral);
    }

    #[test]
    fn entropy_failure_is_an_error_not_a_panic() {
        let bad = std::path::Path::new("/definitely-not-here/no-entropy");
        assert!(
            random_token_from(bad).is_err(),
            "unreadable entropy source must error"
        );
        let token = random_token().expect("real entropy mints");
        assert_eq!(token.len(), 64, "256 bits hex-rendered");
    }
}
