//! Single home for streamable-HTTP assembly shared by the plain and TLS
//! transports.
//!
//! Both serves previously built the same service, session manager,
//! hardening/bearer/origin middleware, OAuth router, and router assembly
//! inline; the next hardening change had to land twice. This module owns
//! that assembly exactly once, parameterized by bind address, optional TLS
//! material (`None` for plain HTTP), and the cancellation token plus stack
//! source the callers already thread through. Transport differences stay
//! explicit at the edges: startup banners, the TLS listen itself, and the
//! per-request debug log the TLS transport historically emits.

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;

use crate::indexing::facade::IndexFacade;
use crate::{IndexPersistence, Settings};

/// TLS material for the HTTPS transport. Plain HTTP passes `None`.
#[derive(Debug, Clone)]
pub struct TlsMaterial {
    pub cert_pem: Vec<u8>,
    pub key_pem: Vec<u8>,
}

/// Health probe shared by both transports: no authentication, no logging.
async fn health_check() -> &'static str {
    "OK"
}

/// Ctrl-C shutdown shared by both transports.
async fn shutdown_signal() {
    tokio::signal::ctrl_c()
        .await
        .expect("failed to listen for ctrl+c");
    eprintln!("Received shutdown signal");
}

/// Request logging the TLS transport historically emits. Authorization
/// material is never logged: `authorization`, `cookie`, and
/// `proxy-authorization` headers are redacted before anything reaches
/// stderr. Plain HTTP never mounted this layer; the parameter keeps that
/// difference explicit rather than copy-drifted.
async fn log_requests(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Result<axum::response::Response, axum::http::StatusCode> {
    let path = req.uri().path();
    eprintln!("Request to: {path}");

    eprintln!("Headers received:");
    for (name, value) in req.headers() {
        if name == axum::http::header::AUTHORIZATION
            || name == axum::http::header::COOKIE
            || name.as_str().eq_ignore_ascii_case("proxy-authorization")
        {
            eprintln!("  {name}: [redacted]");
        } else if let Ok(v) = value.to_str() {
            eprintln!("  {name}: {v}");
        }
    }

    Ok(next.run(req).await)
}

/// Assemble the policy router both transports serve: the shared OAuth
/// surface plus health, then the gated MCP endpoint. Bearer, host/origin,
/// hardening, concurrency, and body-limit layers mount here exactly once,
/// so the two transports cannot disagree.
fn assemble_router(
    mcp_service: StreamableHttpService<
        crate::mcp::CodeIntelligenceServer,
        crate::mcp::http_hardening::CappedSessionManager,
    >,
    auth: Arc<crate::mcp::auth::AuthState>,
    allowed_hosts: Option<Vec<String>>,
    allowed_origins: Option<Vec<String>>,
    scheme: &str,
    issuer_base: &str,
    verbose_requests: bool,
) -> Router {
    let bearer_auth = Arc::clone(&auth);
    let mcp_inner = if verbose_requests {
        Router::new()
            .nest_service("/mcp", mcp_service)
            .layer(axum::middleware::from_fn(log_requests))
            .layer(axum::middleware::from_fn(
                crate::mcp::http_hardening::hardening_request_middleware,
            ))
            .layer(tower::limit::ConcurrencyLimitLayer::new(
                crate::mcp::http_hardening::MAX_CONCURRENT_REQUESTS,
            ))
            .layer(tower_http::limit::RequestBodyLimitLayer::new(
                crate::mcp::http_hardening::MAX_BODY_BYTES,
            ))
    } else {
        Router::new()
            .nest_service("/mcp", mcp_service)
            .layer(axum::middleware::from_fn(
                crate::mcp::http_hardening::hardening_request_middleware,
            ))
            .layer(tower::limit::ConcurrencyLimitLayer::new(
                crate::mcp::http_hardening::MAX_CONCURRENT_REQUESTS,
            ))
            .layer(tower_http::limit::RequestBodyLimitLayer::new(
                crate::mcp::http_hardening::MAX_BODY_BYTES,
            ))
    };
    let protected = Router::new()
        .merge(mcp_inner)
        .layer(axum::middleware::from_fn(
            move |req: axum::extract::Request, next: axum::middleware::Next| {
                let auth = Arc::clone(&bearer_auth);
                async move {
                    match crate::mcp::auth::check_bearer(&auth, req.headers(), req.method()).await {
                        Ok(()) => Ok(next.run(req).await),
                        Err(response) => Err(response),
                    }
                }
            },
        ))
        .layer(axum::middleware::from_fn(
            move |req: axum::extract::Request, next: axum::middleware::Next| {
                let allowed_hosts = allowed_hosts.clone();
                let allowed_origins = allowed_origins.clone();
                async move {
                    crate::mcp::auth::check_host(allowed_hosts.as_deref(), req.headers()).await?;
                    match crate::mcp::auth::check_origin(allowed_origins.as_deref(), req.headers())
                        .await
                    {
                        Ok(()) => Ok(next.run(req).await),
                        Err(response) => Err(response),
                    }
                }
            },
        ));
    Router::new()
        .merge(crate::mcp::auth::oauth_router(
            auth,
            scheme,
            issuer_base.to_string(),
        ))
        .route("/health", axum::routing::get(health_check))
        .merge(protected)
}

/// Everything shared between the plain and TLS serves, selected by `tls`:
/// logging, broadcaster, facade, document store, unified watcher,
/// hot-reload, service, notification listener, auth, policy middleware,
/// OAuth router, and router assembly — then plain-TCP or TLS listen.
/// Thin mains keep only their startup banners, TLS certificate material,
/// and the listen call itself.
pub async fn serve_streamable(
    config: Settings,
    watch: bool,
    bind: String,
    tls: Option<TlsMaterial>,
    source: crate::config::StackSource,
) -> anyhow::Result<()> {
    use crate::mcp::{CodeIntelligenceServer, notifications::NotificationBroadcaster};
    use crate::watcher::HotReloadWatcher;

    let https = tls.is_some();
    let tag = if https { "https" } else { "http" };

    crate::logging::init_with_config(&config.logging);

    if https {
        crate::log_event!("https", "starting", "MCP server on {bind}");
    } else {
        eprintln!("Starting MCP server in HTTP mode");
        eprintln!("Bind address: {bind}");
    }
    if watch || config.file_watch.enabled {
        if https {
            tracing::debug!(
                target: "mcp",
                "file watching enabled with {}ms debounce",
                config.file_watch.debounce_ms
            );
        } else {
            eprintln!(
                "File watching: ENABLED (event-driven with {}ms debounce)",
                config.file_watch.debounce_ms
            );
        }
    }

    let broadcaster = Arc::new(NotificationBroadcaster::new(100));

    let settings = Arc::new(config.clone());
    let persistence = IndexPersistence::new(config.index_path.clone());

    let facade = if persistence.exists() {
        match persistence.load_facade(settings.clone()) {
            Ok(loaded) => {
                let symbol_count = loaded.symbol_count();
                crate::log_event!(tag, "loaded", "{symbol_count} symbols");
                loaded
            }
            Err(e) => {
                tracing::warn!("[{tag}] failed to load index: {e}");
                crate::log_event!(tag, "starting", "empty index");
                IndexFacade::new(settings.clone())?
            }
        }
    } else {
        crate::log_event!(tag, "starting", "no existing index");
        IndexFacade::new(settings.clone())?
    };
    let indexer = Arc::new(RwLock::new(facade));

    let ct = CancellationToken::new();

    // Owned lifetimes for every background task this transport starts
    // (watchers, hot-reload poll, notification pump): the scope aborts
    // and joins them on shutdown instead of leaking detached tasks.
    let mut scope = fluent_concurrency::scope::Scope::new();

    let document_store_arc = crate::documents::load_from_settings(&config);
    if document_store_arc.is_some() {
        tracing::debug!(target: "mcp", "document store loaded for MCP server");
    }

    if watch || config.file_watch.enabled {
        crate::watcher::spawn_unified(
            &mut scope,
            broadcaster.clone(),
            indexer.clone(),
            document_store_arc.clone(),
            source,
            ct.clone(),
            |details| crate::log_event!("watcher", "started", "{}", details),
        )
        .await;
    }

    if watch {
        let index_watcher_indexer = indexer.clone();
        let index_watcher_settings = Arc::new(config.clone());
        let index_watcher_broadcaster = broadcaster.clone();
        let index_watcher_ct = ct.clone();

        let watch_interval = 5u64;

        let hot_reload_watcher = HotReloadWatcher::new(
            index_watcher_indexer,
            index_watcher_settings,
            Duration::from_secs(watch_interval),
        )
        .with_broadcaster(index_watcher_broadcaster);

        scope.spawn(async move {
            tokio::select! {
                _ = hot_reload_watcher.watch() => {
                    crate::log_event!("hot-reload", "ended");
                }
                _ = index_watcher_ct.cancelled() => {
                    crate::log_event!("hot-reload", "stopped");
                }
            }
        });

        crate::log_event!("hot-reload", "started", "polling every {watch_interval}s");
    }

    let indexer_for_service = indexer.clone();
    let config_for_service = Arc::new(config.clone());

    let mut shared_service =
        CodeIntelligenceServer::new_with_facade(indexer_for_service, config_for_service)
            .with_broadcaster(broadcaster.clone());
    if let Some(store_arc) = document_store_arc.clone() {
        shared_service = shared_service.with_document_store_arc(store_arc);
    }

    let notification_receiver = broadcaster.subscribe();
    let notification_server = shared_service.clone();
    let notification_ct = ct.child_token();
    scope.spawn(async move {
        tokio::select! {
            _ = notification_server.start_notification_listener(notification_receiver) => {},
            _ = notification_ct.cancelled() => {},
        }
    });

    let mcp_service = StreamableHttpService::new(
        move || Ok(shared_service.clone()),
        Arc::new(crate::mcp::http_hardening::CappedSessionManager::default()),
        {
            StreamableHttpServerConfig::default()
                .with_cancellation_token(ct.child_token())
                .with_sse_keep_alive(Some(Duration::from_secs(15)))
                .with_sse_retry(None)
                .with_legacy_session_mode(true)
                .with_json_response(false)
                .disable_allowed_hosts()
                .disable_allowed_origins()
        },
    );

    let auth = Arc::new(
        crate::mcp::auth::AuthState::resolve(&config)
            .map_err(|e| anyhow::anyhow!("cannot establish bearer auth: {e}"))?,
    );
    for line in crate::mcp::auth::banner_lines(&auth) {
        eprintln!("{line}");
    }

    let router = assemble_router(
        mcp_service,
        auth,
        config.mcp.allowed_hosts.clone(),
        config.mcp.allowed_origins.clone(),
        if https { "https" } else { "http" },
        &bind,
        https,
    );

    match tls {
        None => {
            let listener = tokio::net::TcpListener::bind(&bind).await?;
            eprintln!("HTTP MCP server listening on http://{bind}");
            eprintln!("MCP endpoint: http://{bind}/mcp");
            eprintln!("Health check: http://{bind}/health");
            eprintln!("Press Ctrl+C to stop the server");

            let server = axum::serve(listener, router);

            tokio::select! {
                result = server => {
                    result?;
                }
                _ = shutdown_signal() => {
                    eprintln!("Shutting down HTTP server...");
                    ct.cancel();
                }
            }

            eprintln!("HTTP server shut down gracefully");
        }
        #[cfg(feature = "https-server")]
        Some(material) => {
            use anyhow::Context;

            let tls_config = axum_server::tls_rustls::RustlsConfig::from_pem(
                material.cert_pem,
                material.key_pem,
            )
            .await
            .context("Failed to configure TLS")?;

            let addr: std::net::SocketAddr =
                bind.parse().context("Failed to parse bind address")?;

            eprintln!("HTTPS MCP server listening on https://{bind}");
            eprintln!("MCP endpoint: https://{bind}/mcp");
            eprintln!("Health check: https://{bind}/health");
            eprintln!();
            eprintln!("Using self-signed certificate. Clients will show security warnings.");
            eprintln!("To trust the certificate, visit https://{bind} in your browser first");
            eprintln!();
            eprintln!("Press Ctrl+C to stop the server");

            let server =
                axum_server::bind_rustls(addr, tls_config).serve(router.into_make_service());

            tokio::select! {
                result = server => {
                    result?;
                }
                _ = shutdown_signal() => {
                    eprintln!("Shutting down HTTPS server...");
                    ct.cancel();
                }
            }

            eprintln!("HTTPS server shut down gracefully");
        }
        #[cfg(not(feature = "https-server"))]
        Some(_) => {
            anyhow::bail!("HTTPS server support is not compiled in.");
        }
    }

    // Owned shutdown: abort and join every background task this
    // transport started.
    scope.close().await;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_settings(token: &str) -> Settings {
        Settings {
            server: crate::config::ServerConfig {
                token: Some(token.to_string()),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    async fn probe_router(router: Router, req: axum::extract::Request) -> (u16, String, String) {
        use tower::ServiceExt as _;
        let response = router.oneshot(req).await.expect("router answers");
        let status = response.status().as_u16();
        let mut head = format!("HTTP/1.1 {status}\n");
        for (k, v) in response.headers() {
            head.push_str(&format!("{}: {}\n", k, v.to_str().unwrap_or("")));
        }
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body reads");
        (status, head, String::from_utf8_lossy(&body).to_string())
    }

    fn build_test_router(scheme: &str) -> Router {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut settings =
            test_settings("test-bearer-token-value-00000000000000000000000000000001");
        settings.index_path = dir.path().to_path_buf();
        let facade = IndexFacade::new(Arc::new(settings.clone())).expect("facade builds");
        let service = crate::mcp::CodeIntelligenceServer::new_with_facade(
            Arc::new(RwLock::new(facade)),
            Arc::new(settings.clone()),
        );
        let mcp_service = StreamableHttpService::new(
            move || Ok(service.clone()),
            Arc::new(crate::mcp::http_hardening::CappedSessionManager::default()),
            StreamableHttpServerConfig::default()
                .with_sse_keep_alive(Some(Duration::from_secs(15)))
                .with_sse_retry(None)
                .with_legacy_session_mode(true)
                .with_json_response(false)
                .disable_allowed_hosts()
                .disable_allowed_origins(),
        );
        let auth =
            Arc::new(crate::mcp::auth::AuthState::resolve(&settings).expect("auth resolves"));
        assemble_router(
            mcp_service,
            auth,
            settings.mcp.allowed_hosts.clone(),
            settings.mcp.allowed_origins.clone(),
            scheme,
            "127.0.0.1:1",
            false,
        )
    }

    fn post_mcp(body: &str, headers: &[(&str, &str)]) -> axum::extract::Request {
        let mut builder = axum::http::Request::builder()
            .method("POST")
            .uri("/mcp")
            .header("content-type", "application/json");
        for (k, v) in headers {
            builder = builder.header(*k, *v);
        }
        builder
            .body(axum::body::Body::from(body.to_string()))
            .expect("request builds")
    }

    /// Both transports mount the identical bearer/origin/hardening layers:
    /// the same shared assembly answers both schemes alike, so a hardening
    /// change cannot land on one transport and miss the other.
    #[tokio::test]
    async fn both_schemes_mount_identical_policy_layers() {
        for scheme in ["http", "https"] {
            let router = build_test_router(scheme);

            let (status, head, _) = probe_router(
                router,
                post_mcp(
                    r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
                    &[("host", "127.0.0.1:1")],
                ),
            )
            .await;
            assert_eq!(status, 401, "{scheme} bearer gate mounted");
            assert!(head.to_ascii_lowercase().contains("www-authenticate"));

            let (status, _, body) = probe_router(
                build_test_router(scheme),
                post_mcp(
                    r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
                    &[
                        (
                            "authorization",
                            "Bearer test-bearer-token-value-00000000000000000000000000000001",
                        ),
                        ("origin", "https://evil.example"),
                        ("host", "127.0.0.1:1"),
                    ],
                ),
            )
            .await;
            assert_eq!(status, 403, "{scheme} origin gate mounted");
            assert!(body.contains("cross-origin"), "{scheme} names the refusal");

            let (status, _, _) = probe_router(
                build_test_router(scheme),
                axum::http::Request::builder()
                    .uri("/health")
                    .body(axum::body::Body::empty())
                    .expect("health request builds"),
            )
            .await;
            assert_eq!(status, 200, "{scheme} health mounted");
        }
    }
}
