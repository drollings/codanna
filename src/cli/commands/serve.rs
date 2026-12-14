//! Serve command - MCP server modes (stdio, HTTP, HTTPS).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::config::Settings;
use crate::indexing::facade::IndexFacade;

/// Advisory serve lock: an exclusive `flock` on `<index>/serve.lock`,
/// reusing the single lock primitive. The kernel releases it on process
/// death including `SIGKILL`, so there is no stale-holder problem and no
/// PID-reuse problem. The marker file keeps the PID as a diagnostic only
/// (so the refusal can name it); it is never read for decisions. No port
/// binding serializes two serves on different ports against one index, so
/// every transport takes this lock — acquired in `main` before facade
/// load, not here.
pub struct ServeLock {
    _guard: crate::io::file_lock::FileLock,
}

#[derive(Debug)]
pub enum ServeLockError {
    AlreadyRunning { pid: Option<u32>, lock_path: PathBuf },
    Io(std::io::Error),
}

impl ServeLock {
    /// Marker file for an index directory.
    pub fn lock_path(index_path: &Path) -> PathBuf {
        index_path.join("serve.lock")
    }

    /// Take the serve lock without blocking. A live holder anywhere —
    /// another process, or this process — refuses immediately.
    pub fn acquire(index_path: &Path) -> Result<Self, ServeLockError> {
        let path = Self::lock_path(index_path);
        match crate::io::file_lock::FileLock::try_acquire_exclusive(&path) {
            Ok(Some(guard)) => {
                // Diagnostic only, best-effort: truncating the marker does
                // not disturb the lock, which lives on the open file
                // description, not the bytes. Never read for decisions.
                let _ = std::fs::write(&path, std::process::id().to_string());
                Ok(Self { _guard: guard })
            }
            Ok(None) => Err(ServeLockError::AlreadyRunning {
                pid: read_lock_pid(&path),
                lock_path: path,
            }),
            Err(e) => Err(ServeLockError::Io(e)),
        }
    }
}

/// Best-effort PID read for the refusal message. A missing or unparsable
/// marker simply names no PID; the decision never depends on it.
fn read_lock_pid(lock_path: &Path) -> Option<u32> {
    std::fs::read_to_string(lock_path)
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
}

/// Arguments for the serve command.
pub struct ServeArgs {
    pub watch: bool,
    pub watch_interval: u64,
    pub http: bool,
    pub https: bool,
    pub bind: Option<String>,
    /// The explicit project file (`--config`), so watchers reload the same
    /// stack startup loaded.
    pub config_file: Option<PathBuf>,
    /// Whether the user layer participates (`false` with `--no-user-config`).
    pub include_user: bool,
}

/// Explicit flags win over the configured layer value; an explicit
/// HTTPS flag wins over an explicit HTTP flag when both are given.
/// A configured `https` selects the same mode as the flag.
#[must_use]
pub fn effective_mode(http_flag: bool, https_flag: bool, config_mode: &str) -> &'static str {
    if https_flag {
        "https"
    } else if http_flag {
        "http"
    } else if config_mode == "https" {
        "https"
    } else if config_mode == "http" {
        "http"
    } else {
        "stdio"
    }
}

/// An explicit CLI bind always wins, even when it spells the plain
/// default. Otherwise the configured bind wins, except an unspecified
/// bind under HTTPS keeps the historical 8443 default.
#[must_use]
pub fn effective_bind(
    explicit: Option<&str>,
    config_bind: &str,
    mode: &str,
) -> String {
    if let Some(bind) = explicit {
        return bind.to_string();
    }
    if mode == "https" && config_bind == "127.0.0.1:8080" {
        return "127.0.0.1:8443".to_string();
    }
    config_bind.to_string()
}

/// Run the serve command.
pub async fn run(
    args: ServeArgs,
    config: Settings,
    settings: Arc<Settings>,
    facade: IndexFacade,
    _index_path: PathBuf,
) {
    let ServeArgs {
        watch,
        watch_interval,
        http,
        https,
        bind,
        config_file,
        include_user,
    } = args;
    let source = crate::config::StackSource {
        explicit: config_file,
        include_user,
    };

    let server_mode = effective_mode(http, https, &config.server.mode);
    let bind_address = effective_bind(bind.as_deref(), &config.server.bind, server_mode);

    // Use watch interval from CLI if provided, otherwise from config
    let actual_watch_interval = if watch_interval != 5 {
        // CLI flag was explicitly set (not default)
        watch_interval
    } else {
        config.server.watch_interval
    };

    match server_mode {
        "https" => {
            run_https_server(&config, watch, bind_address, source).await;
        }
        "http" => {
            run_http_server(config, watch, bind_address, source).await;
        }
        _ => {
            run_stdio_server(
                config,
                settings,
                facade,
                watch,
                actual_watch_interval,
                source,
            )
            .await;
        }
    }
}

async fn run_https_server(
    config: &Settings,
    watch: bool,
    bind_address: String,
    _source: crate::config::StackSource,
) {
    // HTTPS mode - secure server with TLS
    tracing::info!(target: "mcp", "starting HTTPS server on {bind_address}");
    if watch || config.file_watch.enabled {
        tracing::debug!(
            target: "mcp",
            "file watching enabled with {}ms debounce",
            config.file_watch.debounce_ms
        );
    }

    // Use the HTTPS server implementation
    #[cfg(feature = "https-server")]
    {
        use crate::mcp::https_server::serve_https;
        if let Err(e) = serve_https(config.clone(), watch, bind_address, _source).await {
            eprintln!("HTTPS server error: {e}");
            std::process::exit(1);
        }
    }

    #[cfg(not(feature = "https-server"))]
    {
        eprintln!("HTTPS server support is not compiled in.");
        eprintln!("Please rebuild with: cargo build --features https-server");
        std::process::exit(1);
    }
}

async fn run_http_server(
    config: Settings,
    watch: bool,
    bind_address: String,
    source: crate::config::StackSource,
) {
    // HTTP mode - persistent server with event-driven file watching
    eprintln!("Starting MCP server in HTTP mode");
    eprintln!("Bind address: {bind_address}");
    if watch || config.file_watch.enabled {
        eprintln!(
            "File watching: ENABLED (event-driven with {}ms debounce)",
            config.file_watch.debounce_ms
        );
    }

    // Use the HTTP server implementation
    use crate::mcp::http_server::serve_http;
    if let Err(e) = serve_http(config, watch, bind_address, source).await {
        eprintln!("HTTP server error: {e}");
        std::process::exit(1);
    }
}

async fn run_stdio_server(
    config: Settings,
    settings: Arc<Settings>,
    facade: IndexFacade,
    watch: bool,
    actual_watch_interval: u64,
    source: crate::config::StackSource,
) {
    // The serve lock is taken in `main`, before facade load — by the time
    // this runs, exclusion is already established for every transport.
    // stdio mode - current implementation
    eprintln!("Starting MCP server on stdio transport");
    if watch {
        eprintln!("Index watching enabled (interval: {actual_watch_interval}s)");
    }
    eprintln!("To test: npx @modelcontextprotocol/inspector cargo run -- serve");

    // Create MCP server using the already-loaded facade
    tracing::debug!(
        target: "mcp",
        "creating server with facade - symbols: {}, semantic: {}",
        facade.symbol_count(),
        facade.has_semantic_search()
    );
    let broadcaster = Arc::new(crate::mcp::notifications::NotificationBroadcaster::new(100));
    let server =
        crate::mcp::CodeIntelligenceServer::new(facade).with_broadcaster(broadcaster.clone());

    // Load document store and attach to server (shared with watcher later)
    let document_store_arc = crate::documents::load_from_settings(&config);
    let server = if let Some(ref store_arc) = document_store_arc {
        tracing::debug!(target: "mcp", "attaching document store to server");
        server.with_document_store_arc(store_arc.clone())
    } else {
        server
    };

    // Owned lifetimes for every background task this transport starts
    // (watchers, notification pump): the scope aborts and joins them on
    // shutdown instead of leaking detached tasks.
    let mut scope = fluent_concurrency::scope::Scope::new();

    // If watch mode is enabled, start the hot-reload watcher.
    // Owned by the serve scope: shutdown aborts and joins it instead
    // of leaking a detached task.
    if watch {
        use crate::watcher::HotReloadWatcher;
        use std::time::Duration;

        let facade_arc = server.get_facade_arc();
        let watcher = HotReloadWatcher::new(
            facade_arc,
            settings.clone(),
            Duration::from_secs(actual_watch_interval),
        );

        scope.spawn(async move {
            watcher.watch().await;
        });

        eprintln!("Hot-reload watcher started");
    }

    // Start unified file watcher if enabled. Owned by the same scope;
    // readiness here means the initial watch set actually registered.
    if watch || config.file_watch.enabled {
        let facade_arc = server.get_facade_arc();
        let notification_receiver = broadcaster.subscribe();
        let notification_server = server.clone();

        let started = crate::watcher::spawn_unified(
            &mut scope,
            broadcaster.clone(),
            facade_arc,
            document_store_arc.clone(),
            source,
            tokio_util::sync::CancellationToken::new(),
            |details| eprintln!("Unified watcher started ({details})"),
        )
        .await;

        // Start notification listener to forward events to MCP client.
        // Same scope: it ends with the transport instead of outliving it.
        if started {
            scope.spawn(async move {
                notification_server
                    .start_notification_listener(notification_receiver)
                    .await;
            });
        }
    }

    // Start server with stdio transport
    use rmcp::{ServerHandler, ServiceExt};
    let discover_result = serde_json::to_value(rmcp::model::DiscoverResult::from_server_info(
        server.supported_protocol_versions().into_owned(),
        server.get_info(),
    ))
    .expect("DiscoverResult serializes: closed struct of strings and maps");
    let service = match server.serve(probe_tolerant_stdio(discover_result)).await {
        Ok(service) => service,
        Err(e) => {
            eprintln!("Failed to start MCP server: {e}");
            std::process::exit(1);
        }
    };

    // Wait for server to complete, then own the shutdown: abort and
    // join every background task the transport started.
    if let Err(e) = service.waiting().await {
        eprintln!("MCP server error: {e}");
        std::process::exit(1);
    }
    scope.close().await;
}

/// Serve a degraded stdio MCP session for a gate-refused index.
/// Completes the handshake with zero tools and heal instructions; it runs
/// under the main-held serve lock like every other serve, but the stale
/// server itself never touches the index and starts no watcher. The caller
/// exits with the gate code when this returns.
pub async fn run_stale_stdio(stored: Option<u32>, current: u32) {
    use rmcp::{ServerHandler, ServiceExt};

    let server = crate::mcp::StaleIndexServer::new(stored, current);
    let discover_result = serde_json::to_value(rmcp::model::DiscoverResult::from_server_info(
        server.supported_protocol_versions().into_owned(),
        server.get_info(),
    ))
    .expect("DiscoverResult serializes: closed struct of strings and maps");
    match server.serve(probe_tolerant_stdio(discover_result)).await {
        Ok(service) => {
            if let Err(e) = service.waiting().await {
                eprintln!("Degraded MCP server error: {e}");
            }
        }
        Err(e) => {
            eprintln!("Failed to start degraded MCP server: {e}");
        }
    }
}

/// Stdio transport that answers bare `server/discover` probes.
///
/// The 2026-07-28 back-compat probe arrives with no `_meta`; rmcp
/// deserializes it as a CustomRequest and `serve()` exits with
/// `ExpectedInitializeRequest` before dispatch. Discover requests that
/// carry `_meta` -- and every other message of either protocol
/// generation -- pass through untouched; rmcp serves both natively.
/// Probes are answered with the same `DiscoverResult` the native
/// handler returns, so both discover forms observe one wire shape.
/// After the first forwarded line every byte passes untouched. Writing
/// to stdout here is safe: rmcp produces no output before its first
/// inbound message.
fn probe_tolerant_stdio(
    discover_result: serde_json::Value,
) -> (tokio::io::DuplexStream, tokio::io::Stdout) {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    const BUFFER_BYTES: usize = 64 * 1024;
    let (mut inbound, transport_side) = tokio::io::duplex(BUFFER_BYTES);

    tokio::spawn(async move {
        let mut reader = BufReader::new(tokio::io::stdin());
        let mut line = String::new();
        let mut handoff = false;

        loop {
            line.clear();
            match reader.read_line(&mut line).await {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }

            if !handoff {
                if let Ok(msg) = serde_json::from_str::<serde_json::Value>(&line) {
                    let bare_probe = msg.get("method").and_then(|m| m.as_str())
                        == Some("server/discover")
                        && msg
                            .pointer("/params/_meta/io.modelcontextprotocol~1protocolVersion")
                            .is_none();
                    if bare_probe {
                        // Notification-form probes carry nothing to answer.
                        if let Some(id) = msg.get("id") {
                            let response = serde_json::json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": discover_result,
                            });
                            let mut stdout = tokio::io::stdout();
                            // Best-effort: a failed write means the client is
                            // gone; the next read observes EOF and the task
                            // ends.
                            let _ = stdout.write_all(format!("{response}\n").as_bytes()).await;
                            let _ = stdout.flush().await;
                        }
                        continue;
                    }
                }
                handoff = true;
            }

            if inbound.write_all(line.as_bytes()).await.is_err() {
                break;
            }
        }
    });

    (transport_side, tokio::io::stdout())
}

#[cfg(test)]
mod serve_lock_tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn explicit_flags_win_over_configured_mode() {
        assert_eq!(effective_mode(false, true, "stdio"), "https");
        assert_eq!(effective_mode(false, true, "http"), "https");
        assert_eq!(effective_mode(true, false, "stdio"), "http");
        assert_eq!(effective_mode(true, true, "stdio"), "https");
    }

    #[test]
    fn configured_modes_select_without_flags() {
        assert_eq!(effective_mode(false, false, "https"), "https");
        assert_eq!(effective_mode(false, false, "http"), "http");
        assert_eq!(effective_mode(false, false, "stdio"), "stdio");
    }

    #[test]
    fn explicit_bind_wins_even_when_spelling_the_default() {
        assert_eq!(
            effective_bind(Some("127.0.0.1:8080"), "127.0.0.1:8080", "https"),
            "127.0.0.1:8080"
        );
        assert_eq!(
            effective_bind(Some("127.0.0.1:9000"), "127.0.0.1:8080", "https"),
            "127.0.0.1:9000"
        );
    }

    #[test]
    fn unspecified_https_bind_keeps_its_default() {
        assert_eq!(
            effective_bind(None, "127.0.0.1:8080", "https"),
            "127.0.0.1:8443"
        );
        assert_eq!(
            effective_bind(None, "127.0.0.1:9000", "https"),
            "127.0.0.1:9000"
        );
        assert_eq!(
            effective_bind(None, "127.0.0.1:8080", "http"),
            "127.0.0.1:8080"
        );
    }

    #[test]
    fn acquire_writes_pid_diagnostic_and_releases_on_drop() {
        let dir = TempDir::new().unwrap();
        let lock_path = dir.path().join("serve.lock");

        let guard = ServeLock::acquire(dir.path()).expect("first acquire");
        let contents = std::fs::read_to_string(&lock_path).unwrap();
        assert_eq!(contents.trim(), std::process::id().to_string());
        drop(guard);

        // The marker persists as a diagnostic; only the lock is released.
        assert!(lock_path.exists(), "pid marker stays for diagnosis");
        ServeLock::acquire(dir.path()).expect("re-acquire after drop");
    }

    #[test]
    fn second_acquire_refused_while_first_is_held() {
        let dir = TempDir::new().unwrap();
        let _first = ServeLock::acquire(dir.path()).expect("first acquire");

        match ServeLock::acquire(dir.path()) {
            Err(ServeLockError::AlreadyRunning { .. }) => {}
            Ok(_) => panic!("second acquire should have failed"),
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn garbage_marker_and_stale_pid_never_block_startup() {
        let dir = TempDir::new().unwrap();
        let lock_path = dir.path().join("serve.lock");

        // SIGKILL between marker create and PID write leaves an empty lock;
        // a stale PID file names a live but unrelated process. Neither is
        // trusted, so neither blocks startup.
        for marker in ["", "not-a-pid", &std::process::id().to_string()] {
            std::fs::write(&lock_path, marker).unwrap();
            let _guard =
                ServeLock::acquire(dir.path()).expect("marker must not block startup");
        }
    }
}
