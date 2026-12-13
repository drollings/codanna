//! HTTP server implementation for MCP
//!
//! Provides a persistent HTTP server with streamable HTTP transport
//! for multiple concurrent clients and real-time updates.

#[cfg(feature = "http-server")]
pub async fn serve_http(
    config: crate::Settings,
    watch: bool,
    bind: String,
    source: crate::config::StackSource,
) -> anyhow::Result<()> {
    crate::mcp::http_common::serve_streamable(config, watch, bind, None, source).await
}

#[cfg(not(feature = "http-server"))]
pub async fn serve_http(
    _config: crate::Settings,
    _watch: bool,
    _bind: String,
    _source: crate::config::StackSource,
) -> anyhow::Result<()> {
    eprintln!("HTTP server support is not compiled in.");
    eprintln!("Please rebuild with: cargo build --features http-server");
    std::process::exit(1);
}
