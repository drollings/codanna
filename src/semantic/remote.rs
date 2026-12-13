//! Remote embedding backend — OpenAI-compatible HTTP endpoint.
//!
//! Replaces local fastembed when `semantic_search.remote_url` is configured
//! (or the `CODANNA_EMBED_URL` environment variable is set).
//!
//! Compatible with Infinity, OpenAI, vLLM, and any server that serves
//! POST /v1/embeddings with the OpenAI request/response schema.

use std::future::Future;

use fluent_llm::{EmbeddingProvider, embeddings::OpenAiEmbedding};

/// Run an async future from a sync context.
/// Delegates to the shared workspace bridge; never builds a per-call runtime.
pub(crate) fn run_async<F, T>(f: F) -> T
where
    F: Future<Output = T> + Send + 'static,
    T: Send,
{
    fluent_llm::client::block_on(f)
}

use super::SemanticSearchError;

// ── RemoteEmbedder ─────────────────────────────────────────────────────────

/// Embedding client for an OpenAI-compatible HTTP server.
///
/// Batching rides the shared provider (`max_batch_size` 64) and the
/// per-request budget is configured, not compiled in:
/// `CODANNA_EMBED_TIMEOUT_MS` wins, then the caller's settings value
/// (`[models.embedding].timeout_ms`), then the 30s default.
#[derive(Clone, Debug)]
pub struct RemoteEmbedder {
    provider: OpenAiEmbedding,
    dim: usize,
}

const BATCH_SIZE: usize = 64;
/// Fallback per-request budget when neither the environment nor settings
/// name one.
const REQUEST_TIMEOUT_MS: u64 = 30_000;
/// Environment override, in milliseconds.
pub const REQUEST_TIMEOUT_ENV: &str = "CODANNA_EMBED_TIMEOUT_MS";
const MAX_TEXT_CHARS: usize = 2000;

/// The budget this process dials with: environment override, then the
/// configured value, then the default. A zero or unparseable override
/// falls through rather than disabling the timeout.
fn request_timeout_ms(configured: Option<u64>) -> u64 {
    if let Some(ms) = std::env::var(REQUEST_TIMEOUT_ENV)
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .filter(|ms| *ms > 0)
    {
        return ms;
    }
    configured.filter(|ms| *ms > 0).unwrap_or(REQUEST_TIMEOUT_MS)
}

impl RemoteEmbedder {
    /// Build a RemoteEmbedder, probing the server to confirm the dimension
    /// matches `expected_dim` when provided. `timeout_ms` is the configured
    /// budget; the environment override still wins.
    pub async fn new(
        base_url: &str,
        model: &str,
        expected_dim: Option<usize>,
        api_key: Option<String>,
        timeout_ms: Option<u64>,
    ) -> Result<Self, SemanticSearchError> {
        let effective = request_timeout_ms(timeout_ms);
        let probe_provider = OpenAiEmbedding::builder()
            .model(model.to_string())
            .base_url(base_url.to_string())
            .maybe_api_key(api_key.clone())
            .dims(0)
            .max_batch_size(BATCH_SIZE)
            .timeout_ms(effective)
            .build()
            .build_provider()
            .map_err(|e| {
                SemanticSearchError::ModelInitError(format!(
                    "Remote embedder build failed: {e}"
                ))
            })?;

        let batch = probe_provider
            .embed_batch_async(&["probe"])
            .await
            .map_err(|e| {
                SemanticSearchError::ModelInitError(format!("Remote probe failed: {e}"))
            })?;
        if batch.count != 1 {
            return Err(SemanticSearchError::ModelInitError(
                "Remote server returned empty embedding on probe".into(),
            ));
        }
        let actual_dim = batch
            .vector(0)
            .map_err(|e| {
                SemanticSearchError::ModelInitError(format!("Remote probe failed: {e}"))
            })?
            .len();
        if actual_dim == 0 {
            return Err(SemanticSearchError::ModelInitError(
                "Remote server returned empty embedding on probe".into(),
            ));
        }

        if let Some(expected) = expected_dim {
            if actual_dim != expected {
                return Err(SemanticSearchError::ModelInitError(format!(
                    "Remote embedding dim mismatch: expected {expected}, server returned {actual_dim}"
                )));
            }
        }

        let provider = OpenAiEmbedding::builder()
            .model(model.to_string())
            .base_url(base_url.to_string())
            .maybe_api_key(api_key)
            .dims(actual_dim as u32)
            .max_batch_size(BATCH_SIZE)
            .timeout_ms(effective)
            .build()
            .build_provider()
            .map_err(|e| {
                SemanticSearchError::ModelInitError(format!(
                    "Remote embedder build failed: {e}"
                ))
            })?;

        tracing::info!(
            target: "semantic",
            "Remote embedding backend ready: url={} model={model} dim={actual_dim}",
            fluent_llm::url::embeddings_url(base_url),
        );

        Ok(Self {
            provider,
            dim: actual_dim,
        })
    }

    /// Output dimension of this embedding model.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Embed a batch of texts, truncating each to `MAX_TEXT_CHARS` characters.
    /// Sends requests in chunks of `BATCH_SIZE` via the shared provider.
    pub async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, SemanticSearchError> {
        // Truncate by char count, not bytes, to avoid splitting multi-byte codepoints.
        let truncated: Vec<String> = texts
            .iter()
            .map(|t| {
                if t.chars().count() > MAX_TEXT_CHARS {
                    t.chars().take(MAX_TEXT_CHARS).collect()
                } else {
                    t.clone()
                }
            })
            .collect();

        let refs: Vec<&str> = truncated.iter().map(String::as_str).collect();
        let batch = self
            .provider
            .embed_batch_async(&refs)
            .await
            .map_err(|e| SemanticSearchError::EmbeddingError(e.to_string()))?;

        if batch.count != truncated.len() {
            return Err(SemanticSearchError::EmbeddingError(format!(
                "Remote server returned {} embeddings for {} inputs",
                batch.count,
                truncated.len()
            )));
        }

        let mut out = Vec::with_capacity(batch.count);
        for i in 0..batch.count {
            let vec = batch
                .vector(i)
                .map_err(|e| SemanticSearchError::EmbeddingError(e.to_string()))?;
            if vec.len() != self.dim {
                return Err(SemanticSearchError::EmbeddingError(format!(
                    "Remote embedding at index {i} has dim {}, expected {}",
                    vec.len(),
                    self.dim
                )));
            }
            out.push(vec.to_vec());
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// Answer `requests` POSTs on a loopback port with a fixed JSON body.
    fn stub_server(body: &'static str, requests: usize) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for stream in listener.incoming().take(requests) {
                let mut stream = stream.unwrap();
                let mut seen = Vec::new();
                let mut buf = [0u8; 4096];
                let mut expected = None;
                while expected.is_none_or(|total| seen.len() < total) {
                    let n = stream.read(&mut buf).unwrap();
                    if n == 0 {
                        break;
                    }
                    seen.extend_from_slice(&buf[..n]);
                    if expected.is_none() {
                        if let Some(end) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
                            let head = String::from_utf8_lossy(&seen[..end]).to_ascii_lowercase();
                            let length = head
                                .lines()
                                .find_map(|line| line.strip_prefix("content-length:"))
                                .map_or(0, |v| v.trim().parse::<usize>().unwrap());
                            expected = Some(end + 4 + length);
                        }
                    }
                }
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(response.as_bytes()).unwrap();
            }
        });
        format!("http://{addr}")
    }

    #[test]
    fn new_builds_a_client_and_probes_without_caller_setup() {
        let url = stub_server(r#"{"data":[{"index":0,"embedding":[0.6,0.8]}]}"#, 1);
        let embedder =
            run_async(async move { RemoteEmbedder::new(&url, "stub", Some(2), None, None).await })
                .expect("client builds and the probe completes");
        assert_eq!(embedder.dim(), 2);
    }

    #[test]
    fn probe_dim_mismatch_maps_to_init_error() {
        let url = stub_server(r#"{"data":[{"index":0,"embedding":[0.6,0.8]}]}"#, 1);
        let result = run_async(async move {
            RemoteEmbedder::new(&url, "stub", Some(3), None, None).await
        });
        let err = match result {
            Ok(_) => panic!("dimension drift must refuse at construction"),
            Err(e) => e,
        };
        assert!(
            matches!(err, SemanticSearchError::ModelInitError(_)),
            "mismatch is an init error, got {err:?}"
        );
    }

    #[test]
    fn probe_empty_response_maps_to_init_error() {
        let url = stub_server(r#"{"data":[]}"#, 1);
        let result = run_async(async move {
            RemoteEmbedder::new(&url, "stub", Some(2), None, None).await
        });
        let err = match result {
            Ok(_) => panic!("empty probe must refuse at construction"),
            Err(e) => e,
        };
        assert!(
            matches!(err, SemanticSearchError::ModelInitError(_)),
            "empty probe is an init error, got {err:?}"
        );
    }

    #[test]
    fn timeout_precedence_env_over_settings_over_default() {
        let key = REQUEST_TIMEOUT_ENV;
        let prior = std::env::var(key).ok();
        // Zero and garbage fall through rather than disabling the timeout.
        unsafe {
            std::env::set_var(key, "0");
        }
        assert_eq!(request_timeout_ms(Some(7000)), 7000);
        unsafe {
            std::env::set_var(key, "not-a-number");
        }
        assert_eq!(request_timeout_ms(Some(7000)), 7000);
        unsafe {
            std::env::set_var(key, "4321");
        }
        assert_eq!(request_timeout_ms(Some(7000)), 4321);
        assert_eq!(request_timeout_ms(None), 4321);
        unsafe {
            std::env::remove_var(key);
        }
        assert_eq!(request_timeout_ms(Some(7000)), 7000);
        assert_eq!(request_timeout_ms(None), REQUEST_TIMEOUT_MS);
        if let Some(v) = prior {
            unsafe {
                std::env::set_var(key, v);
            }
        }
    }
}
