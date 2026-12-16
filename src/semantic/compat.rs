//! One embedding resolution plus the geometry compatibility gate.
//!
//! Every embedding call site resolves through [`resolve_embedding_source`]
//! with the same precedence (explicit `[models.embedding]` table, then the
//! existing index stamp, then env and legacy file keys, then the local
//! default). Geometry is (model id, dimension, backend kind): the metric
//! is code-fixed cosine with a single choke point, so it cannot drift by
//! configuration. A mismatch refuses loudly with the fix command named —
//! never a silent re-embed, never mixed geometry.

use std::path::Path;

use super::{RemoteEmbedder, SemanticMetadata, SemanticSearchError};
use crate::config::{ModelsConfig, Settings};

/// Effective embedding backend: identity plus connection.
#[derive(Debug, Clone, PartialEq)]
pub enum EmbeddingSource {
    /// Local fastembed pool over the named model.
    Local {
        /// Fastembed model id.
        model: String,
    },
    /// Remote OpenAI-compatible endpoint.
    Remote {
        /// Endpoint base URL (loopback or https, validated at build).
        base_url: String,
        /// Model name sent to the endpoint.
        model: String,
        /// Pinned output dimension, if configured.
        dim: Option<usize>,
    },
}

impl EmbeddingSource {
    /// True for the remote leg.
    #[must_use]
    pub fn is_remote(&self) -> bool {
        matches!(self, Self::Remote { .. })
    }

    /// Model id for the gate and the status line.
    #[must_use]
    pub fn model(&self) -> &str {
        match self {
            Self::Local { model } | Self::Remote { model, .. } => model,
        }
    }
}

/// Env-or-file connection URL: env wins, legacy file key aliases in.
fn connection_url(settings: &Settings) -> Option<String> {
    std::env::var("CODANNA_EMBED_URL")
        .ok()
        .or_else(|| settings.semantic_search.remote_url.clone())
}

/// Env-or-file remote model name.
fn connection_model(settings: &Settings) -> String {
    std::env::var("CODANNA_EMBED_MODEL")
        .ok()
        .or_else(|| settings.semantic_search.remote_model.clone())
        .unwrap_or_else(|| "text-embedding-ada-002".to_string())
}

/// Env-or-file pinned dimension.
fn connection_dim(settings: &Settings) -> Result<Option<usize>, String> {
    match std::env::var("CODANNA_EMBED_DIM") {
        Ok(raw) => {
            let parsed: usize = raw.parse().map_err(|_| {
                format!("CODANNA_EMBED_DIM must be a positive integer, got: {raw:?}")
            })?;
            if parsed == 0 {
                return Err("CODANNA_EMBED_DIM must be greater than zero".to_string());
            }
            Ok(Some(parsed))
        }
        Err(_) => Ok(settings.semantic_search.remote_dim),
    }
}

/// Explicit `[models.embedding]` record, if the user set one. An enabled
/// record without a base fails closed; a disabled record selects local.
fn explicit_source(settings: &Settings) -> Result<Option<EmbeddingSource>, String> {
    if settings.models.embedding == ModelsConfig::default().embedding {
        return Ok(None);
    }
    let record = &settings.models.embedding;
    if record.enabled {
        if record.base_url.trim().is_empty() {
            return Err(
                "models: embedding base_url must be set when models.embedding.enabled is true"
                    .to_string(),
            );
        }
        let model = if record.model.trim().is_empty() {
            connection_model(settings)
        } else {
            record.model.clone()
        };
        return Ok(Some(EmbeddingSource::Remote {
            base_url: record.base_url.clone(),
            model,
            dim: connection_dim(settings)?,
        }));
    }
    Ok(Some(EmbeddingSource::Local {
        model: settings.semantic_search.model.clone(),
    }))
}

/// Resolve the effective source. The existing index stamp pins geometry
/// above env and file keys, so a restarted process never silently swaps
/// the backend under stored vectors.
pub fn resolve_embedding_source(
    settings: &Settings,
    stamp: Option<&SemanticMetadata>,
) -> Result<EmbeddingSource, String> {
    if let Some(source) = explicit_source(settings)? {
        return Ok(source);
    }
    if let Some(stamp) = stamp {
        if stamp.is_remote() {
            return Ok(EmbeddingSource::Remote {
                // The stamp carries identity, never connection secrets:
                // the URL still comes from the current configuration.
                base_url: connection_url(settings).unwrap_or_default(),
                model: stamp.model_name.clone(),
                dim: Some(stamp.dimension),
            });
        }
        return Ok(EmbeddingSource::Local {
            model: stamp.model_name.clone(),
        });
    }
    if let Some(url) = connection_url(settings) {
        return Ok(EmbeddingSource::Remote {
            base_url: url,
            model: connection_model(settings),
            dim: connection_dim(settings)?,
        });
    }
    Ok(EmbeddingSource::Local {
        model: settings.semantic_search.model.clone(),
    })
}

/// Loopback-or-https rule for remote embedding endpoints, shared with the
/// decision gate (no second validator).
pub fn validate_remote_base(base_url: &str) -> Result<(), String> {
    crate::config::models::check_endpoint_base_url(base_url)
        .map_err(|reason| format!("embedding: remote base_url {reason}"))
}

/// Sanitized endpoint identity for logs and diagnostics: host (and port
/// when present), never query strings, paths carrying secrets, or raw
/// URLs from untrusted configuration.
#[must_use]
pub fn sanitized_endpoint_identity(base_url: &str) -> String {
    if !base_url.contains("://") {
        return "unknown".to_string();
    }
    let (host, port) = fluent_llm::url::extract_host_and_port(base_url);
    if host.is_empty() {
        return "unknown".to_string();
    }
    match port {
        Some(port) => format!("{host}:{port}"),
        None => host.to_string(),
    }
}

/// Whether the endpoint is loopback and therefore grant-free.
fn is_loopback_base(base_url: &str) -> bool {
    let (host, _) = fluent_llm::url::extract_host_and_port(base_url);
    let lower = host.to_ascii_lowercase();
    if lower == "localhost" || lower == "::1" {
        return true;
    }
    if let Some(stripped) = lower.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        if stripped == "::1" {
            return true;
        }
    }
    let octets: Vec<&str> = lower.split('.').collect();
    octets.len() == 4 && octets[0] == "127" && octets.iter().all(|o| o.parse::<u8>().is_ok())
}

/// Workspace roots bound into the remote grant: the configured workspace
/// root when set, else the current directory.
fn grant_workspace_roots(settings: &Settings) -> Vec<std::path::PathBuf> {
    if let Some(root) = settings.workspace_root.clone() {
        return vec![root];
    }
    vec![std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."))]
}

/// Signing-key path for the grant store: hermetic override for tests,
/// else the user-level key.
fn grant_signing_key_path() -> std::path::PathBuf {
    if let Some(path) = std::env::var_os("CODANNA_GRANT_SIGNING_KEY") {
        return std::path::PathBuf::from(path);
    }
    dirs::config_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join("codanna")
        .join("grant-signing.key")
}

/// Grant store for remote embedding targets.
#[must_use]
pub fn grant_store() -> fluent_llm::grants::RemoteEmbeddingAuthorizationStore {
    fluent_llm::grants::RemoteEmbeddingAuthorizationStore::with_signing_key_path(
        grant_signing_key_path(),
    )
}

/// Remote target for the grant gate: same provider/model/endpoint
/// identity checked on read and pinned at issuance.
#[must_use]
pub fn remote_target_for(
    settings: &Settings,
    base_url: &str,
    model: &str,
) -> fluent_llm::grants::RemoteEmbeddingTarget {
    fluent_llm::grants::RemoteEmbeddingTarget::new(
        grant_workspace_roots(settings),
        "openai",
        model,
        base_url,
    )
}

/// Operator-only provisioning: persist a grant for the configured remote
/// target. Never called from serving or MCP paths; the operator runs it
/// explicitly when a new workspace/model/endpoint triple is approved.
pub fn provision_remote_embedding_grant(settings: &Settings) -> Result<std::path::PathBuf, String> {
    let source = resolve_embedding_source(settings, None)?;
    let (base_url, model) = match source {
        EmbeddingSource::Remote {
            base_url, model, ..
        } => (base_url, model),
        EmbeddingSource::Local { .. } => {
            return Err("no remote embedding target configured: nothing to authorize".to_string());
        }
    };
    let target = remote_target_for(settings, &base_url, &model);
    let store = grant_store();
    let path = store
        .grant_path(&target)
        .map_err(|e| format!("grant path failed: {e}"))?;
    crate::semantic::remote::run_async(async move { store.grant(&target).await })
        .map_err(|e| format!("grant store failed: {e}"))?;
    Ok(path)
}

/// Compatibility gate: model id, backend kind, and dimension all match the
/// stamp, else loud refusal naming the drifted axis and the fix. The
/// metric is code-fixed cosine and cannot drift by configuration.
/// Remote stamps additionally require the checked generation: a legacy
/// remote stamp without one is unverifiable and needs an explicit
/// rebuild rather than silent service.
pub fn check_compatible(
    source: &EmbeddingSource,
    stamp: &SemanticMetadata,
    backend_dim: usize,
) -> Result<(), SemanticSearchError> {
    if source.is_remote() != stamp.is_remote() {
        return Err(SemanticSearchError::ModelInitError(format!(
            "Embedding backend kind changed (index={}, current={}); embedding spaces differ. Re-index with: codanna index <path> --force",
            if stamp.is_remote() { "remote" } else { "local" },
            if source.is_remote() {
                "remote"
            } else {
                "local"
            },
        )));
    }
    if source.is_remote() && stamp.generation != Some(SemanticMetadata::CHECKED_REMOTE_GENERATION) {
        return Err(SemanticSearchError::ModelInitError(
            "Remote embedding generation is unverifiable (index predates checked row mapping). Re-index with: codanna index <path> --force".to_string(),
        ));
    }
    if source.model() != stamp.model_name {
        return Err(SemanticSearchError::ModelInitError(format!(
            "Embedding model changed (index={}, current={}); embedding spaces differ. Re-index with: codanna index <path> --force",
            stamp.model_name,
            source.model(),
        )));
    }
    if backend_dim != stamp.dimension {
        return Err(SemanticSearchError::DimensionMismatch {
            expected: backend_dim,
            actual: stamp.dimension,
            suggestion: format!(
                "Index was built with {}-dimensional embeddings but current backend produces {backend_dim}d. Re-index with: codanna index <path> --force",
                stamp.dimension,
            ),
        });
    }
    Ok(())
}

/// Load the geometry stamp beside the vectors, if one was ever written.
#[must_use]
pub fn load_stamp(semantic_dir: &Path) -> Option<SemanticMetadata> {
    if !SemanticMetadata::exists(semantic_dir) {
        return None;
    }
    SemanticMetadata::load(semantic_dir).ok()
}

/// Build the backend for a resolved source: validates the remote URL,
/// probes the remote dimension, and gates on the stamp when present.
///
/// Off-loopback remote targets require a stored workspace grant before
/// any send including the probe; loopback stays grant-free. Serving
/// never elicits and never one-shots: absent grants refuse with the
/// grant path named.
pub fn build_from_source(
    source: &EmbeddingSource,
    settings: &Settings,
    stamp: Option<&SemanticMetadata>,
) -> Result<super::EmbeddingBackend, crate::IndexError> {
    use crate::IndexError;
    use crate::semantic::remote::run_async;
    match source {
        EmbeddingSource::Remote {
            base_url,
            model,
            dim,
        } => {
            validate_remote_base(base_url).map_err(IndexError::General)?;
            if !is_loopback_base(base_url) {
                let target = remote_target_for(settings, base_url, model);
                let store = grant_store();
                let granted = store.has_grant(&target).map_err(|e| {
                    IndexError::General(format!("remote embedding grant check failed: {e}"))
                })?;
                if !granted {
                    let path = store.grant_path(&target).map_err(|e| {
                        IndexError::General(format!("remote embedding grant check failed: {e}"))
                    })?;
                    return Err(IndexError::General(format!(
                        "remote embedding is not authorized for {}/{} (grant path: {}). Run `codanna grant-remote-embedding` as the operator to authorize this workspace, or use local search only.",
                        target.provider,
                        target.model,
                        path.display()
                    )));
                }
            }
            let api_key = std::env::var("CODANNA_EMBED_API_KEY").ok();
            tracing::info!(
                target: "semantic",
                "Using remote embedding backend: host={} model={model} auth={}",
                sanitized_endpoint_identity(base_url),
                if api_key.is_some() { "bearer" } else { "none" }
            );
            let url_owned = base_url.clone();
            let model_owned = model.clone();
            let dim_owned = *dim;
            let timeout_ms = settings.models.embedding.timeout_ms;
            let embedder = run_async(async move {
                RemoteEmbedder::new(
                    &url_owned,
                    &model_owned,
                    dim_owned,
                    api_key,
                    Some(timeout_ms),
                )
                .await
            })
            .map_err(|e| IndexError::General(format!("Remote embedder init failed: {e}")))?;
            let backend = super::EmbeddingBackend::Remote(std::sync::Arc::new(embedder));
            if let Some(stamp) = stamp {
                check_compatible(source, stamp, backend.dimensions())
                    .map_err(IndexError::SemanticSearch)?;
            }
            Ok(backend)
        }
        EmbeddingSource::Local { model } => {
            let pool_size = settings.semantic_search.embedding_threads;
            let embedding_model = crate::vector::parse_embedding_model(model).map_err(|e| {
                IndexError::General(format!("Failed to parse embedding model: {e}"))
            })?;
            let pool = super::EmbeddingPool::new(pool_size, embedding_model).map_err(|e| {
                IndexError::General(format!("Local embedding pool init failed: {e}"))
            })?;
            let backend = super::EmbeddingBackend::Local(pool);
            if let Some(stamp) = stamp {
                check_compatible(source, stamp, backend.dimensions())
                    .map_err(IndexError::SemanticSearch)?;
            }
            Ok(backend)
        }
    }
}
