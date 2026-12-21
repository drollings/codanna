//! Shared explain admission capacity: bounds blocking retrieval/refinement
//! across concurrent MCP requests without sharing request-local engine state.

use std::future::Future;
use std::sync::Arc;

use fluent_concurrency::pool::Limiter;

/// Shared admission for blocking explain work. One instance is owned by the
/// MCP server (or one CLI invocation) and clones share the same limiter.
#[derive(Clone)]
pub struct ExplainService {
    blocking: Arc<Limiter>,
}

impl Default for ExplainService {
    fn default() -> Self {
        Self::new(4)
    }
}

impl ExplainService {
    /// Build with an explicit blocking-work capacity (minimum 1).
    #[must_use]
    pub fn new(blocking_capacity: usize) -> Self {
        Self {
            blocking: Arc::new(Limiter::new(blocking_capacity.max(1))),
        }
    }

    /// Run blocking work with a permit owned until the blocking closure
    /// finishes, even if the awaiting future is cancelled or times out.
    pub async fn run_blocking<F, T>(&self, work: F) -> Result<T, tokio::task::JoinError>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        self.blocking.run_blocking(work).await
    }

    /// Run a future while holding one counted admission permit.
    pub async fn with_permit<F, Fut, T>(&self, future: F) -> T
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = T>,
    {
        self.blocking.run(future).await
    }
}
