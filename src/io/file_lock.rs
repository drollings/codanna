//! Advisory file locking for index activity.
//!
//! One primitive for every lock in the tree: the explain pause gate, the
//! reindex chunk boundaries, and the serve lock. Locks are advisory `flock`
//! on a marker file under the index directory, released by `Drop` and by the
//! kernel on process death (including `SIGKILL`), so there is no stale-holder
//! problem and no PID-reuse problem.

pub use common_core::io::{FileLock, ProbeOutcome, SharedWaitOutcome, probe_shared};

use std::io;
use std::path::{Path, PathBuf};

/// Liveness signal for in-progress index writes: an exclusive lock on
/// `<index_path>/indexing.lock` held for the whole index operation by the
/// caller across deferred/resolve pairs. Constructed from
/// `settings.index_path`, so no facade plumbing is required.
pub struct IndexActivity {
    _guard: FileLock,
    path: PathBuf,
}

impl IndexActivity {
    /// Marker file for an index directory.
    pub fn lock_path(index_path: &Path) -> PathBuf {
        index_path.join("indexing.lock")
    }

    /// Take the activity lock for an index operation. Blocks until any
    /// previous operation releases it.
    pub fn acquire(index_path: &Path) -> io::Result<Self> {
        let path = Self::lock_path(index_path);
        let guard = FileLock::acquire_exclusive(&path)?;
        Ok(Self {
            _guard: guard,
            path,
        })
    }

    /// Async entry point for tokio workers: uncontended acquires return
    /// without yielding (preserving facade queue order); contended waits run
    /// on a blocking thread so no async worker parks. Synchronous callers
    /// (CLI index) use `acquire` directly.
    pub async fn acquire_async(index_path: PathBuf) -> io::Result<Self> {
        let path = Self::lock_path(&index_path);
        if let Some(guard) = FileLock::try_acquire_exclusive(&path)? {
            return Ok(Self {
                _guard: guard,
                path,
            });
        }
        tokio::task::spawn_blocking(move || Self::acquire(&index_path))
            .await
            .map_err(|e| io::Error::other(format!("activity acquire task failed: {e}")))?
    }

    /// Borrow the marker path (for the gate's shared wait).
    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "current_thread")]
    async fn async_acquire_waits_off_worker() {
        let dir = tempfile::tempdir().expect("tempdir");
        let index_path = dir.path().to_path_buf();
        let held = IndexActivity::acquire(&index_path).expect("hold activity");
        let start = std::time::Instant::now();
        let waiter = tokio::spawn(IndexActivity::acquire_async(index_path.clone()));
        // A concurrent read tool must answer while the activity lock is held:
        // on a single-thread runtime a worker-parking acquire would stall
        // this sleep until the guard drops.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let elapsed = start.elapsed();
        assert!(
            elapsed < std::time::Duration::from_millis(300),
            "worker parked while activity held: {elapsed:?}"
        );
        drop(held);
        let acquired = waiter
            .await
            .expect("waiter joins")
            .expect("acquires after release");
        let _ = acquired.path();
    }
}
