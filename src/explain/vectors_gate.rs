//! Fail-closed embeddings gate for `explain`, shared by CLI and MCP.
//!
//! Serving requires a usable embedding backend: answering from a
//! silently narrowed lexical-only pool would hide missing evidence,
//! so both surfaces refuse instead. Plan-only previews are exempt at
//! the call site. This module is distinct from `query::gate` (the
//! deterministic term-grounding gate over recall rows).

use crate::config::Settings;
use crate::indexing::IndexFacade;

/// Fail-closed embeddings gate shared by the CLI and the MCP tool.
/// `explain` answers from fused lexical+vector recall; a missing or
/// incompatible embedding backend would silently reduce it to a
/// lexical-only pool, so both surfaces refuse instead. Plan-only is
/// exempt at the call site: it never collects evidence.
///
/// Three outcomes: vectors present answer immediately; vectors absent while an
/// index operation holds the activity lock wait (bounded) then re-check;
/// vectors absent with nothing running refuse immediately. The wait never
/// holds the facade guard: the MCP handler drops its read guard before
/// waiting and re-acquires after (holding it would deadlock against the
/// writer it waits for).
pub fn vectors_gate(indexer: &IndexFacade) -> Result<(), String> {
    let deadline =
        std::time::Duration::from_millis(indexer.settings().indexing.index_activity_wait_ms);
    vectors_gate_with_deadline(indexer, deadline)
}

/// Bound for the pause gate: how long `explain` waits for an in-progress
/// index operation before refusing with the distinct still-running message.
/// A resource-liveness bound, not a correctness threshold: it caps caller
/// latency while an indexer that will produce vectors runs. Calibrated
/// against measured index-operation latencies with headroom.
pub const INDEX_ACTIVITY_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// Gate outcome before any waiting: what the current state says.
pub enum GateDecision {
    /// Vectors present: answer immediately.
    Ready,
    /// No vectors but an index operation is running: wait, then re-check.
    Wait,
    /// No vectors and nothing running: refuse immediately (no penalty).
    NoVectors { count: usize },
    /// Incompatible stamp: its own fault, its own message, never the wait path.
    Incompatible,
    /// The liveness sensor faulted: distinct from running, never waited on.
    Io { error: String },
}

/// Classify the current state without waiting.
pub fn gate_decision(indexer: &IndexFacade) -> GateDecision {
    if indexer.is_semantic_incompatible() {
        return GateDecision::Incompatible;
    }
    if indexer.has_usable_vectors() {
        return GateDecision::Ready;
    }
    match probe_activity(indexer.settings()) {
        crate::io::file_lock::ProbeOutcome::Held => GateDecision::Wait,
        crate::io::file_lock::ProbeOutcome::Free => GateDecision::NoVectors {
            count: indexer.semantic_search_embedding_count(),
        },
        crate::io::file_lock::ProbeOutcome::Io { error } => GateDecision::Io { error },
    }
}

/// Marker path for an index directory's activity lock.
pub fn activity_lock_path(settings: &Settings) -> std::path::PathBuf {
    crate::io::file_lock::IndexActivity::lock_path(&settings.index_path)
}

/// Tri-state liveness probe used by the synchronous/CLI and spawn-blocked
/// paths: absent marker is free without creating anything; a live holder
/// is held; any sensor fault is `Io` and never `Held`.
pub fn probe_activity(settings: &Settings) -> crate::io::file_lock::ProbeOutcome {
    let path = activity_lock_path(settings);
    crate::io::file_lock::probe_shared(&path)
}

/// True when an index operation currently holds the activity lock.
/// Sensor faults are not liveness: they report false here so the gate can
/// name the `Io` cause instead of misdiagnosing a fault as running.
pub fn activity_present(settings: &Settings) -> bool {
    matches!(
        probe_activity(settings),
        crate::io::file_lock::ProbeOutcome::Held
    )
}

/// Wait for any in-progress index operation to release the activity lock.
/// Returns true when no operation is running (or one finished in time).
/// A sensor fault refuses immediately without sleeping, and the wait never
/// creates the marker or its parent on a read-only path.
pub fn wait_for_activity(settings: &Settings, deadline: std::time::Duration) -> bool {
    let path = activity_lock_path(settings);
    matches!(
        crate::io::file_lock::FileLock::wait_shared(&path, deadline),
        crate::io::file_lock::SharedWaitOutcome::Free
    )
}

fn no_vectors_message(count: usize) -> String {
    format!(
        "explain requires working embeddings, but the semantic index holds {count} vectors.\nEnable semantic search ([semantic_search].enabled = true with a configured embedding backend), then run 'codanna index' to build vectors."
    )
}

fn io_message(error: &str) -> String {
    format!(
        "explain cannot check whether an index operation is running: {error}.\nInspect the index directory permissions and retry; no degraded answer was served."
    )
}

/// Refusal text when an index operation outlasts the bounded explain wait.
/// Shared by the synchronous CLI gate and the asynchronous MCP adapter.
pub fn activity_wait_refusal(deadline: std::time::Duration) -> String {
    format!(
        "explain paused for an in-progress index operation (waited {}s) that is still running.\nWait for indexing to finish and retry, or investigate a stuck indexer; no degraded answer was served.",
        deadline.as_secs()
    )
}

/// Refusal text for a settled gate outcome: the single map behind the
/// CLI wait path, the MCP recheck, and the in-answer precondition so
/// every surface names the same cause. `Ready` and `Wait` have no
/// settled refusal here (`Wait` means the caller still owes a wait).
#[must_use]
pub fn refusal_for_gate(decision: GateDecision) -> Option<String> {
    match decision {
        GateDecision::Ready | GateDecision::Wait => None,
        GateDecision::Incompatible => Some("explain requires working embeddings, but the persisted semantic index is incompatible with the configured embedding backend.\nRe-index embeddings with: codanna index <path> --force".to_string()),
        GateDecision::NoVectors { count } => Some(no_vectors_message(count)),
        GateDecision::Io { error } => Some(io_message(&error)),
    }
}

/// CLI/direct gate: blocks up to `deadline` when an index operation is
/// running, without holding any facade guard (the caller owns that discipline).
pub fn vectors_gate_with_deadline(
    indexer: &IndexFacade,
    deadline: std::time::Duration,
) -> Result<(), String> {
    match gate_decision(indexer) {
        GateDecision::Ready => return Ok(()),
        GateDecision::Wait => {}
        other => {
            return Err(refusal_for_gate(other).expect("settled gate outcomes have a refusal"));
        }
    }
    if wait_for_activity(indexer.settings(), deadline) {
        if indexer.has_usable_vectors() {
            return Ok(());
        }
        // Re-probe: a fault that arrived during the wait is still a fault,
        // never a still-running refusal.
        if let crate::io::file_lock::ProbeOutcome::Io { error } = probe_activity(indexer.settings())
        {
            return Err(io_message(&error));
        }
        let count = indexer.semantic_search_embedding_count();
        return Err(no_vectors_message(count));
    }
    // A fault that arrived during the wait refuses as a fault.
    if let crate::io::file_lock::ProbeOutcome::Io { error } = probe_activity(indexer.settings()) {
        return Err(io_message(&error));
    }
    Err(activity_wait_refusal(deadline))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_marker_probes_free_and_creates_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = crate::Settings {
            index_path: dir.path().join("missing-index"),
            ..Default::default()
        };
        let before = settings.index_path.join("indexing.lock");
        assert!(!before.exists());
        assert!(matches!(
            probe_activity(&settings),
            crate::io::file_lock::ProbeOutcome::Free
        ));
        assert!(
            !before.exists(),
            "probe must not create the marker or its parent"
        );
    }

    #[test]
    fn directory_marker_probes_io_with_distinct_refusal() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = crate::Settings {
            index_path: dir.path().to_path_buf(),
            ..Default::default()
        };
        std::fs::create_dir_all(activity_lock_path(&settings)).expect("directory marker");
        match probe_activity(&settings) {
            crate::io::file_lock::ProbeOutcome::Io { error } => {
                let text = io_message(&error);
                assert!(text.contains(&error));
                assert!(!text.contains("still running"));
            }
            other => panic!("directory marker must probe Io, got {other:?}"),
        }
        assert!(!activity_present(&settings));
    }
}
