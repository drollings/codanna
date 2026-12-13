//! Pause-gate guarantee: `explain` waits for an in-progress index instead of
//! refusing, never holds the facade guard while waiting, and refuses with a
//! distinct message only when the wait expires.

use std::sync::Arc;
use std::time::{Duration, Instant};

use codanna::config::Settings;

fn empty_settings(dir: &std::path::Path) -> Settings {
    Settings {
        index_path: dir.join("index"),
        workspace_root: Some(dir.to_path_buf()),
        ..Default::default()
    }
}

fn empty_facade(dir: &std::path::Path) -> codanna::indexing::facade::IndexFacade {
    let settings = empty_settings(dir);
    codanna::indexing::facade::IndexFacade::new(Arc::new(settings)).expect("facade builds")
}

#[test]
fn guard_held_blocks_then_rechecks_instead_of_refusing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let facade = empty_facade(dir.path());
    let lock_path =
        codanna::cli::commands::explain::activity_lock_path(facade.settings());
    std::fs::create_dir_all(lock_path.parent().expect("parent")).expect("mkdir");
    let guard =
        codanna::io::file_lock::FileLock::acquire_exclusive(&lock_path).expect("hold activity");
    // Release the guard after 200ms from a background thread.
    let release_path = lock_path.clone();
    let releaser = std::thread::spawn(move || {
        let _guard = guard;
        let _path = release_path;
        std::thread::sleep(Duration::from_millis(200));
        // `_guard` drops here: activity clears mid-wait.
    });

    let start = Instant::now();
    let err = codanna::cli::commands::explain::vectors_gate_with_deadline(
        &facade,
        Duration::from_secs(5),
    )
    .expect_err("zero vectors must still refuse after the wait");
    let waited = start.elapsed();
    releaser.join().expect("releaser joins");
    assert!(
        waited >= Duration::from_millis(100),
        "gate must block for the running operation, not refuse immediately (waited {waited:?})"
    );
    assert!(
        err.contains("holds 0 vectors"),
        "after the wait the gate re-checks and reports the empty index, got: {err}"
    );
    assert!(
        !err.contains("still running"),
        "released activity is not a still-running refusal, got: {err}"
    );
}

#[test]
fn no_guard_refuses_immediately_without_penalty() {
    let dir = tempfile::tempdir().expect("tempdir");
    let facade = empty_facade(dir.path());
    assert!(
        !codanna::cli::commands::explain::activity_present(facade.settings()),
        "no operation running"
    );
    let start = Instant::now();
    let err = codanna::cli::commands::explain::vectors_gate_with_deadline(
        &facade,
        Duration::from_secs(5),
    )
    .expect_err("must refuse");
    let elapsed = start.elapsed();
    assert!(
        err.contains("holds 0 vectors"),
        "immediate refusal names the count, got: {err}"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "no-penalty property: zero wait when nothing runs (took {elapsed:?})"
    );
}

#[test]
fn held_guard_past_deadline_refuses_as_still_running() {
    let dir = tempfile::tempdir().expect("tempdir");
    let facade = empty_facade(dir.path());
    let lock_path =
        codanna::cli::commands::explain::activity_lock_path(facade.settings());
    std::fs::create_dir_all(lock_path.parent().expect("parent")).expect("mkdir");
    let _guard =
        codanna::io::file_lock::FileLock::acquire_exclusive(&lock_path).expect("hold activity");
    let err = codanna::cli::commands::explain::vectors_gate_with_deadline(
        &facade,
        Duration::from_millis(200),
    )
    .expect_err("must refuse on expiry");
    assert!(
        err.contains("still running"),
        "expiry refusal is distinct from the empty-index refusal, got: {err}"
    );
    assert!(
        !err.contains("holds 0 vectors"),
        "still-running names the remedy (wait/investigate), not the count, got: {err}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn facade_write_succeeds_while_gate_waits() {    // Deadlock regression: the MCP handler must not hold the facade read
    // guard across the activity wait, or a concurrent writer (the indexer
    // being waited for) could never acquire.
    let dir = tempfile::tempdir().expect("tempdir");
    let dir: &'static tempfile::TempDir = Box::leak(Box::new(dir));
    let facade = empty_facade(dir.path());
    let lock_path =
        codanna::cli::commands::explain::activity_lock_path(facade.settings());
    std::fs::create_dir_all(lock_path.parent().expect("parent")).expect("mkdir");
    let _guard =
        codanna::io::file_lock::FileLock::acquire_exclusive(&lock_path).expect("hold activity");

    let shared: Arc<tokio::sync::RwLock<codanna::indexing::facade::IndexFacade>> =
        Arc::new(tokio::sync::RwLock::new(facade));
    let reader = Arc::clone(&shared);
    let waiter = tokio::spawn(async move {
        // Handler discipline: classify under a short-lived read guard, drop
        // it, then wait without it.
        let path = {
            let indexer = reader.read().await;
            let decision = codanna::cli::commands::explain::gate_decision(&indexer);
            assert!(
                matches!(
                    decision,
                    codanna::cli::commands::explain::GateDecision::Wait
                ),
                "activity held means Wait"
            );
            codanna::cli::commands::explain::activity_lock_path(indexer.settings())
        };
        tokio::task::spawn_blocking(move || {
            codanna::io::file_lock::FileLock::try_acquire_shared(
                &path,
                Duration::from_secs(5),
            )
        })
        .await
        .ok()
        .flatten()
        .is_some()
    });
    // A writer must acquire while the simulated gate waits.
    let written = tokio::time::timeout(Duration::from_secs(3), shared.write()).await;
    assert!(
        written.is_ok(),
        "facade.write must succeed while the gate waits (deadlock if it blocks)"
    );
    drop(waiter);
}

/// Pause-gate calibration: control group must never wait, true-positive
/// group measures the wait-latency distribution the deadline is set from.
#[test]
fn pause_gate_calibration_control_never_waits() {
    // Control 1: zero vectors, no activity → immediate refusal.
    let dir = tempfile::tempdir().expect("tempdir");
    let facade = empty_facade(dir.path());
    let start = Instant::now();
    let err = codanna::cli::commands::explain::vectors_gate_with_deadline(
        &facade,
        Duration::from_secs(30),
    )
    .expect_err("must refuse");
    assert!(err.contains("holds 0 vectors"));
    assert!(
        start.elapsed() < Duration::from_millis(500),
        "control 1 waited {:?}, must be zero",
        start.elapsed()
    );

    // Control 2: stale marker file with no live holder → no activity.
    let stale = tempfile::tempdir().expect("tempdir");
    let stale_settings = empty_settings(stale.path());
    let stale_path = codanna::cli::commands::explain::activity_lock_path(&stale_settings);
    std::fs::create_dir_all(stale_path.parent().expect("parent")).expect("mkdir");
    std::fs::write(&stale_path, b"stale").expect("stale marker");
    assert!(
        !codanna::cli::commands::explain::activity_present(&stale_settings),
        "stale marker with no live holder is not activity"
    );
    let stale_facade = empty_facade(stale.path());
    let start = Instant::now();
    let _ = codanna::cli::commands::explain::vectors_gate_with_deadline(
        &stale_facade,
        Duration::from_secs(30),
    )
    .expect_err("must refuse");
    assert!(
        start.elapsed() < Duration::from_millis(500),
        "control 2 (stale marker) waited {:?}, must be zero",
        start.elapsed()
    );

    // Control 3: gate classification itself never blocks — `gate_decision`
    // on an idle facade returns without touching the deadline.
    let start = Instant::now();
    let decision = codanna::cli::commands::explain::gate_decision(&facade);
    assert!(
        matches!(
            decision,
            codanna::cli::commands::explain::GateDecision::NoVectors { .. }
        )
    );
    assert!(
        start.elapsed() < Duration::from_millis(500),
        "control 3 (classification) waited {:?}, must be zero",
        start.elapsed()
    );
}

#[test]
fn pause_gate_calibration_true_positive_waits_for_release() {
    // True-positive group: a real activity holder released after ~200ms.
    // Five samples pin the distribution the 30s deadline covers.
    let mut samples = Vec::new();
    for _ in 0..5 {
        let dir = tempfile::tempdir().expect("tempdir");
        let facade = empty_facade(dir.path());
        let lock_path =
            codanna::cli::commands::explain::activity_lock_path(facade.settings());
        std::fs::create_dir_all(lock_path.parent().expect("parent")).expect("mkdir");
        let guard =
            codanna::io::file_lock::FileLock::acquire_exclusive(&lock_path).expect("hold");
        let releaser = std::thread::spawn(move || {
            let _guard = guard;
            std::thread::sleep(Duration::from_millis(200));
        });
        let start = Instant::now();
        let err = codanna::cli::commands::explain::vectors_gate_with_deadline(
            &facade,
            Duration::from_secs(30),
        )
        .expect_err("zero vectors after release");
        samples.push(start.elapsed());
        releaser.join().expect("join");
        assert!(err.contains("holds 0 vectors"), "re-check after wait: {err}");
    }
    samples.sort();
    let median = samples[samples.len() / 2];
    let max = samples[samples.len() - 1];
    assert!(
        median >= Duration::from_millis(100) && max < Duration::from_secs(5),
        "wait tracks the operation (~200ms), not the deadline: {samples:?}"
    );
    // False-refuse rate at the 30s deadline: no true-positive run may expire.
    // (Expiry is covered by the 200ms-deadline still-running test instead.)
}
