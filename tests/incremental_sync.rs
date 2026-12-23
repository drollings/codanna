//! Incremental sync equivalence harness: incremental updates must match a
//! clean full index at the symbol/relationship-name level.
//!
//! Symbol ids are allocation-order dependent and intentionally excluded;
//! file path, name, kind, and call edges by name are the oracle.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[allow(dead_code)]
struct TimedWorkspace {
    _dir: tempfile::TempDir,
    root: PathBuf,
    settings: std::sync::Arc<codanna::config::Settings>,
    facade: codanna::indexing::IndexFacade,
}

fn workspace(files: &[(&str, &str)]) -> TimedWorkspace {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();
    for (rel, body) in files {
        let path = root.join(rel);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("fixture dirs");
        }
        std::fs::write(&path, body).expect("fixture write");
    }
    let settings = codanna::config::Settings {
        index_path: root.join("index"),
        workspace_root: Some(root.clone()),
        ..Default::default()
    };
    let settings = std::sync::Arc::new(settings);
    let facade = codanna::indexing::IndexFacade::new(std::sync::Arc::clone(&settings))
        .expect("facade builds");
    TimedWorkspace {
        _dir: dir,
        root,
        settings,
        facade,
    }
}

fn index(ws: &mut TimedWorkspace, rel: &str) -> std::time::Duration {
    let started = Instant::now();
    ws.facade
        .index_file(ws.root.join(rel).to_str().expect("utf8 path"))
        .expect("index file");
    started.elapsed()
}

fn symbol_names(ws: &TimedWorkspace) -> BTreeSet<(String, String, String)> {
    ws.facade
        .get_all_symbols()
        .into_iter()
        .map(|s| {
            (
                s.file_path.to_string(),
                s.name.to_string(),
                format!("{:?}", s.kind),
            )
        })
        .collect()
}

fn call_edges(ws: &TimedWorkspace) -> BTreeSet<(String, String)> {
    let mut edges = BTreeSet::new();
    let mut names: std::collections::HashMap<u32, String> = std::collections::HashMap::new();
    for symbol in ws.facade.get_all_symbols() {
        names.insert(symbol.id.value(), symbol.name.to_string());
    }
    let _ = ws
        .facade
        .for_each_relationship::<codanna::storage::StorageError>(|from, to, rel| {
            if format!("{:?}", rel.kind) == "Calls"
                && let (Some(a), Some(b)) = (names.get(&from.value()), names.get(&to.value()))
            {
                edges.insert((a.clone(), b.clone()));
            }
            Ok(())
        });
    edges
}

const LIB_V1: &str = "pub fn orchestrator() { worker_step(); }\npub fn worker_step() {}\n";
const LIB_V2: &str = "pub fn orchestrator() { worker_step(); helper(); }\npub fn worker_step() {}\npub fn helper() {}\n";
const UTIL: &str = "pub fn utility() {}\n";

#[test]
fn full_index_noop_and_single_file_sync_match_clean_oracle() {
    let mut ws = workspace(&[("src/lib.rs", LIB_V1), ("src/util.rs", UTIL)]);
    let first = index(&mut ws, "src/lib.rs");
    let _ = index(&mut ws, "src/util.rs");
    let baseline = symbol_names(&ws);
    assert!(
        baseline.iter().any(|(_, name, _)| name == "orchestrator"),
        "full index must contain fixture symbols: {baseline:?}"
    );
    assert!(
        call_edges(&ws).contains(&("orchestrator".into(), "worker_step".into())),
        "full index must contain the call edge"
    );

    // No-op re-index of unchanged bytes keeps the same symbol set.
    let noop = index(&mut ws, "src/lib.rs");
    assert_eq!(symbol_names(&ws), baseline, "no-op sync must not drift");
    eprintln!(
        "sync timings: first_index_ms={} noop_ms={}",
        first.as_millis(),
        noop.as_millis()
    );

    // Single-file modification syncs exactly that file's symbols.
    std::fs::write(ws.root.join("src/lib.rs"), LIB_V2).expect("rewrite fixture");
    let _ = index(&mut ws, "src/lib.rs");
    let after = symbol_names(&ws);
    assert!(
        after
            .iter()
            .any(|(file, name, _)| file == "src/lib.rs" && name == "helper"),
        "modified symbol must appear: {after:?}"
    );
    assert!(
        after
            .iter()
            .any(|(file, name, _)| file == "src/util.rs" && name == "utility"),
        "untouched file symbols must survive: {after:?}"
    );

    // Clean full oracle over the same final tree must agree exactly.
    let mut oracle = workspace(&[("src/lib.rs", LIB_V2), ("src/util.rs", UTIL)]);
    let _ = index(&mut oracle, "src/lib.rs");
    let _ = index(&mut oracle, "src/util.rs");
    assert_eq!(after, symbol_names(&oracle), "incremental vs clean symbols");
    assert_eq!(
        call_edges(&ws),
        call_edges(&oracle),
        "incremental vs clean call edges"
    );
}

#[test]
fn rename_and_delete_sync_match_clean_oracle() {
    let mut ws = workspace(&[("src/lib.rs", LIB_V1), ("src/util.rs", UTIL)]);
    let _ = index(&mut ws, "src/lib.rs");
    let _ = index(&mut ws, "src/util.rs");

    // Rename: remove the old path, index the new path.
    let old = ws.root.join("src/lib.rs");
    let new = ws.root.join("src/renamed.rs");
    std::fs::rename(&old, &new).expect("rename fixture");
    ws.facade
        .remove_file(old.to_str().expect("utf8 path"))
        .expect("remove old path");
    let _ = index(&mut ws, "src/renamed.rs");
    let renamed = symbol_names(&ws);
    assert!(
        renamed.iter().all(|(file, _, _)| file != "src/lib.rs"),
        "renamed-away path must not linger: {renamed:?}"
    );
    assert!(
        renamed
            .iter()
            .any(|(file, name, _)| file == "src/renamed.rs" && name == "worker_step"),
        "renamed file symbols must serve under the new path: {renamed:?}"
    );

    // Delete: removing the file drops its symbols.
    ws.facade
        .remove_file(new.to_str().expect("utf8 path"))
        .expect("remove deleted file");
    std::fs::remove_file(&new).expect("delete fixture remains gone");
    let remaining = symbol_names(&ws);
    assert!(
        remaining.iter().all(|(_, name, _)| name != "worker_step"),
        "deleted symbols must disappear: {remaining:?}"
    );

    // Clean oracle over the surviving tree agrees.
    let mut oracle = workspace(&[("src/util.rs", UTIL)]);
    let _ = index(&mut oracle, "src/util.rs");
    assert_eq!(remaining, symbol_names(&oracle), "delete vs clean symbols");
}

const DOCUMENTED: &str = "/// Runs one depot roster step.\npub fn depot_step() {}\n";
const DEPOT_PURPOSE: &str = "Coordinates the depot roster timetable";

fn sidecar_store(ws: &TimedWorkspace) -> codanna::indexing::sidecar::SidecarStore {
    codanna::indexing::sidecar::SidecarStore::new(ws.root.clone(), ws.root.join("index"))
}

fn write_sidecar(ws: &TimedWorkspace, rel: &str, text: &str) {
    let body = std::fs::read_to_string(ws.root.join(rel)).expect("source readable");
    let record = codanna::purpose::PurposeRecord::new(
        codanna::purpose::PurposeSubject::File(std::path::PathBuf::from(rel)),
        text,
        codanna::purpose::PurposeOrigin::ReviewAnnotated,
        codanna::purpose::PurposeReviewState::Reviewed,
        codanna::purpose::source_hash_for_text(&body),
    );
    sidecar_store(ws)
        .write(std::path::Path::new(rel), &record)
        .expect("sidecar writes");
}

fn purpose_labels(ws: &TimedWorkspace) -> Vec<(String, String)> {
    ws.facade
        .document_index()
        .search_purpose(64)
        .expect("purpose scan")
        .into_iter()
        .map(|hit| (hit.file_path, hit.text))
        .collect()
}

#[test]
fn sidecar_purpose_indexes_on_directory_sync_without_rewriting_sidecar() {
    let mut ws = workspace(&[("src/depot.rs", DOCUMENTED)]);
    write_sidecar(&ws, "src/depot.rs", DEPOT_PURPOSE);
    let sidecar_path = ws.root.join("index/src/depot.rs.purpose.json");
    let before = std::fs::read(&sidecar_path).expect("sidecar present");

    ws.facade
        .index_directory(&ws.root.join("src"), true)
        .expect("directory syncs");

    let labels = purpose_labels(&ws);
    assert!(
        labels.contains(&("src/depot.rs".to_string(), DEPOT_PURPOSE.to_string())),
        "sidecar purpose must index on sync: {labels:?}"
    );
    assert_eq!(
        std::fs::read(&sidecar_path).expect("sidecar still present"),
        before,
        "indexing reads sidecars; it never rewrites them"
    );
}

#[test]
fn documented_file_derives_comment_purpose_on_sync() {
    let mut ws = workspace(&[("src/depot.rs", DOCUMENTED)]);
    ws.facade
        .index_directory(&ws.root.join("src"), true)
        .expect("directory syncs");
    let labels = purpose_labels(&ws);
    assert!(
        labels
            .iter()
            .any(|(label, text)| label == "src/depot.rs" && text.contains("depot roster step")),
        "comment-derived purpose must index: {labels:?}"
    );
}

#[test]
fn rename_and_delete_prune_purpose_and_sidecars() {
    let mut ws = workspace(&[("src/depot.rs", DOCUMENTED)]);
    write_sidecar(&ws, "src/depot.rs", DEPOT_PURPOSE);
    let _ = index(&mut ws, "src/depot.rs");
    assert_eq!(
        purpose_labels(&ws).len(),
        1,
        "sidecar indexes via index_file"
    );

    // Rename: explicit removal drops the old purpose record and its
    // mirrored sidecar; indexing the new path derives its own record.
    std::fs::rename(ws.root.join("src/depot.rs"), ws.root.join("src/renamed.rs"))
        .expect("rename source");
    ws.facade
        .remove_file(ws.root.join("src/depot.rs").to_str().expect("utf8 path"))
        .expect("remove old path");
    let _ = index(&mut ws, "src/renamed.rs");
    let labels = purpose_labels(&ws);
    assert!(
        labels.iter().all(|(label, _)| label != "src/depot.rs"),
        "renamed-away purpose must not linger: {labels:?}"
    );
    assert!(
        labels.iter().any(|(label, _)| label == "src/renamed.rs"),
        "renamed file derives its own purpose: {labels:?}"
    );
    assert!(
        !ws.root.join("index/src/depot.rs.purpose.json").exists(),
        "renamed-away sidecar must be pruned"
    );

    // An orphaned record with no indexed file prunes on the full pass,
    // sidecar included.
    let orphan = codanna::purpose::PurposeRecord::new(
        codanna::purpose::PurposeSubject::File(std::path::PathBuf::from("src/gone.rs")),
        "Orphaned depot purpose",
        codanna::purpose::PurposeOrigin::ReviewAnnotated,
        codanna::purpose::PurposeReviewState::Reviewed,
        "orphan-hash",
    );
    ws.facade
        .index_purpose_metadata(&orphan)
        .expect("orphan indexes");
    sidecar_store(&ws)
        .write(std::path::Path::new("src/gone.rs"), &orphan)
        .expect("orphan sidecar writes");
    ws.facade.sync_purpose_metadata().expect("sync prunes");
    let labels = purpose_labels(&ws);
    assert!(
        labels.iter().all(|(label, _)| label != "src/gone.rs"),
        "orphaned purpose must prune on sync: {labels:?}"
    );
    assert!(
        !ws.root.join("index/src/gone.rs.purpose.json").exists(),
        "orphaned sidecar must be pruned on sync"
    );

    // Delete the renamed source; removal prunes its purpose too.
    ws.facade
        .remove_file(ws.root.join("src/renamed.rs").to_str().expect("utf8 path"))
        .expect("remove deleted path");
    std::fs::remove_file(ws.root.join("src/renamed.rs")).expect("delete source");
    assert!(
        purpose_labels(&ws).is_empty(),
        "deleted source purpose must prune: {:?}",
        purpose_labels(&ws)
    );
}

#[test]
fn multi_root_sidecars_index_together() {
    let mut ws = workspace(&[("one/alpha.rs", DOCUMENTED), ("two/beta.rs", DOCUMENTED)]);
    write_sidecar(&ws, "one/alpha.rs", "Alpha depot purpose");
    write_sidecar(&ws, "two/beta.rs", "Beta depot purpose");
    ws.facade
        .index_directory(&ws.root.join("one"), true)
        .expect("first root syncs");
    ws.facade
        .index_directory(&ws.root.join("two"), true)
        .expect("second root syncs");
    let labels = purpose_labels(&ws);
    assert!(
        labels.iter().any(|(_, text)| text == "Alpha depot purpose"),
        "{labels:?}"
    );
    assert!(
        labels.iter().any(|(_, text)| text == "Beta depot purpose"),
        "{labels:?}"
    );
}

#[test]
fn subsequent_sync_retries_failed_orphan_sidecar_delete() {
    let ws = workspace(&[("src/gone.rs", DOCUMENTED)]);
    write_sidecar(&ws, "src/gone.rs", DEPOT_PURPOSE);
    let rel = Path::new("src/gone.rs");
    let store = sidecar_store(&ws);
    let record = store.read(rel).unwrap().unwrap();
    ws.facade.index_purpose_metadata(&record).unwrap();
    let sidecar = store.layout().sidecar_path(rel).unwrap();
    let saved = std::fs::read(&sidecar).unwrap();
    std::fs::remove_file(ws.root.join(rel)).unwrap();
    std::fs::remove_file(&sidecar).unwrap();
    std::fs::create_dir(&sidecar).unwrap();
    let first = ws.facade.sync_purpose_metadata().unwrap();

    std::fs::remove_dir(&sidecar).unwrap();
    std::fs::write(&sidecar, saved).unwrap();
    ws.facade.sync_purpose_metadata().unwrap();
    assert!(
        !sidecar.exists(),
        "orphan not retried after first pass: {first:?}"
    );
    assert!(first.errors > 0, "failed delete was silent: {first:?}");
    assert!(purpose_labels(&ws).is_empty());
}

#[test]
fn noop_purpose_sync_rewrites_nothing_and_change_rewrites_only_changed() {
    let mut ws = workspace(&[("src/depot.rs", DOCUMENTED), ("src/util.rs", UTIL)]);
    write_sidecar(&ws, "src/depot.rs", DEPOT_PURPOSE);
    let _ = index(&mut ws, "src/depot.rs");
    let _ = index(&mut ws, "src/util.rs");

    let stats = ws.facade.sync_purpose_metadata().expect("sync");
    assert_eq!(stats.indexed, 0, "index_file already synced: {stats:?}");
    assert_eq!(stats.removed, 0);
    assert_eq!(stats.pruned, 0);
    assert!(stats.unchanged >= 1, "unchanged purpose counted: {stats:?}");

    // Changing one sidecar rewrites exactly that record.
    write_sidecar(&ws, "src/depot.rs", "Revised depot purpose");
    let stats = ws.facade.sync_purpose_metadata().expect("sync");
    assert_eq!(
        stats.indexed, 1,
        "only the changed record rewrites: {stats:?}"
    );
    let labels = purpose_labels(&ws);
    assert!(
        labels.contains(&(
            "src/depot.rs".to_string(),
            "Revised depot purpose".to_string()
        )),
        "{labels:?}"
    );

    // And a further no-op pass is clean again.
    let stats = ws.facade.sync_purpose_metadata().expect("sync");
    assert_eq!(stats.indexed, 0, "second no-op rewrites nothing: {stats:?}");
}

fn _unused(_p: &Path) {}
