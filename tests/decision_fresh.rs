use codanna::indexing::freshness::{
    Bucket, FreshnessStore, StoreState, doc_hash, generation_mismatch, interfaces_equal,
    retain_changed_docs, symbol_receipts,
};
use codanna::{FileId, Range, Symbol, SymbolId, SymbolKind};
use std::path::PathBuf;

fn write(root: &std::path::Path, rel: &str, body: &str) -> PathBuf {
    let path = root.join(rel);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("fixture dirs");
    }
    std::fs::write(&path, body).expect("fixture file");
    path
}

fn sym(name: &str, id: u32, sig: Option<&str>, doc: Option<&str>) -> Symbol {
    let mut s = Symbol::new(
        SymbolId::new(id).unwrap(),
        name,
        SymbolKind::Function,
        FileId::new(1).unwrap(),
        Range::new(0, 0, 2, 1),
    );
    if let Some(sig) = sig {
        s = s.with_signature(sig);
    }
    if let Some(doc) = doc {
        s = s.with_doc(doc);
    }
    s
}

fn commit_all(store: &mut FreshnessStore, root: &std::path::Path, rels: &[&str]) {
    for rel in rels {
        store.record_file(root, rel).expect("record");
    }
    store.commit().expect("commit");
}

#[test]
fn decision_fresh_converged_pass_reprocesses_zero() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    write(root, "a.rs", "fn alpha() {}\n");
    write(root, "b.rs", "fn beta() {}\n");
    let mut store = match FreshnessStore::open(&root.join("index"), false) {
        StoreState::Clean(s) => s,
        StoreState::Dirty(reason) => panic!("fresh dir must open clean: {reason}"),
    };
    commit_all(&mut store, root, &["a.rs", "b.rs"]);
    let diff = store
        .classify_all(root, &["a.rs".to_string(), "b.rs".to_string()])
        .expect("classify");
    assert!(diff.is_empty(), "converged pass reprocesses nothing");
    assert_eq!(diff.unchanged.len(), 2);
    // A second identical pass is equally clean: receipts are stable.
    let again = store
        .classify_all(root, &["a.rs".to_string(), "b.rs".to_string()])
        .expect("classify");
    assert!(again.is_empty());
}

#[test]
fn decision_fresh_touch_without_change_skips_all_stages() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    let path = write(root, "a.rs", "fn alpha() {}\n");
    let mut store = match FreshnessStore::open(&root.join("index"), false) {
        StoreState::Clean(s) => s,
        StoreState::Dirty(reason) => panic!("fresh dir must open clean: {reason}"),
    };
    commit_all(&mut store, root, &["a.rs"]);
    // Same bytes, bumped mtime: the hash tiebreak proves nothing changed.
    std::fs::write(&path, "fn alpha() {}\n").expect("rewrite same bytes");
    let now = std::time::SystemTime::now() + std::time::Duration::from_secs(60);
    std::fs::File::options()
        .write(true)
        .open(&path)
        .expect("open")
        .set_modified(now)
        .expect("bump mtime");
    let bucket = store.classify(root, "a.rs").expect("classify");
    assert_eq!(bucket, Bucket::Unchanged);
}

#[test]
fn decision_fresh_content_change_is_modified_new_and_deleted() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    write(root, "a.rs", "fn alpha() {}\n");
    let mut store = match FreshnessStore::open(&root.join("index"), false) {
        StoreState::Clean(s) => s,
        StoreState::Dirty(reason) => panic!("fresh dir must open clean: {reason}"),
    };
    commit_all(&mut store, root, &["a.rs"]);
    // Settled content change (mtime pinned old) is Modified, never Pending.
    write(root, "a.rs", "fn alpha_changed() {}\n");
    let old = std::time::SystemTime::now() - std::time::Duration::from_secs(60);
    let target = root.join("a.rs");
    std::fs::File::options()
        .write(true)
        .open(&target)
        .expect("open")
        .set_modified(old)
        .expect("pin mtime");
    assert_eq!(
        store.classify(root, "a.rs").expect("classify"),
        Bucket::Modified
    );
    // Untracked present files are Added; tracked missing files are Deleted.
    write(root, "new.rs", "fn new() {}\n");
    assert_eq!(
        store.classify(root, "new.rs").expect("classify"),
        Bucket::Added
    );
    std::fs::remove_file(root.join("a.rs")).expect("remove");
    assert_eq!(
        store.classify(root, "a.rs").expect("classify"),
        Bucket::Deleted
    );
}

#[test]
fn decision_fresh_recent_change_defers_to_settled_burst() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    write(root, "a.rs", "fn alpha() {}\n");
    let mut store = match FreshnessStore::open(&root.join("index"), false) {
        StoreState::Clean(s) => s,
        StoreState::Dirty(reason) => panic!("fresh dir must open clean: {reason}"),
    };
    commit_all(&mut store, root, &["a.rs"]);
    // Freshly written different bytes: mtime is inside the settle quantum,
    // so the file waits for the next burst instead of half-reading.
    write(root, "a.rs", "fn alpha_hot() {}\n");
    assert_eq!(
        store.classify(root, "a.rs").expect("classify"),
        Bucket::Pending
    );
}

#[test]
fn decision_fresh_body_only_edit_keeps_interface_hash() {
    let before = vec![sym("alpha", 1, Some("fn alpha() -> i32"), Some("Alpha."))];
    let after = vec![sym("alpha", 1, Some("fn alpha() -> i32"), Some("Alpha."))];
    let old_receipts = symbol_receipts(&before, "hash-body-v1");
    let new_receipts = symbol_receipts(&after, "hash-body-v2");
    assert_eq!(old_receipts.len(), 1);
    assert_eq!(
        old_receipts[0].interface_hash,
        new_receipts[0].interface_hash
    );
    assert_eq!(old_receipts[0].doc_hash, new_receipts[0].doc_hash);
    assert_ne!(old_receipts[0].content_hash, new_receipts[0].content_hash);
    assert!(interfaces_equal(&old_receipts, &new_receipts));
    let renamed = vec![sym("beta", 2, Some("fn beta() -> i32"), Some("Beta."))];
    assert!(!interfaces_equal(
        &old_receipts,
        &symbol_receipts(&renamed, "hash-body-v1")
    ));
}

#[test]
fn decision_fresh_commit_order_refuses_mixed_generations() {
    assert!(!generation_mismatch(Some(3), 3));
    assert!(!generation_mismatch(None, 0));
    assert!(!generation_mismatch(Some(2), 5));
    // Manifest stamped past the receipts means the receipt write was
    // lost: refuse the incremental, heal with a full pass instead.
    assert!(generation_mismatch(Some(6), 5));
}

#[test]
fn decision_fresh_open_refuses_without_receipts_or_on_corruption() {
    let dir = tempfile::tempdir().expect("tempdir");
    let index_dir = dir.path().join("index");
    std::fs::create_dir_all(&index_dir).expect("index dir");
    // Empty index with no receipts opens clean; a populated index with
    // no receipts is a mixed pair and refuses.
    assert!(matches!(
        FreshnessStore::open(&index_dir, false),
        StoreState::Clean(_)
    ));
    assert!(matches!(
        FreshnessStore::open(&index_dir, true),
        StoreState::Dirty(_)
    ));
    std::fs::write(index_dir.join("freshness.json"), "{corrupt").expect("corrupt");
    assert!(matches!(
        FreshnessStore::open(&index_dir, true),
        StoreState::Dirty(_)
    ));
}

#[test]
fn decision_fresh_facade_refuses_mixed_receipt_pair() {
    let dir = tempfile::tempdir().expect("tempdir");
    let settings = std::sync::Arc::new(codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: None,
        ..Default::default()
    });
    std::fs::create_dir_all(settings.index_path.clone()).expect("index dir");
    let facade = codanna::indexing::facade::IndexFacade::new(std::sync::Arc::clone(&settings))
        .expect("facade builds");
    // No receipts on an empty index is clean, never a refusal.
    assert!(!facade.freshness_dirty());
    // A torn receipt write beside index state refuses the incremental.
    std::fs::write(settings.index_path.join("freshness.json"), "{torn").expect("torn");
    assert!(facade.freshness_dirty());
    std::fs::remove_file(settings.index_path.join("freshness.json")).expect("remove");
    assert!(!facade.freshness_dirty());
}

#[test]
fn decision_fresh_doc_unchanged_symbols_skip_regeneration() {
    use std::collections::HashMap;
    let known = symbol_receipts(
        &[sym("alpha", 1, Some("fn alpha()"), Some("Alpha doc"))],
        "body-v1",
    );
    let known = &known[0];
    let known_docs: HashMap<&str, &str> = [(known.name.as_str(), known.doc_hash.as_str())]
        .into_iter()
        .collect();
    let id = |n: u32| codanna::SymbolId::new(n).unwrap();
    let live_names: HashMap<codanna::SymbolId, &str> =
        [(id(1), "alpha"), (id(2), "beta")].into_iter().collect();
    // Same doc: skip. Changed doc, unknown symbol: regenerate.
    let mut candidates: Vec<(codanna::SymbolId, String, String)> = vec![
        (id(1), "Alpha doc".to_string(), "rs".to_string()),
        (id(1), "Alpha changed".to_string(), "rs".to_string()),
        (id(2), "Beta doc".to_string(), "rs".to_string()),
    ];
    retain_changed_docs(&mut candidates, &known_docs, &live_names);
    assert_eq!(candidates.len(), 2);
    assert!(candidates.iter().all(|(_, doc, _)| doc != "Alpha doc"));
    assert_eq!(doc_hash(Some("Alpha doc")), known.doc_hash);
}

#[test]
fn decision_fresh_rename_pairs_in_one_settled_burst() {
    // A rename arrives as remove(old) + create(new); the settled burst
    // holds both sides so pairing never sees a delete eat the move.
    let mut debouncer = codanna::watcher::Debouncer::new(0);
    let old = PathBuf::from("/tree/old.rs");
    let new = PathBuf::from("/tree/new.rs");
    debouncer.record_removal(old.clone());
    debouncer.record(new.clone());
    let (removed, modified) = debouncer
        .take_settled_burst()
        .expect("settled burst pairs both sides");
    assert_eq!(removed, vec![old]);
    assert_eq!(modified, vec![new]);
}

#[test]
fn decision_fresh_pipeline_converged_pass_reprocesses_zero() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("fixture");
    std::fs::create_dir_all(&root).expect("fixture");
    std::fs::write(root.join("a.py"), "def alpha():\n    pass\n").expect("write");
    let settings = std::sync::Arc::new(codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: None,
        ..Default::default()
    });
    let index = std::sync::Arc::new(
        codanna::storage::DocumentIndex::new(settings.index_path.join("tantivy"), &settings)
            .expect("index builds"),
    );
    let pipeline =
        codanna::indexing::pipeline::Pipeline::with_settings(std::sync::Arc::clone(&settings));
    pipeline
        .index_incremental(&root, std::sync::Arc::clone(&index), None, None, true)
        .expect("force pass");
    let served_before = format!(
        "{:?}",
        index.find_symbols_by_name("alpha", None).expect("lookup")
    );
    let stats = pipeline
        .index_incremental(&root, std::sync::Arc::clone(&index), None, None, false)
        .expect("converged pass");
    assert_eq!(
        (
            stats.new_files,
            stats.modified_files,
            stats.deleted_files,
            stats.renamed_files
        ),
        (0, 0, 0, 0),
        "converged pass reprocesses zero files"
    );
    // Index internals only: served sets stay byte-identical across the pass.
    let served_after = format!(
        "{:?}",
        index.find_symbols_by_name("alpha", None).expect("lookup")
    );
    assert_eq!(served_before, served_after);
    assert!(served_after.contains("alpha"));
}
