//! Journal durability: intents, kept edits, and reverts.

use codanna::config::Settings;
use codanna::maintain::{
    IntentRecord, apply_journaled, maintain_dir, read_intents, read_journal, read_reverts,
    reconcile_intent, revert_to_text, write_intent,
};
use std::sync::Arc;

fn gate_ctx() -> codanna::maintain::GateCtx<'static> {
    codanna::maintain::GateCtx {
        pre_hash: String::new(),
        protected_globs: &[],
        fix_class: "generic",
        max_bytes: 100_000,
        max_changed_lines: 200,
        before_diags: &[],
        settings: Arc::new(Settings::default()),
    }
}

#[test]
fn maintain_journal_maintain_dir_beside_index() {
    let root = std::path::Path::new("/ws");
    assert_eq!(
        maintain_dir(Some(root)),
        std::path::PathBuf::from("/ws/.codanna/maintain")
    );
}

#[test]
fn maintain_journal_intent_reconciles_live() {
    let dir = tempfile::tempdir().expect("tempdir");
    let record = IntentRecord {
        id: "abc".to_string(),
        path: "src/a.rs".to_string(),
        actor: "D1".to_string(),
        fix_class: "rustfmt".to_string(),
        pre_hash: "h1".to_string(),
        time: 1,
    };
    write_intent(dir.path(), &record).expect("write intent");
    let intents = read_intents(dir.path());
    assert_eq!(intents.len(), 1);
    assert_eq!(
        reconcile_intent(&intents[0], "h1"),
        codanna::maintain::journal::Reconcile::Clean
    );
    assert_eq!(
        reconcile_intent(&intents[0], "h2"),
        codanna::maintain::journal::Reconcile::Moved
    );
}

#[test]
fn maintain_journal_apply_journals_keep_and_clears_intent() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("a.rs");
    let before = "fn k() -> i32 {\n    1\n}\n";
    let after = "fn k() -> i32 {\n    2\n}\n";
    std::fs::write(&path, before).expect("fixture");
    let mut ctx = gate_ctx();
    ctx.pre_hash = codanna::indexing::calculate_hash(before);
    let report = apply_journaled(&path, after, &ctx, dir.path(), "D1");
    assert!(
        report.is_kept(),
        "clean patch certifies: {:?}",
        report.gates
    );
    assert_eq!(std::fs::read_to_string(&path).expect("read"), after);
    assert!(read_intents(dir.path()).is_empty(), "intent cleared");
    assert_eq!(read_journal(dir.path()).len(), 1);
    let reverts = read_reverts(dir.path());
    assert_eq!(reverts.len(), 1);

    // Revert restores the pre-edit text while live matches post.
    let restored = revert_to_text(dir.path(), &reverts[0].id, after).expect("revert resolves");
    assert_eq!(restored, before);
    // A moved live file refuses the revert instead of overwriting.
    assert!(revert_to_text(dir.path(), &reverts[0].id, "moved").is_err());
    assert!(revert_to_text(dir.path(), "nope", after).is_err());
}
