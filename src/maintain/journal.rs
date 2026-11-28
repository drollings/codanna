//! Durable fix records: write-ahead intents, kept-edit journal, and
//! revert pre-images. Killed runs reconcile from live bytes; human
//! edits are never overwritten.

use std::path::{Path, PathBuf};

use crate::indexing::calculate_hash;

/// Maintain state dir beside the index (`.codanna/maintain`).
#[must_use]
pub fn maintain_dir(workspace_root: Option<&Path>) -> PathBuf {
    let root = workspace_root
        .map(Path::to_path_buf)
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."));
    root.join(".codanna").join("maintain")
}

/// Write-ahead intent: recorded before any write, cleared after.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct IntentRecord {
    /// Stable id (content hash prefix).
    pub id: String,
    /// Target file.
    pub path: String,
    /// Acting rung (`D1`, `D2`, `recipe`).
    pub actor: String,
    /// Declared fix class.
    pub fix_class: String,
    /// Live content hash at analysis time.
    pub pre_hash: String,
    /// Unix seconds.
    pub time: u64,
}

/// Reconcile an intent against live bytes before acting on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reconcile {
    /// Live bytes match the analysis-time hash: safe to proceed.
    Clean,
    /// A human (or another run) moved the file: hold, never overwrite.
    Moved,
}

/// Check an intent against the live content hash.
#[must_use]
pub fn reconcile_intent(record: &IntentRecord, live_hash: &str) -> Reconcile {
    if record.pre_hash == live_hash {
        Reconcile::Clean
    } else {
        Reconcile::Moved
    }
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn intent_path(dir: &Path, id: &str) -> PathBuf {
    dir.join("wal").join(format!("{id}.json"))
}

/// Record a write-ahead intent; the caller owns the journal dir.
pub fn write_intent(dir: &Path, record: &IntentRecord) -> std::io::Result<()> {
    std::fs::create_dir_all(dir.join("wal"))?;
    std::fs::write(
        intent_path(dir, &record.id),
        serde_json::to_string_pretty(record).unwrap_or_else(|_| "{}".to_string()),
    )?;
    Ok(())
}

/// Load all pending intents, oldest first.
#[must_use]
pub fn read_intents(dir: &Path) -> Vec<IntentRecord> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir.join("wal")) else {
        return out;
    };
    for entry in entries.flatten() {
        if entry.path().extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        if let Ok(body) = std::fs::read_to_string(entry.path()) {
            if let Ok(record) = serde_json::from_str::<IntentRecord>(&body) {
                out.push(record);
            }
        }
    }
    out.sort_by_key(|record| record.time);
    out
}

/// Clear an intent after its patch kept or reverted.
pub fn clear_intent(dir: &Path, id: &str) {
    let _ = std::fs::remove_file(intent_path(dir, id));
}

/// Revert pre-image for one kept edit.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RevertRecord {
    /// Stable id shared with the journal entry.
    pub id: String,
    /// Target file.
    pub path: String,
    /// Acting rung.
    pub actor: String,
    /// Full text before the edit.
    pub pre_text: String,
    /// Full text after the edit.
    pub post_text: String,
    /// Unix seconds.
    pub time: u64,
}

impl RevertRecord {
    /// Build from a kept patch with both texts present.
    #[must_use]
    pub fn new(path: &str, actor: &str, pre_text: &str, post_text: &str, pre_hash: &str) -> Self {
        let id = calculate_hash(&format!("{path}\0{actor}\0{pre_hash}\0{}", now_secs()));
        Self {
            id: id.chars().take(12).collect(),
            path: path.to_string(),
            actor: actor.to_string(),
            pre_text: pre_text.to_string(),
            post_text: post_text.to_string(),
            time: now_secs(),
        }
    }
}

/// Append a revert record; returns its id.
pub fn append_revert(dir: &Path, record: &RevertRecord) -> String {
    let _ = std::fs::create_dir_all(dir.join("reverts"));
    let path = dir.join("reverts").join(format!("{}.json", record.id));
    let _ = std::fs::write(
        &path,
        serde_json::to_string_pretty(record).unwrap_or_else(|_| "{}".to_string()),
    );
    record.id.clone()
}

/// Load all revert records, oldest first.
#[must_use]
pub fn read_reverts(dir: &Path) -> Vec<RevertRecord> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir.join("reverts")) else {
        return out;
    };
    for entry in entries.flatten() {
        if let Ok(body) = std::fs::read_to_string(entry.path()) {
            if let Ok(record) = serde_json::from_str::<RevertRecord>(&body) {
                out.push(record);
            }
        }
    }
    out.sort_by_key(|record| record.time);
    out
}

/// One kept edit for the review ledger.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct JournalEntry {
    /// Stable id shared with the revert record.
    pub id: String,
    /// Unix seconds.
    pub time: u64,
    /// Target file.
    pub path: String,
    /// Acting rung.
    pub actor: String,
    /// Declared fix class.
    pub fix_class: String,
    /// Content hash before the edit.
    pub pre_hash: String,
    /// Content hash after the edit.
    pub post_hash: String,
    /// Gate verdicts in run order (`id:outcome`).
    pub gates: Vec<String>,
}

impl JournalEntry {
    /// Build from a kept patch report.
    #[must_use]
    pub fn new(
        id: &str,
        path: &str,
        actor: &str,
        fix_class: &str,
        pre_hash: &str,
        post_hash: &str,
        report: &crate::maintain::FixReport,
    ) -> Self {
        Self {
            id: id.to_string(),
            time: now_secs(),
            path: path.to_string(),
            actor: actor.to_string(),
            fix_class: fix_class.to_string(),
            pre_hash: pre_hash.to_string(),
            post_hash: post_hash.to_string(),
            gates: report
                .gates
                .iter()
                .map(|verdict| {
                    format!(
                        "{}:{}",
                        verdict.id,
                        match verdict.outcome {
                            crate::maintain::GateOutcome::Pass => "pass",
                            crate::maintain::GateOutcome::Skip => "skip",
                            crate::maintain::GateOutcome::Fail(_) => "fail",
                        }
                    )
                })
                .collect(),
        }
    }

    /// Append-only row name for the journal log.
    #[must_use]
    pub fn file_name(&self) -> String {
        format!("{}-{}.jsonl", self.time, self.id)
    }
}

/// Append a journal entry to the readable ledger log.
pub fn append_journal(dir: &Path, entry: &JournalEntry) -> String {
    let _ = std::fs::create_dir_all(dir.join("journal"));
    let row = serde_json::to_string(entry).unwrap_or_else(|_| "{}".to_string());
    let path = dir.join("journal").join(entry.file_name());
    let _ = std::fs::write(&path, format!("{row}\n"));
    entry.id.clone()
}

/// Load the readable ledger, oldest first.
#[must_use]
pub fn read_journal(dir: &Path) -> Vec<JournalEntry> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir.join("journal")) else {
        return out;
    };
    let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    files.sort();
    for path in files {
        if let Ok(body) = std::fs::read_to_string(&path) {
            if let Ok(entry) = serde_json::from_str::<JournalEntry>(&body) {
                out.push(entry);
            }
        }
    }
    out
}

/// Revert conflict: live bytes moved since the kept edit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UndoConflict {
    /// Human-readable reason; the file is untouched.
    pub reason: String,
}

/// Resolve a revert id to its pre-edit text. Refuses when live bytes
/// no longer match the recorded post text: a human edit in between
/// wins over the revert.
pub fn revert_to_text(dir: &Path, id: &str, live_text: &str) -> Result<String, UndoConflict> {
    let record = read_reverts(dir)
        .into_iter()
        .find(|record| record.id == id || record.id.starts_with(id))
        .ok_or_else(|| UndoConflict {
            reason: format!("no revert record for id {id}"),
        })?;
    if calculate_hash(live_text) != calculate_hash(&record.post_text) {
        return Err(UndoConflict {
            reason: "live bytes moved since the kept edit; revert refused".to_string(),
        });
    }
    Ok(record.pre_text)
}

/// Journaled apply: write the intent first, gate the patch, journal the
/// keep with its revert pre-image, and always clear the intent. A
/// refusal or a crash leaves either the intent (reconciled next run)
/// or the untouched file — never a half write.
pub fn apply_journaled(
    path: &Path,
    text: &str,
    ctx: &crate::maintain::GateCtx,
    journal_dir: &Path,
    actor: &str,
) -> crate::maintain::FixReport {
    let live = std::fs::read_to_string(path).unwrap_or_default();
    let pre_hash = calculate_hash(&live);
    let intent = IntentRecord {
        id: calculate_hash(&format!("{}\0{actor}\0{pre_hash}", path.display()))
            .chars()
            .take(12)
            .collect(),
        path: path.to_string_lossy().into_owned(),
        actor: actor.to_string(),
        fix_class: ctx.fix_class.to_string(),
        pre_hash: pre_hash.clone(),
        time: now_secs(),
    };
    let _ = write_intent(journal_dir, &intent);
    let report = crate::maintain::apply_verified_patch(path, text, ctx);
    if report.is_kept() {
        let post = std::fs::read_to_string(path).unwrap_or_default();
        let revert = RevertRecord::new(&intent.path, actor, &live, &post, &pre_hash);
        append_revert(journal_dir, &revert);
        append_journal(
            journal_dir,
            &JournalEntry::new(
                &revert.id,
                &intent.path,
                actor,
                ctx.fix_class,
                &pre_hash,
                &calculate_hash(&post),
                &report,
            ),
        );
    }
    clear_intent(journal_dir, &intent.id);
    report
}
