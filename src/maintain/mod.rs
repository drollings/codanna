//! Mechanical fix loop over Rust sources, plus its read-only twin.
//!
//! Explicit `fix` command only, never an MCP tool: the loop edits bytes,
//! so invocation itself is the opt-in. Reads never import this tree.
pub mod breaker;
pub mod gates;
pub mod journal;
pub mod suggest;
pub mod toolchain;
pub mod triage;
pub mod waves;

pub use breaker::{BreakerConfig, LoopBreaker};
pub use gates::{
    ChangedFile, FixReport, FixVerdict, GateCtx, GateOutcome, GateVerdict, apply_verified_patch,
    gates_passed, run_gates,
};
pub use journal::{
    IntentRecord, JournalEntry, Reconcile, RevertRecord, UndoConflict, apply_journaled,
    maintain_dir, read_intents, read_journal, read_reverts, reconcile_intent, revert_to_text,
    write_intent,
};
pub use suggest::{
    Suggestion, apply_suggestions, insert_use_line, parse_clippy_span, parse_clippy_suggestions,
    recipe_import, recipe_mut, test_spans,
};
pub use toolchain::{
    ClippyDiagnostic, ClippyReport, attribute_diagnostics, find_rustfmt_config, package_edition,
    package_root, prose_pressure_keys, run_clippy, rustfmt_check_ok, rustfmt_edition_for,
    rustfmt_file, rustfmt_format,
};
pub use triage::{
    TriageVerdict, fix_class_for_code, is_denied_code, static_classify, triage_residual,
};
pub use waves::{
    ClippyRunner, DecideCtx, Escalation, FileFeedback, ImportResolver, PackageFailure, WaveCtx,
    WaveReport, run_fix_waves,
};
