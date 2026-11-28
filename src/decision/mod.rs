//! Decision relevance gate shared contract.
//!
//! One logical judgment both backends implement; the filter never learns
//! which judge ran.

pub mod calibration;
pub mod client;
pub mod filter;
pub mod local;

pub use calibration::{
    BASELINE_RECALL, CalibrationReport, Control, Expected, GoldenPair, GoldenSet, SweepRow,
    ThresholdPair, bars_hold, load_goldens, run_report, sweep_candidates,
};
pub use client::{
    AuditRecord, DecideBackend, DecideClient, DecisionFault, JudgeOutput, ProbeOutcome,
    ScoreDecodeError, ScoreVerdict, batch_body, decision_url, estimate_tokens, score_from_answer,
    truncate_excerpt,
};
pub use filter::{
    FilterDecision, RowAction, RowKind, build_excerpt, classify_verdict, decision_filter,
    should_gate_query,
};
pub use local::{LocalDecideBackend, LocalRunner, PackedRow, pack_rows};
