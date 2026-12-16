//! Decision relevance gate shared contract.
//!
//! One logical judgment both backends implement; the filter never learns
//! which judge ran.

pub mod calibration;
pub mod cache;
pub mod chat;
pub mod client;
pub mod endpoints;
pub mod filter;
pub mod fluent;
pub mod ladder;
pub mod local;
pub mod points;
pub mod prompts;
pub mod registry;

pub use calibration::{
    BASELINE_RECALL, CalibrationReport, Control, Expected, GoldenPair, GoldenSet, SweepRow,
    ThresholdPair, bars_hold, load_goldens, run_report, sweep_candidates,
};
pub use client::{
    AuditRecord, DecideBackend, DecideClient, DecisionFault, JudgeOutput, ProbeOutcome,
    ScoreDecodeError, ScoreVerdict, batch_body, batch_body_with_instructions, choice_from_answer,
    choice_wire_body, decision_url, estimate_tokens, model_fingerprint, score_from_answer,
    truncate_excerpt,
};
pub use endpoints::{
    CHOICE_EXCERPT_CHARS, JudgeBackend, ModelRole, TwinOutcome, backend_for,
    backend_for_relevance_spec, backend_for_selection, backend_for_selection_with_spec,
    decision_selection, disambiguate_best, judge_choice_best, probe_decision, twin_agreement,
};
pub use points::DecisionPoint;
pub use prompts::{
    choice_batch_body, recall_batch_body, recall_batch_body_for_spec, render_question,
};
pub use cache::{VerdictCache, cache_key, from_decision, should_store, to_decision};
pub use chat::{CHAT_MAX_CHARS, ChatAudit, ChatClient, ChatFault};
pub use fluent::FluentBackend;
pub use ladder::{
    LADDER_BREAKER_COOLDOWN_MS, LADDER_BREAKER_THRESHOLD, LADDER_CACHE_CAPACITY, Ladder,
    LadderBackend, LadderCtx, LadderOutcome, Rung, recall_ctx, recall_ctx_spec, recall_pair, rung_line,
};
pub use registry::{
    AuthOutcome, CanaryOutcome, authorize_point, authorize_versioned_point, effective_config,
    fingerprint_for, goldens_hash, load_registry, probe_canary, promote_entry, registry_path,
};
pub use filter::{
    FilterDecision, RowAction, RowKind, build_excerpt, build_task_excerpt, classify_verdict, decision_filter,
    should_gate_query, tally_line,
};
pub use local::{
    LocalDecideBackend, LocalRunner, MAX_QUESTIONS_PER_ROW, PackedRow, pack_rows,
};
