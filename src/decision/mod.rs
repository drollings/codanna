//! Decision relevance gate shared contract.
//!
//! One logical judgment both backends implement; the filter never learns
//! which judge ran.

pub mod cache;
pub mod calibration;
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

pub use cache::{VerdictCache, cache_key, from_decision, should_store, to_decision};
pub use calibration::{
    BASELINE_RECALL, CHOICE_ACTS, CHOICE_BATTERY_JSON, CalibrationReport, ChoiceCalibrationReport,
    ChoiceGoldenCase, ChoiceGoldenSet, ChoiceSweepRow, ChoiceThreshold, Control, Expected,
    GoldenPair, GoldenSet, SweepRow, ThresholdPair, bars_hold, load_choice_goldens, load_goldens,
    run_choice_report, run_report, sweep_candidates, sweep_choice_report,
};
pub use chat::{CHAT_MAX_CHARS, ChatAudit, ChatClient, ChatFault};
pub use client::{
    AuditRecord, DecideBackend, DecideClient, DecisionFault, JudgeOutput, ProbeOutcome,
    ScoreDecodeError, ScoreVerdict, batch_body, batch_body_with_instructions,
    bounded_judge_timeout_ms, choice_from_answer, choice_wire_body, decision_url, estimate_tokens,
    model_fingerprint, score_from_answer, truncate_excerpt,
};
pub use endpoints::{
    CHOICE_EXCERPT_CHARS, JudgeBackend, ModelRole, TwinOutcome, backend_for,
    backend_for_relevance_spec, backend_for_selection, backend_for_selection_with_spec,
    decision_selection, disambiguate_best, disambiguate_best_verdict, judge_choice_best,
    judge_choice_best_verdict, probe_decision, twin_agreement,
};
pub use filter::{
    FilterDecision, RowAction, RowKind, build_excerpt, build_task_excerpt, classify_verdict,
    decision_filter, should_gate_query, tally_line,
};
pub use fluent::FluentBackend;
pub use ladder::{
    LADDER_BREAKER_COOLDOWN_MS, LADDER_BREAKER_THRESHOLD, LADDER_CACHE_CAPACITY, Ladder,
    LadderBackend, LadderCtx, LadderOutcome, Rung, recall_ctx, recall_ctx_spec, recall_pair,
    rung_line,
};
pub use local::{LocalDecideBackend, LocalRunner, MAX_QUESTIONS_PER_ROW, PackedRow, pack_rows};
pub use points::DecisionPoint;
pub use prompts::{
    choice_batch_body, recall_batch_body, recall_batch_body_for_spec, render_question,
};
pub use registry::{
    AuthOutcome, CanaryOutcome, PointAuthority, authorize_gate, authorize_point,
    authorize_versioned_point, choice_battery_hash, effective_config, fingerprint_for,
    goldens_hash, load_registry, point_dataset_hash, probe_canary, promote_choice_entry,
    promote_entry, registry_path,
};
