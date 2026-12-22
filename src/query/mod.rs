//! Intent-routed recall over an ordered ladder with a grounding gate.
//!
//! Deterministic only: models judge candidates elsewhere, never routes.

pub mod capability;
pub mod cards;
pub mod cite;
pub mod debug;
pub mod enforce;
pub mod eval;
pub mod gate;
pub mod intent;
pub mod recall;
pub mod vocabulary;

pub use capability::{
    CAPABILITIES_JSON, CAPABILITY_GOLDENS_JSON, CapabilityDomain, CapabilityTable, DOC_WEIGHT,
    GoldenCapQuery, GoldenCapSymbol, MODULE_WEIGHT, NAME_WEIGHT, boost_by_capability,
    capability_of_query, classify_row_domains, classify_symbol, load_capabilities,
    load_capability_goldens, row_domain_of, table as capability_table,
};
pub use cards::{
    ProjectCard, apply_budget, budget_for, build_card, finalize_output, render_card,
    should_serve_card, workspace_dir,
};
pub use cite::{
    Citation, CollisionEntry, Freshness, GAP_AMBIGUITY, GAP_DROPPED_NEVER_SERVED,
    GAP_NO_DEFINITION, GAP_NO_DOCSTRING, GAP_NO_MANIFEST, GAP_NO_README, GAP_STALE_EXCERPT,
    GAP_TRUNCATED, Gap, ambiguity_gap, citation_line, cite_live, cite_live_anchored, cite_row,
    cite_row_anchored, cite_symbol, collision_entries, dropped_gap, gap_line, live_bytes_for,
    rollup, verify_excerpt, verify_excerpt_anchored,
};
pub use debug::{emit as debug_emit, format_event as debug_format};
pub use enforce::{DEMOTED_MARKER, DEMOTED_RELEVANCE, Enforced, enforce_ranking};
pub use eval::{
    BASELINE_RECALL, Control, EvalReport, Expected, GOLDENS_JSON, GoldenPair, GoldenSet, MDE,
    RecallReport, RecallSweepRow, SCORECARD_BASELINE_JSON, SWEEP_MARGIN, SWEEP_STEER,
    ScorecardBaseline, ScorecardMetrics, ScoredCase, SweepCandidate, bars_hold, eval_report,
    load_goldens, load_scorecard_baseline, run_recall_sweep, significant, sweep_candidates,
};
pub use gate::{
    GateDecision, GatePolicy, GroundedHit, apply_gate, grounded_atoms, row_names_subject,
    subject_coverage, term_floor, word_grounded_atoms,
};
pub use intent::{
    Intent, IntentVerdict, Operation, QueryContent, STEER_THRESHOLD, StructuredInterpretation,
    Subject, classify, interpret_structure, is_path_query, mechanism_action_target, query_content,
    steer_is_subject, steering_target, task_shape, task_shape_with,
};
pub use recall::{
    DEFAULT_VECTOR_RANK_FLOOR, RRF_K, RecallAudit, RecallHit, Rung, recall_with, rrf_fuse,
};
pub use vocabulary::{
    TERM_CAP, contains_cjk, focus_clause, focus_query, has_howto_phrase, is_cjk_char,
    is_exact_id_query, is_filler, is_generic_structural_term, is_generic_subject_term,
    is_procedure_frame, is_procedure_frame_query, query_term_groups, significant_terms,
    split_camel_token, stem_variants, term_forms, term_grounded_in_forms, term_matches_token,
    text_token_forms, token_forms, tokens_with_camel_subtokens, whole_token_match,
};
