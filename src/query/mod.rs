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
pub mod references;
pub mod resolve;
pub mod search;
pub mod vocabulary;

pub use capability::{
    CAPABILITIES_JSON, CAPABILITY_GOLDENS_JSON, CapabilityDomain, CapabilityTable, DOC_WEIGHT,
    GoldenCapQuery, GoldenCapSymbol, MODULE_WEIGHT, NAME_WEIGHT, boost_by_capability,
    capability_of_query, classify_row_domains, classify_symbol, load_capabilities,
    load_capability_goldens, row_domain_of, table as capability_table,
};
pub use cards::{
    ProjectCard, apply_budget, apply_budget_with_fences, budget_for, build_card, finalize_output,
    render_card, render_card_with_fences, should_serve_card, workspace_dir,
};
pub use cite::{
    Citation, CollisionEntry, Freshness, GAP_AMBIGUITY, GAP_DROPPED_NEVER_SERVED,
    GAP_NO_DEFINITION, GAP_NO_DOCSTRING, GAP_NO_MANIFEST, GAP_NO_README, GAP_STALE_EXCERPT,
    GAP_TRUNCATED, Gap, ambiguity_gap, citation_key, citation_label, citation_line, cite_live,
    cite_live_anchored, cite_row, cite_row_anchored, cite_symbol, collision_entries, dropped_gap,
    gap_line, live_bytes_for, rollup, symbol_citation, verify_excerpt, verify_excerpt_anchored,
};
pub use debug::{emit as debug_emit, format_event as debug_format};
pub use enforce::{DEMOTED_MARKER, DEMOTED_RELEVANCE, Enforced, enforce_ranking};
pub use eval::{
    BASELINE_RECALL, Control, EvalReport, Expected, GOLDENS_JSON, GoldenPair, GoldenSet, MDE,
    RecallReport, RecallSweepRow, SWEEP_MARGIN, SWEEP_STEER, ScoredCase, SweepCandidate, bars_hold,
    eval_report, load_goldens, run_recall_sweep, significant, sweep_candidates,
};
pub use gate::{
    GateDecision, GatePolicy, GroundedHit, apply_gate, grounded_atoms, row_names_subject,
    subject_coverage, term_floor, word_grounded_atoms,
};
pub use intent::{
    Intent, IntentVerdict, Operation, QueryContent, STEER_THRESHOLD, StructuredInterpretation,
    Subject, classify, classify_with_enabled, classify_with_gates, code_shaped_query_terms,
    interpret_structure, is_explicit_overview_request, is_path_query, mechanism_action_target,
    orientation_artifact_guard, query_content, query_content_with_gates, steer_is_subject,
    steering_target, task_shape, task_shape_with,
};
pub use recall::{
    DEFAULT_VECTOR_RANK_FLOOR, RRF_K, RecallAudit, RecallHit, Rung, recall_with, rrf_fuse,
};
pub use resolve::{
    LenientId, SymbolResolution, SymbolTarget, TargetRef, find_dotted_members,
    parse_symbol_id_text, resolve_symbol_or_id,
};
pub use search::{
    HybridSearchConfig, SearchCandidate, SearchChannel, SearchFilters, SearchRequest,
    TestAttribution, identifier_segment_match, is_definition_kind, is_fixture_path,
    parse_search_filters, path_penalty, path_penalty_with_attribution, query_segments,
    score_search_candidates, segment_terms, test_attribution,
};
pub use vocabulary::{
    TERM_CAP, contains_cjk, extract_search_terms, focus_clause, focus_clause_with_interrogative,
    focus_query, has_howto_phrase, is_cjk_char, is_distinctive_identifier, is_exact_id_query,
    is_filler, is_generic_structural_term, is_generic_subject_term, is_procedure_frame,
    is_procedure_frame_query, normalize_search_token, query_asks_for_tests, query_term_groups,
    segment_lookup_variants, significant_terms, split_camel_token, split_identifier_segments,
    stem_variants, term_forms, term_grounded_in_forms, term_matches_token, text_token_forms,
    token_forms, tokens_with_camel_subtokens, whole_token_match,
};
