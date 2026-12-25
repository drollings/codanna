//! Investigation coordinator: scripted model-free snapshots drive lane
//! planning, budget charging, admission, pins, and termination.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use codanna::config::Settings;
use codanna::explain::adapter::source::canonical_evidence_id;
use codanna::explain::drill::{
    ExplainLoopConfig, LoopOutcome, LoopPoolEvaluator, LoopPoolSnapshot, LoopRunInputs,
    run_investigation_loop,
};
use codanna::explain::evidence::EvidenceItem;
use codanna::explain::policy::LoopActionKind;
use codanna::explain::render::Substantiation;
use codanna::explain::retrieval::{RetrievalBundle, retrieve_candidates};
use codanna::indexing::IndexFacade;
use codanna::query::Intent;
use fluent_concurrency::stream::StreamAbort;

struct Fixture {
    _dir: tempfile::TempDir,
    settings: Arc<Settings>,
    facade: Arc<IndexFacade>,
    bundle: RetrievalBundle,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("alpha.rs"),
        "/// Alpha telemetry engine runs the alpha step for requests.\npub fn alpha_engine() { alpha_step(); }\n/// Alpha telemetry step does the work.\npub fn alpha_step() { helper_alpha(); }\n/// Helper alpha.\npub fn helper_alpha() {}\npub trait Worker { fn work(&self); }\npub struct Alpha;\nimpl Worker for Alpha { fn work(&self) { alpha_step(); } }\n",
    )
    .expect("write alpha");
    std::fs::write(dir.path().join("README.md"), "# Alpha telemetry\n\nalpha telemetry engine notes for operators\n\n## Installation\n\nInstallation of the alpha telemetry engine takes one step.\n")
        .expect("write readme");
    let settings = Arc::new(Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    });
    let mut facade = IndexFacade::new(Arc::clone(&settings)).expect("facade");
    facade
        .index_file(dir.path().join("alpha.rs").to_str().expect("utf8"))
        .expect("index");
    let bundle = retrieve_candidates(
        &facade,
        &settings,
        Intent::Conceptual,
        "how does alpha telemetry work",
        8,
    );
    Fixture {
        _dir: dir,
        settings,
        facade: Arc::new(facade),
        bundle,
    }
}

/// Scripted evaluator: served rows are the bundle rows in order, with a
/// fixed substantiation verdict. Zero dials by construction.
struct StubEvaluator {
    substantiated: bool,
}

impl LoopPoolEvaluator for StubEvaluator {
    async fn evaluate(
        &self,
        bundle: &RetrievalBundle,
        limit: usize,
    ) -> Result<LoopPoolSnapshot, String> {
        let served: Vec<EvidenceItem> = bundle
            .rows
            .iter()
            .take(limit.max(1))
            .map(|(item, _)| item.clone())
            .collect();
        let mut row_labels = std::collections::BTreeMap::new();
        if !served.is_empty() {
            row_labels.insert("unjudged".to_string(), served.len());
        }
        Ok(LoopPoolSnapshot {
            served_record_ids: bundle
                .rows
                .iter()
                .take(limit.max(1))
                .map(|(item, _)| canonical_evidence_id(&item.file, item.symbol_id))
                .collect(),
            served,
            row_labels,
            doctrine_abstained: bundle.facts.doctrine_abstained,
            doctrine_reasons: bundle.facts.doctrine_reasons.clone(),
            substantiation: if self.substantiated {
                Substantiation::Grounded
            } else {
                Substantiation::Ungrounded {
                    reasons: vec!["stub ungrounded".to_string()],
                }
            },
            docs: bundle.docs.clone(),
            trimmed_count: 0,
            trimmed_record_ids: Vec::new(),
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn run_coordinator(
    fixture: &Fixture,
    base: RetrievalBundle,
    stub: &StubEvaluator,
    config: ExplainLoopConfig,
    deadline: std::time::Instant,
    abort: StreamAbort,
) -> LoopOutcome {
    run_coordinator_query(
        fixture,
        base,
        stub,
        config,
        deadline,
        abort,
        "how does alpha telemetry work",
    )
}

#[allow(clippy::too_many_arguments)]
fn run_coordinator_query(
    fixture: &Fixture,
    base: RetrievalBundle,
    stub: &StubEvaluator,
    config: ExplainLoopConfig,
    deadline: std::time::Instant,
    abort: StreamAbort,
    query: &str,
) -> LoopOutcome {
    let adjacency: HashMap<u32, HashSet<u32>> = HashMap::new();
    let frozen = Arc::new(
        codanna::explain::rank::QueryRankContext::from_query_and_rows_with_taxonomy(
            query,
            base.rows.iter().map(|(item, _)| item),
            &adjacency,
            None,
        ),
    );
    let inputs = LoopRunInputs {
        facade: Arc::clone(&fixture.facade),
        settings: Arc::clone(&fixture.settings),
        service: Arc::new(codanna::explain::ExplainService::default()),
        intent: Intent::Conceptual,
        query: query.to_string(),
        limit: 8,
        config,
        abort,
        deadline,
        calls: Arc::new(AtomicUsize::new(0)),
        frozen_context: frozen,
    };
    common_core::runtime::block_on(run_investigation_loop(stub, &inputs, base))
        .expect("coordinator completes")
}

fn config(round_chars: usize) -> ExplainLoopConfig {
    ExplainLoopConfig {
        enabled: true,
        max_rounds: 3,
        round_chars,
        report_stopped: true,
        wide_only: false,
    }
}

fn future_deadline() -> std::time::Instant {
    std::time::Instant::now() + std::time::Duration::from_secs(60)
}

fn symbols(bundle: &RetrievalBundle) -> Vec<String> {
    bundle
        .rows
        .iter()
        .map(|(item, _)| item.symbol.clone())
        .collect()
}

fn truncated_base(fixture: &Fixture, keep: &[&str]) -> RetrievalBundle {
    let mut base = fixture.bundle.fresh_clone();
    base.rows
        .retain(|(item, _)| keep.contains(&item.symbol.as_str()));
    base.investigation.omitted_candidates.clear();
    base
}

#[test]
fn healthy_snapshot_stops_without_changing_the_ledger_or_pinning() {
    let fixture = fixture();
    let base = truncated_base(&fixture, &["alpha_engine", "alpha_step"]);
    let before = symbols(&base);
    let outcome = run_coordinator(
        &fixture,
        base,
        &StubEvaluator {
            substantiated: true,
        },
        config(2_500),
        future_deadline(),
        StreamAbort::new(),
    );
    assert!(!outcome.changed);
    assert!(outcome.pins.is_none());
    assert_eq!(symbols(&outcome.bundle), before);
    let report = outcome
        .bundle
        .investigation
        .loop_report
        .as_ref()
        .expect("trace report");
    assert_eq!(report.reason, "substantiated");
    assert_eq!(report.rounds_used, 1);
    assert!(report.rounds.is_empty());
}

#[test]
fn unhappy_snapshot_expands_callees_admits_and_pins_the_base_row() {
    let fixture = fixture();
    let base = truncated_base(&fixture, &["alpha_engine"]);
    let outcome = run_coordinator(
        &fixture,
        base,
        &StubEvaluator {
            substantiated: false,
        },
        config(2_500),
        future_deadline(),
        StreamAbort::new(),
    );
    assert!(outcome.changed, "callee lane admitted a row");
    assert!(
        symbols(&outcome.bundle).contains(&"alpha_step".to_string()),
        "alpha_step admitted via the callee lane: {:?}",
        symbols(&outcome.bundle)
    );
    let pins = outcome.pins.as_ref().expect("pins computed after change");
    let engine_id = canonical_evidence_id(
        "alpha.rs",
        outcome
            .bundle
            .rows
            .iter()
            .find(|(item, _)| item.symbol == "alpha_engine")
            .expect("engine row")
            .0
            .symbol_id,
    );
    assert_eq!(
        pins.position_for(&engine_id),
        Some(0),
        "base top row pinned first"
    );
    let report = outcome
        .bundle
        .investigation
        .loop_report
        .as_ref()
        .expect("report");
    assert!(report.rows_added >= 1);
    assert_eq!(report.decision, "drill");
    let first_round_actions: Vec<String> = report
        .rounds
        .first()
        .map(|round| {
            round
                .actions
                .iter()
                .map(|a| a.as_str().to_string())
                .collect()
        })
        .unwrap_or_default();
    assert!(
        first_round_actions.contains(&"expand-callees".to_string()),
        "first lane is callee expansion: {first_round_actions:?}"
    );
    // Attempted lanes never repeat across rounds.
    let mut seen_bits = 0u8;
    for round in &report.rounds {
        for action in &round.actions {
            assert_eq!(seen_bits & action.bit(), 0, "lane repeated: {action:?}");
            seen_bits |= action.bit();
        }
    }
    // Citation lockstep on every ledger row.
    for (item, citation) in &outcome.bundle.rows {
        assert_eq!(citation.file, item.file);
        assert_eq!(citation.symbol, item.symbol);
        assert_eq!(citation.symbol_id, item.symbol_id);
    }
}

#[test]
fn tight_round_budget_precharges_and_rejects_with_accounting() {
    let fixture = fixture();
    let base = truncated_base(&fixture, &["alpha_engine"]);
    let outcome = run_coordinator(
        &fixture,
        base,
        &StubEvaluator {
            substantiated: false,
        },
        config(50),
        future_deadline(),
        StreamAbort::new(),
    );
    assert!(
        !symbols(&outcome.bundle).contains(&"alpha_step".to_string()),
        "the over-budget callee row is never admitted: {:?}",
        symbols(&outcome.bundle)
    );
    let report = outcome
        .bundle
        .investigation
        .loop_report
        .as_ref()
        .expect("report");
    assert!(
        report.reject_counts.round_budget >= 1,
        "round-budget rejects counted: {:?}",
        report.reject_counts
    );
    assert!(
        outcome
            .bundle
            .investigation
            .omitted_candidates
            .iter()
            .any(|c| c.phase == "drilldown" && c.reason == "round-budget"),
        "over-budget candidates land in the omission ledger"
    );
    for round in &report.rounds {
        assert!(
            round.chars_inspected <= 50,
            "inspected chars bounded: {round:?}"
        );
        assert!(round.budget_skipped >= 1);
    }
}

#[test]
fn empty_pool_uses_strict_admission_for_followup_rows() {
    let fixture = fixture();
    let mut base = fixture.bundle.fresh_clone();
    base.rows.clear();
    base.docs.clear();
    base.investigation.omitted_candidates.clear();
    let outcome = run_coordinator(
        &fixture,
        base,
        &StubEvaluator {
            substantiated: false,
        },
        config(2_500),
        future_deadline(),
        StreamAbort::new(),
    );
    assert!(
        outcome.changed,
        "strict empty-pool lane admitted a grounded row"
    );
    let order_terms = codanna::explain::evidence::order_terms("how does alpha telemetry work");
    for (item, _) in &outcome.bundle.rows {
        assert!(
            codanna::explain::evidence::coverage_of(item, &order_terms) > 0,
            "only subject-grounded rows admitted from an empty pool: {}",
            item.symbol
        );
    }
    let report = outcome
        .bundle
        .investigation
        .loop_report
        .as_ref()
        .expect("report");
    assert!(report.rows_added >= 1);
}

#[test]
fn past_deadline_and_abort_stop_before_any_lane() {
    let fixture = fixture();

    let past = truncated_base(&fixture, &["alpha_engine"]);
    let outcome = run_coordinator(
        &fixture,
        past,
        &StubEvaluator {
            substantiated: false,
        },
        config(2_500),
        std::time::Instant::now() - std::time::Duration::from_secs(1),
        StreamAbort::new(),
    );
    assert!(!outcome.changed);
    let report = outcome
        .bundle
        .investigation
        .loop_report
        .as_ref()
        .expect("report");
    assert_eq!(report.reason, "deadline");
    assert!(
        outcome
            .bundle
            .gaps
            .iter()
            .any(|gap| gap.kind == "investigation-deadline"),
        "deadline is a named operational gap: {:?}",
        outcome.bundle.gaps
    );

    let aborted_base = truncated_base(&fixture, &["alpha_engine"]);
    let abort = StreamAbort::new();
    abort.cancel();
    let outcome = run_coordinator(
        &fixture,
        aborted_base,
        &StubEvaluator {
            substantiated: false,
        },
        config(2_500),
        future_deadline(),
        abort,
    );
    assert!(!outcome.changed);
    assert_eq!(
        outcome
            .bundle
            .investigation
            .loop_report
            .as_ref()
            .expect("report")
            .reason,
        "aborted"
    );
}

#[test]
fn wide_only_mode_never_plans_followup_lanes() {
    let fixture = fixture();
    let base = truncated_base(&fixture, &["alpha_engine"]);
    let before = symbols(&base);
    let mut cfg = config(2_500);
    cfg.wide_only = true;
    let outcome = run_coordinator(
        &fixture,
        base,
        &StubEvaluator {
            substantiated: false,
        },
        cfg,
        future_deadline(),
        StreamAbort::new(),
    );
    assert!(!outcome.changed);
    assert_eq!(symbols(&outcome.bundle), before);
    let report = outcome
        .bundle
        .investigation
        .loop_report
        .as_ref()
        .expect("report");
    assert_eq!(report.reason, "wide-survey-only");
    assert!(report.rounds.is_empty());
}

#[test]
fn implementations_lane_admits_trait_implementors() {
    let fixture = fixture();
    let worker_bundle = retrieve_candidates(
        &fixture.facade,
        &fixture.settings,
        Intent::Conceptual,
        "Worker trait",
        8,
    );
    let mut base = worker_bundle.fresh_clone();
    base.rows.retain(|(item, _)| item.symbol == "Worker");
    assert_eq!(
        base.rows.len(),
        1,
        "Worker trait row present in fixture pool"
    );
    base.investigation.omitted_candidates.clear();
    let outcome = run_coordinator(
        &fixture,
        base,
        &StubEvaluator {
            substantiated: false,
        },
        config(2_500),
        future_deadline(),
        StreamAbort::new(),
    );
    assert!(
        symbols(&outcome.bundle).contains(&"Alpha".to_string()),
        "Alpha admitted via the implementations lane: {:?}",
        symbols(&outcome.bundle)
    );
    let report = outcome
        .bundle
        .investigation
        .loop_report
        .as_ref()
        .expect("report");
    assert!(
        report.rounds.iter().any(|round| round
            .actions
            .iter()
            .any(|action| action.as_str() == "expand-implementations")),
        "implementations lane recorded: {:?}",
        report.rounds
    );
}

#[test]
fn docs_lane_admits_governed_sections_for_uncovered_terms() {
    let fixture = fixture();
    let base = truncated_base(&fixture, &["alpha_engine"]);
    let outcome = run_coordinator_query(
        &fixture,
        base,
        &StubEvaluator {
            substantiated: false,
        },
        config(2_500),
        future_deadline(),
        StreamAbort::new(),
        "alpha telemetry installation",
    );
    assert!(
        outcome
            .bundle
            .docs
            .iter()
            .any(|doc| doc.heading == "Installation"),
        "installation section admitted via the docs lane: {:?}",
        outcome
            .bundle
            .docs
            .iter()
            .map(|d| d.citation())
            .collect::<Vec<_>>()
    );
    let report = outcome
        .bundle
        .investigation
        .loop_report
        .as_ref()
        .expect("report");
    assert!(report.docs_added >= 1, "docs_added counted: {report:?}");
    assert!(
        report.rounds.iter().any(|round| round
            .actions
            .iter()
            .any(|action| action.as_str() == "read-docs-sections")),
        "docs lane recorded: {:?}",
        report.rounds
    );
}

#[test]
fn budget_stop_records_lanes_not_run_separately_from_executed_lanes() {
    let fixture = fixture();
    let base = truncated_base(&fixture, &["alpha_engine"]);
    let outcome = run_coordinator_query(
        &fixture,
        base,
        &StubEvaluator {
            substantiated: false,
        },
        config(50),
        future_deadline(),
        StreamAbort::new(),
        "alpha telemetry installation",
    );
    let report = outcome
        .bundle
        .investigation
        .loop_report
        .as_ref()
        .expect("report");
    let round = report.rounds.first().expect("follow-up round recorded");
    assert_eq!(
        round.actions,
        vec![LoopActionKind::ExpandCallees],
        "only the executed lane is reported as run: {round:?}"
    );
    assert_eq!(
        round.actions_not_run,
        vec![LoopActionKind::ReadDocsSections],
        "the lane skipped after budget exhaustion is named, never fabricated: {round:?}"
    );
}
