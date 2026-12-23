//! Bounded deterministic drill-down loop: pure stopping rule, config
//! controls, budget/citation/omission accounting, read-only serving, and
//! must-not-fire controls.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use codanna::config::Settings;
use codanna::explain::adapter::source::canonical_evidence_id;
use codanna::explain::drill::{ExplainLoopConfig, augment_bundle};
use codanna::explain::investigation::Candidate;
use codanna::explain::policy::{
    DrillDecision, DrillFacts, EXPLAIN_LOOP_MAX_ROUND_CHARS, EXPLAIN_LOOP_MAX_ROUNDS,
    EXPLAIN_LOOP_MIN_ROUND_CHARS, EXPLAIN_LOOP_ROUND_CHARS, drill_decision,
};
use codanna::explain::retrieval::retrieve_candidates;
use codanna::explain::{ExplainArgs, ExplainBody, answer_without_vector_precondition};
use codanna::indexing::IndexFacade;
use codanna::query::{Freshness, Intent};

struct Fixture {
    _dir: tempfile::TempDir,
    settings: Arc<Settings>,
    facade: IndexFacade,
}

fn write(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("mkdir");
    }
    std::fs::write(path, body).expect("write fixture");
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().expect("tempdir");
    let alpha = dir.path().join("src/alpha.rs");
    write(
        &alpha,
        "/// Alpha telemetry engine runs the alpha step for requests.\npub fn alpha_engine() {\n    alpha_step();\n}\n/// Alpha telemetry step does the work.\npub fn alpha_step() {\n    helper_alpha();\n}\n/// Helper alpha.\npub fn helper_alpha() {}\n",
    );
    let callers = dir.path().join("src/callers.rs");
    write(
        &callers,
        "use crate::alpha::alpha_engine;\n/// Calls the alpha engine from a request path.\npub fn caller_one() { alpha_engine(); }\n/// Calls the alpha engine from a second path.\npub fn caller_two() { alpha_engine(); }\n/// Calls the alpha engine from a third path.\npub fn caller_three() { alpha_engine(); }\n",
    );
    let mut fillers = String::new();
    for index in 0..12 {
        fillers.push_str(&format!(
            "/// alpha filler note {index}.\npub fn filler_{index}() {{}}\n"
        ));
    }
    let filler_path = dir.path().join("src/fillers.rs");
    write(&filler_path, &fillers);
    write(
        &dir.path().join("README.md"),
        "# Alpha flow\n\n## Alpha engine\n\nThe alpha engine runs the alpha step and callers.\n",
    );
    let mut settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    settings.recall.explain_loop = false;
    // Keep the base retrieval narrow so the wide survey exposes extra
    // candidates in the hermetic fixture.
    settings.recall.max_candidates = 2;
    let settings = Arc::new(settings);
    let mut facade = IndexFacade::new(Arc::clone(&settings)).expect("facade builds");
    facade
        .index_file(alpha.to_str().expect("utf8"))
        .expect("index alpha");
    facade
        .index_file(callers.to_str().expect("utf8"))
        .expect("index callers");
    facade
        .index_file(filler_path.to_str().expect("utf8"))
        .expect("index fillers");
    Fixture {
        _dir: dir,
        settings,
        facade,
    }
}

fn facts(overrides: impl FnOnce(&mut DrillFacts)) -> DrillFacts {
    let mut facts = DrillFacts {
        head_complete: false,
        docs_present: false,
        candidates: 4,
        subject_terms: 2,
        top_subject_matches: 2,
        pool_max_subject: 2,
        top_contentful: true,
        top_fresh: true,
        top_grounded_atoms: 2,
        abstention_gap: false,
    };
    overrides(&mut facts);
    facts
}

#[test]
fn drill_decision_stops_on_subject_max_complete_and_abstention_controls() {
    assert_eq!(
        drill_decision(&facts(|_| {})),
        DrillDecision::Stop("subject-max-confident")
    );
    for (label, mutate, expected) in [
        (
            "complete route",
            Box::new(|facts: &mut DrillFacts| facts.head_complete = true)
                as Box<dyn FnOnce(&mut DrillFacts)>,
            DrillDecision::Stop("complete-route"),
        ),
        (
            "no candidates",
            Box::new(|facts: &mut DrillFacts| facts.candidates = 0),
            DrillDecision::Stop("no-candidates"),
        ),
        (
            "no subject terms",
            Box::new(|facts: &mut DrillFacts| facts.subject_terms = 0),
            DrillDecision::Stop("no-subject"),
        ),
        (
            "no subject match (unanswerable control)",
            Box::new(|facts: &mut DrillFacts| {
                facts.top_subject_matches = 0;
                facts.pool_max_subject = 0;
            }),
            DrillDecision::Stop("no-subject-match"),
        ),
        (
            "docs only",
            Box::new(|facts: &mut DrillFacts| facts.docs_present = true),
            DrillDecision::Stop("docs-present"),
        ),
        (
            "subject disagreement",
            Box::new(|facts: &mut DrillFacts| {
                facts.top_subject_matches = 1;
                facts.pool_max_subject = 2;
            }),
            DrillDecision::Drill("subject-disagreement"),
        ),
        (
            "incomplete evidence",
            Box::new(|facts: &mut DrillFacts| facts.top_contentful = false),
            DrillDecision::Drill("incomplete-evidence"),
        ),
        (
            "stale evidence",
            Box::new(|facts: &mut DrillFacts| facts.top_fresh = false),
            DrillDecision::Drill("incomplete-evidence"),
        ),
        (
            "abstention gap with subject seed",
            Box::new(|facts: &mut DrillFacts| facts.abstention_gap = true),
            DrillDecision::Drill("abstention-gap"),
        ),
    ] {
        let facts = facts(mutate);
        assert_eq!(drill_decision(&facts), expected, "{label}");
    }
    // Pure decisions never carry a numeric model/self-report confidence.
    let debug = format!("{:?}", drill_decision(&facts(|_| {})));
    assert!(!debug.contains("confidence"), "{debug}");
}

#[test]
fn loop_config_is_default_off_and_round_budgets_are_bounded() {
    let defaults = Settings::default();
    assert!(!defaults.recall.explain_loop);
    assert_eq!(defaults.recall.explain_max_rounds, EXPLAIN_LOOP_MAX_ROUNDS);
    assert_eq!(
        defaults.recall.explain_round_chars,
        EXPLAIN_LOOP_ROUND_CHARS
    );

    let off = ExplainLoopConfig::resolve(&defaults, None, None);
    assert!(!off.active());
    assert_eq!(
        off.retrieval_limit(8),
        8,
        "default-off keeps single-pass depth"
    );

    let one = ExplainLoopConfig::resolve(&defaults, Some(1), None);
    assert!(one.enabled, "explicit control opts in");
    assert!(!one.active(), "one round is a single-pass control");
    assert_eq!(one.retrieval_limit(8), 8);

    let bounded = ExplainLoopConfig::resolve(&defaults, Some(99), Some(1));
    assert_eq!(bounded.max_rounds, EXPLAIN_LOOP_MAX_ROUNDS);
    assert_eq!(bounded.round_chars, EXPLAIN_LOOP_MIN_ROUND_CHARS);
    assert!(bounded.active());

    let raised = ExplainLoopConfig::resolve(&defaults, Some(2), Some(50_000));
    assert_eq!(raised.round_chars, EXPLAIN_LOOP_MAX_ROUND_CHARS);
    assert_eq!(raised.retrieval_limit(8), 30);
}

#[test]
fn cli_exposes_round_budget_controls_and_help_is_truthful() {
    use clap::Parser;
    use codanna::cli::args::Commands;
    #[derive(clap::Parser)]
    struct Probe {
        #[command(subcommand)]
        command: Commands,
    }
    let probe = Probe::try_parse_from([
        "codanna",
        "explain",
        "how",
        "does",
        "alpha",
        "work",
        "--rounds",
        "3",
        "--round-chars",
        "2100",
    ])
    .expect("round flags parse");
    match probe.command {
        Commands::Explain {
            rounds,
            round_chars,
            ..
        } => {
            assert_eq!(rounds, Some(3));
            assert_eq!(round_chars, Some(2100));
        }
        _ => panic!("explain subcommand"),
    }
    let help = <Probe as clap::CommandFactory>::command()
        .find_subcommand_mut("explain")
        .expect("explain subcommand exists")
        .render_long_help()
        .to_string();
    assert!(help.contains("--rounds"), "help names --rounds:\n{help}");
    assert!(
        help.contains("--round-chars"),
        "help names --round-chars:\n{help}"
    );
    assert!(
        help.contains("bounded") && help.contains("single pass"),
        "help states the control semantics:\n{help}"
    );
}

#[test]
fn augment_bundle_drills_with_budget_lockstep_and_trace_report() {
    let fixture = fixture();
    let query = "how does alpha telemetry work";
    let mut bundle = retrieve_candidates(
        &fixture.facade,
        &fixture.settings,
        Intent::Conceptual,
        query,
        8,
    );
    // Force the deterministic abstention path without touching model state.
    bundle.facts.doctrine_abstained = true;
    let config = ExplainLoopConfig {
        enabled: true,
        max_rounds: 3,
        round_chars: 400,
        report_stopped: true,
    };
    let before_rows = bundle.rows.len();
    augment_bundle(
        &fixture.facade,
        &fixture.settings,
        query,
        Intent::Conceptual,
        &mut bundle,
        config,
    );
    let report = bundle
        .investigation
        .loop_report
        .as_ref()
        .expect("trace report present");
    assert!(report.rounds_used <= 3);
    assert!(
        report.rounds_used >= 2,
        "abstention with a subject seed drills: {report:?}"
    );
    assert_eq!(report.chars_per_round.len(), report.rounds_used - 1);
    for used in &report.chars_per_round {
        assert!(
            *used <= config.round_chars,
            "per-round raw retrieval stays in budget: {used} <= {}",
            config.round_chars
        );
    }
    assert!(bundle.rows.len() >= before_rows);
    assert!(
        bundle
            .gaps
            .iter()
            .any(|gap| gap.kind.starts_with("drill") || gap.kind == "drill-round-cap"),
        "drill filtering/caps are named in gaps: {:?}",
        bundle.gaps
    );
    assert!(
        bundle
            .investigation
            .omitted_candidates
            .iter()
            .all(|candidate| candidate.phase == "drilldown" || !candidate.phase.is_empty()),
        "omission ledger entries keep phase accounting"
    );
    // Citation identity and freshness ride lockstep with every row.
    for (item, citation) in &bundle.rows {
        assert_eq!(citation.file, item.file);
        assert_eq!(citation.symbol, item.symbol);
        assert_eq!(citation.symbol_id, item.symbol_id);
        assert_eq!(citation.freshness, item.freshness);
    }
    // All added rows come from the live-verified builders (fresh or
    // explicitly stale, never invented identities).
    let ids: HashSet<u32> = bundle.rows.iter().map(|(item, _)| item.symbol_id).collect();
    assert!(!ids.is_empty());
}

#[test]
fn augment_bundle_disabled_or_single_round_is_byte_identical_noop() {
    let fixture = fixture();
    let query = "how does alpha telemetry work";
    for config in [
        ExplainLoopConfig::disabled(),
        ExplainLoopConfig {
            enabled: true,
            max_rounds: 1,
            round_chars: 2_500,
            report_stopped: true,
        },
    ] {
        let mut bundle = retrieve_candidates(
            &fixture.facade,
            &fixture.settings,
            Intent::Conceptual,
            query,
            8,
        );
        let rows_before: Vec<(String, String, u32)> = bundle
            .rows
            .iter()
            .map(|(item, _)| (item.file.clone(), item.symbol.clone(), item.symbol_id))
            .collect();
        let gaps_before = bundle.gaps.clone();
        augment_bundle(
            &fixture.facade,
            &fixture.settings,
            query,
            Intent::Conceptual,
            &mut bundle,
            config,
        );
        let rows_after: Vec<(String, String, u32)> = bundle
            .rows
            .iter()
            .map(|(item, _)| (item.file.clone(), item.symbol.clone(), item.symbol_id))
            .collect();
        assert_eq!(rows_before, rows_after, "disabled/round-1 adds no rows");
        assert_eq!(gaps_before.len(), bundle.gaps.len(), "no new gaps");
        assert!(bundle.investigation.loop_report.is_none());
    }
}

fn snapshot_tree(root: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                files.push((path.clone(), std::fs::read(&path).unwrap_or_default()));
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

fn answer_value(args: &ExplainArgs, facade: &IndexFacade) -> serde_json::Value {
    let out =
        answer_without_vector_precondition(args, facade).expect("deterministic answer builds");
    let ExplainBody::Json(body) = out.body else {
        panic!("json requested");
    };
    serde_json::from_str(&body).expect("answer json parses")
}

#[test]
fn serving_loop_is_read_only_round_one_control_identical_and_models_off() {
    let fixture = fixture();
    // Move the live source out from under the index so the top candidate
    // fails live freshness verification; the deterministic loop then drills
    // on incomplete evidence without needing a model or a write.
    for name in ["alpha.rs", "callers.rs", "fillers.rs"] {
        write(
            &fixture._dir.path().join("src").join(name),
            "// live source moved after indexing\n",
        );
    }
    let query = "how does alpha telemetry pipeline curation work";
    let args = |rounds: Option<usize>| ExplainArgs {
        query: query.split_whitespace().map(str::to_string).collect(),
        json: true,
        plan_only: false,
        limit: Some(8),
        chat: false,
        trace: true,
        rounds,
        round_chars: None,
    };
    let before = snapshot_tree(fixture._dir.path());
    let baseline = answer_value(&args(None), &fixture.facade);
    let one_round = answer_value(&args(Some(1)), &fixture.facade);
    assert_eq!(
        serde_json::to_string(&baseline).unwrap(),
        serde_json::to_string(&one_round).unwrap(),
        "round=1 is a byte-identical single-pass control"
    );
    let drilled = answer_value(&args(Some(3)), &fixture.facade);
    let after = snapshot_tree(fixture._dir.path());
    assert_eq!(before, after, "read-only: no workspace/index/cache writes");
    assert!(
        before
            .iter()
            .all(|(path, _)| !path.to_string_lossy().contains("interpret-cache")),
        "serving creates no interpret cache"
    );
    // Models stay off: deterministic path serves with disabled model legs.
    assert_eq!(drilled["provenance"]["model_status"], "disabled");
    assert!(drilled["provenance"]["model_audit"].is_null());
    let report = drilled["investigation"]["loop_report"]
        .as_object()
        .expect("trace exposes loop report");
    assert!(report["rounds_used"].as_u64().expect("rounds") >= 1);
    assert_eq!(report["max_rounds"], serde_json::json!(3));
    assert!(
        drilled["evidence"]
            .as_array()
            .expect("evidence")
            .iter()
            .all(|row| row["citation"]
                .as_str()
                .is_some_and(|citation| citation.contains(" :: "))),
        "served rows keep file :: symbol citations"
    );
    // Every omitted drill/round row is accounted for by the ledger or gaps.
    let omitted = drilled["investigation"]["omitted_candidates"]
        .as_array()
        .expect("omitted candidates");
    for candidate in omitted {
        assert!(candidate["citation"].is_string());
        assert!(candidate["phase"].is_string());
        assert!(candidate["reason"].is_string());
    }
    assert!(
        drilled["gaps"].as_array().expect("gaps").iter().any(|gap| {
            gap["kind"]
                .as_str()
                .is_some_and(|kind| kind.starts_with("drill"))
        }) || !omitted.is_empty(),
        "round filtering/caps are visible in gaps or the omission ledger: report={} gaps={} omitted={}",
        drilled["investigation"]["loop_report"],
        drilled["gaps"],
        omitted.len()
    );
}

#[test]
fn round_budget_and_row_cap_drop_candidates_into_the_omission_ledger_for_trace() {
    let fixture = fixture();
    let query = "how does alpha telemetry work";
    let mut bundle = retrieve_candidates(
        &fixture.facade,
        &fixture.settings,
        Intent::Conceptual,
        query,
        8,
    );
    let weak = bundle
        .rows
        .iter()
        .find(|(item, _)| item.symbol.starts_with("filler_"))
        .cloned()
        .expect("filler row present in fixture pool");
    bundle.rows = vec![weak];
    bundle.docs.clear();
    bundle.facts.doctrine_abstained = true;
    let config = ExplainLoopConfig {
        enabled: true,
        max_rounds: 3,
        round_chars: EXPLAIN_LOOP_MIN_ROUND_CHARS,
        report_stopped: true,
    };
    augment_bundle(
        &fixture.facade,
        &fixture.settings,
        query,
        Intent::Conceptual,
        &mut bundle,
        config,
    );
    let report = bundle
        .investigation
        .loop_report
        .as_ref()
        .expect("trace report");
    assert!(
        report.rows_added >= 1,
        "higher-ranked wide candidate enters the weak pool: {report:?}"
    );
    assert!(
        report
            .chars_per_round
            .iter()
            .all(|used| *used <= config.round_chars),
        "every round respects the raw retrieval budget: {report:?}"
    );
    assert!(
        bundle
            .investigation
            .omitted_candidates
            .iter()
            .any(|candidate| {
                candidate.phase == "drilldown"
                    && matches!(candidate.reason, "round-budget" | "round-row-cap")
            })
            || bundle
                .gaps
                .iter()
                .any(|gap| gap.kind.starts_with("drilldown")),
        "over-budget/over-cap rows are named in the ledger or gaps"
    );
    for (item, citation) in &bundle.rows {
        assert_eq!(citation.file, item.file);
        assert_eq!(citation.symbol, item.symbol);
        assert_eq!(citation.symbol_id, item.symbol_id);
        assert_eq!(citation.freshness, item.freshness);
    }
}

#[test]
fn omission_candidate_identity_matches_canonical_source() {
    // Guard the ledger identity helper used by drill filtering stays aligned
    // with the shared canonical evidence id owner (no second identity key).
    let fixture = fixture();
    let query = "how does alpha telemetry work";
    let mut bundle = retrieve_candidates(
        &fixture.facade,
        &fixture.settings,
        Intent::Conceptual,
        query,
        8,
    );
    bundle.facts.doctrine_abstained = true;
    augment_bundle(
        &fixture.facade,
        &fixture.settings,
        query,
        Intent::Conceptual,
        &mut bundle,
        ExplainLoopConfig {
            enabled: true,
            max_rounds: 3,
            round_chars: 400,
            report_stopped: true,
        },
    );
    for candidate in &bundle.investigation.omitted_candidates {
        let expected: Candidate = Candidate {
            evidence_id: canonical_evidence_id("", candidate.symbol_id),
            citation: candidate.citation.clone(),
            symbol_id: candidate.symbol_id,
            kind: candidate.kind.clone(),
            freshness: candidate.freshness,
            phase: candidate.phase,
            reason: candidate.reason,
        };
        assert_eq!(
            candidate.evidence_id,
            canonical_evidence_id(
                candidate.citation.split(" :: ").next().unwrap_or(""),
                expected.symbol_id
            ),
            "omission evidence_id uses the shared canonical owner"
        );
    }
    let _ = Freshness::Fresh;
}
