//! Bounded deterministic investigation loop: config controls, coordinator
//! serving, budget/citation/omission accounting, and read-only parity.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use codanna::config::Settings;
use codanna::explain::adapter::source::canonical_evidence_id;
use codanna::explain::drill::ExplainLoopConfig;
use codanna::explain::policy::{
    EXPLAIN_LOOP_MAX_ROUND_CHARS, EXPLAIN_LOOP_MAX_ROUNDS, EXPLAIN_LOOP_MIN_ROUND_CHARS,
    EXPLAIN_LOOP_ROUND_CHARS,
};
use codanna::explain::{ExplainArgs, ExplainBody, answer_without_vector_precondition};
use codanna::indexing::IndexFacade;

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

#[test]
fn loop_config_is_default_off_and_round_budgets_are_bounded() {
    let defaults = Settings::default();
    assert!(!defaults.recall.explain_loop);
    assert!(!defaults.recall.explain_loop_wide_only);
    assert_eq!(defaults.recall.explain_max_rounds, EXPLAIN_LOOP_MAX_ROUNDS);
    assert_eq!(
        defaults.recall.explain_round_chars,
        EXPLAIN_LOOP_ROUND_CHARS
    );

    let off = ExplainLoopConfig::resolve(&defaults, None, None);
    assert!(!off.active());
    assert!(!off.wide_only_active());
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

    // Wide-only calibration arm: wide acquisition without follow-up lanes.
    let mut wide_settings = Settings::default();
    wide_settings.recall.explain_loop_wide_only = true;
    let wide_only = ExplainLoopConfig::resolve(&wide_settings, None, None);
    assert!(wide_only.wide_only);
    assert!(wide_only.wide_only_active());
    assert!(!wide_only.active(), "wide-only never plans follow-up lanes");
    assert_eq!(wide_only.retrieval_limit(8), 30);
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

fn explain_args(
    query: &str,
    rounds: Option<usize>,
    round_chars: Option<usize>,
    limit: usize,
) -> ExplainArgs {
    ExplainArgs {
        query: query.split_whitespace().map(str::to_string).collect(),
        json: true,
        plan_only: false,
        limit: Some(limit),
        chat: false,
        trace: true,
        rounds,
        round_chars,
    }
}

#[test]
fn serving_loop_is_read_only_round_one_control_identical_and_models_off() {
    let fixture = fixture();
    // Move the live source out from under the index so the top candidate
    // fails live freshness verification; the deterministic loop then
    // plans lanes on incomplete evidence without needing a model/write.
    for name in ["alpha.rs", "callers.rs", "fillers.rs"] {
        write(
            &fixture._dir.path().join("src").join(name),
            "// live source moved after indexing\n",
        );
    }
    let query = "how does alpha telemetry pipeline curation work";
    let before = snapshot_tree(fixture._dir.path());
    let baseline = answer_value(&explain_args(query, None, None, 8), &fixture.facade);
    let one_round = answer_value(&explain_args(query, Some(1), None, 8), &fixture.facade);
    assert_eq!(
        serde_json::to_string(&baseline).unwrap(),
        serde_json::to_string(&one_round).unwrap(),
        "round=1 is a byte-identical single-pass control"
    );
    let drilled = answer_value(&explain_args(query, Some(3), None, 8), &fixture.facade);
    let after = snapshot_tree(fixture._dir.path());
    assert_eq!(before, after, "read-only: no workspace/index/cache writes");
    assert!(
        before
            .iter()
            .all(|(path, _)| !path.to_string_lossy().contains("interpret-cache")),
        "serving creates no interpret cache"
    );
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
    let gaps = drilled["gaps"].as_array().expect("gaps");
    for gap in gaps {
        let kind = gap["kind"].as_str().expect("gap kind");
        assert!(
            !matches!(kind, "drilldown-filtered" | "drilldown-docs-filtered"),
            "filter noise never reaches the answer surface: {kind}"
        );
    }
    // Every omitted candidate is accounted with identity, phase, reason.
    let omitted = drilled["investigation"]["omitted_candidates"]
        .as_array()
        .expect("omitted candidates");
    for candidate in omitted {
        assert!(candidate["citation"].is_string());
        assert!(candidate["phase"].is_string());
        assert!(candidate["reason"].is_string());
        let citation = candidate["citation"].as_str().expect("citation");
        let file = citation.split(" :: ").next().unwrap_or("");
        assert_eq!(
            candidate["evidence_id"].as_str().expect("evidence id"),
            canonical_evidence_id(
                file,
                candidate["symbol_id"].as_u64().expect("symbol id") as u32
            ),
            "omission evidence_id uses the shared canonical owner"
        );
    }
    // Limit invariant holds under the coordinator.
    assert!(
        drilled["evidence"].as_array().expect("evidence").len() <= 8,
        "served rows respect the limit"
    );
    let _ = &fixture.settings;
}

#[test]
fn round_budget_bounds_inspected_chars_and_reports_typed_rounds() {
    let fixture = fixture();
    let drilled = answer_value(
        &explain_args(
            "how does alpha telemetry work",
            Some(3),
            Some(EXPLAIN_LOOP_MIN_ROUND_CHARS),
            8,
        ),
        &fixture.facade,
    );
    let report = drilled["investigation"]["loop_report"]
        .as_object()
        .expect("trace loop report");
    assert!(report["rounds_used"].as_u64().expect("rounds") <= 3);
    for used in report["chars_per_round"].as_array().expect("chars") {
        assert!(
            used.as_u64().expect("chars") <= EXPLAIN_LOOP_MIN_ROUND_CHARS as u64,
            "per-round inspected chars stay in budget: {used}"
        );
    }
    if let Some(rounds) = report.get("rounds").and_then(|v| v.as_array()) {
        for round in rounds {
            assert!(round["actions"].is_array());
            assert!(round["chars_inspected"].is_number());
        }
    }
    assert!(drilled["evidence"].as_array().expect("evidence").len() <= 8);
    // Citation identity rides lockstep with every served row.
    let cited: HashSet<String> = drilled["evidence"]
        .as_array()
        .expect("evidence")
        .iter()
        .filter_map(|row| row["citation"].as_str().map(str::to_string))
        .collect();
    assert!(!cited.is_empty());
}

#[test]
fn gate_off_serving_has_no_loop_report_and_no_loop_gaps() {
    let fixture = fixture();
    let plain = answer_value(
        &explain_args("how does alpha telemetry work", None, None, 8),
        &fixture.facade,
    );
    assert!(
        plain["investigation"]["loop_report"].is_null(),
        "gate-off output carries no loop report: {}",
        plain["investigation"]["loop_report"]
    );
    let one = answer_value(
        &explain_args("how does alpha telemetry work", Some(1), None, 8),
        &fixture.facade,
    );
    assert!(
        one["investigation"]["loop_report"].is_null(),
        "single round carries no loop report"
    );
    assert_eq!(
        serde_json::to_string(&plain).unwrap(),
        serde_json::to_string(&one).unwrap(),
        "single round is the gate-off byte stream"
    );
}
