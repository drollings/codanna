//! Agent-natural benchmark battery: newcomer questions through explain
//! vs the deterministic searches.
//!
//! Live + read-only (never indexes, never writes, never dials chat:
//! `allow_model=false`); stays `#[ignore]`d per the live-test convention.
//! Corpus: `tests/fixtures/agent_corpus.json` (30 cases, verified
//! expectations; intent pins record actual classifier behavior).
//!
//! What it checks: routing pins hold, evidence/citations stay aligned,
//! and each arm's hit-rate is reported side by side (explain evidence
//! vs search/symbol/callers/implementations/semantic). Hit-rate bars
//! are green guardrails calibrated to the measured baseline — they fail
//! on regression, never on unearned quality.

use codanna::cli::commands::explain::evidence::collect;
use codanna::config::Settings;
use codanna::query::{Intent, classify};
use std::collections::HashSet;

#[derive(Debug, serde::Deserialize)]
struct DeterministicArm {
    tool: String,
    #[serde(default)]
    query: String,
    #[serde(default)]
    name: String,
    #[serde(default = "default_top")]
    top: usize,
    /// Arm-specific expectation override; defaults to the case any_of.
    #[serde(default)]
    want: Vec<String>,
}

fn default_top() -> usize {
    8
}

#[derive(Debug, serde::Deserialize)]
struct Expect {
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    card: bool,
    #[serde(default = "default_min_items")]
    min_items: usize,
    #[serde(default)]
    any_of: Vec<String>,
    #[serde(default = "default_top_n")]
    top_n: usize,
}

fn default_min_items() -> usize {
    1
}

fn default_top_n() -> usize {
    32
}

#[derive(Debug, serde::Deserialize)]
struct Case {
    id: String,
    question: String,
    #[serde(default)]
    paraphrases: Vec<String>,
    class: String,
    expected_intent: String,
    #[serde(default)]
    deterministic: Vec<DeterministicArm>,
    #[serde(default)]
    expect: Option<Expect>,
    #[serde(default)]
    aspirational_any_of: Vec<String>,
    #[serde(default)]
    #[allow(dead_code)]
    note: String,
}

#[derive(Debug, serde::Deserialize)]
struct Corpus {
    version: u32,
    #[allow(dead_code)]
    notes: String,
    cases: Vec<Case>,
}

fn intent_label(intent: Intent) -> &'static str {
    match intent {
        Intent::Exact => "exact",
        Intent::Definition => "definition",
        Intent::CallerSeeking => "caller_seeking",
        Intent::Conceptual => "conceptual",
        Intent::Orientation => "orientation",
        Intent::Unknown => "unknown",
    }
}

fn live_settings() -> Settings {
    match Settings::load() {
        Ok(settings) => {
            eprintln!("battery: loaded repo settings.toml");
            settings
        }
        Err(e) => {
            eprintln!("battery: repo settings unreadable ({e}); using defaults");
            let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            Settings {
                index_path: root.join(".codanna/index"),
                workspace_root: Some(root),
                ..Default::default()
            }
        }
    }
}

fn live_facade(
    settings: &Settings,
) -> codanna::indexing::facade::IndexFacade {
    let mut indexer =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings.clone()))
            .expect("live facade builds on the checked-in index");
    // Mirror storage/persistence.rs for opening an existing index: load
    // persisted vectors (ONNX local model, AllMiniLML6V2 per the index
    // stamp) rather than enable_semantic_search(), which builds an empty
    // instance meant for fresh indexing. Failure degrades to
    // lexical-only; semantic arms report unavailable instead of failing.
    let semantic_path = {
        let base = &settings.index_path;
        let abs = if base.is_absolute() {
            base.clone()
        } else {
            settings
                .workspace_root
                .as_ref()
                .map(|root| root.join(base))
                .unwrap_or_else(|| base.clone())
        };
        abs.join("semantic")
    };
    match indexer.load_semantic_search(&semantic_path) {
        Ok(true) => eprintln!("battery: semantic vectors loaded"),
        Ok(false) => eprintln!(
            "battery: no semantic data at {}; arms will report unavailable",
            semantic_path.display()
        ),
        Err(e) => eprintln!(
            "battery: semantic load failed ({e}); arms will report unavailable"
        ),
    }
    indexer
}

/// Effective expectation list for an arm: per-arm override wins,
// otherwise the case-level list. Empty means report-only.
fn arm_want(case: &Case, arm: &DeterministicArm) -> Vec<String> {
    if arm.want.is_empty() {
        case.expect
            .as_ref()
            .map(|e| e.any_of.clone())
            .unwrap_or_default()
    } else {
        arm.want.clone()
    }
}
fn mentions(haystack: &str, needle: &str) -> bool {
    haystack
        .to_lowercase()
        .contains(needle.to_lowercase().as_str())
}

#[test]
#[ignore = "live battery: needs the checked-in .codanna/index, read-only; run explicitly to compare explain vs deterministic arms"]
fn agent_corpus_reports_explain_vs_deterministic() {
    let body = std::fs::read_to_string("tests/fixtures/agent_corpus.json")
        .expect("agent corpus reads");
    let corpus: Corpus =
        serde_json::from_str(&body).expect("agent corpus parses");
    assert_eq!(corpus.version, 1, "corpus version pinned");
    assert!(!corpus.cases.is_empty(), "corpus is never empty");
    let mut ids = HashSet::new();
    for case in &corpus.cases {
        assert!(ids.insert(case.id.clone()), "duplicate id: {}", case.id);
        assert!(!case.question.trim().is_empty(), "empty question: {}", case.id);
    }

    let settings = live_settings();
    let indexer = live_facade(&settings);

    // Per-arm hit tallies for the summary (presence in served set).
    let mut explain_hits = 0usize;
    let mut explain_scored = 0usize;
    let mut explain_misses: Vec<&str> = Vec::new();
    let mut det_hits = 0usize;
    let mut det_scored = 0usize;
    let mut det_misses: Vec<String> = Vec::new();
    let mut rows: Vec<String> = Vec::new();

    for case in &corpus.cases {
        // Routing pin: the closed table must keep answering the same way.
        let verdict = classify(&case.question);
        assert_eq!(
            intent_label(verdict.intent),
            case.expected_intent,
            "intent drift: {} ({})",
            case.id,
            case.question
        );

        // Explain arm: deterministic evidence path, no chat dials.
        let evidence = collect(
            &indexer,
            &settings,
            verdict.intent,
            &case.question,
            32,
            false,
        );
        // Structural invariants hold on every arm, every run.
        assert_eq!(
            evidence.items.len(),
            evidence.citations.len(),
            "citations track rows: {}",
            case.id
        );
        let served: Vec<String> = evidence
            .items
            .iter()
            .map(|item| format!("{}@{}", item.symbol, item.file))
            .collect();

        let mut explain_hit = true;
        if let Some(expect) = &case.expect {
            assert!(
                evidence.items.len() >= expect.min_items,
                "thin pool: {} served {}",
                case.id,
                evidence.items.len()
            );
            if let Some(scope) = &expect.scope {
                assert_eq!(&evidence.scope, scope, "scope: {}", case.id);
            }
            if expect.card {
                assert!(
                    evidence.card_text.is_some(),
                    "orientation serves the card: {}",
                    case.id
                );
            }
            if !expect.any_of.is_empty() {
                let top: Vec<&String> =
                    served.iter().take(expect.top_n).collect();
                explain_hit = expect
                    .any_of
                    .iter()
                    .any(|want| top.iter().any(|got| mentions(got, want)));
                explain_scored += 1;
                if explain_hit {
                    explain_hits += 1;
                } else {
                    explain_misses.push(case.id.as_str());
                }
            }
        }
        let aspirational = if case.aspirational_any_of.is_empty() {
            String::new()
        } else {
            let hit = case
                .aspirational_any_of
                .iter()
                .any(|want| served.iter().any(|got| mentions(got, want)));
            format!(" aspir={}", if hit { "HIT" } else { "miss" })
        };

        // Deterministic arms, same index, in-process.
        let mut det_marks: Vec<String> = Vec::new();
        for arm in &case.deterministic {
            let (hit, scored, detail) = match arm.tool.as_str() {
                "search" => {
                    let query = if arm.query.is_empty() {
                        case.question.clone()
                    } else {
                        arm.query.clone()
                    };
                    match indexer.search(&query, arm.top, None, None, None) {
                        Ok(hits) => {
                            let texts: Vec<String> = hits
                                .iter()
                                .map(|h| format!("{}@{}", h.name, h.file_path))
                                .collect();
                            let want = arm_want(case, arm);
                            // No expectations: report rows, don't score.
                            let hit = if want.is_empty() {
                                true
                            } else {
                                want.iter().any(|w| {
                                    texts.iter().any(|got| mentions(got, w))
                                })
                            };
                            let scored = !want.is_empty();
                            (hit, scored, format!("search:{}row", texts.len()))
                        }
                        Err(e) => (false, true, format!("search:ERR {e}")),
                    }
                }
                "symbol" => {
                    let found =
                        indexer.find_symbols_by_name(&arm.name, None);
                    let want = arm_want(case, arm);
                    let hit = if want.is_empty() {
                        !found.is_empty()
                    } else {
                        found.iter().any(|s| {
                            want.iter().any(|w| {
                                mentions(
                                    &format!("{}@{}", s.name, s.file_path),
                                    w,
                                )
                            })
                        })
                    };
                    // Resolution succeeding is always meaningful.
                    (hit, true, format!("symbol:{}row", found.len()))
                }
                "callers" => {
                    let found =
                        indexer.find_symbols_by_name(&arm.name, None);
                    let mut names: Vec<String> = Vec::new();
                    for symbol in &found {
                        for (caller, _) in
                            indexer.get_calling_functions_with_metadata(symbol.id)
                        {
                            names.push(format!(
                                "{}@{}",
                                caller.name, caller.file_path
                            ));
                        }
                    }
                    let want = arm_want(case, arm);
                    let hit = if want.is_empty() {
                        true
                    } else {
                        want.iter().any(|w| {
                            names.iter().any(|got| mentions(got, w))
                        })
                    };
                    let scored = !want.is_empty();
                    (hit, scored, format!("callers:{}row", names.len()))
                }
                "implementations" => {
                    let found =
                        indexer.find_symbols_by_name(&arm.name, None);
                    let mut names: Vec<String> = Vec::new();
                    for symbol in &found {
                        for imp in indexer.get_implementations(symbol.id) {
                            names.push(format!(
                                "{}@{}",
                                imp.name, imp.file_path
                            ));
                        }
                    }
                    let want = arm_want(case, arm);
                    let hit = if want.is_empty() {
                        !names.is_empty()
                    } else {
                        want.iter().any(|w| {
                            names.iter().any(|got| mentions(got, w))
                        })
                    };
                    let scored = !want.is_empty();
                    (hit, scored, format!("impl:{}row", names.len()))
                }
                "semantic" => {
                    let query = if arm.query.is_empty() {
                        case.question.clone()
                    } else {
                        arm.query.clone()
                    };
                    match indexer.semantic_search_docs(&query, arm.top) {
                        Ok(hits) => {
                            let texts: Vec<String> = hits
                                .iter()
                                .map(|(s, _)| {
                                    format!("{}@{}", s.name, s.file_path)
                                })
                                .collect();
                            let want = arm_want(case, arm);
                            let hit = if want.is_empty() {
                                true
                            } else {
                                want.iter().any(|w| {
                                    texts.iter().any(|got| mentions(got, w))
                                })
                            };
                            let scored = !want.is_empty();
                            (hit, scored, format!("semantic:{}row", texts.len()))
                        }
                        Err(e) => (false, false, format!("semantic:unavailable:{e}")),
                    }
                }
                other => (false, true, format!("unknown-tool:{other}")),
            };
            if scored {
                det_scored += 1;
                if hit {
                    det_hits += 1;
                } else {
                    det_misses.push(format!("{}:{}", case.id, arm.tool));
                }
            }
            det_marks.push(format!(
                "{}:{}:{}",
                arm.tool,
                if hit { "HIT" } else { "miss" },
                detail
            ));
        }

        // Paraphrase stability: same routing + top-1 file, report only.
        let mut para_marks: Vec<String> = Vec::new();
        for para in &case.paraphrases {
            let verdict = classify(para);
            let evidence = collect(&indexer, &settings, verdict.intent, para, 8, false);
            let top = evidence.items.first().map(|item| {
                format!("{}@{}", item.symbol, item.file)
            });
            para_marks.push(format!(
                "{}:{}",
                intent_label(verdict.intent),
                top.as_deref().unwrap_or("NONE")
            ));
        }

        rows.push(format!(
            "| {} | {} | {} | explain:{} n={}{} | {} | {} |",
            case.id,
            case.class,
            case.expected_intent,
            if explain_hit { "HIT " } else { "miss" },
            evidence.items.len(),
            aspirational,
            det_marks.join(" "),
            if para_marks.is_empty() {
                "-".to_string()
            } else {
                para_marks.join(" // ")
            }
        ));
    }

    eprintln!("\n| id | class | intent | explain | deterministic | paraphrases |");
    eprintln!("|---|---|---|---|---|---|");
    for row in &rows {
        eprintln!("{row}");
    }
    eprintln!(
        "\nexplain {}/{} deterministic {}/{} (presence in served/top-N; judge labels not asserted)",
        explain_hits, explain_scored, det_hits, det_scored
    );
    if !explain_misses.is_empty() {
        eprintln!("explain misses: {}", explain_misses.join(", "));
    }
    if !det_misses.is_empty() {
        eprintln!("deterministic misses: {}", det_misses.join(", "));
    }

    // Green guardrails calibrated to the measured baseline (2026-11-29):
    // explain 21/21 scored, deterministic 24/32 scored. They fail on
    // regression, never on unearned quality.
    assert!(
        explain_hits * 21 >= 20 * explain_scored.max(1),
        "explain recall regressed: {}/{}",
        explain_hits,
        explain_scored
    );
    assert!(
        det_hits * 32 >= 22 * det_scored.max(1),
        "deterministic recall regressed: {}/{}",
        det_hits,
        det_scored
    );
}
