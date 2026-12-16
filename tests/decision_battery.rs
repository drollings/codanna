//! Agent-natural benchmark battery: newcomer questions through explain
//! vs the deterministic searches.
//!
//! Live + read-only (never indexes, never writes, never dials chat:
//! `allow_model=false`); stays `#[ignore]`d per the live-test convention.
//! Corpus: `tests/fixtures/agent_corpus.json` (60 cases: 30 newcomer +
//! 30 Rust-verifiable, 23 of them blind (15 pre-vectors + 5 semantic-win +
//! 3 probe-depth); verified expectations; intent pins record actual
//! classifier behavior).
//!
//! What it checks: routing pins hold, evidence/citations stay aligned,
//! and each arm's hit-rate is reported side by side (explain evidence
//! vs search/symbol/callers/implementations/semantic), plus blind-slice
//! hit-rates with paired bootstrap intervals (widths shown). Hit-rate
//! bars are green guardrails calibrated to the measured baseline — they
//! fail on regression, never on unearned quality.

use codanna::cli::commands::explain::evidence::EvidenceItem;
use codanna::cli::commands::explain::retrieval::retrieve_candidates;
use codanna::indexing::facade::IndexFacade;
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


/// Shared retrieval candidates for one question: the explain arm's
/// deterministic pool (rows in lockstep with citations, route scope,
/// and card material), without any model dials.
struct CandidateEvidence {
    items: Vec<EvidenceItem>,
    citations: usize,
    scope: String,
    card_text: Option<String>,
}

fn collect_candidates(
    indexer: &IndexFacade,
    settings: &Settings,
    intent: Intent,
    question: &str,
    limit: usize,
) -> CandidateEvidence {
    let bundle = retrieve_candidates(indexer, settings, intent, question, limit);
    CandidateEvidence {
        citations: bundle.rows.len(),
        items: bundle.rows.iter().map(|(item, _)| item.clone()).collect(),
        scope: bundle.facts.scope.clone(),
        card_text: bundle.card_text.clone().or_else(|| bundle.facts.card_text.clone()),
    }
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
    /// Blind slice: never tuned against; reported with bootstrap widths.
    #[serde(default)]
    blind: bool,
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

fn live_facade(settings: &Settings) -> codanna::indexing::facade::IndexFacade {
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
        Err(e) => eprintln!("battery: semantic load failed ({e}); arms will report unavailable"),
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

/// Per-leg marginals over one question (M11): lexical-only,
/// semantic-only, and the fused serving pool, all scored against the
/// same case-level want at the same depth. Returns
/// `(lexical, semantic)` where `None` means unscored (no want, error,
/// or unavailable backend — reported, never failed). Fused reuses the
/// explain arm's own verdict; the oracle and adaptive marks derive
/// from these three in the loop below. No second matching helper:
/// presence still means `mentions`, same as every other arm.
fn mark_str(mark: Option<bool>) -> String {
    match mark {
        Some(true) => "HIT".to_string(),
        Some(false) => "miss".to_string(),
        None => "-".to_string(),
    }
}

fn leg_marks(
    indexer: &codanna::indexing::facade::IndexFacade,
    question: &str,
    want: &[String],
    top_n: usize,
) -> (Option<bool>, Option<bool>) {
    if want.is_empty() {
        return (None, None);
    }
    let lexical = match indexer.search(question, top_n, None, None, None) {
        Ok(hits) => {
            let texts: Vec<String> = hits
                .iter()
                .map(|h| format!("{}@{}", h.name, h.file_path))
                .collect();
            Some(
                want.iter()
                    .any(|w| texts.iter().take(top_n).any(|got| mentions(got, w))),
            )
        }
        Err(_) => None,
    };
    let semantic = match indexer.semantic_search_docs(question, top_n) {
        Ok(hits) => {
            let texts: Vec<String> = hits
                .iter()
                .map(|(s, _)| format!("{}@{}", s.name, s.file_path))
                .collect();
            Some(
                want.iter()
                    .any(|w| texts.iter().take(top_n).any(|got| mentions(got, w))),
            )
        }
        // Unavailable backends report, never fail.
        Err(_) => None,
    };
    (lexical, semantic)
}

#[test]
#[ignore = "live battery: needs the checked-in .codanna/index, read-only; run explicitly to compare explain vs deterministic arms"]
fn agent_corpus_reports_explain_vs_deterministic() {
    let body =
        std::fs::read_to_string("tests/fixtures/agent_corpus.json").expect("agent corpus reads");
    let corpus: Corpus = serde_json::from_str(&body).expect("agent corpus parses");
    assert_eq!(corpus.version, 1, "corpus version pinned");
    assert!(!corpus.cases.is_empty(), "corpus is never empty");
    let mut ids = HashSet::new();
    for case in &corpus.cases {
        assert!(ids.insert(case.id.clone()), "duplicate id: {}", case.id);
        assert!(
            !case.question.trim().is_empty(),
            "empty question: {}",
            case.id
        );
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
    // Per-leg marginals (M11): lexical-only / semantic-only / fused,
    // oracle headroom (best leg per query), and the adaptive-trigger
    // competitor. Report-only; guardrails stay on the original arms.
    let mut lex_hits = 0usize;
    let mut lex_scored = 0usize;
    let mut sem_hits = 0usize;
    let mut sem_scored = 0usize;
    let mut sem_unavailable = 0usize;
    let mut oracle_hits = 0usize;
    let mut oracle_scored = 0usize;
    let mut adapt_hits = 0usize;
    let mut adapt_scored = 0usize;
    let mut adapt_fires = 0usize;
    // Blind-slice units for the paired bootstrap: one explain unit per
    // scored blind case, one det unit per scored blind arm, resampled by
    // case so both arms see the same draw (paired by construction).
    let mut blind_explain: Vec<Vec<bool>> = Vec::new();
    let mut blind_det: Vec<Vec<bool>> = Vec::new();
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
        // Arm determinism self-check on the first case: same question
        // twice through the leg helper yields the same marks.
        let first_case = case.id == corpus.cases[0].id;

        // Explain arm: deterministic evidence path, no chat dials.
        let evidence = collect_candidates(
            &indexer,
            &settings,
            verdict.intent,
            &case.question,
            32,
        );
        // Structural invariants hold on every arm, every run.
        assert_eq!(
            evidence.items.len(),
            evidence.citations,
            "citations track rows: {}",
            case.id
        );
        let served: Vec<String> = evidence
            .items
            .iter()
            .map(|item| format!("{}@{}", item.symbol, item.file))
            .collect();

        let mut explain_hit = true;
        let mut explain_scored_case = false;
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
                let top: Vec<&String> = served.iter().take(expect.top_n).collect();
                explain_hit = expect
                    .any_of
                    .iter()
                    .any(|want| top.iter().any(|got| mentions(got, want)));
                explain_scored += 1;
                explain_scored_case = true;
                if explain_hit {
                    explain_hits += 1;
                } else {
                    explain_misses.push(case.id.as_str());
                }
            }
        }
        // Per-leg marginals over the same question, want, and depth.
        let leg_want: Vec<String> = case
            .expect
            .as_ref()
            .map(|e| e.any_of.clone())
            .unwrap_or_default();
        let leg_top_n: usize = case.expect.as_ref().map(|e| e.top_n).unwrap_or(32);
        let (lex_mark, sem_mark) = leg_marks(&indexer, &case.question, &leg_want, leg_top_n);
        if first_case {
            let rerun = leg_marks(&indexer, &case.question, &leg_want, leg_top_n);
            assert_eq!(
                (lex_mark, sem_mark),
                rerun,
                "leg marks deterministic: {}",
                case.id
            );
        }
        let fused_mark = if leg_want.is_empty() {
            None
        } else {
            Some(explain_hit)
        };
        if let Some(hit) = lex_mark {
            lex_scored += 1;
            lex_hits += usize::from(hit);
        }
        let sem_available_here = sem_mark.is_some();
        if let Some(hit) = sem_mark {
            sem_scored += 1;
            sem_hits += usize::from(hit);
        } else if !leg_want.is_empty() {
            sem_unavailable += 1;
        }
        // Oracle headroom: the best any single leg could have served.
        let oracle_unit = [lex_mark, sem_mark, fused_mark]
            .into_iter()
            .flatten()
            .fold(None, |best: Option<bool>, hit| {
                Some(best.unwrap_or(false) || hit)
            });
        if let Some(hit) = oracle_unit {
            oracle_scored += 1;
            oracle_hits += usize::from(hit);
        }
        // Adaptive trigger competitor: lexical first, vector leg only on
        // low lexical quality (scored miss) or conceptual intent. On an
        // unavailable backend it degrades to lexical and says so.
        let low_lexical = matches!(lex_mark, Some(false));
        let conceptual = matches!(verdict.intent, Intent::Conceptual | Intent::Unknown);
        let adapt_mark = if (low_lexical || conceptual) && !leg_want.is_empty() {
            adapt_fires += 1;
            if sem_available_here {
                sem_mark
            } else {
                lex_mark
            }
        } else {
            lex_mark
        };
        if let Some(hit) = adapt_mark {
            adapt_scored += 1;
            adapt_hits += usize::from(hit);
        }
        let leg_marks_str = format!(
            "L:{} S:{} F:{} o:{} a:{}",
            mark_str(lex_mark),
            if leg_want.is_empty() {
                "-".to_string()
            } else if sem_available_here {
                mark_str(sem_mark)
            } else {
                "unavail".to_string()
            },
            mark_str(fused_mark),
            mark_str(oracle_unit),
            mark_str(adapt_mark),
        );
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
        let mut case_det_units: Vec<bool> = Vec::new();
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
                                want.iter()
                                    .any(|w| texts.iter().any(|got| mentions(got, w)))
                            };
                            let scored = !want.is_empty();
                            (hit, scored, format!("search:{}row", texts.len()))
                        }
                        Err(e) => (false, true, format!("search:ERR {e}")),
                    }
                }
                "symbol" => {
                    let found = indexer.find_symbols_by_name(&arm.name, None);
                    let want = arm_want(case, arm);
                    let hit = if want.is_empty() {
                        !found.is_empty()
                    } else {
                        found.iter().any(|s| {
                            want.iter()
                                .any(|w| mentions(&format!("{}@{}", s.name, s.file_path), w))
                        })
                    };
                    // Resolution succeeding is always meaningful.
                    (hit, true, format!("symbol:{}row", found.len()))
                }
                "callers" => {
                    let found = indexer.find_symbols_by_name(&arm.name, None);
                    let mut names: Vec<String> = Vec::new();
                    for symbol in &found {
                        for (caller, _) in indexer.get_calling_functions_with_metadata(symbol.id) {
                            names.push(format!("{}@{}", caller.name, caller.file_path));
                        }
                    }
                    let want = arm_want(case, arm);
                    let hit = if want.is_empty() {
                        true
                    } else {
                        want.iter()
                            .any(|w| names.iter().any(|got| mentions(got, w)))
                    };
                    let scored = !want.is_empty();
                    (hit, scored, format!("callers:{}row", names.len()))
                }
                "implementations" => {
                    let found = indexer.find_symbols_by_name(&arm.name, None);
                    let mut names: Vec<String> = Vec::new();
                    for symbol in &found {
                        for imp in indexer.get_implementations(symbol.id) {
                            names.push(format!("{}@{}", imp.name, imp.file_path));
                        }
                    }
                    let want = arm_want(case, arm);
                    let hit = if want.is_empty() {
                        !names.is_empty()
                    } else {
                        want.iter()
                            .any(|w| names.iter().any(|got| mentions(got, w)))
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
                                .map(|(s, _)| format!("{}@{}", s.name, s.file_path))
                                .collect();
                            let want = arm_want(case, arm);
                            let hit = if want.is_empty() {
                                true
                            } else {
                                want.iter()
                                    .any(|w| texts.iter().any(|got| mentions(got, w)))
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
                case_det_units.push(hit);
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
            let evidence = collect_candidates(&indexer, &settings, verdict.intent, para, 8);
            let top = evidence
                .items
                .first()
                .map(|item| format!("{}@{}", item.symbol, item.file));
            para_marks.push(format!(
                "{}:{}",
                intent_label(verdict.intent),
                top.as_deref().unwrap_or("NONE")
            ));
        }

        // Blind-slice units: resampled by case in the bootstrap below.
        if case.blind {
            blind_explain.push(if explain_scored_case {
                vec![explain_hit]
            } else {
                Vec::new()
            });
            blind_det.push(case_det_units);
        }

        rows.push(format!(
            "| {} | {} | {} | explain:{} n={}{} | {} | {} | {} |",
            case.id,
            case.class,
            case.expected_intent,
            if explain_hit { "HIT " } else { "miss" },
            evidence.items.len(),
            aspirational,
            det_marks.join(" "),
            leg_marks_str,
            if para_marks.is_empty() {
                "-".to_string()
            } else {
                para_marks.join(" // ")
            }
        ));
    }

    eprintln!(
        "\n| id | class | intent | explain | deterministic | legs (L/S/F/o/a) | paraphrases |"
    );
    eprintln!("|---|---|---|---|---|---|---|");
    for row in &rows {
        eprintln!("{row}");
    }
    eprintln!(
        "\nexplain {}/{} deterministic {}/{} (presence in served/top-N; judge labels not asserted)",
        explain_hits, explain_scored, det_hits, det_scored
    );
    eprintln!(
        "legs lexical-only {}/{} semantic-only {}/{} ({} unavailable) fused {}/{} oracle {}/{} adaptive {}/{} (trigger fired {})",
        lex_hits,
        lex_scored,
        sem_hits,
        sem_scored,
        sem_unavailable,
        explain_hits,
        explain_scored,
        oracle_hits,
        oracle_scored,
        adapt_hits,
        adapt_scored,
        adapt_fires,
    );
    if !explain_misses.is_empty() {
        eprintln!("explain misses: {}", explain_misses.join(", "));
    }
    if !det_misses.is_empty() {
        eprintln!("deterministic misses: {}", det_misses.join(", "));
    }

    // Blind slice: hit-rates plus paired bootstrap 95% intervals with
    // widths shown. Resampling is by case (each case's explain + det
    // units travel together) under a fixed seed, so the numbers are
    // deterministic run to run and never tuned against.
    let blind_cases = blind_explain.len();
    let blind_exp_hits: usize = blind_explain
        .iter()
        .flatten()
        .map(|h| usize::from(*h))
        .sum();
    let blind_exp_n: usize = blind_explain.iter().map(Vec::len).sum();
    let blind_det_hits: usize = blind_det.iter().flatten().map(|h| usize::from(*h)).sum();
    let blind_det_n: usize = blind_det.iter().map(Vec::len).sum();
    let (exp_lo, exp_hi, det_lo, det_hi) = blind_bootstrap(&blind_explain, &blind_det);
    eprintln!(
        "blind[{}]: explain {}/{} [{:.2},{:.2}] (width {:.2}); deterministic {}/{} [{:.2},{:.2}] (width {:.2})",
        blind_cases,
        blind_exp_hits,
        blind_exp_n,
        exp_lo,
        exp_hi,
        exp_hi - exp_lo,
        blind_det_hits,
        blind_det_n,
        det_lo,
        det_hi,
        det_hi - det_lo,
    );

    // Green guardrails calibrated to the measured baseline (2026-11-29):
    // explain 49/49 scored, deterministic 62/70 scored (misses are the 7
    // known lexical-vocabulary gaps plus the steer-fused semantic arm;
    // every added case scores HITs elsewhere). They fail on regression,
    // never on unearned quality.
    assert!(
        explain_hits * 41 >= 40 * explain_scored.max(1),
        "explain recall regressed: {}/{}",
        explain_hits,
        explain_scored
    );
    assert!(
        det_hits * 54 >= 45 * det_scored.max(1),
        "deterministic recall regressed: {}/{}",
        det_hits,
        det_scored
    );
}

/// Deterministic xorshift64* stream for the blind-slice bootstrap.
fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// Paired bootstrap over blind cases: resample cases with replacement,
/// keeping each case's explain + det units together. Returns the 95%
/// intervals for the explain rate and the det rate. Fixed seed, so the
/// report is deterministic; widths are shown, never hidden.
fn blind_bootstrap(explain: &[Vec<bool>], det: &[Vec<bool>]) -> (f64, f64, f64, f64) {
    const B: usize = 2000;
    if explain.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let n = explain.len();
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut exp_rates = Vec::with_capacity(B);
    let mut det_rates = Vec::with_capacity(B);
    for _ in 0..B {
        let mut exp_hit = 0usize;
        let mut exp_n = 0usize;
        let mut det_hit = 0usize;
        let mut det_n = 0usize;
        for _ in 0..n {
            let i = (xorshift(&mut state) % n as u64) as usize;
            for h in &explain[i] {
                exp_n += 1;
                exp_hit += usize::from(*h);
            }
            for h in &det[i] {
                det_n += 1;
                det_hit += usize::from(*h);
            }
        }
        exp_rates.push(if exp_n == 0 {
            0.0
        } else {
            exp_hit as f64 / exp_n as f64
        });
        det_rates.push(if det_n == 0 {
            0.0
        } else {
            det_hit as f64 / det_n as f64
        });
    }
    exp_rates.sort_by(|a, b| a.total_cmp(b));
    det_rates.sort_by(|a, b| a.total_cmp(b));
    let pick = |v: &Vec<f64>, q: f64| v[((q * B as f64) as usize).min(B - 1)];
    (
        pick(&exp_rates, 0.025),
        pick(&exp_rates, 0.975),
        pick(&det_rates, 0.025),
        pick(&det_rates, 0.975),
    )
}

#[test]
#[ignore = "live sweep: semantic cosine cutoff operating point, read-only"]
fn semantic_threshold_sweep_reports_operating_point() {
    // Pick-then-pin measurement for the absolute-cosine backstop: per
    // scored case, semantic hit at each grid threshold; the winner is
    // the highest cutoff that preserves the max hit-rate. No serving
    // changes here — the sweep only reports.
    const GRID: [f32; 6] = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
    let body =
        std::fs::read_to_string("tests/fixtures/agent_corpus.json").expect("agent corpus reads");
    let corpus: Corpus = serde_json::from_str(&body).expect("agent corpus parses");
    let settings = live_settings();
    let indexer = live_facade(&settings);
    let mut hits = [0usize; 6];
    let mut scored = 0usize;
    let mut rows: Vec<String> = Vec::new();
    for case in &corpus.cases {
        let Some(expect) = &case.expect else { continue };
        if expect.any_of.is_empty() {
            continue;
        }
        scored += 1;
        let mut marks = Vec::new();
        for (gi, t) in GRID.iter().enumerate() {
            let hit =
                match indexer.semantic_search_docs_with_threshold(&case.question, expect.top_n, *t)
                {
                    Ok(found) => {
                        let texts: Vec<String> = found
                            .iter()
                            .map(|(s, _)| format!("{}@{}", s.name, s.file_path))
                            .collect();
                        expect
                            .any_of
                            .iter()
                            .any(|w| texts.iter().take(expect.top_n).any(|got| mentions(got, w)))
                    }
                    Err(_) => false,
                };
            if hit {
                hits[gi] += 1;
            }
            marks.push(if hit { "HIT" } else { "miss" });
        }
        rows.push(format!("| {} | {} |", case.id, marks.join(" ")));
    }
    eprintln!("\n| id | 0.3 0.4 0.5 0.6 0.7 0.8 |");
    eprintln!("|---|---|");
    for row in &rows {
        eprintln!("{row}");
    }
    let best_rate = *hits.iter().max().unwrap_or(&0);
    let mut winner = GRID[0];
    for (gi, t) in GRID.iter().enumerate() {
        if hits[gi] == best_rate {
            winner = *t;
        }
    }
    eprintln!(
        "\nsemantic threshold sweep: {} scored; hits {:?}; max {} at highest cutoff {winner:.1}",
        scored, hits, best_rate,
    );
    assert!(scored > 0, "sweep needs scored cases");
}

/// Frozen experiment inputs: dataset hashes, splits, generation pins,
/// pre-registered bars, and seeds recorded before any candidate is
/// inspected. Any change to a frozen input fails here first, with the
/// reason recorded in the roadmap — never silently re-baselined.
#[test]
fn decision_battery_experiment_inputs_frozen() {
    use codanna::decision::{
        BASELINE_RECALL as DECISION_BASELINE, load_goldens as load_decision_goldens,
    };
    use codanna::query::{
        BASELINE_RECALL as RECALL_BASELINE, MDE, SWEEP_MARGIN, SWEEP_STEER,
        load_goldens as load_recall_goldens, load_scorecard_baseline,
    };
    fn sha_hex(body: &str) -> String {
        use sha2::{Digest, Sha256};
        hex::encode(Sha256::digest(body.as_bytes()))
    }

    // Versioned fixture bytes: the only scorer inputs.
    let agent_body =
        std::fs::read_to_string("tests/fixtures/agent_corpus.json").expect("agent corpus reads");
    assert_eq!(
        sha_hex(&agent_body),
        "a9595c0c7be32fc160921cb53bfc62e409e227fe68b394746a00a373ca00ede0",
        "agent corpus rotated: freeze the new bytes with a recorded reason"
    );
    let corpus: serde_json::Value = serde_json::from_str(&agent_body).expect("corpus parses");
    assert_eq!(corpus["version"], 1);
    let cases = corpus["cases"].as_array().expect("cases array");
    assert_eq!(cases.len(), 60, "newcomer + verifiable cases");
    let blind = cases
        .iter()
        .filter(|c| {
            c.get("blind")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
        })
        .count();
    assert_eq!(blind, 23, "blind holdout slice never tuned against");
    let mut ids = std::collections::HashSet::new();
    for case in cases {
        assert!(ids.insert(case["id"].as_str().unwrap_or("").to_string()));
        assert!(!case["question"].as_str().unwrap_or("").trim().is_empty());
        assert!(matches!(
            case["expected_intent"].as_str().unwrap_or(""),
            "exact" | "definition" | "caller_seeking" | "conceptual" | "orientation" | "unknown"
        ));
        assert!(
            case.get("expect").is_some(),
            "every case carries expectations"
        );
    }

    // Golden scorer inputs (hashes also pinned by the ratchet twins).
    assert_eq!(
        sha_hex(codanna::query::GOLDENS_JSON),
        "8089e23845f813e7f3b89d00808731ec73f9a45f962d5592cbd6716fe46646f9"
    );
    assert_eq!(
        sha_hex(codanna::decision::calibration::GOLDENS_JSON),
        "c78e58ad76d07e7724a5ce9227c625055bc5deefcc6edecdf5af80a9cefc17bb"
    );
    assert_eq!(
        sha_hex(codanna::query::SCORECARD_BASELINE_JSON),
        "c98a6b8978cae859b5195f631b43e5817a355a3dbb4d38121bcf3f86ee13fe64"
    );
    let _ = (
        load_recall_goldens().expect("recall goldens parse"),
        load_decision_goldens().expect("decision goldens parse"),
        load_scorecard_baseline().expect("scorecard baseline parses"),
    );

    // Pre-registered bars and grids: observed task bars, never mass alone.
    assert!(
        (MDE - 0.05).abs() < f32::EPSILON,
        "smallest meaningful effect"
    );
    assert_eq!(RECALL_BASELINE, 1.0);
    assert_eq!(DECISION_BASELINE, 1.0);
    assert_eq!(SWEEP_STEER, [0.6, 0.7, 0.8]);
    assert_eq!(SWEEP_MARGIN, [0.1, 0.2, 0.3]);
    assert_eq!(
        codanna::decision::calibration::SWEEP_ACTS,
        [0.65, 0.75, 0.85]
    );
    assert_eq!(
        codanna::decision::calibration::SWEEP_REVIEWS,
        [0.35, 0.45, 0.55]
    );

    // Shipped operating points under test (unchanged by this roadmap).
    let recall = codanna::config::RecallConfig::default();
    assert!((recall.steer_threshold - 0.7).abs() < f32::EPSILON);
    assert!((recall.vector_margin - 0.2).abs() < f32::EPSILON);
    let decision = codanna::config::Settings::default().models.decision;
    assert!((decision.threshold_act - 0.75).abs() < f32::EPSILON);
    assert!((decision.threshold_review - 0.45).abs() < f32::EPSILON);

    // Checked generation pins: no silent drift of the embedding input.
    assert_eq!(
        codanna::semantic::SemanticMetadata::CHECKED_REMOTE_GENERATION,
        1
    );
}
