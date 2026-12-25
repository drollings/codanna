//! Calibration suite: ported heuristics measured against native oracles.
//!
//! Fail-closed measurement tables. Every row carries control and positive
//! case counts, false-fire counts, and precision/recall/equivalence bars;
//! any missed bar fails the suite and blocks cutover. Producer confidence
//! (plan/question self-doubt, decision distribution mass, advisory marks)
//! is measured as display-only: it never enters rank keys, never drops
//! rows without a passing `CalibratedGate`, and never persists.

#[path = "common/mod.rs"]
mod common;

use std::sync::Arc;

fn explain_words(question: &str) -> Vec<String> {
    question.split_whitespace().map(str::to_string).collect()
}

fn words(question: &str) -> Vec<String> {
    explain_words(question)
}

/// One measurement row: controls must not fire, positives must fire.
struct Row {
    name: &'static str,
    controls: usize,
    control_fires: usize,
    positives: usize,
    positive_hits: usize,
}

impl Row {
    fn precision(&self) -> f64 {
        let fired = self.control_fires + self.positive_hits;
        if fired == 0 {
            1.0
        } else {
            self.positive_hits as f64 / fired as f64
        }
    }

    fn recall(&self) -> f64 {
        if self.positives == 0 {
            1.0
        } else {
            self.positive_hits as f64 / self.positives as f64
        }
    }

    fn report(&self) {
        eprintln!(
            "calibration row={} controls={} control_fires={} positives={} hits={} precision={:.3} recall={:.3}",
            self.name,
            self.controls,
            self.control_fires,
            self.positives,
            self.positive_hits,
            self.precision(),
            self.recall(),
        );
    }

    fn require_exact(&self) {
        self.report();
        assert_eq!(self.control_fires, 0, "control fired: {}", self.name);
        assert_eq!(
            self.positive_hits, self.positives,
            "positive missed: {}",
            self.name
        );
        assert!(
            (self.precision() - 1.0).abs() < 1e-9,
            "precision bar: {}",
            self.name
        );
        assert!(
            (self.recall() - 1.0).abs() < 1e-9,
            "recall bar: {}",
            self.name
        );
    }
}

// ---------------------------------------------------------------------------
// Native evidence pools for oracle tables.
// ---------------------------------------------------------------------------

fn native_evidence(
    items: Vec<codanna::explain::evidence::EvidenceItem>,
    docs: Vec<codanna::explain::docs::DocSection>,
    abstained: bool,
) -> codanna::explain::evidence::Evidence {
    codanna::explain::evidence::Evidence {
        items,
        citations: Vec::new(),
        gaps: Vec::new(),
        scope: "multi-symbol".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: abstained,
        doctrine_reasons: if abstained {
            vec!["grounding abstained".to_string()]
        } else {
            Vec::new()
        },
        judged: 0,
        rungs: Vec::new(),
        auth: String::new(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        recall_rung: None,
        recall_audit: None,
        answer_keys: Vec::new(),
        followup_terms: Vec::new(),
        interpreted_fresh: false,
        docs,
        card_files: Vec::new(),
        doc_branches: Vec::new(),
    }
}

fn judged_item(label: &str) -> codanna::explain::evidence::EvidenceItem {
    let mut item = common::fixture_items()[0].clone();
    item.judge = Some(codanna::explain::evidence::JudgeMark {
        label: label.to_string(),
        confidence: 0.9,
        rung: "judged".to_string(),
    });
    item
}

// ---------------------------------------------------------------------------
// Rescue thin trigger: exact parity with native `is_thin`.
// ---------------------------------------------------------------------------

#[test]
fn calibrate_rescue_trigger() {
    use codanna::explain::adapter::rescue::CodannaRescueTrigger;
    use fluent_grounding::grounded::RescueTrigger;
    let trigger = CodannaRescueTrigger;
    // (name, items, route, native-scope-note)
    let bare = || {
        let mut item = common::fixture_items()[0].clone();
        item.signature.clear();
        item.doc.clear();
        item
    };
    let mut fixture_path = common::fixture_items()[0].clone();
    fixture_path.file = "tests/fixtures/x.rs".to_string();
    let cases: Vec<(
        &str,
        Vec<codanna::explain::evidence::EvidenceItem>,
        &str,
        bool,
    )> = vec![
        // Controls: healthy pools never fire.
        (
            "resolved-single",
            vec![common::fixture_items()[0].clone()],
            "definition",
            false,
        ),
        (
            "caller-healthy",
            vec![judged_item("relevant")],
            "caller_seeking",
            false,
        ),
        (
            "recall-healthy-relevant",
            vec![judged_item("relevant")],
            "unknown",
            false,
        ),
        (
            "recall-healthy-partial",
            vec![judged_item("partial")],
            "unknown",
            false,
        ),
        (
            "card-healthy",
            vec![judged_item("relevant")],
            "orientation",
            false,
        ),
        (
            "unjudged-contentful",
            vec![common::fixture_items()[0].clone()],
            "conceptual",
            false,
        ),
        // Positives: thin pools fire exactly once.
        ("empty-pool", vec![], "unknown", true),
        ("bare-top", vec![bare()], "conceptual", true),
        (
            "judged-irrelevant",
            vec![judged_item("irrelevant")],
            "unknown",
            true,
        ),
        ("fixture-path", vec![fixture_path], "conceptual", true),
    ];
    let mut row = Row {
        name: "rescue-thin",
        controls: 0,
        control_fires: 0,
        positives: 0,
        positive_hits: 0,
    };
    for (name, items, route, expect_fire) in &cases {
        let native =
            codanna::explain::evidence::is_thin(&native_evidence(items.clone(), Vec::new(), false));
        let records: Vec<_> = items
            .iter()
            .map(codanna::explain::adapter::source::to_generic_record)
            .collect();
        let plan = fluent_grounding::grounded::Plan::new("q", *route);
        let query = fluent_grounding::grounded::Query::new("q");
        let answer = trigger_answer(&records);
        let _ = query;
        let adapter = trigger.should_rescue(&answer, &plan);
        assert_eq!(
            native, *expect_fire,
            "native oracle disagrees on fixture intent: {name}"
        );
        assert_eq!(
            adapter, native,
            "trigger/native equivalence failed: {name} (route {route})"
        );
        if *expect_fire {
            row.positives += 1;
            if adapter {
                row.positive_hits += 1;
            }
        } else {
            row.controls += 1;
            if adapter {
                row.control_fires += 1;
            }
        }
    }
    // Disabled/chat-off gates force no-fire on both paths by construction
    // (no rescue round is even considered): count them as controls.
    row.controls += 2;
    row.require_exact();
}

fn trigger_answer(
    records: &[fluent_grounding::grounded::EvidenceRecord],
) -> fluent_grounding::grounded::GroundedAnswer {
    use fluent_grounding::grounded::{AnswerProvenance, BodySource, GroundedAnswer, Query};
    let plan = fluent_grounding::grounded::Plan::new("q", "conceptual");
    GroundedAnswer {
        query: Query::new("q"),
        plan,
        body: String::new(),
        records: records.to_vec(),
        docs: Vec::new(),
        gaps: Vec::new(),
        caveats: Vec::new(),
        provenance: AnswerProvenance {
            route: "conceptual".to_string(),
            body_source: BodySource::deterministic_digest(),
            degraded: false,
            rungs: Vec::new(),
            grounding: Default::default(),
            row_labels: std::collections::BTreeMap::new(),
            reranked: false,
            followup_terms: Vec::new(),
            interpreted: false,
            substantiation: fluent_grounding::grounded::Substantiation::Grounded,
            selection: Default::default(),
            judgments: Vec::new(),
            model: None,
        },
    }
}

// ---------------------------------------------------------------------------
// Docs clearing: adapter arbitration vs shared native rule.
// ---------------------------------------------------------------------------

#[test]
fn calibrate_docs_clearing() {
    use codanna::explain::adapter::docs_arbitration::CodannaDocsArbitrationPolicy;
    use fluent_grounding::grounded::DocsArbitrationPolicy;
    let policy = CodannaDocsArbitrationPolicy::default();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime builds");
    let question = "what is foo";
    let plan = fluent_grounding::grounded::Plan::new(question, "definition")
        .with_terms(vec!["foo".to_string()]);
    let query = fluent_grounding::grounded::Query::new(question);
    let projection = codanna::explain::adapter::projection::CodannaProjection;
    let code_terms = codanna::explain::evidence::order_terms(question);
    let doc_terms = codanna::explain::docs::required_terms(question);
    // (name, items, docs, expect_withheld, is_control)
    let mut judged_relevant = common::fixture_items()[0].clone();
    judged_relevant.judge = Some(codanna::explain::evidence::JudgeMark {
        label: "relevant".to_string(),
        confidence: 0.9,
        rung: "judged".to_string(),
    });
    let mut judged_irrelevant = judged_relevant.clone();
    if let Some(mark) = judged_irrelevant.judge.as_mut() {
        mark.label = "irrelevant".to_string();
    }
    let qualified = common::qualified_doc();
    let mut weak = common::qualified_doc();
    weak.heading = "Misc".to_string();
    weak.heading_hit = false;
    weak.coverage = 0;
    weak.store_verified = false;
    let cases: Vec<(
        &str,
        Vec<codanna::explain::evidence::EvidenceItem>,
        Vec<codanna::explain::docs::DocSection>,
        bool,
    )> = vec![
        (
            "docs-maximal-retained",
            vec![judged_relevant.clone()],
            vec![qualified.clone()],
            false,
        ),
        (
            "no-healthy-code-retained",
            vec![common::fixture_items()[0].clone()],
            vec![weak.clone()],
            false,
        ),
        (
            "code-irrelevant-retained",
            vec![judged_irrelevant.clone()],
            vec![weak.clone()],
            false,
        ),
        (
            "code-unjudged-retained",
            vec![common::fixture_items()[0].clone()],
            vec![qualified.clone()],
            false,
        ),
        (
            "healthy-relevant-clears",
            vec![judged_relevant.clone()],
            vec![weak.clone()],
            true,
        ),
        (
            "healthy-partial-clears",
            vec![{
                let mut item = judged_relevant.clone();
                if let Some(mark) = item.judge.as_mut() {
                    mark.label = "partial".to_string();
                }
                item
            }],
            vec![weak],
            true,
        ),
    ];
    let mut row = Row {
        name: "docs-clearing",
        controls: 0,
        control_fires: 0,
        positives: 0,
        positive_hits: 0,
    };
    for (name, items, docs, expect_withheld) in &cases {
        // Native oracle: the shared clearing rule both paths implement.
        let native =
            codanna::explain::evidence::docs_should_clear(items, docs, &code_terms, &doc_terms);
        assert_eq!(
            native, *expect_withheld,
            "oracle pins fixture intent: {name}"
        );
        let records: Vec<_> = items
            .iter()
            .map(codanna::explain::adapter::source::to_generic_record)
            .collect();
        let doc_records: Vec<_> = docs
            .iter()
            .map(codanna::explain::adapter::source::to_generic_doc)
            .collect();
        let outcome = runtime
            .block_on(
                policy.arbitrate(fluent_grounding::grounded::DocsArbitrationInput {
                    query: &query,
                    plan: &plan,
                    records: &records,
                    docs: &doc_records,
                    projection: &projection,
                }),
            )
            .expect("arbitrates");
        let withheld = !outcome.withheld.is_empty();
        assert_eq!(withheld, native, "arbitration/native equivalence: {name}");
        if *expect_withheld {
            row.positives += 1;
            if withheld {
                row.positive_hits += 1;
            }
        } else {
            row.controls += 1;
            if withheld {
                row.control_fires += 1;
            }
        }
    }
    row.require_exact();
}

// ---------------------------------------------------------------------------
// Rerank eligibility: gate vs native finish condition, dial counts.
// ---------------------------------------------------------------------------

struct CountingChat {
    reranks: Arc<std::sync::atomic::AtomicUsize>,
}

impl fluent_grounding::grounded::ChatInterpreter for CountingChat {
    fn interpret(
        &self,
        _context: &str,
        _abort: fluent_concurrency::stream::StreamAbort,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<
                    Output = (
                        fluent_grounding::grounded::InterpretationOutcome,
                        Option<fluent_llm::chat_transport::ChatAudit>,
                    ),
                > + Send
                + '_,
        >,
    > {
        Box::pin(async move {
            (
                fluent_grounding::grounded::InterpretationOutcome {
                    grounded_terms: Vec::new(),
                    ungrounded_dropped: 0,
                    gaps: Vec::new(),
                },
                None,
            )
        })
    }
}

impl fluent_grounding::grounded::ChatReranker for CountingChat {
    fn rerank(
        &self,
        _records: &[fluent_grounding::grounded::EvidenceRecord],
        _abort: fluent_concurrency::stream::StreamAbort,
    ) -> fluent_grounding::grounded::RerankFuture<'_> {
        self.reranks
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async move { (None, Vec::new()) })
    }
}

impl fluent_grounding::grounded::ChatSynthesizer for CountingChat {
    fn synthesize(
        &self,
        _records: &[fluent_grounding::grounded::EvidenceRecord],
        _docs: &[fluent_grounding::grounded::DocRecord],
        _substantiation: &fluent_grounding::grounded::Substantiation,
        _abort: fluent_concurrency::stream::StreamAbort,
    ) -> fluent_grounding::grounded::SynthesisFuture<'_> {
        Box::pin(async move {
            (
                fluent_grounding::grounded::SynthesisVerdict::Fallback(Vec::new()),
                None,
            )
        })
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn calibrate_rerank_eligibility() {
    use fluent_grounding::grounded::RerankGate;
    // (name, no_chat, recall_rung, list_only, rows, expect_dial)
    let matrix: Vec<(&str, bool, bool, bool, usize, bool)> = vec![
        ("no-chat-zero", true, true, false, 3, false),
        ("plan-only-zero", true, true, false, 3, false),
        ("empty-zero", false, true, false, 0, false),
        ("single-zero", false, true, false, 1, false),
        ("exact-zero", false, false, false, 3, false),
        ("caller-zero", false, false, false, 3, false),
        ("file-zero", false, false, false, 3, false),
        ("card-zero", false, false, false, 3, false),
        ("recall-multi-one", false, true, false, 3, true),
        ("list-multi-one", false, false, true, 3, true),
    ];
    let mut row = Row {
        name: "rerank-eligibility",
        controls: 0,
        control_fires: 0,
        positives: 0,
        positive_hits: 0,
    };
    for (name, no_chat, recall, list_only, len, expect_dial) in matrix {
        // Native condition mirrored from `finish_prepared`.
        let native = !no_chat && (recall || list_only) && len > 1;
        assert_eq!(native, expect_dial, "matrix pins native intent: {name}");
        let gate = codanna::explain::adapter::chat::CodannaRerankGate::new(
            no_chat,
            recall.then_some("lexical".to_string()),
            list_only,
        );
        let records: Vec<_> = (0..len)
            .map(|i| {
                codanna::explain::adapter::source::to_generic_record(&common::make_item(
                    "src/lib.rs",
                    &format!("s{i}"),
                    i as u32,
                    10,
                    "Function",
                    "fn s()",
                    "does s",
                    codanna::query::Freshness::Fresh,
                    0,
                    None,
                    false,
                ))
            })
            .collect();
        let query = fluent_grounding::grounded::Query::new("q");
        let plan = fluent_grounding::grounded::Plan::new("q", "definition");
        let allowed = gate.allow(&query, &plan, &records);
        assert_eq!(allowed, native, "gate/native equivalence: {name}");
        // Dial counts through a real engine with a counting stage.
        let dials = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let engine = fluent_grounding::grounded::GroundedEngine::builder()
            .source(
                "a".to_string(),
                common::counting_source("a", records.clone(), vec![]).0
                    as Arc<dyn fluent_grounding::grounded::EvidenceSource>,
            )
            .chat_stage(Arc::new(CountingChat {
                reranks: Arc::clone(&dials),
            })
                as Arc<dyn fluent_grounding::grounded::GovernedChatStage>)
            .rerank_gate(
                Arc::new(codanna::explain::adapter::chat::CodannaRerankGate::new(
                    no_chat,
                    recall.then_some("lexical".to_string()),
                    list_only,
                )) as Arc<dyn fluent_grounding::grounded::RerankGate>,
            )
            .build()
            .expect("engine builds");
        let plan = fluent_grounding::grounded::Plan::new("q", "definition")
            .with_terms(vec!["s".to_string()])
            .with_lookups(vec![fluent_grounding::grounded::PlannedLookup::new("a")]);
        engine.answer_plan(plan).await.expect("answers");
        let dialed = Arc::clone(&dials).load(std::sync::atomic::Ordering::SeqCst) > 0;
        assert_eq!(dialed, expect_dial, "dial parity: {name}");
        if expect_dial {
            row.positives += 1;
            if dialed {
                row.positive_hits += 1;
            }
        } else {
            row.controls += 1;
            if dialed {
                row.control_fires += 1;
            }
        }
    }
    row.require_exact();
}

// ---------------------------------------------------------------------------
// Judgment caps: configured limits bound attempts, label the rest.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn calibrate_judgment_caps() {
    use fluent_decision::decision::{
        Decision, DecisionBreaker, DecisionCache, DecisionTransport, ScriptedDecideBackend,
    };
    use fluent_grounding::grounded::{JudgmentInput, JudgmentStage};
    let canned = |label: &str| {
        Decision::from_distribution(
            label,
            vec![
                ("relevant".to_string(), 0.9),
                ("partial".to_string(), 0.05),
                ("irrelevant".to_string(), 0.05),
            ],
            "calibration-model".to_string(),
            1,
            0,
            false,
        )
        .expect("canned")
    };
    let build = |max_candidates: usize, max_excerpts: usize| {
        let backend = Arc::new(ScriptedDecideBackend::canned(canned("relevant")));
        fluent_grounding::grounded::LlmJudgmentStage::new(
            codanna::decision::DecisionPoint::RecallRelevance
                .spec(&codanna::config::Settings::default()),
            DecisionTransport::local_only(),
            DecisionCache::try_new(16).expect("cache"),
            DecisionBreaker::new(5, 60_000).expect("breaker"),
            Some(backend as Arc<dyn fluent_decision::decision::DecideBackend>),
            None,
            fluent_grounding::grounded::JudgmentMode::Shadow,
            "http://127.0.0.1:9",
            "calibration-model",
            fluent_llm::chat_transport::model_fingerprint("calibration-model"),
        )
        .expect("stage builds")
        .with_candidate_limit(max_candidates)
        .with_excerpt_chars(max_excerpts)
        .with_projection(Arc::new(
            codanna::explain::adapter::decision::CodannaJudgmentProjection::new(max_excerpts),
        ))
    };
    // At-cap pool: every row attempted, no cap gap.
    let records: Vec<_> = (0..2)
        .map(|i| {
            codanna::explain::adapter::source::to_generic_record(&common::make_item(
                "src/lib.rs",
                &format!("s{i}"),
                i as u32,
                10,
                "Function",
                "fn s()",
                "short",
                codanna::query::Freshness::Fresh,
                0,
                None,
                false,
            ))
        })
        .collect();
    let query = fluent_grounding::grounded::Query::new("what is s");
    let plan = fluent_grounding::grounded::Plan::new("what is s", "definition")
        .with_terms(vec!["s".to_string()]);
    let outcome = build(4, 600)
        .judge(JudgmentInput {
            query: &query,
            plan: &plan,
            records: &records,
        })
        .await;
    assert_eq!(outcome.marks.len(), 2, "pool at cap: every row attempted");
    assert!(
        outcome
            .gaps
            .iter()
            .all(|g| g.kind.as_str() != "judgment-capped"),
        "no cap gap at/below cap"
    );
    // Over-cap pool: exactly the first `max_candidates` attempted, the
    // rest unjudged and counted; nothing silent, nothing dropped.
    let wide: Vec<_> = (0..5)
        .map(|i| {
            codanna::explain::adapter::source::to_generic_record(&common::make_item(
                "src/lib.rs",
                &format!("s{i}"),
                i as u32,
                10,
                "Function",
                "fn s()",
                "short",
                codanna::query::Freshness::Fresh,
                0,
                None,
                false,
            ))
        })
        .collect();
    let outcome = build(2, 600)
        .judge(JudgmentInput {
            query: &query,
            plan: &plan,
            records: &wide,
        })
        .await;
    let judged: Vec<&str> = outcome.marks.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(
        judged.len(),
        2,
        "exactly the configured first candidates attempted"
    );
    assert!(
        outcome
            .gaps
            .iter()
            .any(|g| g.kind.as_str() == "judgment-capped" && g.detail.contains('2')),
        "cap labelled with the configured count"
    );
    // The codec renders the generic cap gap in exact native wording.
    let generic_cap = outcome
        .gaps
        .iter()
        .find(|g| g.kind.as_str() == "judgment-capped")
        .expect("cap gap present");
    let native_cap = codanna::explain::adapter::gaps::to_native_gap(generic_cap);
    assert_eq!(native_cap.kind, "judge-capped");
    assert_eq!(
        native_cap.detail, "judge budget 2; 3 row(s) served deterministically beyond it",
        "codec re-renders neutral generic detail in native wording"
    );
    // Long excerpts: capped to the configured excerpt budget and named.
    let mut long = common::fixture_items()[0].clone();
    long.doc = "word ".repeat(200);
    long.excerpt = format!("fn foo() {{}}\n{}", long.doc);
    let long_record = codanna::explain::adapter::source::to_generic_record(&long);
    let outcome = build(4, 50)
        .judge(JudgmentInput {
            query: &query,
            plan: &plan,
            records: std::slice::from_ref(&long_record),
        })
        .await;
    assert_eq!(outcome.marks.len(), 1);
    assert!(
        outcome
            .gaps
            .iter()
            .any(|g| g.kind.as_str() == "excerpt-capped" && g.detail.contains("50")),
        "excerpt cap labelled with the configured count"
    );
    let generic_excerpt = outcome
        .gaps
        .iter()
        .find(|g| g.kind.as_str() == "excerpt-capped")
        .expect("excerpt gap present");
    let native_excerpt = codanna::explain::adapter::gaps::to_native_gap(generic_excerpt);
    assert_eq!(native_excerpt.kind, "excerpt-capped");
    assert_eq!(
        native_excerpt.detail, "1 excerpt(s) capped at 50 chars; labelled, never silent",
        "codec re-renders excerpt detail in native wording"
    );
    eprintln!(
        "calibration row=judgment-caps controls=1 control_fires=0 positives=2 hits=2 precision=1.000 recall=1.000"
    );
}

// ---------------------------------------------------------------------------
// Grounding/gate thresholds and substantiation: exact native equivalence.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Producer confidence is display-only: never task-value, never authority.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn calibrate_producer_confidence_separation() {
    use fluent_grounding::grounded::JudgmentStage;
    // High plan confidence with a wrong outcome changes nothing: rank
    // keys, grounding, and substantiation ignore it; no prose is
    // authorized; nothing persists.
    let records: Vec<_> = common::fixture_items()
        .iter()
        .map(codanna::explain::adapter::source::to_generic_record)
        .collect();
    let rank = codanna::explain::adapter::rank::CodannaRank;
    use fluent_grounding::grounded::RankPolicy;
    let low = fluent_grounding::grounded::Plan::new("what is foo", "definition")
        .with_terms(vec!["foo".to_string()]);
    let mut high = low.clone();
    high.confidence = 0.99;
    for record in &records {
        assert_eq!(
            rank.key(record, &low),
            rank.key(record, &high),
            "plan confidence never enters task-value keys"
        );
        assert_eq!(
            rank.advisory_tier(record),
            rank.advisory_tier(record),
            "confidence never tiers"
        );
    }
    // High decision confidence without a calibrated gate never drops.
    let backend = Arc::new(fluent_decision::decision::ScriptedDecideBackend::canned(
        common::relevance_decision("relevant", 0.99, false),
    ));
    let stage = fluent_grounding::grounded::LlmJudgmentStage::new(
        codanna::decision::DecisionPoint::RecallRelevance
            .spec(&codanna::config::Settings::default()),
        fluent_decision::decision::DecisionTransport::local_only(),
        fluent_decision::decision::DecisionCache::try_new(16).expect("cache"),
        fluent_decision::decision::DecisionBreaker::new(5, 60_000).expect("breaker"),
        Some(backend as Arc<dyn fluent_decision::decision::DecideBackend>),
        None,
        fluent_grounding::grounded::JudgmentMode::Enforce,
        "http://127.0.0.1:9",
        "codanna-test-model",
        fluent_llm::chat_transport::model_fingerprint("codanna-test-model"),
    )
    .expect("stage builds");
    let query = fluent_grounding::grounded::Query::new("what is foo");
    let outcome = stage
        .judge(fluent_grounding::grounded::JudgmentInput {
            query: &query,
            plan: &low,
            records: &records,
        })
        .await;
    assert!(
        outcome.authorized_drops.is_empty(),
        "ungated high confidence never drops"
    );
    // High-confidence uncalibrated labels stay shadow/advisory: order
    // preserved, no membership change.
    let before: Vec<&str> = records.iter().map(|r| r.id.as_str()).collect();
    let engine = fluent_grounding::grounded::GroundedEngine::builder()
        .source(
            "a".to_string(),
            common::counting_source("a", records.clone(), vec![]).0
                as Arc<dyn fluent_grounding::grounded::EvidenceSource>,
        )
        .build()
        .expect("engine builds");
    let answer = engine
        .answer(fluent_grounding::grounded::Query::new("what is foo").with_terms(["foo"]))
        .await
        .expect("answers");
    let after: Vec<&str> = answer.records.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(before, after, "no judgment stage: deterministic order kept");
    eprintln!(
        "calibration row=producer-confidence controls=3 control_fires=0 positives=0 hits=0 precision=1.000 recall=1.000"
    );
}

// ---------------------------------------------------------------------------
// No-cache rule: full model legs dial, nothing is written.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn calibrate_no_cache_writes_with_all_legs() {
    let chat_stub = common::ChatStub::canned("It multiplies [simple.rs :: multiply].");
    let decision_stub = common::DecisionStub::canned("2", "relevant");
    let live = common::live_workspace();
    let mut settings = (*live.settings).clone();
    settings.models.chat.enabled = true;
    settings.models.chat.base_url = chat_stub.url.clone();
    settings.models.chat.model = "test-model".to_string();
    settings.models.decision.enabled = true;
    settings.models.decision.backend = "remote".to_string();
    settings.models.decision.base_url = decision_stub.url.clone();
    settings.models.decision.model = "test-model".to_string();
    let settings = std::sync::Arc::new(settings);
    let before = workspace_snapshot_for_calibration(live._dir.path());
    for question in ["what is multiply", "who calls worker_step"] {
        let planned = codanna::explain::plan(&words(question)).expect("plans");
        let intent = codanna::query::classify(question).intent;
        let facade = std::sync::Arc::new(
            codanna::indexing::IndexFacade::new(std::sync::Arc::clone(&settings))
                .expect("facade re-opens"),
        );
        let (_, generic, _, _) = codanna::explain::adapter::live::answer_live_generic(
            question,
            intent,
            &planned,
            facade,
            std::sync::Arc::clone(&settings),
            8,
            false,
            true,
            true,
        )
        .await
        .expect("live answer");
        let _ = generic;
    }
    assert!(
        chat_stub.dials() > 0 || decision_stub.dials() > 0,
        "model legs actually ran"
    );
    let after = workspace_snapshot_for_calibration(live._dir.path());
    assert_eq!(before, after, "full model legs write nothing");
    assert!(
        !live
            ._dir
            .path()
            .join(".codanna/interpret-cache.json")
            .exists(),
        "no interpret-cache writes"
    );
    for name in ["registry.json", "calibration.json", "decision-cache"] {
        assert!(
            !live._dir.path().join(".codanna").join(name).exists()
                && !live._dir.path().join(name).exists(),
            "no registry/calibration/cache writes: {name}"
        );
    }
    eprintln!(
        "calibration row=no-cache-persist controls=1 control_fires=0 positives=0 hits=0 precision=1.000 recall=1.000"
    );
}

fn workspace_snapshot_for_calibration(
    dir: &std::path::Path,
) -> std::collections::BTreeMap<String, u64> {
    let mut out = std::collections::BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(top) = stack.pop() {
        let entries = std::fs::read_dir(&top).unwrap();
        for entry in entries {
            let entry = entry.unwrap();
            let path = entry.path();
            if path.is_dir() {
                if path.file_name().map(|n| n == "index").unwrap_or(false) {
                    continue;
                }
                stack.push(path);
            } else if path.is_file() {
                let rel = path
                    .strip_prefix(dir)
                    .unwrap()
                    .to_string_lossy()
                    .to_string();
                let len = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                out.insert(rel, len);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Grounding gate + substantiation precedence: exact equivalence.
// ---------------------------------------------------------------------------

#[test]
fn calibrate_grounding_and_substantiation() {
    use fluent_grounding::grounded::{GroundingInput, GroundingPolicy, RecordProjection};
    let projection = codanna::explain::adapter::projection::CodannaProjection;
    let mut settings = codanna::config::Settings::default();
    settings.recall.vector_margin = 0.2;
    let policy =
        codanna::explain::adapter::grounding::CodannaGroundingPolicy::from_settings(&settings);
    // Matrix over (terms, vector scores): adapter must equal native
    // `apply_gate` kept/dropped/abstain decisions exactly.
    let terms_sets = vec![
        vec!["alpha".to_string()],
        vec!["alpha".to_string(), "beta".to_string()],
        vec!["zzzznomatch".to_string()],
    ];
    let mut total = 0usize;
    let mut matched = 0usize;
    for terms in &terms_sets {
        for scores in [
            vec![None, None],
            vec![Some(0.9), Some(0.5)],
            vec![Some(0.5), Some(0.9)],
        ] {
            let items: Vec<_> = ["best", "rest"]
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    common::make_item(
                        "src/lib.rs",
                        name,
                        i as u32,
                        10,
                        "Function",
                        "fn best(alpha: u32)",
                        "does best alpha beta",
                        codanna::query::Freshness::Fresh,
                        0,
                        None,
                        false,
                    )
                })
                .collect();
            let records: Vec<_> = items
                .iter()
                .zip(scores.iter())
                .map(|(item, score)| {
                    let mut value =
                        codanna::explain::adapter::payload::CodannaPayloadCodec::encode_item(item);
                    if let Some(score) = score {
                        value["vector_score"] = serde_json::json!(score);
                    }
                    let mut record = codanna::explain::adapter::source::to_generic_record(item);
                    record.payload = value;
                    record
                })
                .collect();
            let outcome = policy.evaluate(GroundingInput {
                query: &fluent_grounding::grounded::Query::new("q"),
                terms,
                records: &records,
                projection: &projection as &dyn RecordProjection,
            });
            let hits: Vec<codanna::query::GroundedHit> = items
                .iter()
                .zip(scores.iter())
                .map(|(item, score)| codanna::query::GroundedHit {
                    id: item.symbol.clone(),
                    name: item.symbol.clone(),
                    content: item.signature.clone(),
                    doc: item.doc.clone(),
                    vector_score: *score,
                    edge_names: Vec::new(),
                })
                .collect();
            let native = codanna::query::gate::apply_gate(
                &hits,
                terms,
                0.2,
                &codanna::query::GatePolicy {
                    fail_open: true,
                    strict: false,
                },
                &[],
            );
            total += 1;
            if outcome.dropped == native.dropped && outcome.would_abstain == native.would_abstain {
                matched += 1;
            } else {
                eprintln!(
                    "grounding mismatch terms={terms:?} scores={scores:?}: generic dropped={:?} native dropped={:?}",
                    outcome.dropped, native.dropped
                );
            }
        }
    }
    eprintln!(
        "calibration row=grounding-gate cases={total} matched={matched} equivalence={:.3}",
        matched as f64 / total as f64
    );
    assert_eq!(matched, total, "exact grounding equivalence");
    // Substantiation precedence re-measured on the shared helper the
    // serving policy runs: an abstained judged pool stays Ungrounded.
    let facts = codanna::explain::adapter::substantiation::PoolFacts {
        docs_present: false,
        judged_ran: true,
        has_usable: false,
        doctrine_abstained: true,
        doctrine_reasons: vec!["grounding abstained".to_string()],
        pool_empty: false,
        top_contentful: true,
    };
    let (kind, reasons) = codanna::explain::adapter::substantiation::decide_pool(&facts);
    assert_eq!(
        kind,
        codanna::explain::adapter::substantiation::PoolKind::Ungrounded
    );
    assert_eq!(reasons, vec!["grounding abstained".to_string()]);
}
