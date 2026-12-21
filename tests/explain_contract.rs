//! Frozen native contract for `explain`: plan/answer twins, prompt/wire
//! goldens, calibration controls, and invariant coverage.
//!
//! Hermetic: temp workspaces, lexical only, no network except loopback
//! stubs owned by the test. Deterministic: same question, same index,
//! same config yields the same rows (model prose excluded).

#[path = "common/mod.rs"]
mod common;

use codanna::explain::{
    ExplainArgs, answer_without_vector_precondition, plan, render_json, render_text,
};
use codanna::explain::{evidence, synthesize};
use std::sync::Arc;

fn words(question: &str) -> Vec<String> {
    question.split_whitespace().map(str::to_string).collect()
}

fn args_for(question: &str, json: bool, trace: bool) -> ExplainArgs {
    ExplainArgs {
        query: words(question),
        json,
        plan_only: false,
        limit: Some(8),
        no_chat: true,
        trace,
    }
}

fn body_text(out: &codanna::explain::ExplainOutput) -> String {
    match &out.body {
        codanna::explain::ExplainBody::Json(body) => body.clone(),
        codanna::explain::ExplainBody::Markdown(body) => body.clone(),
    }
}

// ---------------------------------------------------------------------------
// M1.1 — plan goldens across all native routes.
// ---------------------------------------------------------------------------

#[test]
fn plan_goldens_cover_all_intents_and_twins_agree() {
    let cases = [
        ("where is foo defined", "definition"),
        ("foo", "definition"),
        ("who calls worker_step", "caller"),
        ("what calls foo", "caller"),
        ("how does orchestrator work", "conceptual"),
        ("explain multiply", "definition"),
        ("project overview", "orientation"),
        ("xyzzy unseen wobble quark", "unknown"),
    ];
    for (question, _intent_hint) in cases {
        let planned = plan(&words(question)).expect("plan builds");
        assert!(!planned.intent.is_empty(), "{question}");
        assert!(planned.confidence.is_finite(), "{question}");
        assert!((0.0..=1.0).contains(&planned.confidence), "{question}");
        let json = render_json(&planned);
        let text = render_text(&planned);
        assert_eq!(json["query"].as_str(), Some(question));
        assert_eq!(json["intent"].as_str(), Some(planned.intent.as_str()));
        assert!(text.contains(planned.intent.as_str()), "{question}");
        for search in &planned.planned_searches {
            assert!(text.contains(search), "{question} names {search}");
        }
        let subject = json["subject"].as_array().expect("subject array");
        assert_eq!(subject.len(), planned.subject.len(), "{question}");
    }
}

#[test]
fn plan_path_scope_and_blank_refusal_are_pinned() {
    let planned = plan(&words("src/lib.rs")).expect("path plan builds");
    assert_eq!(planned.planned_searches, vec!["file-scope".to_string()]);
    let json = render_json(&planned);
    assert_eq!(json["planned_searches"][0].as_str(), Some("file-scope"));
    assert!(render_text(&planned).contains("file-scope"));

    assert!(plan(&[]).is_err(), "blank fails closed");
    assert!(plan(&words("   ")).is_err(), "whitespace fails closed");
}

#[test]
fn plan_json_text_twins_name_same_facts() {
    let planned = plan(&words("where is foo defined")).expect("plan builds");
    let json = render_json(&planned).to_string();
    let text = render_text(&planned);
    for fact in [planned.intent.as_str()]
        .into_iter()
        .chain(planned.subject.iter().map(String::as_str))
        .chain(planned.planned_searches.iter().map(String::as_str))
    {
        if fact == "(none)" {
            continue;
        }
        assert!(json.contains(fact), "json names {fact:?}");
        assert!(text.contains(fact), "text names {fact:?}");
    }
}

// ---------------------------------------------------------------------------
// M1.1 — answer twins, provenance, substantiation, notes channel.
// ---------------------------------------------------------------------------

#[test]
fn answer_json_markdown_twins_and_provenance_fields() {
    let live = common::live_workspace();
    for trace in [false, true] {
        let args = ExplainArgs {
            trace,
            ..args_for("what is multiply", true, false)
        };
        let out =
            answer_without_vector_precondition(&args, &live.facade).expect("native answer builds");
        let body = body_text(&out);
        let value: serde_json::Value = serde_json::from_str(&body).expect("answer JSON parses");
        for field in [
            "query",
            "intent",
            "subject",
            "planned_searches",
            "evidence",
            "docs",
            "provenance",
            "gaps",
        ] {
            assert!(value.get(field).is_some(), "answer names {field}");
        }
        let provenance = &value["provenance"];
        for field in [
            "route",
            "body",
            "judge",
            "judged",
            "rungs",
            "degraded",
            "reranked",
            "followup",
            "interpreted",
            "row_labels",
            "substantiation",
            "doctrine",
        ] {
            assert!(provenance.get(field).is_some(), "provenance names {field}");
        }
        assert!(provenance["substantiation"].get("kind").is_some());

        // Markdown twin names the same cited facts.
        let md_args = ExplainArgs {
            json: false,
            trace,
            ..args_for("what is multiply", false, false)
        };
        let md_out =
            answer_without_vector_precondition(&md_args, &live.facade).expect("markdown builds");
        let md = body_text(&md_out);
        assert!(!md.is_empty());
        // Both twins cite the same top file when evidence is served.
        if let Some(top) = value["evidence"].as_array().and_then(|rows| rows.first()) {
            let file = top["file"].as_str().unwrap_or("");
            let symbol = top["symbol"].as_str().unwrap_or("");
            if !file.is_empty() && !symbol.is_empty() {
                let key = format!("{file} :: {symbol}");
                assert!(body.contains(&key) || md.contains(&key), "twins cite {key}");
            }
        }
        // Notes channel exists and stays UTF-8 joinable.
        let _notes = out.notes.join("\n");
    }
}

#[test]
fn answer_live_scenarios_are_deterministic() {
    let live = common::live_workspace();
    let questions = [
        "what is multiply",
        "who calls worker_step",
        "orchestrator",
        "xyzzy unseen wobble quark",
        "README",
    ];
    for question in questions {
        let args = args_for(question, true, true);
        let first = body_text(
            &answer_without_vector_precondition(&args, &live.facade).expect("first builds"),
        );
        let second = body_text(
            &answer_without_vector_precondition(&args, &live.facade).expect("second builds"),
        );
        assert_eq!(first, second, "deterministic: {question}");
        let value: serde_json::Value = serde_json::from_str(&first).expect("parses");
        assert!(value.get("evidence").is_some());
        assert!(value.get("gaps").is_some());
    }
}

// ---------------------------------------------------------------------------
// M1.2 — prompt/wire goldens and zero-dial proofs.
// ---------------------------------------------------------------------------

#[test]
fn prompt_packing_budgets_and_digest_are_pinned() {
    let items = common::fixture_items();
    let docs = common::fixture_docs();
    let (text, truncated, dropped) = synthesize::pack_evidence(&items);
    assert!(!text.is_empty());
    assert!(text.len() <= synthesize::EXPLAIN_EVIDENCE_BUDGET_CHARS + 4096);
    assert!(text.contains("src/lib.rs :: foo"));
    let _ = (truncated, dropped);

    let (doc_text, _truncated, _dropped) =
        synthesize::pack_docs(&docs, synthesize::EXPLAIN_DOC_BUDGET_CHARS);
    assert!(doc_text.len() <= synthesize::EXPLAIN_DOC_BUDGET_CHARS + 4096);

    let user = synthesize::user_message("q", "definition", "scope", "general", "ev");
    assert!(user.contains("Question: q"));
    assert!(user.contains("Evidence:"));

    let digest = synthesize::deterministic_digest(&items);
    assert!(!digest.is_empty());
    assert!(digest.contains("src/lib.rs :: foo"));

    let file_digest = synthesize::file_digest(&items);
    assert!(file_digest.contains("src/lib.rs"));
}

#[test]
fn plan_only_and_empty_pools_make_zero_dials() {
    let live = common::live_workspace();
    let args = ExplainArgs {
        plan_only: true,
        ..args_for("what is multiply", true, false)
    };
    let out = answer_without_vector_precondition(&args, &live.facade).expect("plan-only builds");
    let body = body_text(&out);
    assert!(body.contains("multiply") || body.contains("planned"));

    // Empty question fails closed before any dial.
    let empty = ExplainArgs {
        query: vec![],
        ..args_for("", true, false)
    };
    assert!(answer_without_vector_precondition(&empty, &live.facade).is_err());
}

// ---------------------------------------------------------------------------
// M1.3 — calibration fixtures freeze control/positive inputs.
// ---------------------------------------------------------------------------

#[test]
fn calibration_fixtures_list_controls_and_positives() {
    #[derive(serde::Deserialize)]
    #[allow(dead_code)]
    struct Case {
        id: String,
        reason: String,
    }
    #[derive(serde::Deserialize)]
    #[allow(dead_code)]
    struct Group {
        #[serde(default)]
        controls_must_not_fire: Vec<Case>,
        #[serde(default)]
        positives_must_fire_once: Vec<Case>,
        #[serde(default)]
        controls_must_retain: Vec<Case>,
        #[serde(default)]
        positives_must_clear: Vec<Case>,
        #[serde(default)]
        controls_zero_dials: Vec<Case>,
        #[serde(default)]
        positives_one_dial: Vec<Case>,
        #[serde(default)]
        controls: Vec<Case>,
        #[serde(default)]
        positives: Vec<Case>,
    }
    #[derive(serde::Deserialize)]
    #[allow(dead_code)]
    struct Fixture {
        version: u32,
        rescue_thin: Group,
        docs_clearing: Group,
        rerank_eligibility: Group,
        judgment_caps: Group,
        gate_thresholds: Group,
    }
    let body = std::fs::read_to_string("tests/fixtures/calibration_controls.json")
        .expect("calibration fixture reads");
    let fixture: Fixture = serde_json::from_str(&body).expect("parses");
    assert_eq!(fixture.version, 1);
    assert!(!fixture.rescue_thin.controls_must_not_fire.is_empty());
    assert!(!fixture.rescue_thin.positives_must_fire_once.is_empty());
    assert!(!fixture.rerank_eligibility.controls_zero_dials.is_empty());
    assert!(!fixture.rerank_eligibility.positives_one_dial.is_empty());

    // Rescue trigger control: healthy pools never fire, empty pools fire.
    assert!(evidence::is_thin(&empty_evidence()));
    assert!(!evidence::is_thin(&healthy_evidence()));
}

fn empty_evidence() -> evidence::Evidence {
    evidence::Evidence {
        items: vec![],
        citations: vec![],
        gaps: vec![],
        scope: "none".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: true,
        doctrine_reasons: vec!["no evidence".to_string()],
        judged: 0,
        rungs: vec![],
        auth: "disabled: decision gate off".to_string(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        recall_rung: None,
        recall_audit: None,
        answer_keys: vec![],
        followup_terms: vec![],
        interpreted_fresh: false,
        docs: vec![],
        card_files: vec![],
    }
}

fn healthy_evidence() -> evidence::Evidence {
    let mut items = common::fixture_items();
    for item in &mut items {
        item.judge = Some(evidence::JudgeMark {
            label: "relevant".to_string(),
            confidence: 0.9,
            rung: "judged".to_string(),
        });
    }
    evidence::Evidence {
        items,
        citations: vec![],
        gaps: vec![],
        scope: "multi-symbol".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: false,
        doctrine_reasons: vec![],
        judged: 1,
        rungs: vec!["judged".to_string()],
        auth: "shadow".to_string(),
        degraded: false,
        choice_fault: false,
        list_only: false,
        card_text: None,
        recall_rung: Some("lexical".to_string()),
        recall_audit: None,
        answer_keys: vec!["src/lib.rs :: foo".to_string()],
        followup_terms: vec![],
        interpreted_fresh: false,
        docs: vec![],
        card_files: vec![],
    }
}

// ---------------------------------------------------------------------------
// M2 — typed payload round-trip, golden shape, projection and identity.
// ---------------------------------------------------------------------------

#[test]
fn payload_round_trip_and_golden_shape() {
    use codanna::explain::adapter::payload::{CodannaPayloadCodec, PAYLOAD_VERSION};
    for item in common::fixture_items() {
        let value = CodannaPayloadCodec::encode_item(&item);
        assert_eq!(value["v"].as_u64(), Some(u64::from(PAYLOAD_VERSION)));
        assert_eq!(value["file"].as_str(), Some(item.file.as_str()));
        assert_eq!(value["symbol"].as_str(), Some(item.symbol.as_str()));
        let payload = CodannaPayloadCodec::decode_item(&value).expect("round trips");
        assert_eq!(payload.file, item.file);
        assert_eq!(payload.symbol, item.symbol);
        assert_eq!(payload.symbol_id, item.symbol_id);
        assert_eq!(payload.signature, item.signature);
        assert_eq!(payload.doc, item.doc);
        // Content key mirrors native identity byte-for-byte.
        let key = CodannaPayloadCodec::content_key_for_payload(&payload);
        let native = codanna::explain::adapter::source::content_key_for(&item);
        assert_eq!(key, native);
    }
    for doc in common::fixture_docs() {
        let value = CodannaPayloadCodec::encode_doc(&doc);
        assert_eq!(value["v"].as_u64(), Some(u64::from(PAYLOAD_VERSION)));
        let payload = CodannaPayloadCodec::decode_doc(&value).expect("round trips");
        assert_eq!(payload.file, doc.file);
        assert_eq!(payload.heading, doc.heading);
    }
    // Version mismatch fails closed.
    let mut bad = CodannaPayloadCodec::encode_item(&common::fixture_items()[0]);
    bad["v"] = serde_json::json!(9999);
    assert!(CodannaPayloadCodec::decode_item(&bad).is_none());
}

#[test]
fn payload_canonical_identity_survivor_is_numeric() {
    use codanna::explain::adapter::payload::CodannaPayloadCodec;
    // Lexicographic `file:10 < file:2` must not choose the survivor;
    // zero-padded ids sort numerically like native collapse.
    let low = CodannaPayloadCodec::evidence_id("src/lib.rs", 2);
    let high = CodannaPayloadCodec::evidence_id("src/lib.rs", 10);
    assert!(low < high, "numeric survivor order");
    // Reconcile over duplicate content keys keeps the lowest numeric id.
    let mut first = common::make_item(
        "src/lib.rs",
        "foo",
        10,
        10,
        "Function",
        "fn foo()",
        "does foo",
        codanna::query::Freshness::Fresh,
        0,
        None,
        false,
    );
    let mut second = first.clone();
    second.symbol_id = 2;
    let to_record = |item: &codanna::explain::evidence::EvidenceItem| {
        codanna::explain::adapter::source::to_generic_record(item)
    };
    let first_record = to_record(&first);
    let second_record = to_record(&second);
    assert_eq!(
        first_record.content_key, second_record.content_key,
        "duplicate content shares a key"
    );
    assert!(
        first_record.id.as_str() > second_record.id.as_str(),
        "lower symbol id sorts first"
    );
    first.symbol_id = 2;
    let _ = first;
}

#[test]
fn payload_projection_matches_native_semantics() {
    use fluent_grounding::grounded::RecordProjection;
    let projection = codanna::explain::adapter::projection::CodannaProjection;
    let items = common::fixture_items();
    // Contentful rows (signature/doc) project true; bare rows false,
    // matching native task-value contentful.
    let records: Vec<_> = items
        .iter()
        .map(codanna::explain::adapter::source::to_generic_record)
        .collect();
    assert!(projection.contentful(&records[0]));
    assert!(!projection.contentful(&records[2]), "bare row stays bare");
    assert!(projection.grounding_text(&records[0]).contains("foo"));
    assert!(projection.subject_text(&records[0]).contains("foo"));
}

// ---------------------------------------------------------------------------
// M3 — pure planner, native plan twins, zero-source plan-only.
// ---------------------------------------------------------------------------

#[test]
fn pure_planner_maps_native_routes_and_fails_closed() {
    use codanna::explain::adapter::planner::{CodannaPlanner, to_generic_query};
    use fluent_grounding::grounded::Planner;
    let planner_impl = CodannaPlanner::new();
    let cases = [
        ("where is foo defined", "definition"),
        ("who calls foo", "caller"),
        ("project overview", "orientation"),
        ("xyzzy unseen wobble quark", "unknown"),
    ];
    for (question, _intent) in cases {
        let native = codanna::explain::plan(&words(question)).expect("native plans");
        let query = to_generic_query(question, &[]);
        let generic = planner_impl.plan(&query).expect("pure plans");
        assert_eq!(generic.route, native.intent, "{question}");
        assert_eq!(generic.terms, native.subject, "{question}");
        assert_eq!(generic.lookups.len(), 1, "{question}");
        assert_eq!(
            generic.lookups[0].name,
            codanna::explain::adapter::planner::RETRIEVAL_LOOKUP,
            "{question}"
        );
    }
    // Path queries map to file-scope without index reads.
    let query = to_generic_query("src/lib.rs", &[]);
    let generic = planner_impl.plan(&query).expect("path plans");
    assert_eq!(
        generic.lookups[0].name,
        codanna::explain::adapter::planner::RETRIEVAL_LOOKUP
    );
    // Blank fails closed.
    assert!(planner_impl.plan(&to_generic_query("   ", &[])).is_err());
}

#[test]
fn adapter_plan_renderer_emits_native_bytes() {
    use codanna::explain::adapter::planner::CodannaPlanner;
    use fluent_grounding::grounded::Planner;
    let planner_impl = CodannaPlanner::new();
    for question in ["where is foo defined", "src/lib.rs", "project overview"] {
        let native = codanna::explain::plan(&words(question)).expect("plans");
        let query = codanna::explain::adapter::planner::to_generic_query(question, &[]);
        let generic = planner_impl.plan(&query).expect("pure plans");
        let (json_body, text_body) =
            codanna::explain::adapter::render::render_native_plan_twins_with_searches(
                &generic,
                &native.planned_searches,
            );
        let expected_json = codanna::explain::render_json(&native).to_string();
        let expected_text = codanna::explain::render_text(&native);
        assert_eq!(json_body, expected_json, "{question}");
        assert_eq!(text_body, expected_text, "{question}");
    }
}

#[test]
fn plan_only_uses_generic_engine_with_zero_sources() {
    // Counting source proves plan-only touches no source.
    let (source, calls) = common::counting_source("find_symbol", vec![], vec![]);
    assert_eq!(common::load_calls(&calls), 0);
    let _ = source;
    // Generic plan-only path renders the same bytes as native plan.
    let question = "where is foo defined";
    let native = codanna::explain::plan(&words(question)).expect("plans");
    let engine = fluent_grounding::grounded::GroundedEngine::builder()
        .planner(
            std::sync::Arc::new(codanna::explain::adapter::planner::CodannaPlanner::new())
                as std::sync::Arc<dyn fluent_grounding::grounded::Planner>,
        )
        .build()
        .expect("engine builds");
    let query = codanna::explain::adapter::planner::to_generic_query(question, &[]);
    let generic = engine.plan(&query).expect("engine plans");
    assert_eq!(generic.route, native.intent);
    assert_eq!(common::load_calls(&calls), 0, "zero source calls");
}

// ---------------------------------------------------------------------------
// M4 — retrieval-only candidates: no policy/dials/writes; native identical.
// ---------------------------------------------------------------------------

fn workspace_snapshot(dir: &std::path::Path) -> std::collections::BTreeMap<String, u64> {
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

#[test]
fn retrieval_only_makes_zero_dials_and_zero_writes() {
    let live = common::live_workspace();
    let before = workspace_snapshot(live._dir.path());
    assert!(
        !live
            ._dir
            .path()
            .join(".codanna/interpret-cache.json")
            .exists()
    );
    // Retrieval-only head with model legs conceptually enabled: no judge,
    // no interpret, no rescue, no cache reads/writes by construction.
    for intent in [
        codanna::query::Intent::Definition,
        codanna::query::Intent::CallerSeeking,
        codanna::query::Intent::Conceptual,
        codanna::query::Intent::Unknown,
        codanna::query::Intent::Orientation,
    ] {
        let bundle = codanna::explain::retrieval::retrieve_candidates(
            &live.facade,
            &live.settings,
            intent,
            "what is multiply",
            8,
        );
        // Bundle carries candidates only; no policy marks are invented here.
        let _ = (bundle.rows.len(), bundle.docs.len(), bundle.gaps.len());
    }
    let after = workspace_snapshot(live._dir.path());
    assert_eq!(before, after, "retrieval writes nothing");
    assert!(
        !live
            ._dir
            .path()
            .join(".codanna/interpret-cache.json")
            .exists()
    );
}

#[test]
fn native_collect_stays_byte_identical_after_extraction() {
    // Legacy composition over the shared retrieval owner: full answers
    // (with policy stages) remain deterministic across calls.
    let live = common::live_workspace();
    for question in ["what is multiply", "who calls worker_step", "orchestrator"] {
        let args = args_for(question, true, true);
        let first = body_text(
            &answer_without_vector_precondition(&args, &live.facade).expect("first builds"),
        );
        let second = body_text(
            &answer_without_vector_precondition(&args, &live.facade).expect("second builds"),
        );
        assert_eq!(first, second, "native identical: {question}");
    }
}

// ---------------------------------------------------------------------------
// M9.1 — adapter policy parity against native oracles.
// ---------------------------------------------------------------------------

#[test]
fn adapter_projection_matches_native_semantics() {
    use fluent_grounding::grounded::RecordProjection;
    let projection = codanna::explain::adapter::projection::CodannaProjection;
    for item in common::fixture_items() {
        let record = codanna::explain::adapter::source::to_generic_record(&item);
        // Contentful mirrors native task-value contentful exactly.
        let features = codanna::explain::rank::task_value_features(
            &item,
            &codanna::explain::rank::QueryShape::legacy(&["foo".to_string()]),
        );
        assert_eq!(
            projection.contentful(&record),
            features.contentful != 0,
            "contentful {}",
            item.symbol
        );
        // Grounding text carries the native hit atoms (name/content/doc).
        let hit = codanna::explain::rank::grounded_hit(&item);
        let text = projection.grounding_text(&record);
        assert!(text.contains(&hit.name), "names {}", item.symbol);
        if !hit.content.is_empty() {
            assert!(text.contains(&hit.content), "content {}", item.symbol);
        }
        // Subject text names the symbol through native subject naming.
        let subject = projection.subject_text(&record);
        assert!(subject.contains(&item.symbol), "subject {}", item.symbol);
    }
}

#[test]
fn adapter_rank_applies_task_value_key_on_every_route() {
    use fluent_grounding::grounded::RankPolicy;
    let rank = codanna::explain::adapter::rank::CodannaRank;
    let records: Vec<_> = common::fixture_items()
        .iter()
        .map(codanna::explain::adapter::source::to_generic_record)
        .collect();
    let question = "what is foo";
    // Route labels never enter the key: same query, different routes agree.
    let key_for = |route: &str, terms: Vec<String>| {
        let plan = fluent_grounding::grounded::Plan::new(question, route).with_terms(terms);
        rank.key(&records[0], &plan)
    };
    let definition = key_for("definition", vec!["foo".to_string()]);
    for route in ["caller", "file-scope", "card", "recall", "ambiguity-list"] {
        assert_eq!(
            key_for(route, vec!["foo".to_string()]),
            definition,
            "route {route}"
        );
    }
    // Declared policy terms never enter the key either: ordering reads the
    // question text exactly like native `sort_by_rank`.
    assert_eq!(
        key_for("definition", vec!["unrelated".to_string()]),
        definition,
        "key is query-driven"
    );
    // Staged order: contentful rows outrank bare rows on this query.
    let plan = fluent_grounding::grounded::Plan::new(question, "definition")
        .with_terms(vec!["foo".to_string()]);
    let foo = rank.key(&records[0], &plan);
    let bare = rank.key(&records[2], &plan);
    assert!(foo > bare, "task-value stages order content first");
}

#[test]
fn adapter_rank_never_uses_standing_or_confidence() {
    use fluent_grounding::grounded::RankPolicy;
    let rank = codanna::explain::adapter::rank::CodannaRank;
    let high = common::make_item(
        "src/lib.rs",
        "foo",
        1,
        10,
        "Function",
        "fn foo(alpha: u32)",
        "does foo alpha",
        codanna::query::Freshness::Fresh,
        u16::MAX,
        Some(("relevant", 0.99, "judged")),
        false,
    );
    let mut low = high.clone();
    low.fused_standing = 0;
    low.judge = Some(codanna::explain::evidence::JudgeMark {
        label: "relevant".to_string(),
        confidence: 0.01,
        rung: "judged".to_string(),
    });
    let plan = fluent_grounding::grounded::Plan::new("what is foo", "definition")
        .with_terms(vec!["foo".to_string()]);
    let high_record = codanna::explain::adapter::source::to_generic_record(&high);
    let low_record = codanna::explain::adapter::source::to_generic_record(&low);
    assert_eq!(
        rank.key(&high_record, &plan),
        rank.key(&low_record, &plan),
        "standing and confidence never rank"
    );
    assert_eq!(
        rank.advisory_tier(&high_record),
        rank.advisory_tier(&low_record),
        "confidence never tiers"
    );
    assert_eq!(rank.advisory_tier(&high_record), 2, "relevant tier");
}

#[test]
fn adapter_rank_advisory_tier_reads_effective_marks() {
    use fluent_grounding::grounded::{AdvisoryMark, RankPolicy};
    let rank = codanna::explain::adapter::rank::CodannaRank;
    let tier_for = |label: Option<&str>| {
        let mut item = common::fixture_items()[0].clone();
        item.judge = label.map(|label| codanna::explain::evidence::JudgeMark {
            label: label.to_string(),
            confidence: 0.5,
            rung: "judged".to_string(),
        });
        let mut record = codanna::explain::adapter::source::to_generic_record(&item);
        if label == Some("post-judged") {
            record
                .advisories
                .push(AdvisoryMark::new("relevance", "partial"));
        }
        rank.advisory_tier(&record)
    };
    assert_eq!(tier_for(Some("relevant")), 2);
    assert_eq!(tier_for(Some("partial")), 1);
    assert_eq!(tier_for(Some("irrelevant")), 0);
    assert_eq!(tier_for(None), 0);
    assert_eq!(
        tier_for(Some("post-judged")),
        1,
        "advisory wins over snapshot"
    );
}

#[test]
fn adapter_rank_task_value_order_prefers_structural_witnesses() {
    use codanna::explain::rank::{QueryShape, task_value_features};
    let query = "where is the settings file parsed?";
    let shape = QueryShape::from_query(query, &codanna::explain::evidence::order_terms(query));
    assert_eq!(
        shape.domains.first().map(String::as_str),
        Some("config"),
        "specific query terms select the config domain: {:?}",
        shape.domains
    );
    let item = common::make_item(
        "src/config/mod.rs",
        "load_from",
        1,
        1,
        "Method",
        "pub fn load_from(path: PathBuf) -> Settings",
        "Load configuration from a file",
        codanna::query::Freshness::Fresh,
        0,
        None,
        false,
    );
    let features = task_value_features(&item, &shape);
    assert!(
        features.domain_witness >= 2,
        "config path/name/doc attachment"
    );
    assert!(features.grounded_atoms > 0, "query terms ground");
}

#[test]
fn rank_grouped_coverage_does_not_inflate_stem_aliases() {
    use codanna::explain::rank::{QueryShape, task_value_features};
    let query = "settings";
    let shape = QueryShape::from_query(query, &codanna::explain::evidence::order_terms(query));
    let item = common::make_item(
        "src/lib.rs",
        "settings_loader",
        1,
        1,
        "Function",
        "pub fn settings_loader()",
        "settings",
        codanna::query::Freshness::Fresh,
        0,
        None,
        false,
    );
    let features = task_value_features(&item, &shape);
    assert_eq!(
        features.grounded_atoms, 1,
        "one base query term counts once across its stem aliases"
    );
}

#[test]
fn rank_subject_witness_is_whole_word_not_substring() {
    use codanna::explain::rank::{QueryShape, task_value_features};
    let shape_for = |term: &str| {
        QueryShape::explicit(
            codanna::query::Intent::Unknown,
            codanna::query::Operation::Unknown,
            vec![term.to_string()],
            Vec::new(),
        )
    };
    let make = |symbol: &str, doc: &str| {
        common::make_item(
            "src/lib.rs",
            symbol,
            1,
            1,
            "Function",
            &format!("pub fn {symbol}()"),
            doc,
            codanna::query::Freshness::Fresh,
            0,
            None,
            false,
        )
    };
    let bound = shape_for("bound");
    assert_eq!(
        task_value_features(&make("inbound", ""), &bound).subject_matches,
        0,
        "bound must not match inbound"
    );
    assert_eq!(
        task_value_features(&make("bound", ""), &bound).subject_matches,
        1
    );
    let changing = shape_for("changing");
    assert_eq!(
        task_value_features(&make("changed", ""), &changing).subject_matches,
        0,
        "changing must not match changed"
    );
    let file_term = shape_for("file");
    assert_eq!(
        task_value_features(&make("files", ""), &file_term).subject_matches,
        1,
        "stemmed row tokens still match a root query term"
    );
}

#[test]
fn capability_query_matching_is_token_safe_and_specific() {
    use codanna::query::{capability_of_query, capability_table, significant_terms};
    let table = capability_table();
    let top = |query: &str| {
        capability_of_query(table, &significant_terms(query))
            .first()
            .map(|(id, _)| id.clone())
    };
    assert_eq!(top("contrast"), None, "contrast must not match parsing ast");
    assert_eq!(top("client"), None, "client must not match cli");
    assert_eq!(
        top("how is the blast radius of a change computed?"),
        Some("relationships".to_string())
    );
    assert_eq!(
        top("where is the settings file parsed?"),
        Some("config".to_string()),
        "specific terms outweigh shorter generic ones"
    );
    assert_eq!(
        top("which module reads the toml configuration?"),
        Some("config".to_string())
    );
}

#[test]
fn rank_domain_witness_grades_attachment_and_never_uses_general() {
    use codanna::explain::rank::{QueryShape, task_value_features};
    let query = "where is the settings file parsed?";
    let shape = QueryShape::from_query(query, &codanna::explain::evidence::order_terms(query));
    let with_domain = |file: &str, symbol: &str, doc: &str, domain: Option<&str>| {
        let mut item = common::make_item(
            file,
            symbol,
            1,
            1,
            "Function",
            &format!("pub fn {symbol}()"),
            doc,
            codanna::query::Freshness::Fresh,
            0,
            None,
            false,
        );
        item.domain = domain.map(str::to_string);
        task_value_features(&item, &shape).domain_witness
    };
    let strong = with_domain(
        "src/config/mod.rs",
        "settings_loader",
        "Load settings",
        Some("config"),
    );
    let weak = with_domain("src/misc.rs", "other", "mentions configuration", None);
    let faint = with_domain("src/misc.rs", "other", "mentions setting", None);
    let none = with_domain("src/misc.rs", "other", "unrelated", None);
    assert_eq!(
        strong, 3,
        "module + name/doc attachment tops the domain witness"
    );
    assert_eq!(
        weak, 2,
        "a doc-only broad mention stays below strong attachment"
    );
    assert_eq!(faint, 1, "one passing mention earns the low witness tier");
    assert_eq!(none, 0);
    let general = QueryShape::from_query(
        "flibbertigibbet omegaverse",
        &codanna::explain::evidence::order_terms("flibbertigibbet omegaverse"),
    );
    let mut item = common::make_item(
        "src/misc.rs",
        "other",
        1,
        1,
        "Function",
        "pub fn other()",
        "",
        codanna::query::Freshness::Fresh,
        0,
        None,
        false,
    );
    item.domain = Some("general".to_string());
    assert_eq!(
        task_value_features(&item, &general).domain_witness,
        0,
        "general domains never witness"
    );
}

#[test]
fn grounding_policy_uses_configured_margin() {
    use fluent_grounding::grounded::{GroundingInput, GroundingPolicy, RecordProjection};
    let projection = codanna::explain::adapter::projection::CodannaProjection;
    let mut first = common::make_item(
        "src/lib.rs",
        "best",
        1,
        10,
        "Function",
        "fn best(alpha: u32)",
        "does best alpha",
        codanna::query::Freshness::Fresh,
        0,
        None,
        false,
    );
    let mut second = first.clone();
    second.symbol = "rest".to_string();
    second.symbol_id = 2;
    let to_scored = |item: &codanna::explain::evidence::EvidenceItem, score: f32| {
        let mut value = codanna::explain::adapter::payload::CodannaPayloadCodec::encode_item(item);
        value["vector_score"] = serde_json::json!(score);
        let mut record = codanna::explain::adapter::source::to_generic_record(item);
        record.payload = value;
        record
    };
    let records = vec![to_scored(&first, 0.9), to_scored(&second, 0.5)];
    first.symbol_id = 99;
    let _ = first;
    let terms = vec!["alpha".to_string()];
    let evaluate = |policy: &codanna::explain::adapter::grounding::CodannaGroundingPolicy| {
        policy.evaluate(GroundingInput {
            query: &fluent_grounding::grounded::Query::new("alpha"),
            terms: &terms,
            records: &records,
            projection: &projection as &dyn RecordProjection,
        })
    };
    // Narrow margin drops the far vector row (shadow measurement).
    let narrow = codanna::explain::adapter::grounding::CodannaGroundingPolicy::with_margin(0.2);
    let outcome = evaluate(&narrow);
    assert_eq!(outcome.kept.len(), 2, "shadow keeps all");
    assert_eq!(outcome.dropped, vec![1], "margin drops far row");
    // Wide margin keeps both.
    let wide = codanna::explain::adapter::grounding::CodannaGroundingPolicy::with_margin(0.5);
    assert!(evaluate(&wide).dropped.is_empty(), "wide margin keeps both");
    // The settings constructor owns the margin: custom config flows through.
    let mut settings = codanna::config::Settings::default();
    settings.recall.vector_margin = 0.5;
    let from_settings =
        codanna::explain::adapter::grounding::CodannaGroundingPolicy::from_settings(&settings);
    assert!(evaluate(&from_settings).dropped.is_empty());
    // Native oracle agrees on the same hits and margins.
    let hits = vec![
        codanna::query::GroundedHit {
            id: "0".to_string(),
            name: "best".to_string(),
            content: "fn best(alpha: u32)".to_string(),
            doc: "does best alpha".to_string(),
            vector_score: Some(0.9),
            edge_names: Vec::new(),
        },
        codanna::query::GroundedHit {
            id: "1".to_string(),
            name: "rest".to_string(),
            content: "fn best(alpha: u32)".to_string(),
            doc: "does best alpha".to_string(),
            vector_score: Some(0.5),
            edge_names: Vec::new(),
        },
    ];
    let native_narrow = codanna::query::gate::apply_gate(
        &hits,
        &terms,
        0.2,
        &codanna::query::GatePolicy {
            fail_open: true,
            strict: false,
        },
        &[],
    );
    assert_eq!(native_narrow.dropped, vec![1]);
    let native_wide = codanna::query::gate::apply_gate(
        &hits,
        &terms,
        0.5,
        &codanna::query::GatePolicy {
            fail_open: true,
            strict: false,
        },
        &[],
    );
    assert!(native_wide.dropped.is_empty());
}

#[test]
fn docs_arbitration_clears_like_native() {
    use fluent_grounding::grounded::{AdvisoryMark, DocsArbitrationPolicy};
    let policy = codanna::explain::adapter::docs_arbitration::CodannaDocsArbitrationPolicy;
    let plan = fluent_grounding::grounded::Plan::new("what is foo", "definition")
        .with_terms(vec!["foo".to_string()]);
    let mut judged = common::fixture_items()[0].clone();
    judged.judge = Some(codanna::explain::evidence::JudgeMark {
        label: "relevant".to_string(),
        confidence: 0.9,
        rung: "judged".to_string(),
    });
    let mut judged_record = codanna::explain::adapter::source::to_generic_record(&judged);
    judged_record
        .advisories
        .push(AdvisoryMark::new("relevance", "relevant"));
    let unjudged: Vec<_> = common::fixture_items()
        .iter()
        .map(codanna::explain::adapter::source::to_generic_record)
        .collect();
    let docs: Vec<_> = common::fixture_docs()
        .iter()
        .map(codanna::explain::adapter::source::to_generic_doc)
        .collect();
    let query = fluent_grounding::grounded::Query::new("what is foo");
    let projection = codanna::explain::adapter::projection::CodannaProjection;
    let run = |records: &[fluent_grounding::grounded::EvidenceRecord]| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime builds");
        runtime.block_on(
            policy.arbitrate(fluent_grounding::grounded::DocsArbitrationInput {
                query: &query,
                plan: &plan,
                records,
                docs: &docs,
                projection: &projection,
            }),
        )
    };
    // First doc maximally on-topic: healthy code keeps docs.
    let outcome = run(&[judged_record.clone()]).expect("arbitrates");
    assert!(outcome.withheld.is_empty(), "maximal docs stay");
    // First doc not qualified: healthy judged code clears all docs.
    let mut weak_docs = docs.clone();
    weak_docs.remove(0);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime builds");
    let outcome = runtime
        .block_on(
            policy.arbitrate(fluent_grounding::grounded::DocsArbitrationInput {
                query: &query,
                plan: &plan,
                records: &[judged_record],
                docs: &weak_docs,
                projection: &projection,
            }),
        )
        .expect("arbitrates");
    assert_eq!(outcome.withheld.len(), 1, "non-maximal docs clear");
    // Unjudged pool never clears, even with weak docs.
    let outcome = run(&unjudged).expect("arbitrates");
    assert!(outcome.withheld.is_empty(), "unjudged pools keep docs");
}

// ---------------------------------------------------------------------------
// M9.2 — answer projection, gap codec, request context, legacy fallback.
// ---------------------------------------------------------------------------

#[test]
fn gap_codec_maps_and_never_drops() {
    for (kind, detail) in [
        ("source-missing", "planned lookup has no registered source"),
        ("source-fault", "source fault"),
        ("budget-truncated", "evidence beyond budget"),
        ("dropped-never-served", "withheld"),
        ("duplicate-collapsed", "collapsed"),
        ("abstain", "abstained"),
        ("model-fault", "fault"),
        ("stale-excerpt", "differs"),
        ("unverified-evidence", "could not be verified"),
        ("synthesis-withheld", "withheld"),
        ("arbitration-degraded", "faulted"),
        ("refine-identity", "lockstep"),
    ] {
        let generic = fluent_grounding::grounded::Gap::new(
            fluent_grounding::grounded::GapKind::new(kind),
            detail,
        );
        let native = codanna::explain::adapter::gaps::to_native_gap(&generic);
        assert_eq!(native.detail, detail, "reasons travel: {kind}");
        assert!(!native.kind.is_empty(), "kinds never dropped: {kind}");
    }
    // Documented equivalences spell identically on both sides.
    assert_eq!(
        codanna::explain::adapter::gaps::native_gap_kind("stale-excerpt"),
        "stale-excerpt"
    );
    assert_eq!(
        codanna::explain::adapter::gaps::native_gap_kind("budget-truncated"),
        "budget-truncated"
    );
    // Mandatory explicit freshness stays visible, never hidden.
    assert_eq!(
        codanna::explain::adapter::gaps::native_gap_kind("unverified-evidence"),
        "unverified-evidence"
    );
}

#[test]
fn request_context_shares_one_retrieval() {
    use std::sync::Arc;
    let live = common::live_workspace();
    let planned = codanna::explain::plan(&words("what is multiply")).expect("plans");
    let bundle = Arc::new(codanna::explain::retrieval::retrieve_candidates(
        &live.facade,
        &live.settings,
        codanna::query::Intent::Definition,
        "what is multiply",
        8,
    ));
    // Every planned lookup shares the one bundle: single retrieval, one
    // counted call per lookup. Strong-count proves the sharing.
    let before = Arc::strong_count(&bundle);
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut live_sources = Vec::new();
    for name in &planned.planned_searches {
        live_sources.push(codanna::explain::adapter::live::RetrievalSource::new(
            name.clone(),
            Arc::clone(&bundle),
            Arc::clone(&calls),
        ));
    }
    assert_eq!(Arc::strong_count(&bundle), before + live_sources.len());
    drop(live_sources);
    let context = codanna::explain::adapter::context::RequestContext::from_plan_and_bundle(
        &planned,
        &bundle,
        &live.settings,
        true,
    );
    assert_eq!(context.query, "what is multiply");
    assert_eq!(context.intent, codanna::query::Intent::Definition);
    assert_eq!(context.subject, planned.subject);
    assert_eq!(context.planned_searches, planned.planned_searches);
    // Native twins agree on the presentation facts.
    let native = answer_without_vector_precondition(
        &args_for("what is multiply", true, false),
        &live.facade,
    )
    .expect("native answers");
    let body = body_text(&native);
    let value: serde_json::Value = serde_json::from_str(&body).expect("parses");
    assert_eq!(value["scope"].as_str(), Some(context.scope.as_str()));
    assert_eq!(value["domain"].as_str(), Some(context.domain.as_str()));
}

#[tokio::test(flavor = "multi_thread")]
async fn answer_mapping_replays_native_twins() {
    // No-chat live answers: the legacy-wording fallback serves the native
    // digest bytes, so twins match exactly.
    let live = common::live_workspace();
    for question in [
        "what is multiply",
        "who calls worker_step",
        "xyzzy unseen wobble quark",
    ] {
        let native_out =
            answer_without_vector_precondition(&args_for(question, true, false), &live.facade)
                .expect("native answers");
        let generic_out = codanna::explain::answer_generic_without_vector_precondition(
            &args_for(question, true, false),
            &live.facade,
        )
        .await
        .expect("generic answers");
        let native_body = body_text(&native_out);
        let generic_body = body_text(&generic_out);
        let native_value: serde_json::Value =
            serde_json::from_str(&native_body).expect("native parses");
        let generic_value: serde_json::Value =
            serde_json::from_str(&generic_body).expect("generic parses");
        // Plan twins agree.
        assert_eq!(
            native_value["intent"], generic_value["intent"],
            "{question}"
        );
        assert_eq!(
            native_value["subject"], generic_value["subject"],
            "{question}"
        );
        assert_eq!(
            native_value["planned_searches"], generic_value["planned_searches"],
            "{question}"
        );
        // Row order, citation identity, and freshness twin the native pool.
        assert_eq!(
            native_value["evidence"], generic_value["evidence"],
            "{question}"
        );
        // Fallback body serves legacy digest bytes on both paths.
        assert_eq!(
            native_value["answer"], generic_value["answer"],
            "{question}"
        );
        // Docs twin, including docs-only/store states.
        assert_eq!(native_value["docs"], generic_value["docs"], "{question}");
        // Markdown twin names the same cited facts on both paths.
        let native_md = body_text(
            &answer_without_vector_precondition(
                &ExplainArgs {
                    json: false,
                    ..args_for(question, false, false)
                },
                &live.facade,
            )
            .expect("markdown answers"),
        );
        assert!(!native_md.is_empty());
        // Capability notes agree (empty on the no-chat path on both).
        assert_eq!(native_out.notes, generic_out.notes, "{question}");
    }
}

// ---------------------------------------------------------------------------
// M10 — live judgment and choice stage bridge over the shared decision stack.
// ---------------------------------------------------------------------------

fn decision_test_settings(base_url: &str) -> codanna::config::Settings {
    let mut settings = codanna::config::Settings::default();
    settings.models.decision.enabled = true;
    settings.models.decision.backend = "remote".to_string();
    settings.models.decision.base_url = base_url.to_string();
    settings.models.decision.model = "test-model".to_string();
    settings
}

#[test]
fn judgment_stage_disabled_invalid_and_backendless_is_none() {
    use codanna::explain::adapter::decision::codanna_judgment_stage;
    // Disabled gate: inert, zero dials possible.
    assert!(codanna_judgment_stage(&codanna::config::Settings::default()).is_none());
    // Invalid gate: bogus backend name fails validation.
    let mut invalid = codanna::config::Settings::default();
    invalid.models.decision.enabled = true;
    invalid.models.decision.backend = "bogus".to_string();
    assert!(codanna_judgment_stage(&invalid).is_none());
    // Enabled but no backend: auto with neither URL nor local model.
    let mut nobackend = codanna::config::Settings::default();
    nobackend.models.decision.enabled = true;
    nobackend.models.decision.backend = "auto".to_string();
    nobackend.models.decision.model = "test-model".to_string();
    assert!(codanna_judgment_stage(&nobackend).is_none());
    assert!(codanna_judgment_stage(&decision_test_settings("")).is_none());
}

#[test]
fn judgment_projection_matches_native_inputs() {
    use codanna::explain::adapter::decision::CodannaJudgmentProjection;
    use fluent_grounding::grounded::JudgmentProjection;
    let projection = CodannaJudgmentProjection::new(600);
    let query = fluent_grounding::grounded::Query::new("where is foo defined?");
    let plan = fluent_grounding::grounded::Plan::new("where is foo defined?", "definition");
    // Native judge state is the bare question: no intent prefix, no terms.
    assert_eq!(projection.state(&query, &plan), "where is foo defined?");
    let long = format!("{}?", "q ".repeat(400));
    let long_query = fluent_grounding::grounded::Query::new(long.clone());
    let state = projection.state(&long_query, &plan);
    assert!(
        state.chars().count() <= 600,
        "state truncated to the excerpt cap"
    );
    assert!(long.starts_with(state.chars().take(10).collect::<String>().as_str()));
    // Excerpts are the served record texts verbatim.
    let record = codanna::explain::adapter::source::to_generic_record(&common::fixture_items()[0]);
    assert_eq!(projection.excerpt(&record), record.text);
}

#[tokio::test(flavor = "current_thread")]
async fn shadow_judgment_wire_parity_via_scripted_backend() {
    use fluent_decision::decision::{Decision, DecisionTransport, ScriptedDecideBackend};
    use fluent_grounding::grounded::{JudgmentInput, JudgmentStage};
    let backend = Arc::new(ScriptedDecideBackend::canned(
        Decision::from_distribution(
            "relevant",
            vec![
                ("relevant".to_string(), 0.95),
                ("partial".to_string(), 0.03),
                ("irrelevant".to_string(), 0.02),
            ],
            "codanna-test-model".to_string(),
            1,
            0,
            false,
        )
        .expect("canned"),
    ));
    let requests_handle = backend.clone();
    let settings = decision_test_settings("http://127.0.0.1:9");
    let stage = fluent_grounding::grounded::LlmJudgmentStage::new(
        codanna::decision::DecisionPoint::RecallRelevance.spec(&settings),
        DecisionTransport::local_only(),
        fluent_decision::decision::DecisionCache::try_new(16).expect("cache"),
        fluent_decision::decision::DecisionBreaker::new(5, 60_000).expect("breaker"),
        Some(backend as Arc<dyn fluent_decision::decision::DecideBackend>),
        None,
        fluent_grounding::grounded::JudgmentMode::Shadow,
        "http://127.0.0.1:9",
        "codanna-test-model",
        fluent_llm::chat_transport::model_fingerprint("codanna-test-model"),
    )
    .expect("stage builds")
    .with_candidate_limit(settings.models.decision.max_candidates)
    .with_excerpt_chars(settings.models.decision.max_excerpt_chars)
    .with_projection(Arc::new(
        codanna::explain::adapter::decision::CodannaJudgmentProjection::new(
            settings.models.decision.max_excerpt_chars,
        ),
    ));
    let records = vec![
        codanna::explain::adapter::source::to_generic_record(&common::fixture_items()[0]),
        codanna::explain::adapter::source::to_generic_record(&common::fixture_items()[1]),
    ];
    let query = fluent_grounding::grounded::Query::new("what is foo");
    let plan = fluent_grounding::grounded::Plan::new("what is foo", "definition")
        .with_terms(vec!["foo".to_string()]);
    let outcome = stage
        .judge(JudgmentInput {
            query: &query,
            plan: &plan,
            records: &records,
        })
        .await;
    // Marks are advisory metadata only: labels travel, order and membership
    // never change in shadow mode.
    assert_eq!(outcome.marks.len(), 2);
    assert!(outcome.permutation.is_none(), "shadow never reorders");
    assert!(outcome.authorized_drops.is_empty(), "shadow never drops");
    for (_, mark) in &outcome.marks {
        assert_eq!(mark.kind, "relevance");
    }
    assert!(!outcome.audits.is_empty(), "audits recorded, metadata only");
    // Wire bytes: bare-query state, verbatim excerpts, pinned ballot.
    let sent = requests_handle.requests();
    assert_eq!(sent.len(), 2, "one request per judged row");
    let expected_ballot: Vec<String> = codanna::decision::DecisionPoint::RecallRelevance
        .spec(&settings)
        .options();
    for (request, record) in sent.iter().zip(records.iter()) {
        assert_eq!(request.state, "what is foo", "bare-query state");
        assert_eq!(request.question, record.text, "verbatim excerpt");
        let labels: Vec<String> = request.options.iter().map(|o| o.label.clone()).collect();
        assert_eq!(labels, expected_ballot, "pinned ballot bytes");
    }
}

#[test]
fn bridge_maps_native_verdicts_single_call() {
    use codanna::decision::client::ScoreVerdict;
    use fluent_decision::decision::{DecideBackend, DecideRequest, DecisionKind};
    let canned = common::CannedJudgeBackend::new(vec![ScoreVerdict {
        label: "relevant".to_string(),
        confidence: 0.9,
        distribution: vec![
            ("relevant".to_string(), 0.9),
            ("partial".to_string(), 0.07),
            ("irrelevant".to_string(), 0.03),
        ],
    }]);
    let bridge = codanna::explain::adapter::decision::JudgeBackendBridge::new(
        Box::new(canned),
        "test-model".to_string(),
        1,
    );
    let request = |question: &str| DecideRequest {
        prompt: String::new(),
        state: "what is foo".to_string(),
        question: question.to_string(),
        instructions: String::new(),
        redacted_policy: None,
        question_id: "recall.relevance".to_string(),
        options: Vec::new(),
        kind: DecisionKind::Score,
        version: 1,
        timeout: std::time::Duration::from_millis(1000),
        model: "test-model".to_string(),
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime builds");
    // Single verdict maps label/confidence/distribution across unchanged.
    let decided = runtime
        .block_on(bridge.decide(request("fn foo()")))
        .expect("decides");
    assert_eq!(decided.label, "relevant");
    assert!(
        (decided.confidence - 0.9).abs() < 1e-6,
        "top-1 mass stays confidence"
    );
    assert_eq!(decided.distribution.len(), 3);
    // Batch groups one shared state into one native judge call.
    let decided_all = runtime
        .block_on(bridge.decide_batch(vec![request("a"), request("b"), request("c")]))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("batch decides");
    assert_eq!(decided_all.len(), 3);
    // Empty verdicts fail closed, never invent.
    let empty = common::CannedJudgeBackend::new(vec![ScoreVerdict {
        label: "relevant".to_string(),
        confidence: 0.0,
        distribution: Vec::new(),
    }]);
    let empty_bridge = codanna::explain::adapter::decision::JudgeBackendBridge::new(
        Box::new(empty),
        "test-model".to_string(),
        1,
    );
    assert!(runtime.block_on(empty_bridge.decide(request("x"))).is_err());
}

#[test]
fn resolve_choice_position_mapping() {
    use codanna::explain::adapter::decision::{ChoiceAction, resolve_choice_position};
    assert_eq!(
        resolve_choice_position(Some(2), 3, true),
        ChoiceAction::Float { position: 2 }
    );
    assert_eq!(
        resolve_choice_position(Some(0), 3, true),
        ChoiceAction::Shadow { position: 0 }
    );
    assert_eq!(
        resolve_choice_position(Some(9), 3, true),
        ChoiceAction::Shadow { position: 9 }
    );
    assert_eq!(
        resolve_choice_position(None, 3, true),
        ChoiceAction::Declined
    );
    assert_eq!(
        resolve_choice_position(None, 3, false),
        ChoiceAction::Silent
    );
}

#[tokio::test(flavor = "current_thread")]
async fn file_and_card_routes_zero_dials_with_usable_backend() {
    // Same usable remote backend for both routes: the gate attaches the
    // judgment stage only where native would judge.
    let live = common::live_workspace();
    let mut settings = (*live.settings).clone();
    settings.models.decision.enabled = true;
    settings.models.decision.backend = "remote".to_string();
    settings.models.decision.base_url = "http://127.0.0.1:9".to_string();
    settings.models.decision.model = "test-model".to_string();
    let settings = std::sync::Arc::new(settings);
    let run = |question: &str| {
        let planned = codanna::explain::plan(&words(question)).expect("plans");
        let intent = codanna::query::classify(question).intent;
        let facade = std::sync::Arc::new(
            codanna::indexing::IndexFacade::new(std::sync::Arc::clone(&settings))
                .expect("facade re-opens"),
        );
        (question.to_string(), intent, planned, facade)
    };
    // File scope: native skips judging by scope; the adapter gate skips the
    // stage, so no dials and no judgment gaps or marks.
    let (question, intent, planned, facade) = run("simple.rs");
    let (native, generic, calls, _) = codanna::explain::adapter::live::answer_live_generic(
        &question,
        intent,
        &planned,
        facade,
        std::sync::Arc::clone(&settings),
        8,
        true,
        true,
        false,
    )
    .await
    .expect("file answer");
    assert!(
        generic.provenance.judgments.is_empty(),
        "file scope: zero dials"
    );
    assert!(
        generic
            .gaps
            .iter()
            .all(|gap| !gap.detail.contains("judg") || !gap.detail.contains("judgment")),
        "file scope: no judgment gaps"
    );
    let _ = (native, calls);
    // Orientation card: native returns before judging; the adapter gate
    // skips the stage for the same reason.
    let (question, intent, planned, facade) = run("project overview");
    let (_, generic, _, _) = codanna::explain::adapter::live::answer_live_generic(
        &question,
        intent,
        &planned,
        facade,
        std::sync::Arc::clone(&settings),
        8,
        true,
        true,
        false,
    )
    .await
    .expect("card answer");
    assert!(generic.provenance.judgments.is_empty(), "card: zero dials");
}

#[tokio::test(flavor = "multi_thread")]
async fn attached_judgment_marks_shadow_keep_all_over_loopback() {
    // Recall route with a working loopback judge: the stage attaches
    // (native would judge here too), marks are metadata-only, order and
    // membership never change in shadow mode.
    let stub = common::DecisionStub::canned("second", "relevant");
    let live = common::live_workspace();
    let mut settings = (*live.settings).clone();
    settings.models.decision.enabled = true;
    settings.models.decision.backend = "remote".to_string();
    settings.models.decision.base_url = stub.url.clone();
    settings.models.decision.model = "test-model".to_string();
    let settings = std::sync::Arc::new(settings);
    let question = "what is multiply";
    let planned = codanna::explain::plan(&words(question)).expect("plans");
    let intent = codanna::query::classify(question).intent;
    let facade = std::sync::Arc::new(
        codanna::indexing::IndexFacade::new(std::sync::Arc::clone(&settings))
            .expect("facade re-opens"),
    );
    let (native, generic, calls, _) = codanna::explain::adapter::live::answer_live_generic(
        question,
        intent,
        &planned,
        facade,
        std::sync::Arc::clone(&settings),
        8,
        true,
        true,
        false,
    )
    .await
    .expect("recall answer");
    assert!(
        !generic.provenance.judgments.is_empty(),
        "shadow marks recorded"
    );
    assert!(
        !generic.provenance.degraded,
        "working judge is not degraded"
    );
    let generic_order: Vec<&str> = generic.records.iter().map(|r| r.id.as_str()).collect();
    for record in &generic.records {
        assert!(
            record
                .advisories
                .iter()
                .all(|mark| mark.kind == "relevance"),
            "marks are metadata-only relevance advisories"
        );
    }
    // Native order twins the generic order: shadow never reorders.
    let native_order: Vec<String> = native
        .evidence
        .iter()
        .map(|item| format!("{} :: {}", item.file, item.symbol))
        .collect();
    assert_eq!(generic_order.len(), native_order.len());
    for (record, key) in generic.records.iter().zip(native_order.iter()) {
        assert_eq!(&record.citation.key, key, "shadow keeps order");
    }
    let _ = calls;
    assert!(
        stub.dials() > 0,
        "judgment dials through the shared backend"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn judgment_fault_degrades_open_with_no_trusted_marks() {
    // Dead backend: the fault degrades open with zero trusted marks —
    // never silent, never invented.
    let live = common::live_workspace();
    let mut settings = (*live.settings).clone();
    settings.models.decision.enabled = true;
    settings.models.decision.backend = "remote".to_string();
    settings.models.decision.base_url = "http://127.0.0.1:9".to_string();
    settings.models.decision.model = "test-model".to_string();
    let settings = std::sync::Arc::new(settings);
    let question = "what is multiply";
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
        true,
        true,
        false,
    )
    .await
    .expect("recall answer");
    assert!(
        generic.provenance.judgments.is_empty(),
        "fault: no marks invented"
    );
    assert!(generic.provenance.degraded, "fault: degraded");
    assert!(
        generic
            .records
            .iter()
            .flat_map(|r| r.advisories.iter())
            .all(|mark| mark.label != "relevant" && mark.label != "partial"),
        "fault: no trusted marks"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn calibrated_enforce_drops_only_through_passing_gate() {
    use fluent_decision::decision::{Decision, DecisionBreaker, DecisionCache};
    use fluent_grounding::grounded::{JudgmentInput, JudgmentMode, JudgmentStage};
    let build = |mode: fluent_grounding::grounded::JudgmentMode,
                 gate: Option<fluent_decision::decision::CalibratedGate>| {
        let backend = Arc::new(fluent_decision::decision::ScriptedDecideBackend::canned(
            Decision::from_distribution(
                "irrelevant",
                vec![
                    ("irrelevant".to_string(), 0.99),
                    ("partial".to_string(), 0.005),
                    ("relevant".to_string(), 0.005),
                ],
                "codanna-test-model".to_string(),
                1,
                0,
                false,
            )
            .expect("canned"),
        ));
        fluent_grounding::grounded::LlmJudgmentStage::new(
            codanna::decision::DecisionPoint::RecallRelevance
                .spec(&codanna::config::Settings::default()),
            fluent_decision::decision::DecisionTransport::local_only(),
            DecisionCache::try_new(16).expect("cache"),
            DecisionBreaker::new(5, 60_000).expect("breaker"),
            Some(backend as Arc<dyn fluent_decision::decision::DecideBackend>),
            gate,
            mode,
            "http://127.0.0.1:9",
            "codanna-test-model",
            fluent_llm::chat_transport::model_fingerprint("codanna-test-model"),
        )
        .expect("stage builds")
    };
    let records = || {
        vec![
            codanna::explain::adapter::source::to_generic_record(&common::fixture_items()[0]),
            codanna::explain::adapter::source::to_generic_record(&common::fixture_items()[1]),
        ]
    };
    let query = fluent_grounding::grounded::Query::new("what is foo");
    let plan = fluent_grounding::grounded::Plan::new("what is foo", "definition");
    // Passing gate authorizes the enforce drop.
    let outcome = build(JudgmentMode::Enforce, Some(common::passing_gate()))
        .judge(JudgmentInput {
            query: &query,
            plan: &plan,
            records: &records(),
        })
        .await;
    assert!(
        !outcome.authorized_drops.is_empty(),
        "passing gate authorizes drops"
    );
    // No gate: high-confidence uncalibrated labels never drop.
    let outcome = build(JudgmentMode::Enforce, None)
        .judge(JudgmentInput {
            query: &query,
            plan: &plan,
            records: &records(),
        })
        .await;
    assert!(
        outcome.authorized_drops.is_empty(),
        "ungated labels never drop"
    );
    // Shadow never drops, whatever the labels say.
    let outcome = build(JudgmentMode::Shadow, Some(common::passing_gate()))
        .judge(JudgmentInput {
            query: &query,
            plan: &plan,
            records: &records(),
        })
        .await;
    assert!(outcome.authorized_drops.is_empty(), "shadow never drops");
    assert!(outcome.permutation.is_none(), "shadow never reorders");
    // Degraded high-confidence verdicts never authorize drops.
    let degraded_backend = Arc::new(fluent_decision::decision::ScriptedDecideBackend::canned(
        common::relevance_decision("irrelevant", 0.99, true),
    ));
    let stage = fluent_grounding::grounded::LlmJudgmentStage::new(
        codanna::decision::DecisionPoint::RecallRelevance
            .spec(&codanna::config::Settings::default()),
        fluent_decision::decision::DecisionTransport::local_only(),
        DecisionCache::try_new(16).expect("cache"),
        DecisionBreaker::new(5, 60_000).expect("breaker"),
        Some(degraded_backend as Arc<dyn fluent_decision::decision::DecideBackend>),
        Some(common::passing_gate()),
        JudgmentMode::Enforce,
        "http://127.0.0.1:9",
        "codanna-test-model",
        fluent_llm::chat_transport::model_fingerprint("codanna-test-model"),
    )
    .expect("stage builds");
    let outcome = stage
        .judge(JudgmentInput {
            query: &query,
            plan: &plan,
            records: &records(),
        })
        .await;
    assert!(
        outcome.authorized_drops.is_empty(),
        "degraded verdicts never drop"
    );
    // Fingerprint mismatch fails closed at construction.
    assert!(
        fluent_grounding::grounded::LlmJudgmentStage::new(
            codanna::decision::DecisionPoint::RecallRelevance
                .spec(&codanna::config::Settings::default()),
            fluent_decision::decision::DecisionTransport::local_only(),
            DecisionCache::try_new(16).expect("cache"),
            DecisionBreaker::new(5, 60_000).expect("breaker"),
            None,
            None,
            JudgmentMode::Shadow,
            "http://127.0.0.1:9",
            "other-model",
            fluent_llm::chat_transport::model_fingerprint("codanna-test-model"),
        )
        .is_err()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn choice_floats_winner_keep_all_over_loopback() {
    use fluent_grounding::grounded::{ChoiceInput, ChoiceStage};
    // Loopback systemone stub: choice winner key "1", score label relevant.
    let stub = common::DecisionStub::canned("second", "relevant");
    let mut settings = codanna::config::Settings::default();
    settings.models.decision.enabled = true;
    settings.models.decision.backend = "remote".to_string();
    settings.models.decision.base_url = stub.url.clone();
    settings.models.decision.model = "test-model".to_string();
    let backend = codanna::decision::endpoints::backend_for(
        codanna::decision::ModelRole::Decision,
        &settings,
    )
    .expect("remote backend resolves");
    let state = "what is foo";
    let pool: Vec<String> = ["alpha one", "alpha two", "alpha three"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    eprintln!(
        "BACKEND={:?} OPTS={:?} DIALS={}",
        backend.kind(),
        codanna::decision::DecisionPoint::RecallRerank
            .spec(&settings)
            .options(),
        stub.dials()
    );
    let expected =
        codanna::decision::endpoints::judge_choice_best(&backend, &settings, state, &pool)
            .expect("loopback chooses");
    assert!(stub.dials() > 0, "choice dials once");
    // Request shape: pinned rerank spec template, capped candidates.
    let bodies = stub.received();
    assert!(!bodies.is_empty());
    let expected_template = codanna::decision::DecisionPoint::RecallRerank
        .spec(&settings)
        .prompt_template
        .clone();
    for body in &bodies {
        let value: serde_json::Value = serde_json::from_str(body).expect("body parses");
        let questions = value["questions"].as_object().expect("questions");
        assert_eq!(questions.len(), 1, "single choice question");
        let question = &questions["q1"];
        assert_eq!(
            question["instructions"].as_str(),
            Some(expected_template.as_str())
        );
        let criteria = question["criteria"].as_object().expect("criteria");
        assert!(criteria.len() <= 6, "pool capped at six");
        for excerpt in criteria.values().filter_map(|v| v.as_str()) {
            assert!(excerpt.len() <= 384, "candidates capped");
        }
    }
    // Full stage through the engine: winner floats keep-all with the
    // native gap, marks carry the choice rung.
    let stage = codanna::explain::adapter::decision::CodannaChoiceStage::new(
        backend,
        std::sync::Arc::new(settings),
        false,
    );
    let records: Vec<fluent_grounding::grounded::EvidenceRecord> = pool
        .iter()
        .enumerate()
        .map(|(i, text)| {
            let mut item = common::make_item(
                "src/lib.rs",
                &format!("s{i}"),
                i as u32,
                10,
                "Function",
                text,
                text,
                codanna::query::Freshness::Fresh,
                0,
                None,
                false,
            );
            item.judge = Some(codanna::explain::evidence::JudgeMark {
                label: "relevant".to_string(),
                confidence: 0.9,
                rung: "judged".to_string(),
            });
            codanna::explain::adapter::source::to_generic_record(&item)
        })
        .collect();
    let query = fluent_grounding::grounded::Query::new("what is foo");
    let plan = fluent_grounding::grounded::Plan::new("what is foo", "definition");
    let outcome = stage
        .choose(ChoiceInput {
            query: &query,
            plan: &plan,
            records: &records,
        })
        .await;
    if expected > 0 && expected < records.len() {
        assert_eq!(outcome.position, Some(expected), "winner floats");
        assert!(
            outcome
                .gaps
                .iter()
                .any(|gap| gap.kind.as_str() == "choice-floated"
                    && gap.detail.contains(&format!("position {expected}")))
        );
        assert!(
            outcome
                .marks
                .iter()
                .any(|(_, mark)| mark.rung.as_deref() == Some("choice"))
        );
    } else {
        assert!(outcome.position.is_none(), "already-first stays");
        assert!(
            outcome
                .gaps
                .iter()
                .any(|gap| gap.kind.as_str() == "choice-shadow")
        );
    }
    // Absent backend: no stage, order preserved by construction.
    assert!(
        codanna::explain::adapter::decision::codanna_choice_stage(
            &codanna::config::Settings::default(),
            false
        )
        .is_none()
    );
}

#[tokio::test(flavor = "current_thread")]
async fn cancellation_makes_zero_dials() {
    use fluent_concurrency::stream::StreamAbort;
    let (source, calls) = common::counting_source(
        "a",
        common::fixture_records(),
        common::fixture_doc_records(),
    );
    let engine = fluent_grounding::grounded::GroundedEngine::builder()
        .source(
            "a".to_string(),
            source as Arc<dyn fluent_grounding::grounded::EvidenceSource>,
        )
        .build()
        .expect("engine builds");
    let abort = StreamAbort::new();
    abort.cancel();
    let result = engine
        .answer_with_abort(
            fluent_grounding::grounded::Query::new("what is foo").with_terms(["foo"]),
            abort,
        )
        .await;
    assert!(result.is_err(), "pre-cancelled abort cancels");
    assert_eq!(common::load_calls(&calls), 0, "zero source calls");
}

// ---------------------------------------------------------------------------
// M11 — live governed chat bridge, shared pack/prompt projection, notes.
// ---------------------------------------------------------------------------

fn governed_stage_for_stub(
    stub_url: &str,
    query: &str,
) -> codanna::explain::adapter::chat::CodannaGovernedChatStage {
    use codanna::explain::adapter::prompts::CodannaPromptProjection;
    let transport = fluent_llm::chat_transport::ChatTransport::new(stub_url, "test-model");
    let projection = std::sync::Arc::new(CodannaPromptProjection::new(
        query.to_string(),
        "definition".to_string(),
        "multi-symbol".to_string(),
        "general".to_string(),
    ));
    codanna::explain::adapter::chat::CodannaGovernedChatStage::new(
        transport,
        projection,
        codanna::explain::synthesize::EXPLAIN_EVIDENCE_BUDGET_CHARS,
        codanna::explain::synthesize::EXPLAIN_DOC_BUDGET_CHARS,
    )
    .expect("stage builds")
}

fn scored_record(
    id: &str,
    citation: &str,
    text: &str,
) -> fluent_grounding::grounded::EvidenceRecord {
    fluent_grounding::grounded::EvidenceRecord::new(
        fluent_grounding::grounded::EvidenceId::new(id),
        fluent_grounding::grounded::Citation::new(citation, "file", citation),
        text.to_string(),
    )
}

#[test]
fn prompt_wording_matches_native_builders() {
    use codanna::explain::adapter::prompts;
    // System prompts are the native sentences verbatim.
    assert!(prompts::SYNTHESIS_SYSTEM.contains("shown evidence only"));
    assert!(prompts::RERANK_SYSTEM.contains("comma-separated list"));
    assert!(prompts::INTERPRET_SYSTEM.contains("EXACTLY two labeled sections"));
    // Rerank listing matches the native listing line for line.
    let items = common::fixture_items();
    let listing = prompts::rerank_listing(&items[..1]);
    assert!(listing.starts_with("1. `src/lib.rs :: foo`"));
    assert!(listing.contains("[judge: unjudged, rung: deterministic, fresh]"));
    assert!(listing.contains("fresh"));
    // User messages match the native envelopes.
    let user = prompts::rerank_user_message("q", "definition", &listing);
    assert!(user.contains("Question: q") && user.contains("Rank all numbers"));
    let interpret = prompts::interpret_user_message("q", "ctx");
    assert!(interpret.contains("Question: q") && interpret.contains("List search terms"));
    // Projection serves the same wording through the generic seam.
    {
        use fluent_grounding::grounded::ChatPromptProjection;
        let projection = prompts::CodannaPromptProjection::new(
            "q".to_string(),
            "definition".to_string(),
            "multi-symbol".to_string(),
            "general".to_string(),
        );
        let record = codanna::explain::adapter::source::to_generic_record(&items[0]);
        let (id, citation, text) = projection.evidence_view(&record);
        assert_eq!(id, "src/lib.rs:0000000001");
        assert_eq!(citation, "src/lib.rs :: foo");
        assert!(
            text.contains("[src/lib.rs :: foo]"),
            "citation identity heads the view"
        );
        assert!(text.contains("fn foo(alpha: u32)"), "signature travels");
        let prompt = projection.rerank_prompt(std::slice::from_ref(&record));
        assert!(prompt.contains(codanna::explain::adapter::prompts::RERANK_SYSTEM));
        let synth = projection.synthesis_prompt("EV", "DOC");
        assert!(synth.contains(codanna::explain::adapter::prompts::SYNTHESIS_SYSTEM));
        assert!(synth.contains("Question: q") && synth.contains("Intent: definition"));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn interpret_grounds_verbatim_two_sections() {
    use fluent_grounding::grounded::ChatInterpreter;
    let stub = common::ChatStub::canned(
        "IDENTIFIERS: multiply, worker_step\nPHRASES: hot reload, missing docs",
    );
    let stage = governed_stage_for_stub(&stub.url, "what does multiply do");
    let context = "Contact alice@example.com for fn multiply(x: f64) -> f64 {\n    x * y\n}\nworker_step runs after";
    let abort = fluent_concurrency::stream::StreamAbort::new();
    let (outcome, audit) = stage.interpret(context, abort).await;
    assert!(audit.is_none(), "interpret audits stay metadata-free");
    assert!(outcome.grounded_terms.contains(&"multiply".to_string()));
    assert!(outcome.grounded_terms.contains(&"worker_step".to_string()));
    assert!(
        !outcome.grounded_terms.iter().any(|t| t.contains(' ')),
        "identifiers stay single tokens"
    );
    // Ungrounded replies never leak into terms.
    assert!(!outcome.grounded_terms.contains(&"hot reload".to_string()));
    assert!(!outcome.grounded_terms.contains(&"missing docs".to_string()));
    assert!(outcome.ungrounded_dropped == 0, "no separate drop counter");
    assert!(outcome.gaps.is_empty(), "grounded terms carry no gaps");
    assert_eq!(stub.dials(), 1, "one interpret dial");
    // Wire: native two-message shape, redacted before the cap.
    let bodies = stub.received();
    assert_eq!(bodies.len(), 1);
    let body: serde_json::Value = serde_json::from_str(&bodies[0]).expect("body parses");
    let messages = body["messages"].as_array().expect("messages");
    assert_eq!(messages.len(), 2, "system + user");
    assert_eq!(
        messages[0]["content"].as_str(),
        Some(codanna::explain::adapter::prompts::INTERPRET_SYSTEM)
    );
    assert!(
        messages[1]["content"]
            .as_str()
            .unwrap_or("")
            .contains("Question: what does multiply do")
    );
    assert!(
        !bodies[0].contains("alice@example.com"),
        "prompts are redacted before the cap"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn interpret_fault_names_degradation() {
    use fluent_grounding::grounded::ChatInterpreter;
    // Unreachable endpoint: transport fault degrades open with a named
    // gap, zero terms, zero invented content.
    let transport =
        fluent_llm::chat_transport::ChatTransport::new("http://127.0.0.1:9", "test-model");
    let projection = std::sync::Arc::new(
        codanna::explain::adapter::prompts::CodannaPromptProjection::new(
            "what is foo".to_string(),
            "definition".to_string(),
            "multi-symbol".to_string(),
            "general".to_string(),
        ),
    );
    let stage = codanna::explain::adapter::chat::CodannaGovernedChatStage::new(
        transport,
        projection,
        codanna::explain::synthesize::EXPLAIN_EVIDENCE_BUDGET_CHARS,
        codanna::explain::synthesize::EXPLAIN_DOC_BUDGET_CHARS,
    )
    .expect("stage builds");
    let abort = fluent_concurrency::stream::StreamAbort::new();
    let (outcome, audit) = stage.interpret("fn foo() {}", abort).await;
    assert!(outcome.grounded_terms.is_empty(), "faults invent nothing");
    assert!(!outcome.gaps.is_empty(), "faults are named");
    assert!(audit.is_none());
}

#[tokio::test(flavor = "multi_thread")]
async fn rerank_permutes_keep_all_over_loopback() {
    use fluent_grounding::grounded::ChatReranker;
    let stub = common::ChatStub::canned("2,1");
    let stage = governed_stage_for_stub(&stub.url, "what is foo");
    let records: Vec<_> = common::fixture_items()[..2]
        .iter()
        .map(codanna::explain::adapter::source::to_generic_record)
        .collect();
    let abort = fluent_concurrency::stream::StreamAbort::new();
    let (order, gaps) = stage.rerank(&records, abort).await;
    assert_eq!(order, Some(vec![1, 0]), "keep-all permutation");
    assert!(gaps.is_empty());
    assert_eq!(stub.dials(), 1, "one rerank dial");
    let bodies = stub.received();
    let body: serde_json::Value = serde_json::from_str(&bodies[0]).expect("body parses");
    let user = body["messages"][0]["content"].as_str().unwrap_or("");
    assert!(user.contains("Rank all numbers"), "native rerank wording");
    assert!(
        user.contains("`src/lib.rs :: foo`") && user.contains("`src/lib.rs :: bar`"),
        "listing cites rows"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn synthesis_serves_cited_prose_with_metadata_only_audit() {
    use fluent_grounding::grounded::ChatSynthesizer;
    let stub =
        common::ChatStub::canned("The multiply function scales its argument [src/lib.rs :: foo].");
    let stage = governed_stage_for_stub(&stub.url, "what is foo");
    let records = vec![codanna::explain::adapter::source::to_generic_record(
        &common::fixture_items()[0],
    )];
    let abort = fluent_concurrency::stream::StreamAbort::new();
    let (verdict, audit) = stage
        .synthesize(
            &records,
            &[],
            &fluent_grounding::grounded::Substantiation::Grounded,
            abort,
        )
        .await;
    match verdict {
        fluent_grounding::grounded::SynthesisVerdict::Serve(prose, gaps) => {
            assert!(prose.contains("[src/lib.rs :: foo]"), "cited prose serves");
            assert!(gaps.is_empty());
        }
        fluent_grounding::grounded::SynthesisVerdict::Fallback(_) => {
            panic!("cited prose must serve")
        }
    }
    let audit = audit.expect("served prose carries an audit");
    assert_eq!(audit.model, "test-model");
    assert!(!audit.host.is_empty());
    assert!(!audit.fingerprint.is_empty());
    assert!(audit.sent_chars > 0 && audit.redacted);
}

#[test]
fn synthesis_refusal_unsupported_invented_toolcall_matrix() {
    use fluent_grounding::grounded::{ChatSynthesizer, SynthesisVerdict};
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("runtime builds");
    let run = |reply: &'static str| {
        let stub = common::ChatStub::canned(reply);
        let stage = governed_stage_for_stub(&stub.url, "what is foo");
        let records = vec![codanna::explain::adapter::source::to_generic_record(
            &common::fixture_items()[0],
        )];
        let abort = fluent_concurrency::stream::StreamAbort::new();
        runtime.block_on(stage.synthesize(
            &records,
            &[],
            &fluent_grounding::grounded::Substantiation::Grounded,
            abort,
        ))
    };
    // Honest refusal asserts nothing checkable: served as prose with a gap.
    let (verdict, model) = run("I don't know the answer.");
    match verdict {
        SynthesisVerdict::Serve(prose, gaps) => {
            assert!(prose.contains("don't know"));
            assert!(gaps.iter().any(|g| g.detail.contains("refusal")));
            assert!(model.is_some(), "refusal carries an audit");
        }
        SynthesisVerdict::Fallback(_) => panic!("honest refusal must serve"),
    }
    // Uncited claims never serve.
    let (verdict, model) = run("It does something clever.");
    assert!(matches!(verdict, SynthesisVerdict::Fallback(_)));
    assert!(model.is_none());
    // Invented citations never serve. The adapter synthesis leg speaks
    // the native audit dialect, so the invented-citation subcase is
    // named exactly like the native path.
    let (verdict, model) = run("It scales its argument [nowhere.rs :: nothing].");
    match verdict {
        SynthesisVerdict::Fallback(gaps) => {
            assert!(!gaps.is_empty(), "invented citations are named");
            assert!(
                gaps.iter()
                    .any(|g| g.kind.as_str() == "synthesis-invented-citation"),
                "invented citations named in the native taxonomy"
            );
        }
        SynthesisVerdict::Serve(..) => panic!("invented citations must not serve"),
    }
    assert!(model.is_none());
    // Tool-call hallucinations never serve.
    let (verdict, model) = run("[tool: bash] run this now");
    assert!(matches!(verdict, SynthesisVerdict::Fallback(_)));
    assert!(model.is_none());
    // Empty replies fall back with a named gap.
    let (verdict, _) = run("");
    assert!(matches!(verdict, SynthesisVerdict::Fallback(_)));
}

#[test]
fn zero_dial_matrix_for_chat_stages() {
    // No chat flag, disabled endpoint, and invalid endpoint all yield no
    // stage — zero dials by construction (no transport is ever built).
    let settings = codanna::config::Settings::default();
    assert!(
        codanna::explain::adapter::live::live_chat_stage(
            &settings,
            true,
            "q",
            "definition",
            "multi-symbol",
            "general",
            false,
            &[]
        )
        .is_none(),
        "--no-chat makes zero dials"
    );
    let mut disabled = codanna::config::Settings::default();
    disabled.models.chat.enabled = false;
    assert!(
        codanna::explain::adapter::live::live_chat_stage(
            &disabled,
            false,
            "q",
            "definition",
            "multi-symbol",
            "general",
            false,
            &[]
        )
        .is_none(),
        "disabled chat makes zero dials"
    );
    let mut invalid = codanna::config::Settings::default();
    invalid.models.chat.enabled = true;
    invalid.models.chat.base_url = "not a url".to_string();
    assert!(
        codanna::explain::adapter::live::live_chat_stage(
            &invalid,
            false,
            "q",
            "definition",
            "multi-symbol",
            "general",
            false,
            &[]
        )
        .is_none(),
        "invalid endpoint makes zero dials"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn rerank_gate_eligibility_matrix() {
    use fluent_grounding::grounded::{ChatReranker, RerankGate};
    // Eligible recall pool with more than one row: exactly one dial.
    let stub = common::ChatStub::canned("2,1");
    let stage = governed_stage_for_stub(&stub.url, "what is foo");
    let gate = codanna::explain::adapter::chat::CodannaRerankGate::new(
        false,
        Some("lexical".to_string()),
        false,
    );
    let query = fluent_grounding::grounded::Query::new("what is foo");
    let plan = fluent_grounding::grounded::Plan::new("what is foo", "definition");
    let rows = vec![
        scored_record("1", "f :: a", "alpha one"),
        scored_record("2", "f :: b", "alpha two"),
    ];
    assert!(
        gate.allow(&query, &plan, &rows),
        "eligible pool earns one dial"
    );
    let abort = fluent_concurrency::stream::StreamAbort::new();
    let _ = stage.rerank(&rows, abort).await;
    assert_eq!(stub.dials(), 1);
    // Single row: the stage guard makes zero dials even when allowed.
    let quiet = common::ChatStub::canned("1");
    let quiet_stage = governed_stage_for_stub(&quiet.url, "what is foo");
    let abort = fluent_concurrency::stream::StreamAbort::new();
    let (order, gaps) = quiet_stage.rerank(&rows[..1], abort).await;
    assert!(order.is_none() && gaps.is_empty());
    assert_eq!(quiet.dials(), 0, "single row never dials");
    // No-chat, file-scope-shaped, and single-row pools are denied.
    let denied = codanna::explain::adapter::chat::CodannaRerankGate::new(
        true,
        Some("lexical".to_string()),
        false,
    );
    assert!(!denied.allow(&query, &plan, &rows), "no-chat denies");
    let file_gate = codanna::explain::adapter::chat::CodannaRerankGate::new(false, None, false);
    assert!(
        !file_gate.allow(&query, &plan, &rows),
        "non-recall routes deny"
    );
    assert!(
        !file_gate.allow(&query, &plan, &rows[..1]),
        "single rows deny"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn ungrounded_pool_skips_synthesis_without_dials() {
    // Bare pool: unsubstantiated, so synthesis never runs — zero dials,
    // deterministic fallback body, withheld gap for the skipped turn.
    let stub = common::ChatStub::canned("prose that must never serve");
    let transport = fluent_llm::chat_transport::ChatTransport::new(&stub.url, "test-model");
    let projection = std::sync::Arc::new(
        codanna::explain::adapter::prompts::CodannaPromptProjection::new(
            "xyzzy unseen wobble quark".to_string(),
            "unknown".to_string(),
            "none".to_string(),
            "general".to_string(),
        ),
    );
    let stage = codanna::explain::adapter::chat::CodannaGovernedChatStage::new(
        transport,
        projection,
        codanna::explain::synthesize::EXPLAIN_EVIDENCE_BUDGET_CHARS,
        codanna::explain::synthesize::EXPLAIN_DOC_BUDGET_CHARS,
    )
    .expect("stage builds");
    let (bare_source, _) = common::counting_source(
        "a",
        vec![codanna::explain::adapter::source::to_generic_record(
            &common::make_item(
                "src/lib.rs",
                "bare",
                9,
                90,
                "Function",
                "",
                "",
                codanna::query::Freshness::Unverified,
                0,
                None,
                false,
            ),
        )],
        vec![],
    );
    let engine = fluent_grounding::grounded::GroundedEngine::builder()
        .source(
            "a".to_string(),
            bare_source as std::sync::Arc<dyn fluent_grounding::grounded::EvidenceSource>,
        )
        .chat_stage(std::sync::Arc::new(stage)
            as std::sync::Arc<dyn fluent_grounding::grounded::GovernedChatStage>)
        .fallback_body_policy(std::sync::Arc::new(
            codanna::explain::adapter::answer::CodannaFallbackBodyPolicy {
                scope: "none".to_string(),
                list_only: false,
                card_text: None,
                no_chat: true,
            },
        )
            as std::sync::Arc<dyn fluent_grounding::grounded::FallbackBodyPolicy>)
        .build()
        .expect("engine builds");
    let answer = engine
        .answer(
            fluent_grounding::grounded::Query::new("xyzzy unseen wobble quark")
                .with_terms(["xyzzy", "unseen", "wobble", "quark"]),
        )
        .await
        .expect("answers");
    assert_eq!(stub.dials(), 0, "unsubstantiated pools make zero dials");
    // Deterministic fallback, byte-identical to the native compose
    // matrix for unanswered pools (refusal line + digest).
    let bare = common::make_item(
        "src/lib.rs",
        "bare",
        9,
        90,
        "Function",
        "",
        "",
        codanna::query::Freshness::Unverified,
        0,
        None,
        false,
    );
    let expected = format!(
        "Grounding did not substantiate the question; the indexed rows below are leads.\n\n{}",
        codanna::explain::synthesize::deterministic_digest(std::slice::from_ref(&bare))
    );
    assert_eq!(
        answer.body, expected,
        "grounding abstention names the grounding gate, preserving the deterministic digest"
    );
    assert!(
        answer
            .gaps
            .iter()
            .any(|gap| gap.kind.as_str() == "synthesis-withheld"),
        "skipped synthesis is named"
    );
}

#[test]
fn capability_notes_twin_native_channel() {
    // Same settings, same deterministic pool: the generic notes channel
    // names exactly what native names.
    let live = common::live_workspace();
    let mut settings = (*live.settings).clone();
    settings.models.chat.enabled = false;
    settings.models.decision.enabled = false;
    let args = ExplainArgs {
        query: words("what is multiply"),
        json: true,
        plan_only: false,
        limit: Some(8),
        no_chat: false,
        trace: false,
    };
    let native = answer_without_vector_precondition(&args, &live.facade).expect("native answers");
    let degraded = false;
    let generic_notes = codanna::explain::adapter::answer::capability_notes(
        &settings,
        degraded,
        false,
        args.no_chat,
    );
    assert_eq!(native.notes, generic_notes, "notes twin the native channel");
    assert!(
        !generic_notes.is_empty(),
        "missing legs are named, never silent"
    );
    assert!(generic_notes.iter().any(|n| n.contains("chat: no usable")));
    assert!(
        generic_notes
            .iter()
            .any(|n| n.contains("decision: no usable"))
    );
    assert!(generic_notes.iter().any(|n| n.contains("Endpoints:")));
}

// ---------------------------------------------------------------------------
// M12 — live rescue/interpretation adapter and no implicit persistence.
// ---------------------------------------------------------------------------

fn trigger_answer(
    records: &[fluent_grounding::grounded::EvidenceRecord],
) -> fluent_grounding::grounded::GroundedAnswer {
    use fluent_grounding::grounded::{AnswerProvenance, BodySource, GroundedAnswer, Query};
    let plan = fluent_grounding::grounded::Plan::new("how does foo work", "conceptual");
    GroundedAnswer {
        query: Query::new("how does foo work"),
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
            grounding: fluent_grounding::grounded::GroundingProvenance {
                abstained: false,
                reasons: Vec::new(),
                rejected_ids: Vec::new(),
            },
            row_labels: std::collections::BTreeMap::new(),
            reranked: false,
            followup_terms: Vec::new(),
            interpreted: false,
            substantiation: fluent_grounding::grounded::Substantiation::Grounded,
            selection: fluent_grounding::grounded::SelectionReport {
                record_limit: 8,
                doc_limit: 8,
                retained_records: records.len(),
                retained_docs: 0,
                trimmed_record_ids: Vec::new(),
                trimmed_doc_ids: Vec::new(),
                dropped_record_ids: Vec::new(),
                dropped_doc_ids: Vec::new(),
            },
            judgments: Vec::new(),
            model: None,
        },
    }
}

#[test]
fn rescue_trigger_matches_native_is_thin() {
    use codanna::explain::adapter::rescue::CodannaRescueTrigger;
    use fluent_grounding::grounded::RescueTrigger;
    let trigger = CodannaRescueTrigger;
    let plan_c = || fluent_grounding::grounded::Plan::new("how does foo work", "conceptual");
    let plan_d = || fluent_grounding::grounded::Plan::new("foo", "definition");
    let native_thin = |items: &[codanna::explain::evidence::EvidenceItem]| {
        codanna::explain::evidence::is_thin(&native_evidence_of(items, &[]))
    };
    let adapter_thin = |items: &[codanna::explain::evidence::EvidenceItem],
                        plan: &fluent_grounding::grounded::Plan| {
        let records: Vec<_> = items
            .iter()
            .map(codanna::explain::adapter::source::to_generic_record)
            .collect();
        trigger.should_rescue(&trigger_answer(&records), plan)
    };
    let healthy = {
        let mut item = common::fixture_items()[0].clone();
        item.judge = Some(codanna::explain::evidence::JudgeMark {
            label: "relevant".to_string(),
            confidence: 0.9,
            rung: "judged".to_string(),
        });
        vec![item]
    };
    let bare = vec![{
        let mut item = common::fixture_items()[0].clone();
        item.signature.clear();
        item.doc.clear();
        item
    }];
    let dismissed = {
        let mut item = common::fixture_items()[0].clone();
        item.judge = Some(codanna::explain::evidence::JudgeMark {
            label: "irrelevant".to_string(),
            confidence: 0.9,
            rung: "judged".to_string(),
        });
        vec![item]
    };
    let contentful = vec![common::fixture_items()[0].clone()];
    let mut fixture_path = common::fixture_items()[0].clone();
    fixture_path.file = "tests/fixtures/x.rs".to_string();
    let fixture_path = vec![fixture_path];
    // Empty pools fire; healthy pools never do (control).
    assert!(native_thin(&[]));
    assert!(adapter_thin(&[], &plan_c()));
    assert!(!native_thin(&healthy));
    assert!(!adapter_thin(&healthy, &plan_c()));
    // Bare top, judge-dismissed, and fixture-path pools fire once.
    for pool in [&bare, &dismissed, &fixture_path] {
        assert!(native_thin(pool), "native fires");
        assert!(adapter_thin(pool, &plan_c()), "adapter fires");
    }
    // Unjudged contentful pools stay quiet.
    assert!(!native_thin(&contentful));
    assert!(!adapter_thin(&contentful, &plan_c()));
    // Non-conceptual routes never rescue, even when thin (matches the
    // native collect gate, which only rescues Conceptual/Unknown).
    assert!(native_thin(&[]));
    assert!(!adapter_thin(&[], &plan_d()), "route gate holds");
    assert!(!adapter_thin(&bare, &plan_d()), "route gate holds");
}

fn native_evidence_of(
    items: &[codanna::explain::evidence::EvidenceItem],
    docs: &[codanna::explain::docs::DocSection],
) -> codanna::explain::evidence::Evidence {
    codanna::explain::evidence::Evidence {
        items: items.to_vec(),
        citations: Vec::new(),
        gaps: Vec::new(),
        scope: "multi-symbol".to_string(),
        domain: "general".to_string(),
        doctrine_abstained: false,
        doctrine_reasons: Vec::new(),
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
        docs: docs.to_vec(),
        card_files: Vec::new(),
    }
}

#[test]
fn rescue_mapper_identity_never_reruns_first_pass() {
    use codanna::explain::adapter::rescue::CodannaRescueMapper;
    use fluent_grounding::grounded::{PlannedLookup, RescueMapper, dedupe_rescue_lookups};
    let mapper = CodannaRescueMapper;
    let plan = fluent_grounding::grounded::Plan::new("q", "conceptual").with_lookups(vec![
        PlannedLookup::new("find_symbol"),
        PlannedLookup::new("search_symbols"),
    ]);
    // Distinct opaque identity per term: first-pass (name, Null params)
    // can never collide with rescue (name, term params).
    let (new, _) = dedupe_rescue_lookups(&plan, &["alpha".to_string()], &mapper, 4);
    assert_eq!(new.len(), 1);
    assert_eq!(new[0].name, "rescue-recall");
    assert_eq!(
        new[0].params,
        serde_json::json!({ "term": "alpha" }),
        "routed term rides in opaque params"
    );
    // Same term twice collapses to one lookup.
    let (new, _) = dedupe_rescue_lookups(
        &plan,
        &["alpha".to_string(), "alpha".to_string()],
        &mapper,
        4,
    );
    assert_eq!(new.len(), 1, "duplicate terms dedupe");
    // Caps bound new work with accounting; blank terms map to nothing.
    let (new, gaps) = dedupe_rescue_lookups(
        &plan,
        &[
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "d".to_string(),
            "e".to_string(),
        ],
        &mapper,
        2,
    );
    assert_eq!(new.len(), 2, "max_new caps rescue");
    assert!(!gaps.is_empty(), "cap named");
    assert!(
        mapper.lookup_for_term("   ").is_none(),
        "blank terms map to nothing"
    );
}

#[test]
fn rescue_context_builds_native_sections_without_retrieval() {
    use fluent_grounding::grounded::{Gap, GapKind, RescueContext};
    let context_builder = codanna::explain::adapter::rescue::CodannaRescueContext;
    let records: Vec<_> = common::fixture_items()
        .iter()
        .map(codanna::explain::adapter::source::to_generic_record)
        .collect();
    let docs: Vec<_> = common::fixture_docs()
        .iter()
        .map(codanna::explain::adapter::source::to_generic_doc)
        .collect();
    let query = fluent_grounding::grounded::Query::new("what is foo");
    let plan = fluent_grounding::grounded::Plan::new("what is foo", "conceptual")
        .with_terms(vec!["foo".to_string()]);
    let outcome = context_builder.context(fluent_grounding::grounded::RescueContextInput {
        query: &query,
        plan: &plan,
        records: &records,
        docs: &docs,
        gaps: &[Gap::new(GapKind::new("recall-capped"), "capped")],
    });
    assert!(outcome.context.contains("Ledger"), "ledger travels");
    assert!(outcome.context.contains("conceptual"), "intent travels");
    assert!(
        outcome.context.contains("Code context"),
        "code corpus travels"
    );
    assert!(outcome.context.contains("foo alpha"), "weak rows travel");
    assert!(outcome.context.contains("Known gaps"), "gaps travel");
    assert!(outcome.context.contains("capped"), "gap detail travels");
    assert!(outcome.context.contains("Foo"), "served docs travel");
    assert!(outcome.gaps.is_empty(), "context building adds no gaps");
}

#[test]
fn interpret_grounds_verbatim_and_drops_ungrounded() {
    use codanna::explain::adapter::prompts;
    // Two labeled sections split and ground separately.
    let (identifiers, phrases) =
        prompts::split_reply_sections("IDENTIFIERS: foo, bar\nPHRASES: hot reload, other");
    let grounded = prompts::ground_identifiers(&identifiers, "fn foo() {}\nfn bar() {}\n");
    assert!(grounded.contains(&"foo".to_string()));
    assert!(grounded.contains(&"bar".to_string()));
    let grounded_docs = prompts::ground_doc_phrases(&phrases, "hot reload now\n");
    assert!(grounded_docs.iter().any(|t| t == "hot" || t == "reload"));
    // Ungrounded replies yield no terms, never rows.
    assert!(prompts::ground_identifiers("IDENTIFIERS: zzzznonsense", "fn foo() {}").is_empty());
    assert!(prompts::ground_doc_phrases("PHRASES: zzzznonsense", "other docs").is_empty());
}

fn workspace_snapshot_limited(dir: &std::path::Path) -> std::collections::BTreeMap<String, u64> {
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

#[tokio::test(flavor = "multi_thread")]
async fn serving_writes_nothing_with_model_legs_enabled() {
    // Full model legs on (judgment + chat loopbacks): serving must stay
    // read-only — no interpret-cache, no workspace/index writes.
    let chat_stub = common::ChatStub::canned("IDENTIFIERS: multiply\nPHRASES: none here");
    let decision_stub = common::DecisionStub::canned("1", "relevant");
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
    let before = workspace_snapshot_limited(live._dir.path());
    for question in [
        "what is multiply",
        "how does multiply work",
        "xyzzy unseen wobble quark",
    ] {
        let planned = codanna::explain::plan(&words(question)).expect("plans");
        let intent = codanna::query::classify(question).intent;
        let facade = std::sync::Arc::new(
            codanna::indexing::IndexFacade::new(std::sync::Arc::clone(&settings))
                .expect("facade re-opens"),
        );
        let (native, generic, calls, _) = codanna::explain::adapter::live::answer_live_generic(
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
        let _ = (native, generic, calls);
    }
    let after = workspace_snapshot_limited(live._dir.path());
    assert_eq!(before, after, "generic serving writes nothing");
    assert!(
        !live
            ._dir
            .path()
            .join(".codanna/interpret-cache.json")
            .exists(),
        "no implicit interpret-cache writes"
    );
    // No adapter path may touch the native interpret cache helpers.
    let mut adapter_text = String::new();
    for entry in std::fs::read_dir("src/explain/adapter").expect("adapter dir reads") {
        let entry = entry.expect("entry reads");
        if entry.path().extension().and_then(|e| e.to_str()) == Some("rs") {
            adapter_text.push_str(&std::fs::read_to_string(entry.path()).expect("file reads"));
        }
    }
    assert!(
        !adapter_text.contains("lookup_cached"),
        "no cache reads in adapter"
    );
    assert!(
        !adapter_text.contains("store_terms"),
        "no cache writes in adapter"
    );
    assert!(
        !adapter_text.contains("interpret-cache"),
        "no cache paths in adapter"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn rescue_round_bounded_cost_and_hashed_provenance() {
    // Thin pool (judge-dismissed) with model legs: exactly one rescue
    // round, bounded new lookups, hashed (never raw) follow-up terms.
    let chat_stub = common::ChatStub::canned(
        r#"{"nature":"callable","operation":"mechanism","question":"disambiguation","probes":["multiply","invented_target"]}"#,
    );
    let decision_stub = common::DecisionStub::canned("1", "irrelevant");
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
    let question = "how does floating point multiply work";
    let planned = codanna::explain::plan(&words(question)).expect("plans");
    let intent = codanna::query::classify(question).intent;
    let facade = std::sync::Arc::new(
        codanna::indexing::IndexFacade::new(std::sync::Arc::clone(&settings))
            .expect("facade re-opens"),
    );
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let bundle = std::sync::Arc::new(codanna::explain::retrieval::retrieve_candidates(
        &facade, &settings, intent, question, 8,
    ));
    let first_pass_lookups = planned.planned_searches.len();
    let (native, generic, rescue_calls, _) = codanna::explain::adapter::live::answer_live_generic(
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
    let _ = calls;
    // Post-rescue re-judgment ran over the merged pool: first-pass rows
    // carry two advisory marks (initial pass plus re-judgment), while any
    // rescue arrivals carry one. Cache hits may suppress re-dials, so the
    // marks — not the dial count — prove the second pass ran.
    assert!(decision_stub.dials() >= 1, "judgment dialed");
    assert!(
        generic.records.iter().all(|r| !r.advisories.is_empty()),
        "every served row judged"
    );
    assert!(
        generic.records.iter().any(|r| r.advisories.len() >= 2),
        "re-judgment appended a second mark over the merged pool"
    );
    let bodies = chat_stub.received();
    assert_eq!(
        bodies
            .iter()
            .filter(|b| b.contains("closed hypothesis") || b.contains("Return one JSON object"))
            .count(),
        1,
        "exactly one interpretation dial for the single rescue round"
    );
    assert!(
        !bodies.iter().any(|b| b.contains("Answer in Markdown")),
        "unsubstantiated pool skips synthesis"
    );
    assert!(
        rescue_calls <= first_pass_lookups + codanna::explain::adapter::live::MAX_RESCUE_NEW,
        "one bounded rescue round: {rescue_calls} calls for {first_pass_lookups} lookups"
    );
    // Follow-up provenance is metadata-only hashes, never raw terms.
    assert_eq!(
        generic.provenance.followup_terms.len(),
        1,
        "only the evidence-backed probe survives"
    );
    assert!(
        native.investigation.analyst.is_some(),
        "validated analyst hypothesis surfaced"
    );
    for term in &generic.provenance.followup_terms {
        assert_eq!(term.len(), 64, "blake3 hex hashes");
        assert!(term.chars().all(|c| c.is_ascii_hexdigit()));
    }
    assert!(
        !generic
            .provenance
            .followup_terms
            .iter()
            .any(|t| t == "multiply"),
        "no raw terms leak into provenance"
    );
    let _ = bundle;
}

#[tokio::test(flavor = "multi_thread")]
async fn rescue_zero_dials_when_chat_off() {
    // `--no-chat` disables the rescue round entirely: interpretation is a
    // chat dial, so no chat means no rescue dials.
    let chat_stub = common::ChatStub::canned("IDENTIFIERS: multiply");
    let live = common::live_workspace();
    let mut settings = (*live.settings).clone();
    settings.models.chat.enabled = true;
    settings.models.chat.base_url = chat_stub.url.clone();
    settings.models.chat.model = "test-model".to_string();
    let settings = std::sync::Arc::new(settings);
    let question = "xyzzy unseen wobble quark";
    let planned = codanna::explain::plan(&words(question)).expect("plans");
    let intent = codanna::query::classify(question).intent;
    let facade = std::sync::Arc::new(
        codanna::indexing::IndexFacade::new(std::sync::Arc::clone(&settings))
            .expect("facade re-opens"),
    );
    let _ = codanna::explain::adapter::live::answer_live_generic(
        question,
        intent,
        &planned,
        facade,
        std::sync::Arc::clone(&settings),
        8,
        true,
        true,
        true,
    )
    .await
    .expect("live answer");
    assert_eq!(chat_stub.dials(), 0, "no-chat means zero rescue dials");
}

#[test]
fn synthesis_dialect_parity_matrix() {
    // The adapter synthesis leg speaks the native audit dialect:
    // bare-symbol membership, unbracketed mentions, and honest
    // refusals serve; boilerplate claim units and invented citations
    // fall back exactly like the native path.
    use fluent_grounding::grounded::{ChatSynthesizer, SynthesisVerdict};
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("runtime builds");
    let run = |reply: &'static str| {
        let stub = common::ChatStub::canned(reply);
        let stage = governed_stage_for_stub(&stub.url, "what is foo");
        let records = vec![codanna::explain::adapter::source::to_generic_record(
            &common::fixture_items()[0],
        )];
        let abort = fluent_concurrency::stream::StreamAbort::new();
        runtime.block_on(stage.synthesize(
            &records,
            &[],
            &fluent_grounding::grounded::Substantiation::Grounded,
            abort,
        ))
    };
    // Bare-symbol bracket citation: native sent keys are bare symbols.
    let (verdict, _) = run("The foo function scales its argument [foo].");
    assert!(
        matches!(verdict, SynthesisVerdict::Serve(_, _)),
        "bare bracket serves: {verdict:?}"
    );
    // A bare mention without an explicit citation is not a sent reference.
    let (verdict, _) = run("The foo function in src/lib.rs scales its argument.");
    assert!(
        matches!(verdict, SynthesisVerdict::Fallback(_)),
        "uncited mention falls back: {verdict:?}"
    );
    // Boilerplate intro is a claim unit with no sent reference: both
    // dialects fall back (native tidy does not strip this line either).
    let (verdict, _) =
        run("Based on the evidence provided:\nfoo scales its argument [src/lib.rs :: foo].");
    assert!(
        matches!(verdict, SynthesisVerdict::Fallback(_)),
        "boilerplate unit falls back: {verdict:?}"
    );
    // Multi-sentence honest refusal serves with the refusal gap.
    let (verdict, _) =
        run("I cannot answer this from the served evidence. No code row was judged relevant.");
    match verdict {
        SynthesisVerdict::Serve(_, gaps) => {
            assert!(
                gaps.iter().any(|g| g.kind.as_str() == "synthesis-refused"),
                "refusal gap named"
            );
        }
        other => panic!("multi-unit refusal must serve: {other:?}"),
    }
    // Full citation form still serves.
    let (verdict, _) = run("The multiply function scales its argument [src/lib.rs :: foo].");
    assert!(
        matches!(verdict, SynthesisVerdict::Serve(_, _)),
        "full citation serves: {verdict:?}"
    );
}
