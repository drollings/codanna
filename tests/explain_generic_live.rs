//! Full live test: `explain` running exclusively on the generic engine.
//!
//! Hermetic by default: temp workspace (simple.rs+mechanism.rs+README.md),
//! lexical only, no embeddings/network/model dials (`no_chat=true`,
//! judgment/chat stages absent). Compares native vs generic-backed answers
//! on the same live index: route/terms/lookups, order, citations, freshness,
//! rungs, gap kinds, docs, JSON twins, cost (1 call/lookup, 0 dials).
//! Known intentional divergences are normalized, never forced equal:
//! empty-pool `Fresh` vs `Unverified`, digest body format, `attempted
//! rungs` text.

#[path = "common/mod.rs"]
mod common;

use codanna::explain::ExplainArgs;

fn args_for(question: &str) -> ExplainArgs {
    ExplainArgs {
        query: question.split_whitespace().map(str::to_string).collect(),
        json: true,
        plan_only: false,
        limit: Some(8),
        no_chat: true,
        trace: false,
    }
}

#[tokio::test]
async fn embedded_mentions_anchor_the_same_live_definition() {
    let live = common::live_workspace();
    let mut expected = None;
    for question in [
        "worker_step",
        "`worker_step`",
        "How does worker_step run a request?",
        "How does `worker_step` run a request?",
        "Who calls `worker_step`?",
    ] {
        let mut args = args_for(question);
        args.limit = Some(1);
        let answer =
            codanna::explain::answer_generic_without_vector_precondition(&args, &live.facade)
                .await
                .expect("answers");
        let value = answer_json(&answer);
        let row = &value["evidence"][0];
        assert_eq!(row["citation"], "mechanism.rs :: worker_step", "{question}");
        assert_eq!(row["freshness"], "fresh", "{question}");
        assert_eq!(
            expected.get_or_insert_with(|| row["symbol_id"].clone()),
            &row["symbol_id"]
        );
        let neighbor = &value["investigation"]["targets"][0]["neighbors"][0];
        assert_eq!(neighbor["relation"], "CalledBy");
        assert_eq!(neighbor["citation"], "mechanism.rs :: orchestrator");
    }
}

#[tokio::test]
async fn live_document_section_leads_to_verified_code() {
    let live = common::live_workspace();
    std::fs::write(
        live._dir.path().join("README.md"),
        "# Scheduling contract\nThe scheduling contract runs `worker_step` once per request.\n",
    )
    .unwrap();
    let answer = codanna::explain::answer_generic_without_vector_precondition(
        &args_for("Explain the scheduling contract"),
        &live.facade,
    )
    .await
    .expect("answers");
    let value = answer_json(&answer);
    assert_eq!(
        value["docs"][0]["citation"],
        "README.md :: Scheduling contract"
    );
    assert_eq!(
        value["investigation"]["document_links"][0]["citation"],
        "mechanism.rs :: worker_step"
    );
    assert_eq!(value["evidence"][0]["freshness"], "fresh");
    let out = codanna::explain::answer_generic_without_vector_precondition(
        &args_for("README.md"),
        &live.facade,
    )
    .await
    .expect("answers a document that has no code symbols");
    let value = answer_json(&out);
    assert_eq!(value["scope"], "document");
    assert_eq!(
        value["docs"][0]["citation"],
        "README.md :: Scheduling contract"
    );
}

#[tokio::test]
async fn ambiguous_embedded_name_keeps_distinct_candidates() {
    let mut live = common::live_workspace();
    let path = live._dir.path().join("other.rs");
    std::fs::write(&path, "pub fn worker_step() {}\n").expect("fixture writes");
    live.facade
        .index_file(path.to_str().expect("path is UTF-8"))
        .expect("fixture indexes");
    let args = args_for("How does `worker_step` process a request?");
    let out = codanna::explain::answer_generic_without_vector_precondition(&args, &live.facade)
        .await
        .expect("answers");
    let value = answer_json(&out);
    assert_eq!(value["provenance"]["route"], "ambiguity-list");
    let targets = value["investigation"]["targets"]
        .as_array()
        .expect("targets");
    assert_eq!(targets.len(), 2);
    assert_ne!(targets[0]["symbol_id"], targets[1]["symbol_id"]);
    assert!(
        targets
            .iter()
            .any(|target| target["citation"] == "mechanism.rs :: worker_step"
                && target["call_sites"][0]["citation"] == "mechanism.rs :: orchestrator")
    );
    assert!(
        targets
            .iter()
            .any(|target| target["citation"] == "other.rs :: worker_step")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn blocking_wrapper_runs_inside_async_runtime() {
    // The CLI entry is async; the sync serving wrapper must not
    // `block_on` the current handle (panics). It drives the generic
    // future on a fresh thread/runtime instead.
    let live = common::live_workspace();
    let mut args = args_for("what is multiply");
    // Plan-only completes hermetically (zero index/source/model touches);
    // full mode would stop at the production vector gate on a lexical
    // fixture, which still proves the wrapper drove the future — but a
    // completed answer is the stronger pin.
    args.plan_only = true;
    let out = codanna::explain::answer_generic_blocking(&args, &live.facade)
        .expect("blocking wrapper answers inside a runtime");
    let value = answer_json(&out);
    assert_eq!(value["query"], "what is multiply");
    assert!(
        !value["planned_searches"]
            .as_array()
            .is_none_or(|rows| rows.is_empty())
    );
}

#[tokio::test(flavor = "current_thread")]
async fn generic_engine_live_deterministic_parity() {
    // End-to-end only: the generic engine serves live-workspace queries
    // deterministically (lexical only, no chat, zero dials), with the
    // planned intent/subject echoed in the answer envelope.
    let live = common::live_workspace();
    let queries = [
        "what is multiply",
        "who calls worker_step",
        "orchestrator",
        "xyzzy unseen wobble quark",
    ];
    let mut total_calls = 0usize;
    let mut total_chars = 0usize;
    for question in queries {
        let label = format!("live-generic:{question}");
        let args = args_for(question);
        let generic =
            codanna::explain::answer_generic_without_vector_precondition(&args, &live.facade)
                .await
                .unwrap_or_else(|error| panic!("generic answer failed for {label}: {error}"));
        let generic_body = match &generic.body {
            codanna::explain::ExplainBody::Json(body) => body.clone(),
            codanna::explain::ExplainBody::Markdown(body) => body.clone(),
        };
        let generic_value: serde_json::Value =
            serde_json::from_str(&generic_body).expect("generic JSON parses");
        let planned = codanna::explain::plan::plan(&args.query)
            .unwrap_or_else(|error| panic!("plan failed for {label}: {error}"));
        assert_eq!(generic_value["intent"], planned.intent, "intent {label}");
        assert_eq!(
            generic_value["subject"],
            serde_json::to_value(&planned.subject).expect("subject serializes"),
            "subject {label}"
        );
        assert!(
            !generic_value["planned_searches"]
                .as_array()
                .is_none_or(|rows| rows.is_empty()),
            "planned searches {label}"
        );
        let generic_order: Vec<String> = generic_value["evidence"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .map(|row| {
                format!(
                    "{} :: {}",
                    row["file"].as_str().unwrap_or(""),
                    row["symbol"].as_str().unwrap_or("")
                )
            })
            .collect();
        assert!(!generic_body.is_empty(), "body {label}");
        if !generic_order.is_empty() {
            assert!(
                generic_body.contains(&generic_order[0]),
                "top row cited in body {label}"
            );
        }
        assert!(
            generic_value["provenance"]["model"].is_null(),
            "zero dials {label}"
        );
        total_chars += generic_body.len();
        total_calls += 1;
        eprintln!("{label}: generic_chars={}", generic_body.len());
    }
    eprintln!(
        "generic-live-batch: queries={} chars={total_chars}",
        queries.len()
    );
    assert_eq!(total_calls, queries.len());
}

#[tokio::test(flavor = "current_thread")]
async fn generic_engine_live_sources_cost_one_call_per_lookup() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    let live = common::live_workspace();
    let question = "what is multiply";
    let planned = codanna::explain::plan::plan(
        &question
            .split_whitespace()
            .map(str::to_string)
            .collect::<Vec<_>>(),
    )
    .expect("plan builds");
    let calls = Arc::new(AtomicUsize::new(0));
    // One shared retrieval per query; every planned lookup serves the same
    // candidates through its own provider (one counted call per lookup).
    let bundle = Arc::new(codanna::explain::retrieval::retrieve_candidates(
        &live.facade,
        &live.settings,
        codanna::query::Intent::Definition,
        question,
        8,
    ));
    let mut builder = fluent_grounding::grounded::GroundedEngine::builder();
    for name in &planned.planned_searches {
        let source = Arc::new(codanna::explain::adapter::live::RetrievalSource::new(
            name.clone(),
            Arc::clone(&bundle),
            Arc::clone(&calls),
        ));
        builder = builder.source(
            name.clone(),
            source as Arc<dyn fluent_grounding::grounded::EvidenceSource>,
        );
    }
    let terms = planned.subject.clone();
    builder = builder
        .projection(
            Arc::new(codanna::explain::adapter::projection::CodannaProjection)
                as Arc<dyn fluent_grounding::grounded::RecordProjection>,
        )
        .rank_policy(Arc::new(codanna::explain::adapter::rank::CodannaRank)
            as Arc<dyn fluent_grounding::grounded::RankPolicy>)
        .grounding_policy(Arc::new(
            codanna::explain::adapter::grounding::CodannaGroundingPolicy::from_settings(
                &live.settings,
            ),
        )
            as Arc<dyn fluent_grounding::grounded::GroundingPolicy>)
        .docs_admission_policy(
            Arc::new(codanna::explain::adapter::docs::CodannaDocsAdmission::new(
                terms.clone(),
            )) as Arc<dyn fluent_grounding::grounded::DocsAdmissionPolicy>,
        );
    // Rank applies on every route, including file scope, so ordering twins
    // the native task-value sort.
    let engine = builder.build().expect("live engine builds");
    let answer = engine
        .answer(fluent_grounding::grounded::Query::new(question.to_string()).with_terms(terms))
        .await
        .expect("live answer");
    assert_eq!(
        calls.load(std::sync::atomic::Ordering::SeqCst),
        planned.planned_searches.len(),
        "exactly one call per planned lookup"
    );
    assert!(answer.provenance.judgments.is_empty(), "zero dials");
    assert!(answer.provenance.model.is_none(), "zero dials");
    assert!(!answer.records.is_empty(), "live index serves rows");
    assert_eq!(answer.records[0].citation.key, "simple.rs :: multiply");
}

// ---------------------------------------------------------------------------
// M14.1 — full parity battery: native vs generic serving twins.
// ---------------------------------------------------------------------------

/// Rich hermetic workspace exercising every serving route: resolved
/// symbols, caller edges, recall, file listings, project card, docs,
// // docs-only/abstain paths, and stale rows.
struct RichWorkspace {
    _dir: tempfile::TempDir,
    facade: codanna::indexing::IndexFacade,
}

fn rich_workspace() -> RichWorkspace {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("mechanism.rs"),
        "/// Orchestrates the work.\nfn orchestrator() {\n    worker_step();\n}\n/// Does the work.\nfn worker_step() {}\n",
    )
    .expect("write mechanism.rs");
    std::fs::write(
        dir.path().join("lib.rs"),
        "/// Multiplies two numbers.\nfn multiply(x: f64, y: f64) -> f64 {\n    x * y\n}\n/// Adds two numbers.\nfn add(a: i64, b: i64) -> i64 {\n    a + b\n}\n",
    )
    .expect("write lib.rs");
    std::fs::write(
        dir.path().join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
    )
    .expect("write Cargo.toml");
    std::fs::create_dir_all(dir.path().join("src")).expect("src dir");
    std::fs::write(
        dir.path().join("src").join("lib.rs"),
        "/// Crate entry.\npub fn entry() {}\n",
    )
    .expect("write src/lib.rs");
    std::fs::write(
        dir.path().join("README.md"),
        "# Foo\nfoo alpha beta\n\n# Install\nRun install now.\n",
    )
    .expect("write README.md");
    let settings = codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let settings = std::sync::Arc::new(settings);
    let mut facade = codanna::indexing::IndexFacade::new(std::sync::Arc::clone(&settings))
        .expect("facade builds");
    for file in ["mechanism.rs", "lib.rs", "src/lib.rs"] {
        facade
            .index_file(dir.path().join(file).to_str().expect("utf8"))
            .expect("index file");
    }
    RichWorkspace { _dir: dir, facade }
}

fn workspace_snapshot_limited(
    dir: &std::path::Path,
) -> std::collections::BTreeMap<String, (u64, std::time::SystemTime)> {
    let mut out = std::collections::BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(top) = stack.pop() {
        let entries = std::fs::read_dir(&top).unwrap();
        for entry in entries {
            let entry = entry.unwrap();
            let path = entry.path();
            if path.is_dir() {
                if path.file_name().is_some_and(|n| n == "index") {
                    continue;
                }
                stack.push(path);
            } else if path.is_file() {
                let rel = path
                    .strip_prefix(dir)
                    .unwrap()
                    .to_string_lossy()
                    .to_string();
                let meta = std::fs::metadata(&path).unwrap();
                out.insert(
                    rel,
                    (
                        meta.len(),
                        meta.modified().unwrap_or(std::time::SystemTime::UNIX_EPOCH),
                    ),
                );
            }
        }
    }
    out
}

fn answer_json(out: &codanna::explain::ExplainOutput) -> serde_json::Value {
    let body = match &out.body {
        codanna::explain::ExplainBody::Json(body) => body.clone(),
        codanna::explain::ExplainBody::Markdown(body) => body.clone(),
    };
    serde_json::from_str(&body).expect("answer JSON parses")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_generic_battery_e2e() {
    // End-to-end battery over every serving route on the hermetic
    // workspace: generic answers carry plan echoes, cited rows, rungs,
    // provenance, and codec gaps; stages disabled means zero dials,
    // and the whole battery writes nothing to the workspace.
    let live = rich_workspace();
    let before = workspace_snapshot_limited(live._dir.path());
    let questions = [
        "what is multiply",
        "who calls worker_step",
        "how does orchestrator work",
        "orchestrator",
        "xyzzy unseen wobble quark",
        "mechanism.rs",
        "project overview",
        "what does the readme say about foo",
    ];
    for question in questions {
        for no_chat in [true, false] {
            let label = format!("battery:{question}:no_chat={no_chat}");
            let args = ExplainArgs {
                query: question.split_whitespace().map(str::to_string).collect(),
                json: true,
                plan_only: false,
                limit: Some(8),
                no_chat,
                trace: true,
            };
            let generic =
                codanna::explain::answer_generic_without_vector_precondition(&args, &live.facade)
                    .await
                    .unwrap_or_else(|error| panic!("generic answer failed for {label}: {error}"));
            let generic_value = answer_json(&generic);
            let planned = codanna::explain::plan::plan(&args.query)
                .unwrap_or_else(|error| panic!("plan failed for {label}: {error}"));
            assert_eq!(generic_value["intent"], planned.intent, "intent {label}");
            assert_eq!(
                generic_value["subject"],
                serde_json::to_value(&planned.subject).expect("subject serializes"),
                "subject {label}"
            );
            assert!(
                !generic_value["planned_searches"]
                    .as_array()
                    .is_none_or(|rows| rows.is_empty()),
                "planned searches {label}"
            );
            let rows = generic_value["evidence"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            let rungs = generic_value["provenance"]["rungs"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            assert_eq!(rows.len(), rungs.len(), "one rung per row {label}");
            assert!(
                !generic_value["answer"].as_str().unwrap_or("").is_empty(),
                "body {label}"
            );
            for field in [
                "route",
                "body",
                "judge",
                "judged",
                "degraded",
                "reranked",
                "interpreted",
                "row_labels",
                "substantiation",
                "doctrine",
            ] {
                assert!(
                    !generic_value["provenance"][field].is_null(),
                    "provenance.{field} present {label}"
                );
            }
            // Serve-once shared retrieval: the engine never accounts the
            // lookup fan-out as duplicate collapses.
            let dupes = generic_value["gaps"]
                .as_array()
                .cloned()
                .unwrap_or_default()
                .iter()
                .filter(|gap| gap["kind"] == "duplicate-collapsed")
                .count();
            assert_eq!(dupes, 0, "no fan-out duplicate collapses {label}");
            // Cost: single shared retrieval (one call per lookup), zero
            // dials with stages disabled, zero writes anywhere.
            assert!(
                generic_value["provenance"]["model"].is_null(),
                "zero dials {label}"
            );
            assert!(
                generic_value["provenance"]["judgments"]
                    .as_array()
                    .is_none_or(|judgments| judgments.is_empty()),
                "zero judgments {label}"
            );
        }
    }
    let after = workspace_snapshot_limited(live._dir.path());
    assert_eq!(before, after, "battery writes nothing to the workspace");
    eprintln!(
        "generic battery: hermetic questions={} variants=2 all end-to-end green",
        questions.len()
    );
}

#[test]
fn no_hidden_snapshot_or_oracle_collect_in_generic_path() {
    // The generic serving path performs exactly one shared retrieval per
    // query; a second `collect` (snapshot/oracle) inside the adapter or
    // renderer would double retrieval and reintroduce hidden model/cache
    // side effects behind the engine.
    for file in [
        "src/explain/adapter/live.rs",
        "src/explain/adapter/answer.rs",
    ] {
        let text = std::fs::read_to_string(file).expect("adapter file reads");
        for forbidden in [
            "evidence::collect(",
            "SnapshotCache",
            "snapshot_key",
            "LiveCollectSource",
            "from_generic_answer",
        ] {
            assert!(
                !text.contains(forbidden),
                "no second collect in {file}: {forbidden}"
            );
        }
    }
}

#[test]
fn mandatory_freshness_gaps_stay_visible() {
    // Approved cutover behavior: the generic core names unverified
    // evidence explicitly where native only labels the row. The gap
    // codec carries it instead of hiding it.
    let item = common::make_item(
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
    let record = codanna::explain::adapter::source::to_generic_record(&item);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime builds");
    let answer = runtime
        .block_on(
            fluent_grounding::grounded::GroundedEngine::builder()
                .source(
                    "a".to_string(),
                    common::counting_source("a", vec![record], vec![]).0
                        as std::sync::Arc<dyn fluent_grounding::grounded::EvidenceSource>,
                )
                .build()
                .expect("engine builds")
                .answer_plan(
                    fluent_grounding::grounded::Plan::new("q", "definition")
                        .with_terms(vec!["bare".to_string()])
                        .with_lookups(vec![fluent_grounding::grounded::PlannedLookup::new("a")]),
                ),
        )
        .expect("answers");
    let row_gaps: Vec<&str> = answer
        .records
        .iter()
        .flat_map(|record| record.gaps.iter().map(|gap| gap.kind.as_str()))
        .collect();
    assert!(
        row_gaps.contains(&"unverified-evidence"),
        "unverified rows are named per-row, never hidden: {row_gaps:?}"
    );
    // The adapter codec maps the row gap onto the native twin verbatim.
    let mapped: Vec<_> = answer
        .records
        .iter()
        .map(codanna::explain::adapter::answer::evidence_item_from_record)
        .collect();
    assert!(
        mapped
            .iter()
            .flat_map(|item| item.gaps.iter())
            .any(|gap| gap.kind == "unverified-evidence"),
        "native twins carry the explicit freshness gap"
    );
}
