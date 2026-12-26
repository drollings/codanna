//! Compact Markdown contract: terse lookup/caller shapes, bounded mechanism
//! disclosure, token-safe trimming, and complete JSON twin parity.

use codanna::config::Settings;
use codanna::explain::docs::DocSection;
use codanna::explain::evidence::EvidenceItem;
use codanna::explain::investigation::Candidate;
use codanna::explain::render::{
    Answer, DoctrineProvenance, PRESENTATION_CONCISE, PRESENTATION_LEGACY, Provenance,
    Substantiation, answer_caveats, render_answer_json, render_answer_json_with_policy,
    render_markdown, render_markdown_with_policy,
};
use codanna::explain::snippet::{CallSite, SourceSnippet};
use codanna::explain::synthesize::ModelIdentity;
use codanna::query::{
    Freshness, Gap, apply_budget_with_fences, build_card, render_card, render_card_with_fences,
};

fn item(symbol: &str, file: &str, kind: &str) -> EvidenceItem {
    EvidenceItem {
        file: file.to_string(),
        symbol: symbol.to_string(),
        symbol_id: symbol
            .bytes()
            .fold(1u32, |acc, byte| acc.wrapping_mul(31) ^ u32::from(byte)),
        start_line: 1,
        kind: kind.to_string(),
        signature: format!("pub fn {symbol}() -> u32"),
        doc: format!("Does {symbol} work."),
        is_test: None,
        visibility: None,
        language_id: None,
        callers: vec!["caller_one".to_string()],
        callees: vec!["callee_one".to_string()],
        gaps: Vec::new(),
        freshness: Freshness::Fresh,
        judge: None,
        domain: None,
        excerpt: format!("fn {symbol}()"),
        recall_rungs: Vec::new(),
        implements_arrival: false,
        fused_standing: 0,
        snippet: None,
        usage: Vec::new(),
    }
}

fn answer(
    intent: &str,
    body: &str,
    items: Vec<EvidenceItem>,
    docs: Vec<DocSection>,
    gaps: Vec<Gap>,
) -> Answer {
    let terms: Vec<String> = items.iter().map(|row| row.symbol.clone()).collect();
    let mut row_labels = std::collections::BTreeMap::new();
    row_labels.insert("unjudged".to_string(), items.len());
    Answer {
        investigation: Default::default(),
        query: format!(
            "question about {}",
            items.first().map_or("none", |item| item.symbol.as_str())
        ),
        intent: intent.to_string(),
        confidence: 0.85,
        subject: terms.clone(),
        terms,
        domain: "general".to_string(),
        scope: "multi-symbol".to_string(),
        planned_searches: vec!["find_symbol".to_string()],
        body: body.to_string(),
        evidence: items,
        docs,
        gaps,
        provenance: Provenance {
            route: "ladder recall (lexical)".to_string(),
            body_source: "deterministic digest".to_string(),
            auth: "disabled: decision gate off".to_string(),
            judged: 0,
            rungs: Vec::new(),
            degraded: false,
            model: None,
            model_identity: ModelIdentity::from_settings(&Settings::default(), false),
            reranked: false,
            followup: Vec::new(),
            interpreted: false,
            doctrine: DoctrineProvenance {
                abstained: false,
                reasons: Vec::new(),
            },
            row_labels,
            substantiation: Substantiation::Grounded,
        },
    }
}

fn assert_caveat_twin(answer: &Answer, markdown: &str) -> serde_json::Value {
    let json = render_answer_json(answer);
    for caveat in answer_caveats(answer) {
        assert!(
            markdown.contains(&format!("> Caveat: {caveat}")),
            "markdown carries shared caveat {caveat:?}:\n{markdown}"
        );
    }
    let json_caveats: Vec<&str> = json["caveats"]
        .as_array()
        .expect("caveats array")
        .iter()
        .filter_map(|value| value.as_str())
        .collect();
    assert_eq!(
        json_caveats,
        answer_caveats(answer),
        "JSON caveats use the one shared owner"
    );
    json
}

#[test]
fn card_budget_fence_repair_closes_open_blocks_only_behind_gate() {
    use codanna::documents::tree::open_fence_marker;
    use codanna::query::Intent;
    assert!(!Settings::default().presentation.card_closed_fences);
    let over = format!(
        "# Demo\n```rust\n{}\n",
        "let long_line = \"still inside a fenced code block\";\n".repeat(400)
    );
    let legacy_text = "```rust\nlet x = 1;\n";
    let (legacy_short, legacy_gap) =
        apply_budget_with_fences(legacy_text, Intent::Orientation, false);
    assert!(legacy_gap.is_none());
    assert_eq!(legacy_short, legacy_text, "gate off leaves bytes unchanged");
    assert!(open_fence_marker(&legacy_short).is_some());

    let (closed_short, _) = apply_budget_with_fences(legacy_text, Intent::Orientation, true);
    assert!(
        open_fence_marker(&closed_short).is_none(),
        "open fence closed: {closed_short}"
    );
    assert!(closed_short.trim_end().ends_with("```"));

    let (off_over, off_gap) = apply_budget_with_fences(&over, Intent::Orientation, false);
    assert!(off_gap.is_some(), "overflow labelled");
    assert!(
        open_fence_marker(&off_over).is_some(),
        "gate off keeps legacy cut"
    );
    let (on_over, on_gap) = apply_budget_with_fences(&over, Intent::Orientation, true);
    assert!(on_gap.is_some(), "overflow still labelled");
    assert!(
        open_fence_marker(&on_over).is_none(),
        "gate on closes truncated fence"
    );
    assert!(
        on_over.chars().count() <= codanna::query::budget_for(Intent::Orientation),
        "closed fence stays within the card budget"
    );

    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("Cargo.toml"),
        "[package]\nname = \"fence-demo\"\nversion = \"0.1.0\"\n",
    )
    .expect("manifest");
    std::fs::write(
        dir.path().join("README.md"),
        "# Fence demo\n\n```rust\nlet unfinished = 1;\n",
    )
    .expect("readme");
    let card = build_card(dir.path());
    let (legacy_card, _) = render_card(&card);
    let (off_card, _) = render_card_with_fences(&card, false);
    assert_eq!(legacy_card, off_card, "gate-off card bytes unchanged");
    assert!(open_fence_marker(&legacy_card).is_some());
    let (on_card, _) = render_card_with_fences(&card, true);
    assert!(
        open_fence_marker(&on_card).is_none(),
        "card README fence closed: {on_card}"
    );
}

#[test]
fn lookup_markdown_is_terse_at_token_boundaries_and_json_stays_complete() {
    let mut first = item("alpha_lookup", "src/config/mod.rs", "Function");
    first.signature =
        "pub(crate) fn alpha_lookup(&self, very_long_parameter_name_that_must_stay_whole: SomeType) -> OutputType"
            .to_string();
    first.doc = "Resolve the alpha lookup value.".to_string();
    first.callers = vec!["noisy_caller_name".to_string()];
    first.callees = vec!["noisy_callee_name".to_string()];
    first.snippet = Some(SourceSnippet {
        text: (1..=12)
            .map(|line| format!("line_{line}();"))
            .collect::<Vec<_>>()
            .join("\n"),
        start_line: 1,
        end_line: 12,
        spans: vec![(1, 12)],
        total_lines: 12,
        truncated: false,
        reanchored: false,
        focused: false,
    });
    let mut second = item("beta_lookup", "src/config/layered.rs", "Function");
    second.signature = "pub fn beta_lookup() -> bool".to_string();
    let mut third = item("gamma_lookup", "src/config/paths.rs", "Function");
    third.signature = "pub fn gamma_lookup() -> bool".to_string();
    let answer = answer(
        "definition",
        "### heading\n",
        vec![first.clone(), second, third],
        Vec::new(),
        Vec::new(),
    );
    let markdown = render_markdown(&answer, false);
    assert!(
        markdown.len() <= 2_000,
        "lookup keeps core info without noisy accounting ({} bytes):\n{markdown}",
        markdown.len()
    );
    assert!(
        markdown.find("alpha_lookup").unwrap() < markdown.find("beta_lookup").unwrap(),
        "best match leads:\n{markdown}"
    );
    for symbol in ["alpha_lookup", "beta_lookup", "gamma_lookup"] {
        assert!(
            markdown.contains(symbol),
            "served citation list is kept ({symbol}):\n{markdown}"
        );
    }
    assert!(
        markdown.contains("`src/config/mod.rs :: alpha_lookup`"),
        "citation identity survives:\n{markdown}"
    );
    assert!(
        markdown.contains("Resolve the alpha lookup value."),
        "brief row description is shown:\n{markdown}"
    );
    assert!(
        !markdown.contains("pub fn") && !markdown.contains("pub(crate) fn"),
        "visibility prefix noise is trimmed:\n{markdown}"
    );
    assert!(
        !markdown.contains("noisy_caller_name") && !markdown.contains("noisy_callee_name"),
        "caller/callee noise is absent on definition lookups:\n{markdown}"
    );
    assert!(
        markdown.contains("## Code") && markdown.contains("line_1();"),
        "function body snippet is included:\n{markdown}"
    );
    assert!(
        !markdown.contains("row(s) omitted"),
        "served citations are not stripped behind a view cap:\n{markdown}"
    );
    assert!(
        !markdown.contains("very_long_parameter_name_that_must_stay_who…"),
        "token boundary is respected, never cut mid-identifier:\n{markdown}"
    );
    let json = assert_caveat_twin(&answer, &markdown);
    assert_eq!(
        json["evidence"].as_array().expect("evidence").len(),
        3,
        "JSON keeps every served row"
    );
    assert_eq!(
        json["evidence"][0]["signature"],
        serde_json::json!(first.signature),
        "JSON keeps the complete signature"
    );
    assert_eq!(
        json["evidence"][0]["callers"],
        serde_json::json!(["noisy_caller_name"])
    );
    assert!(json["evidence"][0]["snippet"].is_object());
}

#[test]
fn who_calls_markdown_is_compact_and_keeps_caller_context() {
    let mut target = item("target_worker", "src/indexing/pipeline/mod.rs", "Function");
    target.signature = "pub fn target_worker(input: &str) -> Result<()>".to_string();
    target.doc = "Runs one indexed worker step.".to_string();
    target.callers = vec!["caller_alpha".to_string()];
    target.callees = vec!["internal_worker_callee".to_string()];
    let mut items = vec![target];
    for name in [
        "caller_alpha",
        "caller_beta",
        "caller_gamma",
        "caller_delta",
        "caller_epsilon",
    ] {
        let mut caller = item(name, "src/indexing/pipeline/workers.rs", "Function");
        caller.signature = format!("fn {name}(ctx: &Ctx) -> Result<()>");
        caller.doc = format!("Calls {name} path.");
        caller.callers.clear();
        caller.callees = vec!["target_worker".to_string()];
        items.push(caller);
    }
    let mut answer = answer(
        "caller_seeking",
        "### heading\n",
        items,
        Vec::new(),
        Vec::new(),
    );
    // Caller rows are the answer even when their own names do not share the
    // question terms; the caller intent keeps them structural.
    answer.terms = vec!["target_worker".to_string()];
    let markdown = render_markdown(&answer, false);
    assert!(
        markdown.contains("`src/indexing/pipeline/mod.rs :: target_worker`"),
        "target citation present:\n{markdown}"
    );
    assert!(
        markdown.contains("callers:") && markdown.contains("caller_beta"),
        "caller context and caller rows are shown:\n{markdown}"
    );
    assert!(
        markdown.contains("Calls caller_beta path."),
        "caller row description is shown:\n{markdown}"
    );
    assert!(
        markdown.contains("caller_epsilon"),
        "all served caller citations are kept:\n{markdown}"
    );
    assert!(
        !markdown.contains("internal_worker_callee"),
        "callee noise is suppressed on caller questions:\n{markdown}"
    );
    assert!(
        !markdown.contains("row(s) omitted"),
        "served caller citations are not stripped:\n{markdown}"
    );
    let json = assert_caveat_twin(&answer, &markdown);
    assert_eq!(json["evidence"].as_array().expect("evidence").len(), 6);
}

#[test]
fn mechanism_markdown_is_progressive_and_bounded() {
    let mut items = Vec::new();
    for index in 0..8 {
        let mut row = item(
            &format!("worker_step_{index}"),
            &format!("src/indexing/pipeline/stage_{index}.rs"),
            "Function",
        );
        row.signature = format!(
            "pub fn worker_step_{index}(input: &IndexWriteBatch, settings: &Settings, ctx: &mut PipelineCtx) -> PipelineResult<ParsedFile>"
        );
        row.doc = format!(
            "Step {index} handles one pipeline stage with a long explanatory sentence that keeps going for width."
        );
        if index == 0 {
            row.snippet = Some(SourceSnippet {
                text: (1..=12)
                    .map(|line| format!("    step_line_{line}();"))
                    .collect::<Vec<_>>()
                    .join("\n"),
                start_line: 10,
                end_line: 21,
                spans: vec![(10, 21)],
                total_lines: 12,
                truncated: false,
                reanchored: false,
                focused: false,
            });
            row.usage = vec![CallSite {
                file: "src/indexing/facade.rs".to_string(),
                symbol: "run".to_string(),
                line: 42,
                text: "let out = worker_step_0(&batch, settings, &mut ctx);".to_string(),
            }];
        }
        items.push(row);
    }
    let docs = vec![DocSection {
        heading_path: Vec::new(),
        file: "README.md".to_string(),
        heading: "Indexing pipeline".to_string(),
        start_line: 10,
        end_line: 20,
        total_lines: 10,
        text: "# Indexing pipeline\n\nIndexing runs the pipeline stages in order and persists the result.\nAnother line of context.".to_string(),
        truncated: false,
        coverage: 2,
        heading_hit: true,
        heading_focus: 1.0,
        store_verified: true,
        branch: None,
    }];
    let gaps = vec![Gap {
        kind: "source-unavailable".to_string(),
        detail: "documentation store unavailable; live docs used".to_string(),
    }];
    let answer = answer("conceptual", "### heading\n", items, docs, gaps);
    let markdown = render_markdown(&answer, false);
    assert!(
        markdown.find("worker_step_0").unwrap() < markdown.find("worker_step_1").unwrap(),
        "answer leads with the best match:\n{markdown}"
    );
    for index in 0..8 {
        assert!(
            markdown.contains(&format!("worker_step_{index}")),
            "all served mechanism citations are kept ({index}):\n{markdown}"
        );
    }
    assert!(
        markdown.contains("## Docs") && markdown.contains("`README.md :: Indexing pipeline`"),
        "documentation cites its section:\n{markdown}"
    );
    assert!(
        markdown.contains("## Code") && markdown.contains("step_line_10();"),
        "mechanism expands the function body within the 80-line window:\n{markdown}"
    );
    assert!(
        !markdown.contains("Showing"),
        "short bodies are not labelled truncated:\n{markdown}"
    );
    assert!(
        !markdown.contains("row(s) omitted"),
        "served citations are not stripped:\n{markdown}"
    );
    assert!(
        markdown.contains("> Caveat: documentation store unavailable"),
        "shared caveat appears:\n{markdown}"
    );
    let json = assert_caveat_twin(&answer, &markdown);
    assert_eq!(json["evidence"].as_array().expect("evidence").len(), 8);
    assert_eq!(json["docs"].as_array().expect("docs").len(), 1);
    assert_eq!(json["gaps"].as_array().expect("gaps").len(), 1);
}

#[test]
fn served_limit_and_descriptions_are_kept_in_the_citation_list() {
    let mut items = Vec::new();
    for index in 0..20 {
        let mut row = item(
            &format!("limit_item_{index}"),
            &format!("src/limit/item_{index}.rs"),
            "Function",
        );
        row.signature = format!("pub fn limit_item_{index}() -> u32");
        row.doc = format!("Description for limit item {index}.");
        items.push(row);
    }
    let answer = answer("definition", "### heading\n", items, Vec::new(), Vec::new());
    let markdown = render_markdown(&answer, false);
    for index in 0..20 {
        assert!(
            markdown.contains(&format!("src/limit/item_{index}.rs :: limit_item_{index}")),
            "served row {index} is not stripped:\n{markdown}"
        );
        assert!(
            markdown.contains(&format!("Description for limit item {index}.")),
            "description for row {index} is shown:\n{markdown}"
        );
    }
    assert!(!markdown.contains("row(s) omitted"));
}

#[test]
fn function_body_serves_the_whole_block() {
    let mut row = item("long_function", "src/demo.rs", "Function");
    row.signature = "pub fn long_function() {".to_string();
    row.doc = "Long function.".to_string();
    row.snippet = Some(SourceSnippet {
        text: (1..=100)
            .map(|line| format!("    step_{line}();"))
            .collect::<Vec<_>>()
            .join("\n"),
        start_line: 1,
        end_line: 100,
        spans: vec![(1, 100)],
        total_lines: 100,
        truncated: false,
        reanchored: false,
        focused: false,
    });
    let answer = answer(
        "definition",
        "### heading\n",
        vec![row],
        Vec::new(),
        Vec::new(),
    );
    let markdown = render_markdown(&answer, false);
    assert!(markdown.contains("## Code"));
    assert!(
        markdown.contains("step_100();"),
        "the whole block is shown, past any former 80-line window:\n{markdown}"
    );
    assert!(
        markdown.contains("lines 1-100"),
        "the citation names the beginning/ending lines:\n{markdown}"
    );
    assert!(
        !markdown.contains("Showing"),
        "nothing is withheld, so no truncation note:\n{markdown}"
    );
}

#[test]
fn grounding_doubt_is_visible_in_default_markdown_and_trace() {
    let mut answer = answer(
        "conceptual",
        "Grounding did not substantiate the question; the indexed rows below are leads.\n\n### heading\n",
        vec![item("alpha_worker", "src/alpha.rs", "Function")],
        Vec::new(),
        vec![Gap {
            kind: "abstain".to_string(),
            detail: "no kept rows after grounding (floor 2, margin 0.2)".to_string(),
        }],
    );
    answer.investigation.selection.trimmed_record_ids =
        vec![fluent_grounding::grounded::model::vocabulary::EvidenceId(
            "trimmed-id".to_string(),
        )];
    answer.investigation.omitted_candidates.push(Candidate {
        evidence_id: "src/alpha.rs:1".to_string(),
        citation: "src/alpha.rs :: alpha_worker".to_string(),
        symbol_id: 1,
        kind: "Function".to_string(),
        freshness: "fresh",
        phase: "acquisition-cap",
        reason: "serving-cap-before-live-verification",
    });

    let default = render_markdown(&answer, false);
    assert!(
        default.contains("`src/alpha.rs :: alpha_worker`"),
        "answer row remains:\n{default}"
    );
    // Exact twin parity: grounding doubt (caveat + digest lead) is
    // visible in default Markdown exactly as JSON carries it; only
    // candidate accounting stays trace-only.
    for shown in ["Grounding abstained", "Grounding did not substantiate"] {
        assert!(
            default.contains(shown),
            "default output shows {shown:?}:\n{default}"
        );
    }
    for hidden in ["ranked candidate", "acquisition cap"] {
        assert!(
            !default.contains(hidden),
            "default output hides accounting {hidden:?}:\n{default}"
        );
    }
    let default_caveats: Vec<&str> = default
        .lines()
        .filter_map(|line| line.strip_prefix("> Caveat: "))
        .collect();
    assert_eq!(
        default_caveats,
        answer_caveats(&answer),
        "default markdown caveat lines equal the shared owner in order"
    );
    assert!(
        default.contains(
            "Grounding did not substantiate the question; the indexed rows below are leads."
        ),
        "digest lead parity in default mode:\n{default}"
    );

    let verbose = render_markdown(&answer, true);
    for shown in [
        "Grounding abstained",
        "Grounding did not substantiate",
        "ranked candidate",
        "acquisition cap",
    ] {
        assert!(
            verbose.contains(shown),
            "verbose output restores {shown:?}:\n{verbose}"
        );
    }
    let trace_caveats: Vec<&str> = verbose
        .lines()
        .filter_map(|line| line.strip_prefix("> Caveat: "))
        .collect();
    assert_eq!(
        trace_caveats,
        answer_caveats(&answer),
        "trace never removes caveats"
    );

    let json = render_answer_json(&answer);
    assert!(
        json["caveats"]
            .as_array()
            .expect("caveats")
            .iter()
            .any(|caveat| caveat
                .as_str()
                .is_some_and(|caveat| caveat.starts_with("Grounding abstained"))),
        "JSON keeps the complete caveat list: {json}"
    );
    assert_eq!(
        json["gaps"].as_array().expect("gaps").len(),
        1,
        "JSON keeps the complete gap list"
    );
}

#[test]
fn json_twin_keeps_complete_fields_when_markdown_omits_view_rows() {
    let mut rows = Vec::new();
    for index in 0..4 {
        let mut row = item(
            &format!("axis_{index}"),
            &format!("src/axis_{index}.rs"),
            "Function",
        );
        row.signature = format!("pub fn axis_{index}(value: u32) -> u32");
        row.doc = format!("Axis {index} helper.");
        row.freshness = if index == 3 {
            Freshness::Stale
        } else {
            Freshness::Fresh
        };
        rows.push(row);
    }
    let answer = answer(
        "definition",
        "body prose",
        rows,
        Vec::new(),
        vec![Gap {
            kind: "ambiguity".to_string(),
            detail:
                "'axis' matches 4 symbol(s): symbol_id:1, symbol_id:2, symbol_id:3, symbol_id:4"
                    .to_string(),
        }],
    );
    let markdown = render_markdown(&answer, false);
    let json = assert_caveat_twin(&answer, &markdown);
    let evidence = json["evidence"].as_array().expect("evidence");
    assert_eq!(evidence.len(), 4);
    assert_eq!(evidence[3]["freshness"], serde_json::json!("stale"));
    assert!(json["answer"].is_string());
    for index in 0..4 {
        assert!(
            markdown.contains(&format!("axis_{index}")),
            "all served citations including stale rows remain ({index}):\n{markdown}"
        );
    }
    assert!(markdown.contains("[stale excerpt]"));
}

fn gated_policy(
    inline_absence_gap: bool,
    ambiguous_identity: bool,
) -> codanna::explain::render::PresentationPolicy {
    let mut policy = PRESENTATION_CONCISE;
    policy.inline_absence_gap = inline_absence_gap;
    policy.ambiguous_identity = ambiguous_identity;
    policy
}

#[test]
fn inline_absence_premise_caveats_are_gated_and_twin_parity() {
    let row = item("alpha", "src/lib.rs", "Function");
    let mut answer = answer(
        "conceptual",
        "body prose",
        vec![row],
        Vec::new(),
        vec![
            Gap {
                kind: "unresolved-reference".to_string(),
                detail: "'DependencyGraph' did not resolve in the indexed workspace".to_string(),
            },
            Gap {
                kind: "no-definition".to_string(),
                detail: "'MissingThing' matches no indexed symbol".to_string(),
            },
            Gap {
                kind: "absent-subject-capped".to_string(),
                detail: "serving 3 of 5 rows; unresolved reference has no subject-matching witness or qualified documentation".to_string(),
            },
            Gap {
                kind: "premise-unavailable".to_string(),
                detail: "serving 0 of 0 rows; no served row or qualified documentation grounds the named entity/technology premise (graph database)".to_string(),
            },
        ],
    );
    answer.subject = vec!["missingthing".to_string()];
    answer.terms = vec!["missingthing".to_string()];
    let off_md = render_markdown_with_policy(&answer, false, &PRESENTATION_LEGACY);
    let off_json = render_answer_json_with_policy(&answer, &PRESENTATION_LEGACY);
    let legacy_md = render_markdown(&answer, false);
    let legacy_json = render_answer_json(&answer);
    assert_eq!(off_md, legacy_md, "gate-off Markdown bytes unchanged");
    assert_eq!(off_json, legacy_json, "gate-off JSON bytes unchanged");
    assert!(!off_md.contains("Unresolved reference:"));
    assert!(!off_md.contains("absent-subject"));
    assert!(!off_md.contains("premise-unavailable"));

    let policy = gated_policy(true, false);
    let md = render_markdown_with_policy(&answer, false, &policy);
    let json = render_answer_json_with_policy(&answer, &policy);
    let caveats: Vec<String> = json["caveats"]
        .as_array()
        .expect("caveats")
        .iter()
        .map(|value| value.as_str().expect("caveat").to_string())
        .collect();
    assert!(
        caveats.iter().any(|c| c.contains("Unresolved reference:")),
        "{caveats:?}"
    );
    assert!(
        caveats.iter().any(|c| c.contains("Not found:")),
        "{caveats:?}"
    );
    assert!(
        caveats.iter().any(|c| c.starts_with("serving 3 of 5")),
        "{caveats:?}"
    );
    assert!(
        caveats.iter().any(|c| c.starts_with("serving 0 of 0")),
        "{caveats:?}"
    );
    for caveat in &caveats {
        assert!(md.contains(&format!("> Caveat: {caveat}")), "{caveat}");
        assert!(caveat.len() <= 240, "bounded caveat: {caveat}");
    }
    assert_eq!(
        md.lines()
            .filter_map(|line| line.strip_prefix("> Caveat: "))
            .collect::<Vec<_>>(),
        caveats.iter().map(String::as_str).collect::<Vec<_>>()
    );
    // JSON evidence/citations stay identical across the presentation gate.
    assert_eq!(
        render_answer_json_with_policy(&answer, &PRESENTATION_LEGACY)["evidence"],
        json["evidence"]
    );
}

#[test]
fn ambiguity_identity_adds_symbol_id_and_distinguisher_only_behind_gate() {
    let mut first = item("collect", "src/a.rs", "Function");
    first.symbol_id = 11;
    first.signature = "pub fn collect(items: &[u32]) -> u32".to_string();
    let mut second = item("collect", "src/b.rs", "Struct");
    second.symbol_id = 22;
    second.signature = "pub struct collect".to_string();
    let ambiguous = answer(
        "definition",
        "body prose",
        vec![first, second],
        Vec::new(),
        vec![Gap {
            kind: "ambiguity".to_string(),
            detail: "'collect' matches 2 symbol(s): symbol_id:11, symbol_id:22".to_string(),
        }],
    );
    let mut policy = gated_policy(false, false);
    policy.ambiguous_identity = true;
    let legacy = render_markdown_with_policy(&ambiguous, false, &PRESENTATION_LEGACY);
    assert!(
        !legacy.contains("symbol_id:"),
        "gate off hides identity:\n{legacy}"
    );
    let gated = render_markdown_with_policy(&ambiguous, false, &policy);
    assert!(gated.contains("symbol_id:11"), "{gated}");
    assert!(gated.contains("symbol_id:22"), "{gated}");
    assert!(
        gated.contains("Function") && gated.contains("Struct"),
        "{gated}"
    );
    assert!(
        gated.contains("fn collect("),
        "signature distinguisher rides: {gated}"
    );
    assert!(
        !gated.contains("src/a.rs:") && !gated.contains("src/b.rs:"),
        "no line numbers in citations: {gated}"
    );
    assert_eq!(
        render_answer_json_with_policy(&ambiguous, &policy)["evidence"],
        render_answer_json_with_policy(&ambiguous, &PRESENTATION_LEGACY)["evidence"],
        "JSON evidence is unchanged by a Markdown identity suffix"
    );

    // Control: unique unambiguous rows get no identity suffix even with gate on.
    let unique = answer(
        "definition",
        "body prose",
        vec![item("alpha", "src/a.rs", "Function")],
        Vec::new(),
        Vec::new(),
    );
    let unique_md = render_markdown_with_policy(&unique, false, &policy);
    assert!(!unique_md.contains("symbol_id:"));
}

#[test]
fn promoted_presentation_defaults_render_absence_and_identity() {
    // Default presentation config: inline absence caveats and ambiguity
    // identity are on; rollback settings turn them back off.
    let config = codanna::config::PresentationConfig::default();
    assert!(config.inline_absence_gap && config.ambiguous_identity);
    assert!(!config.card_closed_fences && !config.docs_lead_suppresses_related);
    let policy = codanna::explain::render::presentation_policy(false, &config);

    let mut absent_answer = answer(
        "conceptual",
        "body prose",
        vec![item("alpha", "src/lib.rs", "Function")],
        Vec::new(),
        vec![Gap {
            kind: "unresolved-reference".to_string(),
            detail: "'MissingThing' did not resolve in the indexed workspace".to_string(),
        }],
    );
    absent_answer.subject = vec!["missingthing".to_string()];
    let md = render_markdown_with_policy(&absent_answer, false, &policy);
    assert!(
        md.contains("Unresolved reference:"),
        "default inline caveat rides: {md}"
    );
    let json = render_answer_json_with_policy(&absent_answer, &policy);
    assert!(
        json["caveats"]
            .as_array()
            .expect("caveats")
            .iter()
            .any(|c| c
                .as_str()
                .is_some_and(|s| s.contains("Unresolved reference:"))),
        "JSON twin carries the same caveat: {json:?}"
    );
    assert_eq!(
        json["evidence"],
        render_answer_json_with_policy(&absent_answer, &PRESENTATION_LEGACY)["evidence"],
        "JSON evidence unchanged by the presentation default"
    );

    let mut first = item("collect", "src/a.rs", "Function");
    first.symbol_id = 11;
    first.signature = "pub fn collect(items: &[u32]) -> u32".to_string();
    let mut second = item("collect", "src/b.rs", "Struct");
    second.symbol_id = 22;
    second.signature = "pub struct collect".to_string();
    let ambiguous = answer(
        "definition",
        "body prose",
        vec![first, second],
        Vec::new(),
        vec![Gap {
            kind: "ambiguity".to_string(),
            detail: "'collect' matches 2 symbol(s): symbol_id:11, symbol_id:22".to_string(),
        }],
    );
    let md = render_markdown_with_policy(&ambiguous, false, &policy);
    assert!(
        md.contains("symbol_id:11") && md.contains("symbol_id:22"),
        "default identity suffixes ride: {md}"
    );
    assert!(
        !md.contains("src/a.rs:") && !md.contains("src/b.rs:"),
        "no line numbers in citations: {md}"
    );
    // Control: a plain answer with no absence/ambiguity is unchanged.
    let plain = answer(
        "conceptual",
        "body prose",
        vec![item("alpha", "src/lib.rs", "Function")],
        Vec::new(),
        Vec::new(),
    );
    assert_eq!(
        render_markdown_with_policy(&plain, false, &policy),
        render_markdown_with_policy(&plain, false, &PRESENTATION_LEGACY),
        "non-absence/non-ambiguity control bytes unchanged"
    );
}

#[test]
fn citation_label_is_the_single_display_formatter() {
    assert_eq!(
        codanna::query::citation_label("src/lib.rs", "alpha"),
        "src/lib.rs :: alpha"
    );
    // Same canonical delimiter as the ambiguity/markdown shape: no symbol id
    // or line number leaks into display citations.
    assert_eq!(
        codanna::query::citation_label("src/lib.rs", "alpha"),
        "src/lib.rs :: alpha"
    );
    let citation = codanna::query::Citation {
        file: "src/lib.rs".to_string(),
        symbol: "alpha".to_string(),
        symbol_id: 9,
        kind: "Function".to_string(),
        freshness: Freshness::Fresh,
    };
    assert_eq!(
        codanna::query::citation_key(&citation),
        codanna::query::citation_label("src/lib.rs", "alpha")
    );
}

#[test]
fn compact_audit_json_bounds_audit_without_dropping_served_twin() {
    use codanna::explain::investigation::Candidate;
    use codanna::explain::render::{
        EXPLAIN_JSON_OMITTED_CAP, render_answer_json, render_answer_json_with_policy,
        render_answer_json_with_policy_and_trace, render_answer_json_with_trace,
    };
    use fluent_grounding::grounded::{EvidenceId, JudgmentAudit, SelectionReport};

    let audit = |rung: &str, degraded: bool| JudgmentAudit {
        point: "recall.relevance".to_string(),
        version: 1,
        model: "model".to_string(),
        fingerprint: "fp".to_string(),
        rung: rung.to_string(),
        degraded,
    };
    let mut answer = answer(
        "definition",
        "body prose",
        vec![item("alpha", "src/lib.rs", "Function")],
        Vec::new(),
        vec![Gap {
            kind: "recall-capped".to_string(),
            detail: "lexical pool reached depth 8".to_string(),
        }],
    );
    answer.investigation.judgments = vec![
        audit("judged", false),
        audit("judged", false),
        audit("fallback", true),
    ];
    let omitted: Vec<Candidate> = (0..(EXPLAIN_JSON_OMITTED_CAP + 4))
        .map(|index| Candidate {
            evidence_id: format!("src/f{index}.rs:{index:010}"),
            citation: format!("src/f{index}.rs :: sym{index}"),
            symbol_id: index as u32 + 1,
            kind: "Function".to_string(),
            freshness: "fresh",
            phase: "rank-trim",
            reason: if index % 2 == 0 {
                "serving-limit"
            } else {
                "acquisition-cap"
            },
        })
        .collect();
    answer.investigation.omitted_candidates = omitted.clone();
    answer.investigation.selection = SelectionReport {
        record_limit: 1,
        doc_limit: 3,
        retained_records: 1,
        retained_docs: 0,
        trimmed_record_ids: omitted
            .iter()
            .map(|candidate| EvidenceId::new(candidate.evidence_id.clone()))
            .chain(std::iter::once(EvidenceId::new("unrelated:symbol")))
            .collect(),
        trimmed_doc_ids: vec![
            EvidenceId::new("doc-identity"),
            EvidenceId::new("doc-identity"),
        ],
        dropped_record_ids: Vec::new(),
        dropped_doc_ids: Vec::new(),
    };

    let legacy = render_answer_json(&answer);
    let mut compact_policy = PRESENTATION_LEGACY;
    compact_policy.compact_audit_json = true;
    let compact = render_answer_json_with_policy(&answer, &compact_policy);
    for key in [
        "evidence",
        "docs",
        "gaps",
        "provenance",
        "caveats",
        "answer",
        "query",
        "intent",
        "confidence",
        "scope",
    ] {
        assert_eq!(
            compact[key], legacy[key],
            "compact audit keeps served twin field {key}"
        );
    }
    let judgments = compact["investigation"]["judgments"]
        .as_array()
        .expect("judgments");
    assert_eq!(
        judgments.len(),
        2,
        "duplicate audits aggregate: {judgments:?}"
    );
    let counts: usize = judgments
        .iter()
        .map(|audit| audit["count"].as_u64().expect("count") as usize)
        .sum();
    assert_eq!(counts, 3, "aggregate counts cover every audit");
    assert_eq!(judgments[0]["count"], serde_json::json!(2));
    assert_eq!(judgments[0]["point"], serde_json::json!("recall.relevance"));
    assert_eq!(judgments[1]["degraded"], serde_json::json!(true));
    let capped = compact["investigation"]["omitted_candidates"]
        .as_array()
        .expect("omitted candidates");
    assert_eq!(capped.len(), EXPLAIN_JSON_OMITTED_CAP);
    let summary = &compact["investigation"]["omitted_summary"];
    assert_eq!(summary["total"], serde_json::json!(omitted.len()));
    assert_eq!(
        summary["shown"],
        serde_json::json!(EXPLAIN_JSON_OMITTED_CAP)
    );
    assert_eq!(summary["cap"], serde_json::json!(EXPLAIN_JSON_OMITTED_CAP));
    assert_eq!(
        summary["by_reason"]["serving-limit"],
        serde_json::json!(omitted.len().div_ceil(2))
    );
    assert_eq!(
        summary["by_reason"]["acquisition-cap"],
        serde_json::json!(omitted.len() / 2)
    );
    assert_eq!(
        compact["investigation"]["selection"]["trimmed_record_ids"],
        serde_json::json!(["unrelated:symbol"]),
        "trimmed ids already represented by omitted candidates dedupe away"
    );
    assert_eq!(
        compact["investigation"]["selection"]["trimmed_doc_ids"],
        serde_json::json!(["doc-identity"]),
        "raw audit id lists dedupe within themselves"
    );

    // Full trace and gate-off output stay byte-identical to the old audit.
    let traced = render_answer_json_with_policy_and_trace(&answer, &compact_policy, true);
    assert_eq!(traced, legacy, "--trace restores the full audit");
    assert_eq!(
        render_answer_json_with_policy(&answer, &PRESENTATION_LEGACY),
        legacy,
        "gate off stays byte-identical"
    );
    assert_eq!(
        render_answer_json_with_trace(&answer, false),
        legacy,
        "legacy trace wrapper preserves default audit bytes"
    );
}

#[test]
fn docs_admission_diagnostics_are_gated_json_fields() {
    use codanna::explain::render::render_answer_json_with_policy;
    let doc = DocSection {
        file: "README.md".to_string(),
        heading: "Install".to_string(),
        heading_path: vec!["Guide".to_string(), "Install".to_string()],
        start_line: 3,
        end_line: 5,
        total_lines: 3,
        text: "# Install\nInstall alpha engine steps.".to_string(),
        truncated: false,
        coverage: 2,
        heading_hit: true,
        heading_focus: 0.75,
        store_verified: true,
        branch: None,
    };
    let answer = answer("conceptual", "body", Vec::new(), vec![doc], Vec::new());
    let legacy = render_answer_json(&answer);
    assert!(legacy["docs"][0].get("heading_hit").is_none());
    assert!(legacy["docs"][0].get("heading_focus").is_none());
    let mut policy = PRESENTATION_LEGACY;
    policy.docs_admission_diagnostics = true;
    let gated = render_answer_json_with_policy(&answer, &policy);
    assert_eq!(gated["docs"][0]["heading_hit"], serde_json::json!(true));
    assert_eq!(gated["docs"][0]["heading_focus"], serde_json::json!(0.75));
    assert_eq!(gated["evidence"], legacy["evidence"]);
    assert_eq!(gated["caveats"], legacy["caveats"]);
}

#[test]
fn concise_docs_lead_suppresses_irrelevant_related_only_behind_gate() {
    use codanna::explain::evidence::JudgeMark;
    let mut irrelevant = item("beta", "src/beta.rs", "Function");
    irrelevant.judge = Some(JudgeMark {
        label: "irrelevant".to_string(),
        confidence: 0.9,
        rung: "judged".to_string(),
    });
    let mut relevant = item("alpha", "src/alpha.rs", "Function");
    relevant.judge = Some(JudgeMark {
        label: "relevant".to_string(),
        confidence: 0.9,
        rung: "judged".to_string(),
    });
    let doc = DocSection {
        file: "README.md".to_string(),
        heading: "Install".to_string(),
        heading_path: vec!["Guide".to_string(), "Install".to_string()],
        start_line: 3,
        end_line: 5,
        total_lines: 3,
        text: "# Install\nInstall alpha engine steps.".to_string(),
        truncated: false,
        coverage: 5,
        heading_hit: true,
        heading_focus: 1.0,
        store_verified: true,
        branch: None,
    };
    let mut answer = answer(
        "conceptual",
        "README.md :: Install\nInstall alpha engine steps.\n",
        vec![irrelevant, relevant],
        vec![doc],
        Vec::new(),
    );
    answer.provenance.body_source = "deterministic excerpt".to_string();
    let gate_off = render_markdown_with_policy(&answer, false, &PRESENTATION_CONCISE);
    assert!(gate_off.contains("src/beta.rs :: beta"), "{gate_off}");
    assert!(gate_off.contains("src/alpha.rs :: alpha"), "{gate_off}");
    let mut policy = PRESENTATION_CONCISE;
    policy.docs_lead_suppresses_related = true;
    let gated = render_markdown_with_policy(&answer, false, &policy);
    assert!(
        !gated.contains("src/beta.rs :: beta"),
        "irrelevant related row suppressed: {gated}"
    );
    assert!(gated.contains("src/alpha.rs :: alpha"), "{gated}");
    let json = render_answer_json_with_policy(&answer, &policy);
    assert_eq!(
        json["evidence"].as_array().expect("evidence").len(),
        2,
        "JSON retains every served row"
    );
}
