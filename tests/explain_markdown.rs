//! Compact Markdown contract: terse lookup/caller shapes, bounded mechanism
//! disclosure, token-safe trimming, and complete JSON twin parity.

use codanna::config::Settings;
use codanna::explain::docs::DocSection;
use codanna::explain::evidence::EvidenceItem;
use codanna::explain::investigation::Candidate;
use codanna::explain::render::{
    Answer, DoctrineProvenance, Provenance, Substantiation, answer_caveats, render_answer_json,
    render_markdown,
};
use codanna::explain::snippet::{CallSite, SourceSnippet};
use codanna::explain::synthesize::ModelIdentity;
use codanna::query::{Freshness, Gap};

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
fn function_body_default_window_is_80_lines() {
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
        markdown.contains("step_80();"),
        "80 lines are shown:\n{markdown}"
    );
    assert!(
        !markdown.contains("step_81();"),
        "default line limit is 80:\n{markdown}"
    );
    assert!(markdown.contains("Showing 80 of 100 lines"));
}

#[test]
fn internal_grounding_and_accounting_lines_are_debug_only() {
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
    for hidden in [
        "Grounding abstained",
        "Grounding did not substantiate",
        "ranked candidate",
        "acquisition cap",
    ] {
        assert!(
            !default.contains(hidden),
            "default output hides {hidden:?}:\n{default}"
        );
    }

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
