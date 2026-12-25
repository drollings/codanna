//! Concise Markdown policy: clean compact rows, bounded code/docs/
//! relationships, legacy byte parity when the gate is off, and JSON
//! invariance across the toggle.

mod common;

use codanna::config::Settings;
use codanna::explain::docs::DocSection;
use codanna::explain::evidence::EvidenceItem;
use codanna::explain::render::{
    PRESENTATION_CONCISE, PRESENTATION_LEGACY, render_answer_json, render_markdown,
    render_markdown_with_policy,
};
use codanna::explain::snippet::SourceSnippet;
use codanna::query::Freshness;
use codanna::symbol::context::{SymbolContext, SymbolRelationships};

fn item(symbol: &str, signature: &str, doc: &str) -> EvidenceItem {
    let mut row = common::make_item(
        &format!("src/{symbol}.rs"),
        symbol,
        1,
        1,
        "Function",
        signature,
        doc,
        Freshness::Fresh,
        10,
        None,
        false,
    );
    row.symbol_id = symbol
        .bytes()
        .fold(1u32, |acc, b| acc.wrapping_mul(31) ^ u32::from(b));
    row
}

fn snippet(lines: u32, reanchored: bool, spans: Vec<(u32, u32)>) -> SourceSnippet {
    SourceSnippet {
        text: (1..=lines)
            .map(|line| format!("    step_{line}();"))
            .collect::<Vec<_>>()
            .join("\n"),
        start_line: 1,
        end_line: lines,
        spans,
        total_lines: lines,
        truncated: false,
        reanchored,
        focused: false,
    }
}

#[test]
fn serving_toggle_changes_markdown_only_never_json() {
    use codanna::explain::{ExplainArgs, ExplainBody, answer_without_vector_precondition};
    use codanna::indexing::IndexFacade;
    use std::sync::Arc;

    fn run_serving(concise: bool) -> (String, String) {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("lib.rs"),
            "/// Alpha engine runs the alpha step for requests.\npub fn alpha_engine(first_parameter: u32, second_parameter: u32, third_parameter: u32) -> u32 { alpha_step() }\n/// Alpha step does the work.\npub fn alpha_step() -> u32 { 1 }\n",
        )
        .expect("write lib");
        let mut settings = Settings {
            index_path: dir.path().join("index"),
            workspace_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        settings.recall.concise_markdown = concise;
        let settings = Arc::new(settings);
        let mut facade = IndexFacade::new(settings).expect("facade");
        facade
            .index_file(dir.path().join("lib.rs").to_str().expect("utf8"))
            .expect("index");
        let args = |json: bool| ExplainArgs {
            query: "how does alpha engine work"
                .split_whitespace()
                .map(str::to_string)
                .collect(),
            json,
            plan_only: false,
            limit: Some(8),
            chat: false,
            trace: false,
            rounds: None,
            round_chars: None,
        };
        let json_out = answer_without_vector_precondition(&args(true), &facade).expect("json");
        let md_out = answer_without_vector_precondition(&args(false), &facade).expect("markdown");
        let body = |out: codanna::explain::ExplainOutput| match out.body {
            ExplainBody::Json(text) | ExplainBody::Markdown(text) => text,
        };
        (body(json_out), body(md_out))
    }

    let (json_off, md_off) = run_serving(false);
    let (json_on, md_on) = run_serving(true);
    assert_eq!(
        json_off, json_on,
        "JSON is invariant across the presentation toggle"
    );
    assert_ne!(
        md_off, md_on,
        "concise markdown differs from legacy markdown"
    );
    let row_len = |md: &str| {
        md.lines()
            .find(|line| line.contains("alpha_engine") && line.starts_with("- "))
            .map(|line| line.chars().count())
            .unwrap_or(0)
    };
    assert!(
        row_len(&md_on) < row_len(&md_off),
        "concise row is the tighter rendering ({} < {})",
        row_len(&md_on),
        row_len(&md_off)
    );
    assert!(
        md_on.contains("`lib.rs :: alpha_engine`"),
        "concise serving keeps citations: {md_on}"
    );
    assert_eq!(
        common::markdown_caveat_lines(&md_on),
        common::json_caveat_lines(&serde_json::from_str(&json_on).expect("json parses")),
        "concise serving keeps caveat parity"
    );
}

#[test]
fn concise_gate_defaults_on_after_calibration_and_legacy_matches_public_render() {
    assert!(
        Settings::default().recall.concise_markdown,
        "calibration passed: concise markdown is the default presentation"
    );
    let answer = common::make_answer(
        "definition",
        "### heading\n",
        vec![item("alpha", "pub fn alpha() -> u32", "Does alpha work.")],
        Vec::new(),
        Vec::new(),
    );
    assert_eq!(
        render_markdown(&answer, false),
        render_markdown_with_policy(&answer, false, &PRESENTATION_LEGACY),
        "legacy policy reproduces the public render byte-for-byte"
    );
    assert_eq!(
        render_markdown(&answer, true),
        render_markdown_with_policy(&answer, true, &PRESENTATION_LEGACY),
        "legacy trace render also matches"
    );
}

#[test]
fn concise_rows_are_clean_joined_and_visibility_stripped() {
    let mut bare = item("bare_row", "", "");
    bare.freshness = Freshness::Unverified;
    let mut stale = item(
        "stale_row",
        "pub(in crate::secret) fn stale_row() -> u32",
        "Stale row doc.",
    );
    stale.freshness = Freshness::Stale;
    let answer = common::make_answer(
        "definition",
        "### heading\n",
        vec![bare, stale],
        Vec::new(),
        Vec::new(),
    );
    let markdown = render_markdown_with_policy(&answer, false, &PRESENTATION_CONCISE);
    for line in markdown
        .lines()
        .filter(|line| line.starts_with("- `") || line.starts_with("- **"))
    {
        assert!(!line.ends_with("—"), "no dangling separator: {line}");
        assert!(!line.ends_with("·"), "no dangling kind separator: {line}");
        assert!(!line.contains(" —  "), "no empty segment: {line}");
    }
    assert!(
        markdown.contains("[unverified excerpt]"),
        "unverified rows are tagged: {markdown}"
    );
    assert!(
        markdown.contains("[stale excerpt]"),
        "stale rows stay tagged:\n{markdown}"
    );
    assert!(
        !markdown.contains("pub(in crate::secret)"),
        "pub(in path) visibility is stripped: {markdown}"
    );
    assert!(
        markdown.contains("fn stale_row()"),
        "signature survives visibility stripping: {markdown}"
    );
    assert!(
        markdown.contains("**`src/bare_row.rs :: bare_row`**"),
        "primary row is emphasized: {markdown}"
    );
}

#[test]
fn concise_rows_bound_overlong_single_tokens_with_an_explicit_ellipsis() {
    let long_token = format!("fn {}() {{}}", "x".repeat(400));
    let answer = common::make_answer(
        "definition",
        "### heading\n",
        vec![item("long_row", &long_token, &"word ".repeat(80))],
        Vec::new(),
        Vec::new(),
    );
    let markdown = render_markdown_with_policy(&answer, false, &PRESENTATION_CONCISE);
    let row_line = markdown
        .lines()
        .find(|line| line.contains("long_row"))
        .expect("row line present");
    assert!(row_line.contains('…'), "cut is explicit: {row_line}");
    assert!(
        row_line.chars().count() <= 320,
        "row stays bounded: {} chars",
        row_line.chars().count()
    );
    assert!(
        markdown.contains("`src/long_row.rs :: long_row`"),
        "citation identity intact: {markdown}"
    );
}

#[test]
fn concise_lookup_drops_the_code_block_but_single_symbol_keeps_it() {
    let mut first = item(
        "alpha_lookup",
        "pub fn alpha_lookup() -> u32",
        "Does alpha.",
    );
    first.snippet = Some(snippet(12, false, vec![(1, 12)]));
    let second = item("beta_lookup", "pub fn beta_lookup() -> u32", "Does beta.");
    let multi = common::make_answer(
        "definition",
        "### heading\n",
        vec![first.clone(), second],
        Vec::new(),
        Vec::new(),
    );
    let concise_multi = render_markdown_with_policy(&multi, false, &PRESENTATION_CONCISE);
    assert!(
        !concise_multi.contains("## Code"),
        "multi-row lookup drops the code block under the concise policy:\n{concise_multi}"
    );
    let json = render_answer_json(&multi);
    assert!(
        json["evidence"][0]["snippet"].is_object(),
        "snippet stays complete in JSON"
    );
    let legacy_multi = render_markdown(&multi, false);
    assert!(
        legacy_multi.contains("## Code"),
        "legacy lookup keeps its code block"
    );

    let mut single = common::make_answer(
        "definition",
        "### heading\n",
        vec![first],
        Vec::new(),
        Vec::new(),
    );
    single.scope = "single-symbol".to_string();
    let concise_single = render_markdown_with_policy(&single, false, &PRESENTATION_CONCISE);
    assert!(
        concise_single.contains("## Code") && concise_single.contains("step_1();"),
        "single-symbol card keeps the code window: {concise_single}"
    );
}

#[test]
fn concise_mechanism_code_shows_the_whole_block() {
    let mut row = item(
        "mechanism_row",
        "pub fn mechanism_row() -> u32",
        "Mechanism row.",
    );
    row.snippet = Some(snippet(40, true, vec![(1, 20), (21, 40)]));
    let answer = common::make_answer(
        "conceptual",
        "### heading\n",
        vec![row],
        Vec::new(),
        Vec::new(),
    );
    let markdown = render_markdown_with_policy(&answer, false, &PRESENTATION_CONCISE);
    assert!(
        markdown.contains("## Code"),
        "mechanism shows its window:\n{markdown}"
    );
    assert!(
        !markdown.contains("Showing"),
        "no limited window: the whole block shows, so no truncation note: {markdown}"
    );
    assert!(
        markdown.contains("reanchored"),
        "reanchored badge shown:\n{markdown}"
    );
    assert!(
        markdown.contains("2 spans"),
        "span summary shown:\n{markdown}"
    );
    assert!(
        markdown.contains("step_21();") && markdown.contains("step_40();"),
        "lines past the former 20-line cap serve:\n{markdown}"
    );
    assert!(
        markdown.contains("lines 1-40"),
        "the citation names the beginning/ending lines:\n{markdown}"
    );
}

#[test]
fn concise_docs_pick_the_best_whole_word_line_not_substrings() {
    let section = DocSection {
        file: "guide.md".to_string(),
        heading: "Files".to_string(),
        heading_path: vec!["Guide".to_string(), "Files".to_string()],
        start_line: 1,
        end_line: 6,
        total_lines: 6,
        text: "# Files\nprofile configuration notes come first\nthe file handling guide answers here\nclosing note about profiles".to_string(),
        truncated: false,
        coverage: 1,
        heading_hit: true,
        heading_focus: 1.0,
        store_verified: false,
        branch: None,
    };
    let mut answer = common::make_answer(
        "conceptual",
        "### heading\n",
        Vec::new(),
        vec![section],
        Vec::new(),
    );
    answer.terms = vec!["file".to_string()];
    let markdown = render_markdown_with_policy(&answer, false, &PRESENTATION_CONCISE);
    assert!(
        markdown.contains("the file handling guide answers here"),
        "whole-word best line wins over the profile substring line:\n{markdown}"
    );
    assert!(
        markdown.contains("(+2 prose lines in JSON)"),
        "omitted prose lines are counted truthfully:\n{markdown}"
    );
}

fn symbol_named(id: u32, name: &str) -> codanna::Symbol {
    let mut symbol = codanna::Symbol::new(
        codanna::SymbolId::new(id).expect("id"),
        name.to_string(),
        codanna::SymbolKind::Function,
        codanna::FileId::new(1).expect("file id"),
        codanna::Range::new(1, 0, 1, 10),
    );
    symbol.file_path = "src/members.rs".into();
    symbol
}

#[test]
fn concise_relationships_cap_items_per_kind_with_overflow_counts() {
    let defines: Vec<codanna::Symbol> = (0..12)
        .map(|index| symbol_named(100 + index, &format!("member_{index}")))
        .collect();
    let context = SymbolContext {
        symbol: symbol_named(1, "host"),
        file_path: "src/host.rs".to_string(),
        relationships: SymbolRelationships {
            defines: Some(defines),
            ..Default::default()
        },
    };
    let mut answer = common::make_answer(
        "definition",
        "### heading\n",
        vec![item("host", "pub struct host;", "Host type.")],
        Vec::new(),
        Vec::new(),
    );
    answer.scope = "single-symbol".to_string();
    answer.investigation.symbol_context = Some(context);
    let concise = render_markdown_with_policy(&answer, false, &PRESENTATION_CONCISE);
    assert!(
        concise.contains("Defines (12):"),
        "total retained: {concise}"
    );
    assert!(
        concise.contains("+4 more in JSON"),
        "overflow counted: {concise}"
    );
    assert!(concise.contains("member_7"), "eighth item shown (cap 8)");
    assert!(
        !concise.contains("member_8"),
        "ninth item held back: {concise}"
    );
    let legacy = render_markdown(&answer, false);
    assert!(legacy.contains("member_11"), "legacy lists every member");
    assert!(
        !legacy.contains("+4 more in JSON"),
        "legacy has no concise overflow"
    );
}

#[test]
fn concise_policy_never_drops_served_citations_on_generated_rows() {
    let items = common::generated_items(21, 6);
    let expected = common::served_citations(&items);
    let long_items: Vec<EvidenceItem> = items
        .into_iter()
        .map(|mut row| {
            row.signature = format!(
                "pub fn {}({})",
                row.symbol,
                "parameter_name_for_a_long_signature".repeat(6)
            );
            row.doc = "word ".repeat(60);
            row
        })
        .collect();
    let answer = common::make_answer(
        "conceptual",
        "### heading\n",
        long_items,
        Vec::new(),
        Vec::new(),
    );
    for (trace, policy, label) in [
        (false, &PRESENTATION_CONCISE, "concise default"),
        (true, &PRESENTATION_CONCISE, "concise trace"),
        (false, &PRESENTATION_LEGACY, "legacy default"),
        (true, &PRESENTATION_LEGACY, "legacy trace"),
    ] {
        let markdown = render_markdown_with_policy(&answer, trace, policy);
        for citation in &expected {
            assert!(
                markdown.contains(citation),
                "{label} keeps {citation}:\n{markdown}"
            );
        }
        assert_eq!(
            common::markdown_caveat_lines(&markdown),
            common::json_caveat_lines(&render_answer_json(&answer)),
            "{label} caveat parity"
        );
    }
}
