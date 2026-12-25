//! Presentation fixture battery: versioned JSON cases (identifiers live
//! in the fixture data only) checked against pre-registered bounds —
//! caveat parity, served-citation coverage, clean row shapes, code
//! caps, and JSON invariance under both presentation policies.

mod common;

use codanna::explain::docs::DocSection;
use codanna::explain::evidence::EvidenceItem;
use codanna::explain::render::{
    PRESENTATION_CONCISE, PRESENTATION_LEGACY, PresentationPolicy, render_answer_json,
    render_markdown_with_policy,
};
use codanna::explain::snippet::SourceSnippet;
use codanna::query::{Freshness, Gap};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    id: String,
    intent: String,
    scope: String,
    body_source: String,
    body: String,
    snippet_lines: u32,
    #[serde(default)]
    expect_smaller: bool,
    items: Vec<ItemCase>,
    docs: Vec<DocCase>,
    gaps: Vec<GapCase>,
}

#[derive(Deserialize)]
struct ItemCase {
    file: String,
    symbol: String,
    kind: String,
    signature: String,
    doc: String,
    freshness: String,
    #[serde(default)]
    callers: Vec<String>,
}

#[derive(Deserialize)]
struct DocCase {
    file: String,
    heading: String,
    #[serde(default)]
    heading_path: Vec<String>,
    start_line: u32,
    end_line: u32,
    total_lines: u32,
    text: String,
    #[serde(default)]
    store_verified: bool,
}

#[derive(Deserialize)]
struct GapCase {
    kind: String,
    detail: String,
}

#[derive(Deserialize)]
struct Battery {
    cases: Vec<Case>,
}

fn freshness(kind: &str) -> Freshness {
    match kind {
        "stale" => Freshness::Stale,
        "unverified" => Freshness::Unverified,
        _ => Freshness::Fresh,
    }
}

fn build(case: &Case) -> codanna::explain::render::Answer {
    let mut items: Vec<EvidenceItem> = case
        .items
        .iter()
        .enumerate()
        .map(|(index, row)| {
            let mut item = common::make_item(
                &row.file,
                &row.symbol,
                (index + 1) as u32,
                1,
                &row.kind,
                &row.signature,
                &row.doc,
                freshness(&row.freshness),
                0,
                None,
                false,
            );
            item.callers = row.callers.clone();
            item
        })
        .collect();
    if case.snippet_lines > 0
        && let Some(first) = items.first_mut()
    {
        first.snippet = Some(SourceSnippet {
            text: (1..=case.snippet_lines)
                .map(|line| format!("    step_{line}();"))
                .collect::<Vec<_>>()
                .join("\n"),
            start_line: 1,
            end_line: case.snippet_lines,
            spans: vec![(1, case.snippet_lines)],
            total_lines: case.snippet_lines,
            truncated: false,
            reanchored: false,
            focused: false,
        });
    }
    let docs = case
        .docs
        .iter()
        .map(|doc| DocSection {
            file: doc.file.clone(),
            heading: doc.heading.clone(),
            heading_path: doc.heading_path.clone(),
            start_line: doc.start_line,
            end_line: doc.end_line,
            total_lines: doc.total_lines,
            text: doc.text.clone(),
            truncated: false,
            coverage: 1,
            heading_hit: true,
            heading_focus: 1.0,
            store_verified: doc.store_verified,
            branch: None,
        })
        .collect();
    let gaps = case
        .gaps
        .iter()
        .map(|gap| Gap {
            kind: gap.kind.clone(),
            detail: gap.detail.clone(),
        })
        .collect();
    let mut answer = common::make_answer(&case.intent, &case.body, items, docs, gaps);
    answer.scope = case.scope.clone();
    answer.provenance.body_source = case.body_source.clone();
    answer
}

fn fenced_line_count(markdown: &str) -> usize {
    let mut in_fence = false;
    let mut count = 0;
    for line in markdown.lines() {
        if line.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            count += 1;
        }
    }
    count
}

fn assert_row_shape(markdown: &str, case_id: &str, policy: &PresentationPolicy) {
    for line in markdown.lines() {
        if line.starts_with("- `") || line.starts_with("- **") {
            assert!(
                !line.ends_with("—"),
                "{case_id}: dangling separator in {line:?}"
            );
            assert!(
                !line.ends_with('·'),
                "{case_id}: dangling kind marker in {line:?}"
            );
            if policy.concise {
                assert!(
                    line.chars().count() <= 340,
                    "{case_id}: concise row bounded ({} chars): {line}",
                    line.chars().count()
                );
            }
        }
    }
}

#[test]
fn presentation_battery_meets_registered_bounds_under_both_policies() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/presentation_battery.json");
    let battery: Battery =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("battery readable"))
            .expect("battery parses");
    assert!(
        battery.cases.len() >= 8,
        "battery covers the registered shapes"
    );

    for case in &battery.cases {
        let answer = build(case);
        let served = common::served_citations(&answer.evidence);
        let json = render_answer_json(&answer);
        assert_eq!(
            json["evidence"].as_array().expect("evidence").len(),
            case.items.len(),
            "{}: json keeps every served row",
            case.id
        );
        if case.snippet_lines > 0 {
            assert!(
                json["evidence"][0]["snippet"].is_object(),
                "{}: snippet stays complete in json regardless of policy",
                case.id
            );
        }

        let mut sizes = Vec::new();
        for (policy, label) in [
            (&PRESENTATION_LEGACY, "legacy"),
            (&PRESENTATION_CONCISE, "concise"),
        ] {
            for trace in [false, true] {
                let markdown = render_markdown_with_policy(&answer, trace, policy);
                assert_eq!(
                    common::markdown_caveat_lines(&markdown),
                    common::json_caveat_lines(&json),
                    "{} {label} trace={trace}: caveat lines equal json caveats",
                    case.id
                );
                for citation in &served {
                    assert!(
                        markdown.contains(citation),
                        "{} {label} trace={trace}: served citation {citation} present:\n{markdown}",
                        case.id
                    );
                }
                assert_row_shape(&markdown, &case.id, policy);
                if policy.concise && case.snippet_lines > 0 && markdown.contains("## Code") {
                    // A displayed struct/function serves its whole block:
                    // every snippet line is fenced, none withheld.
                    assert_eq!(
                        fenced_line_count(&markdown),
                        case.snippet_lines as usize,
                        "{} concise: whole block fenced:\n{markdown}",
                        case.id
                    );
                }
                if !trace {
                    sizes.push(markdown.len());
                }
            }
        }
        if case.expect_smaller {
            assert!(
                sizes[1] < sizes[0],
                "{}: concise markdown smaller than legacy ({} < {} bytes)",
                case.id,
                sizes[1],
                sizes[0]
            );
        }
        eprintln!(
            "{}: legacy={}B concise={}B items={} docs={}",
            case.id,
            sizes[0],
            sizes[1],
            case.items.len(),
            case.docs.len()
        );
    }
}

#[test]
fn presentation_battery_primary_lines_read_cleanly() {
    // Manual legibility spot-checks, encoded: the primary row leads in
    // bold with kind and signature; later rows carry no kind segment.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/presentation_battery.json");
    let battery: Battery =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("battery readable"))
            .expect("battery parses");
    let lookup = battery
        .cases
        .iter()
        .find(|case| case.items.len() > 1 && case.scope == "multi-symbol")
        .expect("lookup case");
    let answer = build(lookup);
    let markdown = render_markdown_with_policy(&answer, false, &PRESENTATION_CONCISE);
    let row_lines: Vec<&str> = markdown
        .lines()
        .filter(|line| line.starts_with("- `") || line.starts_with("- **"))
        .collect();
    assert!(row_lines.len() >= 2, "rows render:\n{markdown}");
    assert!(
        row_lines[0].starts_with("- **"),
        "primary row emphasized: {}",
        row_lines[0]
    );
    assert!(
        !row_lines[1].starts_with("- **"),
        "later rows unemphasized: {}",
        row_lines[1]
    );
    eprintln!("primary: {}", row_lines[0]);
    eprintln!("second:  {}", row_lines[1]);
}
