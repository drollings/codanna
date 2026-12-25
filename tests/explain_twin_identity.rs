//! Twin parity, unified provenance, and doc-section identity:
//! repeated headings under different parents stay distinct through
//! verification, JSON carries heading path and verification facts.

mod common;

use codanna::explain::docs::{DocSection, doc_identity_key, sections};
use codanna::explain::render::{answer_caveats, render_answer_json, render_markdown};
use codanna::query::{Freshness, Gap};

fn doc(file: &str, heading: &str, path: &[&str], start_line: u32) -> DocSection {
    DocSection {
        file: file.to_string(),
        heading: heading.to_string(),
        heading_path: path.iter().map(|s| s.to_string()).collect(),
        start_line,
        end_line: start_line + 2,
        total_lines: 3,
        text: format!("# {heading}\nbody of {heading}"),
        truncated: false,
        coverage: 0,
        heading_hit: false,
        heading_focus: 0.0,
        store_verified: false,
        branch: None,
    }
}

#[test]
fn caveat_and_lead_parity_hold_in_default_and_trace_modes() {
    let items = common::generated_items(5, 3);
    let mut answer = common::make_answer(
        "conceptual",
        "Grounding did not substantiate the question; the indexed rows below are leads.\n\n### heading\n",
        items,
        Vec::new(),
        vec![Gap {
            kind: "abstain".to_string(),
            detail: "no kept rows after grounding".to_string(),
        }],
    );
    answer.provenance.doctrine.abstained = true;
    for trace in [false, true] {
        let markdown = render_markdown(&answer, trace);
        assert_eq!(
            common::markdown_caveat_lines(&markdown),
            common::json_caveat_lines(&render_answer_json(&answer)),
            "trace={trace}: markdown caveats equal json caveats exactly"
        );
        assert_eq!(
            common::markdown_caveat_lines(&markdown),
            answer_caveats(&answer),
            "trace={trace}: both twins use the one shared owner"
        );
        assert!(
            markdown.contains("Grounding did not substantiate the question"),
            "trace={trace}: digest lead visible:\n{markdown}"
        );
        assert!(
            markdown.contains("> Caveat: Grounding abstained"),
            "trace={trace}: abstention caveat visible:\n{markdown}"
        );
    }
}

#[test]
fn digest_row_order_matches_deduped_json_evidence_order() {
    let items = common::generated_items(11, 5);
    let expected = common::served_citations(&items);
    let answer = common::make_answer("definition", "### heading\n", items, Vec::new(), Vec::new());
    let markdown = render_markdown(&answer, false);
    let rows = common::markdown_row_citations(&markdown);
    assert_eq!(
        rows, expected,
        "every served row listed once, in served order:\n{markdown}"
    );
    let json = render_answer_json(&answer);
    let json_citations: Vec<String> = json["evidence"]
        .as_array()
        .expect("evidence")
        .iter()
        .filter_map(|row| row["citation"].as_str().map(str::to_string))
        .collect();
    assert_eq!(
        json_citations, expected,
        "json evidence order is the served order"
    );
}

#[test]
fn served_projection_counts_judged_rows_not_judgment_batches() {
    let judged = [
        common::make_item(
            "src/a.rs",
            "alpha",
            1,
            1,
            "Function",
            "fn alpha()",
            "alpha doc",
            Freshness::Fresh,
            10,
            Some(("relevant", 0.9, "judged")),
            false,
        ),
        common::make_item(
            "src/b.rs",
            "beta",
            2,
            1,
            "Function",
            "fn beta()",
            "beta doc",
            Freshness::Fresh,
            9,
            Some(("irrelevant", 0.8, "judged")),
            false,
        ),
        common::make_item(
            "src/c.rs",
            "gamma",
            3,
            1,
            "Function",
            "fn gamma()",
            "gamma doc",
            Freshness::Fresh,
            8,
            None,
            false,
        ),
    ];
    assert_eq!(codanna::explain::judged_row_count(&judged), 2);
    let labels = codanna::explain::served_row_labels(&judged);
    assert_eq!(labels.get("relevant"), Some(&1));
    assert_eq!(labels.get("irrelevant"), Some(&1));
    assert_eq!(labels.get("unjudged"), Some(&1));
    assert_eq!(
        codanna::explain::served_rungs(&judged),
        vec![
            "judged".to_string(),
            "judged".to_string(),
            "deterministic".to_string()
        ]
    );
}

#[test]
fn payload_round_trip_keeps_attribution_fields_through_generic_source() {
    use codanna::explain::adapter::payload::CodannaPayloadCodec;
    let mut item = common::make_item(
        "src/lib.rs",
        "parses_config",
        7,
        4,
        "Function",
        "fn parses_config()",
        "parses configuration",
        Freshness::Fresh,
        10,
        None,
        false,
    );
    item.is_test = Some(true);
    item.visibility = Some(1);
    item.language_id = Some("rust".to_string());
    let record = codanna::explain::adapter::source::to_generic_record(&item);
    let payload = CodannaPayloadCodec::decode_item(&record.payload).expect("payload decodes");
    assert_eq!(payload.is_test, Some(true));
    assert_eq!(payload.visibility, Some(1));
    assert_eq!(payload.language_id.as_deref(), Some("rust"));
    let rebuilt = CodannaPayloadCodec::item_for_rank(&record);
    assert_eq!(rebuilt.is_test, Some(true));
    assert_eq!(rebuilt.visibility, Some(1));
    assert_eq!(rebuilt.language_id.as_deref(), Some("rust"));
}

#[test]
fn repeated_headings_under_different_parents_keep_distinct_identities() {
    let body = "# Guide\n\n## Install\nalpha install steps for guide\n\n# Other\n\n## Install\nalpha install steps for other\n";
    let found = sections("guide.md", body);
    let installs: Vec<&DocSection> = found.iter().filter(|s| s.heading == "Install").collect();
    assert_eq!(installs.len(), 2, "both Install sections parse: {found:?}");
    assert_eq!(
        installs[0].heading_path,
        vec!["Guide".to_string(), "Install".to_string()]
    );
    assert_eq!(
        installs[1].heading_path,
        vec!["Other".to_string(), "Install".to_string()]
    );
    assert_ne!(
        installs[0].identity_key(),
        installs[1].identity_key(),
        "full paths keep identities distinct"
    );
    assert_eq!(
        doc_identity_key(
            "guide.md",
            &installs[0].heading_path,
            "Install",
            installs[0].start_line
        ),
        installs[0].identity_key()
    );
    // Same leaf, same parent, same line: identical key (dedupes).
    assert_eq!(
        installs[0].identity_key(),
        installs[0].clone().identity_key()
    );
}

#[test]
fn json_docs_carry_heading_path_and_store_verification() {
    let mut section = doc("guide.md", "Install", &["Guide", "Install"], 3);
    section.store_verified = true;
    let answer = common::make_answer(
        "conceptual",
        "### heading\n",
        Vec::new(),
        vec![section],
        Vec::new(),
    );
    let json = render_answer_json(&answer);
    let docs = json["docs"].as_array().expect("docs");
    assert_eq!(docs.len(), 1);
    assert_eq!(
        docs[0]["heading_path"],
        serde_json::json!(["Guide", "Install"])
    );
    assert_eq!(docs[0]["store_verified"], serde_json::json!(true));
    assert_eq!(
        docs[0]["citation"],
        serde_json::json!("guide.md :: Install")
    );
    assert!(
        docs[0].get("branch").is_none(),
        "absent branch stays absent"
    );
}

fn tree_hit(path: &[&str]) -> codanna::documents::tree::TreeSectionHit {
    codanna::documents::tree::TreeSectionHit {
        collection: "docs".to_string(),
        source_path: std::path::PathBuf::from("guide.md"),
        heading: path.last().expect("leaf").to_string(),
        heading_path: path.iter().map(|s| s.to_string()).collect(),
        byte_range: (0, 0),
        text: "alpha install".to_string(),
        score: 1.0,
        preamble: false,
    }
}

#[test]
fn store_verification_matches_the_full_heading_path() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("guide.md"),
        "# Guide\n\n## Install\nalpha install steps for guide\n\n# Other\n\n## Install\nalpha install steps for other\n",
    )
    .expect("write guide");
    let allowed = vec![dir.path().to_path_buf()];
    let terms = vec!["alpha".to_string(), "install".to_string()];

    let guide = codanna::explain::docs::from_tree_hit_with_workspace(
        &tree_hit(&["Guide", "Install"]),
        &allowed,
        Some(dir.path()),
        &terms,
    )
    .expect("guide install verifies");
    assert_eq!(
        guide.heading_path,
        vec!["Guide".to_string(), "Install".to_string()]
    );
    assert!(
        guide.text.contains("for guide"),
        "guide section text: {}",
        guide.text
    );

    let other = codanna::explain::docs::from_tree_hit_with_workspace(
        &tree_hit(&["Other", "Install"]),
        &allowed,
        Some(dir.path()),
        &terms,
    )
    .expect("other install verifies");
    assert_eq!(
        other.heading_path,
        vec!["Other".to_string(), "Install".to_string()]
    );
    assert_ne!(guide.start_line, other.start_line, "distinct live sections");

    let wrong_parent = codanna::explain::docs::from_tree_hit_with_workspace(
        &tree_hit(&["Wrong", "Install"]),
        &allowed,
        Some(dir.path()),
        &terms,
    );
    assert!(
        wrong_parent.is_none(),
        "wrong-parent stored hit declines instead of guessing"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn docs_arbitration_withholds_unqualified_docs_when_a_qualified_one_leads() {
    use codanna::explain::adapter::docs_arbitration::CodannaDocsArbitrationPolicy;
    use fluent_grounding::grounded::{DocsArbitrationPolicy, Query};

    let mut qualified = doc("guide.md", "Install alpha", &["Guide", "Install alpha"], 3);
    qualified.coverage = 2;
    qualified.heading_hit = true;
    qualified.heading_focus = 1.0;
    let mut unqualified = doc("guide.md", "Misc", &["Guide", "Misc"], 8);
    unqualified.coverage = 0;
    let docs = vec![qualified, unqualified];
    let records = vec![
        codanna::explain::adapter::source::to_generic_doc(&docs[0]),
        codanna::explain::adapter::source::to_generic_doc(&docs[1]),
    ];
    let qualified_id = records[0].id.clone();
    let unqualified_id = records[1].id.clone();
    let policy = CodannaDocsArbitrationPolicy::new("", false, false);
    let plan = fluent_grounding::grounded::Plan::new("alpha install", "conceptual");
    let query = Query::new("alpha install");
    let projection = codanna::explain::adapter::projection::CodannaProjection;
    let outcome = policy
        .arbitrate(fluent_grounding::grounded::DocsArbitrationInput {
            query: &query,
            plan: &plan,
            records: &[],
            docs: &records,
            projection: &projection,
        })
        .await
        .expect("arbitration runs");
    assert!(
        outcome.withheld.contains(&unqualified_id),
        "unqualified doc withheld during arbitration, not after: {:?}",
        outcome
            .withheld
            .iter()
            .map(|id| id.as_str())
            .collect::<Vec<_>>()
    );
    assert!(
        !outcome.withheld.contains(&qualified_id),
        "qualified doc survives arbitration"
    );
    let _ = &docs;
}

#[test]
fn doc_payload_round_trip_preserves_diagnostics_and_heading_path_identity() {
    use codanna::explain::adapter::payload::CodannaPayloadCodec;
    let mut section = doc(
        "docs/guide.md",
        "Homebrew",
        &["Guide", "Install", "Homebrew"],
        10,
    );
    section.coverage = 2;
    section.heading_hit = true;
    section.heading_focus = 0.75;
    section.store_verified = true;
    let payload = CodannaPayloadCodec::encode_doc(&section);
    assert_eq!(payload["heading_hit"], serde_json::json!(true));
    assert_eq!(payload["heading_focus"], serde_json::json!(0.75));
    let decoded = CodannaPayloadCodec::decode_doc(&payload).expect("doc payload decodes");
    assert!(decoded.heading_hit);
    assert_eq!(decoded.heading_focus, 0.75);
    assert_eq!(decoded.heading_path, section.heading_path);
    let record = codanna::explain::adapter::source::to_generic_doc(&section);
    let rebuilt =
        CodannaPayloadCodec::doc_section_for_record(&record).expect("generic doc rebuilds");
    assert_eq!(rebuilt.identity_key(), section.identity_key());
    assert_eq!(rebuilt.citation(), "docs/guide.md :: Homebrew");
    assert!(rebuilt.heading_hit);
    assert_eq!(rebuilt.heading_focus, 0.75);
    assert_eq!(rebuilt.heading_path, section.heading_path);
    assert!(rebuilt.store_verified);

    // Siblings under the same parent keep distinct identities and citations.
    let sibling = doc("docs/guide.md", "Nix", &["Guide", "Install", "Nix"], 16);
    assert_ne!(rebuilt.identity_key(), sibling.identity_key());
    assert_eq!(sibling.citation(), "docs/guide.md :: Nix");
}
