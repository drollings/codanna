//! Script-aware CJK vocabulary path with English/German/Ukrainian controls.

use codanna::cli::commands::explain::docs::grep as docs_grep;
use codanna::query::{
    GroundedHit, TERM_CAP, classify, is_cjk_char, is_filler, row_names_subject, significant_terms,
    tokens_with_camel_subtokens, word_grounded_atoms,
};

#[test]
fn multilingual_tokenization_cohort_separates_scripts_without_control_drift() {
    #[derive(serde::Deserialize)]
    struct Case {
        id: String,
        query: String,
        expected_tokens: Vec<String>,
    }
    #[derive(serde::Deserialize)]
    struct Fixture {
        version: u32,
        cases: Vec<Case>,
    }
    let body = std::fs::read_to_string("tests/fixtures/multilingual_controls.json")
        .expect("multilingual fixture reads");
    let fixture: Fixture = serde_json::from_str(&body).expect("multilingual fixture parses");
    assert_eq!(fixture.version, 1);
    for case in &fixture.cases {
        let tokens = tokens_with_camel_subtokens(&case.query);
        assert_eq!(
            tokens, case.expected_tokens,
            "tokenization mismatch on {}",
            case.id
        );
        assert_eq!(
            tokens,
            tokens_with_camel_subtokens(&case.query),
            "deterministic tokens"
        );
    }
    // CJK characters are single-character units, never one clause token.
    assert!(is_cjk_char('配'));
    assert!(is_cjk_char('設'));
    assert!(!is_cjk_char('a'));
    assert!(!is_cjk_char('Д'));
    let mandarin = tokens_with_camel_subtokens("配置文件在哪里解析？");
    assert!(mandarin.len() > 1, "CJK is split into units");
    assert!(
        mandarin.iter().all(|t| t.chars().count() == 1),
        "CJK units are single chars: {mandarin:?}"
    );
    // Bounded deterministic significant terms under TERM_CAP.
    let long_cjk: String = "配置解析设置".repeat(30);
    let terms = significant_terms(&long_cjk);
    assert!(!terms.is_empty());
    assert!(terms.len() <= TERM_CAP, "bounded by shared cap");
    assert_eq!(terms, significant_terms(&long_cjk));
    assert!(
        terms.iter().all(|t| !is_filler(t)),
        "single CJK chars load-bearing"
    );
    assert!(is_filler("я"), "two-byte filler rule unchanged");
    assert!(!is_filler("да"), "longer Cyrillic word survives byte rule");
    assert!(
        !is_filler("是"),
        "three-byte CJK single char survives byte rule"
    );
}

#[test]
fn cjk_grounding_docs_and_non_english_tripwires_stay_safe() {
    // Grounding helpers consume the same tokenizer.
    let hit = GroundedHit {
        id: "cjk".to_string(),
        name: "加载配置".to_string(),
        content: "解析设置文件".to_string(),
        doc: String::new(),
        vector_score: None,
        edge_names: Vec::new(),
    };
    let terms = significant_terms("配置解析");
    assert!(
        word_grounded_atoms(&terms, &hit) >= 2,
        "CJK query units ground against CJK row text"
    );
    assert!(row_names_subject(&terms, &hit));

    // Documentation grep uses the same tokenizer on live headings/prose.
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("guide.md"),
        "# 配置指南\n\n配置文件在哪里解析？程序读取并解析设置文件。\n",
    )
    .expect("write doc");
    let docs = docs_grep(dir.path(), "配置文件在哪里解析？", 3);
    assert!(!docs.is_empty(), "CJK docs section admitted");
    assert_eq!(docs[0].heading, "配置指南");

    assert_eq!(
        classify("symbol_id:42").intent,
        codanna::query::Intent::Exact
    );
    assert_eq!(
        classify("who calls authenticate_user").intent,
        codanna::query::Intent::CallerSeeking
    );
    assert_eq!(
        classify("what is this project about").intent,
        codanna::query::Intent::Orientation
    );
    assert_eq!(
        classify("what is IndexFacade").intent,
        codanna::query::Intent::Definition
    );
    // Malformed/empty/emoji text is safe.
    for edge in ["", "   ", "🚀🚀", "???", "a\u{200d}b"] {
        let _ = tokens_with_camel_subtokens(edge);
        let _ = significant_terms(edge);
        let _ = classify(edge);
    }
}
