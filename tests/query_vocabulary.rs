//! Shared identifier-segment, normalization, and search-vocabulary contracts.

use codanna::query::vocabulary::{
    extract_search_terms, is_distinctive_identifier, normalize_search_token,
    segment_lookup_variants, split_identifier_segments, term_forms, term_matches_token,
    text_token_forms, tokens_with_camel_subtokens, whole_token_match,
};

#[test]
fn identifier_segments_cover_case_scripts_and_bounds() {
    assert_eq!(
        split_identifier_segments("getUserName"),
        vec!["get", "user", "name"]
    );
    assert_eq!(
        split_identifier_segments("HTTPServer"),
        vec!["http", "server"]
    );
    assert_eq!(
        split_identifier_segments("parse_json"),
        vec!["parse", "json"]
    );
    assert_eq!(
        split_identifier_segments("kebab-case-name"),
        vec!["kebab", "case", "name"]
    );
    assert_eq!(
        split_identifier_segments("foo.bar/baz"),
        vec!["foo", "bar", "baz"]
    );
    assert_eq!(
        split_identifier_segments("base64Encode"),
        vec!["base64", "encode"]
    );
    assert_eq!(split_identifier_segments("v2"), vec!["v2"]);
    assert!(split_identifier_segments("123").is_empty());
    assert_eq!(
        split_identifier_segments("a_B_cc"),
        vec!["cc"],
        "short fragments are dropped"
    );
    let long = "x".repeat(40);
    assert!(split_identifier_segments(&long).is_empty());
    assert_eq!(
        split_identifier_segments("加载配置"),
        vec!["加载配置"],
        "CJK runs stay Unicode-safe"
    );
    assert_eq!(split_identifier_segments("parse配置"), vec!["parse配置"]);
    assert_eq!(
        split_identifier_segments("FooFoo"),
        vec!["foo"],
        "duplicate segments keep first occurrence"
    );
    let many = (0..20)
        .map(|index| format!("segment{index}"))
        .collect::<Vec<_>>()
        .join("_");
    let segments = split_identifier_segments(&many);
    assert_eq!(segments.len(), 12, "segment cap bounds index growth");
    assert_eq!(
        split_identifier_segments(&many),
        segments,
        "segmentation is deterministic"
    );
    for segment in &segments {
        assert_eq!(segment, &segment.to_lowercase());
        assert!(!segment.chars().all(|c| c.is_ascii_digit()));
    }
}

#[test]
fn identifier_segments_do_not_invent_substring_matches() {
    assert_eq!(split_identifier_segments("bound"), vec!["bound"]);
    assert_eq!(split_identifier_segments("inbound"), vec!["inbound"]);
    assert!(!split_identifier_segments("inbound").contains(&"bound".to_string()));
    assert!(!split_identifier_segments("blast").contains(&"ast".to_string()));
    assert!(!split_identifier_segments("client").contains(&"cli".to_string()));
    assert_eq!(split_identifier_segments("dies"), vec!["dies"]);
    assert_eq!(split_identifier_segments("changed"), vec!["changed"]);
    assert_eq!(split_identifier_segments("files"), vec!["files"]);
    assert_eq!(split_identifier_segments("file"), vec!["file"]);
}

#[test]
fn segment_lookup_variants_fold_plural_classes_only() {
    assert_eq!(segment_lookup_variants("boxes"), vec!["boxes", "box"]);
    assert_eq!(segment_lookup_variants("classes"), vec!["classes", "class"]);
    assert_eq!(
        segment_lookup_variants("caches"),
        vec!["caches", "cach", "cache"],
        "ambiguous -ches emits both keys"
    );
    assert_eq!(
        segment_lookup_variants("services"),
        vec!["services", "service"]
    );
    assert_eq!(segment_lookup_variants("process"), vec!["process"]);
    assert_eq!(segment_lookup_variants("class"), vec!["class"]);
    assert_eq!(
        segment_lookup_variants("Résumés"),
        vec!["resumes", "resume"],
        "normalization strips combining marks before plural folding"
    );
    let variants = segment_lookup_variants("caches");
    let unique: std::collections::HashSet<_> = variants.iter().collect();
    assert_eq!(unique.len(), variants.len());
}

#[test]
fn search_term_extraction_reuses_shared_forms_and_fillers() {
    let terms = extract_search_terms("where is the getUserName configuration?");
    for want in ["getusername", "user", "name", "configuration", "config"] {
        assert!(
            terms.contains(&want.to_string()),
            "missing {want}: {terms:?}"
        );
    }
    assert!(!terms.iter().any(|term| term == "where" || term == "the"));
    let snake = extract_search_terms("cache_service");
    for want in ["cache_service", "cache", "service"] {
        assert!(
            snake.contains(&want.to_string()),
            "missing {want}: {snake:?}"
        );
    }
    let cjk = extract_search_terms("配置文件在哪里解析");
    assert!(!cjk.is_empty());
    assert!(cjk.iter().any(|term| term == "配"));
    assert!(extract_search_terms("   ").is_empty());
    assert!(extract_search_terms("the a an").is_empty());
    let capped = extract_search_terms(
        &(0..100)
            .map(|i| format!("term{i}"))
            .collect::<Vec<_>>()
            .join(" "),
    );
    assert!(capped.len() <= codanna::query::TERM_CAP);
    let repeat = extract_search_terms("getUserName get user");
    let unique: std::collections::HashSet<_> = repeat.iter().collect();
    assert_eq!(unique.len(), repeat.len(), "terms stay deduplicated");
}

#[test]
fn normalization_and_distinctiveness_are_unicode_safe() {
    assert_eq!(normalize_search_token("  Résumé  "), "resume");
    assert_eq!(normalize_search_token("HTTP_SERVER"), "http_server");
    assert_eq!(normalize_search_token("配置"), "配置");
    assert_eq!(normalize_search_token("Straße"), "straße");

    assert!(is_distinctive_identifier("getUserName"));
    assert!(is_distinctive_identifier("HTTP"));
    assert!(is_distinctive_identifier("parse_json"));
    assert!(is_distinctive_identifier("user2"));
    assert!(is_distinctive_identifier("ORGUserStore"));
    assert!(!is_distinctive_identifier("flat"));
    assert!(!is_distinctive_identifier("Screen"));
    assert!(!is_distinctive_identifier(""));
}

#[test]
fn existing_shared_vocabulary_contracts_stay_unchanged() {
    assert_eq!(
        tokens_with_camel_subtokens("HTTPServer snake_case kebab-case"),
        vec![
            "httpserver",
            "http",
            "server",
            "snake_case",
            "snake",
            "case",
            "kebab",
            "case"
        ]
    );
    assert_eq!(
        tokens_with_camel_subtokens("解释配置"),
        vec!["解", "释", "配", "置"]
    );
    let forms = term_forms("reranking");
    assert_eq!(forms.first().map(String::as_str), Some("reranking"));
    assert!(forms.iter().any(|form| form == "rerank"));
    assert!(term_matches_token("config", "configuration"));
    assert!(!term_matches_token("ast", "blast"));
    assert!(!term_matches_token("cli", "client"));
    assert!(!term_matches_token("bound", "inbound"));
    assert!(term_matches_token("changing", "changed"));
    assert!(!whole_token_match("bound", &text_token_forms("inbound")));
    assert!(!whole_token_match("changing", &text_token_forms("changed")));
    assert!(whole_token_match("file", &text_token_forms("files")));
    assert!(whole_token_match("die", &text_token_forms("dies")));
    assert!(whole_token_match("配", &text_token_forms("加载配置")));
}
