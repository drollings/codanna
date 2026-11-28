//! Suggestion parsing, application, recipes, and test-span detection.

use codanna::maintain::{
    apply_suggestions, insert_use_line, parse_clippy_span, parse_clippy_suggestions, recipe_import,
    recipe_mut, test_spans,
};

fn span(
    file: &str,
    start: u64,
    end: u64,
    replacement: &str,
    applicable: &str,
) -> serde_json::Value {
    serde_json::json!({
        "file_name": file,
        "byte_start": start,
        "byte_end": end,
        "suggested_replacement": replacement,
        "suggestion_applicability": applicable,
    })
}

#[test]
fn maintain_suggest_span_converts_only_machine_applicable() {
    let good = span("src/a.rs", 10, 14, "mut ", "MachineApplicable");
    let parsed = parse_clippy_span(&good, "src/a.rs").expect("converts");
    assert_eq!(parsed.start, 10);
    assert_eq!(parsed.end, 14);
    assert_eq!(parsed.replacement, "mut ");
    let maybe = span("src/a.rs", 10, 14, "mut ", "MaybeIncorrect");
    assert!(parse_clippy_span(&maybe, "src/a.rs").is_none());
    let back = span("src/a.rs", 20, 10, "x", "MachineApplicable");
    assert!(parse_clippy_span(&back, "src/a.rs").is_none());
    assert!(parse_clippy_span(&good, "").is_none());
}

#[test]
fn maintain_suggest_json_parses_message_lines_only() {
    let body = format!(
        "{}\n{}\nnot json\n",
        serde_json::json!({
            "reason": "compiler-message",
            "message": {"spans": [span("src/a.rs", 1, 2, "b", "MachineApplicable")]}
        }),
        serde_json::json!({"reason": "build-finished", "success": true}),
    );
    let out = parse_clippy_suggestions(&body);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].file, "src/a.rs");
}

#[test]
fn maintain_suggest_apply_reverse_order_defers_overlaps() {
    let text = "aaa bbb ccc";
    let suggestions = [
        // Overlap: second defers after the first applies.
        serde_json::json!({"file_name": "f", "byte_start": 0u64, "byte_end": 3u64, "suggested_replacement": "AAA", "suggestion_applicability": "MachineApplicable"}),
    ];
    let parsed: Vec<_> = suggestions
        .iter()
        .filter_map(|s| parse_clippy_span(s, "f"))
        .collect();
    let outcome = apply_suggestions(text, &parsed, &[]);
    assert_eq!(outcome.text, "AAA bbb ccc");
    assert_eq!(outcome.applied, 1);

    let overlapping = vec![
        parse_clippy_span(&span("f", 0, 5, "X", "MachineApplicable"), "f").unwrap(),
        parse_clippy_span(&span("f", 4, 7, "Y", "MachineApplicable"), "f").unwrap(),
    ];
    let outcome = apply_suggestions(text, &overlapping, &[]);
    assert_eq!(outcome.applied, 1);
    assert_eq!(outcome.deferred, 1);

    // Excluded ranges never apply.
    let outcome = apply_suggestions(text, &parsed, &[(0, 11)]);
    assert_eq!(outcome.text, text);
    assert_eq!(outcome.deferred, 1);
}

#[test]
fn maintain_suggest_recipes_shape_checked() {
    // Offset 13 names the binding (`x`); the recipe owns the `let`.
    assert_eq!(
        recipe_mut("fn f() { let x = 1; }", 13),
        Some("fn f() { let mut x = 1; }".to_string())
    );
    assert_eq!(recipe_mut("fn f() { let x = 1; }", 500), None);
    assert_eq!(recipe_mut("fn f() { x = 1; }", 10), None);
    assert_eq!(
        recipe_import(&["crate::a::Thing".to_string()]),
        Some("use crate::a::Thing;\n".to_string())
    );
    assert!(recipe_import(&[]).is_none());
    assert!(recipe_import(&["a".to_string(), "b".to_string()]).is_none());
}

#[test]
fn maintain_suggest_insert_use_after_header() {
    let text = "use std::fs;\n\nfn main() {}\n";
    assert_eq!(
        insert_use_line(text, "use crate::a;\n"),
        "use std::fs;\nuse crate::a;\n\nfn main() {}\n"
    );
    let bare = "fn main() {}\n";
    assert_eq!(
        insert_use_line(bare, "use crate::a;\n"),
        "use crate::a;\nfn main() {}\n"
    );
}

#[test]
fn maintain_suggest_test_spans_cover_mod_tests() {
    let text = "fn a() {}\n#[cfg(test)]\nmod tests {\nfn b() {}\n}\nfn c() {}\n";
    let spans = test_spans(text);
    assert_eq!(spans.len(), 1);
    let (start, end) = spans[0];
    assert!(text[start as usize..end as usize].contains("fn b()"));
    assert!(!text[start as usize..end as usize].contains("fn c()"));

    let plain = "fn a() {}\nfn c() {}\n";
    assert!(test_spans(plain).is_empty());
    // Declaration without a body has no inline spans to protect.
    let decl = "#[cfg(test)]\nmod tests;\nfn c() {}\n";
    assert!(test_spans(decl).is_empty());
}
