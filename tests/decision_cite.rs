use codanna::query::{
    Freshness, GAP_AMBIGUITY, GAP_DROPPED_NEVER_SERVED, GAP_NO_DEFINITION, GAP_NO_DOCSTRING,
    GAP_STALE_EXCERPT, ambiguity_gap, cite_symbol, collision_entries, dropped_gap, rollup,
    verify_excerpt,
};
use codanna::{FileId, Range, Symbol, SymbolId, SymbolKind};

fn symbol(name: &str, id: u32, sig: Option<&str>, doc: Option<&str>) -> Symbol {
    let mut s = Symbol::new(
        SymbolId::new(id).unwrap(),
        name,
        SymbolKind::Function,
        FileId::new(1).unwrap(),
        Range::new(0, 0, 2, 1),
    )
    .with_file_path("src/lib.rs");
    if let Some(sig) = sig {
        s = s.with_signature(sig);
    }
    if let Some(doc) = doc {
        s = s.with_doc(doc);
    }
    s
}

#[test]
fn decision_cite_verify_fresh_stale_unverified() {
    let live = Some("fn add(a: i32) -> i32 {\n    // Adds two numbers\n}");
    assert_eq!(
        verify_excerpt(live, Some("fn add(a: i32) -> i32")),
        Freshness::Fresh
    );
    assert_eq!(verify_excerpt(live, Some("fn removed()")), Freshness::Stale);
    assert_eq!(verify_excerpt(None, Some("fn add")), Freshness::Unverified);
    assert_eq!(verify_excerpt(live, None), Freshness::Unverified);
    assert_eq!(verify_excerpt(live, Some("   ")), Freshness::Unverified);
}

#[test]
fn decision_cite_rollup_worst_wins() {
    assert_eq!(rollup(&[]), Freshness::Fresh);
    assert_eq!(
        rollup(&[Freshness::Fresh, Freshness::Fresh]),
        Freshness::Fresh
    );
    assert_eq!(
        rollup(&[Freshness::Fresh, Freshness::Unverified]),
        Freshness::Unverified
    );
    assert_eq!(
        rollup(&[Freshness::Unverified, Freshness::Stale]),
        Freshness::Stale
    );
    assert_eq!(
        rollup(&[Freshness::Fresh, Freshness::Stale]),
        Freshness::Stale
    );
}

#[test]
fn decision_cite_symbol_fresh_and_gaps() {
    let live = "fn add(a: i32) -> i32 {\n    // Adds two numbers\n}";
    let s = symbol(
        "add",
        7,
        Some("fn add(a: i32) -> i32"),
        Some("Adds two numbers"),
    );
    let (citation, gaps, freshness) = cite_symbol(&s, Some(live));
    assert_eq!(citation.symbol_id, 7);
    assert_eq!(citation.file, "src/lib.rs");
    assert_eq!(citation.symbol, "add");
    assert_eq!(freshness, Freshness::Fresh);
    assert!(gaps.is_empty(), "fresh row carries no gaps: {gaps:?}");
    // Citation carries no line numbers.
    let line = codanna::query::citation_line(&citation);
    assert!(line.contains("src/lib.rs"));
    assert!(line.contains("add"));
    assert!(
        !line.contains(':') || line.contains("Citation:"),
        "no line numbers: {line}"
    );
}

#[test]
fn decision_cite_symbol_stale_and_missing_doc() {
    let live = "fn add() { rewritten }";
    let s = symbol("add", 7, Some("fn add(a: i32) -> i32"), None);
    let (citation, gaps, freshness) = cite_symbol(&s, Some(live));
    assert_eq!(freshness, Freshness::Stale);
    assert_eq!(citation.freshness, Freshness::Stale);
    assert!(
        gaps.iter().any(|g| g.kind == GAP_NO_DOCSTRING),
        "missing doc is an explicit gap: {gaps:?}"
    );
    let live_missing: Option<&str> = None;
    let (_, gaps, freshness) = cite_symbol(&s, live_missing);
    assert_eq!(freshness, Freshness::Unverified);
    assert!(
        gaps.iter().any(|g| g.kind == GAP_NO_DEFINITION),
        "unreadable bytes are an explicit gap: {gaps:?}"
    );
}

#[test]
fn decision_cite_present_excerpt_decides_without_doc() {
    let live = "fn helper() -> i32 {\n    42\n}";
    let s = symbol("helper", 1, Some("fn helper() -> i32"), None);
    let (_, gaps, freshness) = cite_symbol(&s, Some(live));
    assert_eq!(freshness, Freshness::Fresh);
    assert!(gaps.iter().any(|g| g.kind == GAP_NO_DOCSTRING));
    let bare = symbol("bare", 2, None, None);
    let (_, _, freshness) = cite_symbol(&bare, Some(live));
    assert_eq!(freshness, Freshness::Unverified);
}

#[test]
fn decision_cite_multiline_doc_markers_verify_fresh() {
    // Stored docs arrive unmarked while live bytes keep `///`; the
    // verifier strips markers before comparing, so multi-line docs verify.
    let live = "/// Route a fused NL query: caller/definition intents\n/// with a resolvable target.\npub fn steer() {}";
    let doc = "Route a fused NL query: caller/definition intents\nwith a resolvable target.";
    let s = symbol("steer", 9, Some("pub fn steer() {}"), Some(doc));
    let (_, gaps, freshness) = cite_symbol(&s, Some(live));
    assert_eq!(freshness, Freshness::Fresh);
    assert!(gaps.is_empty(), "fresh row carries no gaps: {gaps:?}");
}

#[test]
fn decision_cite_changed_multiline_doc_still_stale() {
    // Marker stripping must not neuter the check: changed prose still fires.
    let live = "/// Route a fused NL query: caller/definition intents\n/// with an unresolvable target.\npub fn steer() {}";
    let doc = "Route a fused NL query: caller/definition intents\nwith a resolvable target.";
    let s = symbol("steer", 9, Some("pub fn steer() {}"), Some(doc));
    let (_, gaps, freshness) = cite_symbol(&s, Some(live));
    assert_eq!(freshness, Freshness::Stale);
    assert!(
        gaps.iter().any(|g| g.kind == GAP_STALE_EXCERPT),
        "changed prose is an explicit gap: {gaps:?}"
    );
}

#[test]
fn decision_cite_collision_lists_never_top1() {
    let a = symbol("helper", 2, None, None).with_file_path("src/a.rs");
    let b = symbol("helper", 1, None, None).with_file_path("src/b.rs");
    let entries = collision_entries(&[a.clone(), b.clone()]);
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].symbol_id, 1);
    assert_eq!(entries[1].symbol_id, 2);
    assert!(entries.iter().all(|e| e.symbol == "helper"));
    let gap = ambiguity_gap("helper", &[a, b]);
    assert_eq!(gap.kind, GAP_AMBIGUITY);
    assert!(gap.detail.contains("symbol_id:1"));
    assert!(gap.detail.contains("symbol_id:2"));
}

#[test]
fn decision_cite_dropped_gap_explicit() {
    assert!(dropped_gap(0).is_none());
    let gap = dropped_gap(3).expect("nonzero drops list");
    assert_eq!(gap.kind, GAP_DROPPED_NEVER_SERVED);
    assert!(gap.detail.contains('3'));
}

#[test]
fn decision_cite_unchanged_fields_byte_identical() {
    let s = symbol("add", 7, Some("fn add()"), Some("Adds"));
    let before = serde_json::to_value(&s).expect("symbol serializes");
    let (citation, _, _) = cite_symbol(&s, Some("fn add() Adds"));
    let after = serde_json::to_value(&s).expect("symbol untouched");
    assert_eq!(before, after, "citing never mutates the row");
    assert_eq!(citation.kind, "Function");
}
