//! Certification gates: pass matrix, shape checks, and preconditions.

use codanna::config::Settings;
use codanna::maintain::{
    ChangedFile, GateCtx, GateOutcome, apply_verified_patch, gates_passed, run_gates,
};
use std::sync::Arc;

fn ctx(max_bytes: usize, max_lines: usize) -> GateCtx<'static> {
    GateCtx {
        pre_hash: String::new(),
        protected_globs: &[],
        fix_class: "generic",
        max_bytes,
        max_changed_lines: max_lines,
        before_diags: &[],
        settings: Arc::new(Settings::default()),
    }
}

fn file<'a>(before: &'a str, after: &'a str) -> ChangedFile<'a> {
    ChangedFile {
        path: std::path::Path::new("src/a.rs"),
        before,
        after,
    }
}

#[test]
fn maintain_gates_pass_matrix() {
    let pass = vec![
        codanna::maintain::GateVerdict {
            id: "P1",
            outcome: GateOutcome::Pass,
        },
        codanna::maintain::GateVerdict {
            id: "P5",
            outcome: GateOutcome::Skip,
        },
    ];
    assert!(gates_passed(&pass));
    let fail = vec![codanna::maintain::GateVerdict {
        id: "P2",
        outcome: GateOutcome::Fail("no".to_string()),
    }];
    assert!(!gates_passed(&fail));
    // Skips outside P5/P7/P8 revert, exactly like a fail.
    let bad_skip = vec![codanna::maintain::GateVerdict {
        id: "P3",
        outcome: GateOutcome::Skip,
    }];
    assert!(!gates_passed(&bad_skip));
}

#[test]
fn maintain_gates_precondition_and_size() {
    let f = file("fn a() {}", "fn a() {}");
    let mut c = ctx(100, 10);
    c.pre_hash = codanna::indexing::calculate_hash("fn a() {}");
    let verdicts = run_gates(&f, &c);
    let p1 = verdicts.iter().find(|v| v.id == "P1").unwrap();
    assert!(matches!(p1.outcome, GateOutcome::Pass));

    c.pre_hash = "moved".to_string();
    let verdicts = run_gates(&f, &c);
    let p1 = verdicts.iter().find(|v| v.id == "P1").unwrap();
    assert!(matches!(p1.outcome, GateOutcome::Fail(_)));

    let big_text = "b".repeat(200);
    let big = file("a", &big_text);
    let verdicts = run_gates(&big, &ctx(100, 10));
    let p6 = verdicts.iter().find(|v| v.id == "P6").unwrap();
    assert!(matches!(p6.outcome, GateOutcome::Fail(_)));
}

#[test]
fn maintain_gates_scope_rejects_test_edits() {
    let before = "fn a() {}\n#[cfg(test)]\nmod tests {\nfn t() {}\n}\n";
    let after = "fn a() {}\n#[cfg(test)]\nmod tests {\nfn t2() {}\n}\n";
    let f = file(before, after);
    let verdicts = run_gates(&f, &ctx(10_000, 100));
    let p2 = verdicts.iter().find(|v| v.id == "P2").unwrap();
    assert!(
        matches!(p2.outcome, GateOutcome::Fail(_)),
        "test spans never take edits"
    );
}

#[test]
fn maintain_gates_parse_and_shape() {
    let good_before = "fn a() -> i32 {\n    1\n}\n";
    let good_after = "fn a() -> i32 {\n    2\n}\n";
    let f = file(good_before, good_after);
    let verdicts = run_gates(&f, &ctx(10_000, 100));
    let p3 = verdicts.iter().find(|v| v.id == "P3").unwrap();
    assert!(matches!(p3.outcome, GateOutcome::Pass), "{verdicts:?}");
    let p10 = verdicts.iter().find(|v| v.id == "P10").unwrap();
    assert!(matches!(p10.outcome, GateOutcome::Pass));

    let bad = file("fn a() {}", "fn a( {@@");
    let verdicts = run_gates(&bad, &ctx(10_000, 100));
    let p3 = verdicts.iter().find(|v| v.id == "P3").unwrap();
    assert!(matches!(p3.outcome, GateOutcome::Fail(_)));
}

#[test]
fn maintain_gates_verified_apply_writes_only_when_green() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("a.rs");
    std::fs::write(&path, "fn a() -> i32 {\n    1\n}\n").expect("write fixture");
    let changed = "fn a() -> i32 {\n    2\n}\n";
    // Happy path needs rustfmt; without it P4 fails closed and the
    // file stays byte-identical either way.
    let mut c = ctx(10_000, 100);
    c.pre_hash = codanna::indexing::calculate_hash("fn a() -> i32 {\n    1\n}\n");
    let report = apply_verified_patch(&path, changed, &c);
    let after = std::fs::read_to_string(&path).expect("read back");
    if report.is_kept() {
        assert_eq!(after, changed);
    } else {
        assert_eq!(
            after, "fn a() -> i32 {\n    1\n}\n",
            "refused patches never write"
        );
    }
    let _ = file;
}

#[test]
fn maintain_gates_shape_checks_symbol_identity() {
    use codanna::maintain::GateOutcome;
    // rustfmt legitimately drops redundant closure braces: symbol
    // identity holds where a whitespace-only comparison would refuse.
    let before = "fn a() -> i32 {\n    let f = || {\n        1\n    };\n    f()\n}\n";
    let after = "fn a() -> i32 {\n    let f = || 1;\n    f()\n}\n";
    let file = ChangedFile {
        path: std::path::Path::new("src/a.rs"),
        before,
        after,
    };
    let mut shaped = ctx(10_000, 100);
    shaped.fix_class = "rustfmt";
    let verdicts = run_gates(&file, &shaped);
    let p10 = verdicts.iter().find(|v| v.id == "P10").unwrap();
    assert!(matches!(p10.outcome, GateOutcome::Pass), "{verdicts:?}");

    // A deleted symbol fails the shape even though the rest certifies.
    let dropped = "fn a() -> i32 {\n    1\n}\nfn gone() {}\n";
    let kept = "fn a() -> i32 {\n    1\n}\n";
    let file = ChangedFile {
        path: std::path::Path::new("src/a.rs"),
        before: dropped,
        after: kept,
    };
    let verdicts = run_gates(&file, &shaped);
    let p10 = verdicts.iter().find(|v| v.id == "P10").unwrap();
    assert!(matches!(p10.outcome, GateOutcome::Fail(_)), "{verdicts:?}");
}
