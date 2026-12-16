use codanna::decision::{
    DecideBackend, DecisionFault, LocalDecideBackend, LocalRunner, PackedRow, ScoreVerdict,
    pack_rows,
};
use std::sync::Arc;

/// Stub session: deterministic verdicts, records rows for packing pins.
struct StubRunner {
    rows_seen: std::sync::Mutex<Vec<PackedRow>>,
    label: String,
}

impl StubRunner {
    fn new(label: &str) -> Self {
        Self {
            rows_seen: std::sync::Mutex::new(Vec::new()),
            label: label.to_string(),
        }
    }
}

impl LocalRunner for StubRunner {
    fn run_rows(&self, rows: &[PackedRow]) -> Result<Vec<ScoreVerdict>, DecisionFault> {
        *self.rows_seen.lock().expect("rows lock") = rows.to_vec();
        let mut out = Vec::new();
        for row in rows {
            for (key, _) in &row.questions {
                out.push(ScoreVerdict {
                    label: self.label.clone(),
                    confidence: 0.8,
                    distribution: vec![
                        (self.label.clone(), 0.8),
                        ("partial".to_string(), 0.15),
                        ("irrelevant".to_string(), 0.05),
                    ],
                });
                let _ = key;
            }
        }
        Ok(out)
    }
}

#[test]
fn decision_local_rows_share_state_for_two_questions() {
    let rows = pack_rows(
        "shared state",
        &["one".to_string(), "two".to_string()],
        2000,
    );
    assert_eq!(rows.len(), 1, "one state packs one row");
    assert_eq!(rows[0].state, "shared state");
    assert_eq!(rows[0].questions.len(), 2);
    assert_eq!(rows[0].questions[0].0, "q1");
    assert_eq!(rows[0].questions[1].0, "q2");
}

#[test]
fn decision_local_rows_split_at_sixteen() {
    let excerpts: Vec<String> = (0..17).map(|i| format!("excerpt {i}")).collect();
    let rows = pack_rows("s", &excerpts, 2000);
    assert_eq!(rows.len(), 2, "17 questions pack 16+1");
    assert_eq!(rows[0].questions.len(), 16);
    assert_eq!(rows[1].questions.len(), 1);
    assert_eq!(rows[1].questions[0].0, "q17");
}

#[test]
fn decision_local_rows_respect_token_budget() {
    // Estimate is chars/4: two 8000-token excerpts cannot share a row.
    let big = "x".repeat(32_000);
    let rows = pack_rows("s", &[big.clone(), big], 100_000);
    assert_eq!(rows.len(), 2, "token budget splits rows");
}

#[test]
fn decision_local_truncation_matches_remote_cap() {
    let long = "y".repeat(4_000);
    let rows = pack_rows("s", &[long], 2000);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].questions[0].1.chars().count(), 2000);
    let remote = codanna::decision::truncate_excerpt(&"y".repeat(4_000), 2000);
    assert_eq!(rows[0].questions[0].1, remote);
}

#[test]
fn decision_local_lazy_build_touches_no_model() {
    // A path that cannot exist still constructs: no disk or network yet.
    let backend = LocalDecideBackend::new("/no/such/decision/model.onnx", "decision", 2000);
    assert_eq!(backend.backend_name(), "local");
    let err = backend
        .judge("s", &["excerpt".to_string()])
        .expect_err("missing model degrades, never panics");
    assert!(
        matches!(err, DecisionFault::Unavailable(_)),
        "missing model degrades open: {err}"
    );
}

#[test]
fn decision_local_stub_taxonomy_and_audit() {
    let stub = Arc::new(StubRunner::new("relevant"));
    let backend = LocalDecideBackend::with_runner("stub-model", "decision", 2000, stub.clone());
    let secret = "local-secret-excerpt-k7";
    let out = backend
        .judge("shared state", &[secret.to_string(), "second".to_string()])
        .expect("stub judges");
    assert_eq!(out.verdicts.len(), 2);
    assert_eq!(out.verdicts[0].label, "relevant");
    assert_eq!(out.audit.host, "local");
    let flat = serde_json::to_value(&out.audit).expect("audit serializes");
    assert!(
        !flat.to_string().contains(secret),
        "no prompt bytes in audit"
    );
    assert_eq!(stub.rows_seen.lock().expect("lock").len(), 1);
}

#[test]
#[ignore = "needs a real d1-2B-ONNX checkout; run via the live gate with CODANNA_DECISION_LIVE_MODEL set"]
fn decision_local_live_decoder_smoke() {
    let Some(path) = std::env::var_os("CODANNA_DECISION_LIVE_MODEL") else {
        return;
    };
    let backend = LocalDecideBackend::new(&path.to_string_lossy(), "decision", 2000);
    // Never panics; either judging path or a labelled degrade is fine.
    let _ = backend.judge("probe state", &["probe excerpt".to_string()]);
}
