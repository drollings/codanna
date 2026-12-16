//! Ladder composition: rule → cache → judge → fallback, shadow-costed.

use codanna::config::{DecisionModelConfig, Settings};
use codanna::decision::{
    AuditRecord, DecideBackend, DecisionFault, DecisionPoint, JudgeOutput, Ladder,
    LadderBackend, LadderCtx, RowKind, Rung, ScoreVerdict, cache_key, decision_filter,
    model_fingerprint, recall_ctx, recall_pair, rung_line,
};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

static SERIAL: Mutex<()> = Mutex::new(());
fn lock() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn verdict(label: &str, confidence: f32) -> ScoreVerdict {
    ScoreVerdict {
        label: label.to_string(),
        confidence,
        distribution: vec![(label.to_string(), confidence)],
    }
}

fn audit() -> AuditRecord {
    AuditRecord {
        call_id: 1,
        model: "stub".to_string(),
        host: "stub".to_string(),
        request_bytes: 0,
        response_bytes: 0,
        point: "recall.relevance".to_string(),
        spec_version: 1,
        model_fingerprint: model_fingerprint("stub"),
    }
}

/// Scripted judge: fixed labels in order, counted sends, pluggable fault.
struct Scripted {
    labels: Vec<(String, f32)>,
    hits: AtomicUsize,
    fault: Mutex<fn(usize) -> Option<DecisionFault>>,
}

impl Scripted {
    fn ok(labels: Vec<(&str, f32)>) -> Self {
        Self::with_fault(labels, |_| None)
    }
    fn with_fault(labels: Vec<(&str, f32)>, fault: fn(usize) -> Option<DecisionFault>) -> Self {
        Self {
            labels: labels.into_iter().map(|(l, c)| (l.to_string(), c)).collect(),
            hits: AtomicUsize::new(0),
            fault: Mutex::new(fault),
        }
    }
    fn sends(&self) -> usize {
        self.hits.load(Ordering::SeqCst)
    }
}

impl DecideBackend for Scripted {
    fn judge(&self, _state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        let hit = self.hits.fetch_add(1, Ordering::SeqCst);
        if let Some(fault) = self.fault.lock().unwrap()(hit) {
            return Err(fault);
        }
        assert_eq!(self.labels.len(), excerpts.len(), "script covers the batch");
        Ok(JudgeOutput {
            verdicts: self.labels.iter().map(|(l, c)| verdict(l, *c)).collect(),
            audit: audit(),
        })
    }
    fn backend_name(&self) -> &'static str {
        "script"
    }
}

fn ctx<'a>(model: &'a str, endpoint: &'a str) -> LadderCtx<'a> {
    LadderCtx {
        point: DecisionPoint::RecallRelevance,
        model,
        endpoint,
        bypass: false,
        spec_version: 1,
    }
}

#[test]
fn cache_serves_repeat_judgments_without_redial() {
    let _g = lock();
    let ladder = Ladder::new().unwrap();
    let backend = Scripted::ok(vec![("relevant", 0.95)]);
    let excerpts = vec!["fn f() {}".to_string()];
    let first = ladder.judge_rows(&backend, &ctx("m", "e"), "s", &excerpts);
    assert_eq!(first.rungs, vec![Rung::Judged]);
    assert!(!first.degraded);
    assert_eq!(ladder.cache_len(), 1);
    let second = ladder.judge_rows(&backend, &ctx("m", "e"), "s", &excerpts);
    assert_eq!(second.rungs, vec![Rung::Cache]);
    assert_eq!(backend.sends(), 1, "repeat served from cache");
    assert_eq!(
        second.verdicts[0].as_ref().unwrap().label,
        first.verdicts[0].as_ref().unwrap().label
    );
}

#[test]
fn degraded_verdicts_never_store_or_serve() {
    let _g = lock();
    let ladder = Ladder::with_bounds(16, 8, 60_000).unwrap();
    // First send faults, then the backend heals on the same script.
    let backend = Scripted::with_fault(vec![("relevant", 0.9)], |hit| {
        (hit == 0).then(|| DecisionFault::Unavailable("down".to_string()))
    });
    let excerpts = vec!["fn f() {}".to_string()];
    let first = ladder.judge_rows(&backend, &ctx("m", "e"), "s", &excerpts);
    assert_eq!(first.rungs, vec![Rung::Fallback]);
    assert!(first.degraded);
    assert_eq!(ladder.cache_len(), 0, "faults never store");
    // Healed judge stores; the next call hits instead of redialing.
    let second = ladder.judge_rows(&backend, &ctx("m", "e"), "s", &excerpts);
    assert_eq!(second.rungs, vec![Rung::Judged]);
    let third = ladder.judge_rows(&backend, &ctx("m", "e"), "s", &excerpts);
    assert_eq!(third.rungs, vec![Rung::Cache]);
    assert_eq!(backend.sends(), 2);
}

#[test]
fn identity_axes_miss_by_construction() {
    let _g = lock();
    let ladder = Ladder::new().unwrap();
    let backend = Scripted::ok(vec![("relevant", 0.9)]);
    let excerpts = vec!["fn f() {}".to_string()];
    let _ = ladder.judge_rows(&backend, &ctx("model-a", "e"), "s", &excerpts);
    // Fingerprint change (new model string) misses.
    let missed = ladder.judge_rows(&backend, &ctx("model-b", "e"), "s", &excerpts);
    assert_eq!(missed.rungs, vec![Rung::Judged]);
    assert_eq!(backend.sends(), 2);
    // New excerpt misses.
    let other = vec!["fn g() {}".to_string()];
    let missed = ladder.judge_rows(&backend, &ctx("model-a", "e"), "s", &other);
    assert_eq!(missed.rungs, vec![Rung::Judged]);
    // Spec-version bump misses at the key scheme (registry frozen at v1,
    // so the bump is pinned where versions can differ: the key).
    let v1 = cache_key("recall.relevance", 1, "m", "e", "fp", "s", "x");
    let v2 = cache_key("recall.relevance", 2, "m", "e", "fp", "s", "x");
    assert_ne!(v1, v2);
    assert_eq!(v1, cache_key("recall.relevance", 1, "m", "e", "fp", "s", "x"));
}

#[test]
fn breaker_trips_on_consecutive_unavailable() {
    let _g = lock();
    let ladder = Ladder::with_bounds(16, 2, 60_000).unwrap();
    let backend =
        Scripted::with_fault(vec![("relevant", 0.9)], |_| {
            Some(DecisionFault::Unavailable("down".to_string()))
        });
    let excerpts = vec!["fn f() {}".to_string()];
    let c = ctx("m", "e");
    let _ = ladder.judge_rows(&backend, &c, "s", &excerpts);
    let _ = ladder.judge_rows(&backend, &c, "s", &excerpts);
    assert!(ladder.breaker_open());
    let third = ladder.judge_rows(&backend, &c, "s", &excerpts);
    assert_eq!(third.rungs, vec![Rung::Fallback]);
    assert_eq!(backend.sends(), 2, "open breaker sends nothing");
}

#[test]
fn breaker_half_open_recovers_without_sleeping() {
    let _g = lock();
    // Zero cooldown expires the open window at once: the next call takes
    // the single half-open trial instead of sleeping out a window.
    let ladder = Ladder::with_bounds(16, 1, 0).unwrap();
    let backend = Scripted::with_fault(vec![("relevant", 0.9)], |hit| {
        (hit == 0).then(|| DecisionFault::Unavailable("blip".to_string()))
    });
    // First send trips on one fault, then the backend heals on its own.
    let excerpts = vec!["fn f() {}".to_string()];
    let c = ctx("m", "e");
    let first = ladder.judge_rows(&backend, &c, "s", &excerpts);
    assert_eq!(first.rungs, vec![Rung::Fallback]);
    // The trial redials, the healed judge answers, the breaker closes.
    let second = ladder.judge_rows(&backend, &c, "s", &excerpts);
    assert_eq!(second.rungs, vec![Rung::Judged]);
    assert!(!ladder.breaker_open());
    assert_eq!(backend.sends(), 2);
}

#[test]
fn flaky_transient_never_trips() {
    let _g = lock();
    let ladder = Ladder::with_bounds(16, 2, 60_000).unwrap();
    // Fails every other send: consecutive count never reaches the trip.
    let backend = Scripted::with_fault(vec![("relevant", 0.9)], |hit| {
        (hit % 2 == 0).then(|| DecisionFault::Unavailable("flaky".to_string()))
    });
    let c = ctx("m", "e");
    // Distinct excerpts per call so the cache never masks a send.
    for i in 0..4 {
        let excerpts = vec![format!("fn f{i}() {{}}")];
        let outcome = ladder.judge_rows(&backend, &c, "s", &excerpts);
        assert_eq!(
            outcome.rungs,
            vec![if i % 2 == 0 { Rung::Fallback } else { Rung::Judged }]
        );
    }
    assert!(!ladder.breaker_open(), "flaky never trips");
    assert_eq!(backend.sends(), 4);
}

#[test]
fn permanent_faults_never_trip() {
    let _g = lock();
    for rejected in [true, false] {
        let ladder = Ladder::with_bounds(16, 1, 60_000).unwrap();
        // Threshold 1 would trip on any counted fault; permanent faults
        // prove the endpoint alive and reset instead.
        let backend = if rejected {
            Scripted::with_fault(vec![("relevant", 0.9)], |_| {
                Some(DecisionFault::Rejected("bad request".to_string()))
            })
        } else {
            Scripted::with_fault(vec![("relevant", 0.9)], |_| {
                Some(DecisionFault::Decode("unusable body".to_string()))
            })
        };
        let c = ctx("m", "e");
        for i in 0..2 {
            let outcome = ladder.judge_rows(&backend, &c, "s", &[format!("fn f{i}() {{}}")]);
            assert_eq!(outcome.rungs, vec![Rung::Fallback]);
        }
        assert!(!ladder.breaker_open());
        assert_eq!(backend.sends(), 2);
    }
}

#[test]
fn bulk_preserves_input_order_with_unjudged_tail() {
    let _g = lock();
    let ladder = Ladder::new().unwrap();
    let backend = Scripted::ok(vec![
        ("relevant", 0.95),
        ("irrelevant", 0.9),
        ("relevant", 0.8),
    ]);
    let excerpts = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let outcome = ladder.judge_rows(&backend, &ctx("m", "e"), "s", &excerpts);
    let labels: Vec<&str> = outcome.verdicts.iter().map(|v| v.as_ref().unwrap().label.as_str()).collect();
    assert_eq!(labels, vec!["relevant", "irrelevant", "relevant"]);
    assert_eq!(outcome.rungs, vec![Rung::Judged; 3]);
    // Through the filter: capped head judged, overflow passes unjudged.
    let config = DecisionModelConfig {
        enabled: true,
        mode: "enforce".to_string(),
        max_candidates: 2,
        ..Default::default()
    };
    let ladder = Ladder::new().unwrap();
    let backend = Scripted::ok(vec![("relevant", 0.95), ("relevant", 0.95)]);
    let head = vec!["a".to_string(), "b".to_string()];
    let composed = LadderBackend::new(&ladder, &backend, ctx("m", "e"));
    let capped = decision_filter(&composed, &config, "s", &head);
    assert_eq!(capped.judged, 2);
    assert_eq!(composed.last_rungs(), vec![Rung::Judged, Rung::Judged]);
    // Overflow rows pass through untouched in input-relative order.
    let wide = vec![
        "a".to_string(),
        "b".to_string(),
        "c".to_string(),
        "d".to_string(),
    ];
    let backend = Scripted::ok(vec![("relevant", 0.95), ("relevant", 0.95)]);
    let ladder = Ladder::new().unwrap();
    let composed = LadderBackend::new(&ladder, &backend, ctx("m", "e"));
    let filtered = decision_filter(&composed, &config, "s", &wide);
    assert_eq!(filtered.actions.len(), 4);
    assert!(filtered.actions[..2].iter().all(|a| a.action == RowKind::Keep));
    assert!(filtered.actions[2..].iter().all(|a| a.action == RowKind::Unjudged));
    assert_eq!(composed.last_rungs().len(), 2, "rungs cover the head only");
}

#[test]
fn rung_audit_names_every_row() {
    let _g = lock();
    let ladder = Ladder::new().unwrap();
    let backend = Scripted::ok(vec![("relevant", 0.9)]);
    // Bypass names rule rows without judging.
    let bypass = LadderCtx {
        point: DecisionPoint::RecallRelevance,
        model: "m",
        endpoint: "e",
        bypass: true,
        spec_version: 1,
    };
    let ruled = ladder.judge_rows(&backend, &bypass, "s", &["x".to_string()]);
    assert_eq!(ruled.rungs, vec![Rung::Rule]);
    assert!(ruled.verdicts.iter().all(|v| v.is_none()));
    assert!(!ruled.degraded);
    // Empty input judges nothing and degrades nothing.
    let empty = ladder.judge_rows(&backend, &ctx("m", "e"), "s", &[]);
    assert!(empty.rungs.is_empty() && !empty.degraded);
    // The tally line carries the partition key and the rung counts.
    let line = rung_line("recall.relevance", 1, "fp", 0, 2, 1, 1, true);
    for part in [
        "point=recall.relevance",
        "spec_version=1",
        "fingerprint=fp",
        "rule=0",
        "cache=2",
        "judged=1",
        "fallback=1",
        "degraded=true",
    ] {
        assert!(line.contains(part), "rung line names {part}: {line}");
    }
}

#[test]
fn shadow_served_bytes_identical_through_the_ladder() {
    let _g = lock();
    let settings = Settings::default();
    let (model, endpoint) = recall_pair(&settings);
    for mode in ["shadow", "enforce"] {
        let config = DecisionModelConfig {
            enabled: true,
            mode: mode.to_string(),
            ..Default::default()
        };
        let ladder = Ladder::new().unwrap();
        let excerpts = vec!["fn f() {}".to_string(), "fn g() {}".to_string()];
        let mk = || Scripted::ok(vec![("relevant", 0.95), ("irrelevant", 0.9)]);
        let direct = decision_filter(&mk(), &config, "s", &excerpts);
        let backend = mk();
        let composed = LadderBackend::new(&ladder, &backend, recall_ctx(&model, &endpoint, false));
        let via_ladder = decision_filter(&composed, &config, "s", &excerpts);
        assert_eq!(direct.actions, via_ladder.actions, "mode={mode}");
        assert_eq!(composed.last_rungs(), vec![Rung::Judged, Rung::Judged]);
        // The composed audit carries the triple, never prompt bytes.
        let out = composed.judge("s", &excerpts).unwrap();
        assert_eq!(out.audit.point, "recall.relevance");
        assert_eq!(out.audit.spec_version, 1);
    }
}

#[test]
fn concurrent_same_key_coalesces_to_one_backend_call() {
    use std::sync::Arc;
    let ladder = Arc::new(Ladder::new().unwrap());
    // Slow backend so the two callers overlap in flight.
    struct Slow {
        hits: AtomicUsize,
    }
    impl DecideBackend for Slow {
        fn judge(
            &self,
            _state: &str,
            excerpts: &[String],
        ) -> Result<JudgeOutput, DecisionFault> {
            self.hits.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(200));
            Ok(JudgeOutput {
                verdicts: excerpts
                    .iter()
                    .map(|_| verdict("relevant", 0.9))
                    .collect(),
                audit: audit(),
            })
        }
        fn backend_name(&self) -> &'static str {
            "slow"
        }
    }
    let backend = Arc::new(Slow {
        hits: AtomicUsize::new(0),
    });
    let (a_backend, b_backend) = (Arc::clone(&backend), Arc::clone(&backend));
    let (a_ladder, b_ladder) = (Arc::clone(&ladder), Arc::clone(&ladder));
    let a_excerpts = vec!["fn f() {}".to_string()];
    let b_excerpts = vec!["fn f() {}".to_string()];
    let a = std::thread::spawn(move || {
        a_ladder.judge_rows(&*a_backend, &ctx("m", "e"), "s", &a_excerpts)
    });
    let b = std::thread::spawn(move || {
        b_ladder.judge_rows(&*b_backend, &ctx("m", "e"), "s", &b_excerpts)
    });
    let (a_out, b_out) = (a.join().unwrap(), b.join().unwrap());
    assert_eq!(
        backend.hits.load(Ordering::SeqCst),
        1,
        "identical concurrent questions elect one leader"
    );
    assert_eq!(
        a_out.verdicts[0].as_ref().unwrap().label,
        b_out.verdicts[0].as_ref().unwrap().label,
        "leader and waiter share the decision"
    );
    let mut rungs = vec![a_out.rungs[0], b_out.rungs[0]];
    rungs.sort_by_key(|r| *r as u8);
    assert!(
        rungs.contains(&Rung::Judged) && rungs.contains(&Rung::Cache),
        "leader judges, waiter hits: {rungs:?}"
    );
}

#[test]
fn concurrent_identical_two_miss_batches_produce_one_bulk_call() {
    use std::sync::Arc;
    let ladder = Arc::new(Ladder::new().unwrap());
    // Slow backend so the two callers overlap in flight.
    struct Slow {
        hits: AtomicUsize,
    }
    impl DecideBackend for Slow {
        fn judge(
            &self,
            _state: &str,
            excerpts: &[String],
        ) -> Result<JudgeOutput, DecisionFault> {
            self.hits.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(200));
            assert_eq!(excerpts.len(), 2, "one bulk call carries the whole miss batch");
            Ok(JudgeOutput {
                verdicts: excerpts
                    .iter()
                    .map(|_| verdict("relevant", 0.9))
                    .collect(),
                audit: audit(),
            })
        }
        fn backend_name(&self) -> &'static str {
            "slow"
        }
    }
    let backend = Arc::new(Slow {
        hits: AtomicUsize::new(0),
    });
    let excerpts = vec!["fn f() {}".to_string(), "fn g() {}".to_string()];
    let a_excerpts = excerpts.clone();
    let b_excerpts = excerpts.clone();
    let (a_ladder, b_ladder) = (Arc::clone(&ladder), Arc::clone(&ladder));
    let (a_backend, b_backend) = (Arc::clone(&backend), Arc::clone(&backend));
    let a = std::thread::spawn(move || {
        a_ladder.judge_rows(&*a_backend, &ctx("m", "e"), "s", &a_excerpts)
    });
    let b = std::thread::spawn(move || {
        b_ladder.judge_rows(&*b_backend, &ctx("m", "e"), "s", &b_excerpts)
    });
    let (a_out, b_out) = (a.join().unwrap(), b.join().unwrap());
    assert_eq!(
        backend.hits.load(Ordering::SeqCst),
        1,
        "identical concurrent miss batches elect one bulk call"
    );
    for out in [&a_out, &b_out] {
        assert!(!out.degraded);
        assert!(out.verdicts.iter().all(|v| v.as_ref().unwrap().label == "relevant"));
    }
    // One caller judges, the waiter shares without dialing.
    let mut rungs = vec![a_out.rungs[0], b_out.rungs[0], a_out.rungs[1], b_out.rungs[1]];
    rungs.sort_by_key(|r| *r as u8);
    assert_eq!(rungs, vec![Rung::Cache, Rung::Cache, Rung::Judged, Rung::Judged]);
}

#[test]
fn distinct_ordered_batches_do_not_share_verdicts() {
    let _g = lock();
    let ladder = Ladder::new().unwrap();
    let backend = Scripted::ok(vec![("relevant", 0.9), ("irrelevant", 0.9)]);
    let first = vec!["fn f() {}".to_string(), "fn g() {}".to_string()];
    let out = ladder.judge_rows(&backend, &ctx("m", "e"), "s", &first);
    assert_eq!(out.rungs, vec![Rung::Judged, Rung::Judged]);
    // Same members in a different order: per-row verdicts stay aligned
    // to their own rows (g then f), never borrowed as an ordered unit.
    // The rows hit individually since each was measured above.
    let backend = Scripted::ok(vec![("relevant", 0.9), ("irrelevant", 0.9)]);
    let second = vec!["fn g() {}".to_string(), "fn f() {}".to_string()];
    let before = backend.sends();
    let out = ladder.judge_rows(&backend, &ctx("m", "e"), "s", &second);
    assert_eq!(out.rungs, vec![Rung::Cache, Rung::Cache]);
    assert_eq!(out.verdicts[0].as_ref().unwrap().label, "irrelevant");
    assert_eq!(out.verdicts[1].as_ref().unwrap().label, "relevant");
    assert_eq!(backend.sends(), before, "row hits redial nothing");
    // A changed state axis misses as well.
    let backend = Scripted::ok(vec![("relevant", 0.9), ("irrelevant", 0.9)]);
    let out = ladder.judge_rows(&backend, &ctx("m", "e"), "other", &first);
    assert_eq!(out.rungs, vec![Rung::Judged, Rung::Judged]);
}

#[test]
fn malformed_slots_do_not_count_as_judged() {
    let _g = lock();
    // Short reply: the tail keeps the fallback rung and degrades.
    struct Short;
    impl DecideBackend for Short {
        fn judge(
            &self,
            _state: &str,
            excerpts: &[String],
        ) -> Result<JudgeOutput, DecisionFault> {
            assert_eq!(excerpts.len(), 2);
            Ok(JudgeOutput {
                verdicts: vec![verdict("relevant", 0.9)],
                audit: audit(),
            })
        }
        fn backend_name(&self) -> &'static str {
            "short"
        }
    }
    let ladder = Ladder::new().unwrap();
    let out = ladder.judge_rows(
        &Short,
        &ctx("m", "e"),
        "s",
        &["fn f() {}".to_string(), "fn g() {}".to_string()],
    );
    assert_eq!(out.rungs, vec![Rung::Judged, Rung::Fallback]);
    assert!(out.degraded);
    assert!(out.verdicts[1].is_none());
    // Extra reply rows are dropped, never served.
    struct Extra;
    impl DecideBackend for Extra {
        fn judge(
            &self,
            _state: &str,
            excerpts: &[String],
        ) -> Result<JudgeOutput, DecisionFault> {
            assert_eq!(excerpts.len(), 2);
            Ok(JudgeOutput {
                verdicts: vec![
                    verdict("relevant", 0.9),
                    verdict("irrelevant", 0.9),
                    verdict("relevant", 0.9),
                ],
                audit: audit(),
            })
        }
        fn backend_name(&self) -> &'static str {
            "extra"
        }
    }
    let ladder = Ladder::new().unwrap();
    let out = ladder.judge_rows(
        &Extra,
        &ctx("m", "e"),
        "s",
        &["fn f() {}".to_string(), "fn g() {}".to_string()],
    );
    assert_eq!(out.verdicts.len(), 2);
    assert_eq!(out.rungs, vec![Rung::Judged, Rung::Judged]);
    // Non-finite mass is not a measured verdict: the slot falls back.
    struct NonFinite;
    impl DecideBackend for NonFinite {
        fn judge(
            &self,
            _state: &str,
            excerpts: &[String],
        ) -> Result<JudgeOutput, DecisionFault> {
            assert_eq!(excerpts.len(), 1);
            Ok(JudgeOutput {
                verdicts: vec![ScoreVerdict {
                    label: "relevant".to_string(),
                    confidence: f32::NAN,
                    distribution: vec![("relevant".to_string(), f32::NAN)],
                }],
                audit: audit(),
            })
        }
        fn backend_name(&self) -> &'static str {
            "nonfinite"
        }
    }
    let ladder = Ladder::new().unwrap();
    let out = ladder.judge_rows(&NonFinite, &ctx("m", "e"), "s", &["fn f() {}".to_string()]);
    assert_eq!(out.rungs, vec![Rung::Fallback]);
    assert!(out.degraded);
    assert!(out.verdicts[0].is_none());
    assert_eq!(ladder.cache_len(), 0, "unvalidated slots never store");
}

#[test]
fn fresh_facade_generation_cannot_reuse_verdicts() {
    let _g = lock();
    let backend = Scripted::ok(vec![("relevant", 0.9)]);
    let excerpts = vec!["fn f() {}".to_string()];
    let first_facade = Ladder::new().unwrap();
    let out = first_facade.judge_rows(&backend, &ctx("m", "e"), "s", &excerpts);
    assert_eq!(out.rungs, vec![Rung::Judged]);
    // A fresh generation holds no shared verdict state.
    let second_facade = Ladder::new().unwrap();
    let backend = Scripted::ok(vec![("relevant", 0.9)]);
    let out = second_facade.judge_rows(&backend, &ctx("m", "e"), "s", &excerpts);
    assert_eq!(out.rungs, vec![Rung::Judged], "fresh scope redials");
}

#[test]
fn concurrent_identical_faults_share_one_trial_without_storing() {
    use std::sync::Arc;
    let ladder = Arc::new(Ladder::new().unwrap());
    struct Down {
        hits: AtomicUsize,
    }
    impl DecideBackend for Down {
        fn judge(
            &self,
            _state: &str,
            excerpts: &[String],
        ) -> Result<JudgeOutput, DecisionFault> {
            self.hits.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(200));
            assert_eq!(excerpts.len(), 2);
            Err(DecisionFault::Unavailable("down".to_string()))
        }
        fn backend_name(&self) -> &'static str {
            "down"
        }
    }
    let backend = Arc::new(Down {
        hits: AtomicUsize::new(0),
    });
    let excerpts = vec!["fn f() {}".to_string(), "fn g() {}".to_string()];
    let a_excerpts = excerpts.clone();
    let b_excerpts = excerpts.clone();
    let (a_ladder, b_ladder) = (Arc::clone(&ladder), Arc::clone(&ladder));
    let (a_backend, b_backend) = (Arc::clone(&backend), Arc::clone(&backend));
    let a = std::thread::spawn(move || {
        a_ladder.judge_rows(&*a_backend, &ctx("m", "e"), "s", &a_excerpts)
    });
    let b = std::thread::spawn(move || {
        b_ladder.judge_rows(&*b_backend, &ctx("m", "e"), "s", &b_excerpts)
    });
    let (a_out, b_out) = (a.join().unwrap(), b.join().unwrap());
    assert_eq!(
        backend.hits.load(Ordering::SeqCst),
        1,
        "one trial per dispatched logical batch"
    );
    for out in [&a_out, &b_out] {
        assert_eq!(out.rungs, vec![Rung::Fallback, Rung::Fallback]);
        assert!(out.degraded);
    }
    assert_eq!(ladder.cache_len(), 0, "faults never store");
}
