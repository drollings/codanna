// Shared parity harness: single fixture snapshot both paths share.
//!
//! Test/harness code only. Never serving. No live index, embeddings, or
//! network dials except loopback stubs owned by the test.

#![allow(dead_code)]

use codanna::explain::docs::DocSection;
use codanna::explain::evidence::EvidenceItem;
use codanna::query::Freshness;
use fluent_grounding::grounded::{DocRecord, EvidenceRecord};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Canonical harness question shared by native and generic paths.
#[must_use]
pub fn fixture_query() -> String {
    "what is foo".to_string()
}

/// Declared subject terms for the canonical question.
#[must_use]
pub fn fixture_terms() -> Vec<String> {
    vec!["foo".to_string()]
}

/// Build one deterministic evidence row.
#[must_use]
pub fn make_item(
    file: &str,
    symbol: &str,
    symbol_id: u32,
    start_line: u32,
    kind: &str,
    signature: &str,
    doc: &str,
    freshness: Freshness,
    fused_standing: u16,
    judge: Option<(&str, f32, &str)>,
    implements_arrival: bool,
) -> EvidenceItem {
    EvidenceItem {
        file: file.to_string(),
        symbol: symbol.to_string(),
        symbol_id,
        start_line,
        kind: kind.to_string(),
        signature: signature.to_string(),
        doc: doc.to_string(),
        is_test: None,
        visibility: None,
        language_id: None,
        callers: Vec::new(),
        callees: Vec::new(),
        gaps: Vec::new(),
        freshness,
        judge: judge.map(
            |(label, confidence, rung)| codanna::explain::evidence::JudgeMark {
                label: label.to_string(),
                confidence,
                rung: rung.to_string(),
            },
        ),
        domain: None,
        excerpt: format!("{signature}\n{doc}"),
        recall_rungs: Vec::new(),
        implements_arrival,
        fused_standing,
        snippet: None,
        usage: Vec::new(),
    }
}

/// Single snapshot both paths share: recall pool + docs.
///
/// Ordering intent: `foo` grounds two terms (`foo alpha`), `bar` grounds one
/// (`alpha`), `bare` grounds none and carries no content. Task-value order is
/// `foo > bar > bare` natively and generically; standing order agrees
/// (`100 > 50 > 0`) so the harness asserts one deterministic order.
#[must_use]
pub fn fixture_items() -> Vec<EvidenceItem> {
    vec![
        make_item(
            "src/lib.rs",
            "foo",
            1,
            10,
            "Function",
            "fn foo(alpha: u32)",
            "does foo alpha",
            Freshness::Fresh,
            100,
            None,
            false,
        ),
        make_item(
            "src/lib.rs",
            "bar",
            2,
            20,
            "Function",
            "fn bar(alpha: u32)",
            "does bar alpha",
            Freshness::Stale,
            50,
            None,
            false,
        ),
        make_item(
            "src/lib.rs",
            "bare",
            3,
            30,
            "Function",
            "",
            "",
            Freshness::Unverified,
            0,
            None,
            false,
        ),
    ]
}

/// Fixture docs: one qualified answer, one unqualified candidate.
#[must_use]
pub fn fixture_docs() -> Vec<DocSection> {
    vec![
        DocSection {
            heading_path: Vec::new(),
            file: "README.md".to_string(),
            heading: "Foo".to_string(),
            start_line: 1,
            end_line: 4,
            total_lines: 4,
            text: "# Foo\nfoo alpha beta".to_string(),
            truncated: false,
            coverage: 2,
            heading_hit: true,
            heading_focus: 1.0,
            store_verified: false,
            branch: None,
        },
        DocSection {
            heading_path: Vec::new(),
            file: "NOTES.md".to_string(),
            heading: "Misc".to_string(),
            start_line: 1,
            end_line: 2,
            total_lines: 2,
            text: "# Misc\nunrelated prose".to_string(),
            truncated: false,
            coverage: 0,
            heading_hit: false,
            heading_focus: 0.0,
            store_verified: false,
            branch: None,
        },
    ]
}

/// Qualified doc only (docs-only path).
#[must_use]
pub fn qualified_doc() -> DocSection {
    DocSection {
        heading_path: Vec::new(),
        file: "README.md".to_string(),
        heading: "Foo".to_string(),
        start_line: 1,
        end_line: 3,
        total_lines: 3,
        text: "# Foo\nfoo alpha".to_string(),
        truncated: false,
        coverage: 1,
        heading_hit: true,
        heading_focus: 1.0,
        store_verified: true,
        branch: None,
    }
}

/// Map fixture rows/docs to generic records.
#[must_use]
pub fn fixture_records() -> Vec<fluent_grounding::grounded::EvidenceRecord> {
    fixture_items()
        .iter()
        .map(codanna::explain::adapter::source::to_generic_record)
        .collect()
}

#[must_use]
pub fn fixture_doc_records() -> Vec<fluent_grounding::grounded::DocRecord> {
    fixture_docs()
        .iter()
        .map(codanna::explain::adapter::source::to_generic_doc)
        .collect()
}

/// Counting fixture source + its call counter.
#[must_use]
pub fn counting_source(
    name: &str,
    records: Vec<fluent_grounding::grounded::EvidenceRecord>,
    docs: Vec<fluent_grounding::grounded::DocRecord>,
) -> (Arc<FixtureSource>, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let source = Arc::new(FixtureSource::new(name, records, docs, Arc::clone(&calls)));
    (source, calls)
}

#[must_use]
pub fn load_calls(calls: &Arc<AtomicUsize>) -> usize {
    calls.load(Ordering::SeqCst)
}

/// Faulting source for source-fault parity: always errors.
pub struct FaultingSource {
    name: String,
    calls: Arc<AtomicUsize>,
}

impl FaultingSource {
    #[must_use]
    pub fn new(name: impl Into<String>, calls: Arc<AtomicUsize>) -> Self {
        Self {
            name: name.into(),
            calls,
        }
    }
}

impl fluent_grounding::grounded::EvidenceSource for FaultingSource {
    fn name(&self) -> &str {
        &self.name
    }

    fn lookup(
        &self,
        _request: fluent_grounding::grounded::LookupRequest,
    ) -> fluent_grounding::grounded::SourceFuture<'_> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            Err(fluent_grounding::grounded::SourceError::Unavailable(
                "fixture fault".to_string(),
            ))
        })
    }
}

/// Thin-pool trigger mirroring native `is_thin` for fixtures: empty pool,
/// bare top row, or fixture-path top row. Healthy pools never rescue.
#[derive(Debug, Clone, Copy, Default)]
pub struct ThinTrigger;

impl fluent_grounding::grounded::RescueTrigger for ThinTrigger {
    fn should_rescue(
        &self,
        answer: &fluent_grounding::grounded::GroundedAnswer,
        _plan: &fluent_grounding::grounded::Plan,
    ) -> bool {
        if fluent_grounding::grounded::is_pool_healthy(&answer.records, &answer.docs) {
            // Healthy pools rescue only when the top row is bare (no
            // signature/doc) — the native thin signal for unjudged pools.
            if let Some(top) = answer.records.first() {
                let sig_empty = top
                    .payload
                    .get("signature")
                    .and_then(|v| v.as_str())
                    .is_none_or(|s| s.trim().is_empty());
                let doc_empty = top
                    .payload
                    .get("doc")
                    .and_then(|v| v.as_str())
                    .is_none_or(|s| s.trim().is_empty());
                return sig_empty && doc_empty;
            }
            return false;
        }
        true
    }
}

/// Map one grounded term to a registered rescue lookup.
///
/// Skips empty terms; the engine dedupes first-pass identities and caps new
/// work at `max_new`. First-pass priority is preserved by merge order.
pub struct TermMapper {
    pub lookup: String,
}

impl TermMapper {
    #[must_use]
    pub fn new(lookup: impl Into<String>) -> Self {
        Self {
            lookup: lookup.into(),
        }
    }
}

impl fluent_grounding::grounded::RescueMapper for TermMapper {
    fn lookup_for_term(&self, term: &str) -> Option<fluent_grounding::grounded::PlannedLookup> {
        if term.trim().is_empty() {
            return None;
        }
        Some(fluent_grounding::grounded::PlannedLookup::new(
            self.lookup.clone(),
        ))
    }
}

/// Loopback OpenAI-compatible chat stub: fixed reply, counts dials,
/// records request bodies.
pub struct ChatStub {
    pub url: String,
    pub hits: Arc<std::sync::Mutex<usize>>,
    pub bodies: Arc<std::sync::Mutex<Vec<String>>>,
}

impl ChatStub {
    #[must_use]
    pub fn canned(reply: &'static str) -> Self {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind stub");
        let addr = listener.local_addr().expect("stub addr");
        let hits: Arc<std::sync::Mutex<usize>> = Arc::new(std::sync::Mutex::new(0));
        let bodies: Arc<std::sync::Mutex<Vec<String>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = Arc::clone(&hits);
        let seen_bodies = Arc::clone(&bodies);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = match stream {
                    Ok(stream) => stream,
                    Err(_) => continue,
                };
                *seen.lock().unwrap() += 1;
                let mut buf = vec![0u8; 65536];
                let mut raw = Vec::new();
                let mut content_len = 0usize;
                let mut header_end = None;
                while header_end.is_none() {
                    match stream.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            raw.extend_from_slice(&buf[..n]);
                            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                                header_end = Some(pos + 4);
                                let head = String::from_utf8_lossy(&raw[..pos + 4]).to_string();
                                for line in head.lines() {
                                    if let Some(rest) =
                                        line.to_lowercase().strip_prefix("content-length:")
                                    {
                                        content_len = rest.trim().parse().unwrap_or(0);
                                    }
                                }
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                if let Some(header_len) = header_end {
                    while raw.len() < header_len + content_len {
                        match stream.read(&mut buf) {
                            Ok(0) => break,
                            Ok(n) => raw.extend_from_slice(&buf[..n]),
                            Err(_) => break,
                        }
                    }
                    seen_bodies
                        .lock()
                        .expect("lock")
                        .push(String::from_utf8_lossy(&raw[header_len..]).to_string());
                }
                let payload =
                    serde_json::json!({"choices": [{"message": {"role": "assistant", "content": reply}}]})
                        .to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        Self {
            url: format!("http://{addr}"),
            hits,
            bodies,
        }
    }

    #[must_use]
    pub fn dials(&self) -> usize {
        *self.hits.lock().unwrap()
    }

    /// Raw request bodies in arrival order.
    #[must_use]
    pub fn received(&self) -> Vec<String> {
        self.bodies.lock().expect("lock").clone()
    }
}

/// Build a scripted relevance decision with the serving point identity.
#[must_use]
pub fn relevance_decision(
    label: &str,
    confidence: f64,
    degraded: bool,
) -> fluent_decision::decision::Decision {
    use fluent_decision::decision::Decision;
    let mut decision = Decision::from_distribution(
        label,
        vec![
            (label.to_string(), confidence),
            ("other".to_string(), 1.0 - confidence.min(0.99)),
        ],
        "codanna-test-model".to_string(),
        1,
        0,
        false,
    )
    .expect("decision builds");
    decision.question_id = "recall.relevance".to_string();
    decision.degraded = degraded;
    decision
}

/// Passing registry/gate for enforce parity (recall.relevance v1).
#[must_use]
pub fn passing_gate() -> fluent_decision::decision::CalibratedGate {
    use fluent_decision::decision::{
        CalibrationRegistry, CorpusProvenance, GateReport, RegistryEntry, ThresholdSet,
    };
    let model = "codanna-test-model".to_string();
    let fingerprint = fluent_llm::chat_transport::model_fingerprint(&model);
    let mut registry = CalibrationRegistry::empty();
    registry.upsert(RegistryEntry {
        point: "recall.relevance".to_string(),
        model_fingerprint: fingerprint.clone(),
        question_version: 1,
        thresholds: ThresholdSet {
            act: 0.75,
            review: 0.45,
        },
        gate: GateReport {
            threshold: 0.75,
            precision: 0.95,
            recall: 1.0,
            fpr: 0.02,
            support: 10,
            control_fires: 0,
            passed: true,
            date: "harness-v1".to_string(),
        },
        provenance: CorpusProvenance {
            source: "harness".to_string(),
            labeller: "harness".to_string(),
            date: "harness-v1".to_string(),
            dataset: String::new(),
        },
        dataset: String::new(),
    });
    fluent_decision::decision::CalibratedGate::new(
        "recall.relevance".to_string(),
        fingerprint,
        1,
        registry,
    )
}

/// Fixed-plan fixture planner (test support only, never production).
///
/// Wraps one native `ExplainPlan` and maps it onto the bounded generic
/// `Plan`. Production code uses the pure `CodannaPlanner` above; this
/// helper exists so deterministic harness fixtures keep one explicit plan.
pub struct FixedPlanPlanner {
    plan: codanna::explain::plan::ExplainPlan,
}

impl FixedPlanPlanner {
    /// Wrap a fixed explain plan for deterministic harness runs.
    #[must_use]
    pub fn new(plan: codanna::explain::plan::ExplainPlan) -> Self {
        Self { plan }
    }
}

impl fluent_grounding::grounded::Planner for FixedPlanPlanner {
    fn plan(
        &self,
        _query: &fluent_grounding::grounded::Query,
    ) -> Result<fluent_grounding::grounded::Plan, fluent_grounding::grounded::PlanError> {
        Ok(codanna::explain::adapter::planner::to_generic_plan(
            &self.plan,
        ))
    }
}

/// Build a fixed native plan for one question (harness oracle).
#[must_use]
pub fn fixed_plan(question_words: &[String]) -> codanna::explain::plan::ExplainPlan {
    codanna::explain::plan::plan(question_words).expect("fixture plan builds")
}

/// Relevance question spec shared by shadow and enforce paths (harness).
///
/// Reuses the pinned serving point (`recall.relevance` v1) so prompt
/// identity, ballot, thresholds, and cache keys twin serving bytes.
/// Production judgment wiring calls the decision point directly
/// with live settings; this fixed-settings helper is test-only.
#[must_use]
pub fn relevance_spec() -> fluent_decision::decision::QuestionSpec {
    codanna::decision::DecisionPoint::RecallRelevance.spec(&codanna::config::Settings::default())
}

/// Scripted backend for harness parity (zero dials).
#[must_use]
pub fn scripted_stub() -> std::sync::Arc<fluent_decision::decision::ScriptedDecideBackend> {
    std::sync::Arc::new(fluent_decision::decision::ScriptedDecideBackend::new(
        vec![],
    ))
}

/// Build a harness judgment stage (shadow, zero dials when backend absent).
#[must_use]
pub fn harness_judgment_stage(
    backend: Option<std::sync::Arc<dyn fluent_decision::decision::DecideBackend>>,
) -> fluent_grounding::grounded::LlmJudgmentStage {
    harness_judgment_stage_with_mode(
        backend,
        None,
        fluent_grounding::grounded::JudgmentMode::Shadow,
    )
}

/// Build a harness judgment stage in any mode with an optional calibrated
/// gate. Shadow records marks only; advisory reorders keep-all; enforce
/// drops only through a passing `CalibratedGate`. Reuses the shared
/// decision stack; no second registry or threshold.
#[must_use]
pub fn harness_judgment_stage_with_mode(
    backend: Option<std::sync::Arc<dyn fluent_decision::decision::DecideBackend>>,
    gate: Option<fluent_decision::decision::CalibratedGate>,
    mode: fluent_grounding::grounded::JudgmentMode,
) -> fluent_grounding::grounded::LlmJudgmentStage {
    let transport = fluent_decision::decision::DecisionTransport::local_only();
    let cache =
        fluent_decision::decision::DecisionCache::try_new(16).expect("harness cache builds");
    let breaker =
        fluent_decision::decision::DecisionBreaker::new(5, 60_000).expect("breaker builds");
    let model = "codanna-test-model".to_string();
    let fingerprint = fluent_llm::chat_transport::model_fingerprint(&model);
    fluent_grounding::grounded::LlmJudgmentStage::new(
        relevance_spec(),
        transport,
        cache,
        breaker,
        backend,
        gate,
        mode,
        "http://127.0.0.1:9",
        model,
        fingerprint,
    )
    .expect("harness stage builds")
}

/// Scripted native judge backend (test support only, zero network).
///
/// Records `(state, excerpts)` per call and serves canned verdicts in
/// order, repeating the last when the queue drains; errors loudly on an
/// empty queue so tests never invent verdicts silently.
pub struct CannedJudgeBackend {
    verdicts: std::sync::Mutex<Vec<codanna::decision::client::ScoreVerdict>>,
    calls: std::sync::Mutex<Vec<(String, Vec<String>)>>,
}

impl CannedJudgeBackend {
    /// Build over canned verdicts (at least one; the last repeats).
    #[must_use]
    pub fn new(verdicts: Vec<codanna::decision::client::ScoreVerdict>) -> Self {
        assert!(!verdicts.is_empty(), "canned backend needs verdicts");
        Self {
            verdicts: std::sync::Mutex::new(verdicts),
            calls: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// Recorded `(state, excerpts)` per call, in order.
    #[must_use]
    pub fn calls(&self) -> Vec<(String, Vec<String>)> {
        self.calls.lock().expect("lock").clone()
    }

    /// Number of judge calls served.
    #[must_use]
    pub fn dials(&self) -> usize {
        self.calls.lock().expect("lock").len()
    }
}

impl codanna::decision::client::DecideBackend for CannedJudgeBackend {
    fn judge(
        &self,
        state: &str,
        excerpts: &[String],
    ) -> Result<codanna::decision::client::JudgeOutput, codanna::decision::client::DecisionFault>
    {
        self.calls
            .lock()
            .expect("lock")
            .push((state.to_string(), excerpts.to_vec()));
        let mut verdicts = self.verdicts.lock().expect("lock");
        let verdict = if verdicts.len() > 1 {
            verdicts.remove(0)
        } else {
            verdicts[0].clone()
        };
        Ok(codanna::decision::client::JudgeOutput {
            verdicts: vec![verdict; excerpts.len().max(1)],
            audit: codanna::decision::client::AuditRecord {
                call_id: 1,
                model: "canned-test".to_string(),
                host: "loopback".to_string(),
                request_bytes: 0,
                response_bytes: 0,
                point: "recall.relevance".to_string(),
                spec_version: 1,
                model_fingerprint: String::new(),
            },
        })
    }

    fn backend_name(&self) -> &'static str {
        "canned-test"
    }
}

/// Loopback systemone decision stub: serves canned choice/score answers.
///
/// Parses each POST body and answers every question key by its declared
/// type, so judgment and choice wire shapes are exercised end to end
/// without a network. Counts dials and records bodies for assertions.
pub struct DecisionStub {
    /// Base URL to point `[models.decision]` at.
    pub url: String,
    /// Completed POST count.
    pub hits: Arc<std::sync::Mutex<usize>>,
    /// Raw request bodies in arrival order.
    pub bodies: Arc<std::sync::Mutex<Vec<String>>>,
}

impl DecisionStub {
    /// Build a stub answering `choice_winner` for choice questions and
    /// `score_label` (`relevant`/`partial`/`irrelevant`) for score ones.
    #[must_use]
    pub fn canned(choice_winner: &str, score_label: &str) -> Self {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind stub");
        let addr = listener.local_addr().expect("stub addr");
        let hits: Arc<std::sync::Mutex<usize>> = Arc::new(std::sync::Mutex::new(0));
        let bodies: Arc<std::sync::Mutex<Vec<String>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen_hits = Arc::clone(&hits);
        let seen_bodies = Arc::clone(&bodies);
        let winner = choice_winner.to_string();
        let label = score_label.to_string();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = match stream {
                    Ok(stream) => stream,
                    Err(_) => continue,
                };
                let mut buf = vec![0u8; 65536];
                let mut raw = Vec::new();
                let mut content_len = 0usize;
                let mut header_end = None;
                while header_end.is_none() {
                    match stream.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            raw.extend_from_slice(&buf[..n]);
                            if let Some(pos) = find_header_end(&raw) {
                                header_end = Some(pos);
                                let head = String::from_utf8_lossy(&raw[..pos]).to_string();
                                for line in head.lines() {
                                    let lower = line.to_lowercase();
                                    if let Some(rest) = lower.strip_prefix("content-length:") {
                                        content_len = rest.trim().parse().unwrap_or(0);
                                    }
                                }
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                let Some(header_len) = header_end else {
                    continue;
                };
                while raw.len() < header_len + content_len {
                    match stream.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => raw.extend_from_slice(&buf[..n]),
                        Err(_) => break,
                    }
                }
                let body_bytes = raw[header_len..].to_vec();
                let body = String::from_utf8_lossy(&body_bytes).to_string();
                *seen_hits.lock().expect("lock") += 1;
                seen_bodies.lock().expect("lock").push(body.clone());
                let reply = decision_stub_reply(&body, &winner, &label);
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{reply}",
                    reply.len()
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        Self {
            url: format!("http://{addr}"),
            hits,
            bodies,
        }
    }

    /// Completed POST count.
    #[must_use]
    pub fn dials(&self) -> usize {
        *self.hits.lock().expect("lock")
    }

    /// Raw request bodies in arrival order.
    #[must_use]
    pub fn received(&self) -> Vec<String> {
        self.bodies.lock().expect("lock").clone()
    }
}

fn find_header_end(raw: &[u8]) -> Option<usize> {
    raw.windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|pos| pos + 4)
}

fn decision_stub_reply(body: &str, winner: &str, label: &str) -> String {
    let parsed: serde_json::Value = serde_json::from_str(body).unwrap_or(serde_json::Value::Null);
    let mut answers = serde_json::Map::new();
    if let Some(questions) = parsed.get("questions").and_then(|q| q.as_object()) {
        for (key, question) in questions {
            let qtype = question.get("type").and_then(|t| t.as_str()).unwrap_or("");
            if qtype == "choice" {
                answers.insert(
                    key.clone(),
                    serde_json::json!({
                        "type": "choice",
                        "choice": winner,
                        "probabilities": { winner: 0.9 },
                    }),
                );
            } else {
                let (num, alt, name) = match label {
                    "partial" => ("1", "0", "partial"),
                    "irrelevant" => ("0", "1", "irrelevant"),
                    _ => ("2", "1", "relevant"),
                };
                answers.insert(
                    key.clone(),
                    serde_json::json!({
                        "type": "score",
                        "probabilities": { num: 0.9, alt: 0.1 },
                        "legend": { num: {"label": name}, alt: {"label": "alternate"} },
                    }),
                );
            }
        }
    }
    serde_json::json!({ "answers": answers }).to_string()
}

/// Harness governed chat stage (test support only, zero dials when idle).
///
/// Builds an `LlmChatStage` over an explicit transport with harness prompt
/// templates and serving budgets. Production serving uses the native-wording
/// governed stage; tests use this helper for template-agnostic parity.
pub fn codanna_chat_stage(
    transport: fluent_llm::chat_transport::ChatTransport,
) -> Result<fluent_grounding::grounded::LlmChatStage, String> {
    fluent_grounding::grounded::LlmChatStage::new(
        transport,
        "Interpret the context.".to_string(),
        "Reorder the rows by relevance, reply with positions only.".to_string(),
        "Synthesize a cited answer from the served evidence.".to_string(),
        2_500,
        1_200,
    )
}

/// Fixture source with call counting (test support only).
///
/// Fixture source with call counting (test support only).
///
/// Returns pre-mapped fixture records/docs; counts lookups so the harness
/// asserts zero extra lookups/dials beyond the planned lookups. Read-only.
pub struct FixtureSource {
    name: String,
    records: Vec<EvidenceRecord>,
    docs: Vec<DocRecord>,
    gaps: Vec<fluent_grounding::grounded::Gap>,
    calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl FixtureSource {
    /// Build one fixture source from mapped records/docs.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        records: Vec<EvidenceRecord>,
        docs: Vec<DocRecord>,
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ) -> Self {
        Self {
            name: name.into(),
            records,
            docs,
            gaps: Vec::new(),
            calls,
        }
    }

    /// Attach snapshot answer-level gaps (recall-leg diagnostics, caps).
    /// Cloned into every lookup batch; engine sanitizes and preserves them.
    #[must_use]
    pub fn with_gaps(mut self, gaps: Vec<fluent_grounding::grounded::Gap>) -> Self {
        self.gaps = gaps;
        self
    }

    /// Call count for cost-twin assertions.
    #[must_use]
    pub fn calls(&self) -> std::sync::Arc<std::sync::atomic::AtomicUsize> {
        std::sync::Arc::clone(&self.calls)
    }
}

impl fluent_grounding::grounded::EvidenceSource for FixtureSource {
    fn name(&self) -> &str {
        &self.name
    }

    fn lookup(
        &self,
        _request: fluent_grounding::grounded::LookupRequest,
    ) -> fluent_grounding::grounded::SourceFuture<'_> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let batch = fluent_grounding::grounded::SourceBatch {
            records: self.records.clone(),
            docs: self.docs.clone(),
            gaps: self.gaps.clone(),
        };
        Box::pin(async move { Ok(batch) })
    }
}

/// Report one cost twin line: source calls, model dials, chars/bytes, latency.
pub fn report_cost(
    label: &str,
    source_calls: usize,
    model_dials: usize,
    chars: usize,
    bytes: usize,
    latency_ms: u128,
) -> String {
    format!(
        "{label}: sources={source_calls} dials={model_dials} chars={chars} bytes={bytes} latency_ms={latency_ms}"
    )
}

/// Live snapshot workspace (harness-only, hermetic).
///
/// Builds a temp workspace with a small Rust corpus plus one doc section,
/// indexes it with a real `IndexFacade` (lexical only, no embeddings, no
/// network), and returns the guard plus settings/facade. Callers snapshot
/// via native `collect` once, then run both paths against the same snapshot.
/// The temp dir lives as long as the returned guard; drop it only at test end.
pub struct LiveWorkspace {
    /// Guard: temp dir lives as long as this is alive.
    pub _dir: tempfile::TempDir,
    pub settings: std::sync::Arc<codanna::config::Settings>,
    pub facade: codanna::indexing::IndexFacade,
}

#[must_use]
pub fn live_workspace() -> LiveWorkspace {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::copy("tests/fixtures/simple.rs", dir.path().join("simple.rs"))
        .expect("copy simple.rs fixture");
    std::fs::write(
        dir.path().join("mechanism.rs"),
        "fn orchestrator() {\n    worker_step();\n}\nfn worker_step() {}\n",
    )
    .expect("write mechanism.rs");
    std::fs::write(dir.path().join("README.md"), "# Foo\nfoo alpha beta\n")
        .expect("write README.md");
    let settings = codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let settings = std::sync::Arc::new(settings);
    let mut facade = codanna::indexing::IndexFacade::new(std::sync::Arc::clone(&settings))
        .expect("facade builds");
    facade
        .index_file(dir.path().join("simple.rs").to_str().expect("utf8"))
        .expect("index simple.rs");
    facade
        .index_file(dir.path().join("mechanism.rs").to_str().expect("utf8"))
        .expect("index mechanism.rs");
    LiveWorkspace {
        _dir: dir,
        settings,
        facade,
    }
}

/// Full end-to-end generic `explain` over a fixture snapshot (harness-only).
///
/// Composes plan terms + one `FixtureSource` per planned lookup +
/// `CodannaProjection` / `CodannaRank` /
/// `CodannaGroundingPolicy` / `CodannaDocsAdmission` + default
/// `GroundedConfig`, with no judgment/chat stages (deterministic,
/// zero dials). Reuses shared kernels only; no second packer/digest/
/// audit/transport/registry. Returns the answer plus measured cost.
pub async fn run_generic_end_to_end(
    question: &str,
    route: &str,
    terms: Vec<String>,
    lookups: Vec<String>,
    records: Vec<fluent_grounding::grounded::EvidenceRecord>,
    docs: Vec<fluent_grounding::grounded::DocRecord>,
) -> (
    fluent_grounding::grounded::GroundedAnswer,
    usize,
    usize,
    u128,
) {
    use fluent_grounding::grounded::{GroundedConfig, GroundedEngine};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let calls = Arc::new(AtomicUsize::new(0));
    let mut builder = GroundedEngine::builder();
    for name in &lookups {
        let src = Arc::new(FixtureSource::new(
            name.clone(),
            records.clone(),
            docs.clone(),
            Arc::clone(&calls),
        ));
        builder = builder.source(
            name.clone(),
            src as Arc<dyn fluent_grounding::grounded::EvidenceSource>,
        );
    }
    let engine = builder
        .projection(
            Arc::new(codanna::explain::adapter::projection::CodannaProjection)
                as Arc<dyn fluent_grounding::grounded::RecordProjection>,
        )
        .rank_policy(Arc::new(codanna::explain::adapter::rank::CodannaRank)
            as Arc<dyn fluent_grounding::grounded::RankPolicy>)
        .grounding_policy(Arc::new(
            codanna::explain::adapter::grounding::CodannaGroundingPolicy::default(),
        )
            as Arc<dyn fluent_grounding::grounded::GroundingPolicy>)
        .docs_admission_policy(
            Arc::new(codanna::explain::adapter::docs::CodannaDocsAdmission::new(
                terms.clone(),
            )) as Arc<dyn fluent_grounding::grounded::DocsAdmissionPolicy>,
        )
        .config(GroundedConfig::default())
        .build()
        .expect("generic end-to-end engine builds");
    let plan = fluent_grounding::grounded::Plan::new(question.to_string(), route.to_string())
        .with_terms(terms)
        .with_lookups(
            lookups
                .iter()
                .map(|n| fluent_grounding::grounded::PlannedLookup::new(n.clone()))
                .collect::<Vec<_>>(),
        );
    let started = std::time::Instant::now();
    let answer = engine
        .answer_plan(plan)
        .await
        .expect("generic end-to-end answer");
    let latency_ms = started.elapsed().as_millis();
    let calls_n = calls.load(Ordering::SeqCst);
    let chars = answer.records.iter().map(|r| r.text.len()).sum::<usize>()
        + answer.docs.iter().map(|d| d.text.len()).sum::<usize>();
    (answer, calls_n, chars, latency_ms)
}

/// Fixed-seed generator for deterministic generated fixtures (plain Rust).
pub struct FixedSeedRng {
    state: u64,
}

impl FixedSeedRng {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self { state: seed.max(1) }
    }

    /// Next pseudo-random value in `..bound` (LCG; deterministic).
    pub fn below(&mut self, bound: u64) -> u64 {
        debug_assert!(bound > 0);
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.state >> 33) % bound
    }
}

/// Generated evidence rows from a fixed seed: same seed, same rows.
#[must_use]
pub fn generated_items(seed: u64, count: usize) -> Vec<EvidenceItem> {
    let mut rng = FixedSeedRng::new(seed);
    let freshness = [Freshness::Fresh, Freshness::Stale, Freshness::Unverified];
    (0..count)
        .map(|index| {
            let symbol = format!("generated_{index}");
            let pick = rng.below(3) as usize;
            make_item(
                &format!("src/generated_{}.rs", rng.below(4)),
                &symbol,
                (index + 1) as u32,
                (index + 1) as u32,
                "Function",
                &format!("pub fn {symbol}(value: u32) -> u32"),
                &format!("Generated row {index} handles value."),
                freshness[pick],
                ((count - index) * 10) as u16,
                None,
                false,
            )
        })
        .collect()
}

/// Generated documentation sections from a fixed seed.
#[must_use]
pub fn generated_docs(seed: u64, count: usize) -> Vec<DocSection> {
    let mut rng = FixedSeedRng::new(seed ^ 0x5eed);
    (0..count)
        .map(|_index| {
            let heading = format!("Topic {}", rng.below(16));
            DocSection {
                heading_path: Vec::new(),
                file: format!("docs/topic_{}.md", rng.below(4)),
                heading: heading.clone(),
                start_line: 1,
                end_line: 4,
                total_lines: 4,
                text: format!("# {heading}\nGenerated prose for {heading} with alpha detail."),
                truncated: false,
                coverage: 1,
                heading_hit: true,
                heading_focus: 1.0,
                store_verified: false,
                branch: None,
            }
        })
        .collect()
}

/// Build a deterministic render answer over given rows/docs/gaps.
#[must_use]
pub fn make_answer(
    intent: &str,
    body: &str,
    items: Vec<EvidenceItem>,
    docs: Vec<DocSection>,
    gaps: Vec<codanna::query::Gap>,
) -> codanna::explain::render::Answer {
    use codanna::explain::render::{Answer, DoctrineProvenance, Provenance, Substantiation};
    use codanna::explain::synthesize::ModelIdentity;
    let terms: Vec<String> = items.iter().map(|row| row.symbol.clone()).collect();
    let mut row_labels = std::collections::BTreeMap::new();
    if !items.is_empty() {
        row_labels.insert("unjudged".to_string(), items.len());
    }
    Answer {
        investigation: Default::default(),
        query: "generated question".to_string(),
        intent: intent.to_string(),
        confidence: 0.5,
        subject: terms.clone(),
        terms,
        domain: "general".to_string(),
        scope: "multi-symbol".to_string(),
        planned_searches: Vec::new(),
        body: body.to_string(),
        evidence: items,
        docs,
        gaps,
        provenance: Provenance {
            route: "ladder recall (lexical)".to_string(),
            body_source: "deterministic digest".to_string(),
            auth: "disabled".to_string(),
            judged: 0,
            rungs: Vec::new(),
            degraded: false,
            model: None,
            model_identity: ModelIdentity::from_settings(
                &codanna::config::Settings::default(),
                false,
            ),
            reranked: false,
            followup: Vec::new(),
            interpreted: false,
            doctrine: DoctrineProvenance {
                abstained: false,
                reasons: Vec::new(),
            },
            row_labels,
            substantiation: Substantiation::Grounded,
        },
    }
}

/// Ordered caveat lines extracted from Markdown (`> Caveat: ` prefix).
#[must_use]
pub fn markdown_caveat_lines(markdown: &str) -> Vec<String> {
    markdown
        .lines()
        .filter_map(|line| line.strip_prefix("> Caveat: "))
        .map(str::to_string)
        .collect()
}

/// Ordered caveat strings from a rendered JSON twin value.
#[must_use]
pub fn json_caveat_lines(json: &serde_json::Value) -> Vec<String> {
    json["caveats"]
        .as_array()
        .map(|values| {
            values
                .iter()
                .filter_map(|value| value.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

/// Deduped served citation sequence (`file :: symbol`) in served order.
#[must_use]
pub fn served_citations(items: &[EvidenceItem]) -> Vec<String> {
    let mut seen = Vec::new();
    for item in items {
        let citation = format!("{} :: {}", item.file, item.symbol);
        if !seen.contains(&citation) {
            seen.push(citation);
        }
    }
    seen
}

/// Citation identities (`file :: symbol`) in Markdown row bullets, in order.
#[must_use]
pub fn markdown_row_citations(markdown: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in markdown.lines() {
        let trimmed = line.trim_start_matches("- ").trim_start_matches("**");
        let Some(rest) = trimmed.strip_prefix('`') else {
            continue;
        };
        let Some(citation) = rest.strip_suffix('`').or_else(|| rest.split('`').next()) else {
            continue;
        };
        if citation.contains(" :: ") && !out.iter().any(|seen: &String| seen == citation) {
            out.push(citation.to_string());
        }
    }
    out
}

/// Snapshot every directory and file under `root` as sorted
/// `(path, is_dir, size, sha256)` records. Directories carry size 0 and an
/// empty digest; files carry their byte length and SHA-256 hex digest.
#[must_use]
pub fn snapshot_tree_inventory(
    root: &std::path::Path,
) -> Vec<(std::path::PathBuf, bool, u64, String)> {
    use sha2::{Digest, Sha256};

    let mut entries = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(read) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in read.flatten() {
            let path = entry.path();
            let relative = path.strip_prefix(root).unwrap_or(&path).to_path_buf();
            if path.is_dir() {
                entries.push((relative.clone(), true, 0, String::new()));
                stack.push(path);
            } else if path.is_file() {
                let bytes = std::fs::read(&path).unwrap_or_default();
                let digest = hex::encode(Sha256::digest(&bytes));
                entries.push((relative, false, bytes.len() as u64, digest));
            }
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    entries
}

/// Snapshot every file under `root` as sorted `(path, bytes)` pairs.
#[must_use]
pub fn snapshot_tree(root: &std::path::Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                files.push((path.clone(), std::fs::read(&path).unwrap_or_default()));
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}
