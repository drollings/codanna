//! Explain command: locally orchestrated codebase answers, read-only.
//!
//! Pipeline: classify intent → resolve or recall evidence → advisory
//! judge (reorders only) → model prose when configured and cited, else
//! deterministic digest. Nothing here edits, persists, or reindexes.

pub mod docs;
pub mod evidence;
pub mod interpret;
pub mod plan;
pub mod render;
pub mod snippet;
pub mod synthesize;

pub use plan::{ExplainPlan, intent_label, plan, planned_searches, render_json, render_text};

use crate::config::Settings;
use crate::indexing::IndexFacade;
use crate::io::ExitCode;
use crate::query::{
    GAP_TRUNCATED, Gap, GroundedHit, Intent, apply_budget, classify, row_names_subject,
};

use evidence::{EXPLAIN_DEFAULT_LIMIT, EXPLAIN_MAX_ITEMS, Evidence, collect};
use render::{
    Answer, DoctrineProvenance, Provenance, Substantiation, render_answer_json, render_markdown,
};
use synthesize::{
    EXPLAIN_DOC_BUDGET_CHARS, EXPLAIN_EVIDENCE_BUDGET_CHARS, ModelAudit, Synthesis,
    deterministic_digest, file_digest, prompt_docs, prompt_evidence, synthesize,
};

/// Arguments for the explain command.
pub struct ExplainArgs {
    /// Question words, joined with spaces.
    pub query: Vec<String>,
    /// Machine-readable output.
    pub json: bool,
    /// Plan only: classify and report searches, skip evidence.
    pub plan_only: bool,
    /// Maximum evidence items served.
    pub limit: Option<usize>,
    /// Skip the model even when configured; serve the digest.
    pub no_chat: bool,
    /// Include routing and judge provenance.
    pub trace: bool,
}

/// Fail-closed embeddings gate shared by the CLI and the MCP tool.
/// `explain` answers from fused lexical+vector recall; a missing or
/// incompatible embedding backend would silently reduce it to a
/// lexical-only pool, so both surfaces refuse instead. Plan-only is
/// exempt at the call site: it never collects evidence.
///
/// Three outcomes: vectors present answer immediately; vectors absent while an
/// index operation holds the activity lock wait (bounded) then re-check;
/// vectors absent with nothing running refuse immediately. The wait never
/// holds the facade guard: the MCP handler drops its read guard before
/// waiting and re-acquires after (holding it would deadlock against the
/// writer it waits for).
pub fn vectors_gate(indexer: &IndexFacade) -> Result<(), String> {
    let deadline = std::time::Duration::from_millis(
        indexer.settings().indexing.index_activity_wait_ms,
    );
    vectors_gate_with_deadline(indexer, deadline)
}

/// Bound for the pause gate: how long `explain` waits for an in-progress
/// index operation before refusing with the distinct still-running message.
/// A resource-liveness bound, not a correctness threshold: it caps caller
/// latency while an indexer that will produce vectors runs. Calibrated
/// against measured index-operation latencies with headroom.
pub const INDEX_ACTIVITY_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// Gate outcome before any waiting: what the current state says.
pub enum GateDecision {
    /// Vectors present: answer immediately.
    Ready,
    /// No vectors but an index operation is running: wait, then re-check.
    Wait,
    /// No vectors and nothing running: refuse immediately (no penalty).
    NoVectors { count: usize },
    /// Incompatible stamp: its own fault, its own message, never the wait path.
    Incompatible,
    /// The liveness sensor faulted: distinct from running, never waited on.
    Io { error: String },
}

/// Classify the current state without waiting.
pub fn gate_decision(indexer: &IndexFacade) -> GateDecision {
    if indexer.is_semantic_incompatible() {
        return GateDecision::Incompatible;
    }
    if indexer.has_usable_vectors() {
        return GateDecision::Ready;
    }
    match probe_activity(indexer.settings()) {
        crate::io::file_lock::ProbeOutcome::Held => GateDecision::Wait,
        crate::io::file_lock::ProbeOutcome::Free => GateDecision::NoVectors {
            count: indexer.semantic_search_embedding_count(),
        },
        crate::io::file_lock::ProbeOutcome::Io { error } => GateDecision::Io { error },
    }
}

/// Marker path for an index directory's activity lock.
pub fn activity_lock_path(settings: &Settings) -> std::path::PathBuf {
    crate::io::file_lock::IndexActivity::lock_path(&settings.index_path)
}

/// Tri-state liveness probe used by the synchronous/CLI and spawn-blocked
/// paths: absent marker is free without creating anything; a live holder
/// is held; any sensor fault is `Io` and never `Held`.
pub fn probe_activity(
    settings: &Settings,
) -> crate::io::file_lock::ProbeOutcome {
    let path = activity_lock_path(settings);
    crate::io::file_lock::probe_shared(&path)
}

/// True when an index operation currently holds the activity lock.
/// Sensor faults are not liveness: they report false here so the gate can
/// name the `Io` cause instead of misdiagnosing a fault as running.
pub fn activity_present(settings: &Settings) -> bool {
    matches!(
        probe_activity(settings),
        crate::io::file_lock::ProbeOutcome::Held
    )
}

/// Wait for any in-progress index operation to release the activity lock.
/// Returns true when no operation is running (or one finished in time).
/// A sensor fault refuses immediately without sleeping.
pub fn wait_for_activity(settings: &Settings, deadline: std::time::Duration) -> bool {
    let path = activity_lock_path(settings);
    match crate::io::file_lock::probe_shared(&path) {
        crate::io::file_lock::ProbeOutcome::Io { .. } => return false,
        crate::io::file_lock::ProbeOutcome::Free => return true,
        crate::io::file_lock::ProbeOutcome::Held => {}
    }
    crate::io::file_lock::FileLock::try_acquire_shared(&path, deadline).is_some()
}

fn no_vectors_message(count: usize) -> String {
    format!("explain requires working embeddings, but the semantic index holds {count} vectors.\nEnable semantic search ([semantic_search].enabled = true with a configured embedding backend), then run 'codanna index' to build vectors.")
}

fn io_message(error: &str) -> String {
    format!("explain cannot check whether an index operation is running: {error}.\nInspect the index directory permissions and retry; no degraded answer was served.")
}

fn still_running_message(deadline: std::time::Duration) -> String {
    format!(
        "explain paused for an in-progress index operation (waited {}s) that is still running.\nWait for indexing to finish and retry, or investigate a stuck indexer; no degraded answer was served.",
        deadline.as_secs()
    )
}

/// CLI/direct gate: blocks up to `deadline` when an index operation is
/// running, without holding any facade guard (the caller owns that discipline).
pub fn vectors_gate_with_deadline(
    indexer: &IndexFacade,
    deadline: std::time::Duration,
) -> Result<(), String> {
    if indexer.is_semantic_incompatible() {
        return Err("explain requires working embeddings, but the persisted semantic index is incompatible with the configured embedding backend.\nRe-index embeddings with: codanna index <path> --force".to_string());
    }
    if indexer.has_usable_vectors() {
        return Ok(());
    }
    match probe_activity(indexer.settings()) {
        crate::io::file_lock::ProbeOutcome::Free => {
            let count = indexer.semantic_search_embedding_count();
            return Err(no_vectors_message(count));
        }
        crate::io::file_lock::ProbeOutcome::Io { error } => {
            return Err(io_message(&error));
        }
        crate::io::file_lock::ProbeOutcome::Held => {}
    }
    if wait_for_activity(indexer.settings(), deadline) {
        if indexer.has_usable_vectors() {
            return Ok(());
        }
        // Re-probe: a fault that arrived during the wait is still a fault,
        // never a still-running refusal.
        if let crate::io::file_lock::ProbeOutcome::Io { error } =
            probe_activity(indexer.settings())
        {
            return Err(io_message(&error));
        }
        let count = indexer.semantic_search_embedding_count();
        return Err(no_vectors_message(count));
    }
    // A fault that arrived during the wait refuses as a fault.
    if let crate::io::file_lock::ProbeOutcome::Io { error } =
        probe_activity(indexer.settings())
    {
        return Err(io_message(&error));
    }
    Err(still_running_message(deadline))
}

/// Rendered outputs of one explain run: the requested body plus a separate
/// notes channel (capability notes: stderr on the CLI, a second content
/// block over MCP). The JSON twin is never concatenated with prose.
pub enum ExplainBody {
    Markdown(String),
    Json(String),
}

pub struct ExplainOutput {
    pub body: ExplainBody,
    pub notes: Vec<String>,
}

/// Run the explain command: plan, collect, synthesize, render.
pub fn run(args: ExplainArgs, indexer: &IndexFacade) -> ExitCode {
    match answer(&args, indexer) {
        Err(detail) => {
            eprintln!("Error: {detail}");
            ExitCode::GeneralError
        }
        Ok(out) => {
            // Notes first: the historical run printed capability notes to
            // stderr before rendering the answer, so combined captures
            // (2>&1) keep their order.
            for note in &out.notes {
                eprintln!("{note}");
            }
            match out.body {
                ExplainBody::Json(body) => println!("{body}"),
                ExplainBody::Markdown(body) => {
                    if args.plan_only {
                        // Plan text keeps its historical trailing newline.
                        println!("{body}");
                    } else {
                        print!("{body}");
                    }
                }
            }
            ExitCode::Success
        }
    }
}

/// Answer a question without printing: the shared pipeline behind the CLI
/// and the MCP `explain` tool. `Err` carries the one-line diagnostic the
/// CLI prints as `Error: {detail}` and MCP returns as a tool error.
pub fn answer(args: &ExplainArgs, indexer: &IndexFacade) -> Result<ExplainOutput, String> {
    if args.plan_only {
        return match plan(&args.query) {
            Err(detail) => Err(detail),
            Ok(current) => {
                let body = if args.json {
                    ExplainBody::Json(render_json(&current).to_string())
                } else {
                    ExplainBody::Markdown(render_text(&current))
                };
                Ok(ExplainOutput {
                    body,
                    notes: Vec::new(),
                })
            }
        };
    }
    let query = args.query.join(" ");
    if query.trim().is_empty() {
        return Err("explain requires a question".to_string());
    }
    let config: &Settings = indexer.settings();
    let verdict = classify(&query);
    let limit = args
        .limit
        .unwrap_or(EXPLAIN_DEFAULT_LIMIT)
        .clamp(1, EXPLAIN_MAX_ITEMS);
    let mut evidence = collect(
        indexer,
        config,
        verdict.intent,
        &query,
        limit,
        !args.no_chat,
    );
    let route = route_of(verdict.intent, &evidence);
    let mut reranked = false;
    // Model legs are advisory: a leg that fails to respond costs its
    // contribution (judged order, chat permutation, prose) and is named,
    // never the answer. (`--no-chat` skips the chat legs outright;
    // plan-only returns before any dial, and empty evidence abstains
    // without dialing.)
    let model_expected = !args.no_chat && !args.plan_only;
    let mut model_faults: Vec<String> = Vec::new();
    if !args.no_chat
        && (evidence.recall_rung.is_some() || evidence.list_only)
        && evidence.items.len() > 1
    {
        // Advisory rerank over the served set: positions only, keep-all
        // by construction, deterministic fallback on any invalid reply.
        // Intent scopes relevance; judge labels steer, never bind.
        let (order, gap) = synthesize::rerank(
            config,
            &query,
            intent_label(verdict.intent),
            &evidence.items,
        );
        if let Some(gap) = gap {
            if model_expected {
                model_faults.push(format!("chat rerank failed to respond ({})", gap.detail));
            }
            evidence.gaps.push(gap);
        }
        if let Some(permutation) = order {
            evidence::apply_permutation(&mut evidence.items, &mut evidence.citations, &permutation);
            reranked = true;
        }
    }
    let (body, model, extra_gap) = compose(
        config,
        &query,
        intent_label(verdict.intent),
        &mut evidence,
        args.no_chat,
    );
    if let Some(gap) = extra_gap {
        // An unconfigured chat leg is already named before collection;
        // repeating it here would print the same sentence twice.
        if model_expected && gap.kind != "synthesis-withheld" && gap.kind != "chat-unconfigured" {
            model_faults.push(format!("chat synthesis failed to respond ({})", gap.detail));
        }
        evidence.gaps.push(gap);
    }
    if evidence.doctrine_abstained && !evidence.doctrine_reasons.is_empty() {
        evidence.gaps.push(Gap {
            kind: "abstain".to_string(),
            detail: evidence.doctrine_reasons.join("; "),
        });
    }
    // Degraded judging on a digest-served answer (the `--no-chat` path)
    // is named, never silent: order is deterministic, not judged.
    if evidence.degraded && !evidence.items.is_empty() {
        evidence.gaps.push(Gap {
            kind: "judge-degraded".to_string(),
            detail: "relevance judging unavailable; serving deterministic order".to_string(),
        });
    }
    // The capability probe lives here so both transports narrate it: a
    // missing or unusable chat/decision endpoint produces a note in
    // `ExplainOutput::notes` on the CLI and over MCP alike. Same
    // constructors as the dispatch probe, no network.
    // A leg that failed to respond is reported, not fatal: the
    // deterministic path answers without it, and refusing would trade a
    // usable cited answer for nothing. Judge degradation (faults, open
    // breaker, short replies, unavailable ladder) and declined remote
    // choices are recorded on the evidence; rerank/synthesis faults
    // arrive as gaps above. Rescue-pass dials stay best-effort.
    let mut notes = Vec::new();
    if model_expected {
        let chat_usable = synthesize::chat_usable(config);
        let decision = &config.models.decision;
        let decision_usable = decision.enabled
            && decision.validate().is_ok()
            && crate::decision::backend_for(crate::decision::ModelRole::Decision, config)
                .is_some();
        if !chat_usable {
            model_faults.push(
                "chat: no usable [models.chat] endpoint; the digest serves instead of prose."
                    .to_string(),
            );
        }
        if !decision_usable {
            model_faults.push(
                "decision: no usable [models.decision] backend; rows serve in deterministic order."
                    .to_string(),
            );
        }
        if evidence.degraded {
            model_faults.push("decision judging degraded (no usable verdicts)".to_string());
        }
        if evidence.choice_fault {
            model_faults.push("decision choice declined to choose".to_string());
        }
    }
    if !model_faults.is_empty() {
        let chat = &config.models.chat;
        let decision = &config.models.decision;
        notes.push("Note: explain answered without full model capability:".to_string());
        for fault in &model_faults {
            notes.push(format!("  - {fault}"));
        }
        notes.push(format!(
            "Endpoints: chat {} model '{}' | decision {} model '{}'. Order and body follow the deterministic path.",
            chat.base_url, chat.model, decision.base_url, decision.model
        ));
    }
    let (body, budget_gap) = apply_budget(&body, verdict.intent);
    if let Some(gap) = budget_gap {
        evidence.gaps.push(gap);
    }
    let planned = planned_searches(verdict.intent)
        .into_iter()
        .map(str::to_string)
        .collect();
    // Body source is derivable here exactly once: card wins, then a
    // served model audit, then abstention, else the offline digest.
    let body_source = if evidence.card_text.is_some() {
        "project card"
    } else if model.is_some() {
        "chat synthesis"
    } else if evidence.items.is_empty() {
        "abstain"
    } else {
        "deterministic digest"
    }
    .to_string();
    let answer = Answer {
        query: query.clone(),
        intent: intent_label(verdict.intent).to_string(),
        confidence: verdict.confidence,
        subject: verdict.subject,
        terms: evidence::order_terms(&query),
        domain: evidence.domain.clone(),
        scope: evidence.scope.clone(),
        planned_searches: planned,
        body,
        evidence: evidence.items.clone(),
        docs: evidence.docs.clone(),
        gaps: evidence.gaps.clone(),
        provenance: Provenance {
            route,
            body_source,
            auth: evidence.auth.clone(),
            judged: evidence.judged,
            rungs: evidence.rungs.clone(),
            degraded: evidence.degraded,
            model,
            reranked,
            followup: evidence.followup_terms.clone(),
            interpreted: evidence.interpreted_fresh,
            doctrine: DoctrineProvenance {
                abstained: evidence.doctrine_abstained,
                reasons: evidence.doctrine_reasons.clone(),
            },
            row_labels: row_label_counts(&evidence),
            substantiation: substantiation_of(&evidence),
        },
    };
    Ok(ExplainOutput {
        body: if args.json {
            ExplainBody::Json(render_answer_json(&answer).to_string())
        } else {
            ExplainBody::Markdown(render_markdown(&answer, args.trace))
        },
        notes,
    })
}

/// Why prose was or was not written over the served pool. The single
/// place that decides: documentation substantiates on its own, an
/// unjudged pool falls back to top-row content, otherwise the grounding
/// gate's own doubt vetoes even a partial row. The judge's labels rank
/// rows; they never override the gate's abstention.
#[must_use]
pub fn substantiation_of(evidence: &Evidence) -> Substantiation {
    if docs::substantiates(&evidence.docs) {
        return Substantiation::DocsOnly;
    }
    let judged_ran = evidence.items.iter().any(|item| {
        matches!(
            item.judge.as_ref().map(|mark| mark.label.as_str()),
            Some("relevant" | "partial" | "irrelevant")
        )
    });
    if !judged_ran {
        if evidence.items.is_empty() {
            let mut reasons = evidence.doctrine_reasons.clone();
            if reasons.is_empty() {
                reasons.push("no evidence".to_string());
            }
            return Substantiation::Ungrounded { reasons };
        }
        let contentful = evidence
            .items
            .first()
            .is_some_and(|top| !top.signature.is_empty() || !top.doc.is_empty());
        if contentful {
            return Substantiation::Grounded;
        }
        return Substantiation::Ungrounded {
            reasons: vec!["no judged rows and the top row carries no content".to_string()],
        };
    }
    if evidence.doctrine_abstained {
        let mut reasons = evidence.doctrine_reasons.clone();
        if reasons.is_empty() {
            reasons.push("grounding abstained".to_string());
        }
        return Substantiation::Ungrounded { reasons };
    }
    for item in &evidence.items {
        if matches!(
            item.judge.as_ref().map(|mark| mark.label.as_str()),
            Some("relevant" | "partial")
        ) {
            return Substantiation::Grounded;
        }
    }
    Substantiation::Ungrounded {
        reasons: vec!["no served row was judged relevant".to_string()],
    }
}

/// Count of served rows per judge label. Unmarked rows count as
/// `unjudged`; unexpected labels pass through under their own name so a
/// future label never collapses into another bucket silently.
#[must_use]
pub fn row_label_counts(evidence: &Evidence) -> std::collections::BTreeMap<String, usize> {
    let mut counts = std::collections::BTreeMap::new();
    for item in &evidence.items {
        let label = item
            .judge
            .as_ref()
            .map(|mark| mark.label.as_str())
            .unwrap_or("unjudged");
        *counts.entry(label.to_string()).or_insert(0) += 1;
    }
    counts
}

/// Routing label for provenance: how evidence was reached.
fn route_of(intent: Intent, evidence: &Evidence) -> String {
    if evidence.scope == "file" {
        return "file scope".to_string();
    }
    if intent == Intent::Orientation {
        return "card".to_string();
    }
    if evidence.items.is_empty() {
        return "abstain".to_string();
    }
    if evidence.list_only {
        return "ambiguity-list".to_string();
    }
    if let Some(rung) = &evidence.recall_rung {
        return format!("ladder recall ({rung})");
    }
    if evidence.scope == "single-symbol" {
        return "steer single-symbol".to_string();
    }
    "steer multi-symbol".to_string()
}

/// Compose the body: empty evidence abstains without dialing, lists and
/// `--no-chat` serve the digest, otherwise the model earns its turn.
/// Intent scopes prose relevance; the citation bar still binds claims.
pub fn compose(
    config: &Settings,
    query: &str,
    intent: &str,
    evidence: &mut Evidence,
    no_chat: bool,
) -> (String, Option<ModelAudit>, Option<Gap>) {
    if evidence.items.is_empty() && evidence.card_text.is_none() {
        return ("No evidence met this question.".to_string(), None, None);
    }
    // Two views of the same rows. The model sees only rows that earn it:
    // a row the judge read and dismissed anchors nothing, and prose over it
    // attaches claims to evidence that answers none of them. The digest
    // keeps the primary row as its anchor — a deterministic listing cannot
    // mis-cite, and the inline caveat already names the dismissed pool.
    // The rest still serve (JSON, and a counted line in Markdown).
    //
    // Listings are exempt from the relevance gate: an ambiguity list is
    // the answer, and a caller list answers "who calls" by being the
    // callers. Filtering those by term overlap drops exactly the rows the
    // question asked for.
    let terms = evidence::order_terms(query);
    let structural = evidence.list_only || intent == intent_label(Intent::CallerSeeking);
    let prompt_rows: Vec<evidence::EvidenceItem> = evidence
        .items
        .iter()
        .filter(|item| {
            structural || (evidence::worth_serving(item, &terms) && !evidence::is_dismissed(item))
        })
        .cloned()
        .collect();
    let digest_rows: Vec<evidence::EvidenceItem> = evidence
        .items
        .iter()
        .enumerate()
        .filter(|(index, item)| {
            structural || *index == 0 || evidence::worth_serving(item, &terms)
        })
        .map(|(_, item)| item.clone())
        .collect();
    // A caller the `Code` section already shows as a call site (file, line,
    // and the calling text) teaches nothing again as a bare one-liner; the
    // rows that survive are the callers no call site covered.
    let digest_rows: Vec<evidence::EvidenceItem> = if intent == intent_label(Intent::CallerSeeking)
    {
        let shown: Vec<(&str, &str)> = evidence
            .items
            .first()
            .map(|primary| {
                primary
                    .usage
                    .iter()
                    .map(|site| (site.file.as_str(), site.symbol.as_str()))
                    .collect()
            })
            .unwrap_or_default();
        digest_rows
            .into_iter()
            .enumerate()
            .filter(|(index, item)| {
                *index == 0
                    || !shown
                        .iter()
                        .any(|(file, symbol)| *file == item.file && *symbol == item.symbol)
            })
            .map(|(_, item)| item)
            .collect()
    } else {
        digest_rows
    };
    let hidden = evidence.items.len().saturating_sub(prompt_rows.len());
    if hidden > 0 {
        evidence.gaps.push(Gap {
            kind: GAP_TRUNCATED.to_string(),
            detail: format!(
                "{hidden} candidate row(s) share no term with the question; not shown to the model"
            ),
        });
    }
    let fallback = match &evidence.card_text {
        Some(card) => card.clone(),
        None if evidence.scope == "file" => file_digest(&evidence.items),
        // Documentation answers and the code pool was dismissed: leading
        // the body with a row the judge rejected would read as the answer.
        // The `Docs` section carries it; the rows stay in JSON.
        None if !evidence.docs.is_empty()
            && evidence
                .items
                .first()
                .is_some_and(evidence::is_dismissed) =>
        {
            "No code row was judged relevant; the documentation sections below answer this."
                .to_string()
        }
        None => deterministic_digest(&digest_rows),
    };
    // Listings, file indexes, and caller questions are indexes, not
    // narratives: the deterministic listing serves directly, no model turn
    // earns them. "Who calls X" is answered by the call sites themselves,
    // and prose over a flat edge list is where a model swaps directions.
    if evidence.list_only
        || evidence.scope == "file"
        || no_chat
        || intent == intent_label(Intent::CallerSeeking)
    {
        return (fallback, None, None);
    }
    // Prose over a pool that answers nothing is how a model invents an
    // answer: it will connect whatever rows it was shown. When the
    // grounding gate abstained or the judge found nothing relevant, the
    // digest serves and names the miss. Rows still serve; only the
    // narrative is withheld. Unjudged pools (no decision backend) carry
    // no producer doubt, so they still earn prose.
    if evidence.card_text.is_none() {
        match substantiation_of(evidence) {
            Substantiation::Grounded | Substantiation::DocsOnly => {}
            Substantiation::Ungrounded { reasons } => {
                let detail = if reasons.is_empty() {
                    "no served row was judged relevant; prose withheld, digest served".to_string()
                } else {
                    format!("{}; prose withheld, digest served", reasons.join("; "))
                };
                return (
                    fallback,
                    None,
                    Some(Gap {
                        kind: "synthesis-withheld".to_string(),
                        detail,
                    }),
                );
            }
        }
    }
    let (mut evidence_text, dropped) = match &evidence.card_text {
        Some(card) => {
            let capped = crate::decision::truncate_excerpt(card, EXPLAIN_EVIDENCE_BUDGET_CHARS);
            let cut = capped.len() < card.len();
            // An orientation answer cites the files the card was read
            // from; without them the model invents a heading to cite.
            let sources = if evidence.card_files.is_empty() {
                String::new()
            } else {
                format!(
                    "\nCard sources (cite these, e.g. [{}]): {}\n",
                    evidence.card_files[0],
                    evidence.card_files.join(", ")
                )
            };
            (format!("{capped}{sources}"), usize::from(cut))
        }
        None => prompt_evidence(&prompt_rows),
    };
    // Documentation sections join the prompt under their own budget, so
    // prose can cite `file :: heading` the same way it cites code rows.
    let (docs_text, docs_cut) = prompt_docs(&evidence.docs);
    if docs_cut {
        evidence.gaps.push(Gap {
            kind: GAP_TRUNCATED.to_string(),
            detail: format!(
                "documentation block capped at {EXPLAIN_DOC_BUDGET_CHARS} chars for the prompt"
            ),
        });
    }
    if !docs_text.is_empty() {
        evidence_text = format!("{evidence_text}\n{docs_text}");
    }
    if dropped > 0 {
        evidence.gaps.push(Gap {
            kind: GAP_TRUNCATED.to_string(),
            detail: format!("{dropped} evidence row(s) beyond the prompt budget"),
        });
    }
    let Synthesis { body, model, gap } = synthesize(
        config,
        query,
        intent,
        &evidence.scope,
        &evidence.domain,
        &evidence_text,
        &evidence.answer_keys,
        &evidence.items,
        &evidence.docs,
        &evidence.card_files,
        &fallback,
    );
    // Sufficiency is not correctness, and this is not a correctness gate:
    // it only refuses to narrate when no served row even names what was
    // asked about. Citations can be valid while answering nothing (the
    // model cites what it was shown), so prose over a pool that never
    // names the subject reads as an answer without being one. Lists, file
    // indexes, caller answers, card answers, and documentation answers
    // are all exempt: each is the answer by construction, not a narrative
    // over the pool.
    if model.is_some()
        && evidence.card_text.is_none()
        && evidence.docs.is_empty()
        && !evidence.items.is_empty()
        && !pool_names_subject(&evidence.items, &terms)
    {
        return (
            fallback,
            None,
            Some(Gap {
                kind: "synthesis-withheld".to_string(),
                detail: "no served row names the question subject; prose withheld, digest served"
                    .to_string(),
            }),
        );
    }
    (body, model, gap)
}

/// True when at least one served row names the question's subject in its
/// symbol, edges, or doc comment — the shared subject-coverage question,
/// asked per row. A row can ground query terms through its signature
/// while answering nothing; naming is the stricter, subject-side bar.
fn pool_names_subject(items: &[evidence::EvidenceItem], terms: &[String]) -> bool {
    items.iter().any(|item| {
        row_names_subject(
            terms,
            &GroundedHit {
                id: item.symbol_id.to_string(),
                name: item.symbol.clone(),
                content: String::new(),
                doc: item.doc.clone(),
                vector_score: None,
                edge_names: [item.callers.clone(), item.callees.clone()].concat(),
            },
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_marker_probes_free_and_creates_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = crate::Settings {
            index_path: dir.path().join("missing-index"),
            ..Default::default()
        };
        let before = settings.index_path.join("indexing.lock");
        assert!(!before.exists());
        assert!(matches!(
            probe_activity(&settings),
            crate::io::file_lock::ProbeOutcome::Free
        ));
        assert!(
            !before.exists(),
            "probe must not create the marker or its parent"
        );
    }

    #[test]
    fn directory_marker_probes_io_with_distinct_refusal() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = crate::Settings {
            index_path: dir.path().to_path_buf(),
            ..Default::default()
        };
        std::fs::create_dir_all(activity_lock_path(&settings)).expect("directory marker");
        match probe_activity(&settings) {
            crate::io::file_lock::ProbeOutcome::Io { error } => {
                let text = io_message(&error);
                assert!(text.contains(&error));
                assert!(!text.contains("still running"));
            }
            other => panic!("directory marker must probe Io, got {other:?}"),
        }
        assert!(!activity_present(&settings));
    }
}
