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
pub fn vectors_gate(indexer: &IndexFacade) -> Result<(), String> {
    if indexer.is_semantic_incompatible() {
        return Err("explain requires working embeddings, but the persisted semantic index is incompatible with the configured embedding backend.\nRe-index embeddings with: codanna index <path> --force".to_string());
    }
    if !indexer.has_semantic_search() {
        return Err("explain requires working embeddings, but no semantic vectors are loaded.\nEnable semantic search ([semantic_search].enabled = true with a configured embedding backend), then run 'codanna index' to build vectors.".to_string());
    }
    Ok(())
}

/// Rendered outputs of one explain run: the Markdown document, the JSON
/// twin, capability notes (stderr on the CLI, appended text over MCP),
/// and the process exit code.
pub struct ExplainOutput {
    pub markdown: String,
    pub json: String,
    pub notes: Vec<String>,
    pub code: ExitCode,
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
            if args.json {
                println!("{}", out.json);
            } else if args.plan_only {
                // Plan text keeps its historical trailing newline.
                println!("{}", out.markdown);
            } else {
                print!("{}", out.markdown);
            }
            out.code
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
            Ok(current) => Ok(ExplainOutput {
                markdown: render_text(&current),
                json: render_json(&current).to_string(),
                notes: Vec::new(),
                code: ExitCode::Success,
            }),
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
    // A leg that failed to respond is reported, not fatal: the
    // deterministic path answers without it, and refusing would trade a
    // usable cited answer for nothing. Judge degradation (faults, open
    // breaker, short replies, unavailable ladder) and declined remote
    // choices are recorded on the evidence; rerank/synthesis faults
    // arrive as gaps above. Rescue-pass dials stay best-effort. The CLI
    // prints these notes to stderr; MCP appends them to the answer text
    // (same strings, both transports).
    let mut notes = Vec::new();
    if model_expected {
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
        markdown: render_markdown(&answer, args.trace),
        json: render_answer_json(&answer).to_string(),
        notes,
        code: ExitCode::Success,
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
