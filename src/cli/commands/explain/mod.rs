//! Explain command: locally orchestrated codebase answers, read-only.
//!
//! Pipeline: classify intent → resolve or recall evidence → advisory
//! judge (reorders only) → model prose when configured and cited, else
//! deterministic digest. Nothing here edits, persists, or reindexes.

pub mod evidence;
pub mod interpret;
pub mod plan;
pub mod render;
pub mod synthesize;

pub use plan::{ExplainPlan, intent_label, plan, planned_searches, render_json, render_text};

use crate::config::Settings;
use crate::indexing::IndexFacade;
use crate::io::ExitCode;
use crate::query::{GAP_TRUNCATED, Gap, Intent, apply_budget, classify};

use evidence::{EXPLAIN_DEFAULT_LIMIT, EXPLAIN_ITEM_CHARS, EXPLAIN_MAX_ITEMS, Evidence, collect};
use render::{Answer, Provenance, render_answer_json, render_markdown};
use synthesize::{
    EXPLAIN_EVIDENCE_BUDGET_CHARS, ModelAudit, Synthesis, deterministic_digest, file_digest,
    prompt_evidence, synthesize,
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

/// Run the explain command: plan, collect, synthesize, render.
pub fn run(args: ExplainArgs, indexer: &IndexFacade) -> ExitCode {
    if args.plan_only {
        return match plan(&args.query) {
            Err(detail) => {
                eprintln!("Error: {detail}");
                ExitCode::GeneralError
            }
            Ok(current) => {
                if args.json {
                    println!("{}", render_json(&current));
                } else {
                    println!("{}", render_text(&current));
                }
                ExitCode::Success
            }
        };
    }
    let query = args.query.join(" ");
    if query.trim().is_empty() {
        eprintln!("Error: explain requires a question");
        return ExitCode::GeneralError;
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
    // Full capability expects every model leg to respond: a failed leg
    // refuses below instead of serving a downgraded answer. (`--no-chat`
    // explicitly accepts the digest; plan-only returns before any dial,
    // and empty evidence abstains without dialing.)
    let full_capability = !args.no_chat && !args.plan_only;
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
            if full_capability {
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
        if full_capability {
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
    // Fail closed: on the full-capability path a model leg that failed
    // to respond refuses instead of serving a silently downgraded
    // answer. Judge degradation (faults, open breaker, short replies,
    // unavailable ladder) and declined remote choices are recorded on
    // the evidence; rerank/synthesis faults arrive as gaps above.
    // Rescue-pass dials stay best-effort and never refuse.
    if full_capability {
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
        eprintln!(
            "Error: explain expects full capability (first-resort oracle), but the model leg(s) failed to respond:"
        );
        for fault in &model_faults {
            eprintln!("  - {fault}");
        }
        eprintln!(
            "Endpoints: chat {} model '{}' | decision {} model '{}'.",
            chat.base_url, chat.model, decision.base_url, decision.model
        );
        eprintln!("Re-run with --no-chat for digest-only answers.");
        return ExitCode::BlockingError;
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
        domain: evidence.domain.clone(),
        scope: evidence.scope.clone(),
        planned_searches: planned,
        body,
        evidence: evidence.items.clone(),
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
        },
    };
    if args.json {
        println!("{}", render_answer_json(&answer));
    } else {
        let output = render_markdown(&answer, args.trace);
        print!("{output}");
    }
    ExitCode::Success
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
fn compose(
    config: &Settings,
    query: &str,
    intent: &str,
    evidence: &mut Evidence,
    no_chat: bool,
) -> (String, Option<ModelAudit>, Option<Gap>) {
    if evidence.items.is_empty() && evidence.card_text.is_none() {
        return ("No evidence met this question.".to_string(), None, None);
    }
    let fallback = match &evidence.card_text {
        Some(card) => card.clone(),
        None if evidence.scope == "file" => file_digest(&evidence.items),
        None => deterministic_digest(&evidence.items),
    };
    // Listings and file indexes are indexes, not narratives: the
    // deterministic listing serves directly, no model turn earns them.
    if evidence.list_only || evidence.scope == "file" || no_chat {
        return (fallback, None, None);
    }
    let (mut evidence_text, dropped) = match &evidence.card_text {
        Some(card) => {
            let capped = crate::decision::truncate_excerpt(card, EXPLAIN_EVIDENCE_BUDGET_CHARS);
            let cut = capped.len() < card.len();
            (capped, usize::from(cut))
        }
        None => prompt_evidence(&evidence.items),
    };
    // The model is ordered to report what is missing; show it the named
    // gaps so thin-pool prose names absences instead of inventing.
    // Prose-only: serving rows are untouched, citation bar unchanged.
    if !evidence.gaps.is_empty() {
        use crate::query::gap_line;
        let mut gap_text = String::from("\nKnown gaps:\n");
        for gap in evidence.gaps.iter().take(5) {
            gap_text.push_str(&gap_line(gap));
            gap_text.push('\n');
        }
        evidence_text = crate::decision::truncate_excerpt(
            &format!("{evidence_text}{gap_text}"),
            EXPLAIN_EVIDENCE_BUDGET_CHARS + EXPLAIN_ITEM_CHARS,
        );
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
        &fallback,
    );
    (body, model, gap)
}
