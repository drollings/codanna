//! Answer rendering: Markdown for humans and agents, JSON twin.
//!
//! Both surfaces read the same rows; row-set identity holds by
//! construction. Citations stay `file :: symbol`, never line numbers.
//!
//! Markdown is the token-efficient view: the body carries cited rows,
//! Evidence lists only rows the body never cited (exact-content
//! duplicates merged into one annotated row), high-confidence caveats
//! ride inline at the
//! head of the answer, and everything else — full gap kinds, routing,
//! judge metadata — lives behind `--trace`. The JSON twin stays
//! complete for machines.

use crate::query::{GAP_AMBIGUITY, GAP_NO_DEFINITION, GAP_TRUNCATED, Gap};

use super::evidence::EvidenceItem;
use super::synthesize::{ModelAudit, dedup_evidence, one_line_merged};

/// Routing and judge provenance behind one answer.
#[derive(Debug, Clone)]
pub struct Provenance {
    /// How evidence was reached: steer, ladder, card, or abstain.
    pub route: String,
    /// What composed the body: chat synthesis, deterministic digest,
    /// project card, or abstention. Trace-only source attribution.
    pub body_source: String,
    /// Judge authority behind the marks.
    pub auth: String,
    /// Rows offered to the judge.
    pub judged: usize,
    /// Per-row rung labels in served order.
    pub rungs: Vec<String>,
    /// Any rung fell back or recall degraded.
    pub degraded: bool,
    /// Present only when the model composed the body.
    pub model: Option<ModelAudit>,
    /// Chat rerank ordered the served rows (positions only, keep-all).
    pub reranked: bool,
    /// Follow-up terms accepted from the docs-grounded interpretation pass.
    pub followup: Vec<String>,
    /// A fresh chat interpretation dialed this run (vs cache hit or none).
    pub interpreted: bool,
}

/// One fully composed answer.
#[derive(Debug, Clone)]
pub struct Answer {
    /// Question as asked.
    pub query: String,
    /// Routing target label.
    pub intent: String,
    /// Steering confidence: self-doubt until calibration earns it.
    pub confidence: f32,
    /// Significant terms minus routing signal words.
    pub subject: Vec<String>,
    /// Top query domain, or general.
    pub domain: String,
    /// single-symbol, multi-symbol, project, or none.
    pub scope: String,
    /// Search verbs that served this intent, in run order.
    pub planned_searches: Vec<String>,
    /// Markdown answer body (model prose or deterministic digest).
    pub body: String,
    /// Served evidence rows.
    pub evidence: Vec<EvidenceItem>,
    /// Named reasons where evidence runs thin.
    pub gaps: Vec<Gap>,
    /// Routing and judge provenance.
    pub provenance: Provenance,
}

/// True when the body already cites this row, so a second listing
/// would only repeat it: the full `file :: symbol` citation, or the
/// backticked bare symbol when that name is unique across the served
/// (deduped) rows — a bare name shared by several locations cites none
/// of them confidently.
fn body_cites(body: &str, item: &EvidenceItem, unique_symbol: bool) -> bool {
    if body.contains(&format!("{} :: {}", item.file, item.symbol)) {
        return true;
    }
    unique_symbol && body.contains(&format!("`{}`", item.symbol))
}

/// One-sentence form of a gap detail: capped, terminal period ensured.
fn sentence(detail: &str) -> String {
    let capped = crate::decision::truncate_excerpt(detail.trim(), 220);
    if capped.ends_with('.') {
        capped
    } else {
        format!("{capped}.")
    }
}

/// High-confidence inline caveats, in reading order. Only structural
/// measurements qualify: ambiguity counted over distinct served
/// locations, grounding abstention, a unanimous all-irrelevant judge
/// pool (every deduped row judged irrelevant — never a partial pool),
/// an answer-level not-found, a recall-leg fault, and the file-listing
/// truncation count. Model-degradation and provenance kinds
/// (`judge-degraded`, `chat-*`, `rerank-ignored`, `synthesis-*`,
/// `no-docstring`, generic budget cuts) stay in `--trace`/JSON only.
/// Caveats qualify evidence, so an empty pool earns none.
fn inline_caveats(answer: &Answer, deduped: &[&EvidenceItem]) -> Vec<String> {
    if deduped.is_empty() {
        return Vec::new();
    }
    let has = |kind: &str| answer.gaps.iter().any(|gap| gap.kind == kind);
    let first = |kind: &str| {
        answer
            .gaps
            .iter()
            .find(|gap| gap.kind == kind)
            .map(|gap| gap.detail.as_str())
    };
    let mut out: Vec<String> = Vec::new();
    if let Some(detail) = first(GAP_AMBIGUITY) {
        let name = detail
            .strip_prefix('\'')
            .and_then(|rest| rest.split('\'').next())
            .filter(|name| !name.is_empty());
        if let Some(name) = name {
            let locations = deduped.iter().filter(|item| item.symbol == name).count();
            if locations >= 2 {
                out.push(format!(
                    "Ambiguous name `{name}`: {locations} distinct locations serve; refine with a symbol_id or a file path."
                ));
            }
        }
    }
    if has("abstain") {
        out.push(
            "Grounding abstained: the rows are recall candidates, not confirmed matches."
                .to_string(),
        );
    }
    if has("no-relevant-hit")
        && deduped
            .iter()
            .all(|item| matches!(&item.judge, Some(mark) if mark.label == "irrelevant"))
    {
        out.push(
            "No served row was judged relevant; treat the rows as best-effort candidates."
                .to_string(),
        );
    }
    if let Some(detail) = first(GAP_NO_DEFINITION) {
        out.push(format!("Not found: {}", sentence(detail)));
    }
    if let Some(detail) = first("recall-degraded") {
        out.push(sentence(detail));
    }
    if let Some(detail) = answer
        .gaps
        .iter()
        .find(|gap| gap.kind == GAP_TRUNCATED && gap.detail.starts_with("showing "))
        .map(|gap| gap.detail.as_str())
    {
        out.push(sentence(detail));
    }
    out
}

/// Compressed rung tally in first-appearance order: `judged×3, graph×1`.
fn rung_tally(rungs: &[String]) -> String {
    let mut order: Vec<&str> = Vec::new();
    let mut counts: Vec<(String, usize)> = Vec::new();
    for rung in rungs {
        if let Some((_, count)) = counts.iter_mut().find(|(label, _)| label == rung) {
            *count += 1;
        } else {
            counts.push((rung.clone(), 1));
        }
        if !order.contains(&rung.as_str()) {
            order.push(rung.as_str());
        }
    }
    order
        .iter()
        .filter_map(|label| {
            counts
                .iter()
                .find(|(name, _)| name == label)
                .map(|(name, count)| format!("{name}×{count}"))
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Markdown render: answer (with inline high-confidence caveats),
/// uncited evidence, optional provenance. Sections appear only when
/// they carry new information; there is no Gaps section — caveats ride
/// inline and every other gap kind stays in `--trace`/JSON.
#[must_use]
pub fn render_markdown(answer: &Answer, trace: bool) -> String {
    let mut out = String::new();
    let deduped = dedup_evidence(&answer.evidence);
    out.push_str(&format!("# explain: {}\n", answer.query));
    out.push_str("\n## Answer\n\n");
    let deduped_refs: Vec<&EvidenceItem> = deduped.iter().map(|(item, _)| item).collect();
    let caveats = inline_caveats(answer, &deduped_refs);
    for caveat in &caveats {
        out.push_str(&format!("> Caveat: {caveat}\n"));
    }
    if !caveats.is_empty() {
        out.push('\n');
    }
    out.push_str(answer.body.trim());
    out.push('\n');
    let uncited: Vec<&(EvidenceItem, usize)> = deduped
        .iter()
        .filter(|(item, _)| {
            let unique_symbol =
                deduped.iter().filter(|(other, _)| other.symbol == item.symbol).count() == 1;
            !body_cites(&answer.body, item, unique_symbol)
        })
        .collect();
    if !uncited.is_empty() {
        out.push_str("\n## Evidence\n\n");
        for (item, count) in &uncited {
            out.push_str(&one_line_merged(item, *count));
            out.push('\n');
        }
    }
    if trace {
        let provenance = &answer.provenance;
        out.push_str("\n## Provenance\n\n");
        out.push_str(&format!(
            "- intent: {} ({:.2}) · domain: {} · scope: {}\n",
            answer.intent, answer.confidence, answer.domain, answer.scope
        ));
        if !answer.planned_searches.is_empty() {
            out.push_str(&format!(
                "- planned: {}\n",
                answer.planned_searches.join(", ")
            ));
        }
        out.push_str(&format!("- route: {}\n", provenance.route));
        out.push_str(&format!("- body: {}\n", provenance.body_source));
        out.push_str(&format!("- judge: {}\n", provenance.auth));
        out.push_str(&format!(
            "- judged: {} of {} served\n",
            provenance.judged,
            answer.evidence.len()
        ));
        if !provenance.rungs.is_empty() {
            out.push_str(&format!("- rungs: {}\n", rung_tally(&provenance.rungs)));
        }
        // Every gap kind, including the ones too internal for inline
        // caveats: trace is where suppressed kinds stay diagnosable.
        let mut gap_kinds: Vec<String> = answer
            .gaps
            .iter()
            .map(|gap| gap.kind.clone())
            .collect();
        for item in &answer.evidence {
            gap_kinds.extend(item.gaps.iter().map(|gap| gap.kind.clone()));
        }
        if !gap_kinds.is_empty() {
            out.push_str(&format!("- gaps: {}\n", rung_tally(&gap_kinds)));
        }
        if provenance.degraded {
            out.push_str("- degraded: served deterministic order\n");
        }
        if let Some(model) = &provenance.model {
            out.push_str(&format!(
                "- model: {}@{} (sent {} chars, redacted: {})\n",
                model.model, model.host, model.sent_chars, model.redacted
            ));
        }
        if provenance.reranked {
            out.push_str("- reranked: chat ordered the served rows (positions only, keep-all)\n");
        }
        if !provenance.followup.is_empty() {
            out.push_str(&format!(
                "- followup terms: {}{}\n",
                provenance.followup.join(", "),
                if provenance.interpreted {
                    " (fresh this run)"
                } else {
                    " (from cache)"
                }
            ));
        }
    }
    if answer.scope == "none" {
        out.push_str("\n---\n");
        out.push_str("Guidance: no evidence met the question; try a symbol name or run `codanna index` on the tree.\n");
    }
    out
}

/// JSON render of the answer; same rows as the Markdown twin.
#[must_use]
pub fn render_answer_json(answer: &Answer) -> serde_json::Value {
    // Round at the choke point: f32 widens to nine digits in JSON.
    let confidence = (f64::from(answer.confidence) * 100.0).round() / 100.0;
    let evidence: Vec<serde_json::Value> = answer
        .evidence
        .iter()
        .map(|item| {
            let (relevance, rung) = match &item.judge {
                Some(mark) => (
                    serde_json::json!({"label": mark.label, "confidence": mark.confidence}),
                    mark.rung.clone(),
                ),
                None => (serde_json::Value::Null, "deterministic".to_string()),
            };
            serde_json::json!({
                "file": item.file,
                "symbol": item.symbol,
                "symbol_id": item.symbol_id,
                "kind": item.kind,
                "freshness": item.freshness.as_str(),
                "relevance": relevance,
                "rung": rung,
                "domain": item.domain,
                "callers": item.callers,
                "callees": item.callees,
            })
        })
        .collect();
    // Row gaps ride with their rows in Markdown; the twin folds them flat.
    let mut all_gaps: Vec<serde_json::Value> = answer
        .gaps
        .iter()
        .map(|gap| serde_json::json!({"kind": gap.kind, "detail": gap.detail}))
        .collect();
    for item in &answer.evidence {
        for gap in &item.gaps {
            all_gaps.push(serde_json::json!({"kind": gap.kind, "detail": gap.detail}));
        }
    }
    serde_json::json!({
        "query": answer.query,
        "intent": answer.intent,
        "confidence": confidence,
        "subject": answer.subject,
        "domain": answer.domain,
        "scope": answer.scope,
        "planned_searches": answer.planned_searches,
        "answer": answer.body,
        "evidence": evidence,
        "gaps": all_gaps,
        "provenance": {
            "route": answer.provenance.route,
            "body": answer.provenance.body_source,
            "judge": answer.provenance.auth,
            "judged": answer.provenance.judged,
            "served": evidence.len(),
            "rungs": answer.provenance.rungs,
            "degraded": answer.provenance.degraded,
            "reranked": answer.provenance.reranked,
            "followup": answer.provenance.followup,
            "interpreted": answer.provenance.interpreted,
            "model": answer.provenance.model.as_ref().map(|model| serde_json::json!({
                "model": model.model,
                "host": model.host,
                "fingerprint": model.fingerprint,
                "sent_chars": model.sent_chars,
                "redacted": model.redacted,
            })),
        },
    })
}
