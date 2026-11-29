//! Answer rendering: Markdown for humans and agents, JSON twin.
//!
//! Both surfaces read the same rows; row-set identity holds by
//! construction. Citations stay `file :: symbol`, never line numbers.

use crate::query::{Gap, gap_line};

use super::evidence::EvidenceItem;
use super::synthesize::ModelAudit;

/// Routing and judge provenance behind one answer.
#[derive(Debug, Clone)]
pub struct Provenance {
    /// How evidence was reached: steer, ladder, card, or abstain.
    pub route: String,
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

/// One-line row detail: signature head, doc head, or edge names.
fn row_detail(item: &EvidenceItem) -> String {
    if let Some(line) = item.signature.lines().next() {
        if !line.trim().is_empty() {
            return line.trim().to_string();
        }
    }
    if let Some(line) = item.doc.lines().next() {
        if !line.trim().is_empty() {
            return line.trim().to_string();
        }
    }
    if !item.callers.is_empty() {
        return format!("called by {}", item.callers.join(", "));
    }
    "(no summary indexed)".to_string()
}

/// Markdown render: answer, citable evidence, gaps, optional provenance.
#[must_use]
pub fn render_markdown(answer: &Answer, trace: bool) -> String {
    let mut out = String::new();
    out.push_str(&format!("# explain: {}\n", answer.query));
    out.push_str(&format!(
        "intent: {} ({:.2}) · domain: {} · scope: {}\n",
        answer.intent, answer.confidence, answer.domain, answer.scope
    ));
    out.push_str("\n## Answer\n\n");
    out.push_str(answer.body.trim());
    out.push('\n');
    if !answer.evidence.is_empty() {
        out.push_str("\n## Evidence\n\n");
        for item in &answer.evidence {
            // Markdown-optimized citation: file plus symbol identity.
            out.push_str(&format!(
                "- `{} :: {}` [freshness: {}]\n",
                item.file,
                item.symbol,
                item.freshness.as_str()
            ));
            out.push_str(&format!("  {}\n", row_detail(item)));
        }
    }
    if !answer.gaps.is_empty() || answer.evidence.iter().any(|item| !item.gaps.is_empty()) {
        out.push_str("\n## Gaps\n\n");
        for gap in &answer.gaps {
            out.push_str(&format!("- {}\n", gap_line(gap)));
        }
        for item in &answer.evidence {
            for gap in &item.gaps {
                out.push_str(&format!("- {}\n", gap_line(gap)));
            }
        }
    }
    if trace {
        let provenance = &answer.provenance;
        out.push_str("\n## Provenance\n\n");
        out.push_str(&format!("- route: {}\n", provenance.route));
        out.push_str(&format!("- judge: {}\n", provenance.auth));
        out.push_str(&format!(
            "- judged: {} of {} served\n",
            provenance.judged,
            answer.evidence.len()
        ));
        if !provenance.rungs.is_empty() {
            out.push_str(&format!("- rungs: {}\n", provenance.rungs.join(", ")));
        }
        if provenance.degraded {
            out.push_str("- degraded: served deterministic order\n");
        }
        match &provenance.model {
            Some(model) => out.push_str(&format!(
                "- model: {}@{} (sent {} chars, redacted: {})\n",
                model.model, model.host, model.sent_chars, model.redacted
            )),
            None => out.push_str("- model: deterministic digest (chat unconfigured or bypassed)\n"),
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
        if !provenance.followup.is_empty() {
            out.push_str(&format!(
                "- followup terms: {}\n",
                provenance.followup.join(", ")
            ));
        }
    }
    out.push_str("\n---\n");
    if answer.scope == "none" {
        out.push_str("Guidance: no evidence met the question; try a symbol name or run `codanna index` on the tree.\n");
    } else {
        out.push_str("Guidance: re-run with --trace for routing and judge provenance.\n");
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
