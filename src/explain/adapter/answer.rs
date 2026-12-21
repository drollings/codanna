//! Answer projection: generic answer plus context to the native twin.
//!
//! One mapping home: generic records/docs via the typed codec, route and
//! presentation facts from the request context, gaps through the gap
//! codec. Never recomputes substantiation, grounding, ranking, collapse,
//! or retrieval; never dials. Renders through the existing
//! `render_answer_json`/`render_markdown` twins.

use crate::explain::adapter::context::RequestContext;
use crate::explain::adapter::gaps;
use crate::explain::adapter::payload::CodannaPayloadCodec;
use crate::query::Intent;

/// Reconstruct one native `EvidenceItem` from a generic record.
///
/// Judge prefers the generic advisory (live judgment) and falls back to
/// the payload mark (snapshot path).
#[must_use]
pub fn evidence_item_from_record(
    record: &fluent_grounding::grounded::EvidenceRecord,
) -> crate::explain::evidence::EvidenceItem {
    // One typed payload owner with the effective judge mark (advisory
    // last-wins, else payload snapshot); row gaps, freshness, standing,
    // and recall rungs ride the generic record. Rows the judgment stage
    // never saw render as unjudged/deterministic, mirroring the native
    // disabled-gate marks; no verdict is invented.
    let mut item = CodannaPayloadCodec::item_for_rank(record);
    if item.judge.is_none() {
        item.judge = Some(crate::explain::evidence::JudgeMark {
            label: "unjudged".to_string(),
            confidence: 0.0,
            rung: "deterministic".to_string(),
        });
    }
    item.gaps = record
        .gaps
        .iter()
        .map(|gap| crate::query::Gap {
            kind: gap.kind.as_str().to_string(),
            detail: gap.detail.clone(),
        })
        .collect();
    item.freshness = match record.freshness {
        fluent_grounding::grounded::Freshness::Fresh => crate::query::Freshness::Fresh,
        fluent_grounding::grounded::Freshness::Stale => crate::query::Freshness::Stale,
        fluent_grounding::grounded::Freshness::Unverified => crate::query::Freshness::Unverified,
    };
    item
}

/// Reconstruct one native `DocSection` from a generic doc record.
#[must_use]
pub fn doc_section_from_record(
    doc: &fluent_grounding::grounded::DocRecord,
) -> crate::explain::docs::DocSection {
    if let Some(payload) = CodannaPayloadCodec::decode_doc(&doc.payload) {
        return crate::explain::docs::DocSection {
            file: payload.file,
            heading: payload.heading,
            start_line: payload.start_line,
            end_line: payload.end_line,
            total_lines: payload.total_lines,
            text: doc.text.clone(),
            truncated: doc.truncated,
            coverage: payload.coverage,
            heading_hit: payload.heading_hit,
            heading_focus: payload.heading_focus,
            store_verified: payload.store_verified,
        };
    }
    crate::explain::docs::DocSection {
        file: String::new(),
        heading: String::new(),
        start_line: 0,
        end_line: 0,
        total_lines: 0,
        text: doc.text.clone(),
        truncated: doc.truncated,
        coverage: 0,
        heading_hit: false,
        heading_focus: 0.0,
        store_verified: false,
    }
}

/// Map a generic answer plus request context onto the native `Answer`.
///
/// Reuses `render_answer_json`/`render_markdown` for byte parity. Route,
/// body source, and provenance facts come from the generic answer and
/// the context; judge authority and card/route facts come from the
/// context (populated by retrieval/planner, never recomputed here).
/// Final serving scope: mirrors the native tail, which re-derives scope
/// from the served set after ordering and trimming. Resolution earns
/// `single-symbol` only when one row actually serves; orientation pools
/// stay project-scoped; card pools keep their project scope.
#[must_use]
pub fn final_scope(
    intent: crate::query::Intent,
    head_scope: &str,
    card_present: bool,
    served: usize,
) -> String {
    if matches!(head_scope, "file" | "document") {
        return head_scope.to_string();
    }
    if card_present || (intent == crate::query::Intent::Orientation && head_scope == "project") {
        return "project".to_string();
    }
    if served == 0 {
        return "none".to_string();
    }
    if head_scope == "single-symbol" && served == 1 {
        return "single-symbol".to_string();
    }
    "multi-symbol".to_string()
}

#[must_use]
pub fn map_answer(
    answer: &fluent_grounding::grounded::GroundedAnswer,
    context: &RequestContext,
    planned: &crate::explain::plan::ExplainPlan,
) -> crate::explain::render::Answer {
    use crate::explain::render as native_render;
    let evidence_items: Vec<_> = answer
        .records
        .iter()
        .map(evidence_item_from_record)
        .collect();
    let mut docs: Vec<_> = answer.docs.iter().map(doc_section_from_record).collect();
    // Native presentation filters over served docs: doc-led answers and
    // the docs-only path render only task-qualified sections.
    let doc_terms = crate::explain::docs::required_terms(&planned.query);
    let empty_pool =
        answer.records.is_empty() && context.card_text.is_none() && context.scope != "document";
    if empty_pool {
        let qualified: Vec<_> = docs
            .iter()
            .filter(|section| crate::explain::docs::qualifies(section, &doc_terms))
            .cloned()
            .collect();
        if crate::explain::docs::select_answer(&docs, &doc_terms).is_some() {
            docs = qualified;
        }
    }
    // Doc-led answers render only task-qualified sections, mirroring the
    // native composition filter over the same served state.
    let doc_leads = crate::explain::docs::select_answer(&docs, &doc_terms).is_some()
        && !context.list_only
        && context.scope != "document"
        && context.scope != "file"
        && context.scope != "single-symbol"
        && context.intent != Intent::CallerSeeking
        && context.intent != Intent::Exact;
    if doc_leads {
        docs.retain(|section| crate::explain::docs::qualifies(section, &doc_terms));
    }
    let gaps = gaps::to_native_gaps(&answer.gaps);
    // Final serving scope mirrors the native tail, which re-derives scope
    // from the served set after ordering and trimming.
    let scope = final_scope(
        context.intent,
        &context.scope,
        context.card_text.is_some(),
        answer.records.len(),
    );
    let route = if scope == "document" {
        "document path".to_string()
    } else if scope == "file" {
        "file scope".to_string()
    } else if scope == "project" || context.card_text.is_some() {
        "card".to_string()
    } else if answer.records.is_empty() {
        "abstain".to_string()
    } else if context.list_only {
        "ambiguity-list".to_string()
    } else if let Some(rung) = &context.recall_rung {
        format!("ladder recall ({rung})")
    } else if scope == "single-symbol" {
        "steer single-symbol".to_string()
    } else {
        "steer multi-symbol".to_string()
    };
    let model =
        answer
            .provenance
            .model
            .as_ref()
            .map(|audit| crate::explain::synthesize::ModelAudit {
                model: audit.model.clone(),
                host: audit.host.clone(),
                fingerprint: audit.fingerprint.clone(),
                sent_chars: audit.sent_chars,
                redacted: audit.redacted,
            });
    let mut row_labels = std::collections::BTreeMap::new();
    for (label, count) in &answer.provenance.row_labels {
        row_labels.insert(label.clone(), *count);
    }
    // File listings serve unjudged rows with no marks, mirroring the
    // native file-scope judge skip (the deterministic unjudged default
    // applies everywhere else).
    let mut evidence_items = evidence_items;
    if context.scope == "file" {
        for item in &mut evidence_items {
            item.judge = None;
        }
    }
    // Shadow posture, normalized: the adapter never consults a calibration
    // registry, so a served judgment batch is keep-all advisory by
    // construction. Native prints its registry reason here; the adapter
    // has no registry by design, and the deterministic label would
    // otherwise claim no judging happened.
    let auth = if answer.provenance.judgments.is_empty() {
        context.auth.clone()
    } else {
        "shadow: advisory keep-all, no drops".to_string()
    };
    // Served doc citations extend the recall answer keys, mirroring the
    // native tail (cleared docs never reach this pool).
    let mut answer_keys = context.answer_keys.clone();
    answer_keys.extend(docs.iter().map(|doc| doc.citation()));
    let native_substantiation = match &answer.provenance.substantiation {
        fluent_grounding::grounded::Substantiation::Grounded => {
            native_render::Substantiation::Grounded
        }
        fluent_grounding::grounded::Substantiation::DocsOnly => {
            native_render::Substantiation::DocsOnly
        }
        fluent_grounding::grounded::Substantiation::Ungrounded { reasons } => {
            native_render::Substantiation::Ungrounded {
                reasons: reasons.clone(),
            }
        }
    };
    crate::explain::render::Answer {
        investigation: Default::default(),
        query: planned.query.clone(),
        intent: planned.intent.clone(),
        confidence: planned.confidence,
        subject: planned.subject.clone(),
        terms: crate::explain::evidence::order_terms_original(&planned.query),
        domain: context.domain.clone(),
        scope,
        // Advertised searches, not dispatch operations: the native answer
        // renders the intent's serving table (the plan twin keeps the
        // file-scope dispatch label where it belongs).
        planned_searches: crate::explain::planned_searches(context.intent)
            .into_iter()
            .map(str::to_string)
            .collect(),
        body: answer.body.clone(),
        evidence: evidence_items,
        docs,
        gaps,
        provenance: crate::explain::render::Provenance {
            route,
            body_source: answer.provenance.body_source.as_str().to_string(),
            auth,
            judged: answer.provenance.judgments.len(),
            rungs: answer.provenance.rungs.clone(),
            degraded: answer.provenance.degraded,
            model,
            reranked: answer.provenance.reranked,
            followup: answer.provenance.followup_terms.clone(),
            interpreted: answer.provenance.interpreted,
            doctrine: crate::explain::render::DoctrineProvenance {
                abstained: answer.provenance.grounding.abstained,
                reasons: answer.provenance.grounding.reasons.clone(),
            },
            row_labels,
            substantiation: native_substantiation,
        },
    }
}

/// Capability notes for the generic path, mirroring the native channel.
///
/// Same probes (constructors only, no network), same lines, same order:
/// missing chat/decision legs, degraded judging, declined choice, and the
/// endpoints line. `judgment_degraded` is judgment-specific (any
/// degraded judgment audit), matching the native flag's meaning; the
/// choice signal comes from the adapter's declined gap. Native and
/// generic twins name the same capability facts.
#[must_use]
pub fn capability_notes(
    config: &crate::config::Settings,
    judgment_degraded: bool,
    choice_declined: bool,
    no_chat: bool,
) -> Vec<String> {
    if no_chat {
        return Vec::new();
    }
    let mut model_faults = Vec::new();
    let chat_usable = crate::explain::synthesize::chat_usable(config);
    let decision = &config.models.decision;
    let decision_usable = decision.enabled
        && decision.validate().is_ok()
        && crate::decision::backend_for(crate::decision::ModelRole::Decision, config).is_some();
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
    if judgment_degraded {
        model_faults.push("decision judging degraded (no usable verdicts)".to_string());
    }
    if choice_declined {
        model_faults.push("decision choice declined to choose".to_string());
    }
    if model_faults.is_empty() {
        return Vec::new();
    }
    let mut notes = vec!["Note: explain answered without full model capability:".to_string()];
    for fault in &model_faults {
        notes.push(format!("  - {fault}"));
    }
    let chat = &config.models.chat;
    notes.push(format!(
        "Endpoints: chat {} model '{}' | decision {} model '{}'. Order and body follow the deterministic path.",
        chat.base_url, chat.model, decision.base_url, decision.model
    ));
    notes
}
///
/// Reproduces the native `compose` no-synthesis matrix over decoded
/// served state: project card, file listing, doc-led excerpt,
/// Adapter fallback-body policy preserving legacy wording.
///
/// Reproduces the native `compose` no-synthesis matrix over decoded
/// served state: project card, file listing, doc-lead excerpt,
/// docs-carry abstention line, unanswered refusal line, else the
/// deterministic digest. Emits `synthesis-withheld` when chat was
/// available but the pool is unsubstantiated, and `chat-unconfigured`
/// when chat is unavailable on an eligible route — exactly the native
/// synthesis gate outcomes. Presentation facts (scope, list, card,
/// no-chat) are owned per request; no dials, no retrieval.
pub struct CodannaFallbackBodyPolicy {
    /// Serving scope label at retrieval time.
    pub scope: String,
    /// Ambiguity lists candidates instead of composing prose.
    pub list_only: bool,
    /// Rendered project card for orientation answers.
    pub card_text: Option<String>,
    /// Whether `--no-chat` was passed.
    pub no_chat: bool,
}

impl CodannaFallbackBodyPolicy {
    /// Build from the request context (presentation facts only).
    #[must_use]
    pub fn from_context(context: &RequestContext) -> Self {
        Self {
            scope: context.scope.clone(),
            list_only: context.list_only,
            card_text: context.card_text.clone(),
            no_chat: context.no_chat,
        }
    }
}

impl fluent_grounding::grounded::FallbackBodyPolicy for CodannaFallbackBodyPolicy {
    fn fallback_body(
        &self,
        input: fluent_grounding::grounded::FallbackBodyInput<'_>,
    ) -> fluent_grounding::grounded::FallbackBody {
        use crate::explain::{docs, evidence, synthesize};
        // Decoded served state with effective judge marks (advisory
        // last-wins, else payload snapshot), so coverage/dismissal read
        // the same verdicts the stages saw.
        let items: Vec<evidence::EvidenceItem> = input
            .records
            .iter()
            .map(evidence_item_from_record)
            .collect();
        let doc_sections: Vec<docs::DocSection> =
            input.docs.iter().map(doc_section_from_record).collect();
        let terms = evidence::order_terms(&input.plan.query);
        let doc_terms = docs::required_terms(&input.plan.query);
        let scope = final_scope(
            crate::query::classify(&input.plan.query).intent,
            &self.scope,
            self.card_text.is_some(),
            items.len(),
        );
        let list_only = self.list_only;
        let intent_label = input.plan.route.as_str();
        let caller_route = intent_label == Intent::CallerSeeking.label();
        let exact_route = intent_label == Intent::Exact.label();
        let qualified_doc = if self.card_text.is_none() {
            docs::select_answer(&doc_sections, &doc_terms).cloned()
        } else {
            None
        };
        if scope == "document" && !doc_sections.is_empty() {
            return fallback(
                format!(
                    "Showing {} live documentation section(s) from `{}`.",
                    doc_sections.len(),
                    doc_sections[0].file
                ),
                fluent_grounding::grounded::BodySource::deterministic_digest(),
            );
        }
        // Empty pool without a card: doc-only excerpt or abstention.
        if items.is_empty() && self.card_text.is_none() {
            match qualified_doc.as_ref() {
                Some(doc) if input.chat_available => {
                    let qualified: Vec<_> = doc_sections
                        .iter()
                        .filter(|section| docs::qualifies(section, &doc_terms))
                        .cloned()
                        .collect();
                    if qualified.is_empty() {
                        return fallback(
                            "No evidence met this question.".to_string(),
                            fluent_grounding::grounded::BodySource::abstained(),
                        );
                    }
                    return fallback(
                        docs::digest_excerpt(doc),
                        fluent_grounding::grounded::BodySource::deterministic_excerpt(),
                    );
                }
                Some(doc) => {
                    return fallback(
                        docs::digest_excerpt(doc),
                        fluent_grounding::grounded::BodySource::deterministic_excerpt(),
                    );
                }
                None => {
                    return fallback(
                        "No evidence met this question.".to_string(),
                        fluent_grounding::grounded::BodySource::abstained(),
                    );
                }
            }
        }
        let doc_leads = qualified_doc.is_some()
            && !list_only
            && scope != "file"
            && scope != "single-symbol"
            && !caller_route
            && !exact_route;
        let structural = list_only || caller_route;
        let digest_rows: Vec<evidence::EvidenceItem> = items
            .iter()
            .enumerate()
            .filter(|(index, item)| {
                structural || *index == 0 || evidence::worth_serving(item, &terms)
            })
            .map(|(_, item)| item.clone())
            .collect();
        let digest_rows: Vec<evidence::EvidenceItem> = if caller_route {
            let shown: Vec<(&str, &str)> = items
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
        let docs_carry = doc_sections
            .first()
            .is_some_and(|doc| docs::qualifies(doc, &doc_terms))
            || (!doc_sections.is_empty()
                && !items
                    .iter()
                    .any(|item| evidence::coverage_of(item, &terms) > 0));
        let unanswered = match input.substantiation {
            fluent_grounding::grounded::Substantiation::Ungrounded { reasons } => {
                Some(if input.doctrine_abstained {
                    "Grounding did not substantiate the question; the indexed rows below are leads."
                } else if reasons
                    .iter()
                    .any(|reason| reason == "no served row was judged relevant")
                {
                    "No served row was judged relevant; the indexed rows below are leads."
                } else {
                    "The available evidence is insufficient to confirm an answer."
                })
            }
            _ => None,
        };
        let body_and_source = match self.card_text.clone() {
            Some(card) => (
                card,
                fluent_grounding::grounded::BodySource::from("project card"),
            ),
            None if scope == "file" => (
                synthesize::file_digest(&items),
                fluent_grounding::grounded::BodySource::deterministic_digest(),
            ),
            None if doc_leads => (
                qualified_doc
                    .as_ref()
                    .map(docs::digest_excerpt)
                    .unwrap_or_default(),
                fluent_grounding::grounded::BodySource::deterministic_excerpt(),
            ),
            None if docs_carry => (
                "No code row grounds the question; the documentation sections below answer this."
                    .to_string(),
                fluent_grounding::grounded::BodySource::deterministic_digest(),
            ),
            None if unanswered.is_some() => (
                format!(
                    "{}\n\n{}",
                    unanswered.unwrap_or_default(),
                    synthesize::deterministic_digest(&digest_rows)
                ),
                fluent_grounding::grounded::BodySource::deterministic_digest(),
            ),
            None => (
                synthesize::deterministic_digest(&digest_rows),
                fluent_grounding::grounded::BodySource::deterministic_digest(),
            ),
        };
        // Chat was available but the pool is unsubstantiated: name the
        // withheld prose exactly like the native synthesis gate. Chat
        // unavailable on an eligible route names the unconfigured leg
        // instead, mirroring native `synthesize` byte for byte. Rows that
        // share no term with the question are withheld from the model;
        // the native compose path counts that hiding as a truncation gap.
        let mut gaps = Vec::new();
        let prompt_kept = items
            .iter()
            .filter(|item| {
                structural
                    || (evidence::worth_serving(item, &terms) && !evidence::is_dismissed(item))
            })
            .count();
        let hidden = if doc_leads {
            0
        } else {
            items.len().saturating_sub(prompt_kept)
        };
        if hidden > 0 {
            gaps.push(fluent_grounding::grounded::Gap::new(
                fluent_grounding::grounded::GapKind::TRUNCATED,
                format!(
                    "{hidden} candidate row(s) share no term with the question; not shown to the model"
                ),
            ));
        }
        if input.chat_available
            && self.card_text.is_none()
            && matches!(
                input.substantiation,
                fluent_grounding::grounded::Substantiation::Ungrounded { .. }
            )
        {
            let detail = match input.substantiation {
                fluent_grounding::grounded::Substantiation::Ungrounded { reasons }
                    if !reasons.is_empty() =>
                {
                    format!("{}; prose withheld, digest served", reasons.join("; "))
                }
                _ => "no served row was judged relevant; prose withheld, digest served".to_string(),
            };
            gaps.push(fluent_grounding::grounded::Gap::new(
                fluent_grounding::grounded::GapKind::new("synthesis-withheld"),
                detail,
            ));
        }
        let eligible = !self.list_only
            && self.scope != "file"
            && input.plan.route.as_str() != crate::query::Intent::CallerSeeking.label();
        if !input.chat_available && !self.no_chat && eligible {
            gaps.push(fluent_grounding::grounded::Gap::new(
                fluent_grounding::grounded::GapKind::new("chat-unconfigured"),
                "no [models.chat] endpoint; answering from deterministic digest",
            ));
        }
        fluent_grounding::grounded::FallbackBody {
            body: body_and_source.0,
            source: body_and_source.1,
            gaps,
        }
    }
}

fn fallback(
    body: String,
    source: fluent_grounding::grounded::BodySource,
) -> fluent_grounding::grounded::FallbackBody {
    fluent_grounding::grounded::FallbackBody {
        body,
        source,
        gaps: Vec::new(),
    }
}
