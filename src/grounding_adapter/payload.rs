//! Typed payload codec: one owner for adapter record payloads.
//!
//! Replaces ad-hoc JSON field reads spread across projection, rank,
//! grounding, docs, source, and live conversions. Payloads stay opaque to
//! `fluent-grounding`; only this codec constructs and reads them.

use crate::cli::commands::explain::docs::DocSection;
use crate::cli::commands::explain::evidence::{EvidenceItem, JudgeMark};
use crate::cli::commands::explain::snippet::{CallSite, SourceSnippet};
use crate::query::Rung;

/// Payload schema version carried in every encoded payload.
pub const PAYLOAD_VERSION: u32 = 1;

/// Typed evidence-row payload: every field adapters need without
/// re-reading native structs at policy time.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EvidencePayload {
    /// Schema version.
    pub v: u32,
    /// Workspace-relative file path.
    pub file: String,
    /// Symbol name.
    pub symbol: String,
    /// Stable symbol identity (numeric; sort key is zero-padded).
    pub symbol_id: u32,
    /// Definition start line.
    pub start_line: u32,
    /// Symbol kind label.
    pub kind: String,
    /// Truncated signature.
    pub signature: String,
    /// Truncated doc head.
    pub doc: String,
    /// Full excerpt served to judges/prompts.
    pub excerpt: String,
    /// Retrieval standing (audit only, never ranks).
    pub fused_standing: u16,
    /// Caller names.
    pub callers: Vec<String>,
    /// Callee names.
    pub callees: Vec<String>,
    /// Recall legs that voted for this row.
    pub recall_rungs: Vec<String>,
    /// Incoming-Implements lane arrival.
    pub implements_arrival: bool,
    /// Advisory judge mark.
    pub judge: Option<JudgePayload>,
    /// Capability domain tag.
    pub domain: Option<String>,
    /// Optional vector score for margin checks.
    pub vector_score: Option<f32>,
    /// Usage call sites.
    pub usage: Vec<CallSitePayload>,
    /// Own-source snippet.
    pub snippet: Option<SnippetPayload>,
}

/// Advisory judge mark carried in the payload.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct JudgePayload {
    /// `relevant`, `partial`, `irrelevant`, or `unjudged`.
    pub label: String,
    /// Distribution mass: self-doubt display only.
    pub confidence: f32,
    /// How the row was judged.
    pub rung: String,
}

/// Usage call site carried in the payload.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CallSitePayload {
    /// Workspace-relative file path.
    pub file: String,
    /// Enclosing symbol.
    pub symbol: String,
    /// 1-indexed line.
    pub line: u32,
    /// Source line text.
    pub text: String,
}

/// Own-source snippet carried in the payload.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SnippetPayload {
    /// Snippet text.
    pub text: String,
    /// 1-indexed start line.
    pub start_line: u32,
    /// 1-indexed end line.
    pub end_line: u32,
    /// Highlight spans.
    pub spans: Vec<(u32, u32)>,
    /// Total file lines.
    pub total_lines: u32,
    /// Snippet was truncated.
    pub truncated: bool,
    /// Snippet was re-anchored.
    pub reanchored: bool,
    /// Snippet focused on the query.
    pub focused: bool,
}

/// Typed doc payload.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DocPayload {
    /// Schema version.
    pub v: u32,
    /// Workspace-relative file path.
    pub file: String,
    /// Section heading.
    pub heading: String,
    /// 1-indexed start line.
    pub start_line: u32,
    /// 1-indexed end line.
    pub end_line: u32,
    /// Total section lines.
    pub total_lines: u32,
    /// Scored coverage atoms.
    pub coverage: usize,
    /// Heading matched a query atom.
    pub heading_hit: bool,
    /// Heading focus weight.
    pub heading_focus: f32,
    /// Verified against the store leg.
    pub store_verified: bool,
    /// Section was truncated.
    pub truncated: bool,
}

/// One conversion API for adapter payloads.
pub struct CodannaPayloadCodec;

impl CodannaPayloadCodec {
    /// Encode one evidence row.
    #[must_use]
    pub fn encode_item(item: &EvidenceItem) -> serde_json::Value {
        let payload = EvidencePayload {
            v: PAYLOAD_VERSION,
            file: item.file.clone(),
            symbol: item.symbol.clone(),
            symbol_id: item.symbol_id,
            start_line: item.start_line,
            kind: item.kind.clone(),
            signature: item.signature.clone(),
            doc: item.doc.clone(),
            excerpt: item.excerpt.clone(),
            fused_standing: item.fused_standing,
            callers: item.callers.clone(),
            callees: item.callees.clone(),
            recall_rungs: item
                .recall_rungs
                .iter()
                .map(|rung| format!("{rung:?}"))
                .collect(),
            implements_arrival: item.implements_arrival,
            judge: item.judge.as_ref().map(|mark| JudgePayload {
                label: mark.label.clone(),
                confidence: mark.confidence,
                rung: mark.rung.clone(),
            }),
            domain: item.domain.clone(),
            vector_score: None,
            usage: item
                .usage
                .iter()
                .map(|site| CallSitePayload {
                    file: site.file.clone(),
                    symbol: site.symbol.clone(),
                    line: site.line,
                    text: site.text.clone(),
                })
                .collect(),
            snippet: item.snippet.as_ref().map(|snippet| SnippetPayload {
                text: snippet.text.clone(),
                start_line: snippet.start_line,
                end_line: snippet.end_line,
                spans: snippet.spans.clone(),
                total_lines: snippet.total_lines,
                truncated: snippet.truncated,
                reanchored: snippet.reanchored,
                focused: snippet.focused,
            }),
        };
        serde_json::to_value(&payload).unwrap_or(serde_json::Value::Null)
    }

    /// Decode one evidence payload; `None` on version/type mismatch.
    #[must_use]
    pub fn decode_item(value: &serde_json::Value) -> Option<EvidencePayload> {
        let payload: EvidencePayload = serde_json::from_value(value.clone()).ok()?;
        if payload.v != PAYLOAD_VERSION {
            return None;
        }
        Some(payload)
    }

    /// Encode one doc section.
    #[must_use]
    pub fn encode_doc(section: &DocSection) -> serde_json::Value {
        let payload = DocPayload {
            v: PAYLOAD_VERSION,
            file: section.file.clone(),
            heading: section.heading.clone(),
            start_line: section.start_line,
            end_line: section.end_line,
            total_lines: section.total_lines,
            coverage: section.coverage,
            heading_hit: section.heading_hit,
            heading_focus: section.heading_focus,
            store_verified: section.store_verified,
            truncated: section.truncated,
        };
        serde_json::to_value(&payload).unwrap_or(serde_json::Value::Null)
    }

    /// Decode one doc payload; `None` on version/type mismatch.
    #[must_use]
    pub fn decode_doc(value: &serde_json::Value) -> Option<DocPayload> {
        let payload: DocPayload = serde_json::from_value(value.clone()).ok()?;
        if payload.v != PAYLOAD_VERSION {
            return None;
        }
        Some(payload)
    }

    /// Effective judge label for one generic record: the last `relevance`
    /// advisory wins (mirroring native overwrite-on-rejudge); otherwise the
    /// payload snapshot mark. Returns `None` when unjudged.
    #[must_use]
    pub fn effective_judge_label(record: &fluent_grounding::grounded::EvidenceRecord) -> Option<String> {
        if let Some(mark) = record
            .advisories
            .iter()
            .rev()
            .find(|mark| mark.kind == "relevance")
        {
            return Some(mark.label.clone());
        }
        Self::decode_item(&record.payload).and_then(|payload| {
            payload.judge.map(|mark| mark.label.clone()).filter(|label| {
                matches!(label.as_str(), "relevant" | "partial" | "irrelevant")
            })
        })
    }
    /// Canonical content key for one payload (mirrors native identity).
    #[must_use]
    pub fn content_key_for_payload(payload: &EvidencePayload) -> String {
        format!(
            "{}::{}::{}::{}::{}::{}",
            payload.file,
            payload.symbol,
            payload.kind,
            payload.start_line,
            payload.signature,
            payload.doc
        )
    }

    /// Deterministic sortable evidence id: path plus zero-padded numeric
    /// symbol id so generic reconcile chooses the same survivor as native
    /// collapse (lowest numeric id, not lexicographic `10 < 2`).
    #[must_use]
    pub fn evidence_id(file: &str, symbol_id: u32) -> String {
        format!("{file}:{symbol_id:010}")
    }

    /// Rebuild the native row ranking needs: payload fields plus the
    /// effective judge mark (last relevance advisory wins, else the payload
    /// snapshot mark), mirroring native overwrite-on-rejudge so the
    /// trailing advisory tier reads judged marks.
    #[must_use]
    pub fn item_for_rank(record: &fluent_grounding::grounded::EvidenceRecord) -> EvidenceItem {
        let Some(payload) = Self::decode_item(&record.payload) else {
            return Self::item_for_policy(
                &EvidencePayload {
                    v: PAYLOAD_VERSION,
                    file: String::new(),
                    symbol: record.title.clone().unwrap_or_default(),
                    symbol_id: 0,
                    start_line: 0,
                    kind: String::new(),
                    signature: String::new(),
                    doc: String::new(),
                    excerpt: record.text.clone(),
                    fused_standing: 0,
                    callers: Vec::new(),
                    callees: Vec::new(),
                    recall_rungs: Vec::new(),
                    implements_arrival: false,
                    judge: None,
                    domain: None,
                    vector_score: None,
                    usage: Vec::new(),
                    snippet: None,
                },
                &record.text,
            );
        };
        let mut item = Self::item_for_policy(&payload, &record.text);
        if let Some(advisory) = record
            .advisories
            .iter()
            .rev()
            .find(|mark| mark.kind == "relevance")
        {
            item.judge = Some(JudgeMark {
                label: advisory.label.clone(),
                confidence: advisory.confidence.unwrap_or(0.0) as f32,
                rung: advisory
                    .rung
                    .clone()
                    .unwrap_or_else(|| "judged".to_string()),
            });
        }
        item.fused_standing = payload.fused_standing;
        item.recall_rungs = payload
            .recall_rungs
            .iter()
            .filter_map(|s| match s.as_str() {
                "Precise" => Some(Rung::Precise),
                "Phrase" => Some(Rung::Phrase),
                "Vector" => Some(Rung::Vector),
                _ => None,
            })
            .collect();
        item
    }

    /// Rebuild the native row a policy needs from a payload.
    #[must_use]
    pub fn item_for_policy(
        payload: &EvidencePayload,
        record_text: &str,
    ) -> EvidenceItem {
        EvidenceItem {
            file: payload.file.clone(),
            symbol: payload.symbol.clone(),
            symbol_id: payload.symbol_id,
            start_line: payload.start_line,
            kind: payload.kind.clone(),
            signature: payload.signature.clone(),
            doc: payload.doc.clone(),
            callers: payload.callers.clone(),
            callees: payload.callees.clone(),
            gaps: Vec::new(),
            freshness: crate::query::Freshness::Fresh,
            judge: payload.judge.as_ref().map(|mark| JudgeMark {
                label: mark.label.clone(),
                confidence: mark.confidence,
                rung: mark.rung.clone(),
            }),
            domain: payload.domain.clone(),
            excerpt: record_text.to_string(),
            recall_rungs: Vec::new(),
            implements_arrival: payload.implements_arrival,
            fused_standing: 0,
            snippet: payload.snippet.as_ref().map(|snippet| SourceSnippet {
                text: snippet.text.clone(),
                start_line: snippet.start_line,
                end_line: snippet.end_line,
                spans: snippet.spans.clone(),
                total_lines: snippet.total_lines,
                truncated: snippet.truncated,
                reanchored: snippet.reanchored,
                focused: snippet.focused,
            }),
            usage: payload
                .usage
                .iter()
                .map(|site| CallSite {
                    file: site.file.clone(),
                    symbol: site.symbol.clone(),
                    line: site.line,
                    text: site.text.clone(),
                })
                .collect(),
        }
    }
}
