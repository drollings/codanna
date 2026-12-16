//! Adapter post-order refiner: bounded hydration of served rows.
//!
//! Runs the shared native enrichment (`enrich_top_edges`,
//! `enrich_sources`) over the ordered/trimmed survivors only, through the
//! generic refiner seam. Preserves id/order/citation/content-key lockstep:
//! only edges, usage, and own-source snippets are hydrated. No judgment,
//! no ranking, no trimming, no dials, no writes.

use std::sync::Arc;

use crate::grounding_adapter::payload::{
    CallSitePayload, CodannaPayloadCodec, SnippetPayload,
};

/// Bounded hydration of served top rows over the live index.
///
/// Native parity note: file listings and ambiguity lists serve
/// unhydrated (the tail skips enrichment there by scope), so the
/// refiner hydrates only when constructed with `enrich`.
pub struct CodannaRefiner {
    facade: Arc<crate::indexing::IndexFacade>,
    settings: Arc<crate::config::Settings>,
    terms: Vec<String>,
    enrich: bool,
}

impl CodannaRefiner {
    /// Build over the serving facade, settings snapshot, and ordering terms.
    /// `enrich` mirrors the native tail gate (no file listings, no
    /// ambiguity lists).
    #[must_use]
    pub fn new(
        facade: Arc<crate::indexing::IndexFacade>,
        settings: Arc<crate::config::Settings>,
        terms: Vec<String>,
        enrich: bool,
    ) -> Self {
        Self {
            facade,
            settings,
            terms,
            enrich,
        }
    }
}

impl fluent_grounding::grounded::EvidenceRefiner for CodannaRefiner {
    fn refine<'a>(
        &'a self,
        input: fluent_grounding::grounded::RefineInput<'a>,
    ) -> fluent_grounding::grounded::RefineFuture<'a> {
        // Decode once; enrich the native rows with the shared bounded
        // helpers; write back only the hydrated fields so identity,
        // standing, rungs, marks, and scores survive byte-identically.
        let mut enriched: Vec<(usize, crate::cli::commands::explain::evidence::EvidenceItem)> =
            Vec::with_capacity(input.records.len());
        for (index, record) in input.records.iter().enumerate() {
            let Some(payload) = CodannaPayloadCodec::decode_item(&record.payload) else {
                continue;
            };
            enriched.push((index, CodannaPayloadCodec::item_for_policy(&payload, &record.text)));
        }
        let mut items: Vec<crate::cli::commands::explain::evidence::EvidenceItem> =
            enriched.iter().map(|(_, item)| item.clone()).collect();
        if self.enrich {
            crate::cli::commands::explain::evidence::enrich_top_edges(&self.facade, &mut items);
            crate::cli::commands::explain::evidence::enrich_sources(
                &self.facade,
                &self.settings,
                &mut items,
                &self.terms,
            );
        }
        let mut records = input.records.to_vec();
        for ((index, _), item) in enriched.iter().zip(items.iter()) {
            let Some(mut payload) = CodannaPayloadCodec::decode_item(&records[*index].payload)
            else {
                continue;
            };
            payload.callers = item.callers.clone();
            payload.callees = item.callees.clone();
            payload.usage = item
                .usage
                .iter()
                .map(|site| CallSitePayload {
                    file: site.file.clone(),
                    symbol: site.symbol.clone(),
                    line: site.line,
                    text: site.text.clone(),
                })
                .collect();
            payload.snippet = item.snippet.as_ref().map(|snippet| SnippetPayload {
                text: snippet.text.clone(),
                start_line: snippet.start_line,
                end_line: snippet.end_line,
                spans: snippet.spans.clone(),
                total_lines: snippet.total_lines,
                truncated: snippet.truncated,
                reanchored: snippet.reanchored,
                focused: snippet.focused,
            });
            records[*index].payload =
                serde_json::to_value(&payload).unwrap_or(records[*index].payload.clone());
        }
        Box::pin(async move {
            Ok(fluent_grounding::grounded::RefineOutcome {
                records,
                gaps: Vec::new(),
                degraded: false,
            })
        })
    }
}
