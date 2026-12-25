//! Adapter post-order refinement: bounded payload hydration of served rows.

use std::sync::Arc;

use crate::explain::adapter::payload::{CallSitePayload, CodannaPayloadCodec, SnippetPayload};

/// Bounded hydration of served top rows over the live index.
///
/// Native parity note: file listings and ambiguity lists serve
/// unhydrated, so refinement hydrates only when constructed with
/// `enrich`.
pub struct CodannaRefiner {
    facade: Arc<crate::indexing::IndexFacade>,
    settings: Arc<crate::config::Settings>,
    terms: Vec<String>,
    enrich: bool,
    service: Option<Arc<crate::explain::ExplainService>>,
}

impl CodannaRefiner {
    /// Build over the serving facade, settings snapshot, and ordering terms.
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
            service: None,
        }
    }

    /// Route blocking hydration through the shared explain admission.
    #[must_use]
    pub fn with_service(mut self, service: Arc<crate::explain::ExplainService>) -> Self {
        self.service = Some(service);
        self
    }
}

fn hydrate_payloads(
    facade: &crate::indexing::IndexFacade,
    settings: &crate::config::Settings,
    terms: &[String],
    records: &[fluent_grounding::grounded::EvidenceRecord],
) -> Vec<fluent_grounding::grounded::EnrichmentPatch> {
    let mut decoded: Vec<(usize, crate::explain::adapter::payload::EvidencePayload)> =
        Vec::with_capacity(records.len());
    let mut items = Vec::with_capacity(records.len());
    for (index, record) in records.iter().enumerate() {
        let Some(payload) = CodannaPayloadCodec::decode_item(&record.payload) else {
            continue;
        };
        let item = CodannaPayloadCodec::item_for_policy(&payload, &record.text);
        decoded.push((index, payload));
        items.push(item);
    }
    let enrich_limit = if settings.recall.enrich_all_edges {
        usize::MAX
    } else {
        crate::explain::evidence::EXPLAIN_ENRICH_ROWS
    };
    for item in items.iter_mut().take(enrich_limit) {
        crate::explain::evidence::enrich_item_edges(facade, item);
    }
    crate::explain::evidence::enrich_sources(facade, settings, &mut items, terms);
    let mut patches = Vec::with_capacity(decoded.len());
    for ((index, mut payload), item) in decoded.into_iter().zip(items) {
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
        if let Ok(value) = serde_json::to_value(&payload) {
            patches.push(fluent_grounding::grounded::EnrichmentPatch {
                id: records[index].id.clone(),
                payload: value,
            });
        }
    }
    patches
}

impl fluent_grounding::grounded::EvidenceRefiner for CodannaRefiner {
    fn refine<'a>(
        &'a self,
        input: fluent_grounding::grounded::RefineInput<'a>,
    ) -> fluent_grounding::grounded::RefineFuture<'a> {
        let patches = if self.enrich {
            hydrate_payloads(&self.facade, &self.settings, &self.terms, input.records)
        } else {
            Vec::new()
        };
        let mut records = input.records.to_vec();
        for patch in patches {
            if let Some(record) = records.iter_mut().find(|record| record.id == patch.id) {
                record.payload = patch.payload;
            }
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

impl fluent_grounding::grounded::EvidenceEnricher for CodannaRefiner {
    fn enrich<'a>(
        &'a self,
        input: fluent_grounding::grounded::RefineInput<'a>,
    ) -> fluent_grounding::grounded::EnrichmentFuture<'a> {
        if !self.enrich {
            return Box::pin(async {
                Ok(fluent_grounding::grounded::EnrichmentOutcome::default())
            });
        }
        let records = input.records.to_vec();
        let facade = Arc::clone(&self.facade);
        let settings = Arc::clone(&self.settings);
        let terms = self.terms.clone();
        let service = self.service.clone();
        Box::pin(async move {
            let outcome = if let Some(service) = service {
                service
                    .run_blocking(move || hydrate_payloads(&facade, &settings, &terms, &records))
                    .await
                    .map_err(|error| format!("enrichment blocking task failed: {error}"))?
            } else {
                hydrate_payloads(&facade, &settings, &terms, &records)
            };
            Ok(fluent_grounding::grounded::EnrichmentOutcome {
                patches: outcome,
                gaps: Vec::new(),
                degraded: false,
            })
        })
    }
}
