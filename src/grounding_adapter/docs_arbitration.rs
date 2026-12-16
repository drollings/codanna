//! Contextual docs arbitration: native code-answers/maximal-topic clearing.
//!
//! Post-judgment second pass over judged code records and candidate docs,
//! running the shared native clearing rule
//! (`evidence::docs_should_clear`) over decoded rows and sections: a
//! healthy code answer keeps precedence over documentation that is not
//! maximally on-topic. No second qualification formula and no second
//! clearing rule live here.

use crate::grounding_adapter::payload::CodannaPayloadCodec;

/// Adapter docs arbitration over the judged pool and candidate docs.
pub struct CodannaDocsArbitrationPolicy;

impl fluent_grounding::grounded::DocsArbitrationPolicy for CodannaDocsArbitrationPolicy {
    fn arbitrate<'a>(
        &'a self,
        input: fluent_grounding::grounded::DocsArbitrationInput<'a>,
    ) -> fluent_grounding::grounded::ArbitrateFuture<'a> {
        // Decode both sides once, then run the one shared clearing rule.
        // Effective judge marks (last relevance advisory, else payload
        // snapshot) mirror native overwrite-on-rejudge, so coverage and
        // labels read what the stages saw.
        let items: Vec<crate::cli::commands::explain::evidence::EvidenceItem> = input
            .records
            .iter()
            .map(CodannaPayloadCodec::item_for_rank)
            .collect();
        let mut sections = Vec::with_capacity(input.docs.len());
        let mut ids = Vec::with_capacity(input.docs.len());
        for doc in input.docs {
            let Some(payload) = CodannaPayloadCodec::decode_doc(&doc.payload) else {
                continue;
            };
            ids.push(doc.id.clone());
            sections.push(crate::cli::commands::explain::docs::DocSection {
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
            });
        }
        let code_terms =
            crate::cli::commands::explain::evidence::order_terms(&input.plan.query);
        let doc_terms = crate::cli::commands::explain::docs::required_terms(&input.plan.query);
        let withheld =
            if crate::cli::commands::explain::evidence::docs_should_clear(&items, &sections, &code_terms, &doc_terms) {
                ids
            } else {
                Vec::new()
            };
        Box::pin(async move {
            Ok(fluent_grounding::grounded::DocsArbitrationOutcome {
                withheld,
                gaps: Vec::new(),
            })
        })
    }
}
