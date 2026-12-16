//! Projection adapter: read grounding text from Codanna payloads.

use fluent_grounding::grounded::RecordProjection;

/// Projection over evidence payloads: signature/doc/edge text.
///
/// Generic grounding reads `text`/`title` by default; this adapter extends
/// it with Codanna camel-subtoken fields stored in `payload` so multilingual
/// and compound names ground without changing core vocabulary.
pub struct CodannaProjection;

impl RecordProjection for CodannaProjection {
    fn contentful(&self, record: &fluent_grounding::grounded::EvidenceRecord) -> bool {
        // Mirrors native `TaskValueFeatures::contentful`: signature or doc
        // text. The excerpt alone never counts; bare rows stay bare.
        let Some(payload) =
            crate::grounding_adapter::payload::CodannaPayloadCodec::decode_item(&record.payload)
        else {
            return false;
        };
        !payload.signature.trim().is_empty() || !payload.doc.trim().is_empty()
    }

    fn grounding_text<'a>(
        &'a self,
        record: &'a fluent_grounding::grounded::EvidenceRecord,
    ) -> std::borrow::Cow<'a, str> {
        // Mirrors native `GroundedHit { name, content, doc }`: symbol plus
        // signature plus doc. The excerpt (`text`) is derived from the same
        // fields, so including it would double-count; the three structured
        // fields are the grounding atoms.
        let Some(payload) =
            crate::grounding_adapter::payload::CodannaPayloadCodec::decode_item(&record.payload)
        else {
            return std::borrow::Cow::Borrowed(record.text.as_str());
        };
        std::borrow::Cow::Owned(format!(
            "{} {} {}",
            payload.symbol, payload.signature, payload.doc
        ))
    }

    fn subject_text<'a>(
        &'a self,
        record: &'a fluent_grounding::grounded::EvidenceRecord,
    ) -> std::borrow::Cow<'a, str> {
        // Mirrors native `row_names_subject`: symbol plus caller/callee
        // edge names plus doc. Edges let a mechanism row name its subject
        // through its neighbours.
        let Some(payload) =
            crate::grounding_adapter::payload::CodannaPayloadCodec::decode_item(&record.payload)
        else {
            return std::borrow::Cow::Borrowed(record.text.as_str());
        };
        let mut edges: Vec<&str> = Vec::new();
        edges.extend(payload.callers.iter().map(String::as_str));
        edges.extend(payload.callees.iter().map(String::as_str));
        for site in &payload.usage {
            edges.push(site.symbol.as_str());
        }
        std::borrow::Cow::Owned(format!(
            "{} {} {}",
            payload.symbol,
            edges.join(" "),
            payload.doc
        ))
    }
}
