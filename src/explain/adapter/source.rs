//! Source adapters: `EvidenceItem`/`DocSection` onto generic records.

use fluent_grounding::grounded::{
    Citation, DocRecord, EvidenceId, EvidenceRecord, Freshness as GenericFreshness,
    Gap as GenericGap, GapKind,
};

/// Native freshness onto the generic record vocabulary.
#[must_use]
pub fn to_generic_freshness(fresh: crate::query::Freshness) -> GenericFreshness {
    match fresh {
        crate::query::Freshness::Fresh => GenericFreshness::Fresh,
        crate::query::Freshness::Stale => GenericFreshness::Stale,
        crate::query::Freshness::Unverified => GenericFreshness::Unverified,
    }
}

/// Generic record freshness back onto the native vocabulary.
#[must_use]
pub fn from_generic_freshness(fresh: GenericFreshness) -> crate::query::Freshness {
    match fresh {
        GenericFreshness::Fresh => crate::query::Freshness::Fresh,
        GenericFreshness::Stale => crate::query::Freshness::Stale,
        GenericFreshness::Unverified => crate::query::Freshness::Unverified,
    }
}

fn map_gap(gap: &crate::query::Gap) -> GenericGap {
    GenericGap::new(GapKind::new(gap.kind.clone()), gap.detail.clone())
}

/// Map one native answer-level gap onto a generic gap (snapshot sharing).
#[must_use]
pub fn to_generic_gap(gap: &crate::query::Gap) -> GenericGap {
    map_gap(gap)
}

/// Stable content identity for an evidence row: file/symbol/kind/line/
/// signature/doc (mirrors native `RowIdentity` so stale duplicates collapse
/// the same way and overloads stay distinct).
#[must_use]
pub fn content_key_for(item: &crate::explain::evidence::EvidenceItem) -> String {
    // Use the shared native identity projection so tie ordering, duplicate
    // collapse, and fusion agree byte-for-byte with serving code.
    let key = crate::explain::evidence::row_identity_key(item);
    format!(
        "{}::{}::{}::{}::{}::{}",
        key.file, key.symbol, key.kind, key.start_line, key.signature, key.doc
    )
}

/// Canonical sortable evidence id: zero-padded numeric symbol id so the
/// generic reconcile survivor matches native collapse (lowest numeric id).
#[must_use]
pub fn canonical_evidence_id(file: &str, symbol_id: u32) -> String {
    crate::explain::adapter::payload::CodannaPayloadCodec::evidence_id(file, symbol_id)
}

/// Map one evidence row onto a generic record.
///
/// Citation key matches the served shape `file :: symbol`; payload carries
/// the full structured fields for projection/rank adapters; freshness and
/// row gaps travel with the row.
#[must_use]
pub fn to_generic_record(item: &crate::explain::evidence::EvidenceItem) -> EvidenceRecord {
    let key = crate::query::citation_label(&item.file, &item.symbol);
    let citation = Citation::new(key, "file", item.file.clone());
    let mut record = EvidenceRecord::new(
        EvidenceId::new(
            crate::explain::adapter::payload::CodannaPayloadCodec::evidence_id(
                &item.file,
                item.symbol_id,
            ),
        ),
        citation,
        item.excerpt.clone(),
    );
    record.content_key = Some(EvidenceId::new(content_key_for(item)));
    record.title = Some(item.symbol.clone());
    record.freshness = to_generic_freshness(item.freshness);
    record.gaps = item.gaps.iter().map(map_gap).collect();
    // Provenance rung mirrors the native per-row rung (judge rung or
    // deterministic) so `provenance.rungs` twins `Evidence.rungs`.
    let rung = item
        .judge
        .as_ref()
        .map(|mark| mark.rung.clone())
        .unwrap_or_else(|| "deterministic".to_string());
    // Only the rung rides here (the engine reads `provenance.rungs`
    // from the first mark); empty source/lookup are filled by the
    // engine with the dispatching source and lookup at ingestion.
    record.provenance = vec![fluent_grounding::grounded::Provenance::new("", "", rung)];
    // One typed payload owner: no ad-hoc JSON field readers elsewhere.
    record.payload = crate::explain::adapter::payload::CodannaPayloadCodec::encode_item(item);
    // Carry the excerpt pointer the codec stores redundantly for parity
    // with the previous shape; vector scores ride under `vector_score`
    // when a recall leg supplies them.
    record
}

/// Map one doc section onto a generic doc record.
#[must_use]
pub fn to_generic_doc(section: &crate::explain::docs::DocSection) -> DocRecord {
    let citation = Citation::new(section.citation(), "file", section.file.clone());
    let mut doc = DocRecord::new(
        EvidenceId::new(section.identity_key()),
        citation,
        section.text.clone(),
    );
    doc.truncated = section.truncated;
    doc.freshness = GenericFreshness::Fresh;
    doc.payload = crate::explain::adapter::payload::CodannaPayloadCodec::encode_doc(section);
    doc
}
