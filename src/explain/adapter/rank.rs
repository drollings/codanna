//! Rank adapter: task-value key plus advisory tier.
//!
//! The task-value key builds the structured `QueryShape` over `order_terms`
//! of the focused question on every route, so task-value ordering reads
//! query structure rather than a legacy term-only projection. Retrieval
//! standing (`fused_standing`) is audit only and never ranks: a clean bench
//! A/B showed standing reorders toward fused errors, so structural witnesses,
//! domain attachment, and grouped coverage decide. Producer confidence never
//! ranks. The trailing advisory tier reads the effective relevance mark (last
//! relevance advisory, else the payload snapshot mark), mirroring native
//! overwrite-on-rejudge. Identity tie-breaks stay in the core.

use fluent_grounding::grounded::RankPolicy;

/// Serving adds structural witnesses ahead of the calibrated task-value
/// key. Neither model outputs nor retrieval scores confer target identity.
pub(crate) struct InvestigationRank {
    pub anchors: Vec<u32>,
    pub document_links: Vec<u32>,
    pub prefer_production: bool,
}

impl RankPolicy for InvestigationRank {
    fn key(
        &self,
        record: &fluent_grounding::grounded::EvidenceRecord,
        plan: &fluent_grounding::grounded::Plan,
    ) -> Vec<i64> {
        let item = crate::explain::adapter::payload::CodannaPayloadCodec::item_for_rank(record);
        let mut key = vec![
            i64::from(self.anchors.contains(&item.symbol_id)),
            i64::from(record.freshness == fluent_grounding::grounded::Freshness::Fresh),
            i64::from(self.document_links.contains(&item.symbol_id)),
            i64::from(
                !self.prefer_production
                    || crate::explain::evidence::path_penalty(&item.file, &item.symbol) == 0,
            ),
        ];
        key.extend(CodannaRank.key(record, plan));
        key
    }
}

/// Rank over task-value features with judge advisory tier.
pub struct CodannaRank;

impl RankPolicy for CodannaRank {
    fn key(
        &self,
        record: &fluent_grounding::grounded::EvidenceRecord,
        plan: &fluent_grounding::grounded::Plan,
    ) -> Vec<i64> {
        // Structured shape over the focused question text and its ordering
        // terms. Reuses the native feature projection so the staged order
        // twins `sort_by_rank` without a second ranking vocabulary.
        let item = crate::explain::adapter::payload::CodannaPayloadCodec::item_for_rank(record);
        let focused = crate::query::focus_query(&plan.query).unwrap_or(plan.query.as_str());
        let shape = crate::explain::rank::QueryShape::from_query(
            focused,
            &crate::explain::evidence::order_terms(focused),
        );
        let features = crate::explain::rank::task_value_features(&item, &shape);
        // Staged order matches `TaskValueKey::cmp_stages`: contentful,
        // implements, subject, path, domain, grounded, edge, operation,
        // production. Retrieval standing never ranks (audit only);
        // confidence never ranks.
        vec![
            i64::from(features.contentful),
            i64::from(features.implements_arrival),
            features.subject_matches as i64,
            i64::from(features.path_witness),
            i64::from(features.domain_witness),
            features.grounded_atoms as i64,
            i64::from(features.edge_witness),
            i64::from(features.operation_fit),
            i64::from(features.production),
        ]
    }

    fn advisory_tier(&self, record: &fluent_grounding::grounded::EvidenceRecord) -> i64 {
        // Reuses the native judge-tier rule: relevant=2, partial=1, else 0.
        let item = crate::explain::adapter::payload::CodannaPayloadCodec::item_for_rank(record);
        i64::from(crate::explain::rank::judge_tier(&item))
    }
}
