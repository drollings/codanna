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

use std::sync::Arc;

use fluent_grounding::grounded::RankPolicy;

/// Serving adds structural witnesses ahead of the calibrated task-value
/// key. Neither model outputs nor retrieval scores confer target identity.
#[derive(Debug, Clone, Default)]
pub struct InvestigationRank {
    pub anchors: Vec<u32>,
    pub document_links: Vec<u32>,
    pub prefer_production: bool,
    /// Whether stored test attribution participates in production ranking.
    pub is_test_attribution: bool,
    /// Request-scoped rank inputs built once after evidence preparation;
    /// absent only for legacy/context-free harness construction.
    pub context: Option<Arc<crate::explain::rank::QueryRankContext>>,
    /// When true, append the conceptual-demotion fit as a late key stage.
    pub conceptual_demotion: bool,
    /// When true, append the dominant-file fit as a late key stage.
    pub dominant_file_boost: bool,
    /// When true, append the cluster-concentration fit as a late stage.
    pub cluster_boost: bool,
    pub cluster_subject: bool,
    pub domain_funnel: bool,
    pub leg_agreement: bool,
    /// When true, insert the plain cluster fit mid-key (after the
    /// grounded-atoms stage) instead of appending it late.
    pub cluster_mid: bool,
    /// Earned relevance thresholds `(act, review)` for calibrated demotion:
    /// the stage orders Keep before Demote before Unjudged after every
    /// task-value stage. Absent/unregistered keeps the legacy key exactly.
    pub judge_demote: Option<(f32, f32)>,
}

impl RankPolicy for InvestigationRank {
    fn key(
        &self,
        record: &fluent_grounding::grounded::EvidenceRecord,
        plan: &fluent_grounding::grounded::Plan,
    ) -> Vec<i64> {
        self.legacy_key(record, plan)
    }
}

impl InvestigationRank {
    /// The exact pre-pin key vector (all existing stages, in order).
    fn legacy_key(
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
                    || crate::explain::evidence::path_penalty_with_attribution(
                        &item.file,
                        &item.symbol,
                        item.is_test,
                        self.is_test_attribution,
                    ) == 0,
            ),
        ];
        // Calibrated composition only: the mid slot carries the subject
        // fit when subject is on (else plain when boost is on); late
        // stages are [subject, plain]. Experimental variants were
        // retired after calibration rejected them.
        let subject_fit = match &self.context {
            Some(context) => i64::from(context.cluster_fit_subject(&item)),
            None => 0,
        };
        let plain_fit = match &self.context {
            Some(context) => i64::from(context.cluster_fit(&item)),
            None => 0,
        };
        let mut task_values = match &self.context {
            Some(context) => context.task_value_key(&item).ordered_values(),
            None => CodannaRank.key(record, plan),
        };
        if self.cluster_mid && task_values.len() >= 6 {
            let mid_fit = if self.cluster_subject {
                subject_fit
            } else {
                plain_fit
            };
            task_values.insert(6, mid_fit);
        }
        key.extend(task_values);
        if self.conceptual_demotion {
            let fit = match &self.context {
                Some(context) => context.conceptual_demotion_fit(&item),
                None => {
                    let shape = crate::explain::rank::QueryShape::from_content(
                        &crate::query::query_content(&plan.query),
                    );
                    crate::explain::rank::conceptual_demotion_fit(&item, &shape)
                }
            };
            key.push(i64::from(fit));
        }
        if self.dominant_file_boost {
            let fit = match &self.context {
                Some(context) => context.dominant_file_fit(&item),
                None => crate::explain::rank::DOMINANT_FILE_FIT_MAX,
            };
            key.push(i64::from(fit));
        }
        // Late cluster ordering: subject stage, then plain stage.
        if self.cluster_subject {
            key.push(subject_fit);
        }
        if self.cluster_boost {
            key.push(plain_fit);
        }
        if self.domain_funnel {
            let fit = match &self.context {
                Some(context) => i64::from(context.funnel_fit(&item)),
                None => 0,
            };
            key.push(fit);
        }
        if self.leg_agreement {
            let fit = match &self.context {
                Some(context) => i64::from(context.leg_agreement_fit(&item)),
                None => 0,
            };
            key.push(fit);
        }
        if let Some((act, review)) = self.judge_demote {
            key.push(crate::explain::rank::judge_demotion_tier(
                &item, act, review,
            ));
        }
        key.extend(identity_tie_break(record));
        key
    }
}

/// Trailing identity encoding appended after every quality stage.
///
/// Equal quality keys must still impose one total order independent of
/// pool insertion order. The encoding walks the same identity tuple the
/// engine tie-breaks on (identity key, record id, citation key) in
/// ascending order: keys compare descending, so each byte is negated
/// and every field ends with a `0` terminator (greater than any negated
/// byte), which makes ascending lexicographic identity order win.
/// Quality stages are untouched — this only separates exact ties.
fn identity_tie_break(record: &fluent_grounding::grounded::EvidenceRecord) -> Vec<i64> {
    let mut out = Vec::new();
    for field in [
        record.identity_key().as_str(),
        record.id.as_str(),
        record.citation.key.as_str(),
    ] {
        out.extend(field.bytes().map(|byte| -i64::from(byte)));
        out.push(0);
    }
    out
}

/// Quality-only task-value values, before the identity tie-break.
fn task_value_values(
    record: &fluent_grounding::grounded::EvidenceRecord,
    plan: &fluent_grounding::grounded::Plan,
) -> Vec<i64> {
    // Structured shape over the query-content projection (focused text
    // and action-frame-stripped content terms). Reuses the native feature
    // projection so the staged order twins `sort_by_rank` without a second
    // ranking vocabulary.
    let item = crate::explain::adapter::payload::CodannaPayloadCodec::item_for_rank(record);
    let content = crate::query::query_content(&plan.query);
    let shape = crate::explain::rank::QueryShape::from_content(&content);
    let features = crate::explain::rank::task_value_features(&item, &shape);
    // One ordered stage projection serves both native comparison and
    // adapter keys; retrieval standing and judge confidence never rank.
    crate::explain::rank::TaskValueKey::from_features(features).ordered_values()
}

/// Rank over task-value features with judge advisory tier.
pub struct CodannaRank;

impl RankPolicy for CodannaRank {
    fn key(
        &self,
        record: &fluent_grounding::grounded::EvidenceRecord,
        plan: &fluent_grounding::grounded::Plan,
    ) -> Vec<i64> {
        // Quality stages only: the shared ordered-stage projection.
        // The identity tie-break lives in `InvestigationRank`, and the
        // engine applies its own identity tie-break after this key.
        task_value_values(record, plan)
    }

    fn advisory_tier(&self, record: &fluent_grounding::grounded::EvidenceRecord) -> i64 {
        // Reuses the native judge-tier rule: relevant=2, partial=1, else 0.
        let item = crate::explain::adapter::payload::CodannaPayloadCodec::item_for_rank(record);
        i64::from(crate::explain::rank::judge_tier(&item))
    }
}
