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
pub(crate) struct InvestigationRank {
    pub anchors: Vec<u32>,
    pub document_links: Vec<u32>,
    pub prefer_production: bool,
    /// Request-scoped rank inputs built once after evidence preparation;
    /// absent only for legacy/context-free harness construction.
    pub context: Option<Arc<crate::explain::rank::QueryRankContext>>,
    /// When true, append the conceptual-demotion fit as a late key stage.
    pub conceptual_demotion: bool,
    /// When true, append the dominant-file fit as a late key stage.
    pub dominant_file_boost: bool,
    /// When true, append the cluster-concentration fit as a late stage.
    pub cluster_boost: bool,
    /// When true, insert the cluster-concentration fit ahead of the
    /// task-value stages.
    pub cluster_prefix: bool,
    /// Variant selectors for the late cluster stage (precedence:
    /// RWR, then grounded, then guarded, then plain).
    pub cluster_grounded: bool,
    pub cluster_guarded: bool,
    pub cluster_rwr: bool,
    pub cluster_subject: bool,
    pub domain_funnel: bool,
    pub leg_agreement: bool,
    pub cluster_rwr2: bool,
    /// When true, insert the plain cluster fit mid-key (after the
    /// grounded-atoms stage) instead of appending it late.
    pub cluster_mid: bool,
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
        let cluster_active = self.cluster_boost
            || self.cluster_prefix
            || self.cluster_grounded
            || self.cluster_guarded
            || self.cluster_rwr
            || self.cluster_subject
            || self.cluster_rwr2
            || self.leg_agreement
            || self.cluster_mid;
        // Selected fit for prefix/mid placement and single-variant late
        // appends; two-stage ordering (subject, then plain) below uses
        // the individual values.
        let cluster_fit = if cluster_active {
            match &self.context {
                Some(context) => {
                    let fit = if self.cluster_rwr2 {
                        context.cluster_rwr2_fit(&item)
                    } else if self.cluster_rwr {
                        context.cluster_rwr_fit(&item)
                    } else if self.cluster_subject {
                        context.cluster_fit_subject(&item)
                    } else if self.cluster_grounded {
                        context.cluster_fit_grounded(&item)
                    } else if self.cluster_guarded {
                        context.cluster_fit_guarded(&item)
                    } else {
                        context.cluster_fit(&item)
                    };
                    i64::from(fit)
                }
                None => 0,
            }
        } else {
            0
        };
        let plain_fit = if cluster_active {
            match &self.context {
                Some(context) => i64::from(context.cluster_fit(&item)),
                None => 0,
            }
        } else {
            0
        };
        let subject_fit = if self.cluster_subject {
            match &self.context {
                Some(context) => i64::from(context.cluster_fit_subject(&item)),
                None => 0,
            }
        } else {
            0
        };
        if self.cluster_prefix {
            key.push(cluster_fit);
        }
        let mut task_values = match &self.context {
            Some(context) => context.task_value_key(&item).ordered_values(),
            None => CodannaRank.key(record, plan),
        };
        if self.cluster_mid && task_values.len() >= 6 {
            task_values.insert(6, cluster_fit);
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
        // Late cluster ordering: subject-max first (when gated), then
        // plain concentration (when gated) as a secondary tie-break;
        // single-variant gates append their selected value only when
        // neither stage above fired.
        let mut appended_cluster = false;
        if self.cluster_subject {
            key.push(subject_fit);
            appended_cluster = true;
        }
        if self.cluster_boost {
            key.push(plain_fit);
            appended_cluster = true;
        }
        if !appended_cluster
            && (self.cluster_grounded
                || self.cluster_guarded
                || self.cluster_rwr
                || self.cluster_rwr2)
        {
            key.push(cluster_fit);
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

    fn advisory_tier(&self, record: &fluent_grounding::grounded::EvidenceRecord) -> i64 {
        // Reuses the native judge-tier rule: relevant=2, partial=1, else 0.
        let item = crate::explain::adapter::payload::CodannaPayloadCodec::item_for_rank(record);
        i64::from(crate::explain::rank::judge_tier(&item))
    }
}
