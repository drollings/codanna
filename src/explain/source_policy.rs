//! Source capability policy: expected versus optional, available versus
//! unavailable.
//!
//! One pure owner for availability facts. Classification here is
//! operational capability only: exact configuration and existence checks
//! decide expectation and availability. No model confidence, no network,
//! no index calls, and no writes happen in this module; callers inject
//! availability facts they already probed (constructors only).
//!
//! Weak or insufficient evidence is not unavailability: a source can be
//! available yet earn no answer. That task-value judgment stays with the
//! grounding, docs admission, arbitration, and substantiation policies.

/// Narrative source kinds explain can serve from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    /// Indexed code symbols and their relationships.
    Code,
    /// Live documentation sections read from workspace bytes.
    LiveDocs,
    /// Indexed document collections opened read-only.
    DocumentCollection,
    /// File, directory, or crate purpose metadata.
    PurposeMetadata,
    /// Purpose metadata whose source file is archived or missing.
    ArchivedMetadata,
}

/// Model capability roles explain may consult.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapabilityKind {
    /// Generative prose role.
    ChatModel,
    /// Relevance/choice judgment role.
    DecisionModel,
}

/// One declared source or capability the policy classifies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclaredCapability {
    /// A narrative source kind.
    Source(SourceKind),
    /// A model capability role.
    Capability(CapabilityKind),
}

impl DeclaredCapability {
    /// Short serving label used in degradation wording.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Source(SourceKind::Code) => "code vectors",
            Self::Source(SourceKind::LiveDocs) => "live documentation",
            Self::Source(SourceKind::DocumentCollection) => "document collection",
            Self::Source(SourceKind::PurposeMetadata) => "purpose metadata",
            Self::Source(SourceKind::ArchivedMetadata) => "archived metadata",
            Self::Capability(CapabilityKind::ChatModel) => "chat model",
            Self::Capability(CapabilityKind::DecisionModel) => "decision model",
        }
    }

    /// True for model roles (used to keep legacy note wording together).
    #[must_use]
    pub const fn is_model(self) -> bool {
        matches!(self, Self::Capability(_))
    }
}

/// Whether serving demanded the capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceExpectation {
    /// Configured/required: absence diminishes capability loudly.
    Expected,
    /// Opportunistic: absence is silent by default.
    Optional,
}

/// Whether the capability can serve right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceAvailability {
    /// Present and usable.
    Available,
    /// Turned off (optional by configuration).
    Disabled,
    /// Demanded but missing, invalid, or unusable.
    Unavailable,
}

/// One classified capability with its deterministic detail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceStatus {
    /// Which capability this describes.
    pub capability: DeclaredCapability,
    /// Expected or optional.
    pub expectation: SourceExpectation,
    /// Available, disabled, or unavailable.
    pub availability: SourceAvailability,
    /// Deterministic detail for gaps and notes.
    pub detail: String,
}

impl SourceStatus {
    /// True only when an expected capability is unavailable.
    #[must_use]
    pub const fn is_degraded(&self) -> bool {
        matches!(self.expectation, SourceExpectation::Expected)
            && matches!(self.availability, SourceAvailability::Unavailable)
    }
}

/// Availability facts injected by callers (probed once, constructors only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AvailabilityFacts {
    /// Chat endpoint usable right now.
    pub chat_usable: bool,
    /// Decision backend usable right now.
    pub decision_usable: bool,
    /// Code embedding vectors ready right now.
    pub code_vectors_ready: bool,
    /// An existing document store is present on disk.
    pub document_store_exists: bool,
    /// Purpose metadata records are present (sidecars or index).
    pub purpose_metadata_present: bool,
}

impl Default for AvailabilityFacts {
    fn default() -> Self {
        Self {
            chat_usable: false,
            decision_usable: false,
            code_vectors_ready: false,
            document_store_exists: false,
            purpose_metadata_present: false,
        }
    }
}

/// Legacy capability-note fault line for an unusable chat leg.
pub const CHAT_FAULT_LINE: &str =
    "chat: no usable [models.chat] endpoint; the digest serves instead of prose.";
/// Legacy capability-note fault line for an unusable decision leg.
pub const DECISION_FAULT_LINE: &str =
    "decision: no usable [models.decision] backend; rows serve in deterministic order.";

/// Legacy model fault lines in serving order.
///
/// Preserves the long-standing notes bytes exactly: any unusable model
/// leg names its line regardless of the enabled flag. The stricter
/// expected/unavailable classification lives in [`statuses`]; this
/// helper exists only so the notes channel keeps one wording owner.
#[must_use]
pub fn legacy_model_fault_lines(chat_usable: bool, decision_usable: bool) -> Vec<String> {
    let mut lines = Vec::new();
    if !chat_usable {
        lines.push(CHAT_FAULT_LINE.to_string());
    }
    if !decision_usable {
        lines.push(DECISION_FAULT_LINE.to_string());
    }
    lines
}

fn status(
    capability: DeclaredCapability,
    expectation: SourceExpectation,
    availability: SourceAvailability,
    detail: impl Into<String>,
) -> SourceStatus {
    SourceStatus {
        capability,
        expectation,
        availability,
        detail: detail.into(),
    }
}

/// Classify every declared capability from settings plus injected facts.
///
/// Pure: same inputs always yield the same statuses in declaration order
/// (code, live docs, document collection, purpose metadata, archived
/// metadata, chat, decision). `--no-chat` (`no_chat`) skips chat
/// expectations only; decision expectations are preserved.
#[must_use]
pub fn statuses(
    settings: &crate::config::Settings,
    facts: &AvailabilityFacts,
    no_chat: bool,
) -> Vec<SourceStatus> {
    let mut out = Vec::with_capacity(7);

    // Code vectors: explain's default contract requires them, so an
    // absent vector store is an expected unavailability (serving paths
    // still refuse by default; explicit non-code fallbacks bypass).
    out.push(if facts.code_vectors_ready {
        status(
            DeclaredCapability::Source(SourceKind::Code),
            SourceExpectation::Expected,
            SourceAvailability::Available,
            "code vectors available",
        )
    } else {
        status(
            DeclaredCapability::Source(SourceKind::Code),
            SourceExpectation::Expected,
            SourceAvailability::Unavailable,
            "code vectors unavailable; non-code sources may still serve explicitly documented questions",
        )
    });

    // Live documentation rides workspace bytes; without a workspace root
    // it is simply not there (opportunistic, never expected).
    let live_docs = settings
        .workspace_root
        .as_ref()
        .is_some_and(|root| root.exists());
    out.push(if live_docs {
        status(
            DeclaredCapability::Source(SourceKind::LiveDocs),
            SourceExpectation::Optional,
            SourceAvailability::Available,
            "live documentation available from workspace bytes",
        )
    } else {
        status(
            DeclaredCapability::Source(SourceKind::LiveDocs),
            SourceExpectation::Optional,
            SourceAvailability::Disabled,
            "live documentation needs a workspace root",
        )
    });

    // Document collections: configured collections make the store
    // expected; no collections (or documents off) is disabled/optional.
    let documents = &settings.documents;
    let configured = documents.enabled && !documents.collections.is_empty();
    out.push(if !configured {
        status(
            DeclaredCapability::Source(SourceKind::DocumentCollection),
            SourceExpectation::Optional,
            SourceAvailability::Disabled,
            "no document collections configured",
        )
    } else if facts.document_store_exists {
        status(
            DeclaredCapability::Source(SourceKind::DocumentCollection),
            SourceExpectation::Expected,
            SourceAvailability::Available,
            "configured document store present",
        )
    } else {
        status(
            DeclaredCapability::Source(SourceKind::DocumentCollection),
            SourceExpectation::Expected,
            SourceAvailability::Unavailable,
            "configured document collections have no existing store; explain never creates one on read",
        )
    });

    // Purpose and archived metadata are opportunistic until indexing
    // writes them; presence is an injected fact, never probed here.
    for kind in [SourceKind::PurposeMetadata, SourceKind::ArchivedMetadata] {
        out.push(if facts.purpose_metadata_present {
            status(
                DeclaredCapability::Source(kind),
                SourceExpectation::Optional,
                SourceAvailability::Available,
                "purpose metadata present",
            )
        } else {
            status(
                DeclaredCapability::Source(kind),
                SourceExpectation::Optional,
                SourceAvailability::Disabled,
                "no purpose metadata present",
            )
        });
    }

    // Chat model: skipped entirely under --no-chat; otherwise an enabled
    // but unusable endpoint is expected-unavailable, a disabled record
    // stays optional/disabled.
    let chat = &settings.models.chat;
    out.push(if no_chat {
        status(
            DeclaredCapability::Capability(CapabilityKind::ChatModel),
            SourceExpectation::Optional,
            SourceAvailability::Disabled,
            "chat skipped by request",
        )
    } else if facts.chat_usable {
        status(
            DeclaredCapability::Capability(CapabilityKind::ChatModel),
            SourceExpectation::Expected,
            SourceAvailability::Available,
            "chat endpoint usable",
        )
    } else if chat.enabled {
        status(
            DeclaredCapability::Capability(CapabilityKind::ChatModel),
            SourceExpectation::Expected,
            SourceAvailability::Unavailable,
            "configured chat endpoint is not usable",
        )
    } else {
        status(
            DeclaredCapability::Capability(CapabilityKind::ChatModel),
            SourceExpectation::Optional,
            SourceAvailability::Disabled,
            "chat endpoint not configured",
        )
    });

    // Decision model: --no-chat never skips it. Enabled-but-invalid or
    // backend-less records are expected-unavailable; disabled is optional.
    let decision = &settings.models.decision;
    let decision_configured = decision.enabled;
    out.push(if facts.decision_usable {
        status(
            DeclaredCapability::Capability(CapabilityKind::DecisionModel),
            SourceExpectation::Expected,
            SourceAvailability::Available,
            "decision backend usable",
        )
    } else if decision_configured {
        status(
            DeclaredCapability::Capability(CapabilityKind::DecisionModel),
            SourceExpectation::Expected,
            SourceAvailability::Unavailable,
            "configured decision backend is not usable",
        )
    } else {
        status(
            DeclaredCapability::Capability(CapabilityKind::DecisionModel),
            SourceExpectation::Optional,
            SourceAvailability::Disabled,
            "decision backend not configured",
        )
    });

    out
}

/// Loud gaps for every expected-but-unavailable capability.
///
/// Each gap names the diminished capability and states that deterministic
/// fallback is serving. Optional/disabled capabilities stay silent here;
/// legacy note lines cover the historical model wording separately.
#[must_use]
pub fn degradation_gaps(statuses: &[SourceStatus]) -> Vec<fluent_grounding::grounded::Gap> {
    statuses
        .iter()
        .filter(|status| status.is_degraded())
        .map(|status| {
            fluent_grounding::grounded::Gap::new(
                fluent_grounding::grounded::GapKind::new("source-unavailable"),
                format!(
                    "{} unavailable ({}); capability diminished and deterministic fallback is serving",
                    status.capability.label(),
                    status.detail
                ),
            )
        })
        .collect()
}

/// Notes-channel rendering of [`degradation_gaps`]: header plus bulleted
/// diminished-capability lines, empty when nothing expected is missing.
#[must_use]
pub fn diminished_capability_notes(statuses: &[SourceStatus]) -> Vec<String> {
    let gaps = degradation_gaps(statuses);
    if gaps.is_empty() {
        return Vec::new();
    }
    let mut notes = vec!["Note: explain answered with diminished source capability:".to_string()];
    notes.extend(gaps.iter().map(|gap| format!("  - {}", gap.detail)));
    notes
}

/// True when a documentation-intent question may bypass the code-vector
/// refusal because an explicitly available non-code source can serve it.
///
/// Documentation intent is narrow: an explicit document path, or a
/// procedure-frame question classified conceptual/unknown. Code questions
/// never bypass. Availability facts here need only existence checks
/// (read-only; nothing is created).
#[must_use]
pub fn documentation_bypass_eligible(settings: &crate::config::Settings, query: &str) -> bool {
    let document_path = crate::explain::docs::document_path(query).is_some();
    let intent = crate::query::classify(query).intent;
    let conceptual = matches!(
        intent,
        crate::query::Intent::Conceptual | crate::query::Intent::Unknown
    );
    let procedure = conceptual && crate::query::has_howto_phrase(query);
    if !document_path && !procedure {
        return false;
    }
    let facts = AvailabilityFacts {
        document_store_exists: settings
            .index_path
            .join("documents/tantivy/meta.json")
            .exists(),
        ..Default::default()
    };
    let classified = statuses(settings, &facts, false);
    non_code_fallback_available(&classified)
}

/// True when any explicitly available non-code source can answer without
/// code vectors (live docs, a present document store, or purpose data).
#[must_use]
pub fn non_code_fallback_available(statuses: &[SourceStatus]) -> bool {
    statuses.iter().any(|status| {
        matches!(
            status.capability,
            DeclaredCapability::Source(
                SourceKind::LiveDocs
                    | SourceKind::DocumentCollection
                    | SourceKind::PurposeMetadata
                    | SourceKind::ArchivedMetadata
            )
        ) && matches!(status.availability, SourceAvailability::Available)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find<'a>(statuses: &'a [SourceStatus], capability: DeclaredCapability) -> &'a SourceStatus {
        statuses
            .iter()
            .find(|status| status.capability == capability)
            .expect("capability classified")
    }

    #[test]
    fn default_settings_classify_disabled_models_as_optional() {
        let settings = crate::config::Settings::default();
        let statuses = statuses(&settings, &AvailabilityFacts::default(), false);
        let chat = find(
            &statuses,
            DeclaredCapability::Capability(CapabilityKind::ChatModel),
        );
        assert_eq!(chat.expectation, SourceExpectation::Optional);
        assert_eq!(chat.availability, SourceAvailability::Disabled);
        let decision = find(
            &statuses,
            DeclaredCapability::Capability(CapabilityKind::DecisionModel),
        );
        assert_eq!(decision.expectation, SourceExpectation::Optional);
        assert_eq!(decision.availability, SourceAvailability::Disabled);
        assert!(
            degradation_gaps(&statuses)
                .iter()
                .all(|gap| gap.detail.contains("code vectors")),
            "only the expected code-vector absence degrades by default"
        );
    }

    #[test]
    fn enabled_but_unusable_models_are_expected_unavailable() {
        let mut settings = crate::config::Settings::default();
        settings.models.chat.enabled = true;
        settings.models.decision.enabled = true;
        let statuses = statuses(&settings, &AvailabilityFacts::default(), false);
        for kind in [CapabilityKind::ChatModel, CapabilityKind::DecisionModel] {
            let status = find(&statuses, DeclaredCapability::Capability(kind));
            assert_eq!(status.expectation, SourceExpectation::Expected, "{kind:?}");
            assert_eq!(
                status.availability,
                SourceAvailability::Unavailable,
                "{kind:?}"
            );
            assert!(status.is_degraded(), "{kind:?}");
        }
        let gaps = degradation_gaps(&statuses);
        assert_eq!(gaps.len(), 3, "code vectors plus both models: {gaps:?}");
        assert!(
            gaps.iter()
                .all(|gap| gap.kind.as_str() == "source-unavailable")
        );
        assert!(
            gaps.iter()
                .all(|gap| gap.detail.contains("deterministic fallback"))
        );
        let notes = diminished_capability_notes(&statuses);
        assert_eq!(notes.len(), 4, "header plus three bullets: {notes:?}");
    }

    #[test]
    fn no_chat_skips_chat_expectation_but_keeps_decision() {
        let mut settings = crate::config::Settings::default();
        settings.models.chat.enabled = true;
        settings.models.decision.enabled = true;
        let statuses = statuses(&settings, &AvailabilityFacts::default(), true);
        let chat = find(
            &statuses,
            DeclaredCapability::Capability(CapabilityKind::ChatModel),
        );
        assert_eq!(chat.availability, SourceAvailability::Disabled);
        assert!(!chat.is_degraded());
        let decision = find(
            &statuses,
            DeclaredCapability::Capability(CapabilityKind::DecisionModel),
        );
        assert!(decision.is_degraded());
    }

    #[test]
    fn configured_collections_without_store_are_expected_unavailable() {
        let mut settings = crate::config::Settings::default();
        settings.documents.collections.insert(
            "guide".to_string(),
            crate::documents::CollectionConfig::default(),
        );
        let missing = statuses(&settings, &AvailabilityFacts::default(), false);
        let collection = find(
            &missing,
            DeclaredCapability::Source(SourceKind::DocumentCollection),
        );
        assert_eq!(collection.expectation, SourceExpectation::Expected);
        assert_eq!(collection.availability, SourceAvailability::Unavailable);
        assert!(collection.is_degraded());

        let facts = AvailabilityFacts {
            document_store_exists: true,
            ..Default::default()
        };
        let present = statuses(&settings, &facts, false);
        let collection = find(
            &present,
            DeclaredCapability::Source(SourceKind::DocumentCollection),
        );
        assert_eq!(collection.availability, SourceAvailability::Available);
        assert!(!collection.is_degraded());
        assert!(non_code_fallback_available(&present));
    }

    #[test]
    fn legacy_fault_lines_keep_serving_order_and_text() {
        assert_eq!(
            legacy_model_fault_lines(false, false),
            vec![CHAT_FAULT_LINE.to_string(), DECISION_FAULT_LINE.to_string()]
        );
        assert_eq!(
            legacy_model_fault_lines(true, false),
            vec![DECISION_FAULT_LINE.to_string()]
        );
        assert!(legacy_model_fault_lines(true, true).is_empty());
    }

    #[test]
    fn classification_is_deterministic_and_complete() {
        let settings = crate::config::Settings::default();
        let facts = AvailabilityFacts::default();
        assert_eq!(
            statuses(&settings, &facts, false),
            statuses(&settings, &facts, false)
        );
        assert_eq!(statuses(&settings, &facts, false).len(), 7);
    }
}
