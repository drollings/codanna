//! Governed chat-stage construction for the live adapter.

use std::sync::Arc;

pub fn live_chat_stage(
    settings: &crate::config::Settings,
    query: &str,
    intent_label: &str,
    scope: &str,
    domain: &str,
    list_only: bool,
    card_files: &[String],
) -> Option<Arc<dyn fluent_grounding::grounded::GovernedChatStage>> {
    live_chat_stage_with_card(
        settings,
        query,
        intent_label,
        scope,
        domain,
        list_only,
        card_files,
        false,
    )
}

/// Live chat stage with explicit card presence for presentation filtering.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn live_chat_stage_with_card(
    settings: &crate::config::Settings,
    query: &str,
    intent_label: &str,
    scope: &str,
    domain: &str,
    list_only: bool,
    card_files: &[String],
    card_present: bool,
) -> Option<Arc<dyn fluent_grounding::grounded::GovernedChatStage>> {
    configured_chat_stage(
        settings,
        query,
        intent_label,
        scope,
        domain,
        list_only,
        card_files,
        card_present,
        None,
    )
    .map(|stage| Arc::new(stage) as Arc<dyn fluent_grounding::grounded::GovernedChatStage>)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn configured_chat_stage(
    settings: &crate::config::Settings,
    query: &str,
    intent_label: &str,
    scope: &str,
    domain: &str,
    list_only: bool,
    card_files: &[String],
    card_present: bool,
    branch_context: Option<&str>,
) -> Option<super::super::chat::CodannaGovernedChatStage> {
    // Same construction as the decision crate's chat client constructor:
    // validated endpoint, configured timeout, redaction and retry owned
    // by the governed send.
    let transport = crate::explain::adapter::chat::governed_chat_transport(settings)?;
    let mut facts = crate::explain::adapter::prompts::PromptFacts::new(
        query.to_string(),
        intent_label.to_string(),
        scope.to_string(),
        domain.to_string(),
    );
    if let Some(branch) = branch_context {
        facts = facts.with_branch_context(branch);
    }
    let stage = crate::explain::adapter::chat::CodannaGovernedChatStage::new(
        transport,
        facts,
        crate::explain::synthesize::EXPLAIN_EVIDENCE_BUDGET_CHARS,
        crate::explain::synthesize::EXPLAIN_DOC_BUDGET_CHARS,
    )
    .ok()?
    .with_list_only(list_only)
    .with_card_files(card_files.to_vec())
    .with_card_present(card_present);
    Some(stage)
}
