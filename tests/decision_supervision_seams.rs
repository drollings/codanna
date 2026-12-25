//! Supervision seams: analyst probes stay structured provenance, and
//! structured-analyst mode is explicit state separate from the slot.

mod common;

use std::sync::Arc;

fn governed_stage_for_stub(
    stub_url: &str,
    query: &str,
) -> codanna::explain::adapter::chat::CodannaGovernedChatStage {
    use codanna::explain::adapter::prompts::PromptFacts;
    let transport = fluent_llm::chat_transport::ChatTransport::new(stub_url, "test-model");
    let facts = PromptFacts::new(
        query.to_string(),
        "definition".to_string(),
        "multi-symbol".to_string(),
        "general".to_string(),
    );
    codanna::explain::adapter::chat::CodannaGovernedChatStage::new(
        transport,
        facts,
        codanna::explain::synthesize::EXPLAIN_EVIDENCE_BUDGET_CHARS,
        codanna::explain::synthesize::EXPLAIN_DOC_BUDGET_CHARS,
    )
    .expect("stage builds")
}

#[tokio::test(flavor = "multi_thread")]
async fn structured_analyst_prompt_and_probes_follow_the_structured_protocol() {
    use fluent_grounding::grounded::ChatInterpreter;

    let reply = r#"{"nature":"callable","operation":"mechanism","question":"relevance","probes":["alpha_engine"]}"#;
    let stub =
        common::ChatStub::canned(Box::leak(reply.to_string().into_boxed_str()) as &'static str);
    let slot = Arc::new(std::sync::Mutex::new(None));
    let stage =
        governed_stage_for_stub(&stub.url, "how does alpha work").with_analysis(Arc::clone(&slot));
    let abort = fluent_concurrency::stream::StreamAbort::new();
    let (outcome, audit) = stage
        .interpret("alpha_engine runs the alpha step for requests", abort)
        .await;
    assert!(
        outcome
            .grounded_terms
            .iter()
            .any(|term| term == "alpha_engine"),
        "validated probe grounds a term: {:?}",
        outcome.grounded_terms
    );
    assert!(audit.is_some(), "structured analyst records metadata audit");
    let bodies = stub.received();
    assert!(!bodies.is_empty(), "interpret dialed once");
    assert!(
        bodies[0].contains("at most four exact symbol names"),
        "structured prompt shape is the only protocol: {}",
        bodies[0]
    );
    let stored = common_core::sync::lock(&slot).clone();
    let report = stored.expect("slot populated by the analyst read");
    assert_eq!(report.probes, vec!["alpha_engine".to_string()]);
    assert!(report.hypothesis.is_some());

    // Direct stage callers attach an analysis slot too; the structured
    // protocol is the only prompt shape and the legacy two-section
    // prompt is retired.
    let stub2 =
        common::ChatStub::canned(Box::leak(reply.to_string().into_boxed_str()) as &'static str);
    let slot2 = Arc::new(std::sync::Mutex::new(None));
    let stage2 = governed_stage_for_stub(&stub2.url, "how does alpha work")
        .with_analysis(Arc::clone(&slot2));
    let abort2 = fluent_concurrency::stream::StreamAbort::new();
    let (outcome2, audit2) = stage2
        .interpret("alpha_engine runs the alpha step for requests", abort2)
        .await;
    assert!(audit2.is_some());
    assert_eq!(outcome2.grounded_terms, vec!["alpha_engine".to_string()]);
    assert!(
        common_core::sync::lock(&slot2).is_some(),
        "attached analysis slot records the structured report"
    );
    let bodies2 = stub2.received();
    assert!(!bodies2.is_empty());
    assert!(
        bodies2[0].contains("at most four exact symbol names"),
        "structured protocol is the only interpretation prompt: {}",
        bodies2[0]
    );
    assert!(
        !bodies2[0].contains("EXACTLY two labeled sections"),
        "legacy two-section prompt is retired: {}",
        bodies2[0]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn choice_mode_controls_fresh_filter_and_shadow_outcome() {
    use fluent_grounding::grounded::{ChoiceInput, ChoiceStage};

    let stub = common::DecisionStub::canned("second", "relevant");
    let mut settings = codanna::config::Settings::default();
    settings.models.decision.enabled = true;
    settings.models.decision.backend = "remote".to_string();
    settings.models.decision.base_url = stub.url.clone();
    settings.models.decision.model = "test-model".to_string();
    let backend = codanna::decision::endpoints::backend_for(
        codanna::decision::ModelRole::Decision,
        &settings,
    )
    .expect("remote backend resolves");

    let make_records = || {
        (0..3)
            .map(|i| {
                let freshness = if i == 1 {
                    codanna::query::Freshness::Stale
                } else {
                    codanna::query::Freshness::Fresh
                };
                let text = format!("alpha number {i}");
                let mut item = common::make_item(
                    "src/lib.rs",
                    &format!("s{i}"),
                    i as u32 + 1,
                    10,
                    "Function",
                    &text,
                    &text,
                    freshness,
                    0,
                    Some(("relevant", 0.9, "judged")),
                    false,
                );
                item.symbol_id = i as u32 + 1;
                codanna::explain::adapter::source::to_generic_record(&item)
            })
            .collect::<Vec<_>>()
    };
    let query = fluent_grounding::grounded::Query::new("what is foo");
    let plan = fluent_grounding::grounded::Plan::new("what is foo", "definition");

    // Mode on (slot present, even empty): fresh-only pool, keep-all
    // shadow outcome naming the mapped winner.
    let slot = Arc::new(std::sync::Mutex::new(None));
    let stage = codanna::explain::adapter::decision::CodannaChoiceStage::new(
        backend,
        Arc::new(settings.clone()),
        false,
    )
    .with_analysis(slot);
    let records = make_records();
    let outcome = stage
        .choose(ChoiceInput {
            query: &query,
            plan: &plan,
            records: &records,
        })
        .await;
    assert!(
        outcome.position.is_none(),
        "structured mode keeps deterministic order"
    );
    let shadow = outcome
        .gaps
        .iter()
        .find(|gap| gap.kind.as_str() == "choice-shadow")
        .expect("structured mode emits the shadow gap");
    assert!(
        shadow.detail.contains(" :: "),
        "choice-shadow names the citation: {}",
        shadow.detail
    );
    assert!(
        !shadow.detail.contains("src/lib.rs:0"),
        "choice-shadow omits the numeric evidence id: {}",
        shadow.detail
    );
    let redacted = fluent_llm::anonymize::anonymize(&shadow.detail);
    assert!(
        !redacted.contains("[PHONE]"),
        "choice-shadow survives the shared sanitizer without PII masking: {redacted}"
    );
    // Fresh pool had two excerpts (stale middle record filtered out).
    let bodies = stub.received();
    let last: serde_json::Value =
        serde_json::from_str(bodies.last().expect("dial body")).expect("parses");
    let criteria = last["questions"]["q1"]["criteria"]
        .as_object()
        .expect("criteria");
    assert_eq!(
        criteria.len(),
        2,
        "structured mode filters the stale record out"
    );

    // Mode off with the same slot attached: full pool, winner floats.
    let slot2 = Arc::new(std::sync::Mutex::new(None));
    let backend2 = codanna::decision::endpoints::backend_for(
        codanna::decision::ModelRole::Decision,
        &settings,
    )
    .expect("remote backend resolves");
    let stage2 = codanna::explain::adapter::decision::CodannaChoiceStage::new(
        backend2,
        Arc::new(settings),
        false,
    )
    .with_analysis(slot2)
    .with_structured_analyst(false);
    let outcome2 = stage2
        .choose(ChoiceInput {
            query: &query,
            plan: &plan,
            records: &records,
        })
        .await;
    assert_eq!(
        outcome2.position,
        Some(1),
        "mode off floats the winner at index 1"
    );
    assert!(
        outcome2
            .gaps
            .iter()
            .any(|gap| gap.kind.as_str() == "choice-floated"),
        "mode off keeps the floated outcome: {:?}",
        outcome2.gaps
    );
    let bodies2 = stub.received();
    let last2: serde_json::Value =
        serde_json::from_str(bodies2.last().expect("dial body")).expect("parses");
    let criteria2 = last2["questions"]["q1"]["criteria"]
        .as_object()
        .expect("criteria");
    assert_eq!(criteria2.len(), 3, "mode off includes the stale record");
}
