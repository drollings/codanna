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

fn settings_with_choice_registry(
    root: &std::path::Path,
    point: codanna::decision::DecisionPoint,
    act: f64,
    review: f64,
    stub_url: &str,
) -> Arc<codanna::config::Settings> {
    use codanna::decision::{fingerprint_for, point_dataset_hash, registry_path};
    use fluent_decision::decision::{
        CalibrationRegistry, CorpusProvenance, GateReport, RegistryEntry, ThresholdSet,
    };
    let mut settings = codanna::config::Settings {
        workspace_root: Some(root.to_path_buf()),
        index_path: std::path::PathBuf::from(".codanna/index"),
        ..Default::default()
    };
    settings.models.decision.enabled = true;
    settings.models.decision.backend = "remote".to_string();
    settings.models.decision.base_url = stub_url.to_string();
    settings.models.decision.model = "test-model".to_string();
    settings.models.decision.mode = "enforce".to_string();
    settings.models.decision_gates.choice = true;
    settings.models.decision.threshold_act = act as f32;
    settings.models.decision.threshold_review = review as f32;
    let dataset = point_dataset_hash(point);
    let mut registry = CalibrationRegistry::empty();
    registry.upsert(RegistryEntry {
        point: point.id().to_string(),
        model_fingerprint: fingerprint_for("test-model"),
        question_version: point.version(),
        thresholds: ThresholdSet { act, review },
        gate: GateReport {
            threshold: act,
            precision: 1.0,
            recall: 1.0,
            fpr: 0.0,
            support: 16,
            control_fires: 0,
            passed: true,
            date: "test".to_string(),
        },
        provenance: CorpusProvenance {
            source: "test".to_string(),
            labeller: "test".to_string(),
            date: "test".to_string(),
            dataset: dataset.clone(),
        },
        dataset,
    });
    let path = registry_path(&settings);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("registry parent");
    }
    registry.save(&path).expect("registry saves");
    Arc::new(settings)
}

#[tokio::test(flavor = "multi_thread")]
async fn earned_choice_authority_floats_keep_all_inside_structured_mode() {
    use fluent_grounding::grounded::{ChoiceInput, ChoiceStage};

    let stub = common::DecisionStub::canned("second", "relevant");
    let root = tempfile::tempdir().expect("tempdir");
    let settings = settings_with_choice_registry(
        root.path(),
        codanna::decision::DecisionPoint::RecallRerank,
        0.75,
        0.45,
        &stub.url,
    );
    let backend = codanna::decision::endpoints::backend_for(
        codanna::decision::ModelRole::Decision,
        &settings,
    )
    .expect("remote backend resolves");
    let records: Vec<_> = (0..3)
        .map(|i| {
            let text = format!("alpha number {i}");
            let mut item = common::make_item(
                "src/lib.rs",
                &format!("s{i}"),
                i as u32 + 1,
                10,
                "Function",
                &text,
                &text,
                codanna::query::Freshness::Fresh,
                0,
                None,
                false,
            );
            item.judge = Some(codanna::explain::evidence::JudgeMark {
                label: "relevant".to_string(),
                confidence: 0.9,
                rung: "judged".to_string(),
            });
            codanna::explain::adapter::source::to_generic_record(&item)
        })
        .collect();
    let query = fluent_grounding::grounded::Query::new("what is foo");
    let plan = fluent_grounding::grounded::Plan::new("what is foo", "definition");
    let slot = Arc::new(std::sync::Mutex::new(None));
    let stage = codanna::explain::adapter::decision::CodannaChoiceStage::new(
        backend,
        Arc::clone(&settings),
        false,
    )
    .with_analysis(slot);
    let outcome = stage
        .choose(ChoiceInput {
            query: &query,
            plan: &plan,
            records: &records,
        })
        .await;
    assert_eq!(
        outcome.position,
        Some(1),
        "earned authority floats the calibrated winner even in structured mode"
    );
    assert!(
        outcome
            .gaps
            .iter()
            .any(|gap| gap.kind.as_str() == "choice-floated"),
        "floated outcome is named: {:?}",
        outcome.gaps
    );
    assert!(
        outcome
            .marks
            .iter()
            .any(|(_, mark)| mark.rung.as_deref() == Some("choice")),
        "winner carries the choice rung"
    );
    assert!(!outcome.degraded);

    // An entry for a sibling point never authorizes rerank choice.
    let other_root = tempfile::tempdir().expect("tempdir");
    let other = settings_with_choice_registry(
        other_root.path(),
        codanna::decision::DecisionPoint::SteerDisambiguate,
        0.75,
        0.45,
        &stub.url,
    );
    let backend =
        codanna::decision::endpoints::backend_for(codanna::decision::ModelRole::Decision, &other)
            .expect("remote backend resolves");
    let slot = Arc::new(std::sync::Mutex::new(None));
    let stage = codanna::explain::adapter::decision::CodannaChoiceStage::new(
        backend,
        Arc::clone(&other),
        false,
    )
    .with_analysis(slot);
    let outcome = stage
        .choose(ChoiceInput {
            query: &query,
            plan: &plan,
            records: &records,
        })
        .await;
    assert!(
        outcome.position.is_none(),
        "unregistered point stays shadow keep-all"
    );
    assert!(
        outcome
            .gaps
            .iter()
            .any(|gap| gap.kind.as_str() == "choice-shadow"),
        "shadow skip is named: {:?}",
        outcome.gaps
    );
}
