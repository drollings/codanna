//! Joint chat-analyst + decision-model prompt composition.

#[path = "common/mod.rs"]
mod common;

use std::collections::HashMap;
use std::sync::Arc;

fn words(question: &str) -> Vec<String> {
    question.split_whitespace().map(str::to_string).collect()
}

fn branch_workspace() -> (
    tempfile::TempDir,
    Arc<codanna::config::Settings>,
    Arc<codanna::indexing::IndexFacade>,
) {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::copy("tests/fixtures/simple.rs", dir.path().join("simple.rs"))
        .expect("copy simple.rs fixture");
    let docs_dir = dir.path().join("docs");
    std::fs::create_dir_all(&docs_dir).expect("docs dir");
    std::fs::write(
        docs_dir.join("guide.md"),
        "# Multiply Guide\n\nGuide introduction.\n\n## Multiply operation\n\nMultiply multiplies numbers by repeated addition. The multiply function explains multiplication.\n",
    )
    .expect("guide writes");
    let settings = Arc::new(codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        documents: codanna::documents::DocumentsConfig {
            enabled: true,
            tree_primary: true,
            collections: HashMap::from([(
                "docs".to_string(),
                codanna::documents::CollectionConfig {
                    paths: vec![docs_dir.clone()],
                    patterns: vec!["**/*.md".to_string()],
                    ..Default::default()
                },
            )]),
            ..Default::default()
        },
        ..Default::default()
    });
    let mut facade = codanna::indexing::IndexFacade::new(Arc::clone(&settings)).expect("facade");
    facade
        .index_file(dir.path().join("simple.rs").to_str().expect("utf8"))
        .expect("index code");
    let store_path = settings.index_path.join("documents");
    let mut store = codanna::documents::DocumentStore::new(
        &store_path,
        codanna::vector::VectorDimension::new(4).expect("dimension"),
    )
    .expect("store opens");
    let collection = settings
        .documents
        .collections
        .get("docs")
        .expect("collection");
    store
        .index_collection(
            "docs",
            collection,
            &codanna::documents::ChunkingConfig::default(),
        )
        .expect("index docs");
    (dir, settings, Arc::new(facade))
}

fn model_settings(
    live: &common::LiveWorkspace,
    chat: Option<&common::ChatStub>,
    decision: &common::DecisionStub,
) -> Arc<codanna::config::Settings> {
    let mut settings = (*live.settings).clone();
    settings.models.chat.enabled = chat.is_some();
    if let Some(chat) = chat {
        settings.models.chat.base_url = chat.url.clone();
        settings.models.chat.model = "test-model".to_string();
    }
    settings.models.decision.enabled = true;
    settings.models.decision.backend = "remote".to_string();
    settings.models.decision.base_url = decision.url.clone();
    settings.models.decision.model = "test-model".to_string();
    Arc::new(settings)
}

#[tokio::test(flavor = "multi_thread")]
async fn decision_state_carries_deterministic_route_context() {
    let decision_stub = common::DecisionStub::canned("1", "relevant");
    let live = common::live_workspace();
    let settings = model_settings(&live, None, &decision_stub);
    let question = "what is multiply";
    let planned = codanna::explain::plan(&words(question)).expect("plans");
    let intent = codanna::query::classify(question).intent;
    let facade = Arc::new(
        codanna::indexing::IndexFacade::new(Arc::clone(&settings)).expect("facade re-opens"),
    );
    let _ = codanna::explain::adapter::live::answer_live_generic(
        question,
        intent,
        &planned,
        facade,
        Arc::clone(&settings),
        8,
        true,
        false,
    )
    .await
    .expect("live answer");
    let bodies = decision_stub.received();
    assert!(!bodies.is_empty(), "decision judged the pool");
    assert!(
        bodies.iter().any(|body| {
            body.contains("context: intent=")
                && body.contains("scope=")
                && body.contains("terms=")
                && body.contains("candidates=")
        }),
        "decision state includes bounded route+ candidate context: {bodies:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn analyst_hypothesis_frames_post_rescue_decision_judgment() {
    let chat_stub = common::ChatStub::canned(
        r#"{"nature":"callable","operation":"mechanism","question":"disambiguation","probes":["multiply"]}"#,
    );
    let decision_stub = common::DecisionStub::canned("1", "irrelevant");
    let live = common::live_workspace();
    let settings = model_settings(&live, Some(&chat_stub), &decision_stub);
    let question = "how does floating point multiply work";
    let planned = codanna::explain::plan(&words(question)).expect("plans");
    let intent = codanna::query::classify(question).intent;
    let facade = Arc::new(
        codanna::indexing::IndexFacade::new(Arc::clone(&settings)).expect("facade re-opens"),
    );
    let (native, _generic, _calls, _) = codanna::explain::adapter::live::answer_live_generic(
        question,
        intent,
        &planned,
        facade,
        Arc::clone(&settings),
        8,
        true,
        true,
    )
    .await
    .expect("live answer");
    assert!(
        native
            .investigation
            .analyst
            .as_ref()
            .and_then(|report| report.hypothesis.as_ref())
            .is_some(),
        "validated analyst hypothesis surfaced"
    );
    assert!(chat_stub.dials() >= 1, "chat analyst dialed in rescue");
    let bodies = decision_stub.received();
    assert!(
        bodies.iter().any(|body| {
            body.contains("analyst: nature=callable, operation=mechanism, question=disambiguation")
        }),
        "post-rescue judgment state carries the analyst hypothesis: {bodies:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn decision_state_carries_bounded_branch_context_without_extra_dials() {
    let decision_stub = common::DecisionStub::canned("1", "relevant");
    let (_dir, settings, facade) = branch_workspace();
    let mut settings = (*settings).clone();
    settings.models.chat.enabled = false;
    settings.models.decision.enabled = true;
    settings.models.decision.backend = "remote".to_string();
    settings.models.decision.base_url = decision_stub.url.clone();
    settings.models.decision.model = "test-model".to_string();
    let settings = Arc::new(settings);
    let question = "what is multiply";
    let planned = codanna::explain::plan(&words(question)).expect("plans");
    let intent = codanna::query::classify(question).intent;
    let (native, _generic, _calls, _) = codanna::explain::adapter::live::answer_live_generic(
        question,
        intent,
        &planned,
        facade,
        Arc::clone(&settings),
        8,
        true,
        false,
    )
    .await
    .expect("live answer");
    assert!(
        !native.investigation.document_branches.is_empty(),
        "retrieval carries tree branch orientation into investigation"
    );
    let bodies = decision_stub.received();
    assert!(
        bodies.iter().any(|body| {
            body.contains("[branches:")
                && body.contains("docs/guide.md")
                && body.contains("Multiply Guide > Multiply operation")
        }),
        "decision state carries bounded branch outline context: {bodies:?}"
    );
    assert!(
        !decision_stub
            .received()
            .iter()
            .any(|body| body.contains("Branches:") && body.len() > 20_000),
        "branch context stays bounded inside decision excerpts"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn branch_context_does_not_dial_models_when_disabled_or_chat_off() {
    let chat_stub = common::ChatStub::canned("unused");
    let (_dir, settings, facade) = branch_workspace();
    let mut settings = (*settings).clone();
    settings.models.chat.enabled = true;
    settings.models.chat.base_url = chat_stub.url.clone();
    settings.models.chat.model = "test-model".to_string();
    settings.models.decision.enabled = false;
    let settings = Arc::new(settings);
    let question = "what is multiply";
    let planned = codanna::explain::plan(&words(question)).expect("plans");
    let intent = codanna::query::classify(question).intent;
    let (native, _generic, _calls, _) = codanna::explain::adapter::live::answer_live_generic(
        question,
        intent,
        &planned,
        facade,
        Arc::clone(&settings),
        8,
        false,
        false,
    )
    .await
    .expect("live answer");
    assert_eq!(chat_stub.dials(), 0, "chat off stays zero-dial");
    assert!(
        !native.docs.is_empty(),
        "tree docs still serve without models"
    );
    let json = serde_json::to_value(&native.investigation).expect("investigation json");
    assert!(
        json.get("document_branches")
            .and_then(|value| value.as_array())
            .is_some_and(|branches| !branches.is_empty()),
        "branch context is exposed additively in investigation JSON: {json}"
    );
}

fn save_recall_registry(settings: &codanna::config::Settings, act: f64, review: f64) {
    use codanna::decision::{fingerprint_for, goldens_hash, registry_path};
    use fluent_decision::decision::{
        CalibrationRegistry, CorpusProvenance, GateReport, RegistryEntry, ThresholdSet,
    };
    let point = codanna::decision::DecisionPoint::RecallRelevance;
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
            dataset: goldens_hash(),
        },
        dataset: goldens_hash(),
    });
    let path = registry_path(settings);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("registry parent");
    }
    registry.save(&path).expect("registry saves");
}

#[tokio::test(flavor = "multi_thread")]
async fn earned_relevance_authority_suppresses_only_with_registry_and_enforce_mode() {
    let decision_stub = common::DecisionStub::canned("1", "irrelevant");
    let live = common::live_workspace();
    let question = "what is multiply";
    let planned = codanna::explain::plan(&words(question)).expect("plans");
    let intent = codanna::query::classify(question).intent;

    // Control: shadow mode with the same model/stub keeps every row.
    let shadow = {
        let mut settings = (*live.settings).clone();
        settings.models.decision.enabled = true;
        settings.models.decision.backend = "remote".to_string();
        settings.models.decision.base_url = decision_stub.url.clone();
        settings.models.decision.model = "test-model".to_string();
        settings.models.decision.mode = "shadow".to_string();
        Arc::new(settings)
    };
    let facade = Arc::new(
        codanna::indexing::IndexFacade::new(Arc::clone(&shadow)).expect("facade re-opens"),
    );
    let (shadow_native, shadow_generic, _, _) =
        codanna::explain::adapter::live::answer_live_generic(
            question,
            intent,
            &planned,
            facade,
            Arc::clone(&shadow),
            8,
            true,
            false,
        )
        .await
        .expect("shadow answer");
    assert!(!shadow_generic.records.is_empty(), "shadow serves rows");
    assert_eq!(
        shadow_native.provenance.auth,
        "shadow: advisory keep-all, no drops"
    );

    // Earned: enforce + passing registry entry suppresses the irrelevant row.
    let earned = {
        let mut settings = (*live.settings).clone();
        settings.models.decision.enabled = true;
        settings.models.decision.backend = "remote".to_string();
        settings.models.decision.base_url = decision_stub.url.clone();
        settings.models.decision.model = "test-model".to_string();
        settings.models.decision.mode = "enforce".to_string();
        settings.models.decision_gates.suppress = true;
        settings.models.decision.threshold_act = 0.75;
        settings.models.decision.threshold_review = 0.45;
        save_recall_registry(&settings, 0.75, 0.45);
        Arc::new(settings)
    };
    let facade = Arc::new(
        codanna::indexing::IndexFacade::new(Arc::clone(&earned)).expect("facade re-opens"),
    );
    let (earned_native, earned_generic, _, _) =
        codanna::explain::adapter::live::answer_live_generic(
            question,
            intent,
            &planned,
            facade,
            Arc::clone(&earned),
            8,
            true,
            false,
        )
        .await
        .expect("earned answer");
    assert!(
        earned_generic.records.len() < shadow_generic.records.len(),
        "earned relevance drops confident irrelevant rows"
    );
    assert!(
        earned_generic
            .gaps
            .iter()
            .any(|gap| gap.detail.contains("withheld by judgment enforce")),
        "suppression is named in the gap ledger: {:?}",
        earned_generic.gaps
    );
    assert!(
        earned_native
            .provenance
            .auth
            .starts_with("calibrated: recall.relevance authorized"),
        "authority line names the earned point: {}",
        earned_native.provenance.auth
    );

    // Enforce mode without a passing registry entry stays shadow keep-all.
    let unearned = {
        let mut settings = (*live.settings).clone();
        settings.models.decision.enabled = true;
        settings.models.decision.backend = "remote".to_string();
        settings.models.decision.base_url = decision_stub.url.clone();
        settings.models.decision.model = "test-model".to_string();
        settings.models.decision.mode = "enforce".to_string();
        std::fs::remove_file(codanna::decision::registry_path(&settings)).ok();
        Arc::new(settings)
    };
    let facade = Arc::new(
        codanna::indexing::IndexFacade::new(Arc::clone(&unearned)).expect("facade re-opens"),
    );
    let (unearned_native, unearned_generic, _, _) =
        codanna::explain::adapter::live::answer_live_generic(
            question,
            intent,
            &planned,
            facade,
            Arc::clone(&unearned),
            8,
            true,
            false,
        )
        .await
        .expect("unearned answer");
    assert_eq!(
        unearned_generic.records.len(),
        shadow_generic.records.len(),
        "unregistered enforce mode stays shadow keep-all"
    );
    assert_eq!(
        unearned_native.provenance.auth,
        "shadow: advisory keep-all, no drops"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn judge_labels_never_change_deterministic_membership_order_or_citations() {
    let live = common::live_workspace();
    let question = "how does multiply work";
    let planned = codanna::explain::plan(&words(question)).expect("plans");
    let intent = codanna::query::classify(question).intent;

    async fn run(
        live: &common::LiveWorkspace,
        question: &str,
        planned: &codanna::explain::plan::ExplainPlan,
        intent: codanna::query::Intent,
        stub: Option<&common::DecisionStub>,
    ) -> (
        codanna::explain::render::Answer,
        fluent_grounding::grounded::GroundedAnswer,
    ) {
        let mut settings = (*live.settings).clone();
        if let Some(stub) = stub {
            settings.models.decision.enabled = true;
            settings.models.decision.backend = "remote".to_string();
            settings.models.decision.base_url = stub.url.clone();
            settings.models.decision.model = "test-model".to_string();
            settings.models.decision.mode = "shadow".to_string();
        } else {
            settings.models.decision.enabled = false;
        }
        let settings = Arc::new(settings);
        let facade = Arc::new(
            codanna::indexing::IndexFacade::new(Arc::clone(&settings)).expect("facade re-opens"),
        );
        let (native, generic, _, _) = codanna::explain::adapter::live::answer_live_generic(
            question,
            intent,
            planned,
            facade,
            settings,
            8,
            stub.is_some(),
            false,
        )
        .await
        .expect("live answer");
        (native, generic)
    }

    let relevant_stub = common::DecisionStub::canned("second", "relevant");
    let irrelevant_stub = common::DecisionStub::canned("third", "irrelevant");
    let (off_native, off_generic) = run(&live, question, &planned, intent, None).await;
    let (rel_native, rel_generic) =
        run(&live, question, &planned, intent, Some(&relevant_stub)).await;
    let (irr_native, irr_generic) =
        run(&live, question, &planned, intent, Some(&irrelevant_stub)).await;

    let core = |native: &codanna::explain::render::Answer| {
        native
            .evidence
            .iter()
            .map(|item| {
                (
                    item.file.clone(),
                    item.symbol.clone(),
                    item.symbol_id,
                    item.excerpt.clone(),
                )
            })
            .collect::<Vec<_>>()
    };
    let generic_core = |generic: &fluent_grounding::grounded::GroundedAnswer| {
        generic
            .records
            .iter()
            .map(|record| {
                (
                    record.id.as_str().to_string(),
                    record.citation.key.clone(),
                    record.text.clone(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(core(&off_native), core(&rel_native));
    assert_eq!(core(&off_native), core(&irr_native));
    assert_eq!(generic_core(&off_generic), generic_core(&rel_generic));
    assert_eq!(generic_core(&off_generic), generic_core(&irr_generic));
    let citations = |native: &codanna::explain::render::Answer| {
        native
            .evidence
            .iter()
            .map(|item| format!("{} :: {}", item.file, item.symbol))
            .collect::<Vec<_>>()
    };
    assert_eq!(citations(&off_native), citations(&rel_native));
    assert_eq!(citations(&rel_native), citations(&irr_native));
    assert!(
        !rel_native.evidence.is_empty(),
        "fixture pool is non-empty; shadow labels must not withhold"
    );
}
