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
        false,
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
        false,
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
        false,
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
async fn branch_context_does_not_dial_models_when_disabled_or_no_chat() {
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
        true,
        false,
        true,
    )
    .await
    .expect("live answer");
    assert_eq!(chat_stub.dials(), 0, "--no-chat stays zero-dial");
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
