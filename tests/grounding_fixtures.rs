//! Grounding fixture corpus checks: metadata shape, hermetic explain
//! snapshots over fixture bytes, and read-only serving invariants.

use codanna::explain::{ExplainArgs, ExplainBody};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

fn fixture_json() -> serde_json::Value {
    let raw = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/grounding_sources.json"
    ))
    .expect("fixture metadata readable");
    serde_json::from_str(&raw).expect("fixture metadata parses as JSON")
}

#[test]
fn fixture_cases_cover_every_route_with_unique_ids() {
    let meta = fixture_json();
    assert_eq!(meta["version"], 1);
    let cases = meta["cases"].as_array().expect("cases array");
    assert!(!cases.is_empty(), "fixture corpus must not be empty");
    let mut ids = HashSet::new();
    let mut routes = HashSet::new();
    for case in cases {
        let id = case["id"].as_str().expect("case id");
        assert!(ids.insert(id.to_string()), "duplicate fixture case id {id}");
        let query = case["query"].as_str().expect("case query");
        assert!(
            !query.trim().is_empty(),
            "case {id} query must not be empty"
        );
        routes.insert(case["route"].as_str().expect("case route").to_string());
    }
    for required in [
        "code",
        "docs",
        "docs-only",
        "chat-off",
        "unavailable-source",
    ] {
        assert!(
            routes.contains(required),
            "fixture corpus must cover route {required}"
        );
    }
    for (key, rel) in meta["fixtures"].as_object().expect("fixtures map") {
        let rel = rel.as_str().expect("fixture path");
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
        assert!(
            path.is_file(),
            "fixture {key} missing at {}",
            path.display()
        );
    }
}

struct FixtureWorkspace {
    _dir: tempfile::TempDir,
    settings: std::sync::Arc<codanna::config::Settings>,
    facade: codanna::indexing::IndexFacade,
}

fn fixture_workspace() -> FixtureWorkspace {
    let dir = tempfile::tempdir().expect("tempdir");
    for name in ["worker.rs", "guide.md"] {
        let src = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/grounding")
            .join(name);
        std::fs::copy(&src, dir.path().join(name)).expect("copy fixture");
    }
    let settings = codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let settings = std::sync::Arc::new(settings);
    let mut facade = codanna::indexing::IndexFacade::new(std::sync::Arc::clone(&settings))
        .expect("facade builds");
    facade
        .index_file(dir.path().join("worker.rs").to_str().expect("utf8 path"))
        .expect("fixture indexes");
    FixtureWorkspace {
        _dir: dir,
        settings,
        facade,
    }
}

fn args(query: &str, chat: bool) -> ExplainArgs {
    ExplainArgs {
        query: query.split_whitespace().map(str::to_string).collect(),
        json: true,
        plan_only: false,
        limit: Some(8),
        chat,
        trace: false,
        rounds: None,
        round_chars: None,
    }
}

fn answer_value(ws: &FixtureWorkspace, query: &str) -> serde_json::Value {
    let out = codanna::explain::answer_without_vector_precondition(&args(query, false), &ws.facade)
        .expect("fixture explain answers");
    assert!(
        out.notes.is_empty(),
        "chat-off serving carries no capability notes"
    );
    match out.body {
        ExplainBody::Json(body) => serde_json::from_str(&body).expect("answer JSON parses"),
        ExplainBody::Markdown(_) => panic!("JSON body requested"),
    }
}

fn snapshot(root: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    fn walk(base: &Path, dir: &Path, out: &mut Vec<(PathBuf, Vec<u8>)>) {
        let mut entries: Vec<_> = std::fs::read_dir(dir)
            .expect("read dir")
            .filter_map(Result::ok)
            .collect();
        entries.sort_by_key(|e| e.path());
        for entry in entries {
            let path = entry.path();
            if path.is_dir() {
                walk(base, &path, out);
            } else if path.is_file() {
                let rel = path.strip_prefix(base).expect("relative").to_path_buf();
                out.push((rel, std::fs::read(&path).expect("read file")));
            }
        }
    }
    let mut out = Vec::new();
    // The index directory is serving state; snapshot the workspace source
    // tree plus the index path listing separately via caller expectations.
    walk(root, root, &mut out);
    out
}

#[test]
fn code_fixture_answers_with_live_citation() {
    let ws = fixture_workspace();
    let value = answer_value(&ws, "what does worker_step do");
    let citations: Vec<&str> = value["evidence"]
        .as_array()
        .expect("evidence array")
        .iter()
        .filter_map(|row| row["citation"].as_str())
        .collect();
    assert!(
        citations.contains(&"worker.rs :: worker_step"),
        "code fixture must cite the live definition, got {citations:?}"
    );
}

#[test]
fn docs_fixture_document_path_answers() {
    let ws = fixture_workspace();
    let value = answer_value(&ws, "guide.md");
    assert_eq!(value["scope"], "document");
    let doc_citations: Vec<&str> = value["docs"]
        .as_array()
        .expect("docs array")
        .iter()
        .filter_map(|doc| doc["citation"].as_str())
        .collect();
    assert!(
        doc_citations.contains(&"guide.md :: Scheduling contract"),
        "docs fixture must cite the contract section, got {doc_citations:?}"
    );
}

#[test]
fn document_question_bypasses_vector_refusal_loudly_but_code_question_refuses() {
    let ws = fixture_workspace();
    // The fixture index is lexical-only (no vectors): a document-path
    // question serves from live documentation with a named diminished
    // capability, while a code question keeps the fail-closed refusal.
    let docs_args = ExplainArgs {
        query: vec!["guide.md".to_string()],
        json: true,
        plan_only: false,
        limit: Some(8),
        chat: false,
        trace: false,
        rounds: None,
        round_chars: None,
    };
    let out = codanna::explain::answer(&docs_args, &ws.facade)
        .expect("document question bypasses the vector refusal");
    let value = match &out.body {
        ExplainBody::Json(body) => {
            serde_json::from_str::<serde_json::Value>(body).expect("JSON parses")
        }
        ExplainBody::Markdown(_) => panic!("JSON requested"),
    };
    assert_eq!(value["scope"], "document");
    let gap_kinds: Vec<&str> = value["gaps"]
        .as_array()
        .expect("gaps array")
        .iter()
        .filter_map(|gap| gap["kind"].as_str())
        .collect();
    assert!(
        gap_kinds.contains(&"source-unavailable"),
        "bypass must name the diminished capability: {gap_kinds:?}"
    );
    assert!(
        out.notes.iter().any(|note| note.contains("diminished")),
        "bypass notes must name diminished capability: {:?}",
        out.notes
    );

    let code_args = ExplainArgs {
        query: vec![
            "what".into(),
            "does".into(),
            "worker_step".into(),
            "do".into(),
        ],
        json: true,
        plan_only: false,
        limit: Some(8),
        chat: false,
        trace: false,
        rounds: None,
        round_chars: None,
    };
    let refused = match codanna::explain::answer(&code_args, &ws.facade) {
        Ok(_) => panic!("code question must refuse without vectors"),
        Err(detail) => detail,
    };
    assert!(
        refused.contains("requires working embeddings"),
        "code refusal stays fail-closed: {refused}"
    );
}

#[test]
fn procedure_question_without_document_store_still_requires_vectors() {
    let ws = fixture_workspace();
    assert!(!ws.facade.settings().index_path.join("documents").exists());
    let args = ExplainArgs {
        query: vec!["what are the steps to install the worker?".into()],
        json: true,
        plan_only: false,
        limit: Some(8),
        chat: false,
        trace: false,
        rounds: None,
        round_chars: None,
    };
    let detail = codanna::explain::answer(&args, &ws.facade)
        .err()
        .expect("a how-to frame alone cannot bypass required vectors");
    assert!(detail.contains("requires working embeddings"), "{detail}");
}

fn index_purpose(ws: &FixtureWorkspace, rel: &str, text: &str) {
    let body = std::fs::read_to_string(ws._dir.path().join(rel)).expect("source readable");
    let record = codanna::purpose::PurposeRecord::new(
        codanna::purpose::PurposeSubject::File(std::path::PathBuf::from(rel)),
        text,
        codanna::purpose::PurposeOrigin::CommentDerived,
        codanna::purpose::PurposeReviewState::Unreviewed,
        codanna::purpose::source_hash_for_text(&body),
    );
    ws.facade
        .index_purpose_metadata(&record)
        .expect("purpose indexes");
}

#[test]
fn purpose_only_question_answers_from_metadata_without_code_rows() {
    let ws = fixture_workspace();
    index_purpose(&ws, "worker.rs", "Depot roster timetable coordination");
    let value = answer_value(&ws, "depot roster timetable");
    let doc_citations: Vec<&str> = value["docs"]
        .as_array()
        .expect("docs array")
        .iter()
        .filter_map(|doc| doc["citation"].as_str())
        .collect();
    assert!(
        doc_citations.contains(&"worker.rs :: file purpose"),
        "purpose metadata must answer when code has no rows: {doc_citations:?}"
    );
}

#[test]
fn healthy_code_answer_is_not_displaced_by_purpose_metadata() {
    let ws = fixture_workspace();
    index_purpose(&ws, "worker.rs", "Depot roster timetable coordination");
    let value = answer_value(&ws, "what does worker_step do");
    assert_eq!(value["evidence"][0]["citation"], "worker.rs :: worker_step");
    let doc_citations: Vec<&str> = value["docs"]
        .as_array()
        .map(|docs| {
            docs.iter()
                .filter_map(|doc| doc["citation"].as_str())
                .collect()
        })
        .unwrap_or_default();
    assert!(
        !doc_citations.contains(&"worker.rs :: file purpose"),
        "purpose docs never serve beside healthy code rows: {doc_citations:?}"
    );
}

#[test]
fn archived_purpose_metadata_stays_labelled() {
    let ws = fixture_workspace();
    let record = codanna::purpose::PurposeRecord::new(
        codanna::purpose::PurposeSubject::File(std::path::PathBuf::from("gone.rs")),
        "Depot roster timetable archive",
        codanna::purpose::PurposeOrigin::Synthesized,
        codanna::purpose::PurposeReviewState::Unreviewed,
        "missing-hash",
    );
    ws.facade.index_purpose_metadata(&record).expect("indexes");
    let value = answer_value(&ws, "depot roster timetable");
    let gap_kinds: Vec<&str> = value["gaps"]
        .as_array()
        .expect("gaps array")
        .iter()
        .filter_map(|gap| gap["kind"].as_str())
        .collect();
    assert!(
        gap_kinds.contains(&"archived-metadata"),
        "archived purpose metadata must name its gap: {gap_kinds:?}"
    );
}

#[test]
fn stale_purpose_metadata_stays_labelled() {
    let ws = fixture_workspace();
    let record = codanna::purpose::PurposeRecord::new(
        codanna::purpose::PurposeSubject::File(std::path::PathBuf::from("worker.rs")),
        "Depot roster timetable coordination",
        codanna::purpose::PurposeOrigin::CommentDerived,
        codanna::purpose::PurposeReviewState::Unreviewed,
        "hash-of-older-bytes",
    );
    ws.facade.index_purpose_metadata(&record).expect("indexes");
    let value = answer_value(&ws, "depot roster timetable");
    let gap_kinds: Vec<&str> = value["gaps"]
        .as_array()
        .expect("gaps array")
        .iter()
        .filter_map(|gap| gap["kind"].as_str())
        .collect();
    assert!(
        gap_kinds.contains(&"stale-excerpt"),
        "stale purpose metadata must name its gap: {gap_kinds:?}"
    );
}

#[test]
fn unanswerable_question_abstains_without_inventing_evidence() {
    let ws = fixture_workspace();
    let value = answer_value(&ws, "what does a zorblax quuxifier transmute");
    let gap_kinds: Vec<&str> = value["gaps"]
        .as_array()
        .expect("gaps array")
        .iter()
        .filter_map(|gap| gap["kind"].as_str())
        .collect();
    assert!(
        gap_kinds.contains(&"abstain"),
        "unanswerable control must abstain (leads may serve, labelled): {gap_kinds:?}"
    );
}

fn answer_markdown(ws: &FixtureWorkspace, query: &str) -> String {
    let mut args = args(query, false);
    args.json = false;
    let out = codanna::explain::answer_without_vector_precondition(&args, &ws.facade)
        .expect("markdown answers");
    match out.body {
        ExplainBody::Markdown(body) => body,
        ExplainBody::Json(_) => panic!("markdown requested"),
    }
}

#[test]
fn markdown_renders_purpose_heading_without_line_span() {
    let ws = fixture_workspace();
    index_purpose(&ws, "worker.rs", "Depot roster timetable coordination");
    let markdown = answer_markdown(&ws, "depot roster timetable");
    assert!(
        markdown.contains("worker.rs :: file purpose"),
        "doc-led purpose answers cite the metadata identity: {markdown}"
    );
    assert!(
        !markdown.contains("lines 0-0"),
        "purpose docs carry no invented line span: {markdown}"
    );
    assert!(
        markdown.contains("Depot roster timetable coordination"),
        "purpose text serves in the body: {markdown}"
    );
}

#[test]
fn markdown_bypass_caveat_renders_once_while_json_stays_complete() {
    let ws = fixture_workspace();
    let mut md_args = args("guide.md", false);
    md_args.json = false;
    let out = codanna::explain::answer(&md_args, &ws.facade).expect("bypass answers");
    let markdown = match out.body {
        ExplainBody::Markdown(body) => body,
        ExplainBody::Json(_) => panic!("markdown requested"),
    };
    assert_eq!(
        markdown.matches("capability diminished").count(),
        1,
        "degradation caveat renders exactly once inline: {markdown}"
    );
    let json_out = codanna::explain::answer(&args("guide.md", false), &ws.facade)
        .expect("bypass JSON answers");
    let value = match json_out.body {
        ExplainBody::Json(body) => {
            serde_json::from_str::<serde_json::Value>(&body).expect("JSON parses")
        }
        ExplainBody::Markdown(_) => panic!("JSON requested"),
    };
    let unavailable = value["gaps"]
        .as_array()
        .expect("gaps")
        .iter()
        .filter(|gap| gap["kind"] == "source-unavailable")
        .count();
    assert!(unavailable >= 1, "JSON twin keeps every degradation gap");
}

#[test]
fn markdown_twin_is_more_concise_than_json_twin() {
    let ws = fixture_workspace();
    index_purpose(&ws, "worker.rs", "Depot roster timetable coordination");
    for query in [
        "what does worker_step do",
        "depot roster timetable",
        "guide.md",
    ] {
        let markdown = answer_markdown(&ws, query);
        let json = answer_value(&ws, query);
        let json_text = json.to_string();
        eprintln!(
            "CONCISION query={query:?} markdown_chars={} json_chars={}",
            markdown.len(),
            json_text.len()
        );
        assert!(
            markdown.len() < json_text.len(),
            "markdown twin must stay the concise view for {query:?}"
        );
    }
}

#[test]
fn explain_serving_leaves_workspace_and_index_untouched() {
    let ws = fixture_workspace();
    let before = snapshot(ws._dir.path());
    let index_before: Vec<PathBuf> = snapshot(&ws.settings.index_path)
        .into_iter()
        .map(|(rel, _)| rel)
        .collect();
    let _ = answer_value(&ws, "what does worker_step do");
    let _ = answer_value(&ws, "guide.md");
    assert_eq!(snapshot(ws._dir.path()), before, "explain must not write");
    let index_after: Vec<PathBuf> = snapshot(&ws.settings.index_path)
        .into_iter()
        .map(|(rel, _)| rel)
        .collect();
    assert_eq!(
        index_after, index_before,
        "explain must not write the index"
    );
    assert!(
        !ws._dir
            .path()
            .join(".codanna/interpret-cache.json")
            .exists()
            && !ws.settings.index_path.join("interpret-cache.json").exists(),
        "read-only serving creates no interpretation cache"
    );
}
