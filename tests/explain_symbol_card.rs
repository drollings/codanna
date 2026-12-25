//! Express single-symbol lookups expose the same metadata, relationship
//! citations, descriptions, and bounded body snippet in one explain call.

use codanna::config::Settings;
use codanna::explain::{ExplainArgs, ExplainBody, answer_without_vector_precondition};
use codanna::indexing::IndexFacade;
use std::sync::Arc;

fn fixture(files: &[(&str, &str)]) -> (tempfile::TempDir, IndexFacade) {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut paths = Vec::new();
    for (name, body) in files {
        let path = dir.path().join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("mkdir");
        }
        std::fs::write(&path, body).expect("write fixture");
        paths.push(path);
    }
    let settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let mut facade = IndexFacade::new(Arc::new(settings)).expect("facade builds");
    for path in paths {
        facade
            .index_file(path.to_str().expect("utf8"))
            .expect("index fixture");
    }
    (dir, facade)
}

fn run(query: &str, json: bool, facade: &IndexFacade) -> (String, Option<serde_json::Value>) {
    let args = ExplainArgs {
        query: query.split_whitespace().map(str::to_string).collect(),
        json,
        plan_only: false,
        limit: Some(8),
        chat: false,
        trace: false,
        rounds: None,
        round_chars: None,
    };
    let out = answer_without_vector_precondition(&args, facade).expect("answer builds");
    match out.body {
        ExplainBody::Json(body) => (
            body.clone(),
            Some(serde_json::from_str(&body).expect("json parses")),
        ),
        ExplainBody::Markdown(body) => (body, None),
    }
}

#[test]
fn struct_lookup_includes_description_members_snippet_and_card_fields() {
    let (_dir, facade) = fixture(&[(
        "src/widget.rs",
        "/// Widget keeps one value.\npub struct Widget {\n    value: u32,\n}\nimpl Widget {\n    /// Returns the incremented value.\n    pub fn bump(&self) -> u32 {\n        self.value + 1\n    }\n}\n/// Calls the widget bump.\npub fn run_widget() {\n    let widget = Widget { value: 1 };\n    let _ = widget.bump();\n}\n",
    )]);
    let (markdown, _) = run("Widget", false, &facade);
    assert!(
        markdown.contains("Widget keeps one value."),
        "brief description is shown:\n{markdown}"
    );
    assert!(
        markdown.contains("Module: `crate::widget`") || markdown.contains("Module: `"),
        "module metadata is shown:\n{markdown}"
    );
    assert!(
        markdown.contains("lines 2-4"),
        "line span is shown:\n{markdown}"
    );
    assert!(
        markdown.contains("Visibility: Public"),
        "visibility is shown:\n{markdown}"
    );
    assert!(
        markdown.contains("## Code"),
        "struct body is shown:\n{markdown}"
    );
    assert!(
        markdown.contains("value: u32"),
        "struct fields are shown:\n{markdown}"
    );
    assert!(
        markdown.contains("## Relationships") && markdown.contains("Defines (1):"),
        "member citations are shown:\n{markdown}"
    );
    assert!(
        markdown.contains("src/widget.rs :: bump"),
        "member citation identity is kept:\n{markdown}"
    );
    assert!(
        markdown.contains("pub fn bump(&self) -> u32"),
        "defined member signature is shown:\n{markdown}"
    );

    let (_, value) = run("Widget", true, &facade);
    let value = value.expect("json");
    let card = &value["investigation"]["symbol_context"];
    assert_eq!(card["symbol"]["name"], "Widget");
    assert_eq!(card["relationships"]["defines"][0]["name"], "bump");
}

#[test]
fn function_lookup_includes_body_window_and_callers() {
    let (_dir, facade) = fixture(&[(
        "src/widget.rs",
        "pub struct Widget {\n    value: u32,\n}\nimpl Widget {\n    /// Returns the incremented value.\n    pub fn bump(&self) -> u32 {\n        self.value + 1\n    }\n}\npub fn run_widget() {\n    let widget = Widget { value: 1 };\n    let _ = widget.bump();\n}\n",
    )]);
    let (markdown, _) = run("Widget.bump", false, &facade);
    assert!(
        markdown.contains("`src/widget.rs :: bump`"),
        "method citation is present:\n{markdown}"
    );
    assert!(
        markdown.contains("## Code") && markdown.contains("self.value + 1"),
        "function body snippet is included:\n{markdown}"
    );
    assert!(
        markdown.contains("## Relationships"),
        "relationship card is included:\n{markdown}"
    );
    assert!(
        markdown.contains("Called by (1):") && markdown.contains("src/widget.rs :: run_widget"),
        "caller citation is included:\n{markdown}"
    );

    let (_, value) = run("Widget.bump", true, &facade);
    let value = value.expect("json");
    let card = &value["investigation"]["symbol_context"];
    assert_eq!(card["symbol"]["name"], "bump");
    assert_eq!(
        card["relationships"]["called_by"][0][0]["name"],
        "run_widget"
    );
}

#[test]
fn long_function_snippet_serves_the_whole_block() {
    let mut body = String::from("pub fn long_worker() -> u32 {\n    let mut total = 0;\n");
    for index in 1..=120 {
        body.push_str(&format!("    total += {index};\n"));
    }
    body.push_str("    total\n}\n");
    let (_dir, facade) = fixture(&[("src/long.rs", &body)]);
    let (markdown, value) = run("long_worker", false, &facade);
    let (_, json) = run("long_worker", true, &facade);
    let json = json.expect("json");
    let snippet = &json["evidence"][0]["snippet"];
    let text = snippet["text"].as_str().expect("snippet text");
    assert!(
        text.contains("total += 120;"),
        "stored snippet serves the whole block: {} lines",
        text.lines().count()
    );
    assert_eq!(snippet["start_line"], 1);
    assert_eq!(snippet["end_line"], 124);
    assert_eq!(snippet["truncated"], false);
    assert!(
        markdown.contains("total += 120;") && markdown.contains("lines 1-124"),
        "markdown shows the whole block with its line span:\n{markdown}"
    );
    assert!(
        !markdown.contains("Showing"),
        "no limited window is labelled:\n{markdown}"
    );
    let _ = (markdown, value);
}
