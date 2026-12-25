//! MCP `explain` tool: plan mode, error paths, and the embeddings gate.
//!
//! Plan mode never touches the index or the network, so those tests stay
//! hermetic and fast. Full-evidence runs use a stubbed remote embedder on
//! loopback (no model download): the gate, the JSON twin, and the notes
//! channel are all exercised end to end.

use codanna::mcp::CodeIntelligenceServer;
use codanna::mcp::requests::ExplainRequest;
use rmcp::handler::server::wrapper::Parameters;

/// Loopback OpenAI-compatible embedder stub: answers every POST with one
/// fixed-dimension embedding per input, `connection: close` so each request
/// takes a fresh connection.
fn stub_embedder(dim: usize) -> String {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind stub");
    let addr = listener.local_addr().expect("stub addr");
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let mut seen = Vec::new();
            let mut buf = [0u8; 4096];
            let header_end = loop {
                match stream.read(&mut buf) {
                    Ok(0) => break None,
                    Ok(n) => {
                        seen.extend_from_slice(&buf[..n]);
                        if let Some(end) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
                            break Some(end + 4);
                        }
                    }
                    Err(_) => break None,
                }
            };
            let Some(header_end) = header_end else {
                continue;
            };
            let head = String::from_utf8_lossy(&seen[..header_end]).to_ascii_lowercase();
            let length: usize = head
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .and_then(|value| value.trim().parse().ok())
                .unwrap_or(0);
            while seen.len() < header_end + length {
                match stream.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => seen.extend_from_slice(&buf[..n]),
                    Err(_) => break,
                }
            }
            let count = serde_json::from_slice::<serde_json::Value>(&seen[header_end..])
                .ok()
                .and_then(|body| {
                    body.get("input")
                        .and_then(|input| input.as_array())
                        .map(|inputs| inputs.len())
                })
                .unwrap_or(1);
            let embedding = vec![0.5f32; dim];
            let data: Vec<serde_json::Value> = (0..count)
                .map(|index| serde_json::json!({"index": index, "embedding": embedding}))
                .collect();
            let payload = serde_json::json!({"data": data}).to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    format!("http://{addr}")
}

/// Facade with stubbed remote vectors over a tiny fixture: the gate passes
/// with no model download, and the chat/decision legs stay unusable so the
/// capability probe fires on both transports.
fn vectors_setup() -> (tempfile::TempDir, codanna::indexing::facade::IndexFacade) {
    let dir = tempfile::tempdir().expect("tempdir");
    // Doc comments are required: the pipeline only sends symbols carrying a
    // doc comment to the EMBED stage as candidates.
    std::fs::write(
        dir.path().join("mechanism.rs"),
        "/// Orchestrates the work.\nfn orchestrator() {\n    worker_step();\n}\n/// Does the work.\nfn worker_step() {}\n",
    )
    .expect("write fixture");
    let url = stub_embedder(8);
    let mut settings = codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    settings.semantic_search.enabled = true;
    settings.semantic_search.remote_url = Some(url);
    settings.semantic_search.remote_model = Some("stub-model".to_string());
    settings.semantic_search.remote_dim = Some(8);
    let mut facade = codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade builds");
    facade
        .enable_semantic_search()
        .expect("stub backend builds");
    facade
        .index_directory(dir.path(), true)
        .expect("index fixture with stub vectors");
    assert!(
        facade.has_usable_vectors(),
        "stub embedder must yield vectors"
    );
    (dir, facade)
}

fn tiny_setup() -> (tempfile::TempDir, codanna::indexing::facade::IndexFacade) {
    let dir = tempfile::tempdir().expect("tempdir");
    let settings = codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let facade = codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade builds");
    (dir, facade)
}

fn explain_text(out: &rmcp::model::CallToolResult) -> String {
    out.content
        .iter()
        .filter_map(|c| match c {
            rmcp::model::ContentBlock::Text(b) => Some(b.text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_tool_error(out: &rmcp::model::CallToolResult) -> bool {
    out.is_error.unwrap_or(false)
}

fn request(question: &str) -> ExplainRequest {
    ExplainRequest {
        question: question.to_string(),
        limit: None,
        plan: true,
        chat: true,
        trace: false,
        format: codanna::mcp::requests::ExplainFormat::Markdown,
        rounds: None,
        round_chars: None,
    }
}

#[tokio::test(flavor = "current_thread")]
async fn explain_plan_mode_needs_no_embeddings() {
    let (_dir, facade) = tiny_setup();
    let server = CodeIntelligenceServer::new(facade);
    let out = server
        .explain(Parameters(request("who calls main")))
        .await
        .expect("handler succeeds");
    assert!(!is_tool_error(&out), "plan serves: {}", explain_text(&out));
    let text = explain_text(&out);
    assert!(
        text.contains("who calls main"),
        "plan echoes the question: {text}"
    );
    assert!(
        text.contains("find_callers") || text.contains("caller"),
        "plan names the serving searches: {text}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn explain_plan_json_returns_machine_twin() {
    let (_dir, facade) = tiny_setup();
    let server = CodeIntelligenceServer::new(facade);
    let mut req = request("where does auth live");
    req.format = codanna::mcp::requests::ExplainFormat::Json;
    let out = server
        .explain(Parameters(req))
        .await
        .expect("handler succeeds");
    assert!(!is_tool_error(&out));
    let text = explain_text(&out);
    let value: serde_json::Value = serde_json::from_str(&text).expect("json format parses");
    assert_eq!(
        value["query"].as_str(),
        Some("where does auth live"),
        "twin carries the question"
    );
    assert!(
        value["planned_searches"].is_array(),
        "twin carries the plan"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn explain_empty_question_is_a_tool_error() {
    let (_dir, facade) = tiny_setup();
    let server = CodeIntelligenceServer::new(facade);
    let mut req = request("   ");
    req.plan = true;
    let out = server
        .explain(Parameters(req))
        .await
        .expect("handler responds");
    assert!(is_tool_error(&out), "empty question fails closed");
    assert!(
        explain_text(&out).contains("requires a question"),
        "error names the usage fault: {}",
        explain_text(&out)
    );
}

#[tokio::test(flavor = "current_thread")]
async fn explain_full_mode_refuses_without_vectors() {
    let (_dir, facade) = tiny_setup();
    let server = CodeIntelligenceServer::new(facade);
    let mut req = request("what calls main");
    req.plan = false;
    let out = server
        .explain(Parameters(req))
        .await
        .expect("handler responds");
    assert!(is_tool_error(&out), "no silent lexical-only pool");
    assert!(
        explain_text(&out).contains("embeddings"),
        "refusal names the missing backend: {}",
        explain_text(&out)
    );
}

#[tokio::test(flavor = "current_thread")]
async fn explain_unknown_format_fails_at_deserialization() {
    // The closed format vocabulary rejects anything else before the
    // handler runs: an unknown `format` never reaches tool logic.
    // (The wire path reports the same serde failure as a tool error.)
    use codanna::mcp::requests::ExplainRequest;
    let err = serde_json::from_value::<ExplainRequest>(
        serde_json::json!({"question": "what calls main", "format": "yaml"}),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("yaml"),
        "rejection names the offending value: {err}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn explain_query_alias_asks_the_question() {
    let (_dir, facade) = tiny_setup();
    let server = CodeIntelligenceServer::new(facade);
    let req: ExplainRequest =
        serde_json::from_value(serde_json::json!({"query": "who calls main", "plan": true}))
            .expect("query aliases question");
    let out = server
        .explain(Parameters(req))
        .await
        .expect("handler succeeds");
    assert!(!is_tool_error(&out), "alias serves: {}", explain_text(&out));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explain_full_json_carries_parseable_twin_plus_notes_block() {
    // Full (non-plan) `format: "json"` against an unusable chat endpoint:
    // the first block parses as JSON and never carries prose, the second
    // block carries the capability notes.
    let (_dir, facade) = vectors_setup();
    let server = CodeIntelligenceServer::new(facade);
    let mut req = request("what does orchestrator do");
    req.plan = false;
    req.chat = true;
    req.format = codanna::mcp::requests::ExplainFormat::Json;
    let out = server
        .explain(Parameters(req))
        .await
        .expect("handler responds");
    assert!(
        !is_tool_error(&out),
        "vectors answer: {}",
        explain_text(&out)
    );
    assert_eq!(
        out.content.len(),
        2,
        "body and notes travel as two blocks: {:?}",
        out.content
            .iter()
            .map(|block| match block {
                rmcp::model::ContentBlock::Text(block) => block.text.chars().count(),
                _ => 0,
            })
            .collect::<Vec<_>>()
    );
    let blocks: Vec<&str> = out
        .content
        .iter()
        .filter_map(|block| match block {
            rmcp::model::ContentBlock::Text(block) => Some(block.text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(blocks.len(), 2);
    let twin: serde_json::Value =
        serde_json::from_str(blocks[0]).expect("first block is the parseable JSON twin");
    assert!(
        twin.get("evidence").is_some(),
        "twin carries evidence rows: {twin}"
    );
    assert!(
        blocks[1].contains("Note: explain answered without full model capability:"),
        "second block carries the unified notes header: {}",
        blocks[1]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explain_notes_present_on_mcp_for_unusable_chat() {
    // Same vectors fixture over markdown: the notes block is present too —
    // the capability probe is transport-agnostic, only the rendering differs.
    let (_dir, facade) = vectors_setup();
    let server = CodeIntelligenceServer::new(facade);
    let mut req = request("what does orchestrator do");
    req.plan = false;
    req.chat = true;
    req.format = codanna::mcp::requests::ExplainFormat::Markdown;
    let out = server
        .explain(Parameters(req))
        .await
        .expect("handler responds");
    assert!(!is_tool_error(&out));
    assert_eq!(out.content.len(), 2, "markdown answers carry notes too");
    let body = explain_text(&out);
    assert!(
        body.contains("Note: explain answered without full model capability:"),
        "notes name the degraded legs: {body}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explain_plan_only_returns_a_single_block() {
    let (_dir, facade) = vectors_setup();
    let server = CodeIntelligenceServer::new(facade);
    let out = server
        .explain(Parameters(request("who calls main")))
        .await
        .expect("handler succeeds");
    assert!(!is_tool_error(&out));
    assert_eq!(
        out.content.len(),
        1,
        "plan-only carries no notes by construction"
    );
}

#[test]
fn explain_answer_notes_fire_on_cli_shape_for_unusable_chat() {
    // CLI transport shares `answer()`: the same notes vector `run()` prints
    // to stderr is present for a full markdown answer when chat is unusable.
    let (_dir, facade) = vectors_setup();
    let out = codanna::explain::answer(
        &codanna::explain::ExplainArgs {
            query: vec!["what does orchestrator do".to_string()],
            json: false,
            plan_only: false,
            limit: None,
            chat: true,
            trace: false,
            rounds: None,
            round_chars: None,
        },
        &facade,
    )
    .expect("answer serves the digest");
    use codanna::explain::ExplainBody;
    assert!(
        matches!(out.body, ExplainBody::Markdown(_)),
        "markdown body for the CLI shape"
    );
    assert!(
        out.notes
            .iter()
            .any(|note| note.contains("Note: explain answered without full model capability:")),
        "unusable chat produces notes on the CLI shape too: {:?}",
        out.notes
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explain_cli_and_mcp_share_identical_json_twin() {
    use codanna::mcp::requests::{ExplainFormat, ExplainRequest};
    use rmcp::handler::server::wrapper::Parameters;
    let (_dir, facade) = vectors_setup();
    let question = "what does orchestrator do";
    let cli = codanna::explain::answer(
        &codanna::explain::ExplainArgs {
            query: vec![question.to_string()],
            json: true,
            plan_only: false,
            limit: None,
            chat: false,
            trace: false,
            rounds: None,
            round_chars: None,
        },
        &facade,
    )
    .expect("cli answers");
    let body = match cli.body {
        codanna::explain::ExplainBody::Json(text) => text,
        _ => panic!("json twin"),
    };
    let server = CodeIntelligenceServer::new(facade);
    let out = server
        .explain(Parameters(ExplainRequest {
            question: question.to_string(),
            limit: None,
            plan: false,
            chat: false,
            trace: false,
            format: ExplainFormat::Json,
            rounds: None,
            round_chars: None,
        }))
        .await
        .expect("mcp answers");
    assert!(!is_tool_error(&out));
    let first = out
        .content
        .iter()
        .filter_map(|c| match c {
            rmcp::model::ContentBlock::Text(b) => Some(b.text.as_str()),
            _ => None,
        })
        .next()
        .expect("first block");
    let cli_json: serde_json::Value = serde_json::from_str(&body).expect("cli parses");
    let mcp_json: serde_json::Value = serde_json::from_str(first).expect("mcp parses");
    assert_eq!(cli_json["evidence"], mcp_json["evidence"], "rows identical");
    assert_eq!(cli_json["answer"], mcp_json["answer"], "body identical");
    assert_eq!(cli_json["gaps"], mcp_json["gaps"], "gaps identical");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explain_cli_and_mcp_twins_match_on_equal_key_ordering_fixture() {
    use codanna::mcp::requests::{ExplainFormat, ExplainRequest};
    use rmcp::handler::server::wrapper::Parameters;
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("order.rs"),
        "/// Computes a value.\npub fn compute_alpha() -> u32 { 1 }\n\n/// Computes a value.\npub fn compute_beta() -> u32 { 2 }\n",
    )
    .expect("write fixture");
    let url = stub_embedder(8);
    let mut settings = codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    settings.semantic_search.enabled = true;
    settings.semantic_search.remote_url = Some(url);
    settings.semantic_search.remote_model = Some("stub-model".to_string());
    settings.semantic_search.remote_dim = Some(8);
    let mut facade = codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade builds");
    facade
        .enable_semantic_search()
        .expect("stub backend builds");
    facade
        .index_directory(dir.path(), true)
        .expect("index fixture with stub vectors");
    let question = "compute value";
    let cli = codanna::explain::answer(
        &codanna::explain::ExplainArgs {
            query: vec![question.to_string()],
            json: true,
            plan_only: false,
            limit: None,
            chat: false,
            trace: false,
            rounds: None,
            round_chars: None,
        },
        &facade,
    )
    .expect("cli answers");
    let body = match cli.body {
        codanna::explain::ExplainBody::Json(text) => text,
        _ => panic!("json twin"),
    };
    let server = CodeIntelligenceServer::new(facade);
    let out = server
        .explain(Parameters(ExplainRequest {
            question: question.to_string(),
            limit: None,
            plan: false,
            chat: false,
            trace: false,
            format: ExplainFormat::Json,
            rounds: None,
            round_chars: None,
        }))
        .await
        .expect("mcp answers");
    assert!(!is_tool_error(&out));
    let first = out
        .content
        .iter()
        .filter_map(|c| match c {
            rmcp::model::ContentBlock::Text(b) => Some(b.text.as_str()),
            _ => None,
        })
        .next()
        .expect("first block");
    let cli_json: serde_json::Value = serde_json::from_str(&body).expect("cli parses");
    let mcp_json: serde_json::Value = serde_json::from_str(first).expect("mcp parses");
    assert_eq!(
        cli_json["evidence"], mcp_json["evidence"],
        "ordering fixture rows identical"
    );
    assert_eq!(cli_json["answer"], mcp_json["answer"]);
    assert_eq!(cli_json["gaps"], mcp_json["gaps"]);
}

fn binary_path() -> std::path::PathBuf {
    if let Some(path) = option_env!("CARGO_BIN_EXE_codanna") {
        let bin = std::path::PathBuf::from(path);
        if bin.exists() {
            return bin;
        }
    }
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/codanna")
}

fn run_cli(dir: &std::path::Path, args: &[&str]) -> (i32, String, String) {
    let home = dir.join(".home");
    std::fs::create_dir_all(&home).expect("home dir");
    let output = std::process::Command::new(binary_path())
        .args(args)
        .current_dir(dir)
        .env("HOME", &home)
        .output()
        .expect("run codanna CLI");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

fn snapshot_workspace(dir: &std::path::Path) -> Vec<(String, Vec<u8>)> {
    fn walk(dir: &std::path::Path, root: &std::path::Path, out: &mut Vec<(String, Vec<u8>)>) {
        let mut entries: Vec<_> = std::fs::read_dir(dir)
            .expect("read dir")
            .filter_map(Result::ok)
            .collect();
        entries.sort_by_key(|entry| entry.path());
        for entry in entries {
            let path = entry.path();
            if path.file_name().is_some_and(|name| name == ".home") {
                continue;
            }
            if path.is_dir() {
                walk(&path, root, out);
            } else if path.is_file() {
                out.push((
                    path.strip_prefix(root)
                        .expect("relative")
                        .to_string_lossy()
                        .to_string(),
                    std::fs::read(&path).expect("read file"),
                ));
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out
}

fn snapshot_codanna_inventory(root: &std::path::Path) -> Vec<(String, bool, u64, String)> {
    use sha2::{Digest, Sha256};

    let base = root.join(".codanna");
    let mut out = Vec::new();
    let mut stack = vec![base.clone()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let rel = path
                .strip_prefix(&base)
                .unwrap_or(&path)
                .to_string_lossy()
                .to_string();
            if path.is_dir() {
                out.push((rel, true, 0, String::new()));
                stack.push(path);
            } else if path.is_file() {
                let bytes = std::fs::read(&path).expect("read inventory file");
                out.push((
                    rel,
                    false,
                    bytes.len() as u64,
                    hex::encode(Sha256::digest(&bytes)),
                ));
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

#[test]
fn mcp_explain_and_read_tools_never_sync_or_write_workspace() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    std::fs::create_dir_all(root.join("src")).expect("src dir");
    std::fs::write(
        root.join("src/alpha.rs"),
        "pub fn schema_target() -> i32 {\n    1\n}\n",
    )
    .expect("write source");
    std::fs::create_dir_all(root.join("docs")).expect("docs dir");
    std::fs::write(
        root.join("docs/guide.md"),
        "# Harbor Guide\n\nThe harbor lighthouse guides ships at night.\n",
    )
    .expect("write doc");
    std::fs::create_dir_all(root.join(".codanna")).expect("config dir");
    let src_abs = root.join("src").canonicalize().expect("canonical src");
    let docs_abs = root.join("docs").canonicalize().expect("canonical docs");
    let settings = format!(
        r#"
index_path = ".codanna/index"

[indexing]
indexed_paths = [{}]

[documents]
enabled = true
sync_on_read = false

[documents.collections.docs]
paths = [{}]
patterns = ["**/*.md"]

[semantic_search]
enabled = false
"#,
        toml::Value::from(src_abs.to_str().expect("utf8")),
        toml::Value::from(docs_abs.to_str().expect("utf8")),
    );
    std::fs::write(root.join(".codanna/settings.toml"), settings).expect("write settings");
    let (code, stdout, stderr) = run_cli(root, &["index", "src", "--no-progress"]);
    assert_eq!(code, 0, "seed index\nstdout:\n{stdout}\nstderr:\n{stderr}");

    let before = snapshot_workspace(root);
    // Edit a source file after indexing so a pre-dispatch sync would write.
    std::fs::write(
        root.join("src/alpha.rs"),
        "pub fn schema_target() -> i32 {\n    2\n}\n",
    )
    .expect("edit source");
    let index_meta = root.join(".codanna/index/index.meta");
    let index_before = std::fs::read(&index_meta).expect("index meta");
    let codanna_before = snapshot_codanna_inventory(root);

    // MCP explain (document-path bypass) must answer from live docs without
    // syncing/reindexing, creating an interpret cache, or writing the index.
    let (code, stdout, stderr) = run_cli(root, &["mcp", "explain", "docs/guide.md", "--json"]);
    assert_eq!(
        code, 0,
        "mcp explain answers\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let value: serde_json::Value = serde_json::from_str(&stdout).expect("json answer");
    assert_eq!(value["scope"], serde_json::json!("document"));
    assert_eq!(
        snapshot_codanna_inventory(root),
        codanna_before,
        "MCP explain route adds/mutates no .codanna path, file, or byte"
    );
    // A read tool also serves without pre-dispatch sync.
    let (code, stdout, stderr) = run_cli(
        root,
        &["mcp", "find_symbol", "name:schema_target", "--json"],
    );
    assert_eq!(
        code, 0,
        "mcp find_symbol answers\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(
        std::fs::read(&index_meta).expect("index meta after"),
        index_before,
        "MCP read tools never rewrite the index"
    );
    assert!(
        !root.join(".codanna/interpret-cache.json").exists(),
        "no interpretation cache written"
    );
    assert!(
        !root.join(".codanna/index/documents").exists(),
        "read tools never create a document store"
    );
    assert_eq!(
        snapshot_codanna_inventory(root),
        codanna_before,
        "MCP read tools add/mutate no .codanna path, file, or byte"
    );
    // Source edit is the only expected change; index files stay untouched.
    let after = snapshot_workspace(root);
    let index_after: Vec<_> = after
        .iter()
        .filter(|(path, _)| path.starts_with(".codanna/index/"))
        .cloned()
        .collect();
    let index_before_files: Vec<_> = before
        .iter()
        .filter(|(path, _)| path.starts_with(".codanna/index/"))
        .cloned()
        .collect();
    assert_eq!(
        index_after, index_before_files,
        "MCP reads do not write index"
    );
}
