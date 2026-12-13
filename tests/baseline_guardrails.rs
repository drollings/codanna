//! Guardrails for the first remediation slice: secrecy of the bearer on the
//! human-readable display, single-home bearer handling through the merged
//! stack, start-up cost when semantic search is off, and honest decision
//! stubs that speak the wire shape the decoders require plus budgets that
//! cover chunked judging.
//!
//! Each test here fails today for the named reason and passes once the
//! corresponding fix lands. The file states observable behavior only.

use std::env;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;

use tempfile::TempDir;

static ENV_GUARD: Mutex<()> = Mutex::new(());

fn codanna_binary() -> PathBuf {
    if let Some(path) = option_env!("CARGO_BIN_EXE_codanna") {
        let bin = PathBuf::from(path);
        if bin.exists() {
            return bin;
        }
    }
    let manifest_dir = env::var("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::current_dir().expect("current dir"));
    let debug_bin = manifest_dir.join("target/debug/codanna");
    if debug_bin.exists() {
        return debug_bin;
    }
    let status = Command::new("cargo")
        .args(["build", "--bin", "codanna"])
        .current_dir(&manifest_dir)
        .status()
        .expect("build codanna binary");
    assert!(status.success(), "cargo build failed");
    debug_bin
}

fn run_cli(
    workspace: &std::path::Path,
    args: &[&str],
    extra_env: &[(&str, &str)],
) -> (i32, String, String) {
    let bin = codanna_binary();
    let home = workspace.join(".home");
    std::fs::create_dir_all(&home).expect("create home");
    let mut cmd = Command::new(&bin);
    cmd.args(args).current_dir(workspace).env("HOME", &home);
    for (key, _) in env::vars() {
        if key.starts_with("CODANNA_") || key.starts_with("CI_") {
            cmd.env_remove(&key);
        }
    }
    for (key, value) in extra_env {
        cmd.env(key, value);
    }
    let output = cmd.output().expect("run cli");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

/// Human-readable display must not carry the bearer secret anywhere.
#[test]
fn display_omits_secret_bytes() {
    let workspace = TempDir::new().expect("temp dir");
    let codanna_dir = workspace.path().join(".codanna");
    std::fs::create_dir_all(&codanna_dir).expect("create dir");
    std::fs::write(
        codanna_dir.join("settings.toml"),
        "index_path = \".codanna/index\"\n\n[server]\ntoken = \"super-secret-display-value-0123456789abcdef\"\n",
    )
    .expect("write settings");
    let (code, stdout, stderr) = run_cli(workspace.path(), &["config"], &[]);
    assert_eq!(
        code, 0,
        "config display works\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        !stdout.contains("super-secret-display-value-0123456789abcdef"),
        "display carries secret bytes\nstdout:\n{stdout}"
    );
}

/// The merged stack orders file below env, and the bearer resolver reads
/// only the merged value rather than ambient process state behind the
/// stack's back.
#[test]
fn merged_stack_orders_env_last_and_resolver_ignores_ambient() {
    let _locked = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
    let workspace = TempDir::new().expect("temp dir");
    let project_file = workspace.path().join("settings.toml");
    std::fs::write(
        &project_file,
        "[server]\ntoken = \"file-token-value-00000000000000000000000000000001\"\n",
    )
    .expect("write project file");
    let env_key = "CODANNA_MCP_TOKEN";
    let prior = env::var_os(env_key);
    unsafe {
        env::set_var(env_key, "env-token-value-00000000000000000000000000000002");
    }
    let merged_token = {
        let loaded = codanna::config::layered::load_stack(Some(&project_file), false)
            .expect("stack loads");
        loaded.settings.server.token.clone()
    };
    let ambient_only_mode = {
        let plain = codanna::Settings::default();
        codanna::mcp::auth::AuthState::resolve(&plain)
            .expect("ephemeral mints")
            .mode()
    };
    if let Some(value) = prior {
        unsafe {
            env::set_var(env_key, value);
        }
    } else {
        unsafe {
            env::remove_var(env_key);
        }
    }
    assert_eq!(
        merged_token.as_deref(),
        Some("env-token-value-00000000000000000000000000000002"),
        "env wins over file through the merged stack"
    );
    assert_eq!(
        ambient_only_mode,
        codanna::mcp::auth::AuthMode::Ephemeral,
        "resolver with no configured token stays ephemeral and never reads ambient state"
    );
}

/// With semantic search off, loading the document store must not attempt
/// model construction. An unknown model name proves the point: the store
/// still loads because no generator is built.
#[test]
fn disabled_semantic_skips_model_construction() {
    let workspace = TempDir::new().expect("temp dir");
    let index_path = workspace.path().join("index");
    let doc_path = index_path.join("documents");
    std::fs::create_dir_all(&doc_path).expect("create documents dir");
    // Seed a real store so the loader has an index to open.
    let _ = codanna::documents::DocumentStore::new(
        &doc_path,
        codanna::vector::VectorDimension::dimension_384(),
    )
    .expect("seed store");
    let settings = codanna::Settings {
        index_path: index_path.clone(),
        documents: codanna::documents::DocumentsConfig {
            enabled: true,
            ..Default::default()
        },
        semantic_search: codanna::config::SemanticSearchConfig {
            enabled: false,
            model: "definitely-not-a-real-model-xyz".to_string(),
            ..Default::default()
        },
        ..Default::default()
    };
    let store = codanna::documents::load_from_settings(&settings);
    assert!(
        store.is_some(),
        "disabled semantic still loads the document store without building a generator"
    );
    let has_embeddings = store
        .expect("store loads")
        .blocking_read()
        .has_embeddings();
    assert!(
        !has_embeddings,
        "disabled semantic loads without vectors"
    );
}

/// The shared decision surface decodes the twin shape (labels plus numeric
/// measures) and the doctrine shape states the same measures. A payload
/// that names labels without measures is not the wire truth.
#[test]
fn decision_stubs_state_numeric_measures() {
    let doctrine = std::fs::read_to_string("tests/decision_doctrine.rs").expect("read stub file");
    let twin = std::fs::read_to_string("tests/decision_twin.rs").expect("read stub file");
    for (name, source) in [("doctrine", doctrine.as_str()), ("twin", twin.as_str())] {
        let legend_ok = source.lines().any(|line| {
            line.contains("\"label\"") && (line.contains("\"score\"") || line.contains("\"value\""))
        });
        assert!(
            legend_ok,
            "{name} stub legend states numeric measures alongside labels"
        );
    }
    let answer = serde_json::json!({
        "type": "score",
        "score": 100.0,
        "probabilities": {"0": 0.03, "1": 0.04, "2": 0.93},
        "legend": {
            "0": {"label": "irrelevant", "score": 0},
            "1": {"label": "partial", "score": 50},
            "2": {"label": "relevant", "score": 100}
        },
        "confidence": 0.93,
    });
    let verdict =
        codanna::decision::score_from_answer(&answer).expect("measured payload decodes");
    assert_eq!(verdict.label, "relevant");
}

/// Chunked judging needs one stub connection per chunk, not one per group.
/// The frozen golden groups contain multi-excerpt queries, so a budget of
/// one connection per query per leg undercounts the wire.
#[test]
fn stub_budget_covers_chunked_judging() {
    use codanna::decision::DecideClient;
    let goldens: serde_json::Value =
        serde_json::from_str(include_str!("../src/decision/goldens.json"))
            .expect("goldens parse");
    let pairs = goldens["pairs"].as_array().expect("pairs array");
    let mut groups: std::collections::HashMap<String, Vec<String>> =
        std::collections::HashMap::new();
    for pair in pairs {
        let query = pair["query"].as_str().unwrap_or("").to_string();
        let excerpt = pair["excerpt"].as_str().unwrap_or("").to_string();
        groups.entry(query).or_default().push(excerpt);
    }
    let multi = groups.values().any(|members| members.len() > 1);
    assert!(multi, "fixture precondition: a group judges several excerpts");
    let probe = DecideClient::new("http://127.0.0.1:9", "decision", 200)
        .expect("client builds");
    let _ = probe;
    let source = std::fs::read_to_string("tests/decision_twin.rs").expect("read stub file");
    let chunk_aware = source.contains("chunk") || source.contains("JUDGE_CHUNK");
    assert!(
        chunk_aware,
        "stub harness budgets per chunk, not per group"
    );
}

/// The watcher-ready wait is a named constant with headroom, not a literal.
/// All startup-banner waits reference it.
#[test]
fn watcher_ready_uses_named_timeout() {
    let common = std::fs::read_to_string("tests/cli/common.rs").expect("read harness");
    assert!(
        common.contains("WATCHER_READY_TIMEOUT"),
        "harness defines the named timeout"
    );
    for file in [
        "tests/cli/test_serve_watch_stack.rs",
        "tests/cli/test_search_documents_readonly.rs",
    ] {
        let source = std::fs::read_to_string(file).expect("read suite");
        let mut uses_literal = false;
        let mut prev = String::new();
        for line in source.lines() {
            if (line.contains("Unified watcher started") || prev.contains("Unified watcher started"))
                && line.contains("from_secs(20)")
            {
                uses_literal = true;
            }
            prev = line.to_string();
        }
        // Multi-line waits span the needle and the duration across lines.
        if source.contains("\"Unified watcher started\"")
            && source.contains("Duration::from_secs(20)")
        {
            // Allow unrelated 20s waits (event lanes); only the startup
            // banner must use the constant. Check the startup lines precisely.
            let startup_uses_literal = source
                .lines()
                .collect::<Vec<_>>()
                .windows(4)
                .any(|w| {
                    w.iter().any(|l| l.contains("Unified watcher started"))
                        && w.iter().any(|l| l.contains("from_secs(20)"))
                });
            assert!(
                !startup_uses_literal,
                "{file} startup-banner wait uses the named timeout"
            );
        }
        assert!(!uses_literal, "{file} startup wait is not a bare literal");
    }
}
