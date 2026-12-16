use codanna::query::{debug_emit, debug_format};

#[test]
fn decision_debug_format_emits_jsonl() {
    let line = debug_format(
        "intent",
        "who calls authenticate_user",
        &[("intent", "caller_seeking"), ("confidence", "0.9")],
    );
    let value: serde_json::Value = serde_json::from_str(&line).expect("valid JSON line");
    assert_eq!(value["stage"], serde_json::json!("intent"));
    assert_eq!(
        value["query"],
        serde_json::json!("who calls authenticate_user")
    );
    assert_eq!(value["intent"], serde_json::json!("caller_seeking"));
    assert_eq!(value["confidence"], serde_json::json!("0.9"));
}

#[test]
fn decision_debug_format_escapes_safely() {
    let line = debug_format("gate", "a\"b\\c\nd", &[("k", "v\"w")]);
    let value: serde_json::Value = serde_json::from_str(&line).expect("valid JSON line");
    assert_eq!(value["query"], serde_json::json!("a\"b\\c\nd"));
    assert_eq!(value["k"], serde_json::json!("v\"w"));
    assert!(!line.contains('\n'), "single line for AI parsing");
}

#[test]
fn decision_debug_disabled_emits_nothing() {
    // Enabled flag gates every emit call site; disabled is a no-op.
    debug_emit(false, "intent", "q", &[]);
}

#[test]
fn decision_debug_flag_defaults_off_and_serves_identical_bytes() {
    use codanna::config::Settings;
    assert!(!Settings::default().recall.debug_flow);
    let dir = tempfile::tempdir().expect("tempdir");
    let make = |debug: bool| {
        let recall = codanna::config::RecallConfig {
            debug_flow: debug,
            ..Default::default()
        };
        let settings = Settings {
            index_path: dir.path().join("index"),
            workspace_root: None,
            recall,
            ..Default::default()
        };
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
            .expect("facade builds")
    };
    let quiet = make(false);
    let loud = make(true);
    for query in ["authenticate", "symbol_id:42", "how does login work"] {
        let a = quiet.search(query, 5, None, None, None);
        let b = loud.search(query, 5, None, None, None);
        assert_eq!(
            format!("{a:?}"),
            format!("{b:?}"),
            "debug never changes bytes: {query}"
        );
    }
}
