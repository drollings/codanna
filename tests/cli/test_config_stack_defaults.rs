//! Stack-defaults guarantee: an empty project layer still yields the full
//! registry language set, and a two-file fixture indexed through that stack
//! resolves a cross-file call.

use std::path::PathBuf;

use codanna::config::Settings;
use codanna::config::layered::load_stack;

#[test]
fn empty_project_layer_inherits_registry_languages() {
    let workspace = tempfile::TempDir::new().expect("temp dir");
    let project_file = workspace.path().join("settings.toml");
    std::fs::write(&project_file, "").expect("write empty settings");

    let loaded = load_stack(Some(&project_file), false).expect("stack loads");
    let expected = Settings::default().languages.len();
    assert!(
        expected != 0,
        "fixture precondition: registry ships languages"
    );
    assert_eq!(
        loaded.settings.languages.len(),
        expected,
        "empty project layer must inherit registry languages (defaults layer is real)"
    );
}

#[test]
fn no_user_config_fixture_preserves_cross_file_call() {
    let workspace = tempfile::TempDir::new().expect("temp dir");
    let src = workspace.path().join("src");
    std::fs::create_dir_all(&src).expect("create src");
    std::fs::write(
        src.join("callee.rs"),
        "pub fn shared_helper() -> i32 {\n    41\n}\n",
    )
    .expect("write callee");
    std::fs::write(
        src.join("caller.rs"),
        "mod callee;\nuse callee::shared_helper;\npub fn entry_point() -> i32 {\n    shared_helper() + 1\n}\n",
    )
    .expect("write caller");

    let project_file = workspace.path().join("settings.toml");
    let src_literal = crate::common::toml_path_literal(&src.canonicalize().expect("canonical src"));
    // Empty apart from indexed roots: language config must come from defaults.
    std::fs::write(
        &project_file,
        format!("index_path = \".codanna/index\"\n\n[indexing]\nindexed_paths = [{src_literal}]\n"),
    )
    .expect("write project settings");

    let mut loaded = load_stack(Some(&project_file), false).expect("stack loads");
    assert!(
        !loaded.settings.languages.is_empty(),
        "languages must come from the defaults layer even with --no-user-config"
    );
    assert!(
        !loaded
            .settings
            .languages
            .get("rust")
            .map(|c| c.extensions.is_empty())
            .unwrap_or(true),
        "rust extensions must be inherited from the registry defaults"
    );
    // Anchor like production: the stack anchors relative roots against the
    // explicit file's directory; here paths are already absolute.
    loaded.settings.index_path = workspace.path().join(".codanna/index");
    loaded.settings.workspace_root = Some(workspace.path().to_path_buf());
    if loaded.settings.indexing.indexed_paths.is_empty() {
        loaded.settings.indexing.indexed_paths = vec![src.clone()];
    }

    let mut facade =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(loaded.settings.clone()))
            .expect("facade builds");
    facade
        .index_directory(&src, true)
        .expect("index fixture dir");

    assert!(
        facade.relationship_count() >= 1,
        "two-file fixture with --no-user-config must yield >= 1 relationship (got {})",
        facade.relationship_count()
    );

    let callee = facade.find_symbols_by_name("shared_helper", None);
    assert!(
        !callee.is_empty(),
        "callee symbol must resolve when language defaults are present"
    );
    let callee_id = codanna::types::SymbolId::new(callee[0].id.value()).expect("valid id");
    let callers = facade.get_calling_functions(callee_id);
    let names: Vec<String> = callers.iter().map(|s| s.name.to_string()).collect();
    assert!(
        names.iter().any(|n| n == "entry_point"),
        "find_callers must resolve the cross-file call, got {names:?}"
    );
    let _ = PathBuf::from(".codanna/index");
}

#[test]
fn partial_rust_layer_inherits_registry_extensions() {
    // The naive field-default fix breaks here: `[languages.rust] enabled = false`
    // makes `languages` present, so a field default never fires and extensions
    // fall back to empty. The merge-base fix inherits per key.
    let workspace = tempfile::TempDir::new().expect("temp dir");
    let src = workspace.path().join("src");
    std::fs::create_dir_all(&src).expect("create src");
    std::fs::write(
        src.join("callee.rs"),
        "pub fn shared_helper() -> i32 {\n    41\n}\n",
    )
    .expect("write callee");
    std::fs::write(
        src.join("caller.rs"),
        "mod callee;\nuse callee::shared_helper;\npub fn entry_point() -> i32 {\n    shared_helper() + 1\n}\n",
    )
    .expect("write caller");

    let project_file = workspace.path().join("settings.toml");
    let src_literal = crate::common::toml_path_literal(&src.canonicalize().expect("canonical src"));
    std::fs::write(
        &project_file,
        format!(
            "index_path = \".codanna/index\"\n\n[indexing]\nindexed_paths = [{src_literal}]\n\n[languages.rust]\nenabled = false\n"
        ),
    )
    .expect("write project settings");

    let mut loaded = load_stack(Some(&project_file), false).expect("stack loads");
    let rust = loaded
        .settings
        .languages
        .get("rust")
        .expect("rust present via defaults merge");
    assert!(!rust.enabled, "project layer disables rust");
    assert!(
        !rust.extensions.is_empty(),
        "partial [languages.rust] must inherit registry extensions, got {:?}",
        rust.extensions
    );

    // Disabled languages refuse to parse by design; re-enable for the
    // indexing half. The point stands: extensions survived the partial layer,
    // which is what the naive field-default fix would have dropped.
    loaded
        .settings
        .languages
        .get_mut("rust")
        .expect("rust present")
        .enabled = true;
    loaded.settings.index_path = workspace.path().join(".codanna/index");
    loaded.settings.workspace_root = Some(workspace.path().to_path_buf());
    let mut facade =
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(loaded.settings.clone()))
            .expect("facade builds");
    facade
        .index_directory(&src, true)
        .expect("index fixture dir");
    assert!(
        facade.relationship_count() >= 1,
        "partial language layer must still resolve the cross-file call (got {})",
        facade.relationship_count()
    );
}
