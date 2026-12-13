//! Defaults-agreement property: the layered stack with no sparse input must
//! agree with `Settings::default()`. Any diverging leaf is named so a future
//! divergence is self-diagnosing.
//!
//! Note: a raw empty-table `try_into::<Settings>()` is deliberately *not* the
//! contract — serde field defaults cannot express per-key registry inheritance
//! (a partial `[languages.rust]` must keep the registry `extensions`). The
//! stack merge base is the fix; this test pins the stack behavior.

use codanna::config::Settings;
use codanna::config::layered::load_stack;

fn leaves(value: &toml::Value, prefix: String, out: &mut Vec<(String, String)>) {
    match value {
        toml::Value::Table(map) => {
            for (key, child) in map {
                let dotted = if prefix.is_empty() {
                    key.clone()
                } else {
                    format!("{prefix}.{key}")
                };
                leaves(child, dotted, out);
            }
        }
        other => out.push((prefix, other.to_string())),
    }
}

fn diverging_leaves(a: &toml::Value, b: &toml::Value, a_name: &str, b_name: &str) -> Vec<String> {
    let mut a_leaves = Vec::new();
    leaves(a, String::new(), &mut a_leaves);
    let mut b_leaves = Vec::new();
    leaves(b, String::new(), &mut b_leaves);

    let a_map: std::collections::HashMap<_, _> = a_leaves.into_iter().collect();
    let b_map: std::collections::HashMap<_, _> = b_leaves.into_iter().collect();

    let mut keys: Vec<String> = a_map.keys().chain(b_map.keys()).cloned().collect();
    keys.sort();
    keys.dedup();

    keys.iter()
        .filter(|key| a_map.get(*key) != b_map.get(*key))
        .map(|key| {
            format!(
                "{}: {a_name}={} {b_name}={}",
                key,
                a_map.get(key).map(|s| s.as_str()).unwrap_or("<absent>"),
                b_map.get(key).map(|s| s.as_str()).unwrap_or("<absent>")
            )
        })
        .collect()
}

#[test]
fn serialized_default_agrees_with_empty_table_deserialization() {
    // Hermetic: an empty project file, no user layer (include_user=false
    // below, so no user override is consulted).
    let dir = tempfile::TempDir::new().expect("temp dir");
    let project_file = dir.path().join("settings.toml");
    std::fs::write(&project_file, "").expect("write empty settings");

    let loaded = load_stack(Some(&project_file), false).expect("stack loads");
    // Workspace derivation injects host-specific leaves; compare the rest.
    let effective = codanna::config::Settings {
        workspace_root: None,
        index_path: Settings::default().index_path.clone(),
        indexing: codanna::config::IndexingConfig {
            indexed_paths: Vec::new(),
            ..loaded.settings.indexing.clone()
        },
        ..loaded.settings.clone()
    };

    let reference = codanna::config::Settings {
        workspace_root: None,
        indexing: codanna::config::IndexingConfig {
            indexed_paths: Vec::new(),
            ..Settings::default().indexing.clone()
        },
        ..Settings::default()
    };

    let from_default = toml::Value::try_from(reference).expect("default serializes");
    let from_stack = toml::Value::try_from(effective).expect("stack serializes");

    let diverging = diverging_leaves(&from_default, &from_stack, "default", "stack");
    assert!(
        diverging.is_empty(),
        "Settings::default() and empty-stack settings diverge on {} leaf(s):\n{}",
        diverging.len(),
        diverging.join("\n")
    );

    // The two Default-adjacent paths for the embedding toggle agree (Q1).
    assert!(
        loaded.settings.semantic_search.enabled,
        "semantic_search.enabled defaults to true on the stack"
    );
}
