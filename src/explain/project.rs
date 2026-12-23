//! Live project facts outside the symbol index.

use std::collections::BTreeSet;
use std::path::Path;

use crate::indexing::IndexFacade;
use crate::indexing::walker::FileWalker;
use crate::query::{
    live_bytes_for, normalize_search_token, significant_terms, tokens_with_camel_subtokens,
};
use crate::{Symbol, SymbolKind};

use super::docs::read_bounded_text;

pub(super) const CARGO_MANIFEST: &str = "Cargo.toml";

pub(super) struct CargoFeatureFacts {
    pub summary: String,
    pub source: Option<Symbol>,
}

fn read_manifest(root: &Path) -> Option<toml::Value> {
    toml::from_str(&read_bounded_text(&root.join(CARGO_MANIFEST))?).ok()
}

/// Project-name tokens derived from workspace manifests and root basename.
/// Reads only existing files; never mutates the workspace. Shared by hybrid
/// search path scoring so the project's own name never promotes its tree.
pub(crate) fn project_name_tokens(root: Option<&Path>) -> Vec<String> {
    let Some(root) = root else {
        return Vec::new();
    };
    let mut raw: Vec<String> = Vec::new();
    if let Some(name) = read_manifest(root)
        .and_then(|value| value.get("package").cloned())
        .and_then(|package| {
            package
                .get("name")
                .and_then(toml::Value::as_str)
                .map(str::to_string)
        })
    {
        raw.push(name);
    }
    if let Ok(body) = std::fs::read_to_string(root.join("package.json"))
        && let Ok(value) = serde_json::from_str::<serde_json::Value>(&body)
        && let Some(name) = value.get("name").and_then(serde_json::Value::as_str)
    {
        raw.push(name.rsplit('/').next().unwrap_or(name).to_string());
    }
    if let Ok(body) = std::fs::read_to_string(root.join("go.mod"))
        && let Some(module) = body
            .lines()
            .find_map(|line| line.trim().strip_prefix("module "))
    {
        raw.push(module.rsplit('/').next().unwrap_or(module).to_string());
    }
    if let Some(name) = root.file_name().and_then(|name| name.to_str()) {
        raw.push(name.to_string());
    }
    let mut out = Vec::new();
    for token in raw {
        let compact: String = normalize_search_token(&token)
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect();
        if compact.chars().count() >= 5 && !out.contains(&compact) {
            out.push(compact);
        }
    }
    out
}

/// Match explicit feature/default-build questions against declarations in the
/// live manifest. An option such as `--foo` can name `foo-server` when the
/// association is unique and a source row corroborates its disabled branch.
pub(super) fn cargo_features(
    root: &Path,
    facade: &IndexFacade,
    query: &str,
    depth: usize,
) -> Option<CargoFeatureFacts> {
    let terms = significant_terms(query);
    let has = |term: &str| terms.iter().any(|word| word == term);
    let explicit = (has("feature") || has("features")) && (has("cargo") || has("default"));
    let default_build = has("default") && (has("build") || has("compile"));
    let options: Vec<&str> = query
        .split(|c: char| !(c.is_alphanumeric() || c == '-' || c == '_'))
        .filter_map(|term| term.strip_prefix("--"))
        .filter(|term| !term.is_empty())
        .collect();
    if !explicit && !default_build && options.is_empty() {
        return None;
    }

    let manifest = read_manifest(root)?;
    let features = manifest.get("features")?.as_table()?;
    let names: BTreeSet<&str> = features
        .keys()
        .map(String::as_str)
        .filter(|name| *name != "default")
        .collect();
    let full: Vec<&str> = names
        .iter()
        .copied()
        .filter(|name| {
            let parts = significant_terms(name);
            !parts.is_empty() && parts.iter().all(|part| has(part))
        })
        .collect();
    let prefixes: Vec<&str> = names
        .iter()
        .copied()
        .filter(|name| {
            let prefix = name.split(['-', '_']).next().unwrap_or(name);
            (default_build && has(prefix))
                || options
                    .iter()
                    .any(|option| option.eq_ignore_ascii_case(prefix))
        })
        .collect();
    let feature = match (full.as_slice(), prefixes.as_slice()) {
        ([name], _) | ([], [name]) => Some(*name),
        _ => None,
    };

    let source = feature.and_then(|name| disabled_feature_branch(root, facade, name, depth));
    if !explicit && source.is_none() {
        return None;
    }

    let entries = |name: &str| {
        features
            .get(name)
            .and_then(toml::Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(toml::Value::as_str)
    };
    let direct: Vec<&str> = entries("default").collect();
    let mut pending = direct.clone();
    let mut enabled = BTreeSet::new();
    while let Some(name) = pending.pop() {
        if names.contains(name) && enabled.insert(name) {
            pending.extend(entries(name));
        }
    }
    let formatted_features = |features: Vec<&str>| {
        if features.is_empty() {
            "(none)".to_string()
        } else {
            features
                .iter()
                .map(|name| format!("`{name}`"))
                .collect::<Vec<_>>()
                .join(", ")
        }
    };
    let mut summary = format!(
        "Cargo `[features]` in [Cargo.toml]:\n- `default` entries: {}",
        formatted_features(direct)
    );
    if let Some(name) = feature {
        let activation = if enabled.contains(name) {
            "enabled"
        } else {
            "not enabled"
        };
        summary.push_str(&format!(
            "\n- `{name}` is {activation} by this manifest's default feature set."
        ));
    } else {
        summary.push_str(&format!(
            "\n- Declared features: {}",
            formatted_features(names.into_iter().collect())
        ));
    }
    Some(CargoFeatureFacts { summary, source })
}

/// Find an indexed function that names the feature and handles its absence.
/// The disabled arm is verified against the live function body before serving.
fn disabled_feature_branch(
    root: &Path,
    facade: &IndexFacade,
    feature: &str,
    depth: usize,
) -> Option<Symbol> {
    let parts = significant_terms(feature);
    let anchor = parts.first()?;
    let disabled = regex::Regex::new(&format!(
        r#"(?m)^\s*#\s*\[\s*cfg\s*\(\s*not\s*\(\s*feature\s*=\s*"{}"\s*\)\s*\)\s*\]"#,
        regex::escape(feature)
    ))
    .ok()?;
    let hits = facade
        .search(
            anchor,
            depth,
            Some(SymbolKind::Function),
            None,
            Some("rust"),
        )
        .ok()?;
    hits.into_iter().find_map(|hit| {
        let name = significant_terms(&hit.name);
        if !parts.iter().all(|part| name.contains(part)) {
            return None;
        }
        let symbol = facade.get_symbol(hit.symbol_id)?;
        let live = live_bytes_for(Some(root), &hit.file_path)?;
        let start = symbol.range.start_line as usize;
        let length = symbol
            .range
            .end_line
            .saturating_sub(symbol.range.start_line) as usize
            + 1;
        let mut lines = live.lines().skip(start).take(length);
        if !lines.next()?.contains(&*symbol.name) {
            return None;
        }
        let body = lines.collect::<Vec<_>>().join("\n");
        disabled.is_match(&body).then_some(symbol)
    })
}

/// A shallow workspace listing, for questions a src-only index cannot answer.
pub(super) fn build_or_test_layout(root: &Path, query: &str) -> Option<String> {
    let tokens = tokens_with_camel_subtokens(query);
    let has = |term: &str| tokens.iter().any(|token| token == term);
    let tests = (has("tests") || has("test"))
        && (has("integration") || has("organized") || has("layout") || has("run"))
        && !has("unit");
    let build = (has("build") && tokens.windows(2).any(|pair| pair == ["from", "source"]))
        || (has("compile") && (has("need") || has("requirements")));
    if !tests && !build {
        return None;
    }
    let top = directory_entries(root);
    let manifest = read_manifest(root);
    let tests_dir = top.iter().any(|name| name == "tests/");
    if (tests && !tests_dir) || (!tests && manifest.is_none()) {
        return None;
    }

    let mut summary = String::from("Top-level workspace entries:\n");
    append_entries(&mut summary, &top, 8);
    if tests {
        let entries = directory_entries(&root.join("tests"));
        summary.push_str("\nEntries under `tests/`:\n");
        append_entries(&mut summary, &entries, 12);
        if manifest
            .as_ref()
            .and_then(|value| value.get("package"))
            .is_some_and(|package| {
                package.get("autotests").and_then(toml::Value::as_bool) != Some(false)
            })
            && entries.iter().any(|name| name.ends_with(".rs"))
        {
            summary.push_str("\nFor Cargo integration test targets, run `cargo test --tests`.");
        }
    } else if let Some(manifest) = manifest {
        append_build_requirements(&mut summary, root, &manifest);
    }
    Some(summary)
}

fn directory_entries(dir: &Path) -> Vec<String> {
    let mut entries: Vec<String> = FileWalker::configured_builder(dir)
        .hidden(true)
        .max_depth(Some(1))
        .build()
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let kind = entry.file_type()?;
            let name = entry.file_name().to_str()?;
            if entry.depth() == 0 || name.chars().any(char::is_control) {
                return None;
            }
            if kind.is_dir() {
                Some(format!("{name}/"))
            } else {
                kind.is_file().then(|| name.to_owned())
            }
        })
        .collect();
    entries.sort_by(|a, b| {
        b.ends_with('/')
            .cmp(&a.ends_with('/'))
            .then_with(|| a.cmp(b))
    });
    entries
}

fn append_entries(summary: &mut String, entries: &[String], limit: usize) {
    for name in entries.iter().take(limit) {
        summary.push_str(&format!("- `{name}`\n"));
    }
    if entries.len() > limit {
        summary.push_str(&format!("- … and {} more\n", entries.len() - limit));
    }
}

fn append_build_requirements(summary: &mut String, root: &Path, manifest: &toml::Value) {
    summary.push_str("\nBuild with `cargo build` from the directory containing [Cargo.toml].\n");
    let paths: BTreeSet<&str> = ["dependencies", "build-dependencies"]
        .iter()
        .filter_map(|table| manifest.get(*table)?.as_table())
        .flat_map(|table| table.values())
        .filter_map(|dependency| dependency.get("path")?.as_str())
        .collect();
    if !paths.is_empty() {
        summary.push_str("Local dependency paths declared in [Cargo.toml]:\n");
        append_entries(
            summary,
            &paths.into_iter().map(str::to_owned).collect::<Vec<_>>(),
            6,
        );
    }
    if let Some(readme) = read_bounded_text(&root.join("README.md")) {
        for section in super::docs::sections("README.md", &readme) {
            if section.heading.eq_ignore_ascii_case("requirements")
                && let Some(line) = section
                    .text
                    .lines()
                    .find(|line| line.to_lowercase().contains("build from source"))
            {
                summary.push_str(&format!(
                    "\n[README.md] on building: {}\n",
                    line.trim_start_matches("- ")
                ));
                break;
            }
        }
    }
}
