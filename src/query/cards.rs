use super::cite::{
    Freshness, GAP_NO_DEFINITION, GAP_NO_MANIFEST, GAP_NO_README, GAP_STALE_EXCERPT, GAP_TRUNCATED,
    Gap, gap_line, rollup, verify_excerpt,
};
use super::intent::{Intent, classify};
use crate::config::RecallConfig;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectCard {
    pub name: String,
    pub version: Option<String>,
    pub manifest: Option<String>,
    /// Readme file the lead was read from; the card's citation identity.
    pub readme: Option<String>,
    pub readme_lead: String,
    pub layout: Vec<String>,
    pub gaps: Vec<Gap>,
    pub freshness: Freshness,
}

impl ProjectCard {
    #[must_use]
    pub fn stable_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_string())
    }
}

#[must_use]
pub fn budget_for(intent: Intent) -> usize {
    // Cost controls: exact lookups serve whole rows, the rest cap output.
    match intent {
        Intent::Exact => usize::MAX,
        Intent::CallerSeeking => 16_000,
        _ => 8_000,
    }
}

#[must_use]
pub fn apply_budget(text: &str, intent: Intent) -> (String, Option<Gap>) {
    apply_budget_with_fences(text, intent, false)
}

/// Budget application with optional fence repair: truncated cards close any
/// still-open fenced code block within the same character budget.
#[must_use]
pub fn apply_budget_with_fences(
    text: &str,
    intent: Intent,
    close_fences: bool,
) -> (String, Option<Gap>) {
    let cap = budget_for(intent);
    let mut cut = crate::decision::truncate_excerpt(text, cap);
    // Truncation is a cost control; the cut is labelled, never silent.
    if cut.chars().count() < text.chars().count() {
        if close_fences {
            cut = crate::documents::tree::close_open_fences(&cut, Some(cap));
        }
        let gap = Gap {
            kind: GAP_TRUNCATED.to_string(),
            detail: format!("output capped at {cap} chars for {:?}", intent),
        };
        (cut, Some(gap))
    } else if close_fences {
        (
            crate::documents::tree::close_open_fences(text, Some(cap)),
            None,
        )
    } else {
        (text.to_string(), None)
    }
}

#[must_use]
pub fn workspace_dir(configured: Option<&Path>) -> PathBuf {
    if let Some(dir) = configured {
        return dir.to_path_buf();
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

#[must_use]
pub fn should_serve_card(cfg: &RecallConfig, query: &str) -> bool {
    // Cards answer ownership questions; code recall stays for everything else.
    if !cfg.enabled || !cfg.intent {
        return false;
    }
    if super::vocabulary::is_exact_id_query(query) {
        return false;
    }
    let verdict =
        super::intent::classify_with_gates(query, cfg.intent, cfg.orientation_artifact_guard);
    verdict.intent == Intent::Orientation && verdict.confidence >= cfg.steer_threshold
}

fn read_file(root: &Path, name: &str) -> Option<String> {
    std::fs::read_to_string(root.join(name)).ok()
}

fn cargo_identity(body: &str) -> (Option<String>, Option<String>) {
    // Minimal section scan; manifests stay machine-readable without a parser.
    let mut in_package = false;
    let mut name = None;
    let mut version = None;
    for line in body.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            in_package = line == "[package]";
            continue;
        }
        if !in_package {
            continue;
        }
        let mut parts = line.splitn(2, '=');
        let key = parts.next().map(str::trim);
        let value = parts
            .next()
            .map(str::trim)
            .map(|v| v.trim_matches(|c| c == '"' || c == '\''));
        match (key, value) {
            (Some("name"), Some(v)) if name.is_none() => name = Some(v.to_string()),
            (Some("version"), Some(v)) if version.is_none() => version = Some(v.to_string()),
            _ => {}
        }
    }
    (name, version)
}

fn manifest_identity(
    root: &Path,
) -> (
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
) {
    if let Some(body) = read_file(root, "Cargo.toml") {
        let (name, version) = cargo_identity(&body);
        if name.is_some() {
            return (name, version, Some("Cargo.toml".to_string()), Some(body));
        }
    }
    if let Some(body) = read_file(root, "package.json") {
        let value: Option<serde_json::Value> = serde_json::from_str(&body).ok();
        let name = value
            .as_ref()
            .and_then(|v| v.get("name"))
            .and_then(|v| v.as_str())
            .map(str::to_string);
        if name.is_some() {
            let version = value
                .as_ref()
                .and_then(|v| v.get("version"))
                .and_then(|v| v.as_str())
                .map(str::to_string);
            return (name, version, Some("package.json".to_string()), Some(body));
        }
    }
    if let Some(body) = read_file(root, "go.mod") {
        let module = body
            .lines()
            .map(str::trim)
            .find(|l| l.starts_with("module "))
            .and_then(|l| l.split_whitespace().nth(1))
            .map(str::to_string);
        if module.is_some() {
            return (module, None, Some("go.mod".to_string()), Some(body));
        }
    }
    (None, None, None, None)
}

/// README lead as verbatim prose lines: markup/badge/image lines
/// (`<div`, shields, `![`) carry no orientation value and cost the most
/// tokens, so they drop; blank lines stay. Kept lines verify verbatim
/// against live bytes in `build_card`, so freshness stays honest.
fn readme_lead(root: &Path) -> Option<(String, String, String)> {
    for name in ["README.md", "README", "readme.md", "Readme.md"] {
        if let Some(body) = read_file(root, name) {
            let mut kept: Vec<&str> = Vec::new();
            for line in body.lines().take(120) {
                if kept.len() >= 30 {
                    break;
                }
                if line.contains('<') || line.contains("![") {
                    continue;
                }
                let trimmed = line.trim();
                // Separator-only lines (`·`, `---`) left behind by dropped
                // markup carry nothing; blank runs collapse to one.
                if !trimmed.is_empty() && trimmed.chars().all(|c| !c.is_alphanumeric()) {
                    continue;
                }
                if trimmed.is_empty() && kept.last().is_some_and(|last| last.trim().is_empty()) {
                    continue;
                }
                kept.push(line);
            }
            return Some((kept.join("\n"), body, name.to_string()));
        }
    }
    None
}

#[must_use]
pub fn build_card(root: &Path) -> ProjectCard {
    let (name, version, manifest, manifest_body) = manifest_identity(root);
    let readme = readme_lead(root);
    let layout: Vec<String> = match std::fs::read_dir(root) {
        Ok(entries) => {
            let mut dirs: Vec<String> = entries
                .filter_map(|e| e.ok())
                .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|n| !n.starts_with('.'))
                .collect();
            dirs.sort();
            dirs
        }
        Err(_) => Vec::new(),
    };
    // Sections are built from live bytes, so proofs confirm by construction.
    let mut parts = Vec::new();
    let mut gaps = Vec::new();
    let display_name = name.clone().unwrap_or_else(|| {
        root.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("workspace")
            .to_string()
    });
    if let (Some(want), Some(live)) = (name.as_deref(), manifest_body.as_deref()) {
        parts.push(verify_excerpt(Some(live), Some(want)));
    }
    if let Some((lead, live, _)) = readme.as_ref() {
        // The lead is a line-filtered extract, so verification is
        // per-line: every kept line must occur verbatim in live bytes.
        for line in lead.lines().filter(|line| !line.trim().is_empty()) {
            parts.push(verify_excerpt(Some(live), Some(line)));
        }
    }
    if manifest.is_none() {
        gaps.push(Gap {
            kind: GAP_NO_MANIFEST.to_string(),
            detail: "no Cargo.toml, package.json, or go.mod found".to_string(),
        });
    }
    if readme.is_none() {
        gaps.push(Gap {
            kind: GAP_NO_README.to_string(),
            detail: "no README found".to_string(),
        });
    }
    let freshness = if parts.is_empty() {
        Freshness::Unverified
    } else {
        rollup(&parts)
    };
    if freshness == Freshness::Stale {
        gaps.push(Gap {
            kind: GAP_STALE_EXCERPT.to_string(),
            detail: "card section differs from live bytes".to_string(),
        });
    }
    if manifest.is_none() && readme.is_none() && layout.is_empty() {
        gaps.push(Gap {
            kind: GAP_NO_DEFINITION.to_string(),
            detail: "workspace has no readable project sources".to_string(),
        });
    }
    ProjectCard {
        name: display_name,
        version,
        manifest,
        readme: readme.as_ref().map(|(_, _, file)| file.clone()),
        readme_lead: readme.map(|(lead, _, _)| lead).unwrap_or_default(),
        layout,
        gaps,
        freshness,
    }
}

#[must_use]
pub fn finalize_output(output: String, query: &str) -> String {
    // Every text render passes here; overflow is labelled in place.
    let intent = classify(query).intent;
    let (capped, gap) = apply_budget(&output, intent);
    match gap {
        Some(g) => format!("{capped}\n{}\n", gap_line(&g)),
        None => capped,
    }
}

#[must_use]
pub fn render_card(card: &ProjectCard) -> (String, Vec<Gap>) {
    render_card_with_fences(card, false)
}

/// Render a project card, optionally closing fences left open by README
/// truncation or incomplete source fences while honoring the same budget.
#[must_use]
pub fn render_card_with_fences(card: &ProjectCard, close_fences: bool) -> (String, Vec<Gap>) {
    let mut out = String::new();
    out.push_str(&format!("Project: {}", card.name));
    if let Some(version) = card.version.as_deref() {
        out.push_str(&format!(" v{version}"));
    }
    out.push('\n');
    out.push_str(&format!(
        "Manifest: {}\n",
        card.manifest.as_deref().unwrap_or("none")
    ));
    if card.readme_lead.trim().is_empty() {
        out.push_str("Readme: (none)\n");
    } else {
        out.push_str("Readme:\n");
        out.push_str(&card.readme_lead);
        out.push('\n');
    }
    if card.layout.is_empty() {
        out.push_str("Layout: (empty)\n");
    } else {
        out.push_str("Layout:\n");
        for dir in &card.layout {
            out.push_str(&format!("  - {dir}\n"));
        }
    }
    out.push_str(&format!("Freshness: {}\n", card.freshness));
    for gap in &card.gaps {
        out.push_str(&format!("{}\n", gap_line(gap)));
    }
    // One cap for the whole card; overflow is labelled, never dropped quietly.
    let (capped, extra) = apply_budget_with_fences(&out, Intent::Orientation, close_fences);
    let mut gaps = card.gaps.clone();
    if let Some(gap) = extra {
        gaps.push(gap);
    }
    (capped, gaps)
}
