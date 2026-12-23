//! No-question project introduction for `codanna explain`.
//!
//! Reads only live workspace bytes: the project card (manifest/README/layout),
//! key documentation files, and their heading terms. Never touches the code
//! index, vectors, models, or persistence.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::config::Settings;
use crate::indexing::walker::walk_files;
use crate::query::cards::{ProjectCard, build_card, workspace_dir};
use crate::query::vocabulary::significant_terms;

use super::docs::read_bounded_text;
use super::render::{
    Answer, DoctrineProvenance, Provenance, Substantiation, render_answer_json, render_markdown,
};
use super::synthesize::ModelIdentity;
use crate::documents::tree::parse_markdown;
use crate::query::Gap;

const MAX_INTRO_README_CHARS: usize = 1_600;
const MAX_INTRO_DOCS: usize = 12;
const MAX_INTRO_TERMS: usize = 14;
const DOC_EXTENSIONS: &[&str] = &["md", "markdown", "mdx", "txt", "rst"];
const INTRO_TERM_STOP: &[&str] = &[
    "quick",
    "getting",
    "license",
    "contributing",
    "help",
    "links",
    "resources",
    "status",
];

/// One key documentation file shown in the project introduction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectIntroDoc {
    /// Workspace-relative display label.
    pub file: String,
    /// Document title or first heading.
    pub title: String,
}

/// Deterministic project introduction payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectIntro {
    /// Manifest/README/layout card.
    pub card: ProjectCard,
    /// Bounded README snippet (empty when no README exists).
    pub readme_snippet: String,
    /// Key documentation files in display order.
    pub docs: Vec<ProjectIntroDoc>,
    /// Heading-derived terms to drill into.
    pub terms: Vec<String>,
}

fn has_doc_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            DOC_EXTENSIONS
                .iter()
                .any(|allowed| extension.eq_ignore_ascii_case(allowed))
        })
}

fn relative_label(root: &Path, path: &Path) -> String {
    let label = path
        .strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/");
    label.strip_prefix("./").unwrap_or(&label).to_string()
}

fn collect_configured_docs(settings: &Settings, root: &Path) -> Vec<PathBuf> {
    let mut names: Vec<&String> = settings.documents.collections.keys().collect();
    names.sort();
    let mut files = Vec::new();
    for name in names {
        let Some(collection) = settings.documents.collections.get(name) else {
            continue;
        };
        for configured in &collection.paths {
            let path = if configured.is_absolute() {
                configured.clone()
            } else {
                root.join(configured)
            };
            if path.is_file() {
                if has_doc_extension(&path) {
                    files.push(path);
                }
            } else if path.is_dir() {
                files.extend(walk_files(
                    &path,
                    &DOC_EXTENSIONS
                        .iter()
                        .map(|ext| ext.to_string())
                        .collect::<Vec<_>>(),
                ));
            }
        }
    }
    files
}

fn fallback_docs(root: &Path) -> Vec<PathBuf> {
    let extensions: Vec<String> = DOC_EXTENSIONS.iter().map(|ext| ext.to_string()).collect();
    let mut files = Vec::new();
    if let Ok(entries) = std::fs::read_dir(root) {
        for entry in entries.flatten() {
            let path = entry.path();
            let markdown = path
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| {
                    matches!(
                        extension.to_ascii_lowercase().as_str(),
                        "md" | "markdown" | "mdx" | "rst"
                    )
                });
            if path.is_file() && markdown {
                files.push(path);
            }
        }
    }
    for dir in ["doc", "docs", "documentation", "contributing"] {
        let path = root.join(dir);
        if path.is_dir() {
            files.extend(walk_files(&path, &extensions));
        }
    }
    files
}

fn doc_priority(label: &str, readme: Option<&str>) -> u8 {
    if readme == Some(label) {
        0
    } else if label.starts_with("doc/")
        || label.starts_with("docs/")
        || label.starts_with("documentation/")
    {
        1
    } else if label.starts_with("contributing/") {
        2
    } else {
        3
    }
}

fn cap_chars(text: &str, cap: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= cap {
        return text.to_string();
    }
    let mut end = cap;
    while end > 0 && !chars[end - 1].is_whitespace() {
        end -= 1;
    }
    if end < cap / 2 {
        end = cap;
    }
    let head: String = chars[..end].iter().collect();
    format!("{}…", head.trim_end())
}

fn rank_terms(
    headings: &[(String, usize)],
    fallback_text: &str,
    project_name: &str,
) -> Vec<String> {
    let project = project_name.to_lowercase();
    let mut counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut next_order = 0usize;
    for (heading, weight) in headings {
        for term in significant_terms(heading) {
            if term == project || INTRO_TERM_STOP.contains(&term.as_str()) {
                continue;
            }
            let entry = counts.entry(term).or_insert_with(|| {
                let order = next_order;
                next_order += 1;
                (0, order)
            });
            entry.0 += weight;
        }
    }
    for term in significant_terms(fallback_text).into_iter().take(32) {
        if term == project || INTRO_TERM_STOP.contains(&term.as_str()) {
            continue;
        }
        let entry = counts.entry(term).or_insert_with(|| {
            let order = next_order;
            next_order += 1;
            (0, order)
        });
        entry.0 += 1;
    }
    let mut ranked: Vec<(String, usize, usize)> = counts
        .into_iter()
        .map(|(term, (count, order))| (term, count, order))
        .collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.2.cmp(&b.2)).then(a.0.cmp(&b.0)));
    ranked.truncate(MAX_INTRO_TERMS);
    ranked.into_iter().map(|(term, _, _)| term).collect()
}

/// Build the deterministic no-question project introduction.
#[must_use]
pub fn build_project_intro(settings: &Settings) -> ProjectIntro {
    let root = workspace_dir(settings.workspace_root.as_deref());
    let mut card = build_card(&root);
    let readme_snippet = if card.readme_lead.trim().is_empty() {
        String::new()
    } else {
        cap_chars(card.readme_lead.trim(), MAX_INTRO_README_CHARS)
    };
    let mut files = collect_configured_docs(settings, &root);
    if files.is_empty() {
        files = fallback_docs(&root);
    }
    if let Some(readme) = card.readme.as_deref() {
        let path = root.join(readme);
        if path.is_file() {
            files.push(path);
        }
    }
    let mut dedup: BTreeMap<String, PathBuf> = BTreeMap::new();
    for path in files {
        let label = relative_label(&root, &path);
        if !label.is_empty() {
            dedup.entry(label).or_insert(path);
        }
    }
    let mut entries: Vec<(String, PathBuf)> = dedup.into_iter().collect();
    entries.sort_by(|(left, _), (right, _)| {
        doc_priority(left, card.readme.as_deref())
            .cmp(&doc_priority(right, card.readme.as_deref()))
            .then_with(|| left.cmp(right))
    });
    let total = entries.len();
    let mut docs = Vec::new();
    let mut headings = Vec::new();
    for (label, path) in entries.into_iter().take(MAX_INTRO_DOCS) {
        let Some(body) = read_bounded_text(&path) else {
            continue;
        };
        if body.trim().is_empty() {
            continue;
        }
        let parsed = parse_markdown(&label, &body);
        let lower = label.to_ascii_lowercase();
        let skip_terms = lower.contains("changelog")
            || lower.contains("license")
            || lower.contains("contributing");
        if !skip_terms {
            for section in parsed.sections.iter().take(48) {
                let weight = if section.preamble || section.level <= 1 {
                    3
                } else if section.level == 2 {
                    2
                } else if section.level == 3 {
                    1
                } else {
                    0
                };
                if weight > 0 && !section.heading.is_empty() {
                    headings.push((section.heading.clone(), weight));
                }
            }
        }
        let title = parsed
            .title
            .clone()
            .or_else(|| {
                parsed
                    .sections
                    .first()
                    .map(|section| section.heading.clone())
            })
            .filter(|heading| !heading.is_empty())
            .or_else(|| {
                path.file_stem()
                    .and_then(|stem| stem.to_str())
                    .map(str::to_string)
            })
            .unwrap_or_else(|| label.clone());
        docs.push(ProjectIntroDoc {
            file: label,
            title: cap_chars(&title, 96),
        });
    }
    if total > MAX_INTRO_DOCS {
        card.gaps.push(Gap {
            kind: "project-docs-capped".to_string(),
            detail: format!("showing {MAX_INTRO_DOCS} of {total} documentation files"),
        });
    }
    let terms = rank_terms(&headings, &readme_snippet, &card.name);
    ProjectIntro {
        card,
        readme_snippet,
        docs,
        terms,
    }
}

fn render_intro_body(intro: &ProjectIntro) -> String {
    let card = &intro.card;
    let mut out = String::new();
    out.push_str(&format!("Project: {}", card.name));
    if let Some(version) = card.version.as_deref() {
        out.push_str(&format!(" v{version}"));
    }
    out.push_str(&format!(
        "\nManifest: {}\n",
        card.manifest.as_deref().unwrap_or("none")
    ));
    if intro.readme_snippet.is_empty() {
        out.push_str("\nREADME snippet: (none)\n");
    } else {
        out.push_str(&format!(
            "\nREADME snippet ({}):\n{}\n",
            card.readme.as_deref().unwrap_or("README.md"),
            intro.readme_snippet
        ));
    }
    if !card.layout.is_empty() {
        out.push_str("\nLayout:\n");
        for dir in card.layout.iter().take(12) {
            out.push_str(&format!("  - {dir}\n"));
        }
        if card.layout.len() > 12 {
            out.push_str(&format!("  - … and {} more\n", card.layout.len() - 12));
        }
    }
    out.push_str("\nKey documentation files:\n");
    if intro.docs.is_empty() {
        out.push_str("- (none found)\n");
    } else {
        for doc in &intro.docs {
            out.push_str(&format!("- `{}` — {}\n", doc.file, doc.title));
        }
    }
    out.push_str("\nTerms to drill down into:\n");
    if intro.terms.is_empty() {
        out.push_str("- (none found)\n");
    } else {
        let terms = intro
            .terms
            .iter()
            .map(|term| format!("`{term}`"))
            .collect::<Vec<_>>()
            .join(", ");
        out.push_str(&format!("{terms}\n"));
        out.push_str("\nTry `codanna explain \"<term>\"` or `codanna explain <documentation-file>` to drill down.\n");
    }
    out.push_str(&format!("\nFreshness: {}\n", card.freshness.as_str()));
    out
}

/// Build the native answer twin for a no-question project introduction.
#[must_use]
pub fn project_intro_answer(settings: &Settings) -> Answer {
    let intro = build_project_intro(settings);
    let body = render_intro_body(&intro);
    Answer {
        investigation: Default::default(),
        query: String::new(),
        intent: "orientation".to_string(),
        confidence: 1.0,
        subject: Vec::new(),
        terms: intro.terms.clone(),
        domain: "general".to_string(),
        scope: "project".to_string(),
        planned_searches: vec!["project_intro".to_string()],
        body,
        evidence: Vec::new(),
        docs: Vec::new(),
        gaps: intro.card.gaps.clone(),
        provenance: Provenance {
            route: "project intro".to_string(),
            body_source: "project introduction".to_string(),
            auth: super::evidence::DEFAULT_AUTH.to_string(),
            judged: 0,
            rungs: Vec::new(),
            degraded: false,
            model: None,
            model_identity: ModelIdentity::from_settings(settings, false),
            reranked: false,
            followup: Vec::new(),
            interpreted: false,
            doctrine: DoctrineProvenance {
                abstained: false,
                reasons: Vec::new(),
            },
            row_labels: BTreeMap::new(),
            substantiation: Substantiation::Grounded,
        },
    }
}

/// Render the no-question introduction as JSON or Markdown.
#[must_use]
pub fn render_project_intro(settings: &Settings, json: bool, trace: bool) -> String {
    let answer = project_intro_answer(settings);
    if json {
        render_answer_json(&answer).to_string()
    } else {
        render_markdown(&answer, trace)
    }
}
