//! Documentation grep: deterministic section search over workspace docs.
//!
//! A question about configuration, guarantees, or project shape is answered
//! by prose the repository already ships, not by whatever code row happens
//! to share a word with it. This leg reads markdown and text files from the
//! working tree, splits them into heading-anchored sections, and serves the
//! sections that ground the most query terms.
//!
//! Deterministic and read-only: live bytes at answer time, the shared
//! ignore chains (`walk_files`), the shared term rule and the shared
//! whole-word coverage measure (`word_grounded_atoms`). No model, no
//! embedding backend, no second vocabulary, no second tokenizer. Sections
//! are cited `file :: heading`, the documentation analogue of
//! `file :: symbol` — never line numbers.

use std::path::Path;

use crate::indexing::walker::walk_files;
use crate::query::{GroundedHit, significant_terms, subject_coverage, word_grounded_atoms};

/// Extensions the docs leg reads; markdown first, plain text as the
/// common fallback for `docs/` trees.
const DOC_EXTENSIONS: &[&str] = &["md", "markdown", "mdx", "txt", "rst"];
/// Files scanned per question. The walk is sorted, so the cut is stable.
pub const EXPLAIN_DOC_FILES: usize = 200;
/// Bytes read per doc file; a larger file is skipped, never half-read.
pub const EXPLAIN_DOC_FILE_BYTES: u64 = 512 * 1024;
/// Sections served per answer.
pub const EXPLAIN_DOC_ROWS: usize = 3;
/// Lines kept per served section.
pub const EXPLAIN_DOC_SECTION_LINES: usize = 12;
/// Chars kept per served section; truncation is labelled, never silent.
pub const EXPLAIN_DOC_SECTION_CHARS: usize = 600;

/// One citable documentation section: a heading plus the prose under it.
#[derive(Debug, Clone, PartialEq)]
pub struct DocSection {
    /// Workspace-relative file path.
    pub file: String,
    /// Heading text without markup; the section's identity.
    pub heading: String,
    /// 1-based first line in the live file (the heading line).
    pub start_line: u32,
    /// 1-based last line served.
    pub end_line: u32,
    /// Lines the section spans in the live file.
    pub total_lines: u32,
    /// Heading plus body, capped.
    pub text: String,
    /// More lines existed than the cap allowed.
    pub truncated: bool,
    /// Distinct query terms grounded as whole words.
    pub coverage: usize,
    /// A query term appears in the heading itself.
    pub heading_hit: bool,
    /// Share of the heading's significant words that are query terms:
    /// 1.0 for a heading that names the question, near zero for one that
    /// mentions it in passing.
    pub heading_focus: f32,
}

impl DocSection {
    /// Citation identity: `file :: heading`, matching the code rows' shape.
    #[must_use]
    pub fn citation(&self) -> String {
        format!("{} :: {}", self.file, self.heading)
    }
}

/// True when one line opens a markdown heading; returns its text.
fn heading_of(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    let hashes = trimmed.chars().take_while(|c| *c == '#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = &trimmed[hashes..];
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let text = rest.trim().trim_end_matches('#').trim();
    if text.is_empty() { None } else { Some(text) }
}

/// Split one document into heading-anchored sections.
///
/// Content before the first heading carries no identity and is dropped:
/// preambles are badges, tables of contents, and licence blocks, which is
/// exactly the noise this leg exists to avoid. Fenced code blocks are
/// tracked so a `#` comment inside one never opens a section.
#[must_use]
pub fn sections(file: &str, body: &str) -> Vec<DocSection> {
    let lines: Vec<&str> = body.lines().collect();
    let mut out: Vec<DocSection> = Vec::new();
    let mut fence = false;
    let mut current: Option<(String, usize)> = None;
    let mut body_lines = 0usize;
    for (index, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            fence = !fence;
        }
        let heading = if fence { None } else { heading_of(line) };
        if let Some(text) = heading {
            if let Some((title, start)) = current.take() {
                if body_lines > 0 {
                    out.push(build_section(file, &lines, title, start, index));
                }
            }
            current = Some((text.to_string(), index));
            body_lines = 0;
            continue;
        }
        if current.is_some() && !trimmed.is_empty() {
            body_lines += 1;
        }
    }
    if let Some((title, start)) = current.take() {
        if body_lines > 0 {
            out.push(build_section(file, &lines, title, start, lines.len()));
        }
    }
    out
}

/// Cap one section to the served line and char budgets.
fn build_section(
    file: &str,
    lines: &[&str],
    heading: String,
    start: usize,
    end: usize,
) -> DocSection {
    let span = &lines[start..end.min(lines.len())];
    // Trailing blank lines belong to the next section, not this one.
    let mut kept = span;
    while kept.last().is_some_and(|line| line.trim().is_empty()) {
        kept = &kept[..kept.len() - 1];
    }
    let total_lines = kept.len() as u32;
    // Take whole lines until the char cap would break: a section cut
    // mid-word reads as corrupted text, and the flag says what was lost.
    let mut text = String::new();
    let mut shown = 0usize;
    for line in kept.iter().take(EXPLAIN_DOC_SECTION_LINES) {
        let addition = if text.is_empty() {
            line.len()
        } else {
            line.len() + 1
        };
        if text.len() + addition > EXPLAIN_DOC_SECTION_CHARS {
            break;
        }
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(line);
        shown += 1;
    }
    DocSection {
        file: file.to_string(),
        heading,
        start_line: start as u32 + 1,
        end_line: (start + shown.saturating_sub(1)) as u32 + 1,
        total_lines,
        text,
        truncated: shown < kept.len(),
        coverage: 0,
        heading_hit: false,
        heading_focus: 0.0,
    }
}

/// Query terms one section grounds as whole words, plus how much of the
/// heading is about the question. One term set drives both, so a term
/// that grounds the body is judged by the same vocabulary on the
/// heading: coverage counts whole-word grounding over heading plus body,
/// and heading focus is the share of the heading's significant words
/// that name the query, via the shared subject-coverage helper.
fn score(section: &mut DocSection, terms: &[String]) {
    let hit = GroundedHit {
        id: section.citation(),
        name: section.heading.clone(),
        content: section.text.clone(),
        doc: String::new(),
        vector_score: None,
        edge_names: Vec::new(),
    };
    section.coverage = word_grounded_atoms(terms, &hit);
    section.heading_focus = heading_focus(&section.heading, terms);
    section.heading_hit = section.heading_focus > 0.0;
}

/// Share of a heading's significant words that name the query terms.
/// Each significant heading word is one hit for the shared
/// subject-coverage helper, so the docs leg asks "is this question about
/// this row" the same way the grounding gate does instead of keeping a
/// second formula.
fn heading_focus(heading: &str, terms: &[String]) -> f32 {
    if terms.is_empty() {
        return 0.0;
    }
    let words = significant_terms(heading);
    if words.is_empty() {
        return 0.0;
    }
    let hits: Vec<GroundedHit> = words
        .iter()
        .map(|word| GroundedHit {
            id: String::new(),
            name: word.clone(),
            content: String::new(),
            doc: String::new(),
            vector_score: None,
            edge_names: Vec::new(),
        })
        .collect();
    let refs: Vec<&GroundedHit> = hits.iter().collect();
    subject_coverage(terms, &refs)
}

/// Sections that earn a place through the heading bar: the heading must
/// be about the question — at least half its significant words are query
/// terms — and a question with two or more terms needs a section
/// grounding two of them. A heading is how a reader scans documentation,
/// so a section whose body merely mentions the words is a coincidence,
/// not an answer.
fn admits_heading(section: &DocSection, terms: &[String]) -> bool {
    let floor = terms.len().min(2).max(1);
    section.coverage >= floor && section.heading_focus >= HEADING_FOCUS_FLOOR
}

/// Sections that earn a place, either bar: the heading bar above, or the
/// calibrated dense path for short and category-labelled sections.
fn admits(section: &DocSection, terms: &[String]) -> bool {
    admits_heading(section, terms) || admits_dense(section, terms)
}

/// Second admission path: a weak Axis B task-value proxy, not a
/// correctness signal. Body coverage is lexical grounding, and a section
/// can mention every word without answering. Two rescues only:
///
/// * strong-heading thin-body: the heading names the question (focus in
///   `[0.4, 0.5)`, just under the heading bar) and the body grounds at
///   least one term — short sections of install commands, not prose;
/// * category-heading full-body: the heading shares no query term at all
///   (a pure label like `Integration`), but the body of a multi-term
///   question grounds every term.
///
/// Anything the heading path already admits needs no rescue; anything with
/// a partially on-topic heading below the bar stays out, as does any
/// single-term coincidence. Pure over the already-scored section: no I/O,
/// no model, nothing persisted.
#[must_use]
pub fn admits_dense(section: &DocSection, terms: &[String]) -> bool {
    if terms.is_empty() {
        return false;
    }
    let thin_body_rescue = section.heading_hit
        && section.heading_focus >= DENSE_FOCUS_RESCUE_FLOOR
        && section.heading_focus < HEADING_FOCUS_FLOOR
        && section.coverage >= 1;
    let full_body_rescue = !section.heading_hit
        && terms.len() >= 2
        && section.coverage >= 2
        && section.coverage >= terms.len();
    thin_body_rescue || full_body_rescue
}

/// True when documentation answers on its own: served sections cleared
/// the coverage bar, so they are deterministic evidence, not candidates
/// the judge was asked about. The single place that decides whether docs
/// substantiate prose.
#[must_use]
pub fn substantiates(docs: &[DocSection]) -> bool {
    !docs.is_empty()
}

/// Grep the workspace documentation for the sections that answer `query`.
///
/// Terms come from the one shared rule (`order_terms`), so coverage and
/// heading focus never disagree about vocabulary. Returns at most `limit`
/// sections, best first.
#[must_use]
pub fn grep(root: &Path, query: &str, limit: usize) -> Vec<DocSection> {
    let terms = super::evidence::order_terms(query);
    if terms.is_empty() || limit == 0 {
        return Vec::new();
    }
    let extensions: Vec<String> = DOC_EXTENSIONS
        .iter()
        .map(|ext| (*ext).to_string())
        .collect();
    let mut pool: Vec<DocSection> = Vec::new();
    for path in walk_files(root, &extensions)
        .into_iter()
        .take(EXPLAIN_DOC_FILES)
    {
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        if meta.len() > EXPLAIN_DOC_FILE_BYTES {
            continue;
        }
        let Ok(body) = std::fs::read_to_string(&path) else {
            continue;
        };
        let relative = path.strip_prefix(root).unwrap_or(&path);
        let file = relative.to_string_lossy().replace('\\', "/");
        for mut section in sections(&file, &body) {
            score(&mut section, &terms);
            if admits(&section, &terms) {
                pool.push(section);
            }
        }
    }
    pool.sort_by(|a, b| {
        b.coverage
            .cmp(&a.coverage)
            .then_with(|| b.heading_focus.total_cmp(&a.heading_focus))
            .then_with(|| a.text.len().cmp(&b.text.len()))
            .then_with(|| a.file.cmp(&b.file))
            .then_with(|| a.start_line.cmp(&b.start_line))
    });
    // The best section always serves; admission already held every row to
    // the same heading bar, so the ranking order is the serving order.
    let mut out: Vec<DocSection> = Vec::new();
    for section in pool {
        out.push(section);
        if out.len() >= limit {
            break;
        }
    }
    out
}

/// Share of a heading's significant words that must be query terms.
const HEADING_FOCUS_FLOOR: f32 = 0.5;

/// Lower edge of the thin-body rescue band: the `Install (macOS, Linux,
/// WSL)` heading scores 0.4 against its question, just under the bar.
const DENSE_FOCUS_RESCUE_FLOOR: f32 = 0.4;
