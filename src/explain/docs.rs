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

use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::documents::tree::DocBranchContext;
use crate::indexing::walker::walk_files;
use crate::query::vocabulary::{term_forms, term_grounded_in_forms, text_token_forms};
use crate::query::{GroundedHit, significant_terms, subject_coverage};

/// Extensions the docs leg reads; markdown first, plain text as the
/// common fallback for `docs/` trees.
const DOC_EXTENSIONS: &[&str] = &["md", "markdown", "mdx", "txt", "rst"];

pub(super) fn document_path(query: &str) -> Option<&Path> {
    let raw = query.trim().trim_matches('`');
    let path = Path::new(raw);
    (!raw.contains(char::is_whitespace)
        && path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| DOC_EXTENSIONS.contains(&extension)))
    .then_some(path)
}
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
/// Adjacent sibling sections expanded under one matched heading parent.
pub const EXPLAIN_DOC_SIBLING_LIMIT: usize = 2;
/// Minimum query content terms required for heading-path ancestor admission.
const EXPANSION_MIN_CONTENT_TERMS: usize = 2;
/// Minimum content-term coverage required alongside an ancestor-path match.
const EXPANSION_MIN_CONTENT_COVERAGE: usize = 1;
/// Branches summarised in model/decision context.
pub const BRANCH_CONTEXT_BRANCHES: usize = 3;
/// Outline lines shown per branch in bounded context.
pub const BRANCH_CONTEXT_OUTLINE: usize = 8;
/// Matched heading paths shown per branch in bounded context.
pub const BRANCH_CONTEXT_MATCHED: usize = 3;
/// Character cap for the bounded branch context summary.
pub const BRANCH_CONTEXT_CHARS: usize = 320;

pub(crate) fn read_bounded_text(path: &Path) -> Option<String> {
    if !path.symlink_metadata().ok()?.is_file() {
        return None;
    }
    let file = std::fs::File::open(path).ok()?;
    let mut text = String::new();
    file.take(EXPLAIN_DOC_FILE_BYTES + 1)
        .read_to_string(&mut text)
        .ok()?;
    (text.len() as u64 <= EXPLAIN_DOC_FILE_BYTES).then_some(text)
}

/// One citable documentation section: a heading plus the prose under it.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct DocSection {
    /// Workspace-relative file path.
    pub file: String,
    /// Heading text without markup; the section's identity.
    pub heading: String,
    /// Full heading path from document root through this section
    /// (empty for purpose metadata and synthetic sections). Repeated
    /// leaf headings under different parents stay distinct through it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub heading_path: Vec<String>,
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
    /// Admitted by the bounded read-only index lookup after live grep
    /// missed: the section was verified against live bytes and directly
    /// answers the requested action and object.
    pub store_verified: bool,
    /// Branch orientation when the section arrived from an indexed branch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<DocBranchContext>,
}

/// Render bounded branch outline context for model/decision state.
///
/// Empty input returns `None`, keeping default prompt and payload bytes
/// unchanged. Output is deterministic and capped in branches, outline lines,
/// and characters.
#[must_use]
pub fn branch_context_summary(branches: &[DocBranchContext]) -> Option<String> {
    if branches.is_empty() {
        return None;
    }
    let mut parts = Vec::new();
    for branch in branches.iter().take(BRANCH_CONTEXT_BRANCHES) {
        let title = branch
            .title
            .as_deref()
            .filter(|title| !title.is_empty())
            .unwrap_or(&branch.file);
        let mut part = format!("{} ({})", branch.file, title);
        if !branch.matched.is_empty() {
            part.push_str("; matched: ");
            part.push_str(
                &branch.matched[..branch.matched.len().min(BRANCH_CONTEXT_MATCHED)].join(" | "),
            );
        }
        if !branch.outline.is_empty() {
            part.push_str("; outline: ");
            part.push_str(
                &branch.outline[..branch.outline.len().min(BRANCH_CONTEXT_OUTLINE)].join(" | "),
            );
        }
        parts.push(part);
    }
    let raw = parts.join(" || ");
    let bounded = crate::decision::truncate_excerpt(&raw, BRANCH_CONTEXT_CHARS);
    (!bounded.trim().is_empty()).then_some(bounded)
}

/// Stable identity for one doc section: file, full heading path, leaf
/// heading, and start line, length-prefixed so segments can never bleed
/// into each other. The one doc-identity owner for dedupe and generic
/// record ids; the external citation string stays `file :: heading`.
#[must_use]
pub fn doc_identity_key(
    file: &str,
    heading_path: &[String],
    heading: &str,
    start_line: u32,
) -> String {
    let mut key = String::new();
    let mut push = |part: &str| {
        key.push_str(&part.len().to_string());
        key.push(':');
        key.push_str(part);
        key.push('|');
    };
    push(file);
    for segment in heading_path {
        push(segment);
    }
    push(heading);
    push(&start_line.to_string());
    key
}

/// Decoded fields of one doc identity key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocIdentity {
    /// Workspace-relative file path.
    pub file: String,
    /// Full heading path from document root through this section.
    pub heading_path: Vec<String>,
    /// Leaf heading text.
    pub heading: String,
    /// 1-indexed start line of the section.
    pub start_line: u32,
}

/// Decode one length-prefixed doc identity key from the front of `input`,
/// returning the decoded fields and the bytes consumed. A key carries at
/// least file, heading, and start line; heading-path segments sit between
/// file and the leaf heading.
#[must_use]
pub fn decode_doc_identity_key_prefix(input: &str) -> Option<(DocIdentity, usize)> {
    let mut offset = 0usize;
    let mut parts: Vec<&str> = Vec::new();
    loop {
        let rest = &input[offset..];
        let colon = rest.find(':')?;
        let digits = &rest[..colon];
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let len: usize = digits.parse().ok()?;
        let start = offset + colon + 1;
        if !input.is_char_boundary(start) {
            return None;
        }
        let end = start.checked_add(len)?;
        if end > input.len() || !input.is_char_boundary(end) {
            return None;
        }
        let part = &input[start..end];
        if input.as_bytes().get(end).copied() != Some(b'|') {
            return None;
        }
        parts.push(part);
        offset = end + 1;
        let boundary = offset == input.len() || input[offset..].starts_with(", ");
        if boundary && parts.len() >= 3 {
            break;
        }
    }
    let start_line: u32 = parts.last()?.parse().ok()?;
    let file = parts[0].to_string();
    let heading = parts[parts.len() - 2].to_string();
    let heading_path = parts[1..parts.len() - 2]
        .iter()
        .map(|part| (*part).to_string())
        .collect();
    Some((
        DocIdentity {
            file,
            heading_path,
            heading,
            start_line,
        },
        offset,
    ))
}

/// Decode one complete length-prefixed doc identity key.
#[must_use]
pub fn decode_doc_identity_key(input: &str) -> Option<DocIdentity> {
    let (fields, consumed) = decode_doc_identity_key_prefix(input)?;
    (consumed == input.len()).then_some(fields)
}

impl DocSection {
    /// Citation identity: `file :: heading`, matching the code rows' shape.
    #[must_use]
    pub fn citation(&self) -> String {
        crate::query::citation_label(&self.file, &self.heading)
    }

    /// Stable identity of this section (see [`doc_identity_key`]).
    #[must_use]
    pub fn identity_key(&self) -> String {
        doc_identity_key(
            &self.file,
            &self.heading_path,
            &self.heading,
            self.start_line,
        )
    }
}

/// Split one document into heading-anchored sections.
///
/// Delegates to the shared markdown tree parser so live grep and the
/// indexed document tree agree on headings, fenced code, and preambles.
/// Content before the first heading is preserved as a level-0 preamble
/// section headed by the document title (or file stem), making README
/// preambles citable instead of dropped.
#[must_use]
pub fn sections(file: &str, body: &str) -> Vec<DocSection> {
    let tree = crate::documents::tree::parse_markdown(file, body);
    let mut out = Vec::with_capacity(tree.sections.len());
    for raw in tree.sections {
        let lines: Vec<&str> = raw.text.lines().collect();
        if lines.is_empty() {
            continue;
        }
        let mut text = String::new();
        let mut shown = 0usize;
        for line in lines.iter().take(EXPLAIN_DOC_SECTION_LINES) {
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
        let total_lines = lines.len() as u32;
        out.push(DocSection {
            heading_path: raw.heading_path,
            file: file.to_string(),
            heading: raw.heading,
            start_line: raw.start_line,
            end_line: raw.start_line + shown.saturating_sub(1) as u32,
            total_lines,
            text,
            truncated: shown < lines.len(),
            coverage: 0,
            heading_hit: false,
            heading_focus: 0.0,
            store_verified: false,
            branch: None,
        });
    }
    out
}

/// Base query atoms for document coverage before procedure-frame filtering.
fn base_required_terms(query: &str) -> Vec<String> {
    let mut terms = significant_terms(query);
    if query
        .split_whitespace()
        .next()
        .is_some_and(|word| word.eq_ignore_ascii_case("explain"))
        && terms.len() > 1
    {
        terms.retain(|term| term != "explain");
    }
    terms
}

/// Frame-aware required terms for documentation coverage: when the shared
/// procedure-frame predicate identifies a how-to question form, generic
/// frame nouns (`ways`, `steps`, ...) are dropped from required coverage.
/// Stems and camel-derived aliases expand matching only, never requirements.
#[must_use]
pub fn frame_required_terms(query: &str) -> Vec<String> {
    let mut terms = base_required_terms(query);
    if crate::query::is_procedure_frame_query(query) {
        terms.retain(|term| !is_procedure_frame(term));
    }
    terms
}

/// Required query atoms for document coverage.
///
/// Coverage and qualification count these frame-aware terms once each;
/// generic procedure-frame nouns describe the question form rather than an
/// answer requirement.
#[must_use]
pub fn required_terms(query: &str) -> Vec<String> {
    frame_required_terms(query)
}

/// Score a copy of one section against explicit terms using the shared
/// coverage and heading-focus rule. Pure: no I/O or store access.
#[must_use]
pub fn frame_scored_section(section: &DocSection, terms: &[String]) -> DocSection {
    let mut scored = section.clone();
    score(&mut scored, terms);
    scored
}

/// Query atoms one section grounds as whole words, plus how much of the
/// heading is about the question. Coverage counts each required atom once,
/// matching through whole-word tokens (camel/snake aware) and stem aliases;
/// heading focus is the share of the heading's significant words that name
/// the query. Unlowercased tokenization keeps camelCase identifiers split
/// into their real words on both sides.
fn score(section: &mut DocSection, terms: &[String]) {
    let haystack = format!("{} {}", section.heading, section.text);
    let tokens = text_token_forms(&haystack);
    section.coverage = terms
        .iter()
        .filter(|term| term_grounded_in_forms(term, &tokens))
        .count();
    let forms: Vec<String> = terms.iter().flat_map(|term| term_forms(term)).collect();
    section.heading_focus = heading_focus(&section.heading, &forms);
    section.heading_hit = section.heading_focus > 0.0;
}

/// Retain the heading plus the most pertinent part of a long section.
/// Qualification still sees only the bytes we can show, never terms found
/// in parts of the document outside the excerpt.
fn focus_section(section: &mut DocSection, lines: &[&str], terms: &[String]) {
    if !section.truncated || section.text.is_empty() {
        return;
    }
    let start = (section.start_line - 1) as usize;
    let end = start + section.total_lines as usize;
    let forms: Vec<_> = terms.iter().map(|term| term_forms(term)).collect();
    let Some((index, hits)) = lines[start + 1..end]
        .iter()
        .enumerate()
        .map(|(index, line)| {
            let tokens = text_token_forms(line);
            let hits = forms
                .iter()
                .filter(|variants| variants.iter().any(|form| tokens.contains(form)))
                .count();
            (start + 1 + index, hits)
        })
        .max_by_key(|(index, hits)| (*hits, std::cmp::Reverse(*index)))
    else {
        return;
    };
    if hits == 0 || index < section.end_line as usize {
        return;
    }
    let mut text = format!("{}\n<!-- preceding section lines omitted -->", lines[start]);
    let remaining = EXPLAIN_DOC_SECTION_CHARS.saturating_sub(text.len() + 1);
    if remaining < 48 {
        return;
    }
    for (line_index, line) in lines
        .iter()
        .enumerate()
        .take(end)
        .skip(index)
        .take(EXPLAIN_DOC_SECTION_LINES - 2)
    {
        let available = EXPLAIN_DOC_SECTION_CHARS.saturating_sub(text.len() + 1);
        if available == 0 || (line_index > index && line.len() > available) {
            break;
        }
        text.push('\n');
        let mut line_end = available.min(line.len());
        while line_end > 0 && !line.is_char_boundary(line_end) {
            line_end -= 1;
        }
        text.push_str(&line[..line_end]);
        section.end_line = (line_index + 1) as u32;
    }
    section.text = text;
}

/// Shared how-to frame vocabulary lives in the query vocabulary owner;
/// docs, evidence, and prompts consume this single rule.
pub use crate::query::is_procedure_frame;

/// Direct-answer admission for a section verified by the indexed lookup.
///
/// Content terms (required atoms minus generic how-to frame nouns) all
/// have to be grounded as whole words in the section, and the heading
/// must either name a content term (the requested action or object), or
/// the body must ground every content term of a multi-term requirement
/// under a category heading. A single ungrounded term, a non-procedure
/// section that merely mentions a word, or an empty requirement declines.
#[must_use]
pub fn admits_store_direct(section: &DocSection, terms: &[String]) -> bool {
    if section.file.is_empty() || section.heading.is_empty() {
        return false;
    }
    let core: Vec<&String> = terms
        .iter()
        .filter(|term| !is_procedure_frame(term))
        .collect();
    if core.is_empty() {
        return false;
    }
    let heading = text_token_forms(&section.heading);
    let body = text_token_forms(&section.text);
    let heading_hit = core
        .iter()
        .any(|term| term_grounded_in_forms(term, &heading));
    let all_grounded = core
        .iter()
        .all(|term| term_grounded_in_forms(term, &heading) || term_grounded_in_forms(term, &body));
    if !all_grounded {
        return false;
    }
    if heading_hit {
        return true;
    }
    // Category heading (names no requested term) with strong body support:
    // every content term is grounded in the section and at least two
    // terms were required, so a single coincidental word cannot qualify.
    core.len() >= 2 && core.iter().all(|term| term_grounded_in_forms(term, &body))
}

/// Frame-aware live document admission: the existing heading/dense bars,
/// plus direct qualification for procedure-frame questions whose remaining
/// content terms are all grounded under an on-topic heading. Pure over an
/// already scored section; no I/O or store access.
#[must_use]
pub fn frame_admitted(section: &DocSection, query: &str, terms: &[String]) -> bool {
    admits(section, terms)
        || (crate::query::is_procedure_frame_query(query) && qualifies(section, terms))
}

/// Pure task-value facts for structural docs admission expansion: content
/// terms after procedure-frame stripping, their whole-word coverage across
/// heading, text, and heading-path ancestors, and whether the leaf heading
/// or an ancestor heading named a content term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DocExpansionFacts {
    /// Required content terms remaining after procedure-frame stripping.
    pub content_terms: usize,
    /// Distinct content terms grounded in the section's own heading or
    /// body (ancestor heading tokens never count as coverage).
    pub content_coverage: usize,
    /// A content term appears in the leaf heading itself.
    pub heading_hit: bool,
    /// A content term appears in an ancestor heading path segment.
    pub ancestor_hit: bool,
}

fn doc_content_terms(terms: &[String]) -> Vec<&String> {
    terms
        .iter()
        .filter(|term| !is_procedure_frame(term))
        .collect()
}

fn heading_path_ancestor_tokens(section: &DocSection) -> HashSet<String> {
    let Some((_, ancestors)) = section.heading_path.split_last() else {
        return HashSet::new();
    };
    if ancestors.is_empty() {
        return HashSet::new();
    }
    text_token_forms(&ancestors.join(" ")).into_iter().collect()
}

/// Compute deterministic expansion facts over one section. Pure: no I/O.
#[must_use]
pub fn doc_expansion_facts(section: &DocSection, terms: &[String]) -> DocExpansionFacts {
    let content = doc_content_terms(terms);
    if content.is_empty() {
        return DocExpansionFacts {
            content_terms: 0,
            content_coverage: 0,
            heading_hit: false,
            ancestor_hit: false,
        };
    }
    let heading: HashSet<String> = text_token_forms(&section.heading).into_iter().collect();
    let body: HashSet<String> = text_token_forms(&section.text).into_iter().collect();
    let ancestors = heading_path_ancestor_tokens(section);
    let mut content_coverage = 0usize;
    let mut heading_hit = false;
    let mut ancestor_hit = false;
    for term in &content {
        let in_heading = term_grounded_in_forms(term, &heading);
        let in_body = term_grounded_in_forms(term, &body);
        let in_ancestor = !ancestors.is_empty() && term_grounded_in_forms(term, &ancestors);
        heading_hit |= in_heading;
        ancestor_hit |= in_ancestor;
        // Coverage counts only the section's own heading/body.
        // Ancestor tokens set `ancestor_hit` but never coverage:
        // otherwise every section under a grounding parent would
        // inherit the parent's coverage and admit on parentage alone.
        if in_heading || in_body {
            content_coverage += 1;
        }
    }
    DocExpansionFacts {
        content_terms: content.len(),
        content_coverage,
        heading_hit,
        ancestor_hit,
    }
}

/// Gated structural expansion: multi-term mechanism/feature asks may admit a
/// subsection whose heading-path ancestor names a content term while the
/// section content covers at least one content term. Legacy calls pass
/// `enabled = false` and use the original admission untouched.
#[must_use]
pub fn doc_expansion_admitted(facts: &DocExpansionFacts) -> bool {
    facts.content_terms >= EXPANSION_MIN_CONTENT_TERMS
        && facts.ancestor_hit
        && facts.content_coverage >= EXPANSION_MIN_CONTENT_COVERAGE
}

/// Admission with the gated structural expansion path.
#[must_use]
pub fn admits_with_expansion(
    section: &DocSection,
    query: &str,
    terms: &[String],
    expansion_enabled: bool,
) -> bool {
    if !expansion_enabled {
        return frame_admitted(section, query, terms);
    }
    frame_admitted(section, query, terms)
        || doc_expansion_admitted(&doc_expansion_facts(section, terms))
}

/// Task-qualified check with the gated structural expansion path.
#[must_use]
pub fn qualifies_with_expansion(
    section: &DocSection,
    terms: &[String],
    expansion_enabled: bool,
) -> bool {
    if !expansion_enabled {
        return qualifies(section, terms);
    }
    qualifies(section, terms) || doc_expansion_admitted(&doc_expansion_facts(section, terms))
}

/// Adapter policy admission with the gated structural expansion path.
#[must_use]
pub fn admits_section_policy_with_expansion(
    section: &DocSection,
    terms: &[String],
    expansion_enabled: bool,
) -> bool {
    let base = admits_section_policy(
        section.coverage,
        section.heading_hit,
        section.heading_focus,
        section.store_verified,
        terms,
    );
    if !expansion_enabled {
        return base;
    }
    base || doc_expansion_admitted(&doc_expansion_facts(section, terms))
}

/// Bounded adjacent siblings under the same non-empty parent heading path.
/// Pure over already-parsed sections; callers score the returned copies and
/// enforce the existing doc row/char caps. Ordering is nearest neighbour by
/// document line distance, then document order.
#[must_use]
pub fn sibling_sections_under_parent(
    seed: &DocSection,
    all: &[DocSection],
    terms: &[String],
    limit: usize,
) -> Vec<DocSection> {
    if limit == 0 || seed.heading_path.len() < 2 {
        return Vec::new();
    }
    let parent = &seed.heading_path[..seed.heading_path.len() - 1];
    let seed_id = seed.identity_key();
    // A sibling earns expansion only by qualifying on its own under
    // the same structural bars as a top-level section (normal
    // admission, task qualification, or gated structural expansion).
    // Sharing the seed's parent heading — even when that parent names
    // a query term — never admits a section that grounds nothing.
    let mut siblings: Vec<(u32, u32, DocSection)> = all
        .iter()
        .filter(|section| {
            if section.identity_key() == seed_id || section.heading_path.len() < 2 {
                return false;
            }
            if section.heading_path[..section.heading_path.len() - 1] != *parent {
                return false;
            }
            admits(section, terms)
                || qualifies(section, terms)
                || doc_expansion_admitted(&doc_expansion_facts(section, terms))
        })
        .map(|section| {
            (
                section.start_line.abs_diff(seed.start_line),
                section.start_line,
                section.clone(),
            )
        })
        .collect();
    siblings.sort_by_key(|(distance, start, section)| {
        (
            *distance,
            *start,
            section.file.clone(),
            section.heading.clone(),
        )
    });
    siblings.truncate(limit);
    siblings
        .into_iter()
        .map(|(_, _, section)| section)
        .collect()
}

fn qualifies_facts(
    coverage: usize,
    heading_hit: bool,
    store_verified: bool,
    terms: &[String],
) -> bool {
    let need = terms.len().max(1);
    store_verified || (heading_hit && coverage >= need)
}

/// True when a section is a task-qualified answer: either the live
/// heading bar holds (heading hit plus every required atom) or the
/// indexed fallback admitted a directly answering verified section.
#[must_use]
pub fn qualifies(section: &DocSection, terms: &[String]) -> bool {
    if section.file.is_empty() || section.heading.is_empty() {
        return false;
    }
    qualifies_facts(
        section.coverage,
        section.heading_hit,
        section.store_verified,
        terms,
    )
}

/// Shared admission decision for a live-byte-verified indexed section.
///
/// Tree, chunk, and indexed fallback paths all call this owner instead of
/// duplicating predicate combinations. Admitted sections are marked
/// `store_verified`; declined sections keep their original facts.
pub fn admit_verified_section(section: &mut DocSection, terms: &[String]) -> bool {
    let admitted = admits_store_direct(section, terms) || admits(section, terms);
    if admitted {
        section.store_verified = true;
    }
    admitted
}

/// Shared admission decision for a live-byte-verified indexed section with
/// optional structural expansion admission.
pub fn admit_verified_section_with_expansion(
    section: &mut DocSection,
    terms: &[String],
    expansion_enabled: bool,
) -> bool {
    if admit_verified_section(section, terms) {
        return true;
    }
    if expansion_enabled && doc_expansion_admitted(&doc_expansion_facts(section, terms)) {
        section.store_verified = true;
        return true;
    }
    false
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

/// Sections that earn a place, either bar: the heading bar above, or the
/// calibrated dense path for short and category-labelled sections.
pub fn admits(section: &DocSection, terms: &[String]) -> bool {
    admits_facts(
        section.coverage,
        section.heading_hit,
        section.heading_focus,
        section.store_verified,
        terms,
    )
}

/// Pure admission facts shared by live sections and generic DocRecord
/// payloads, so the adapter cannot drift from the native heading/dense bars.
#[must_use]
pub fn admits_facts(
    coverage: usize,
    heading_hit: bool,
    heading_focus: f32,
    store_verified: bool,
    terms: &[String],
) -> bool {
    if store_verified {
        return true;
    }
    let floor = terms.len().clamp(1, 2);
    let heading_bar = coverage >= floor && heading_focus >= HEADING_FOCUS_FLOOR;
    let thin_body_rescue = heading_hit
        && (DENSE_FOCUS_RESCUE_FLOOR..HEADING_FOCUS_FLOOR).contains(&heading_focus)
        && coverage >= 1;
    let full_body_rescue =
        !heading_hit && terms.len() >= 2 && coverage >= 2 && coverage >= terms.len();
    heading_bar || thin_body_rescue || full_body_rescue
}

/// Adapter admission policy over scored doc payload facts: the existing
/// strict task-qualified bar (`heading_hit` + every required term) OR the
/// heading-focus bar (heading names the question and grounds at least
/// `min(terms, 2)` atoms). Unlike live `admits_dense`, a category lead whose
/// heading names nothing query-related never becomes direct answer
/// substantiation; callers still see it as an investigation candidate.
#[must_use]
pub fn admits_section_policy(
    coverage: usize,
    heading_hit: bool,
    heading_focus: f32,
    store_verified: bool,
    terms: &[String],
) -> bool {
    if store_verified {
        return true;
    }
    let qualified = qualifies_facts(coverage, heading_hit, false, terms);
    let heading_floor = terms.len().clamp(1, 2);
    let heading_focused =
        heading_hit && coverage >= heading_floor && heading_focus >= HEADING_FOCUS_FLOOR;
    qualified || heading_focused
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

/// Narrow doc-only answer selector for the rendering capability: the first
/// served section that is both verified and task-qualified (a heading hit
/// grounding every query term). Generic sections, duplicate headings without
/// a hit, and empty pools never select. Nonempty docs alone are not proof.
#[must_use]
pub fn select_answer<'a>(docs: &'a [DocSection], terms: &[String]) -> Option<&'a DocSection> {
    docs.iter().find(|doc| qualifies(doc, terms))
}

/// Direct citable excerpt for the digest: citation identity plus the served
/// section text, whole and labelled when truncated. No model prose.
#[must_use]
pub fn digest_excerpt(doc: &DocSection) -> String {
    let mut out = format!("{}\n{}", doc.citation(), doc.text);
    if doc.truncated {
        out.push_str("\n(section truncated to the served budget)");
    }
    out
}

/// Narrow adapter from an indexed document hit to a live-verified section.
///
/// Only in-scope results convert: the candidate path must resolve inside one
/// of the allowed roots (canonical containment, so symlinks escaping scope
/// decline), the live file must read, and the stored heading must resolve to
/// an actual live section via `sections`. A highlighted preview, stored
/// heading hierarchy, or unchecked byte range alone is never a citation.
/// Out-of-range or non-UTF-8-boundary spans decline; exact file plus span
/// duplicates are for the caller to dedupe. Returns `None` for any miss so
/// the caller can record the cause before considering code precedence.
#[must_use]
pub fn from_store_hit(
    hit: &crate::documents::store::SearchResult,
    allowed_roots: &[std::path::PathBuf],
    terms: &[String],
) -> Option<DocSection> {
    from_store_hit_with_workspace(hit, allowed_roots, None, terms)
}

/// Common live-verification input from either a chunk hit or a tree hit.
struct StoreCandidate<'a> {
    source_path: &'a Path,
    heading_context: &'a [String],
    byte_range: (usize, usize),
    content_preview: &'a str,
}

/// Same live verification as [`from_store_hit`], with an optional workspace
/// root used only to format a workspace-relative citation label when the
/// configured collection root is a single file or a subdirectory.
#[must_use]
pub fn from_store_hit_with_workspace(
    hit: &crate::documents::store::SearchResult,
    allowed_roots: &[std::path::PathBuf],
    workspace_root: Option<&Path>,
    terms: &[String],
) -> Option<DocSection> {
    verify_store_candidate(
        StoreCandidate {
            source_path: &hit.source_path,
            heading_context: &hit.heading_context,
            byte_range: hit.byte_range,
            content_preview: &hit.content_preview,
        },
        allowed_roots,
        workspace_root,
        terms,
    )
}

/// Live-verify one hierarchical section-tree hit.
///
/// Same containment, freshness, heading-anchor, and scoring rules as the
/// chunk path: the index supplies a candidate branch node, never a citation.
#[must_use]
pub fn from_tree_hit_with_workspace(
    hit: &crate::documents::tree::TreeSectionHit,
    allowed_roots: &[std::path::PathBuf],
    workspace_root: Option<&Path>,
    terms: &[String],
) -> Option<DocSection> {
    let preview: String = hit.text.chars().take(200).collect();
    verify_store_candidate(
        StoreCandidate {
            source_path: &hit.source_path,
            heading_context: &hit.heading_path,
            byte_range: hit.byte_range,
            content_preview: &preview,
        },
        allowed_roots,
        workspace_root,
        terms,
    )
}

fn verify_store_candidate(
    candidate: StoreCandidate<'_>,
    allowed_roots: &[std::path::PathBuf],
    workspace_root: Option<&Path>,
    terms: &[String],
) -> Option<DocSection> {
    // Resolve the candidate without widening reads outside accepted roots.
    let raw = candidate.source_path;
    let candidates = if raw.is_absolute() {
        vec![raw.to_path_buf()]
    } else {
        workspace_root
            .into_iter()
            .chain(allowed_roots.iter().map(|root| {
                if root.is_file() {
                    root.parent().unwrap_or(root)
                } else {
                    root
                }
            }))
            .map(|root| root.join(raw))
            .collect()
    };
    let (canonical, containing) = candidates
        .into_iter()
        .filter_map(|candidate| candidate.canonicalize().ok())
        .find_map(|canonical| {
            allowed_roots
                .iter()
                .filter_map(|root| root.canonicalize().ok())
                .find(|root| canonical.starts_with(root))
                .map(|root| (canonical, root))
        })?;
    // Live bytes only; stale, moved, or unreadable files decline.
    let meta = std::fs::metadata(&canonical).ok()?;
    if !meta.is_file() || meta.len() > EXPLAIN_DOC_FILE_BYTES {
        return None;
    }
    let body = read_bounded_text(&canonical)?;
    // File label preserves external membership: workspace-relative when
    // inside the workspace root, otherwise relative to the containing
    // configured root (or absolute) so external collections never
    // masquerade as workspace files.
    let workspace_relative = workspace_root.and_then(|root| {
        let root_canon = root.canonicalize().ok()?;
        canonical
            .strip_prefix(&root_canon)
            .ok()
            .map(|rel| rel.to_string_lossy().replace('\\', "/"))
    });
    let file = workspace_relative.unwrap_or_else(|| {
        if canonical == containing {
            canonical
                .file_name()
                .map(|name| name.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|| canonical.to_string_lossy().replace('\\', "/"))
        } else {
            canonical
                .strip_prefix(&containing)
                .map(|rel| rel.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| canonical.to_string_lossy().replace('\\', "/"))
        }
    });
    if file.is_empty() {
        return None;
    }
    let mut live: Vec<DocSection> = sections(&file, &body);
    if live.is_empty() {
        return None;
    }
    // A stored chunk or tree node can span headings that its heading_context
    // does not name (or carry an exact section range). When the live file
    // still matches the stored preview bytes, locate the live heading lines
    // inside that range and pick the section that grounds the request best;
    // equal-best headings are ambiguous and decline.
    let (start, end) = candidate.byte_range;
    if start < end
        && end <= body.len()
        && let Some(slice) = body.get(start..end)
    {
        let preview = strip_preview_markup(candidate.content_preview);
        let trimmed = preview.trim();
        let trimmed = trimmed.strip_prefix("...").unwrap_or(trimmed);
        let trimmed = trimmed.strip_suffix("...").unwrap_or(trimmed);
        let preview = trimmed.trim();
        let fresh = !preview.is_empty()
            && collapse_whitespace(&strip_preview_markup(slice))
                .contains(&collapse_whitespace(preview));
        if fresh {
            let line_starts = line_start_offsets(&body);
            let mut contained: Vec<DocSection> = live
                .iter()
                .filter(|section| {
                    line_starts
                        .get(section.start_line.saturating_sub(1) as usize)
                        .is_some_and(|offset| *offset >= start && *offset < end)
                })
                .cloned()
                .collect();
            if !contained.is_empty() {
                for section in &mut contained {
                    score(section, terms);
                }
                contained.sort_by(|a, b| {
                    b.coverage
                        .cmp(&a.coverage)
                        .then_with(|| b.heading_focus.total_cmp(&a.heading_focus))
                        .then_with(|| a.start_line.cmp(&b.start_line))
                });
                if contained.len() > 1 {
                    let first = &contained[0];
                    let second = &contained[1];
                    if first.coverage == second.coverage
                        && (first.heading_focus - second.heading_focus).abs() < f32::EPSILON
                    {
                        return None;
                    }
                }
                let mut best = contained.remove(0);
                best.store_verified = false;
                return Some(best);
            }
        }
    }
    // Heading anchor: the stored hierarchy must name a live heading.
    let wanted = candidate.heading_context.last()?;
    if wanted.is_empty() {
        return None;
    }
    live.retain(|section| &section.heading == wanted);
    if live.is_empty() {
        return None;
    }
    // Full-path anchor: when the stored hierarchy names parents, only
    // live sections under that exact path (or a path ending in it) can
    // verify. A stored hit under the wrong parent declines instead of
    // matching a same-leaf heading elsewhere in the file.
    let context = candidate.heading_context;
    if context.len() > 1 {
        let path_matches = |section: &DocSection| {
            section.heading_path == context
                || (section.heading_path.len() > context.len()
                    && section.heading_path[section.heading_path.len() - context.len()..]
                        == *context)
        };
        live.retain(path_matches);
        if live.is_empty() {
            return None;
        }
    }
    // Overlapping arrivals from the same file collapse to the widest span
    // to avoid crossed prose; a repeated heading with distinct live spans
    // is ambiguous and declines rather than guessing which one matched.
    live.sort_by_key(|section| (section.start_line, std::cmp::Reverse(section.end_line)));
    let mut best = live.remove(0);
    for other in live {
        if other.start_line <= best.end_line {
            if other.end_line > best.end_line {
                best.end_line = other.end_line;
                best.total_lines = best.total_lines.max(other.total_lines);
            }
        } else {
            return None;
        }
    }
    best.store_verified = false;
    score(&mut best, terms);
    Some(best)
}

/// Verify hierarchical tree hits returned by a document store against live
/// bytes. One shared owner for the tree branch path used by both the
/// document-collection source and the bounded store fallback. Callers apply
/// their own direct-answer admission rule to the returned candidates.
/// Verified tree candidate set with branch orientation and match count.
#[derive(Debug, Clone, Default)]
pub struct TreeCandidateSet {
    /// Verified sections, best branch/section order, capped by the caller.
    pub sections: Vec<DocSection>,
    /// Branch orientation for branches that yielded a verified section.
    pub branches: Vec<DocBranchContext>,
    /// Distinct verified sections seen before the serving cap.
    pub total_verified: usize,
    /// Raw matched hits seen before live verification (stale/scope check).
    pub total_matched: usize,
    /// Matched hits that failed live verification or scope. Admission
    /// misses (verified but declined) never count here.
    pub total_unverified: usize,
}

fn collect_tree_candidates_inner(
    store: &crate::documents::DocumentStore,
    collections: &[(String, Vec<std::path::PathBuf>)],
    workspace_root: Option<&Path>,
    query: &str,
    terms: &[String],
    limit: usize,
    attach_branch: bool,
) -> TreeCandidateSet {
    let cap = limit.max(1);
    let mut out = TreeCandidateSet::default();
    let mut seen: HashSet<String> = HashSet::new();
    for (collection, paths) in collections {
        let Ok(result) = store.search_tree(&crate::documents::tree::TreeSearchQuery {
            text: query.to_string(),
            terms: terms.to_vec(),
            collection: Some(collection.clone()),
            document: None,
            limit: cap,
        }) else {
            continue;
        };
        for branch in result.branches {
            let matched_paths: Vec<String> = branch
                .matched
                .iter()
                .map(|hit| hit.heading_path.join(" > "))
                .collect();
            let mut branch_ctx: Option<DocBranchContext> = None;
            let mut added_from_branch = false;
            for hit in &branch.matched {
                out.total_matched += 1;
                let Some(mut section) =
                    from_tree_hit_with_workspace(hit, paths, workspace_root, terms)
                else {
                    out.total_unverified += 1;
                    continue;
                };
                if !seen.insert(section.identity_key()) {
                    continue;
                }
                out.total_verified += 1;
                if let Some(ctx) = branch_ctx.as_ref() {
                    section.branch = Some(ctx.clone());
                } else if attach_branch {
                    let ctx = DocBranchContext {
                        file: section.file.clone(),
                        title: branch.title.clone(),
                        outline: branch.outline.clone(),
                        matched: matched_paths.clone(),
                    };
                    section.branch = Some(ctx.clone());
                    branch_ctx = Some(ctx);
                }
                if out.sections.len() < cap {
                    out.sections.push(section);
                    added_from_branch = true;
                }
            }
            if added_from_branch && attach_branch {
                if let Some(ctx) = branch_ctx {
                    if !out
                        .branches
                        .iter()
                        .any(|existing| existing.file == ctx.file && existing.title == ctx.title)
                    {
                        out.branches.push(ctx);
                    }
                }
            }
        }
    }
    out
}

#[must_use]
pub fn collect_tree_candidates(
    store: &crate::documents::DocumentStore,
    collections: &[(String, Vec<std::path::PathBuf>)],
    workspace_root: Option<&Path>,
    query: &str,
    terms: &[String],
    limit: usize,
) -> Vec<DocSection> {
    collect_tree_candidates_inner(
        store,
        collections,
        workspace_root,
        query,
        terms,
        limit,
        false,
    )
    .sections
}

/// Like [`collect_tree_candidates`], also returning branch orientation and
/// attaching it to each verified section for opt-in tree-first retrieval.
#[must_use]
pub fn collect_tree_candidates_with_branches(
    store: &crate::documents::DocumentStore,
    collections: &[(String, Vec<std::path::PathBuf>)],
    workspace_root: Option<&Path>,
    query: &str,
    terms: &[String],
    limit: usize,
) -> TreeCandidateSet {
    collect_tree_candidates_inner(
        store,
        collections,
        workspace_root,
        query,
        terms,
        limit,
        true,
    )
}

/// Strip preview highlighting (CSI color codes and text markers) so a
/// stored preview can be checked as a literal substring of live bytes.
fn strip_preview_markup(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\u{1b}' {
            if chars.peek() == Some(&'[') {
                chars.next();
                for next in chars.by_ref() {
                    if next == 'm' {
                        break;
                    }
                }
            }
            continue;
        }
        if (ch == '>' || ch == '<') && chars.peek() == Some(&ch) {
            chars.next();
            continue;
        }
        out.push(ch);
    }
    out
}

/// Collapse whitespace runs so chunker paragraph joins compare with live
/// file spacing without treating a blank line as stale content.
fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Byte offset of each 1-based line start in `body`.
fn line_start_offsets(body: &str) -> Vec<usize> {
    let mut offsets = Vec::new();
    let mut offset = 0usize;
    for line in body.split_inclusive('\n') {
        offsets.push(offset);
        offset += line.len();
    }
    if offsets.is_empty() || body.ends_with('\n') {
        offsets.push(offset);
    }
    offsets
}

/// Doc files that can carry documentation sections. Configured
/// collection paths scope the walk; when none are supplied the workspace
/// root is walked through the shared ignore chain (legacy behavior).
fn doc_files(root: &Path, allowed: Option<&[PathBuf]>, extensions: &[String]) -> Vec<PathBuf> {
    let Some(paths) = allowed else {
        return walk_files(root, extensions)
            .into_iter()
            .take(EXPLAIN_DOC_FILES + 1)
            .collect();
    };
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut files: Vec<PathBuf> = Vec::new();
    let has_doc_ext = |path: &Path| -> bool {
        path.extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| extensions.iter().any(|allowed| allowed == ext))
    };
    for path in paths {
        let Ok(meta) = std::fs::metadata(path) else {
            continue;
        };
        if meta.is_file() {
            if has_doc_ext(path) {
                let canonical = path.canonicalize().unwrap_or_else(|_| path.clone());
                if seen.insert(canonical.clone()) {
                    files.push(canonical);
                }
            }
        } else if meta.is_dir() {
            for file in walk_files(path, extensions) {
                let canonical = file.canonicalize().unwrap_or(file);
                if seen.insert(canonical.clone()) {
                    files.push(canonical);
                }
            }
        }
    }
    files.sort();
    files.truncate(EXPLAIN_DOC_FILES + 1);
    files
}

/// Grep scoped documentation for the sections that answer `query`.
///
/// Required atoms come from the shared vocabulary; aliases expand matching
/// only. `allowed` limits reads to configured collection paths (files or
/// directories), while `None` keeps the workspace-root fallback for
/// unconfigured checkouts. Returns at most `limit` sections, best first.
#[must_use]
pub fn grep_scoped(
    root: &Path,
    allowed: Option<&[PathBuf]>,
    query: &str,
    limit: usize,
) -> Vec<DocSection> {
    grep_scoped_with_gaps(root, allowed, query, limit).0
}

/// Gated live documentation grep: disabled reproduces [`grep_scoped`]
/// exactly; enabled adds structural admission and bounded sibling expansion.
#[must_use]
pub fn grep_scoped_with_gate(
    root: &Path,
    allowed: Option<&[PathBuf]>,
    query: &str,
    limit: usize,
    expansion_enabled: bool,
) -> Vec<DocSection> {
    grep_scoped_with_gaps_and_gate(root, allowed, query, limit, expansion_enabled).0
}

pub(crate) fn grep_scoped_with_gaps(
    root: &Path,
    allowed: Option<&[PathBuf]>,
    query: &str,
    limit: usize,
) -> (Vec<DocSection>, Vec<crate::query::Gap>) {
    grep_scoped_with_gaps_and_gate(root, allowed, query, limit, false)
}

/// Live documentation grep with the optional gated structural admission and
/// bounded sibling expansion. Legacy callers pass `false` and get the exact
/// pre-gate path and bytes.
pub(crate) fn grep_scoped_with_gaps_and_gate(
    root: &Path,
    allowed: Option<&[PathBuf]>,
    query: &str,
    limit: usize,
    expand_sections: bool,
) -> (Vec<DocSection>, Vec<crate::query::Gap>) {
    let terms = required_terms(query);
    if terms.is_empty() || limit == 0 {
        return (Vec::new(), Vec::new());
    }
    let extensions: Vec<String> = DOC_EXTENSIONS
        .iter()
        .map(|ext| (*ext).to_string())
        .collect();
    let canonical_root = root.canonicalize().ok();
    let mut pool: Vec<DocSection> = Vec::new();
    let files = doc_files(root, allowed, &extensions);
    let mut gaps = Vec::new();
    if files.len() > EXPLAIN_DOC_FILES {
        gaps.push(crate::query::Gap {
            kind: "docs-file-cap".into(),
            detail: format!("scanned at most {EXPLAIN_DOC_FILES} documentation files"),
        });
    }
    let mut oversized = 0;
    let mut unreadable = 0;
    for path in files.into_iter().take(EXPLAIN_DOC_FILES) {
        let Ok(meta) = std::fs::metadata(&path) else {
            unreadable += 1;
            continue;
        };
        if meta.len() > EXPLAIN_DOC_FILE_BYTES {
            oversized += 1;
            continue;
        }
        let Some(body) = read_bounded_text(&path) else {
            unreadable += 1;
            continue;
        };
        let relative: &Path = path
            .strip_prefix(root)
            .ok()
            .or_else(|| {
                canonical_root
                    .as_deref()
                    .and_then(|base| path.strip_prefix(base).ok())
            })
            .unwrap_or(path.as_path());
        let file = relative.to_string_lossy().replace('\\', "/");
        let lines: Vec<_> = body.lines().collect();
        let mut file_sections = sections(&file, &body);
        for section in &mut file_sections {
            score(section, &terms);
            // A category heading may not name the query, but its relevant
            // paragraphs can still lie beyond the initial excerpt window.
            // Refocus before the existing admission check; this changes
            // recall only, not the stricter direct-answer qualification.
            if !qualifies(section, &terms) {
                let mut focused = section.clone();
                focus_section(&mut focused, &lines, &terms);
                score(&mut focused, &terms);
                if focused.coverage > section.coverage {
                    *section = focused;
                }
            }
        }
        if !expand_sections {
            for section in file_sections {
                if frame_admitted(&section, query, &terms) {
                    pool.push(section);
                }
            }
        } else {
            let mut selected = vec![false; file_sections.len()];
            let mut admitted = Vec::new();
            for (index, section) in file_sections.iter().enumerate() {
                if admits_with_expansion(section, query, &terms, true) {
                    selected[index] = true;
                    admitted.push(index);
                }
            }
            for index in admitted {
                let seed = &file_sections[index];
                for sibling in sibling_sections_under_parent(
                    seed,
                    &file_sections,
                    &terms,
                    EXPLAIN_DOC_SIBLING_LIMIT,
                ) {
                    if let Some(position) = file_sections
                        .iter()
                        .position(|section| section.identity_key() == sibling.identity_key())
                    {
                        selected[position] = true;
                    }
                }
            }
            for (index, section) in file_sections.into_iter().enumerate() {
                if selected[index] {
                    pool.push(section);
                }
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
    if oversized > 0 || unreadable > 0 {
        gaps.push(crate::query::Gap { kind: "docs-source-limited".into(), detail: format!("{oversized} documentation file(s) exceed {EXPLAIN_DOC_FILE_BYTES} bytes; {unreadable} could not be read") });
    }
    if pool.len() > limit {
        gaps.push(crate::query::Gap {
            kind: "docs-capped".into(),
            detail: format!(
                "{} of {} matching document sections retained",
                limit,
                pool.len()
            ),
        });
    }
    pool.truncate(limit);
    (pool, gaps)
}

/// Grep the workspace documentation for the sections that answer `query`.
///
/// Terms come from the one shared rule, so coverage and heading focus never
/// disagree about vocabulary. Returns at most `limit` sections, best first.
#[must_use]
pub fn grep(root: &Path, query: &str, limit: usize) -> Vec<DocSection> {
    grep_scoped(root, None, query, limit)
}

/// Share of a heading's significant words that must be query terms.
const HEADING_FOCUS_FLOOR: f32 = 0.5;

/// Lower edge of the thin-body rescue band: the `Install (macOS, Linux,
/// WSL)` heading scores 0.4 against its question, just under the bar.
const DENSE_FOCUS_RESCUE_FLOOR: f32 = 0.4;
