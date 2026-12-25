//! Hierarchical markdown document tree and layered search vocabulary.
//!
//! One deterministic parser owns heading detection, fence tracking, the
//! document preamble, and heading paths. `explain` uses it for live section
//! extraction and `DocumentStore` indexes the same nodes as section/preamble
//! documents, so live grep and indexed search agree on citations and
//! outline paths.
//!
//! Search results are layered as branches: collection -> file branch ->
//! matched sections plus the branch outline. The decision/chat adapter can
//! therefore inspect where a hit sits in the document hierarchy without
//! flattening unrelated headings into the same pool.

use std::path::{Path, PathBuf};

/// One citable node in a markdown document (preamble or heading section).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct MarkdownSection {
    /// Section title (heading text; derived title/file stem for preamble).
    pub heading: String,
    /// Heading level 1-6, or 0 for the document preamble.
    pub level: u8,
    /// Full heading path from document root through this section.
    pub heading_path: Vec<String>,
    /// 1-based first line (the heading line, or first preamble content line).
    pub start_line: u32,
    /// 1-based last non-blank content line.
    pub end_line: u32,
    /// Byte range in the live document covering the kept lines.
    pub byte_range: (usize, usize),
    /// Raw heading-plus-body text (or preamble body), exact live bytes.
    pub text: String,
    /// True for the pre-heading document preamble.
    pub preamble: bool,
}

/// Parsed document: optional preamble followed by heading sections in order.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MarkdownDoc {
    /// Document title derived from an HTML `<h1>` or first markdown heading.
    pub title: Option<String>,
    /// Preamble and heading sections in document order.
    pub sections: Vec<MarkdownSection>,
}

impl MarkdownDoc {
    /// Section outline paths (`A > B > C`) in document order.
    #[must_use]
    pub fn outline(&self) -> Vec<String> {
        self.sections
            .iter()
            .map(|section| section.heading_path.join(" > "))
            .collect()
    }
}

/// Query over indexed document-tree section nodes.
#[derive(Debug, Clone, Default)]
pub struct TreeSearchQuery {
    /// Natural-language query text.
    pub text: String,
    /// Optional pre-extracted content terms (lowercased).
    pub terms: Vec<String>,
    /// Restrict to one collection.
    pub collection: Option<String>,
    /// Restrict to one source document.
    pub document: Option<PathBuf>,
    /// Maximum branch count.
    pub limit: usize,
}

/// One matched section node inside a document branch.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct TreeSectionHit {
    /// Collection name.
    pub collection: String,
    /// Source file path as stored relative to the collection root.
    pub source_path: PathBuf,
    /// Section heading (last path element).
    pub heading: String,
    /// Full heading path from document root.
    pub heading_path: Vec<String>,
    /// Byte range in the source file.
    pub byte_range: (usize, usize),
    /// Stored section text.
    pub text: String,
    /// Relevance score from the layered query.
    pub score: f32,
    /// True for a preamble node.
    pub preamble: bool,
}

/// One file branch with its best matching sections and full outline.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct DocBranch {
    /// Collection name.
    pub collection: String,
    /// Source document path.
    pub source_path: PathBuf,
    /// Document title (preamble heading, first heading, or file stem).
    pub title: Option<String>,
    /// Best branch score (maximum matched-section score).
    pub score: f32,
    /// Matched sections in this branch, best first.
    pub matched: Vec<TreeSectionHit>,
    /// Full outline paths in document order for branch orientation.
    pub outline: Vec<String>,
}

/// Result of a layered tree query: best file branches, best first.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize)]
pub struct TreeSearchResult {
    /// Ranked document branches.
    pub branches: Vec<DocBranch>,
}

/// Bounded branch orientation carried beside a verified section.
///
/// Additive optional payload: omitted from JSON when a section did not come
/// from an indexed branch, so default live-document surfaces stay unchanged.
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct DocBranchContext {
    /// Citation file label (workspace-relative or collection-relative).
    pub file: String,
    /// Document title (preamble heading, first heading, or file stem).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Full heading outline paths in document order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outline: Vec<String>,
    /// Matched heading paths, best first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub matched: Vec<String>,
}

/// True when one line opens a markdown heading; returns its text and level.
pub fn heading_of(line: &str) -> Option<(u8, &str)> {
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
    if text.is_empty() {
        None
    } else {
        Some((hashes as u8, text))
    }
}

struct Line<'a> {
    start: usize,
    end: usize,
    text: &'a str,
}

fn split_lines(body: &str) -> Vec<Line<'_>> {
    let mut lines = Vec::new();
    let mut start = 0usize;
    for piece in body.split_inclusive('\n') {
        let end_with_newline = start + piece.len();
        let end = if piece.ends_with('\n') {
            end_with_newline - 1
        } else {
            end_with_newline
        };
        let text = &body[start..end];
        let text = text.strip_suffix('\r').unwrap_or(text);
        lines.push(Line { start, end, text });
        start = end_with_newline;
    }
    lines
}

fn last_non_blank(lines: &[Line<'_>], start: usize, end: usize) -> Option<usize> {
    (start..end)
        .rev()
        .find(|index| !lines[*index].text.trim().is_empty())
}

fn first_non_blank(lines: &[Line<'_>], start: usize, end: usize) -> Option<usize> {
    (start..end).find(|index| !lines[*index].text.trim().is_empty())
}

/// Extract the inner text of the first HTML `<h1>` in the preamble, if any.
fn html_h1(body: &str) -> Option<String> {
    // ASCII-lowercase bytes so offsets stay byte-identical to `body` even
    // when the preamble contains multi-byte Unicode text.
    let lower: Vec<u8> = body.bytes().map(|byte| byte.to_ascii_lowercase()).collect();
    let find = |needle: &[u8], from: usize| -> Option<usize> {
        lower
            .get(from..)?
            .windows(needle.len())
            .position(|window| window == needle)
            .map(|offset| from + offset)
    };
    let open = find(b"<h1", 0)?;
    let inner_start = find(b">", open)? + 1;
    let close = find(b"</h1>", inner_start)?;
    let raw = body.get(inner_start..close)?;
    let mut text = String::new();
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => text.push(ch),
            _ => {}
        }
    }
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    (!text.is_empty()).then_some(text)
}

fn file_stem(file: &str) -> Option<String> {
    Path::new(file)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .map(str::to_string)
        .filter(|stem| !stem.is_empty())
}

/// Line-level fence delimiter marker (` ``` ` or `~~~`) when a line opens or
/// closes a fenced code block.
#[must_use]
pub fn fence_marker_for_line(line: &str) -> Option<&'static str> {
    let trimmed = line.trim_start();
    if trimmed.starts_with("```") {
        Some("```")
    } else if trimmed.starts_with("~~~") {
        Some("~~~")
    } else {
        None
    }
}

/// Marker of the still-open fenced block in `text`, if any. Line-level scan
/// shared by the markdown parser and card budget closure.
#[must_use]
pub fn open_fence_marker(text: &str) -> Option<&'static str> {
    let mut open: Option<&'static str> = None;
    for line in text.lines() {
        if let Some(marker) = fence_marker_for_line(line) {
            open = match open {
                Some(_) => None,
                None => Some(marker),
            };
        }
    }
    open
}

/// Close a still-open fenced code block, optionally trimming trailing text
/// to keep the result within `cap` characters. Returns `text` unchanged
/// when all fences are balanced.
#[must_use]
pub fn close_open_fences(text: &str, cap: Option<usize>) -> String {
    let mut out = text.to_string();
    loop {
        let Some(marker) = open_fence_marker(&out) else {
            return out;
        };
        let suffix = if out.is_empty() || out.ends_with('\n') {
            marker.to_string()
        } else {
            format!("\n{marker}")
        };
        if let Some(cap) = cap {
            let total = out.chars().count() + suffix.chars().count();
            if total > cap && !out.is_empty() {
                out.pop();
                continue;
            }
        }
        out.push_str(&suffix);
        return out;
    }
}

/// Parse a markdown/text document into preamble plus heading sections.
///
/// Headings inside fenced code blocks are ignored. Preamble prose before
/// the first heading is preserved as a level-0 section; its heading is the
/// HTML/markdown title when present, otherwise the file stem. A heading
/// with no body lines is not emitted (it carries no citable content).
#[must_use]
pub fn parse_markdown(file: &str, body: &str) -> MarkdownDoc {
    let lines = split_lines(body);
    if lines.is_empty() {
        return MarkdownDoc::default();
    }
    struct HeadingEvent<'a> {
        index: usize,
        level: u8,
        text: &'a str,
    }
    let mut events = Vec::new();
    let mut fence = false;
    for (index, line) in lines.iter().enumerate() {
        if fence_marker_for_line(line.text).is_some() {
            fence = !fence;
            continue;
        }
        if !fence && let Some((level, text)) = heading_of(line.text) {
            events.push(HeadingEvent { index, level, text });
        }
    }
    let first_heading = events.first().map_or(lines.len(), |event| event.index);
    let mut out = MarkdownDoc::default();
    // Title preference: HTML h1 inside preamble, else first H1, else file stem.
    let preamble_text: String = lines[..first_heading]
        .iter()
        .map(|line| line.text)
        .collect::<Vec<_>>()
        .join("\n");
    out.title = html_h1(&preamble_text).or_else(|| {
        events
            .iter()
            .find(|event| event.level == 1)
            .map(|event| event.text.to_string())
    });
    if let Some(first) = first_non_blank(&lines, 0, first_heading)
        && let Some(last) = last_non_blank(&lines, first, first_heading)
    {
        let heading = out
            .title
            .clone()
            .or_else(|| file_stem(file))
            .unwrap_or_else(|| "preamble".to_string());
        let start = lines[first].start;
        let end = lines[last].end;
        out.sections.push(MarkdownSection {
            heading_path: vec![heading.clone()],
            heading,
            level: 0,
            start_line: first as u32 + 1,
            end_line: last as u32 + 1,
            byte_range: (start, end),
            text: body[start..end].to_string(),
            preamble: true,
        });
    }
    let mut stack: Vec<(u8, String)> = Vec::new();
    for (event_index, event) in events.iter().enumerate() {
        let end_index = events
            .get(event_index + 1)
            .map_or(lines.len(), |next| next.index);
        while stack.last().is_some_and(|(level, _)| *level >= event.level) {
            stack.pop();
        }
        stack.push((event.level, event.text.to_string()));
        let heading_path: Vec<String> = stack.iter().map(|(_, text)| text.clone()).collect();
        let body_start = event.index + 1;
        let Some(last) = last_non_blank(&lines, body_start, end_index) else {
            continue;
        };
        debug_assert!(last >= event.index);
        let start = lines[event.index].start;
        let end = lines[last].end;
        out.sections.push(MarkdownSection {
            heading: event.text.to_string(),
            level: event.level,
            heading_path,
            start_line: event.index as u32 + 1,
            end_line: last as u32 + 1,
            byte_range: (start, end),
            text: body[start..end].to_string(),
            preamble: false,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_preamble_and_heading_paths() {
        let body = "<h1>Codanna</h1>\n\nWritten in Rust. 15 languages.\n\n# Guide\n\nIntro.\n\n## Install\n\nRun it.\n\n## Usage\n\nUse it.\n";
        let doc = parse_markdown("README.md", body);
        assert_eq!(doc.title.as_deref(), Some("Codanna"));
        assert_eq!(doc.sections.len(), 4);
        let preamble = &doc.sections[0];
        assert!(preamble.preamble);
        assert_eq!(preamble.heading, "Codanna");
        assert_eq!(preamble.start_line, 1);
        assert!(preamble.text.contains("Written in Rust. 15 languages."));
        let install = doc
            .sections
            .iter()
            .find(|section| section.heading == "Install")
            .expect("install section");
        assert_eq!(install.heading_path, vec!["Guide", "Install"]);
        assert_eq!(install.level, 2);
        assert_eq!(
            &body[install.byte_range.0..install.byte_range.1],
            install.text
        );
        assert_eq!(
            doc.outline(),
            vec![
                "Codanna".to_string(),
                "Guide".to_string(),
                "Guide > Install".to_string(),
                "Guide > Usage".to_string(),
            ]
        );
    }

    #[test]
    fn fenced_heading_comments_do_not_open_sections() {
        let body = "# Notes\n\n```\n# not a heading\n```\n\n## Real\n\nBody.\n";
        let doc = parse_markdown("NOTES.md", body);
        let headings: Vec<_> = doc
            .sections
            .iter()
            .map(|section| section.heading.as_str())
            .collect();
        assert_eq!(headings, vec!["Notes", "Real"]);
    }

    #[test]
    fn plain_text_document_is_one_preamble_section() {
        let doc = parse_markdown("notes.txt", "Line one.\nLine two.\n");
        assert_eq!(doc.sections.len(), 1);
        assert!(doc.sections[0].preamble);
        assert_eq!(doc.sections[0].heading, "notes");
        assert_eq!(doc.sections[0].text, "Line one.\nLine two.");
    }
}
