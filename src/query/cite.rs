use crate::Symbol;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Freshness {
    Fresh,
    Stale,
    Unverified,
}

impl Freshness {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fresh => "fresh",
            Self::Stale => "stale",
            Self::Unverified => "unverified",
        }
    }
}

impl std::fmt::Display for Freshness {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Citation {
    pub file: String,
    pub symbol: String,
    pub symbol_id: u32,
    pub kind: String,
    pub freshness: Freshness,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gap {
    pub kind: String,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollisionEntry {
    pub file: String,
    pub symbol: String,
    pub symbol_id: u32,
    pub kind: String,
}

pub const GAP_NO_DEFINITION: &str = "no-definition";
pub const GAP_NO_MANIFEST: &str = "no-manifest";
pub const GAP_NO_README: &str = "no-readme";
pub const GAP_TRUNCATED: &str = "budget-truncated";
pub const GAP_DROPPED_NEVER_SERVED: &str = "dropped-never-served";
pub const GAP_AMBIGUITY: &str = "ambiguity";
pub const GAP_NO_DOCSTRING: &str = "no-docstring";
pub const GAP_STALE_EXCERPT: &str = "stale-excerpt";

/// Line-comment markers stripped before comparison. Closed set, longest
/// first. `#` and `*` are excluded: stored doc headers (`# Errors`) and
/// code (`*ptr`) may legitimately start with them.
const LINE_COMMENT_MARKERS: &[&str] = &["///", "//!", "//", "--", ";"];

/// Strip one line's leading comment markers; stored excerpts arrive
/// unmarked while live bytes keep theirs, so both sides normalize equally.
fn strip_line_marker(line: &str) -> &str {
    let mut rest = line.trim_start();
    loop {
        let mut hit = false;
        for marker in LINE_COMMENT_MARKERS {
            if let Some(suffix) = rest.strip_prefix(marker) {
                rest = suffix;
                hit = true;
                break;
            }
        }
        if !hit {
            return rest;
        }
    }
}

fn normalized(raw: &str) -> String {
    raw.lines()
        .map(strip_line_marker)
        .collect::<Vec<_>>()
        .join("\n")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[must_use]
pub fn verify_excerpt(live: Option<&str>, excerpt: Option<&str>) -> Freshness {
    verify_excerpt_anchored(live, excerpt, None)
}

/// Verify an excerpt against the declaration window when a 1-indexed
/// definition line is known, else against the whole file. A whole-file
/// hit can confirm a comment or a same-named declaration instead of the
/// cited row, so anchored callers check the window around the known
/// definition; without an anchor the result stays whole-file for legacy
/// callers, and missing bytes stay unverified.
#[must_use]
pub fn verify_excerpt_anchored(
    live: Option<&str>,
    excerpt: Option<&str>,
    anchor_line: Option<u32>,
) -> Freshness {
    let Some(text) = excerpt.map(normalized) else {
        return Freshness::Unverified;
    };
    if text.is_empty() {
        return Freshness::Unverified;
    }
    // Missing bytes cannot confirm; changed source wins over the index.
    let Some(body) = live else {
        return Freshness::Unverified;
    };
    let Some(line) = anchor_line else {
        let normalized_body = normalized(body);
        return if normalized_body.contains(&text) {
            Freshness::Fresh
        } else {
            Freshness::Stale
        };
    };
    // Window around the known declaration (generous: signatures, attrs,
    // and doc heads span lines). The anchor is 1-indexed; clamp to file.
    let lines: Vec<&str> = body.lines().collect();
    if lines.is_empty() {
        return Freshness::Unverified;
    }
    let center = (line.max(1) - 1) as usize;
    let half: usize = 40;
    let start = center.saturating_sub(half);
    let end = (center + half + 1).min(lines.len());
    if start >= end {
        return Freshness::Unverified;
    }
    let window = normalized(&lines[start..end].join("\n"));
    if window.contains(&text) {
        Freshness::Fresh
    } else {
        // The text may survive elsewhere in the file (moved declaration,
        // duplicated name) while the cited row itself changed: that is
        // stale for this citation, never fresh via another row.
        Freshness::Stale
    }
}

#[must_use]
pub fn rollup(items: &[Freshness]) -> Freshness {
    // Stale evidence outranks unknown, unknown outranks confirmed.
    if items.contains(&Freshness::Stale) {
        return Freshness::Stale;
    }
    if items.contains(&Freshness::Unverified) {
        return Freshness::Unverified;
    }
    Freshness::Fresh
}

#[must_use]
pub fn cite_symbol(symbol: &Symbol, live: Option<&str>) -> (Citation, Vec<Gap>, Freshness) {
    cite_row_anchored(
        &symbol.file_path,
        &symbol.name,
        symbol.id.value(),
        &format!("{:?}", symbol.kind),
        symbol.signature.as_deref(),
        symbol.doc_comment.as_deref(),
        live,
        Some(symbol.range.start_line + 1),
    )
}

#[must_use]
pub fn cite_row(
    file: &str,
    name: &str,
    symbol_id: u32,
    kind: &str,
    signature: Option<&str>,
    doc: Option<&str>,
    live: Option<&str>,
) -> (Citation, Vec<Gap>, Freshness) {
    cite_row_anchored(file, name, symbol_id, kind, signature, doc, live, None)
}

/// Anchor-aware citation: when the 1-indexed definition line is known,
/// freshness is established at that declaration window; otherwise the
/// whole-file check applies. Missing bytes or a missing anchor for an
/// anchored call still yields explicit gaps, never a silent fallback.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn cite_row_anchored(
    file: &str,
    name: &str,
    symbol_id: u32,
    kind: &str,
    signature: Option<&str>,
    doc: Option<&str>,
    live: Option<&str>,
    anchor_line: Option<u32>,
) -> (Citation, Vec<Gap>, Freshness) {
    let mut parts = Vec::with_capacity(2);
    // Missing excerpts carry their own gap; only present text affects freshness.
    if signature.is_some_and(|s| !s.trim().is_empty()) {
        parts.push(verify_excerpt_anchored(live, signature, anchor_line));
    }
    if doc.is_some_and(|d| !d.trim().is_empty()) {
        parts.push(verify_excerpt_anchored(live, doc, anchor_line));
    }
    let freshness = if parts.is_empty() {
        Freshness::Unverified
    } else {
        rollup(&parts)
    };
    let citation = Citation {
        file: file.to_string(),
        symbol: name.to_string(),
        symbol_id,
        kind: kind.to_string(),
        freshness,
    };
    let mut gaps = Vec::new();
    // Absent bytes mean no verifiable definition, not a silent miss.
    if live.is_none() {
        gaps.push(Gap {
            kind: GAP_NO_DEFINITION.to_string(),
            detail: format!("live bytes unavailable for {}", citation.file),
        });
    }
    if doc.is_none_or(|d| d.trim().is_empty()) {
        gaps.push(Gap {
            kind: GAP_NO_DOCSTRING.to_string(),
            detail: format!("symbol '{}' has no docstring", citation.symbol),
        });
    }
    if freshness == Freshness::Stale {
        gaps.push(Gap {
            kind: GAP_STALE_EXCERPT.to_string(),
            detail: format!("excerpt differs from live bytes for {}", citation.file),
        });
    }
    (citation, gaps, freshness)
}

#[must_use]
pub fn live_bytes_for(root: Option<&Path>, file_path: &str) -> Option<String> {
    // Index paths are workspace-relative. No cwd fallback: reading a
    // verbatim path against the process directory can confirm bytes from
    // an unrelated file, so a missing workspace read is unverified.
    let dir = root?;
    std::fs::read_to_string(dir.join(file_path)).ok()
}

#[must_use]
pub fn cite_live(
    root: Option<&Path>,
    file: &str,
    name: &str,
    symbol_id: u32,
    kind: &str,
    signature: Option<&str>,
    doc: Option<&str>,
) -> (Citation, Vec<Gap>, Freshness) {
    // One lookup per row; callers cache per file when rendering lists.
    let live = live_bytes_for(root, file);
    cite_row(file, name, symbol_id, kind, signature, doc, live.as_deref())
}

/// Anchor-aware live citation: establishes identity at the known
/// 1-indexed definition line when supplied. Without a trustworthy
/// anchor the row is unverified, never confirmed via whole-file text.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn cite_live_anchored(
    root: Option<&Path>,
    file: &str,
    name: &str,
    symbol_id: u32,
    kind: &str,
    signature: Option<&str>,
    doc: Option<&str>,
    anchor_line: Option<u32>,
) -> (Citation, Vec<Gap>, Freshness) {
    let live = live_bytes_for(root, file);
    // No bytes: no verifiable definition, even with an anchor.
    if live.is_none() {
        let (citation, gaps, _) = cite_row_anchored(
            file,
            name,
            symbol_id,
            kind,
            signature,
            doc,
            None,
            anchor_line,
        );
        return (citation, gaps, Freshness::Unverified);
    }
    // Anchor required for a confirmed identity: present bytes plus a
    // missing line still cannot tie the excerpt to this definition.
    if anchor_line.is_none()
        && (signature.is_some_and(|s| !s.trim().is_empty())
            || doc.is_some_and(|d| !d.trim().is_empty()))
    {
        let (citation, mut gaps, _) = cite_row_anchored(
            file,
            name,
            symbol_id,
            kind,
            signature,
            doc,
            live.as_deref(),
            None,
        );
        // Mark the missing anchor explicitly: whole-file text alone is
        // not an identity proof.
        gaps.push(Gap {
            kind: GAP_NO_DEFINITION.to_string(),
            detail: format!(
                "no anchor line for {}; identity unverified",
                citation_label(file, name)
            ),
        });
        return (citation, gaps, Freshness::Unverified);
    }
    cite_row_anchored(
        file,
        name,
        symbol_id,
        kind,
        signature,
        doc,
        live.as_deref(),
        anchor_line,
    )
}

#[must_use]
pub fn collision_entries(candidates: &[Symbol]) -> Vec<CollisionEntry> {
    // Sorted ids keep collision output deterministic across renders.
    let mut out: Vec<CollisionEntry> = candidates
        .iter()
        .map(|s| CollisionEntry {
            file: s.file_path.to_string(),
            symbol: s.name.to_string(),
            symbol_id: s.id.value(),
            kind: format!("{:?}", s.kind),
        })
        .collect();
    out.sort_by_key(|e| e.symbol_id);
    out
}

#[must_use]
pub fn ambiguity_gap(name: &str, candidates: &[Symbol]) -> Gap {
    // Keep the complete count, but bound the prose representation. Explain
    // carries the full resolved identities in its structured omission ledger;
    // other callers still get an explicit display remainder rather than a
    // silently truncated identifier list.
    const DISPLAY_ID_CAP: usize = 8;
    let mut ids: Vec<u32> = candidates.iter().map(|s| s.id.value()).collect();
    ids.sort_unstable();
    let total = ids.len();
    let listed = ids
        .iter()
        .take(DISPLAY_ID_CAP)
        .map(|id| format!("symbol_id:{id}"))
        .collect::<Vec<_>>()
        .join(", ");
    let remainder = total.saturating_sub(DISPLAY_ID_CAP);
    let remainder = if remainder > 0 {
        format!(
            "; {remainder} additional identit{} omitted from this display",
            if remainder == 1 { "y" } else { "ies" }
        )
    } else {
        String::new()
    };
    Gap {
        kind: GAP_AMBIGUITY.to_string(),
        detail: format!("'{name}' matches {total} symbol(s): {listed}{remainder}"),
    }
}

#[must_use]
pub fn dropped_gap(dropped: usize) -> Option<Gap> {
    if dropped == 0 {
        return None;
    }
    Some(Gap {
        kind: GAP_DROPPED_NEVER_SERVED.to_string(),
        detail: format!("{dropped} row(s) withheld by doctrine"),
    })
}

/// Canonical display citation: `file :: label`, never a line number.
#[must_use]
pub fn citation_label(file: &str, label: &str) -> String {
    format!("{file} :: {label}")
}

/// Canonical display citation for a structured [`Citation`].
#[must_use]
pub fn citation_key(citation: &Citation) -> String {
    citation_label(&citation.file, &citation.symbol)
}

/// Canonical display citation for a resolved symbol.
#[must_use]
pub fn symbol_citation(symbol: &Symbol) -> String {
    citation_label(&symbol.file_path, &symbol.name)
}

#[must_use]
pub fn citation_line(citation: &Citation) -> String {
    format!(
        "Citation: {} {} [freshness: {}]",
        citation.file, citation.symbol, citation.freshness
    )
}

#[must_use]
pub fn gap_line(gap: &Gap) -> String {
    format!("Gap ({}): {}", gap.kind, gap.detail)
}
