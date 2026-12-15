//! Answer synthesis: local-chat prose over cited evidence, digest fallback.
//!
//! The only serving caller of the chat transport besides the probe.
//! Evidence-only contract: uncited or failed replies degrade to the
//! deterministic digest with a named gap, never to silence.

use crate::config::Settings;
use crate::decision::{ChatClient, ChatFault};
use crate::query::{Gap, debug_emit};

use super::docs::DocSection;
use super::evidence::{EXPLAIN_ITEM_CHARS, EvidenceItem};

/// Redacted + capped prompt text for --debug triage. Stderr only, never
/// persisted; audit records stay metadata-only. Single redaction hook.
fn debug_prompt(text: &str, cap: usize) -> String {
    let hook = fluent_llm::decision::anonymize_hook();
    crate::decision::truncate_excerpt(&hook(text), cap)
}

/// Evidence block cap for one prompt; overflow is labelled, never cut silent.
pub const EXPLAIN_EVIDENCE_BUDGET_CHARS: usize = 2_500;
/// Documentation block cap for one prompt; its own budget so a doc-heavy
/// answer never crowds out the code rows.
pub const EXPLAIN_DOC_BUDGET_CHARS: usize = 1_200;
/// Lines of a row's own source shown to the model.
pub const EXPLAIN_PROMPT_SNIPPET_LINES: usize = 14;
/// Char cap for that source head.
pub const EXPLAIN_PROMPT_SNIPPET_CHARS: usize = 800;

/// Audit metadata for one model turn; prompts never enter this record.
#[derive(Debug, Clone)]
pub struct ModelAudit {
    /// Model sent to the endpoint.
    pub model: String,
    /// Endpoint host.
    pub host: String,
    /// Fingerprint of the model string.
    pub fingerprint: String,
    /// Redacted, capped chars sent.
    pub sent_chars: usize,
    /// The anonymize hook always applies.
    pub redacted: bool,
}

/// One synthesized answer plus how it was reached.
#[derive(Debug, Clone)]
pub struct Synthesis {
    /// Markdown answer body.
    pub body: String,
    /// Present only when the model composed the body.
    pub model: Option<ModelAudit>,
    /// Degradation note when the digest served instead.
    pub gap: Option<Gap>,
}

/// Compact one item for the prompt; headers carry the citation identity.
/// Judge label and rung travel so prose focuses on relevant rows for the
/// intent instead of treating every row as equal; numeric confidence is
/// self-doubt display only and never enters the prompt. A row that carries
/// its own source shows the head of it, so prose describes the code that
/// is there rather than the signature the index remembered.
fn item_prompt_text(item: &EvidenceItem) -> String {
    let mut out = format!(
        "[{} :: {}] ({}, {})",
        item.file,
        item.symbol,
        item.kind,
        item.freshness.as_str()
    );
    if let Some(mark) = &item.judge {
        out.push_str(&format!("\njudge: {} ({})", mark.label, mark.rung));
    }
    if !item.signature.is_empty() {
        out.push('\n');
        out.push_str(&item.signature);
    }
    if !item.doc.is_empty() {
        let head: Vec<&str> = item.doc.lines().take(3).collect();
        out.push('\n');
        out.push_str(&head.join("\n"));
    }
    if let Some(snippet) = &item.snippet {
        let head: Vec<&str> = snippet
            .text
            .lines()
            .take(EXPLAIN_PROMPT_SNIPPET_LINES)
            .collect();
        out.push_str("\nsource:\n");
        out.push_str(&crate::decision::truncate_excerpt(
            &head.join("\n"),
            EXPLAIN_PROMPT_SNIPPET_CHARS,
        ));
    }
    // Edge direction is named, not implied: a flat name list is what makes
    // a model report callees as callers.
    if !item.callers.is_empty() {
        out.push_str(&format!(
            "\ncalled by (these symbols call this one): {}",
            item.callers.join(", ")
        ));
    }
    if !item.callees.is_empty() {
        out.push_str(&format!(
            "\ncalls (this symbol calls these): {}",
            item.callees.join(", ")
        ));
    }
    if !item.usage.is_empty() {
        for site in &item.usage {
            out.push_str(&format!(
                "\ncall site: {} :: {} line {}: {}",
                site.file, site.symbol, site.line, site.text
            ));
        }
    }
    out
}

/// Question display cap for one prompt; the model sees the capped
/// question, the full question stays in provenance. Oversized questions
/// are labelled, never silently cut mid-character (char-safe).
pub const EXPLAIN_QUESTION_CHARS: usize = 500;

/// Fit items into the prompt budget; dropped rows count as a gap upstream.
///
/// Stable ordered admission over redacted whole records in caller order
/// (the shared ordered-fit walk, char-unit costs with separators). The
/// redaction hook runs before the final cut so the budget binds
/// model-visible bytes. An oversized first record is truncated by the
/// existing excerpt policy while its leading reference survives;
/// anything that still cannot fit is omitted whole with its identity
/// reported, never split mid-reference.
#[must_use]
pub fn prompt_evidence(items: &[EvidenceItem]) -> (String, usize) {
    let (text, dropped, _) = pack_evidence(items);
    (text, dropped)
}

/// Ordered evidence packing with retained model-visible identities.
/// Shared with `prompt_evidence`; the caller that gates prose uses the
/// retained IDs as the sent reference set.
#[must_use]
pub fn pack_evidence(items: &[EvidenceItem]) -> (String, usize, Vec<String>) {
    if items.is_empty() {
        return (String::new(), 0, Vec::new());
    }
    let hook = fluent_llm::decision::anonymize_hook();
    // Format whole records, then redact before measuring: the budget
    // binds what the model actually sees. Retained IDs are bare symbol
    // names, the same granularity the citation bar gates on.
    let mut rendered: Vec<(String, String)> = Vec::with_capacity(items.len());
    for item in items {
        let raw = item_prompt_text(item);
        let redacted = hook(&raw);
        rendered.push((item.symbol.clone(), redacted));
    }
    // Char-unit costs with newline separators (first record has none).
    let order: Vec<usize> = (0..rendered.len()).collect();
    let costs: Vec<(&str, u64, &usize)> = rendered
        .iter()
        .enumerate()
        .map(|(index, (id, text))| {
            let chars = text.chars().count() as u64;
            let cost = chars + if index == 0 { 0 } else { 1 };
            (id.as_str(), cost, &order[index])
        })
        .collect();
    let fit =
        fluent_llm::ContextPacker::ordered_fit_costs(&costs, EXPLAIN_EVIDENCE_BUDGET_CHARS as u64);
    // Oversized first record: keep the reference via the excerpt policy.
    if fit.retained.is_empty() && !rendered.is_empty() {
        let (first_id, first_text) = &rendered[0];
        let capped = crate::decision::truncate_excerpt(first_text, EXPLAIN_EVIDENCE_BUDGET_CHARS);
        if capped.contains(first_id.as_str()) {
            let retained_ids = vec![first_id.clone()];
            let dropped = rendered.len() - 1;
            return (capped, dropped, retained_ids);
        }
        let _omitted: Vec<String> = rendered.iter().map(|(id, _)| id.clone()).collect();
        return (String::new(), rendered.len(), Vec::new());
    }
    let mut acc = String::new();
    let mut retained_ids = Vec::with_capacity(fit.retained.len());
    for payload in fit.retained {
        let index = *payload;
        let (id, text) = &rendered[index];
        if !acc.is_empty() {
            acc.push('\n');
        }
        acc.push_str(text);
        retained_ids.push(id.clone());
    }
    (acc, fit.omitted, retained_ids)
}

/// Documentation block for the prompt: one labeled section per doc row,
/// citation identity first. Returns the text plus whether the cap cut it.
///
/// Whole sections only, in caller order (the shared ordered-fit walk,
/// char-unit costs). Redaction runs before the final cut so the budget
/// binds model-visible bytes. An oversized single section is truncated
/// by the excerpt policy while its leading citation survives; anything
/// that still cannot fit is omitted whole with its identity reported.
#[must_use]
pub fn prompt_docs(docs: &[DocSection]) -> (String, bool) {
    let (text, cut, _) = pack_docs(docs, EXPLAIN_DOC_BUDGET_CHARS);
    (text, cut)
}

/// Ordered docs packing with retained citations for the sent set.
#[must_use]
pub fn pack_docs(docs: &[DocSection], budget_chars: usize) -> (String, bool, Vec<String>) {
    if docs.is_empty() {
        return (String::new(), false, Vec::new());
    }
    let hook = fluent_llm::decision::anonymize_hook();
    let mut rendered: Vec<(String, String)> = Vec::with_capacity(docs.len());
    for doc in docs {
        let raw = format!("[{}]\n{}\n", doc.citation(), doc.text);
        let redacted = hook(&raw);
        rendered.push((doc.citation(), redacted));
    }
    // "Documentation:\n" header plus newline separators between sections.
    const HEADER: &str = "Documentation:\n";
    let header_cost = HEADER.chars().count() as u64;
    let order: Vec<usize> = (0..rendered.len()).collect();
    let costs: Vec<(&str, u64, &usize)> = rendered
        .iter()
        .enumerate()
        .map(|(index, (id, text))| {
            let chars = text.chars().count() as u64;
            let cost = chars + 1; // trailing newline separator
            (id.as_str(), cost, &order[index])
        })
        .collect();
    let budget = (budget_chars as u64).saturating_sub(header_cost);
    let fit = fluent_llm::ContextPacker::ordered_fit_costs(&costs, budget);
    if fit.retained.is_empty() && !rendered.is_empty() {
        // Oversized first section: excerpt policy keeps the citation.
        let (first_id, first_text) = &rendered[0];
        let room = budget as usize;
        let capped = crate::decision::truncate_excerpt(first_text, room.max(1));
        if capped.contains(first_id.as_str()) {
            return (format!("{HEADER}{capped}"), true, vec![first_id.clone()]);
        }
        return (String::new(), true, Vec::new());
    }
    let mut acc = String::from(HEADER);
    let mut retained = Vec::with_capacity(fit.retained.len());
    for payload in fit.retained {
        let index = *payload;
        let (id, text) = &rendered[index];
        acc.push_str(text);
        retained.push(id.clone());
    }
    let cut = fit.omitted > 0;
    (acc, cut, retained)
}

/// True when the reply names at least one evidence key.
///
/// Keys are matched with citation spacing normalized (`a :: b`, `a::b`,
/// and backticked forms are the same citation), so a reply is not
/// discarded over punctuation. Code keys are bare symbol names; doc keys
/// are `file :: heading` citations, which the normalization keeps whole.
#[must_use]
pub fn reply_cites_evidence(reply: &str, keys: &[String]) -> bool {
    let haystack = normalize_citation(reply);
    keys.iter()
        .filter(|key| !key.trim().is_empty())
        .any(|key| haystack.contains(&normalize_citation(key)))
}

/// Lowercase a citation-shaped string with separator spacing collapsed.
fn normalize_citation(text: &str) -> String {
    text.to_lowercase()
        .replace('`', "")
        .replace(" :: ", "::")
        .replace(" ::", "::")
        .replace(":: ", "::")
}

/// Claim units of a reply: one entry per sentence-ish span in line
/// order. Bullets and lines split first; long lines further split on
/// sentence terminals (`.`/`!`/`?` and CJK equivalents) when followed by
/// whitespace or the end, so `v1.2` never fragments but `First. Second`
/// becomes two units. Units without alphanumeric content are skipped by
/// the caller check (formatting, not claims).
#[must_use]
pub fn claim_units(reply: &str) -> Vec<String> {
    let mut units = Vec::new();
    for line in reply.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Strip common bullet/quote markers for splitting, keep the text.
        let body = trimmed
            .trim_start_matches(['-', '*', '>', ' ', '\t'])
            .trim();
        if body.is_empty() {
            continue;
        }
        let chars: Vec<char> = body.chars().collect();
        let mut start = 0usize;
        let mut index = 0usize;
        while index < chars.len() {
            let terminal = matches!(
                chars[index],
                '.' | '!' | '?' | '\u{3002}' | '\u{FF01}' | '\u{FF1F}'
            );
            if terminal {
                let next = chars.get(index + 1).copied();
                let boundary = next.is_none() || next.is_some_and(|c| c.is_whitespace());
                if boundary {
                    let unit: String = chars[start..=index].iter().collect();
                    if unit.chars().any(|c| c.is_alphanumeric()) {
                        units.push(unit.trim().to_string());
                    }
                    start = index + 1;
                }
            }
            index += 1;
        }
        if start < chars.len() {
            let rest: String = chars[start..].iter().collect();
            if rest.chars().any(|c| c.is_alphanumeric()) {
                units.push(rest.trim().to_string());
            }
        }
    }
    units
}

/// First claim unit naming no sent reference, if any. Membership is the
/// necessary check (exact per-unit membership in the sent set), never a
/// proof of entailment: a unit without a citation is unwitnessable and
/// the digest serves instead. A valid cite elsewhere never supports
/// other claims.
#[must_use]
pub fn first_unsupported_claim(reply: &str, sent_keys: &[String]) -> Option<String> {
    let live: Vec<String> = sent_keys
        .iter()
        .filter(|key| !key.trim().is_empty())
        .map(|key| normalize_citation(key))
        .collect();
    if live.is_empty() {
        return Some("<no sent references>".to_string());
    }
    for unit in claim_units(reply) {
        let haystack = normalize_citation(&unit);
        if !live.iter().any(|key| haystack.contains(key)) {
            return Some(unit);
        }
    }
    None
}

/// True when the reply declines to answer rather than answering. Mirrors
/// the abstention vocabulary the bench scores on: a refusal carries no
/// checkable claim, so the citation bars must not veto it into a digest
/// that serves rows. Kept conservative: only explicit decline phrasing
/// counts, never hedged prose that goes on to assert something.
#[must_use]
fn is_refusal(reply: &str) -> bool {
    const MARKERS: &[&str] = &[
        "can't answer",
        "cannot answer",
        "cannot determine",
        "no evidence",
        "no code row",
        "nothing served was judged relevant",
        "does not contain",
        "unanswerable",
        "no such thing",
        "don't know",
        "do not know",
        "not in the repository",
        "not part of this",
        "not indexed",
    ];
    let lower = reply.to_lowercase();
    MARKERS.iter().any(|marker| lower.contains(marker))
}

/// True when the reply looks like a tool invocation rather than prose.
/// Tool-tuned models emit `[bash(...)]`/`[tool(...)]` when asked "who
/// calls"; the citation bar would still pass on the symbol substring,
/// so this deterministic guard declines before any claim is served.
#[must_use]
pub fn is_tool_call_hallucination(reply: &str) -> bool {
    let t = reply.trim_start().to_lowercase();
    t.starts_with("[bash")
        || t.starts_with("[tool")
        || t.starts_with("[function")
        || (t.starts_with("[") && (t.contains("command=") || t.contains("command =")))
}

/// Boilerplate a model adds when it was told to report gaps. The caller
/// names gaps itself from the evidence, so these lines repeat a decision
/// the reader already has and cost tokens to do it.
const FILLER_PREFIXES: &[&str] = &[
    "missing evidence",
    "missing:",
    "no missing evidence",
    "limitation:",
    "limitations:",
    "caveat:",
    "not shown:",
    // Prompt echoes: a model that repeats the instruction it was given.
    "card sources",
    "question:",
    "intent:",
    "scope:",
    "domain:",
    "evidence:",
];

/// Reasoning blocks a local model leaks into the reply. Everything up to
/// and including the closing tag is the model's scratchpad, not the
/// answer; an unclosed opening tag means nothing after it was answered.
fn strip_reasoning(reply: &str) -> String {
    const TAGS: &[&str] = &["think", "thought", "reasoning", "scratchpad"];
    let mut text = reply.to_string();
    for tag in TAGS {
        let open = format!("<{tag}>");
        let close = format!("</{tag}>");
        while let Some(start) = text.find(&open) {
            let rest = &text[start + open.len()..];
            match rest.find(&close) {
                Some(offset) => {
                    let end = start + open.len() + offset + close.len();
                    text.replace_range(start..end, "");
                }
                None => {
                    text.truncate(start);
                    break;
                }
            }
        }
        // A stray closing tag without an opener: the answer is what follows.
        if let Some(index) = text.find(&close) {
            text = text[index + close.len()..].to_string();
        }
    }
    text
}

/// Drop a block the model repeated verbatim (a common local-model tic
/// after a reasoning tag). Blocks are compared on trimmed content; the
/// first occurrence wins.
fn dedup_blocks(text: &str) -> String {
    let mut seen: Vec<String> = Vec::new();
    let mut out: Vec<&str> = Vec::new();
    for block in text.split("\n\n") {
        let trimmed = block.trim();
        if trimmed.is_empty() {
            continue;
        }
        if seen.iter().any(|past| past == trimmed) {
            continue;
        }
        seen.push(trimmed.to_string());
        out.push(block);
    }
    out.join("\n\n")
}

/// True when a line carries nothing but citation keys and punctuation: a
/// dangling key the model appended after the sentence it belonged to.
///
/// Bracketed and backticked spans are removed first, so a multi-word
/// heading inside a citation does not read as prose.
fn is_citation_only_line(line: &str) -> bool {
    let mut rest = String::new();
    let mut bracket = 0usize;
    let mut backtick = false;
    for c in line.chars() {
        match c {
            '[' => bracket += 1,
            ']' => bracket = bracket.saturating_sub(1),
            '`' => backtick = !backtick,
            _ if bracket == 0 && !backtick => rest.push(c),
            _ => {}
        }
    }
    if bracket > 0 || backtick {
        return false;
    }
    let delimited = line.contains('[') || line.contains('`');
    delimited && !rest.chars().any(char::is_alphanumeric)
}

/// Drop the filler lines, reasoning leakage, repeated blocks, and
/// dangling citation lines from a model reply. Content lines are
/// untouched: this removes known boilerplate, it never edits a claim.
#[must_use]
pub fn tidy_prose(reply: &str) -> String {
    let cleaned = strip_reasoning(reply);
    let mut out = String::new();
    for line in cleaned.lines() {
        let trimmed = line.trim();
        let body = trimmed
            .trim_start_matches(['-', '*', '>', ' '])
            .to_lowercase();
        if FILLER_PREFIXES
            .iter()
            .any(|prefix| body.starts_with(prefix))
        {
            continue;
        }
        if is_citation_only_line(trimmed) {
            continue;
        }
        if trimmed.is_empty() && out.ends_with("\n\n") {
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    dedup_blocks(out.trim())
}

/// True for the characters a citation path may contain.
fn is_path_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '.' | '/' | '-')
}

/// True for the characters a symbol name may contain.
fn is_symbol_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The one served row whose file ends with `path` and whose symbol is
/// `symbol`; `None` when the reference is already whole or ambiguous.
fn unique_row<'a>(rows: &'a [EvidenceItem], path: &str, symbol: &str) -> Option<&'a EvidenceItem> {
    let mut found = rows
        .iter()
        .filter(|row| row.symbol == symbol && row.file.ends_with(path));
    let row = found.next()?;
    if found.next().is_some() {
        return None;
    }
    Some(row)
}

/// The delimiter a citation sits inside (`]` or a backtick), found by
/// scanning back to the start of the line. A heading spans words, so a
/// bracketed citation must be read up to its delimiter, not to the first
/// space.
fn enclosing_delimiter(chars: &[char], index: usize) -> Option<char> {
    let mut depth = 0usize;
    let mut ticks = 0usize;
    let mut cursor = index;
    while cursor > 0 {
        let c = chars[cursor - 1];
        if c == '\n' {
            break;
        }
        match c {
            ']' => depth += 1,
            '[' => {
                if depth == 0 {
                    return Some(']');
                }
                depth -= 1;
            }
            '`' => ticks += 1,
            _ => {}
        }
        cursor -= 1;
    }
    if ticks % 2 == 1 { Some('`') } else { None }
}

/// The cited name and the index just past it: a symbol run for a bare
/// citation, the whole span for a delimited one.
fn cited_name(chars: &[char], from: usize) -> (String, usize) {
    let mut end = from;
    while end < chars.len() && chars[end].is_whitespace() {
        end += 1;
    }
    let start = end;
    match enclosing_delimiter(chars, from) {
        Some(close) => {
            while end < chars.len() && chars[end] != close && chars[end] != '\n' {
                end += 1;
            }
        }
        None => {
            while end < chars.len() && is_symbol_char(chars[end]) {
                end += 1;
            }
        }
    }
    let name: String = chars[start..end].iter().collect();
    (name.trim().to_string(), end)
}

/// Outcome of checking a reply's citations against what was served.
#[derive(Debug, Clone, PartialEq)]
pub struct CitationAudit {
    /// The reply with short citations expanded and card-file headings
    /// reduced to the file they name.
    pub text: String,
    /// Citations that name nothing served, in order. Non-empty means the
    /// reply invented evidence and must not serve.
    pub unresolved: Vec<String>,
}

/// Check every `path :: name` citation in a reply against the served rows,
/// documentation sections, and project-card files.
///
/// Three outcomes, in order of preference:
/// - a short path that names one served row expands to its whole identity;
/// - a heading invented on a file the card was read from collapses to that
///   file, which is served;
/// - anything else is reported unresolved — a citation naming nothing that
///   was served is invented evidence, and invented evidence never serves.
#[must_use]
pub fn audit_citations(
    reply: &str,
    rows: &[EvidenceItem],
    docs: &[DocSection],
    card_files: &[String],
) -> CitationAudit {
    let chars: Vec<char> = reply.chars().collect();
    let mut out = String::with_capacity(reply.len());
    let mut unresolved = Vec::new();
    let mut index = 0;
    while index < chars.len() {
        if chars[index] == ':' && chars.get(index + 1) == Some(&':') {
            // A citation may be written `a.rs :: b` or `a.rs::b`; both
            // sides are read across the spaces around the separator.
            let mut start = index;
            while start > 0 && chars[start - 1].is_whitespace() {
                start -= 1;
            }
            let path_end = start;
            while start > 0 && is_path_char(chars[start - 1]) {
                start -= 1;
            }
            let (symbol, end) = cited_name(&chars, index + 2);
            let path: String = chars[start..path_end].iter().collect();
            if path.is_empty() || symbol.is_empty() {
                out.push_str("::");
                index += 2;
                continue;
            }
            if rows
                .iter()
                .any(|row| row.file == path && row.symbol == symbol)
                || docs
                    .iter()
                    .any(|doc| doc.file == path && doc.heading == symbol)
            {
                out.push_str("::");
                index += 2;
                continue;
            }
            // Everything from the start of the path up to the separator
            // was already copied verbatim; replace it, not append to it.
            let consumed: String = chars[start..index].iter().collect();
            if let Some(row) = unique_row(rows, &path, &symbol) {
                if out.ends_with(&consumed) {
                    out.truncate(out.len() - consumed.len());
                }
                out.push_str(&row.file);
                out.push_str(" :: ");
                out.push_str(&symbol);
                index = end;
                continue;
            }
            if card_files.iter().any(|file| file == &path) {
                // The file is served; the heading is not. Cite the file.
                let trimmed = out.trim_end().len();
                out.truncate(trimmed);
                index = end;
                continue;
            }
            unresolved.push(format!("{path} :: {symbol}"));
            out.push_str("::");
            index += 2;
            continue;
        }
        out.push(chars[index]);
        index += 1;
    }
    CitationAudit {
        text: out,
        unresolved,
    }
}

/// Parse a ranking reply into zero-based positions. Valid only when the
/// reply names exactly the positions 1..=count, each once, in some order.
/// Anything else (prose, missing or duplicate positions) declines: an
/// unconstrained reply must never move evidence.
#[must_use]
pub fn parse_ranking(reply: &str, count: usize) -> Option<Vec<usize>> {
    if count == 0 {
        return None;
    }
    let mut seen = vec![false; count];
    let mut order = Vec::with_capacity(count);
    let mut current = String::new();
    let flush = |num: &str, seen: &mut [bool], order: &mut Vec<usize>| -> bool {
        if num.is_empty() {
            return true;
        }
        let Ok(position) = num.parse::<usize>() else {
            return false;
        };
        if position < 1 || position > seen.len() || seen[position - 1] {
            return false;
        }
        seen[position - 1] = true;
        order.push(position - 1);
        true
    };
    for ch in reply.chars() {
        if ch.is_ascii_digit() {
            current.push(ch);
        } else if !flush(&current, &mut seen, &mut order) {
            return None;
        } else {
            current.clear();
        }
    }
    if !flush(&current, &mut seen, &mut order) {
        return None;
    }
    if order.len() != count || seen.iter().any(|used| !used) {
        return None;
    }
    Some(order)
}

/// Partial ranking: a shape-pure reply (digits, commas, whitespace
/// only) naming a distinct in-range subset, in order. Models commonly
/// omit rows they judge irrelevant; the unmentioned tail keeps its
/// deterministic order. Prose-shaped replies never qualify — a number
/// mentioned in a sentence is not a ranking.
#[must_use]
pub fn parse_ranking_partial(reply: &str, count: usize) -> Option<Vec<usize>> {
    if count == 0 {
        return None;
    }
    let trimmed = reply.trim().trim_end_matches('.');
    if trimmed.is_empty()
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_digit() || c == ',' || c.is_whitespace())
    {
        return None;
    }
    let mut order: Vec<usize> = Vec::new();
    let mut seen = vec![false; count];
    for piece in trimmed.split(',') {
        let piece = piece.trim();
        if piece.is_empty() {
            continue;
        }
        let position: usize = piece.parse().ok()?;
        if position < 1 || position > count || seen[position - 1] {
            return None;
        }
        seen[position - 1] = true;
        order.push(position - 1);
    }
    if order.is_empty() {
        return None;
    }
    // Unmentioned rows keep deterministic relative order at the tail.
    order.extend((0..count).filter(|index| !seen[*index]));
    Some(order)
}

/// Advisory rerank over served rows: the chat model orders positions,
/// never content. A valid permutation reorders; anything else serves
/// the deterministic order with a named gap. Keep-all by construction.
/// The listing carries deterministic signals (judge label, rung,
/// freshness) so the model orchestrates them instead of guessing from
/// names alone; intent scopes the relevance criterion.
#[must_use]
pub fn rerank(
    config: &Settings,
    query: &str,
    intent_label: &str,
    items: &[EvidenceItem],
) -> (Option<Vec<usize>>, Option<Gap>) {
    if items.len() < 2 {
        return (None, None);
    }
    let Some(client) = ChatClient::for_settings(config) else {
        return (None, None);
    };
    let mut listing = String::new();
    for (index, item) in items.iter().enumerate() {
        let head = item
            .signature
            .lines()
            .next()
            .filter(|line| !line.trim().is_empty())
            .map(str::trim)
            .unwrap_or_else(|| {
                item.doc
                    .lines()
                    .next()
                    .map(str::trim)
                    .unwrap_or("(no summary indexed)")
            });
        let (label, rung) = match &item.judge {
            Some(mark) => (mark.label.as_str(), mark.rung.as_str()),
            None => ("unjudged", "deterministic"),
        };
        listing.push_str(&format!(
            "{}. `{} :: {}` — {} [judge: {}, rung: {}, {}]\n",
            index + 1,
            item.file,
            item.symbol,
            head,
            label,
            rung,
            item.freshness.as_str()
        ));
    }
    let messages = vec![
        fluent_llm::ChatMessage {
            role: "system".to_string(),
            content: "You rank code search results. Reply with ONLY a comma-separated list of the given numbers, most relevant first. No other text.".to_string(),
        },
        fluent_llm::ChatMessage {
            role: "user".to_string(),
            content: crate::decision::truncate_excerpt(
                &format!("Question: {query}\nIntent: {intent_label}\nResults:\n{listing}\nRank all numbers by relevance to the intent."),
                EXPLAIN_EVIDENCE_BUDGET_CHARS,
            ),
        },
    ];
    if config.recall.debug_flow {
        debug_emit(
            true,
            "chat.rerank.prompt",
            query,
            &[
                ("system", debug_prompt(&messages[0].content, 500)),
                ("user", debug_prompt(&messages[1].content, 1000)),
            ],
        );
    }
    match client.send(&messages) {
        Ok((reply, _audit)) => {
            if config.recall.debug_flow {
                debug_emit(
                    true,
                    "chat.rerank.reply",
                    query,
                    &[("reply_head", debug_prompt(&reply, 300))],
                );
            }
            match parse_ranking(&reply, items.len())
                .or_else(|| parse_ranking_partial(&reply, items.len()))
            {
                Some(order) => (Some(order), None),
                None => (
                    None,
                    Some(Gap {
                        kind: "rerank-ignored".to_string(),
                        detail: "model reply was not a valid ranking; serving deterministic order"
                            .to_string(),
                    }),
                ),
            }
        }
        Err(fault) => (
            None,
            Some(Gap {
                kind: "chat-degraded".to_string(),
                detail: match fault {
                    ChatFault::Unavailable(_) => "rerank unavailable; serving deterministic order",
                    ChatFault::Rejected(_) => "rerank rejected; serving deterministic order",
                    ChatFault::Timeout(_) => "rerank timed out; serving deterministic order",
                }
                .to_string(),
            }),
        ),
    }
}
/// Interpret a thin result set through project docs: ask the chat model
/// for search terms drawn verbatim from the supplied context. Returns the
/// raw reply; grounding (verbatim containment) happens at the call site,
/// which drops anything the retriever never showed the model.
///
/// One dial returns two labeled sections: IDENTIFIERS (single code
/// identifiers, grounded against verbatim code) and PHRASES (short
/// natural-language phrases, grounded against the project card and
/// docs). Sections ground separately and merge downstream; a single
/// dial preserves the one-dial-per-thin-run budget.
#[must_use]
pub fn interpret_terms(config: &Settings, query: &str, context: &str) -> (String, Option<Gap>) {
    if query.trim().is_empty() || context.trim().is_empty() {
        return (String::new(), None);
    }
    let Some(client) = ChatClient::for_settings(config) else {
        return (String::new(), None);
    };
    let messages = vec![
        fluent_llm::ChatMessage {
            role: "system".to_string(),
            content: "You expand a failed code search. Reply with EXACTLY two labeled sections and no other text. Section IDENTIFIERS: a comma-separated list of single code identifiers drawn VERBATIM from the Code context below. Section PHRASES: a comma-separated list of short phrases drawn VERBATIM from the Project context below. Ledger lines orient the choice and must never be emitted as terms. Example:\nIDENTIFIERS: foo_bar, BazQux\nPHRASES: hot reload, index watcher".to_string(),
        },
        fluent_llm::ChatMessage {
            role: "user".to_string(),
            content: crate::decision::truncate_excerpt(
                &format!("Question: {query}\n\nContext:\n{context}\n\nList search terms."),
                EXPLAIN_EVIDENCE_BUDGET_CHARS,
            ),
        },
    ];
    if config.recall.debug_flow {
        debug_emit(
            true,
            "chat.interpret.prompt",
            query,
            &[
                ("system", debug_prompt(&messages[0].content, 500)),
                ("user", debug_prompt(&messages[1].content, 1000)),
            ],
        );
    }
    match client.send(&messages) {
        Ok((reply, _audit)) => (reply, None),
        Err(fault) => (
            String::new(),
            Some(Gap {
                kind: "chat-degraded".to_string(),
                detail: match fault {
                    ChatFault::Unavailable(_) => {
                        "interpretation unavailable; serving first-pass results"
                    }
                    ChatFault::Rejected(_) => "interpretation rejected; serving first-pass results",
                    ChatFault::Timeout(_) => "interpretation timed out; serving first-pass results",
                }
                .to_string(),
            }),
        ),
    }
}

/// Split a comma-separated reply into cleaned single tokens. Path
/// separators survive the split so file identities stay whole for the
/// verbatim grounding below; the shredder still atoms them for recall.
pub(crate) fn split_terms(reply: &str) -> Vec<String> {
    reply
        .split(',')
        .map(|piece| piece.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|term| {
            !term.is_empty()
                && term.len() <= 64
                && term
                    .chars()
                    .all(|c| c.is_alphanumeric() || c == '_' || c == '-' || c == '.' || c == '/')
        })
        .collect()
}

/// Split one two-section reply into its raw section texts. Lines before
/// any label (and replies with no labels at all) count as IDENTIFIERS,
/// so pre-section stubs keep working; unknown labels never become
/// terms. The phrases charset admits `/` so file-identity terms route
/// through this same machinery later instead of a second splitter.
/// Make the splitter reachable from integration tests.
pub fn split_sections(reply: &str) -> (String, String) {
    fn label_rest<'a>(line: &'a str, label: &str) -> Option<&'a str> {
        let trimmed = line.trim_start();
        if trimmed.len() < label.len() || !trimmed[..label.len()].eq_ignore_ascii_case(label) {
            return None;
        }
        let rest = &trimmed[label.len()..];
        if rest.is_empty() {
            return Some("");
        }
        let head = rest.chars().next().unwrap();
        if head == ':' || head.is_whitespace() {
            return Some(rest.trim_start_matches([':', ' ', '\t']));
        }
        None
    }
    let mut ident = String::new();
    let mut phrases = String::new();
    let mut current: Option<usize> = None;
    for line in reply.lines() {
        if let Some(rest) = label_rest(line, "identifiers") {
            current = Some(0);
            if !rest.is_empty() {
                ident.push_str(rest);
                ident.push('\n');
            }
            continue;
        }
        if let Some(rest) = label_rest(line, "phrases") {
            current = Some(1);
            if !rest.is_empty() {
                phrases.push_str(rest);
                phrases.push('\n');
            }
            continue;
        }
        if is_unknown_label(line) {
            continue;
        }
        match current {
            Some(0) => {
                ident.push_str(line);
                ident.push('\n');
            }
            Some(1) => {
                phrases.push_str(line);
                phrases.push('\n');
            }
            _ => {
                ident.push_str(line);
                ident.push('\n');
            }
        }
    }
    (ident, phrases)
}

/// A label-looking line (`Word:`) that names no known section is
/// structural noise, never term content. Lines without that shape keep
/// flowing to the current section (backward-compat preamble included).
fn is_unknown_label(line: &str) -> bool {
    let trimmed = line.trim_start();
    let mut chars = trimmed.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() => {}
        _ => return false,
    }
    let word_len = trimmed
        .char_indices()
        .find(|(_, c)| !(c.is_ascii_alphanumeric() || *c == '_'))
        .map(|(i, _)| i)
        .unwrap_or(trimmed.len());
    trimmed[word_len..].trim_start().starts_with(':')
}

/// One-line row summary: citation, head line, edges when present.
/// Shared by the digest tail, the file listing, and uncited-evidence
/// rendering so the one-line shape exists exactly once.
#[must_use]
pub fn one_line(item: &EvidenceItem) -> String {
    let citation = format!("{} :: {}", item.file, item.symbol);
    let head = item
        .signature
        .lines()
        .next()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .or_else(|| {
            item.doc
                .lines()
                .next()
                .map(str::trim)
                .filter(|line| !line.is_empty())
        })
        .unwrap_or("(no summary indexed)");
    let head = crate::decision::truncate_excerpt(head, 140);
    let mut line = format!("- `{citation}` — {head}");
    // Stale is verified against live bytes (high confidence); fresh and
    // unverified stay silent on one-liners.
    if item.freshness.as_str() == "stale" {
        line.push_str(" [stale excerpt]");
    }
    if !item.callers.is_empty() {
        line.push_str(&format!(" [callers: {}]", item.callers.join(", ")));
    }
    if !item.callees.is_empty() {
        line.push_str(&format!(" [callees: {}]", item.callees.join(", ")));
    }
    line
}

/// Merge exact-content duplicate rows (same file, symbol, kind,
/// signature, and doc under distinct index ids — a re-index artifact)
/// into one representative row: first occurrence wins the position and
/// identity, caller/callee edges union (sorted, deduped), and staleness
/// wins over fresh. The returned count is how many rows merged into the
/// representative, rendered as an explicit annotation — duplicates are
/// de-duplicated, never silently vanished. Distinct overloads sharing
/// a name carry different signatures/docs and survive unmerged.
/// Presentation-side only: the JSON twin keeps every served row.
#[must_use]
pub fn dedup_evidence(items: &[EvidenceItem]) -> Vec<(EvidenceItem, usize)> {
    type Key<'a> = (&'a str, &'a str, &'a str, &'a str, &'a str);
    let mut keys: Vec<Key<'_>> = Vec::new();
    let mut out: Vec<(EvidenceItem, usize)> = Vec::new();
    for item in items {
        let key = super::evidence::row_identity_key(item);
        match keys.iter().position(|seen| *seen == key) {
            Some(index) => {
                let (merged, count) = &mut out[index];
                *count += 1;
                let mut callers = merged.callers.clone();
                callers.extend(item.callers.iter().cloned());
                callers.sort();
                callers.dedup();
                merged.callers = callers;
                let mut callees = merged.callees.clone();
                callees.extend(item.callees.iter().cloned());
                callees.sort();
                callees.dedup();
                merged.callees = callees;
                if item.freshness.as_str() == "stale" {
                    merged.freshness = crate::query::Freshness::Stale;
                }
            }
            None => {
                keys.push(key);
                out.push((item.clone(), 1));
            }
        }
    }
    out
}

/// One-line row with merge annotation when `count` identical rows
/// collapsed into it; plain [`one_line`] otherwise.
#[must_use]
pub fn one_line_merged(item: &EvidenceItem, count: usize) -> String {
    let line = one_line(item);
    if count > 1 {
        format!("{line} [×{count} identical rows merged]")
    } else {
        line
    }
}

/// Deterministic digest over evidence; always available, never dials.
/// Tiered for token efficiency: the first (best-ranked) row carries the
/// snippet — signature head, doc head, and usage edges — while the rest
/// serve as one-line candidates. Judge/domain/confidence metadata stays
/// in the JSON twin and `--trace` provenance, never in prose rows. A row
/// whose own source renders in the `Code` section drops its signature
/// here: the reader already has the real bytes, and printing the indexed
/// signature beside them is how a stale row passes for current.
#[must_use]
pub fn deterministic_digest(items: &[EvidenceItem]) -> String {
    let mut out = String::new();
    let deduped = dedup_evidence(items);
    for (index, (item, count)) in deduped.iter().enumerate() {
        if index > 0 {
            out.push_str(&one_line_merged(item, *count));
            out.push('\n');
            continue;
        }
        out.push_str(&format!("### `{} :: {}`\n", item.file, item.symbol));
        // Only non-fresh rows pay for a freshness label; fresh is default.
        // Merged duplicates are annotated, never silently dropped.
        let merged_note = if *count > 1 {
            format!(", ×{count} identical rows merged")
        } else {
            String::new()
        };
        if item.freshness.as_str() == "fresh" {
            out.push_str(&format!("*{kind}{merged_note}*\n", kind = item.kind));
        } else {
            out.push_str(&format!(
                "*{}, {}{merged_note}*\n",
                item.kind,
                item.freshness.as_str()
            ));
        }
        if item.signature.is_empty() && item.doc.is_empty() {
            out.push_str("(no signature or docstring indexed)\n");
        } else {
            if !item.signature.is_empty() && item.snippet.is_none() {
                let sig: Vec<&str> = item.signature.lines().take(8).collect();
                let sig = crate::decision::truncate_excerpt(&sig.join("\n"), 400);
                out.push_str(&format!("```\n{sig}\n```\n"));
            }
            if !item.doc.is_empty() {
                let doc: Vec<&str> = item.doc.lines().take(4).collect();
                let doc = crate::decision::truncate_excerpt(&doc.join("\n"), 320);
                out.push_str(&format!("{doc}\n"));
            }
        }
        if !item.callers.is_empty() {
            out.push_str(&format!("callers: {}\n", item.callers.join(", ")));
        }
        if !item.callees.is_empty() {
            out.push_str(&format!("callees: {}\n", item.callees.join(", ")));
        }
        out.push('\n');
    }
    out
}

/// File-scope listing: every member as one line. A listing is an index,
/// not a narrative — no primary row, no prose, no per-member blocks.
#[must_use]
pub fn file_digest(items: &[EvidenceItem]) -> String {
    let mut out = String::new();
    for (item, count) in dedup_evidence(items) {
        out.push_str(&one_line_merged(&item, count));
        out.push('\n');
    }
    out
}

/// Presence check for the chat endpoint (constructors only, no network):
/// whether prose synthesis is available. Lives here so the only serving
/// caller of the chat transport stays in this module.
pub fn chat_usable(config: &Settings) -> bool {
    ChatClient::for_settings(config).is_some()
}

/// Cap for one composed user message (evidence + docs + envelope);
/// compose owns joint whole-record budgeting under this cap so the
/// final assembly never char-cuts a citation record.
pub const USER_MESSAGE_CAP: usize = EXPLAIN_EVIDENCE_BUDGET_CHARS + EXPLAIN_ITEM_CHARS;

/// Build the user message without truncation. Compose guarantees the
/// inputs already fit jointly under [`USER_MESSAGE_CAP`] with whole
/// records only; this assembly never cuts.
#[must_use]
pub fn user_message(
    query: &str,
    intent_label: &str,
    scope: &str,
    domain: &str,
    evidence_text: &str,
) -> String {
    format!(
        "Question: {query}\nIntent: {intent_label}\nScope: {scope}\nDomain: {domain}\n\nEvidence:\n{evidence_text}\n\nAnswer in Markdown: the direct answer first, then at most three bullets that add new facts, each ending with its bracketed evidence key."
    )
}

/// Compose the answer: model prose when configured and cited, else digest.
/// Intent/scope/domain scope the prose so claims stay relevant to what was
/// asked; the citation bar still binds every claim to evidence keys.
/// `rows` supply the served identities that short citations expand to.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn synthesize(
    config: &Settings,
    query: &str,
    intent_label: &str,
    scope: &str,
    domain: &str,
    evidence_text: &str,
    keys: &[String],
    rows: &[EvidenceItem],
    docs: &[DocSection],
    card_files: &[String],
    fallback: &str,
) -> Synthesis {
    let Some(client) = ChatClient::for_settings(config) else {
        return Synthesis {
            body: fallback.to_string(),
            model: None,
            gap: Some(Gap {
                kind: "chat-unconfigured".to_string(),
                detail: "no [models.chat] endpoint; answering from deterministic digest"
                    .to_string(),
            }),
        };
    };
    let messages = vec![
        fluent_llm::ChatMessage {
            role: "system".to_string(),
            content: "You explain code from the shown evidence only. Reply in Markdown only: the direct answer in one or two sentences, then at most three bullets that add facts the lead did not. Never restate the lead in a bullet. Omit rows that do not answer the question. Every claim ends with the bracketed evidence key it rests on, exactly as shown in the evidence (for example `[src/foo.rs :: bar]` or `[README.md :: Heading]`); a reply with no such key is discarded. Never add a line about what the evidence lacks — the caller reports gaps itself. Never invent names, APIs, or behavior. Never emit tool calls, bracket commands, bash, or function-call syntax.".to_string(),
        },
        fluent_llm::ChatMessage {
            role: "user".to_string(),
            content: user_message(query, intent_label, scope, domain, evidence_text),
        },
    ];
    if config.recall.debug_flow {
        debug_emit(
            true,
            "chat.synthesize.prompt",
            query,
            &[
                ("system", debug_prompt(&messages[0].content, 500)),
                ("user", debug_prompt(&messages[1].content, 1500)),
            ],
        );
    }
    match client.send(&messages) {
        Ok((raw, audit)) => {
            if config.recall.debug_flow {
                debug_emit(
                    true,
                    "chat.synthesize.reply",
                    query,
                    &[("reply_head", debug_prompt(&raw, 400))],
                );
            }
            let model = ModelAudit {
                model: audit.model,
                host: audit.host,
                fingerprint: audit.model_fingerprint,
                sent_chars: audit.sent_chars,
                redacted: audit.redacted,
            };
            if is_tool_call_hallucination(&raw) {
                Synthesis {
                    body: fallback.to_string(),
                    model: None,
                    gap: Some(Gap {
                        kind: "synthesis-toolcall".to_string(),
                        detail: "model emitted tool-call syntax instead of prose; serving deterministic digest"
                            .to_string(),
                    }),
                }
            } else {
                // Boilerplate out, short citations expanded, then the bar:
                // tidying can only remove lines, and expansion only makes a
                // citation more specific, so neither weakens the check.
                let audit = audit_citations(&tidy_prose(&raw), rows, docs, card_files);
                let reply = audit.text;
                if reply.trim().is_empty() {
                    Synthesis {
                        body: fallback.to_string(),
                        model: None,
                        gap: Some(Gap {
                            kind: "synthesis-uncited".to_string(),
                            detail: "model reply carried no prose after tidying; serving deterministic digest"
                                .to_string(),
                        }),
                    }
                } else if is_refusal(&reply) && !reply_cites_evidence(&reply, keys) {
                    // An honest refusal asserts nothing checkable: serve it
                    // as prose with a named gap. Falling back to the digest
                    // here would be strictly worse — the digest serves rows
                    // where the model judged there is no answer. The
                    // citation bars do not apply to a refusal: there is no
                    // claim to witness, only a decline to record. A refusal
                    // that also names evidence goes through the normal bars.
                    Synthesis {
                        body: reply,
                        model: Some(model),
                        gap: Some(Gap {
                            kind: "synthesis-refused".to_string(),
                            detail: "model declined to answer; serving the refusal as prose"
                                .to_string(),
                        }),
                    }
                } else if !audit.unresolved.is_empty() {
                    Synthesis {
                        body: fallback.to_string(),
                        model: None,
                        gap: Some(Gap {
                            kind: "synthesis-invented-citation".to_string(),
                            detail: format!(
                                "model reply cited {} row(s) that were not served; serving deterministic digest",
                                audit.unresolved.len()
                            ),
                        }),
                    }
                } else if reply_cites_evidence(&reply, keys) {
                    // Per-unit membership: a valid cite elsewhere never
                    // supports other claims. Every claim unit must name a
                    // sent reference or the digest serves instead. This is
                    // a necessary structural check, never proof of truth.
                    if let Some(unsupported) = first_unsupported_claim(&reply, keys) {
                        Synthesis {
                            body: fallback.to_string(),
                            model: None,
                            gap: Some(Gap {
                                kind: "synthesis-unsupported-claim".to_string(),
                                detail: format!(
                                    "model reply carried a claim without a sent citation ({}); serving deterministic digest",
                                    crate::decision::truncate_excerpt(&unsupported, 160)
                                ),
                            }),
                        }
                    } else {
                        Synthesis {
                            body: reply,
                            model: Some(model),
                            gap: None,
                        }
                    }
                } else {
                    Synthesis {
                        body: fallback.to_string(),
                        model: None,
                        gap: Some(Gap {
                            kind: "synthesis-uncited".to_string(),
                            detail: "model reply cited no evidence; serving deterministic digest"
                                .to_string(),
                        }),
                    }
                }
            }
        }
        Err(fault) => Synthesis {
            body: fallback.to_string(),
            model: None,
            gap: Some(Gap {
                kind: "chat-degraded".to_string(),
                detail: match fault {
                    ChatFault::Unavailable(_) => "chat unavailable; serving deterministic digest",
                    ChatFault::Rejected(_) => {
                        "chat rejected the prompt; serving deterministic digest"
                    }
                    ChatFault::Timeout(_) => "chat timed out; serving deterministic digest",
                }
                .to_string(),
            }),
        },
    }
}
