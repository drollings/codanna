//! Codanna presentation prose, citation dialect, and ranking grammar.
//!
//! This is the single pure policy module for the Codanna chat presentation
//! dialect: claim-unit splitting, prose tidying and refusal/tool-call guards,
//! plus `path :: symbol` citation scanning, normalization, and witness
//! resolution. It does not implement a second generic packer or citation
//! auditor; the shared ledger audit consumes these presentation rules
//! through `CodannaCitationDialect`.

use fluent_llm::chat_transport::{WitnessCategory, WitnessDescriptor};
use fluent_llm::pack::ReferenceResolution;

/// Normalize one explicit `path :: symbol` reference for witness matching.
///
/// Trims surrounding bracket/backtick delimiters and collapses separator
/// whitespace into the canonical spaced form.
#[must_use]
pub fn normalize_reference(reference: &str) -> String {
    reference
        .trim()
        .trim_matches(|c| c == '`' || c == '[' || c == ']')
        .replace("::", " :: ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Split prose into claim units: one entry per sentence-ish span in line
/// order. Bullets and lines split first; long lines further split on
/// sentence terminals (`.`/`!`/`?` and CJK equivalents) when followed by
/// whitespace or the end, so `v1.2` never fragments but `First. Second`
/// becomes two units. Units without alphanumeric content are skipped
/// (formatting, not claims).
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

/// True when the reply declines to answer rather than answering. Mirrors
/// the abstention vocabulary the benchmark scores on: a refusal carries no
/// checkable claim, so citation bars must not veto it into a digest that
/// serves rows. Kept conservative: only explicit decline phrasing counts,
/// never hedged prose that goes on to assert something.
#[must_use]
pub fn is_refusal(reply: &str) -> bool {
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

/// Extract explicit citation references from one claim unit.
///
/// Recognizes `path :: symbol` forms anywhere and falls back to bracket
/// shorthand like `[foo]` when no explicit reference is present.
#[must_use]
pub fn citations_in(claim: &str) -> Vec<String> {
    let chars: Vec<char> = claim.chars().collect();
    let mut out = Vec::new();
    let mut index = 0;
    while index < chars.len() {
        if chars[index] == ':' && chars.get(index + 1) == Some(&':') {
            let mut start = index;
            while start > 0 && chars[start - 1].is_whitespace() {
                start -= 1;
            }
            while start > 0
                && (chars[start - 1].is_alphanumeric()
                    || matches!(chars[start - 1], '_' | '.' | '/' | '-'))
            {
                start -= 1;
            }
            let mut end = index + 2;
            while end < chars.len() && chars[end].is_whitespace() {
                end += 1;
            }
            let sym_start = end;
            let delimiter = if chars[..start]
                .iter()
                .rev()
                .take_while(|c| **c != '\n')
                .any(|c| *c == '[')
            {
                Some(']')
            } else {
                None
            };
            match delimiter {
                Some(close) => {
                    while end < chars.len() && chars[end] != close && chars[end] != '\n' {
                        end += 1;
                    }
                }
                None => {
                    while end < chars.len() && (chars[end].is_alphanumeric() || chars[end] == '_') {
                        end += 1;
                    }
                }
            }
            let path: String = chars[start..index].iter().collect();
            let symbol: String = chars[sym_start..end].iter().collect();
            let path = path.trim().to_string();
            let symbol = symbol.trim().to_string();
            if !path.is_empty() && !symbol.is_empty() {
                out.push(format!("{path} :: {symbol}"));
            }
            index = end.max(index + 2);
            continue;
        }
        index += 1;
    }
    if out.is_empty() {
        let raw: String = chars.iter().collect();
        let mut cursor = 0;
        while let Some(open_rel) = raw[cursor..].find('[') {
            let open = cursor + open_rel + 1;
            let Some(close_rel) = raw[open..].find(']') else {
                break;
            };
            let close = open + close_rel;
            let inner = raw[open..close].trim();
            if !inner.is_empty() && !inner.contains("::") {
                out.push(inner.to_string());
            }
            cursor = close + 1;
        }
    }
    out
}

/// True for the characters a citation path may contain.
fn is_path_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '.' | '/' | '-')
}

/// True for the characters a symbol name may contain.
fn is_symbol_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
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

fn witness_citation_parts(witness: &WitnessDescriptor) -> Option<(String, String)> {
    let citation = witness.citation.as_deref()?;
    let normalized = normalize_reference(citation);
    let (file, name) = normalized.split_once(" :: ")?;
    Some((file.to_string(), name.to_string()))
}

/// Normalize explicit citation references against served witnesses:
/// a unique evidence witness extends a short path to its whole identity,
/// a heading on a card file collapses to the file, and exact or unknown
/// references pass through unchanged.
#[must_use]
pub fn normalize_citation_references(
    reply: &str,
    witnesses: &[WitnessDescriptor],
    card_files: &[String],
) -> String {
    let chars: Vec<char> = reply.chars().collect();
    let mut out = String::with_capacity(reply.len());
    let mut index = 0;
    while index < chars.len() {
        if chars[index] == ':' && chars.get(index + 1) == Some(&':') {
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
            let exact = witnesses.iter().any(|witness| {
                witness_citation_parts(witness)
                    .is_some_and(|(file, name)| file == path && name == symbol)
            });
            if exact {
                out.push_str("::");
                index += 2;
                continue;
            }
            let matching: Vec<String> = witnesses
                .iter()
                .filter(|witness| witness.category == WitnessCategory::Evidence)
                .filter_map(|witness| {
                    let (file, name) = witness_citation_parts(witness)?;
                    (name == symbol && file.ends_with(&path)).then_some(file)
                })
                .collect();
            let consumed: String = chars[start..index].iter().collect();
            if matching.len() == 1 {
                if out.ends_with(&consumed) {
                    out.truncate(out.len() - consumed.len());
                }
                out.push_str(&matching[0]);
                out.push_str(" :: ");
                out.push_str(&symbol);
                index = end;
                continue;
            }
            if card_files.iter().any(|file| file == &path) {
                let trimmed = out.trim_end().len();
                out.truncate(trimmed);
                index = end;
                continue;
            }
            out.push_str("::");
            index += 2;
            continue;
        }
        out.push(chars[index]);
        index += 1;
    }
    out
}

/// Resolve one citation reference against exact-sent witnesses.
///
/// A `path :: symbol` reference matches by exact symbol and either exact
/// or suffix path; a bare reference matches by exact symbol across
/// witnesses. Multiple matches are ambiguous, never silently unique.
#[must_use]
pub fn resolve_reference(reference: &str, witnesses: &[WitnessDescriptor]) -> ReferenceResolution {
    let norm = normalize_reference(reference);
    if norm.is_empty() {
        return ReferenceResolution::Unknown;
    }
    let matches: Vec<_> = if let Some((path, symbol)) = norm.split_once(" :: ") {
        witnesses
            .iter()
            .filter(|witness| {
                witness.citation.as_deref().is_some_and(|citation| {
                    let cite = normalize_reference(citation);
                    cite.split_once(" :: ").is_some_and(|(file, name)| {
                        name == symbol && (file == path || file.ends_with(path))
                    })
                })
            })
            .cloned()
            .collect()
    } else {
        witnesses
            .iter()
            .filter(|witness| {
                witness.citation.as_deref().is_some_and(|citation| {
                    let cite = normalize_reference(citation);
                    cite.split_once(" :: ")
                        .is_some_and(|(_, symbol)| symbol == norm)
                })
            })
            .cloned()
            .collect()
    };
    match matches.len() {
        0 => ReferenceResolution::Unknown,
        1 => ReferenceResolution::Unique(matches.into_iter().next().expect("one")),
        _ => ReferenceResolution::Ambiguous(matches),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::explain::adapter::chat::CodannaCitationDialect;
    use fluent_llm::chat_transport::WitnessCategory;
    use fluent_llm::pack::{CitationDialect, audit_claims_against_ledger};

    fn witness(id: &str, citation: &str) -> WitnessDescriptor {
        WitnessDescriptor {
            category: WitnessCategory::Evidence,
            pool: "evidence".to_string(),
            id: id.to_string(),
            citation: Some(citation.to_string()),
        }
    }

    #[test]
    fn claim_units_split_bullets_lines_and_sentence_boundaries() {
        let units = claim_units(
            "- First claim. Second claim!\n* Third claim?\n> 第四句。 第五句\nv1.2 stays whole",
        );
        assert_eq!(
            units,
            vec![
                "First claim.".to_string(),
                "Second claim!".to_string(),
                "Third claim?".to_string(),
                "第四句。".to_string(),
                "第五句".to_string(),
                "v1.2 stays whole".to_string(),
            ]
        );
        assert!(claim_units("...\n- \n").is_empty());
        assert_eq!(
            claim_units("Alpha beta"),
            vec!["Alpha beta".to_string()],
            "single-line prose remains one unit"
        );
    }

    #[test]
    fn tidy_prose_strips_reasoning_filler_citation_lines_and_repeats() {
        let raw = " thinkingweigh the rows</think>\n`collect` gathers rows [src/a.rs :: collect].\n\nMissing evidence: nothing else was shown.\n\n`collect` gathers rows [src/a.rs :: collect].\n\n[src/a.rs :: collect]";
        let tidy = tidy_prose(raw);
        assert!(!tidy.contains("think"), "reasoning never serves: {tidy}");
        assert!(
            !tidy.to_lowercase().contains("missing evidence"),
            "filler out: {tidy}"
        );
        assert_eq!(
            tidy.matches("`collect` gathers rows").count(),
            1,
            "a repeated block serves once: {tidy}"
        );
        assert!(
            !tidy.ends_with("[src/a.rs :: collect]"),
            "dangling citation-only line out: {tidy}"
        );
        // Unclosed reasoning tag discards everything after it.
        assert!(tidy_prose("done\n<think>unfinished").contains("done"));
        assert!(!tidy_prose("done\n<think>unfinished").contains("unfinished"));
        // Generic tidy only flattens whitespace; Codanna strips reasoning.
        let generic = fluent_llm::pack::tidy_prose("text  \n  more");
        assert_eq!(generic, "text more");
        assert!(tidy_prose("keep\n\nkeep").len() < 2 * "keep".len() + 8);
    }

    #[test]
    fn refusal_and_tool_call_guards_use_the_codanna_vocabulary() {
        for marker in [
            "I can't answer that.",
            "The code cannot determine the order.",
            "No evidence was served.",
            "Nothing served was judged relevant.",
            "That is not indexed.",
            "I don't know.",
        ] {
            assert!(is_refusal(marker), "refusal marker recognized: {marker}");
        }
        assert!(!is_refusal("The function returns a value."));
        assert!(
            is_refusal("The code cannot determine this from live bytes.")
                && !fluent_llm::pack::is_refusal("The code cannot determine this from live bytes."),
            "Codanna refusal vocabulary extends the generic marker set"
        );

        for call in [
            "[bash: ls]",
            "[tool: search]",
            "[function open_file]",
            "[run command=rm]",
        ] {
            assert!(is_tool_call_hallucination(call), "tool call: {call}");
        }
        assert!(!is_tool_call_hallucination(
            "The tool is described in docs."
        ));
        assert!(
            !fluent_llm::pack::contains_tool_call("[bash: ls]"),
            "native guard covers bracket tool-call syntax the generic guard misses"
        );
    }

    #[test]
    fn citation_scan_normalizes_spacing_and_bracket_shorthand() {
        assert_eq!(
            citations_in("See [src/a.rs :: foo].\nAnd `src/b.rs::Bar`."),
            vec!["src/a.rs :: foo".to_string(), "src/b.rs :: Bar".to_string()]
        );
        assert_eq!(citations_in("See [foo]."), vec!["foo".to_string()]);
        assert!(citations_in("No citation here.").is_empty());
        assert_eq!(normalize_reference("[src/a.rs :: foo]"), "src/a.rs :: foo");
    }

    #[test]
    fn dialect_resolves_unique_short_paths_doc_headings_and_ambiguity() {
        let dialect = CodannaCitationDialect;
        let witnesses = vec![
            witness("src/a.rs", "src/a.rs :: foo"),
            witness("README.md", "README.md :: Guide"),
            witness("src/a.rs#2", "src/a.rs :: foo"),
        ];
        assert!(matches!(
            dialect.resolve_reference("a.rs :: foo", &witnesses),
            ReferenceResolution::Ambiguous(_)
        ));
        assert!(matches!(
            dialect.resolve_reference("src/a.rs :: foo", &witnesses),
            ReferenceResolution::Ambiguous(_)
        ));
        let unique = vec![witness("src/a.rs", "src/a.rs :: foo")];
        assert!(matches!(
            dialect.resolve_reference("a.rs :: foo", &unique),
            ReferenceResolution::Unique(_)
        ));
        assert!(matches!(
            dialect.resolve_reference("README.md :: Guide", &witnesses),
            ReferenceResolution::Unique(_)
        ));
        assert!(
            matches!(
                dialect.resolve_reference("nowhere.rs :: ghost", &witnesses),
                ReferenceResolution::Unknown
            ),
            "an unserved path/symbol never resolves"
        );
    }

    struct TestPresentation;

    impl fluent_llm::chat_transport::AttributionPresentation for TestPresentation {
        fn render_unit(&self, unit: &fluent_llm::chat_transport::PromptUnit) -> String {
            unit.text.clone()
        }

        fn compose(
            &self,
            sections: &[(WitnessCategory, String)],
        ) -> Vec<fluent_llm::protocol::ChatMessage> {
            vec![fluent_llm::protocol::ChatMessage {
                role: "user".to_string(),
                content: sections
                    .iter()
                    .map(|(_, text)| text.as_str())
                    .collect::<Vec<_>>()
                    .join("\n\n"),
            }]
        }
    }

    fn prepared_ledger(citations: &[&str]) -> fluent_llm::chat_transport::WitnessLedger {
        let transport =
            fluent_llm::chat_transport::ChatTransport::new("http://127.0.0.1:9", "test-model");
        let units: Vec<_> = citations
            .iter()
            .enumerate()
            .map(|(index, citation)| fluent_llm::chat_transport::PromptUnit {
                category: WitnessCategory::Evidence,
                pool: "evidence".to_string(),
                id: format!("r{index}"),
                citation: Some((*citation).to_string()),
                text: format!("[{citation}] evidence row"),
            })
            .collect();
        let prepared = transport
            .prepare_evidence_turn(
                &units,
                &[(WitnessCategory::Evidence, 2_500)],
                &TestPresentation,
                2_500,
            )
            .expect("turn prepares");
        prepared.ledger().clone()
    }

    #[test]
    fn citation_normalization_expands_short_paths_and_collapses_card_files() {
        let dialect = CodannaCitationDialect;
        let ledger = prepared_ledger(&["src/demo.rs :: collect", "VISION.md :: Guarantees"]);
        let witnesses = ledger.descriptors();
        assert_eq!(
            dialect.normalize_references("see [demo.rs :: collect]", witnesses, &[]),
            "see [src/demo.rs :: collect]",
            "unique short path expands to the served row identity"
        );
        assert_eq!(
            dialect.normalize_references("per [VISION.md :: Guarantees]", witnesses, &[]),
            "per [VISION.md :: Guarantees]",
            "served documentation heading stays whole"
        );
        assert_eq!(
            dialect.normalize_references(
                "per [README.md :: Project]",
                witnesses,
                &["README.md".to_string()]
            ),
            "per [README.md]",
            "invented heading on a card file collapses to the served file"
        );
        assert_eq!(
            dialect.normalize_references("see [src/nowhere.rs :: ghost]", witnesses, &[]),
            "see [src/nowhere.rs :: ghost]",
            "unknown reference is left for the ledger audit to reject"
        );
        let ambiguous = prepared_ledger(&["a/demo.rs :: collect", "b/demo.rs :: collect"]);
        assert_eq!(
            dialect.normalize_references("see [demo.rs :: collect]", ambiguous.descriptors(), &[]),
            "see [demo.rs :: collect]",
            "ambiguous short path never expands"
        );
    }

    #[test]
    fn ledger_audit_accepts_unique_and_rejects_invented_ambiguous_uncited_claims() {
        let dialect = CodannaCitationDialect;
        let ledger = prepared_ledger(&["src/a.rs :: foo"]);
        let cited = audit_claims_against_ledger(
            "The foo function scales its argument [src/a.rs :: foo].",
            &ledger,
            &dialect,
        );
        assert!(cited.unresolved.is_empty());
        assert!(cited.unsupported_claim.is_none());

        let invented = audit_claims_against_ledger(
            "It scales its argument [src/nowhere.rs :: ghost].",
            &ledger,
            &dialect,
        );
        assert_eq!(invented.unresolved, vec!["src/nowhere.rs :: ghost"]);
        assert!(invented.unsupported_claim.is_some());

        let uncited = audit_claims_against_ledger(
            "It scales its argument without naming a row.",
            &ledger,
            &dialect,
        );
        assert!(uncited.unresolved.is_empty());
        assert!(uncited.unsupported_claim.is_some());

        let ambiguous_ledger = prepared_ledger(&["src/a.rs :: foo", "src/b.rs :: foo"]);
        let ambiguous = audit_claims_against_ledger(
            "Both implementations [foo] behave this way.",
            &ambiguous_ledger,
            &dialect,
        );
        assert_eq!(ambiguous.unresolved, vec!["ambiguous:foo(2)"]);
        assert!(ambiguous.unsupported_claim.is_some());

        assert!(dialect.is_honest_refusal("I don't know from the served rows."));
    }

    #[test]
    fn ledger_audit_uses_the_codanna_claim_and_citation_policy() {
        let dialect = CodannaCitationDialect;
        let ledger = fluent_llm::chat_transport::WitnessLedger::default();
        // Empty ledger: every citation is unknown, every claim unsupported.
        let audit = audit_claims_against_ledger(
            "The foo function scales its argument [src/a.rs :: foo].",
            &ledger,
            &dialect,
        );
        assert!(!audit.unresolved.is_empty());
        assert!(audit.unsupported_claim.is_some());

        // The dialect normalizes prose through the tidying policy.
        assert_eq!(
            dialect.normalize_prose("<think>x</think>\nKeep [foo]."),
            "Keep [foo]."
        );
        assert!(dialect.is_honest_refusal("I can't answer that."));
        assert!(!dialect.is_honest_refusal("The function returns a value."));
    }
}
