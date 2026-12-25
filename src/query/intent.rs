//! Closed rule-table intent routing: steer exact classes, starve nothing.
//!
//! Unprobed phrasings fall to Unknown and run the ladder, never a model.

use super::vocabulary::{TERM_CAP, is_exact_id_query, is_identifier_shaped, significant_terms};

/// Closed routing targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Intent {
    /// `symbol_id:` lookups and path-shaped queries.
    Exact,
    /// Name and definition lookups.
    Definition,
    /// Caller/callee and impact questions.
    CallerSeeking,
    /// How/why mechanism questions.
    Conceptual,
    /// Ownership, layout, and project questions.
    Orientation,
    /// No rule probed; runs the ladder.
    Unknown,
}

impl Intent {
    /// Stable closed-table label (also used in plans and v3 state).
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Definition => "definition",
            Self::CallerSeeking => "caller_seeking",
            Self::Conceptual => "conceptual",
            Self::Orientation => "orientation",
            Self::Unknown => "unknown",
        }
    }
}

/// Classified intent with steering confidence and subject atoms.
#[derive(Debug, Clone, PartialEq)]
pub struct IntentVerdict {
    /// Routing target.
    pub intent: Intent,
    /// Steering confidence: self-doubt until calibration earns it.
    pub confidence: f32,
    /// Significant terms minus routing signal words.
    pub subject: Vec<String>,
}

/// Requested operation, parsed separately from the subject it acts on.
/// Keeping the verb apart from the noun stops a descriptive subject such as
/// `file watcher` collapsing to its first token (`file`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operation {
    /// Fetch an exact address: `symbol_id:`, path, or lone identifier.
    Lookup,
    /// Where something lives or who owns it.
    Locate,
    /// What something is.
    Define,
    /// Who calls a target.
    ListCallers,
    /// How or why something works.
    Explain,
    /// Tour or overview of the project.
    Tour,
    /// No operation signal detected.
    Unknown,
}

impl Operation {
    /// Stable operation label for composed state.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Lookup => "lookup",
            Self::Locate => "locate",
            Self::Define => "define",
            Self::ListCallers => "list_callers",
            Self::Explain => "explain",
            Self::Tour => "tour",
            Self::Unknown => "unknown",
        }
    }
}

/// What the operation acts on: a literal address, a descriptive multi-term
/// subject needing resolution, or nothing usable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Subject {
    /// Literal address: symbol id, path, lone identifier, qualified name.
    Exact(String),
    /// Descriptive terms that must resolve before any edge walk.
    Descriptive(Vec<String>),
    /// No usable subject.
    Unresolved,
}

/// Internal structured reading of one question: operation plus subject.
/// Pure over the query text; the public `IntentVerdict` stays the
/// compatibility projection until a calibrated route earns a switch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuredInterpretation {
    /// Requested operation.
    pub operation: Operation,
    /// Subject the operation acts on.
    pub subject: Subject,
}

/// Pure query-content projection for retrieval/ranking consumers.
///
/// Keeps the original query bytes intact for answers, provenance, and gaps;
/// carries the generalized focused text plus content terms with recognized
/// action frames stripped, and the structured interpretation already
/// produced by the shared structure parser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryContent {
    /// Original query text, never rewritten.
    pub original: String,
    /// Focused retrieval text (final explicit interrogative clause when one
    /// is found in a long preamble, otherwise the original query).
    pub focused: String,
    /// Significant content terms with recognized action frames stripped.
    pub content_terms: Vec<String>,
    /// Structured operation from the shared interpreter.
    pub operation: Operation,
    /// Structured subject from the shared interpreter.
    pub subject: Subject,
}

/// Generic action-frame verb that names the asking move rather than its
/// target. Recognized rule phrases come from `SIGNAL_RULES`; this single
/// generic verb is provisional task-value vocabulary, not repository scope.
const GENERIC_ACTION_FRAME_WORDS: &[&str] = &["trace"];

/// Strip a whole-word/phrase occurrence without touching substrings.
fn strip_whole_phrase(text: &str, phrase: &str) -> String {
    if phrase.is_empty() || !text.contains(phrase) {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(position) = rest.find(phrase) {
        let before = rest[..position].chars().next_back();
        let after = rest[position + phrase.len()..].chars().next();
        let before_ok = before.is_none_or(|c| !c.is_alphanumeric());
        let after_ok = after.is_none_or(|c| !c.is_alphanumeric());
        if before_ok && after_ok {
            out.push_str(&rest[..position]);
            out.push(' ');
        } else {
            out.push_str(&rest[..position + phrase.len()]);
        }
        rest = &rest[position + phrase.len()..];
    }
    out.push_str(rest);
    out
}

/// Strip the shared subject signals plus action-frame phrases that subject
/// stripping leaves in place, using the existing rule table as the source.
fn strip_content_frames(text: &str) -> String {
    let lower = text.to_lowercase();
    let mut out = strip_signals(&lower, false);
    let mut extra: Vec<&str> = SIGNAL_RULES
        .iter()
        .filter(|rule| !rule.strip_subject)
        .filter_map(|rule| match rule.mode {
            MatchMode::Phrase(phrase) | MatchMode::Standalone(phrase) => Some(phrase),
            MatchMode::PhraseAll(_) => None,
        })
        .collect();
    extra.extend_from_slice(GENERIC_ACTION_FRAME_WORDS);
    for phrase in extra {
        out = strip_whole_phrase(&out, phrase);
    }
    out
}

/// Explicit code-shaped targets (quoted/backticked references, paths,
/// identifier-shaped tokens, and `::` citation neighbours) from the
/// original query. Preserved in content terms when a focused clause is
/// extracted from a long preamble so a preamble target is never silently
/// dropped. URLs are left intact inside the original/focused text but are
/// not promoted into content terms.
fn explicit_code_terms(query: &str) -> Vec<String> {
    let mut texts: Vec<String> = Vec::new();
    let bytes = query.as_bytes();
    let mut index = 0usize;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte == b'`' || byte == b'"' {
            if let Some(relative) = query[index + 1..].find(byte as char) {
                let end = index + 1 + relative;
                let content = query[index + 1..end].trim();
                if !content.is_empty() && !content.contains("://") {
                    texts.push(content.to_string());
                }
                index = end + 1;
                continue;
            }
        }
        if byte == b'\'' {
            let prev_alnum = query[..index]
                .chars()
                .next_back()
                .is_some_and(char::is_alphanumeric);
            let next_alnum = query[index + 1..]
                .chars()
                .next()
                .is_some_and(char::is_alphanumeric);
            if !prev_alnum
                && !next_alnum
                && let Some(relative) = query[index + 1..].find('\'')
            {
                let end = index + 1 + relative;
                let content = query[index + 1..end].trim();
                if !content.is_empty() && !content.contains("://") {
                    texts.push(content.to_string());
                }
                index = end + 1;
                continue;
            }
        }
        index += query[index..].chars().next().map_or(1, char::len_utf8);
    }
    fn trim(value: &str) -> &str {
        value.trim_matches(|c: char| "?!.,;:'\"`()[]{}".contains(c))
    }
    fn code_shaped(token: &str) -> bool {
        if token.contains("::")
            || token.contains('_')
            || token.contains('.')
            || (token.contains('/') && token.chars().any(char::is_alphanumeric))
            || is_path_query(token)
        {
            return true;
        }
        let has_interior_upper = token.chars().skip(1).any(|c| c.is_uppercase());
        let all_upper = token
            .chars()
            .filter(|c| c.is_alphabetic())
            .all(|c| c.is_uppercase());
        has_interior_upper && !all_upper
    }
    let tokens: Vec<&str> = query.split_whitespace().collect();
    for (position, raw) in tokens.iter().enumerate() {
        if raw.trim() == "::" {
            if let Some(next) = tokens.get(position + 1).map(|value| trim(value))
                && !next.is_empty()
                && !next.contains("://")
            {
                texts.push(next.to_string());
            }
            continue;
        }
        let token = trim(raw);
        if token.is_empty() || token.contains("://") {
            continue;
        }
        if code_shaped(token) {
            texts.push(token.to_string());
        }
    }
    let mut out: Vec<String> = Vec::new();
    for text in texts {
        for term in significant_terms(&text) {
            if !out.contains(&term) {
                out.push(term);
            }
        }
    }
    out
}

/// Pure query-content projection: original text, generalized focused text,
/// action-frame-stripped content terms, and the shared structured
/// interpretation. No persistence, no index reads; unwired helpers stay
/// pure so callers opt in explicitly.
#[must_use]
pub fn query_content(query: &str) -> QueryContent {
    query_content_with_gates(query, false)
}

/// Query-content projection with the optional interrogative-boundary focus
/// extension (disabled reproduces [`query_content`] exactly).
#[must_use]
pub fn query_content_with_gates(query: &str, focus_clause_interrogative: bool) -> QueryContent {
    let focused =
        super::vocabulary::focus_clause_with_interrogative(query, focus_clause_interrogative)
            .unwrap_or(query);
    let interpretation = interpret_structure(focused);
    let stripped = strip_content_frames(focused);
    let mut content_terms = significant_terms(&stripped);
    if content_terms.is_empty() {
        content_terms = significant_terms(focused);
    }
    for term in explicit_code_terms(query) {
        if content_terms.len() >= TERM_CAP {
            break;
        }
        if !content_terms.contains(&term) {
            content_terms.push(term);
        }
    }
    QueryContent {
        original: query.to_string(),
        focused: focused.to_string(),
        content_terms,
        operation: interpretation.operation,
        subject: interpretation.subject,
    }
}

/// How one shared signal rule matches its pattern.
#[derive(Debug, Clone, Copy)]
enum MatchMode {
    /// Case-insensitive substring containment.
    Phrase(&'static str),
    /// Standalone identifier token, case-insensitive.
    Standalone(&'static str),
    /// Every listed phrase must appear.
    PhraseAll(&'static [&'static str]),
}

/// One routing rule: pattern, operation, intent-class contribution, and
/// confidence. One ordered table drives classify, interpret_structure, and
/// steering target extraction; specific rules precede generic ones.
#[derive(Debug, Clone, Copy)]
struct SignalRule {
    mode: MatchMode,
    operation: Operation,
    intent: Intent,
    confidence: f32,
    strip_subject: bool,
    strip_steer: bool,
    /// Generic orientation topic words fire only when every significant
    /// term is orientation vocabulary, never on a concrete task question.
    generic_orientation: bool,
}

const fn rule(
    mode: MatchMode,
    operation: Operation,
    intent: Intent,
    confidence: f32,
    strip_subject: bool,
    strip_steer: bool,
    generic_orientation: bool,
) -> SignalRule {
    SignalRule {
        mode,
        operation,
        intent,
        confidence,
        strip_subject,
        strip_steer,
        generic_orientation,
    }
}

/// One ordered rule table. Order is priority: caller asks, strong code-task
/// conceptual frames, explicit orientation/location, generic orientation
/// topics, ordinary conceptual frames, then definition/lookup wording.
const SIGNAL_RULES: &[SignalRule] = &[
    // Caller asks: only these route.
    rule(
        MatchMode::Phrase("who calls"),
        Operation::ListCallers,
        Intent::CallerSeeking,
        0.9,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("what calls"),
        Operation::ListCallers,
        Intent::CallerSeeking,
        0.9,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("who uses"),
        Operation::ListCallers,
        Intent::CallerSeeking,
        0.9,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("what uses"),
        Operation::ListCallers,
        Intent::CallerSeeking,
        0.9,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("callers of"),
        Operation::ListCallers,
        Intent::CallerSeeking,
        0.9,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("called by"),
        Operation::ListCallers,
        Intent::CallerSeeking,
        0.9,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("used by"),
        Operation::ListCallers,
        Intent::CallerSeeking,
        0.9,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("usages"),
        Operation::ListCallers,
        Intent::CallerSeeking,
        0.9,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("which call sites"),
        Operation::ListCallers,
        Intent::CallerSeeking,
        0.9,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("what call sites"),
        Operation::ListCallers,
        Intent::CallerSeeking,
        0.9,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("call sites use"),
        Operation::ListCallers,
        Intent::CallerSeeking,
        0.9,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("call sites that use"),
        Operation::ListCallers,
        Intent::CallerSeeking,
        0.9,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("call sites of"),
        Operation::ListCallers,
        Intent::CallerSeeking,
        0.9,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::PhraseAll(&["what does", "call"]),
        Operation::ListCallers,
        Intent::CallerSeeking,
        0.9,
        false,
        false,
        false,
    ),
    // Strong task cues: a convention/mechanism ask about the codebase is
    // not a project-card question merely because it names the codebase.
    rule(
        MatchMode::Phrase("conventions"),
        Operation::Explain,
        Intent::Conceptual,
        0.8,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("convention"),
        Operation::Explain,
        Intent::Conceptual,
        0.8,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("walk me through"),
        Operation::Explain,
        Intent::Conceptual,
        0.8,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("what happens when"),
        Operation::Explain,
        Intent::Conceptual,
        0.8,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("what happens if"),
        Operation::Explain,
        Intent::Conceptual,
        0.8,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("what happens between"),
        Operation::Explain,
        Intent::Conceptual,
        0.8,
        true,
        true,
        false,
    ),
    // Explicit location/ownership/tour phrases.
    rule(
        MatchMode::Phrase("where does"),
        Operation::Locate,
        Intent::Orientation,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("live in"),
        Operation::Locate,
        Intent::Orientation,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("lives"),
        Operation::Locate,
        Intent::Orientation,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("who owns"),
        Operation::Locate,
        Intent::Orientation,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("owner"),
        Operation::Locate,
        Intent::Orientation,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("ownership"),
        Operation::Locate,
        Intent::Orientation,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("project structure"),
        Operation::Tour,
        Intent::Orientation,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("this project"),
        Operation::Tour,
        Intent::Orientation,
        0.85,
        true,
        false,
        false,
    ),
    rule(
        MatchMode::Phrase("this codebase"),
        Operation::Tour,
        Intent::Orientation,
        0.85,
        true,
        false,
        false,
    ),
    rule(
        MatchMode::Phrase("this repository"),
        Operation::Tour,
        Intent::Orientation,
        0.85,
        true,
        false,
        false,
    ),
    rule(
        MatchMode::Phrase("this repo"),
        Operation::Tour,
        Intent::Orientation,
        0.85,
        true,
        false,
        false,
    ),
    rule(
        MatchMode::Phrase("tour"),
        Operation::Tour,
        Intent::Orientation,
        0.85,
        true,
        false,
        false,
    ),
    rule(
        MatchMode::Phrase("i am new here"),
        Operation::Tour,
        Intent::Orientation,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("new here"),
        Operation::Tour,
        Intent::Orientation,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("main pieces"),
        Operation::Tour,
        Intent::Orientation,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("where should i start reading"),
        Operation::Tour,
        Intent::Orientation,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("start reading"),
        Operation::Tour,
        Intent::Orientation,
        0.85,
        true,
        true,
        false,
    ),
    // Generic orientation topic words: only when the whole question is
    // about the project's shape, never on a concrete task question.
    rule(
        MatchMode::Phrase("layout"),
        Operation::Tour,
        Intent::Orientation,
        0.85,
        true,
        true,
        true,
    ),
    rule(
        MatchMode::Phrase("overview"),
        Operation::Tour,
        Intent::Orientation,
        0.85,
        true,
        true,
        true,
    ),
    rule(
        MatchMode::Phrase("architecture"),
        Operation::Tour,
        Intent::Orientation,
        0.85,
        true,
        true,
        true,
    ),
    rule(
        MatchMode::Phrase("codebase"),
        Operation::Tour,
        Intent::Orientation,
        0.85,
        true,
        true,
        true,
    ),
    rule(
        MatchMode::Phrase("directory"),
        Operation::Tour,
        Intent::Orientation,
        0.85,
        true,
        true,
        true,
    ),
    rule(
        MatchMode::Phrase("folder"),
        Operation::Tour,
        Intent::Orientation,
        0.85,
        true,
        true,
        true,
    ),
    // Ordinary mechanism frames.
    rule(
        MatchMode::Phrase("how does"),
        Operation::Explain,
        Intent::Conceptual,
        0.8,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("how do"),
        Operation::Explain,
        Intent::Conceptual,
        0.8,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("how to"),
        Operation::Explain,
        Intent::Conceptual,
        0.8,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("how are"),
        Operation::Explain,
        Intent::Conceptual,
        0.8,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("how is"),
        Operation::Explain,
        Intent::Conceptual,
        0.8,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("how long"),
        Operation::Explain,
        Intent::Conceptual,
        0.8,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("what breaks"),
        Operation::Explain,
        Intent::Conceptual,
        0.8,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("what makes"),
        Operation::Explain,
        Intent::Conceptual,
        0.8,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("why"),
        Operation::Explain,
        Intent::Conceptual,
        0.8,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("mechanism"),
        Operation::Explain,
        Intent::Conceptual,
        0.8,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Standalone("explain"),
        Operation::Explain,
        Intent::Conceptual,
        0.8,
        false,
        false,
        false,
    ),
    // Definition and lookup wording; operation can still be a location
    // while the routing class stays definition (e.g. "where is X defined").
    rule(
        MatchMode::Phrase("what is"),
        Operation::Define,
        Intent::Definition,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("where is"),
        Operation::Locate,
        Intent::Definition,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("define "),
        Operation::Define,
        Intent::Definition,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("definition of"),
        Operation::Define,
        Intent::Definition,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("defined"),
        Operation::Define,
        Intent::Definition,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("show me"),
        Operation::Define,
        Intent::Definition,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("find symbol"),
        Operation::Define,
        Intent::Definition,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("lookup"),
        Operation::Define,
        Intent::Definition,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("describe"),
        Operation::Define,
        Intent::Definition,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("which function"),
        Operation::Define,
        Intent::Definition,
        0.85,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("which method"),
        Operation::Define,
        Intent::Definition,
        0.85,
        true,
        true,
        false,
    ),
    // Location-shaped probes that stay routing-unknown (recall), while
    // still exposing the Locate operation for structured consumers.
    rule(
        MatchMode::Phrase("where are"),
        Operation::Locate,
        Intent::Unknown,
        0.0,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("which module"),
        Operation::Locate,
        Intent::Unknown,
        0.0,
        true,
        true,
        false,
    ),
    rule(
        MatchMode::Phrase("which code"),
        Operation::Locate,
        Intent::Unknown,
        0.0,
        true,
        true,
        false,
    ),
];

/// Topic vocabulary that may form an orientation-only question.
const ORIENTATION_TOPIC_TERMS: &[&str] = &[
    "project",
    "projects",
    "repository",
    "repo",
    "codebase",
    "layout",
    "overview",
    "architecture",
    "directory",
    "directories",
    "folder",
    "folders",
    "structure",
    "code",
    "source",
];

/// Topic nouns: the question mentions calls without asking for them.
/// Never route on these alone; they are stripped from subjects.
const SUBJECT_NOISE: &[&str] = &[
    "call graph",
    "call-graph",
    "callee",
    "callees",
    "what happens when i run",
];

/// Ask-frame noise removed from a caller subject, not the target itself:
/// `use` and `helper` describe the question, while real names keep `user`
/// whole.
const CALLER_SUBJECT_NOISE: &[&str] = &[
    "call sites",
    "call site",
    "use",
    "uses",
    "using",
    "helper",
    "helpers",
];

/// Topic nouns: the question mentions calls without asking for them.
const CALLER_TOPIC_NOUNS: &[&str] = &["call graph", "call-graph", "callee", "callees"];
const CALLER_SIGNAL_WORDS: &[&str] = &[
    "call", "calls", "caller", "callers", "calling", "called", "callee", "callees", "graph",
    "used", "usages", "by", "uses", "use", "using",
];

/// Ownership ask owned by the card plane.
const OWNERSHIP_ASKS: &[&str] = &["who owns"];

/// Pre-registered steering bar; validated, never trusted, until measured.
pub const STEER_THRESHOLD: f32 = 0.7;

/// True when the query matches one shared rule.
fn rule_matches(rule: &SignalRule, lower: &str, trimmed: &str) -> bool {
    match rule.mode {
        MatchMode::Phrase(phrase) => lower.contains(phrase),
        MatchMode::Standalone(word) => trimmed
            .split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '-'))
            .any(|token| token.eq_ignore_ascii_case(word)),
        MatchMode::PhraseAll(parts) => parts.iter().all(|part| lower.contains(part)),
    }
}

/// True when every significant query term is orientation topic vocabulary:
/// the question asks about the project's shape rather than a concrete task.
fn orientation_topic_only(query: &str) -> bool {
    let terms = significant_terms(query);
    !terms.is_empty()
        && terms
            .iter()
            .all(|term| ORIENTATION_TOPIC_TERMS.contains(&term.as_str()))
}

/// Pick the highest-priority matching rule from the shared table.
fn select_rule(query: &str) -> Option<&'static SignalRule> {
    let trimmed = query.trim();
    let lower = format!(" {} ", trimmed.to_lowercase());
    SIGNAL_RULES.iter().find(|rule| {
        if rule.generic_orientation && !orientation_topic_only(trimmed) {
            return false;
        }
        rule_matches(rule, &lower, trimmed)
    })
}

/// All phrase patterns stripped from subjects/steering targets.
fn strip_signals(text: &str, for_steer: bool) -> String {
    let mut signals: Vec<&str> = SIGNAL_RULES
        .iter()
        .filter(|rule| {
            if for_steer {
                rule.strip_steer
            } else {
                rule.strip_subject
            }
        })
        .filter_map(|rule| match rule.mode {
            MatchMode::Phrase(phrase) | MatchMode::Standalone(phrase) => Some(phrase),
            MatchMode::PhraseAll(_) => None,
        })
        .collect();
    signals.extend_from_slice(SUBJECT_NOISE);
    signals.extend_from_slice(CALLER_TOPIC_NOUNS);
    signals.sort_by_key(|signal| std::cmp::Reverse(signal.len()));
    let mut out = text.to_string();
    for signal in signals {
        out = out.replace(signal, " ");
    }
    out
}

/// Parse operation and subject separately, preserving literal precedence.
/// Exact addresses win regardless of surrounding verbs; descriptive subjects
/// keep every term so `file watcher` never becomes `file`. Topic nouns
/// (`call graph`, `callee`) never confer a caller operation on their own.
#[must_use]
pub fn interpret_structure(query: &str) -> StructuredInterpretation {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return StructuredInterpretation {
            operation: Operation::Unknown,
            subject: Subject::Unresolved,
        };
    }
    // Literal precedence: an exact address is its own subject.
    if is_exact_id_query(trimmed) || looks_like_path(trimmed) {
        return StructuredInterpretation {
            operation: Operation::Lookup,
            subject: Subject::Exact(trimmed.to_string()),
        };
    }
    if is_single_identifier(trimmed) {
        return StructuredInterpretation {
            operation: Operation::Lookup,
            subject: Subject::Exact(trimmed.to_string()),
        };
    }
    let operation = select_rule(trimmed).map_or(Operation::Unknown, |rule| rule.operation);
    // Subject: strip the shared signal phrases, then keep every surviving
    // term. Token boundaries only; a mention inside a longer phrase never
    // becomes an exact address.
    let text = strip_signals(&trimmed.to_lowercase(), false);
    let mut terms: Vec<String> = text
        .split(|c: char| !(c.is_alphanumeric() || c == '_' || c == ':' || c == '/' || c == '.'))
        .filter_map(|piece| {
            let piece = piece.trim();
            if piece.is_empty() || super::vocabulary::FILLER.contains(&piece) {
                return None;
            }
            // A surviving `symbol_id:` fragment or slash path inside a longer
            // phrase is still a mention, not an address; exactness needs the
            // whole query to be the address (handled above).
            if piece.contains("symbol_id:") || piece.contains('/') {
                return None;
            }
            Some(piece.to_string())
        })
        .collect();
    let subject = if terms.is_empty() {
        Subject::Unresolved
    } else if terms.len() == 1 && significant_terms(query).len() == 1 {
        Subject::Exact(terms.remove(0))
    } else {
        // Reorder to significant-term order so `file watcher` keeps both
        // terms in vocabulary order rather than raw-query order.
        let ordered: Vec<String> = significant_terms(query)
            .into_iter()
            .filter(|term| terms.contains(term))
            .collect();
        let mut ordered = if ordered.is_empty() { terms } else { ordered };
        if operation == Operation::ListCallers {
            // Strip the asking frame, not the target: `use` and `helper`
            // describe the question, while real names keep `user` whole.
            ordered.retain(|term| !CALLER_SUBJECT_NOISE.contains(&term.as_str()));
        }
        if ordered.is_empty() {
            Subject::Unresolved
        } else {
            Subject::Descriptive(ordered)
        }
    };
    StructuredInterpretation { operation, subject }
}

/// Mechanism asks that carry an explicit action frame (`what happens when I
/// run X`, `walk me through ...`) expose the action target so explain can
/// reuse the existing resolver/probe/file-scope routing. Other Explain
/// questions keep recall unchanged.
#[must_use]
pub fn mechanism_action_target(query: &str) -> Option<Subject> {
    let trimmed = query.trim();
    let lower = format!(" {} ", trimmed.to_lowercase());
    let action_frame = [
        " walk me through ",
        " what happens when ",
        " what happens if ",
        " what happens between ",
    ]
    .iter()
    .any(|phrase| lower.contains(phrase));
    if !action_frame {
        return None;
    }
    if let Some(path) = trimmed.split_whitespace().find_map(|token| {
        let token = token.trim_matches(|c: char| "?!.,;:'\"()[]".contains(c));
        (is_path_query(token) || token.contains('/')).then(|| token.to_string())
    }) {
        if !path.is_empty() {
            return Some(Subject::Exact(path));
        }
    }
    let parsed = interpret_structure(trimmed);
    if parsed.operation != Operation::Explain {
        return None;
    }
    match parsed.subject {
        Subject::Unresolved => None,
        subject => Some(subject),
    }
}

/// Best-effort routing target: strip known signal phrases, keep one
/// identifier-shaped token. Returns None when nothing routable remains.
#[must_use]
pub fn steering_target(query: &str) -> Option<String> {
    let text = strip_signals(&query.trim().to_lowercase(), true);
    let token = text
        .split(|c: char| !(c.is_alphanumeric() || c == '_' || c == ':' || c == '/' || c == '.'))
        .map(str::trim)
        .find(|piece| {
            !piece.is_empty()
                && piece.chars().any(|c| c.is_alphanumeric())
                && !piece.contains('/')
                && !piece.contains("symbol_id:")
                // Articles/demonstratives (`what is the parser`, `what is
                // this project`) are not names; skip to the real token.
                && !super::vocabulary::FILLER.contains(piece)
        })?;
    Some(token.to_string())
}

/// True when the steered token is the question's subject: its identifier
/// parts cover at least one half of the significant terms, or the query
/// is a single identifier (a bare name is always its own subject). Parts
/// come from the shared vocabulary rule, so `resolve_symbol_or_id` still
/// resolves what the subject names and snake_case or camelCase names
/// count by what they contain, not by their glued length. Pure over the
/// query text: no index, no model, no persistence. Callers use this to
/// tell a bare-name lookup (`collect`, `dup_fn`) from a natural-language
/// question that merely mentions an ambiguous name (`settings`, `file`).
#[must_use]
pub fn steer_is_subject(query: &str) -> bool {
    if is_single_identifier(query) {
        return true;
    }
    let Some(token) = steering_target(query) else {
        return false;
    };
    let terms = significant_terms(query);
    // Vacuous question, non-vacuous steer: keep the old truth value.
    if terms.is_empty() {
        return true;
    }
    // The token's own vocabulary parts, not the glued token: a steered
    // `resolve_symbol_or_id` names `resolve`, `symbol` and the id it is
    // about, while an incidental `settings` names one term of three.
    let parts = significant_terms(&token);
    if parts.is_empty() {
        return false;
    }
    let hits = terms
        .iter()
        .filter(|term| parts.iter().any(|part| part == *term))
        .count();
    hits * 2 >= terms.len()
}

/// Code-noun terms: language-level artefacts a question can name.
/// Plurals included: questions ask about "modules" as often as "module".
const CODE_NOUNS: &[&str] = &[
    "module",
    "modules",
    "function",
    "functions",
    "struct",
    "structs",
    "file",
    "files",
    "class",
    "classes",
    "method",
    "methods",
];

/// Ownership asks stay on the card: "who owns X" asks about stewardship,
/// which the project card addresses, not about a mechanism in code.
/// Closed list on purpose; the shared rule table owns the same phrase.
/// Does this question name a code artefact? Three signals in order of
/// preference: an identifier-shaped token in the raw text, a code-noun
/// term among the significant terms, or a steered token the question does
/// not revolve around that still resolves to something indexed. The last
/// signal reuses [`steer_is_subject`]: a genuine orientation question is
/// *about* its steered token, while a code-location question routed to
/// the card merely mentions its. Ownership asks are exempt from that
/// last signal even when incidental: stewardship is card business.
/// The resolver reports existence only
/// (`Some` when the term resolves, regardless of how many candidates):
/// candidate counts drift whenever the index is rebuilt, while existence
/// barely moves. Pure over the query given the resolver: no I/O here,
/// the caller owns resolution.
#[must_use]
pub fn task_shape_with(query: &str, resolve: impl Fn(&str) -> Option<usize>) -> bool {
    for raw in query.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.' || c == '/')) {
        if is_identifier_shaped(raw) {
            return true;
        }
    }
    let terms = significant_terms(query);
    if terms.iter().any(|term| CODE_NOUNS.contains(&term.as_str())) {
        return true;
    }
    if steer_is_subject(query) || asks_ownership(query) {
        return false;
    }
    terms.iter().any(|term| resolve(term.as_str()).is_some())
}

/// True when the question asks who owns something, in the classifier's
/// own high-precision words.
fn asks_ownership(query: &str) -> bool {
    let lower = query.to_lowercase();
    OWNERSHIP_ASKS.iter().any(|signal| lower.contains(signal))
}

/// Explicit overview/card phrases whose orientation route stays intact even
/// when the question also carries a code-shaped token.
const EXPLICIT_OVERVIEW_PHRASES: &[&str] = &[
    "tour",
    "overview",
    "project structure",
    "who owns",
    "ownership",
    "i am new here",
    "new here",
    "main pieces",
    "start reading",
];

/// Named identifier-shaped tokens and code nouns in a query. Pure over the
/// query text; shared by artifact-shape and overview guards instead of
/// maintaining parallel token scans.
#[must_use]
pub fn code_shaped_query_terms(query: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for raw in query.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.' || c == '/')) {
        let trimmed = raw.trim_matches(|c: char| "?!.,;:'\"`()[]{}".contains(c));
        if is_identifier_shaped(trimmed) && !out.iter().any(|term| term == trimmed) {
            out.push(trimmed.to_string());
        }
    }
    for term in significant_terms(query) {
        if CODE_NOUNS.contains(&term.as_str()) && !out.contains(&term) {
            out.push(term);
        }
    }
    out
}

/// True when the question explicitly asks for the project overview/card
/// rather than a concrete code target.
#[must_use]
pub fn is_explicit_overview_request(query: &str) -> bool {
    let lower = query.to_lowercase();
    EXPLICIT_OVERVIEW_PHRASES
        .iter()
        .any(|phrase| lower.contains(phrase))
}

/// True when an orientation/tour rule should yield to code recall because
/// the question names a concrete code artifact. Explicit overview/card
/// phrases and project-topic-only questions keep the orientation route.
/// Pure over query text; no index or resolver dependency.
#[must_use]
pub fn orientation_artifact_guard(query: &str) -> bool {
    !is_explicit_overview_request(query) && task_shape(query)
}

/// Text-only projection of the code-artefact question: identifier shape
/// or code-noun, without an index to resolve against. The full rule
/// needs a resolver; this stays for contexts without one.
#[must_use]
pub fn task_shape(query: &str) -> bool {
    task_shape_with(query, |_| None)
}

fn is_single_identifier(query: &str) -> bool {
    let q = query.trim();
    !q.contains(char::is_whitespace)
        && q.chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == ':' || c == '.')
        && q.chars().any(|c| c.is_alphanumeric())
}

fn looks_like_path(query: &str) -> bool {
    is_path_query(query)
}

/// True for file-shaped queries: slash paths or a lone `name.ext` token.
/// Bare filenames resolve to their indexed members; dotted symbol names
/// (`a.b`) stay lookups because they carry no code extension.
#[must_use]
pub fn is_path_query(query: &str) -> bool {
    const CODE_EXTENSIONS: &[&str] = &[
        "rs", "py", "ts", "js", "mjs", "go", "java", "c", "h", "cpp", "lua", "gd", "cs", "php",
        "rb", "swift", "kt",
    ];
    let q = query.trim();
    if q.contains('/') || q.contains('\\') {
        return true;
    }
    if q.contains(char::is_whitespace) {
        return false;
    }
    match q.rsplit('.').next() {
        Some(ext) => CODE_EXTENSIONS.contains(&ext.to_lowercase().as_str()),
        None => false,
    }
}

fn strip_signal_words(terms: Vec<String>) -> Vec<String> {
    terms
        .into_iter()
        .filter(|t| !CALLER_SIGNAL_WORDS.contains(&t.as_str()))
        .collect()
}

/// Classify a query with the closed rule table.
/// Order is structural signals first, then high-precision phrases
/// (location/ownership and mechanism phrasing), then topic words, with
/// generic definition phrasing ("what is") the weakest, most shadowed
/// signal. Phrases outrank single words so `what breaks … layout`
/// stays mechanism (phrase) over topic (bare `layout`), while `where
/// does explain live` orients (phrase) instead of recalling on the
/// bare verb `explain`.
#[must_use]
pub fn classify(query: &str) -> IntentVerdict {
    classify_with_enabled(query, true)
}

/// Classify while honoring the explicit intent-routing control. With
/// routing disabled, routing signals are bypassed and the query takes the
/// legacy generic ladder path (`Unknown`) with its significant terms.
#[must_use]
pub fn classify_with_enabled(query: &str, intent_enabled: bool) -> IntentVerdict {
    classify_with_gates(query, intent_enabled, false)
}

/// Classify with explicit routing features. The artifact-shape guard keeps
/// concrete code questions on code recall instead of the project card; when
/// disabled only the historical location-phrase guard applies.
#[must_use]
pub fn classify_with_gates(
    query: &str,
    intent_enabled: bool,
    orientation_artifact_guard_enabled: bool,
) -> IntentVerdict {
    if !intent_enabled {
        return IntentVerdict {
            intent: Intent::Unknown,
            confidence: 0.0,
            subject: significant_terms(query.trim()),
        };
    }
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return IntentVerdict {
            intent: Intent::Unknown,
            confidence: 0.0,
            subject: Vec::new(),
        };
    }
    if is_exact_id_query(trimmed) || looks_like_path(trimmed) {
        return IntentVerdict {
            intent: Intent::Exact,
            confidence: 1.0,
            subject: significant_terms(trimmed),
        };
    }
    let selected = select_rule(trimmed);
    // Location-shaped phrasing ("where does … live") stays orientation only
    // for project topics. A question naming a concrete code artifact
    // (`DependencyGraph structs`, `which module` …) falls through to code
    // recall instead of serving the README/project card as the answer.
    if let Some(rule) = selected
        && rule.intent == Intent::Orientation
        && if orientation_artifact_guard_enabled {
            orientation_artifact_guard(trimmed)
        } else {
            matches!(
                rule.mode,
                MatchMode::Phrase("where does" | "live in" | "lives")
            ) && task_shape(trimmed)
        }
    {
        return IntentVerdict {
            intent: Intent::Unknown,
            confidence: 0.0,
            subject: significant_terms(trimmed),
        };
    }
    // A lone token is a symbol lookup even when it matches a topic word,
    // except caller asks that matched before token shape historically.
    if let Some(rule) = selected
        && rule.intent == Intent::CallerSeeking
    {
        return IntentVerdict {
            intent: Intent::CallerSeeking,
            confidence: rule.confidence,
            subject: strip_signal_words(significant_terms(trimmed)),
        };
    }
    if is_single_identifier(trimmed) {
        return IntentVerdict {
            intent: Intent::Definition,
            confidence: 0.85,
            subject: significant_terms(trimmed),
        };
    }
    if let Some(rule) = selected {
        return IntentVerdict {
            intent: rule.intent,
            confidence: rule.confidence,
            subject: significant_terms(trimmed),
        };
    }
    IntentVerdict {
        intent: Intent::Unknown,
        confidence: 0.0,
        subject: significant_terms(trimmed),
    }
}
