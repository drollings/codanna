//! Closed rule-table intent routing: steer exact classes, starve nothing.
//!
//! Unprobed phrasings fall to Unknown and run the ladder, never a model.

use super::vocabulary::{is_exact_id_query, significant_terms};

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

/// Pre-registered steering bar; validated, never trusted, until measured.
pub const STEER_THRESHOLD: f32 = 0.7;

/// Ask phrases: the question wants callers. Only these route.
const CALLER_ASK_SIGNALS: &[&str] = &[
    "who calls",
    "what calls",
    "callers of",
    "called by",
    "used by",
    "usages",
];

/// Topic nouns: the question mentions calls without asking for them.
/// Never route on these alone.
const CALLER_TOPIC_NOUNS: &[&str] = &["call graph", "call-graph", "callee", "callees"];
const CALLER_SIGNAL_WORDS: &[&str] = &[
    "call", "calls", "caller", "callers", "calling", "called", "callee", "callees", "graph",
    "used", "usages", "by",
];
const DEFINITION_PATTERNS: &[&str] = &[
    "what is",
    "define ",
    "definition of",
    "defined",
    "where is",
    "show me",
    "find symbol",
    "lookup",
    "describe",
    "which function",
    "which method",
];
/// Full orientation list (kept intact for the topic-level check below).
/// `ORIENTATION_PHRASES` names the high-precision subset that runs early.
const ORIENTATION_SIGNALS: &[&str] = &[
    "where does",
    "lives",
    "live in",
    "who owns",
    "owner",
    "ownership",
    "project structure",
    "layout",
    "overview",
    "architecture",
    "codebase",
    "directory",
    "folder",
];

/// Multi-word orientation phrases: high-precision location/ownership
/// asks. Checked before mechanism phrasing so `where does explain live`
/// orients instead of recalling.
const ORIENTATION_PHRASES: &[&str] = &[
    "where does",
    "live in",
    "who owns",
    "project structure",
    "this project",
    "this codebase",
    "this repository",
    "this repo",
];
const CONCEPTUAL_SIGNALS: &[&str] = &[
    "how does",
    "how do",
    "how to",
    "how are",
    "how is",
    "how long",
    "what breaks",
    "why",
    "mechanism",
];

/// True for the standalone word `explain` (mechanism verb). It lives
/// outside `CONCEPTUAL_SIGNALS` on purpose: substring matching would
/// also fire inside `ExplainArgs` or `explain_live`, misrouting
/// definition/orientation questions about the explain feature itself
/// into mechanism recall. Standalone-only keeps `explain the ladder`
/// conceptual while `what is ExplainArgs` falls through to definition.
fn mentions_explain_verb(haystack: &str) -> bool {
    haystack
        .split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '-'))
        .any(|token| token.eq_ignore_ascii_case("explain"))
}

fn contains_signal(haystack: &str, signals: &[&str]) -> bool {
    let lower = haystack.to_lowercase();
    signals.iter().any(|s| lower.contains(s))
}

fn strip_signal_words(terms: Vec<String>) -> Vec<String> {
    terms
        .into_iter()
        .filter(|t| !CALLER_SIGNAL_WORDS.contains(&t.as_str()))
        .collect()
}

/// Best-effort routing target: strip known signal phrases, keep one
/// identifier-shaped token. Returns None when nothing routable remains.
#[must_use]
pub fn steering_target(query: &str) -> Option<String> {
    let mut text = format!(" {} ", query.trim().to_lowercase());
    let mut signals: Vec<&str> = CALLER_ASK_SIGNALS
        .iter()
        .chain(CALLER_TOPIC_NOUNS.iter())
        .chain(DEFINITION_PATTERNS.iter())
        .chain(ORIENTATION_SIGNALS.iter())
        .chain(CONCEPTUAL_SIGNALS.iter())
        .copied()
        .collect();
    signals.sort_by_key(|s| std::cmp::Reverse(s.len()));
    for signal in signals {
        text = text.replace(signal, " ");
    }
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
    "module", "modules", "function", "functions", "struct", "structs", "file", "files",
    "class", "classes", "method", "methods",
];

/// True for identifier-shaped raw tokens: snake_case, dotted paths, or
/// camelCase interiors. Checked against the raw query text: the shared
/// vocabulary lowercases and splits camel humps, so the shape only
/// survives here. Trailing sentence periods never count as dots, and
/// all-caps acronyms (`CLI`) never count as camel.
fn is_identifier_shaped(token: &str) -> bool {
    if token.len() < 2 {
        return false;
    }
    if token.contains('_') && token.chars().any(|c| c.is_alphanumeric()) {
        return true;
    }
    if token.contains('.') {
        let chars: Vec<char> = token.chars().collect();
        for (index, char) in chars.iter().enumerate() {
            if *char == '.'
                && index > 0
                && index + 1 < chars.len()
                && chars[index - 1].is_alphanumeric()
                && chars[index + 1].is_alphanumeric()
            {
                return true;
            }
        }
    }
    if token.contains('/') {
        let chars: Vec<char> = token.chars().collect();
        for (index, char) in chars.iter().enumerate() {
            if *char == '/'
                && index > 0
                && index + 1 < chars.len()
                && chars[index - 1].is_alphanumeric()
                && chars[index + 1].is_alphanumeric()
            {
                return true;
            }
        }
    }
    let has_lower = token.chars().any(|c| c.is_lowercase());
    let has_upper = token.chars().any(|c| c.is_uppercase());
    let all_upper = token
        .chars()
        .filter(|c| c.is_alphabetic())
        .all(|c| c.is_uppercase());
    has_lower && has_upper && !all_upper
}

/// Ownership asks stay on the card: "who owns X" asks about stewardship,
/// which the project card addresses, not about a mechanism in code.
/// Closed list on purpose: the classifier already treats `who owns` as
/// a high-precision orientation phrase, so the card route owns these.
const OWNERSHIP_ASKS: &[&str] = &["who owns"];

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
    if contains_signal(trimmed, CALLER_ASK_SIGNALS)
        || (trimmed.to_lowercase().contains("what does") && trimmed.to_lowercase().contains("call"))
    {
        return IntentVerdict {
            intent: Intent::CallerSeeking,
            confidence: 0.9,
            subject: strip_signal_words(significant_terms(trimmed)),
        };
    }
    // A lone token is a symbol lookup even when it matches a topic word.
    if is_single_identifier(trimmed) {
        return IntentVerdict {
            intent: Intent::Definition,
            confidence: 0.85,
            subject: significant_terms(trimmed),
        };
    }
    // High-precision location/ownership phrases outrank mechanism
    // phrasing; single-word topics wait below.
    if contains_signal(trimmed, ORIENTATION_PHRASES) {
        return IntentVerdict {
            intent: Intent::Orientation,
            confidence: 0.85,
            subject: significant_terms(trimmed),
        };
    }
    if contains_signal(trimmed, CONCEPTUAL_SIGNALS) || mentions_explain_verb(trimmed) {
        return IntentVerdict {
            intent: Intent::Conceptual,
            confidence: 0.8,
            subject: significant_terms(trimmed),
        };
    }
    if contains_signal(trimmed, ORIENTATION_SIGNALS) {
        return IntentVerdict {
            intent: Intent::Orientation,
            confidence: 0.85,
            subject: significant_terms(trimmed),
        };
    }
    if contains_signal(trimmed, DEFINITION_PATTERNS) {
        return IntentVerdict {
            intent: Intent::Definition,
            confidence: 0.85,
            subject: significant_terms(trimmed),
        };
    }
    IntentVerdict {
        intent: Intent::Unknown,
        confidence: 0.0,
        subject: significant_terms(trimmed),
    }
}
